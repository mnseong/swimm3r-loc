#!/usr/bin/env python3
"""SplitGS-Loc on this device, exactly as the RTX 6000 Ada run of the relocalization table.

The landmarks (Gaussian centres and their split SuperPoint descriptors), the 111 Barbados queries, their cameras and the
per query results of the Ada run come from the HF tar maps/splitgs_orin.tar (made on sia from the evaluated maps
v27head, s3rff and r3ws). The SplitGS-Loc code is the public repository at the commit used on sia, imported unchanged;
only its map building package (scene) is replaced by an empty module, since the query step needs none of it, and of
utils/image_utils.py only get_resolution_from_longest_edge is taken (its source unchanged), since the rest of that file
pulls in scikit-learn, which the query step does not use. Each map
and video runs in its own process and every query is timed like the Ada run (image to the GPU, SuperPoint, top 1
matching, poselib PnP, synchronised), so the FPS is the pooled mean over the 111 queries.

  python tools/splitgs_orin.py --memory     fetch the tar into memory (sha256 checked), nothing large is written
                                            to the disk, one spawned process per map and video, then the table
  python tools/splitgs_orin.py --list
  python tools/splitgs_orin.py --run NAME   one map and video from the extracted files (integrity.py maps splitgs_orin)
  python tools/splitgs_orin.py --table      the table from out_splitgs/*.json
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import types

import numpy as np

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(D, "splitgs_orin")
SG = os.environ.get("SPLITGS_REPO", os.path.join(D, ".cache", "splitgs", "SplitGS-Loc"))
OUT = os.path.join(D, "out_splitgs")
ORDER = ("video4", "video1", "video2", "video3")
ROWS = ("Swimm3R", "Splatt3R + WS", "3R-GS + WS")
STEM = "splitgs_orin"


def angle(Ra, Rb):
    c = 0.5 * (np.trace(Ra.T @ Rb) - 1.0)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def ordered(man):
    out = []
    for row in ROWS:
        out += sorted([n for n in man["maps"] if man["maps"][n]["row"] == row], key=lambda n: ORDER.index(man["maps"][n]["video"]))
    return out


def cpu_test_patch():
    import torch
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.pin_memory = lambda self, *a, **k: self
    to = torch.Tensor.to
    torch.Tensor.to = lambda self, *a, **k: to(self, *[("cpu" if x == "cuda" else x) for x in a], **k)
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.get_device_name = lambda *a, **k: "cpu test"


def splitgs():
    import ast
    import importlib.machinery
    sys.path.insert(0, SG)
    if "scene" not in sys.modules:
        scene = types.ModuleType("scene")
        scene.__spec__ = importlib.machinery.ModuleSpec("scene", None, is_package=True)
        scene.__spec__.submodule_search_locations = [os.path.join(SG, "scene")]
        scene.__path__ = [os.path.join(SG, "scene")]
        scene.Scene = None
        gm = types.ModuleType("scene.gaussian_model")
        gm.__spec__ = importlib.machinery.ModuleSpec("scene.gaussian_model", None)
        gm.GaussianModel = None
        sys.modules["scene"] = scene
        sys.modules["scene.gaussian_model"] = gm
    if "utils.image_utils" not in sys.modules:
        path = os.path.join(SG, "utils", "image_utils.py")
        with open(path) as f:
            tree = ast.parse(f.read(), path)
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_resolution_from_longest_edge"]
        if len(fn) != 1:
            raise RuntimeError("get_resolution_from_longest_edge not found once in %s" % path)
        iu = types.ModuleType("utils.image_utils")
        iu.__spec__ = importlib.machinery.ModuleSpec("utils.image_utils", None, origin=path)
        iu.__file__ = path
        exec(compile(ast.Module(body=fn, type_ignores=[]), path, "exec"), iu.__dict__)
        sys.modules["utils.image_utils"] = iu
    import test as T
    return T


def localize(name, m, lm_bytes, imgs, weights, cfg_text):
    import torch
    import torch.nn.functional as F
    import yaml
    if os.environ.get("SPLITGS_TEST_CPU") == "1":
        cpu_test_patch()
    load = torch.load

    def load_weights(f, *a, **k):
        if isinstance(f, str) and f.replace("\\", "/").endswith("sp_encoder/weights/superpoint_v1.pth"):
            return load(io.BytesIO(weights), *a, **k)
        return load(f, *a, **k)

    torch.load = load_weights
    T = splitgs()
    from scene.kpdetector import simple_nms
    from utils.pose_utils import solve_pose_return_info
    from utils.test_utils import dual_softmax, mnn_match, topk_match, get_intrinsic

    class Loc(T.SplitGSLoc):
        @torch.no_grad()
        def loc_sparse(self, query_feature_map, heat_map, fovx, fovy):
            cfg = self.config["sparse"]
            H, W = query_feature_map.shape[-2:]
            s = simple_nms(heat_map, cfg.get("nms", 4)).flatten()
            _, kp_ids = torch.topk(s, cfg.get("detect_num", 2048))
            kp_ids = kp_ids[(s > 0)[kp_ids]]
            kp_mask = torch.zeros_like(s, dtype=torch.bool)
            kp_mask[kp_ids] = True
            feats = query_feature_map.reshape(query_feature_map.shape[0], -1)[:, kp_mask]
            lm = F.normalize(self.landmarks.get_loc_feature.squeeze(), dim=-1)
            corr = torch.matmul(feats.T, lm.T)
            if cfg["dual_softmax"] is True:
                corr = dual_softmax(corr_matrix=corr, temp=cfg.get("dual_softmap_temp", cfg.get("dual_softmax_temp", 0.1)))
            if cfg["mnn_match"] is True:
                _, im_idx, gs_ids = mnn_match(corr[None], thr=cfg["threshold"])
            else:
                im_idx, gs_ids, _ = topk_match(corr[None], cfg["topk"], thr=cfg["threshold"])
            p2d = torch.stack([torch.arange(H * W) % W, torch.arange(H * W) // W], dim=1)
            p2d = p2d[kp_mask.cpu()][im_idx.cpu()].numpy().astype(np.float64)
            gid = gs_ids.cpu().numpy()
            p3d = self.landmarks.get_xyz[gs_ids].cpu().numpy().astype(np.float64)
            K = get_intrinsic(fovx, fovy, W, H)
            a = time.time()
            w2c, info = solve_pose_return_info(p2d + 0.5, p3d, K, cfg["solver"], cfg["reprojection_error"], cfg["confidence"],
                                               cfg["max_iterations"], cfg["min_iterations"])
            t_pnp = time.time() - a
            inl = info.get("inliers", np.array([], dtype=np.int64))
            return dict(pose_w2c=w2c, ok=bool(inl.size > 0), keypoints=int(kp_mask.sum().item()), matches=int(len(gid)),
                        many_to_one=int(len(gid) - len(np.unique(gid))), inliers=int(inl.size), pnp_ms=1e3 * t_pnp)

    class Landmarks:
        def __init__(self, xyz, loc):
            self.get_xyz = torch.from_numpy(xyz).cuda()
            self.get_loc_feature = torch.from_numpy(loc).cuda()[:, None, :].contiguous()

    config = yaml.load(cfg_text, Loader=yaml.FullLoader)
    config["feature_type"] = m["feature_type"]
    config["longest_edge"] = m["longest_edge"]
    T.config = config
    z = np.load(io.BytesIO(lm_bytes))
    loc = Loc(Landmarks(z["xyz"], z["loc"]), config)
    rows = []
    for i, q in enumerate(m["queries"]):
        arr = np.load(io.BytesIO(imgs[q["image"]]))
        img = (torch.from_numpy(arr).permute(2, 0, 1) / 255.0).clamp(0.0, 1.0).contiguous().pin_memory()
        a = time.time()
        r = loc.localize(img.to("cuda"), q["fovx"], q["fovy"])["sparse"]
        torch.cuda.synchronize()
        sec = time.time() - a
        G = np.linalg.inv(np.asarray(q["gt_w2c"], dtype=np.float64))
        A = np.asarray(q["ada"]["est_c2w"], dtype=np.float64) if q["ada"]["est_c2w"] is not None else None
        if r["ok"]:
            E = np.linalg.inv(np.asarray(r["pose_w2c"], dtype=np.float64))
            te = 100.0 * float(np.linalg.norm(E[:3, 3] - G[:3, 3])) / q["depth_map_units"]
            re = angle(E[:3, :3], G[:3, :3])
            dt = 100.0 * float(np.linalg.norm(E[:3, 3] - A[:3, 3])) / q["depth_map_units"] if A is not None else float("inf")
            dr = angle(E[:3, :3], A[:3, :3]) if A is not None else 180.0
        else:
            E, te, re, dt, dr = None, float("inf"), 180.0, float("inf"), 180.0
        row = {k: v for k, v in r.items() if k != "pose_w2c"}
        row.update(name=q["name"], sec=sec, t=te, r=re, d_ada_t=dt, d_ada_r=dr, est_c2w=E.tolist() if E is not None else None)
        rows.append(row)
        if i % 10 == 0:
            print("[splitgs] %s %d/%d: %d matches, inliers %d (Ada %d), error %.2f %% %.2f deg, from the Ada pose %.3f %% %.3f deg, %.0f ms (Ada %.0f)" % (
                name, i + 1, len(m["queries"]), row["matches"], row["inliers"], q["ada"]["inliers"], te, re, dt, dr, 1e3 * sec,
                1e3 * q["ada"]["sec"]), flush=True)
    print("[splitgs] %s done, %.4f s per query (Ada %.4f)" % (name, float(np.mean([r["sec"] for r in rows])),
                                                              float(np.mean([q["ada"]["sec"] for q in m["queries"]]))), flush=True)
    return dict(name=name, row=m["row"], video=m["video"], device=torch.cuda.get_device_name(0), torch=torch.__version__,
                poselib=getattr(sys.modules.get("poselib"), "__version__", "unknown"), rows=rows)


def save(res):
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, res["name"] + ".json"), "w") as f:
            json.dump(res, f, indent=1)
    except OSError as e:
        print("[splitgs] %s: the result file could not be written (%s), the table below still has it" % (res["name"], e), flush=True)


def config_text(man):
    cfg_path = os.path.join(SG, "configs", "SplitGSLoc.yaml")
    with open(cfg_path) as f:
        t = f.read()
    if t != man["config"]:
        raise RuntimeError("%s differs from the config of the Ada run" % cfg_path)
    return t


class Verified:
    def __init__(self):
        with open(os.path.join(D, ".cache", "maps", "manifest.json")) as f:
            self.rec = json.load(f)
        self.n, self.mb = 0, 0.0

    def read(self, path):
        rel = os.path.normpath(os.path.relpath(os.path.abspath(path), D))
        rec = self.rec.get(rel)
        if rec is None:
            raise RuntimeError("%s has no sha256 record, fetch it with integrity.py maps %s" % (rel, STEM))
        with open(os.path.join(D, rel), "rb") as f:
            b = f.read()
        if hashlib.sha256(b).hexdigest() != rec["sha256"]:
            raise RuntimeError("%s as read into this process differs from its sha256 record" % rel)
        self.n += 1
        self.mb += len(b) / 1e6
        return b


def run(name):
    V = Verified()
    man = json.loads(V.read(os.path.join(DATA, "manifest.json")))
    m = man["maps"][name]
    cfg = config_text(man)
    weights = V.read(os.path.join(DATA, "superpoint_v1.pth"))
    lm = V.read(os.path.join(DATA, "landmarks", name + ".npz"))
    imgs = {q["image"]: V.read(os.path.join(DATA, "images", q["image"] + ".npy")) for q in m["queries"]}
    print("[splitgs] %s: all %d inputs (%.0f MB) matched their sha256 inside this process" % (name, V.n, V.mb), flush=True)
    save(localize(name, m, lm, imgs, weights, cfg))
    return 0


def fetch_into_memory(tries=3):
    sys.path.insert(0, os.path.join(D, "tools"))
    import integrity as I
    info = I.remote_tars([STEM]).get(STEM)
    if info is None or not info["sha256"]:
        raise RuntimeError("maps/%s.tar or its sha256 is not listed in %s" % (STEM, I.REPO))
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(I.REPO, info["path"], repo_type="dataset")
    tok = I.maps_token()
    for k in range(tries):
        a = time.time()
        try:
            data = http_get(url, tok, info["size"])
        except Exception as e:
            print("[splitgs] download try %d of %d failed: %s: %s" % (k + 1, tries, type(e).__name__, str(e)[:200]), flush=True)
            continue
        sha = hashlib.sha256(data).hexdigest()
        if sha == info["sha256"]:
            print("[splitgs] %s.tar fetched into memory, %.0f MB in %.0f s, sha256 matches the dataset (nothing large written to the disk)" % (
                STEM, len(data) / 1e6, time.time() - a), flush=True)
            return data
        print("[splitgs] download try %d of %d: sha256 %s differs from the dataset %s" % (k + 1, tries, sha[:12], info["sha256"][:12]), flush=True)
    raise RuntimeError("%s.tar could not be fetched with the right sha256 in %d tries" % (STEM, tries))


def http_get(url, token, size):
    from urllib.parse import urljoin, urlparse
    import urllib.error
    import urllib.request

    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(Stay)
    for _ in range(8):
        host = urlparse(url).hostname or ""
        h = {"User-Agent": "swimm3r-loc"}
        if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
            h["Authorization"] = "Bearer %s" % token
        try:
            resp = opener.open(urllib.request.Request(url, headers=h), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urljoin(url, e.headers["Location"])
                continue
            raise
        buf = bytearray()
        step, nxt = 256 << 20, 256 << 20
        while True:
            b = resp.read(8 << 20)
            if not b:
                break
            buf += b
            if len(buf) >= nxt:
                print("[splitgs] fetched %.0f of %.0f MB" % (len(buf) / 1e6, size / 1e6), flush=True)
                nxt += step
        return bytes(buf)
    raise RuntimeError("too many redirects")


def _child(name, m, lm, imgs, weights, cfg, conn):
    try:
        conn.send(("ok", localize(name, m, lm, imgs, weights, cfg)))
    except BaseException as e:
        conn.send(("error", "%s: %s" % (type(e).__name__, str(e)[:500])))
    finally:
        conn.close()


def memory_run(only=None):
    import multiprocessing as mp
    data = fetch_into_memory()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        files = {x.name: tf.extractfile(x).read() for x in tf.getmembers() if x.isfile()}
    del data
    man = json.loads(files["%s/manifest.json" % STEM])
    cfg = config_text(man)
    weights = files["%s/superpoint_v1.pth" % STEM]
    ctx = mp.get_context("spawn")
    results = {}
    for name in ordered(man):
        if only and name not in only:
            continue
        m = man["maps"][name]
        lm = files["%s/landmarks/%s.npz" % (STEM, name)]
        imgs = {q["image"]: files["%s/images/%s.npy" % (STEM, q["image"])] for q in m["queries"]}
        print("[splitgs] %s start %s, own process, inputs from the checked tar in memory" % (name, time.strftime("%H:%M:%S")), flush=True)
        rd, wr = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_child, args=(name, m, lm, imgs, weights, cfg, wr))
        p.start()
        wr.close()
        try:
            status, res = rd.recv()
        except EOFError:
            status, res = "error", "the process ended without a result"
        p.join()
        if status != "ok":
            print("[splitgs] %s failed: %s" % (name, res), flush=True)
            continue
        results[name] = res
        save(res)
        print("[splitgs] %s exit %d %s" % (name, p.exitcode, time.strftime("%H:%M:%S")), flush=True)
    return print_table(man, results)


def recall(t, r, x):
    return 100.0 * float(np.mean((np.asarray(t) <= x) & (np.asarray(r) <= x)))


def print_table(man, res):
    dev = sorted({v["device"] for v in res.values()})
    print("SplitGS-Loc on %s against the RTX 6000 Ada run, same landmarks, queries and settings, poselib %s here, %s on Ada" % (
        ", ".join(dev) or "this device", sorted({v["poselib"] for v in res.values()}), man["poselib"]))
    print("%-16s %-7s | %3s | %7s %7s | %-17s %-17s | %6s %6s | %-11s" % ("map", "video", "n", "FPS", "Ada FPS", "recall 1/2/5", "Ada recall 1/2/5",
                                                                         "inl", "Ada", "same pose %"))
    summary = {}
    for row in ROWS:
        names = [n for n in ordered(man) if man["maps"][n]["row"] == row]
        P = dict(sec=[], asec=[], t=[], r=[], at=[], ar=[], inl=[], ainl=[], same=[])
        for n in names:
            m = man["maps"][n]
            if n not in res:
                print("%-16s %-7s | missing" % (row, m["video"]))
                continue
            rs, qs = res[n]["rows"], m["queries"]
            cur = dict(sec=[r["sec"] for r in rs], asec=[q["ada"]["sec"] for q in qs], t=[r["t"] for r in rs], r=[r["r"] for r in rs],
                       at=[q["ada"]["t"] for q in qs], ar=[q["ada"]["r"] for q in qs], inl=[r["inliers"] for r in rs],
                       ainl=[q["ada"]["inliers"] for q in qs], same=[(r["d_ada_t"] <= 0.1 and r["d_ada_r"] <= 0.1) for r in rs])
            for k, v in cur.items():
                P[k] += v
            line(row, m["video"], cur)
        if P["sec"]:
            line(row, "pooled", P)
            summary[row] = dict(n=len(P["sec"]), fps=1.0 / np.mean(P["sec"]), ada_fps=1.0 / np.mean(P["asec"]), same_pose=100.0 * np.mean(P["same"]))
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "table.json"), "w") as f:
            json.dump(summary, f, indent=1)
    except OSError as e:
        print("[splitgs] table.json could not be written (%s)" % e, flush=True)
    print("recall: translation within X % of the scene depth and rotation within X deg against the reference poses of the Ada run; same pose: within "
          "0.1 % and 0.1 deg of the Ada estimate")
    print("In short: SplitGS-Loc FPS here / on the Ada, " + ", ".join("%s %.2f / %.2f (same pose %.1f %%)" % (k, v["fps"], v["ada_fps"], v["same_pose"])
                                                                     for k, v in summary.items()))
    return 0 if len(summary) == len(ROWS) and all(v["n"] == 111 for v in summary.values()) else 1


def line(row, video, c):
    print("%-16s %-7s | %3d | %7.2f %7.2f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %6.0f %6.0f | %5.1f" % (
        row, video, len(c["sec"]), 1.0 / np.mean(c["sec"]), 1.0 / np.mean(c["asec"]), recall(c["t"], c["r"], 1), recall(c["t"], c["r"], 2),
        recall(c["t"], c["r"], 5), recall(c["at"], c["ar"], 1), recall(c["at"], c["ar"], 2), recall(c["at"], c["ar"], 5), np.mean(c["inl"]),
        np.mean(c["ainl"]), 100.0 * np.mean(c["same"])), flush=True)


def table():
    with open(os.path.join(DATA, "manifest.json")) as f:
        man = json.load(f)
    res = {}
    for name in man["maps"]:
        p = os.path.join(OUT, name + ".json")
        if os.path.isfile(p):
            with open(p) as f:
                res[name] = json.load(f)
    return print_table(man, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--memory", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--run")
    g.add_argument("--table", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.memory:
        return memory_run(a.only)
    if a.list:
        with open(os.path.join(DATA, "manifest.json")) as f:
            man = json.load(f)
        print("\n".join(ordered(man)))
        return 0
    if a.run:
        return run(a.run)
    return table()


if __name__ == "__main__":
    sys.exit(main())
