#!/usr/bin/env python3
"""SplitGS-Loc on this device, exactly as the RTX 6000 Ada run of the relocalization table.

The landmarks (Gaussian centres and their split SuperPoint descriptors), the 111 Barbados queries, their cameras and the
per query results of the Ada run come from the HF tar maps/splitgs_orin.tar (made on sia from the evaluated maps
v27head, s3rff and r3ws). The SplitGS-Loc code is the public repository at the commit used on sia, imported unchanged;
only its map building package (scene) is replaced by an empty module, since the query step needs none of it. Each map
and video runs in its own process and every query is timed like the Ada run (image to the GPU, SuperPoint, top 1
matching, poselib PnP, synchronised), so the FPS is the pooled mean over the 111 queries.

  python tools/splitgs_orin.py --list
  python tools/splitgs_orin.py --run NAME
  python tools/splitgs_orin.py --table
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import types

import numpy as np

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(D, "splitgs_orin")
SG = os.environ.get("SPLITGS_REPO", os.path.join(D, ".cache", "splitgs", "SplitGS-Loc"))
OUT = os.path.join(D, "out_splitgs")
ORDER = ("video4", "video1", "video2", "video3")
ROWS = ("Swimm3R", "Splatt3R + WS", "3R-GS + WS")


def manifest():
    with open(os.path.join(DATA, "manifest.json")) as f:
        return json.load(f)


class Verified:
    def __init__(self):
        with open(os.path.join(D, ".cache", "maps", "manifest.json")) as f:
            self.rec = json.load(f)
        self.n, self.mb = 0, 0.0

    def read(self, path):
        rel = os.path.normpath(os.path.relpath(os.path.abspath(path), D))
        rec = self.rec.get(rel)
        if rec is None:
            raise RuntimeError("%s has no sha256 record, fetch it with run_splitgs_orin.sh" % rel)
        with open(os.path.join(D, rel), "rb") as f:
            b = f.read()
        if hashlib.sha256(b).hexdigest() != rec["sha256"]:
            raise RuntimeError("%s as read into this process differs from its sha256 record" % rel)
        self.n += 1
        self.mb += len(b) / 1e6
        return b


def angle(Ra, Rb):
    c = 0.5 * (np.trace(Ra.T @ Rb) - 1.0)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def splitgs():
    sys.path.insert(0, SG)
    if "scene" not in sys.modules:
        scene = types.ModuleType("scene")
        scene.__path__ = [os.path.join(SG, "scene")]
        scene.Scene = None
        gm = types.ModuleType("scene.gaussian_model")
        gm.GaussianModel = None
        sys.modules["scene"] = scene
        sys.modules["scene.gaussian_model"] = gm
    try:
        import sklearn.decomposition
    except ImportError:
        sk = types.ModuleType("sklearn")
        sk.decomposition = types.ModuleType("sklearn.decomposition")
        sys.modules["sklearn"] = sk
        sys.modules["sklearn.decomposition"] = sk.decomposition
    import test as T
    return T


def install_weights(V):
    dst = os.path.join(SG, "encoders", "sp_encoder", "weights", "superpoint_v1.pth")
    b = V.read(os.path.join(DATA, "superpoint_v1.pth"))
    want = hashlib.sha256(b).hexdigest()
    have = None
    if os.path.isfile(dst):
        with open(dst, "rb") as f:
            have = hashlib.sha256(f.read()).hexdigest()
    if have != want:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sys.path.insert(0, os.path.join(D, "tools"))
        import integrity
        integrity.write_checked(dst, b)
    with open(dst, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != want:
            raise RuntimeError("%s differs from the checked SuperPoint weights" % dst)
    return want


def run(name):
    import torch
    import torch.nn.functional as F
    import yaml
    V = Verified()
    man = json.loads(V.read(os.path.join(DATA, "manifest.json")))
    m = man["maps"][name]
    cfg_path = os.path.join(SG, "configs", "SplitGSLoc.yaml")
    with open(cfg_path) as f:
        cfg_text = f.read()
    if cfg_text != man["config"]:
        print("[splitgs] %s differs from the config of the Ada run, stopped" % cfg_path, flush=True)
        return 1
    install_weights(V)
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
    z = np.load(io.BytesIO(V.read(os.path.join(DATA, "landmarks", name + ".npz"))))
    loc = Loc(Landmarks(z["xyz"], z["loc"]), config)
    rows = []
    for i, q in enumerate(m["queries"]):
        arr = np.load(io.BytesIO(V.read(os.path.join(DATA, "images", q["image"] + ".npy"))))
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
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(dict(name=name, row=m["row"], video=m["video"], device=torch.cuda.get_device_name(0), torch=torch.__version__,
                       poselib=getattr(sys.modules.get("poselib"), "__version__", "unknown"), rows=rows), f, indent=1)
    print("[splitgs] %s: all %d inputs (%.0f MB) matched their sha256 inside this process" % (name, V.n, V.mb), flush=True)
    print("[splitgs] %s done, %.4f s per query (Ada %.4f)" % (name, float(np.mean([r["sec"] for r in rows])),
                                                              float(np.mean([q["ada"]["sec"] for q in m["queries"]]))), flush=True)
    return 0


def recall(t, r, x):
    return 100.0 * float(np.mean((np.asarray(t) <= x) & (np.asarray(r) <= x)))


def table():
    man = manifest()
    res = {}
    for name, m in man["maps"].items():
        p = os.path.join(OUT, name + ".json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            res[name] = json.load(f)
    dev = sorted({v["device"] for v in res.values()})
    print("SplitGS-Loc on %s (Orin rows of this device) against the RTX 6000 Ada run, same landmarks, queries and settings, poselib %s here, %s on Ada" % (
        ", ".join(dev) or "this device", sorted({v["poselib"] for v in res.values()}), man["poselib"]))
    print("%-16s %-7s | %3s | %7s %7s | %-17s %-17s | %6s %6s | %-11s" % ("map", "video", "n", "FPS", "Ada FPS", "recall 1/2/5", "Ada recall 1/2/5",
                                                                         "inl", "Ada", "same pose %"))
    summary = {}
    for row in ROWS:
        names = [n for n in man["maps"] if man["maps"][n]["row"] == row]
        names = sorted(names, key=lambda n: ORDER.index(man["maps"][n]["video"]))
        pooled = dict(sec=[], asec=[], t=[], r=[], at=[], ar=[], inl=[], ainl=[], same=[])
        for n in names:
            m = man["maps"][n]
            if n not in res:
                print("%-16s %-7s | missing" % (row, m["video"]))
                continue
            rs = res[n]["rows"]
            qs = m["queries"]
            sec = [r["sec"] for r in rs]
            asec = [q["ada"]["sec"] for q in qs]
            t, r_ = [r["t"] for r in rs], [r["r"] for r in rs]
            at, ar = [q["ada"]["t"] for q in qs], [q["ada"]["r"] for q in qs]
            inl, ainl = [r["inliers"] for r in rs], [q["ada"]["inliers"] for q in qs]
            same = [(r["d_ada_t"] <= 0.1 and r["d_ada_r"] <= 0.1) for r in rs]
            for k, v in (("sec", sec), ("asec", asec), ("t", t), ("r", r_), ("at", at), ("ar", ar), ("inl", inl), ("ainl", ainl), ("same", same)):
                pooled[k] += v
            print("%-16s %-7s | %3d | %7.2f %7.2f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %6.0f %6.0f | %5.1f" % (
                row, m["video"], len(rs), 1.0 / np.mean(sec), 1.0 / np.mean(asec), recall(t, r_, 1), recall(t, r_, 2), recall(t, r_, 5),
                recall(at, ar, 1), recall(at, ar, 2), recall(at, ar, 5), np.mean(inl), np.mean(ainl), 100.0 * np.mean(same)))
        if pooled["sec"]:
            P = pooled
            print("%-16s %-7s | %3d | %7.2f %7.2f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %6.0f %6.0f | %5.1f" % (
                row, "pooled", len(P["sec"]), 1.0 / np.mean(P["sec"]), 1.0 / np.mean(P["asec"]), recall(P["t"], P["r"], 1), recall(P["t"], P["r"], 2),
                recall(P["t"], P["r"], 5), recall(P["at"], P["ar"], 1), recall(P["at"], P["ar"], 2), recall(P["at"], P["ar"], 5), np.mean(P["inl"]),
                np.mean(P["ainl"]), 100.0 * np.mean(P["same"])))
            summary[row] = dict(n=len(P["sec"]), fps=1.0 / np.mean(P["sec"]), ada_fps=1.0 / np.mean(P["asec"]), same_pose=100.0 * np.mean(P["same"]))
    with open(os.path.join(OUT, "table.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("recall: translation within X % of the scene depth and rotation within X deg against the reference poses of the Ada run; same pose: within "
          "0.1 % and 0.1 deg of the Ada estimate")
    print("In short: SplitGS-Loc FPS here / on the Ada, " + ", ".join("%s %.2f / %.2f" % (k, v["fps"], v["ada_fps"]) for k, v in summary.items()))
    return 0 if len(summary) == len(ROWS) and all(v["n"] == 111 for v in summary.values()) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--run")
    g.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.list:
        man = manifest()
        for row in ROWS:
            for n in sorted([n for n in man["maps"] if man["maps"][n]["row"] == row], key=lambda n: ORDER.index(man["maps"][n]["video"])):
                print(n)
        return 0
    if a.run:
        return run(a.run)
    return table()


if __name__ == "__main__":
    sys.exit(main())
