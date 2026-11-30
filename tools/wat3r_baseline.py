"""Wat3R baseline on the localization split of run.sh (HOLD=12 BLOCK=3 HOLD_MAP=moved).

map: one Wat3R forward pass over all map frames gives their cameras and depth maps. Writes OUT/wat3r<_videoN>_hold12b3w5_moved/wat3r/
map.npz (map frame names, camera to world poses, intrinsics at the image size, depth and confidence at the Wat3R size, a global
descriptor per frame from the Wat3R patch tokens) and map_info.json, and the input of WaterSplatting below ws/: images/ (the map
frames only) and sparse/0/{cameras,images,points3D}.txt (one PINHOLE camera per frame at the image size, the Wat3R poses, points
unprojected from the Wat3R depth of the map frames with their colours, the most confident fraction, subsampled).

    python tools/wat3r_baseline.py --scene data/video1 --out out_v20 --stage map
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hloc_baseline import split, sync


def wat3r_paths():
    root = os.environ.get("WAT3R_ROOT", os.path.join(ROOT, ".cache", "wat3r", "Wat3R"))
    lib = os.path.join(os.path.dirname(root), "pylib")
    for p in (lib, root):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    return root


def load_model(dev):
    wat3r_paths()
    from wat3r.models.wat3r import Wat3R
    return Wat3R.from_pretrained(os.environ.get("WAT3R_WEIGHTS", "lsxi77777/Wat3R")).to(dev).eval()


def dtype_for(dev):
    import torch
    if dev.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16


def preprocess(paths):
    wat3r_paths()
    from wat3r.utils.load_fn import load_and_preprocess_images
    return load_and_preprocess_images([str(p) for p in paths], mode="max", target_size=518)


def forward(model, imgs, dev, need_depth=True, need_point=False):
    import torch
    from wat3r.utils.pose_enc import pose_encoding_to_extri_intri
    x = imgs.to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dtype_for(dev), enabled=dev.type == "cuda"):
        pr = model(x, need_point=need_point, need_depth=need_depth)
    ext, intr = pose_encoding_to_extri_intri(pr["pose_enc"], x.shape[-2:])
    e = ext[0].float().cpu().numpy().astype(np.float64)
    c2w = np.tile(np.eye(4), (e.shape[0], 1, 1))
    c2w[:, :3, :3] = np.transpose(e[:, :3, :3], (0, 2, 1))
    c2w[:, :3, 3] = -np.einsum("nji,nj->ni", e[:, :3, :3], e[:, :3, 3])
    out = dict(c2w=c2w, K=intr[0].float().cpu().numpy().astype(np.float64))
    if need_depth:
        out["depth"] = pr["depth"][0, ..., 0].float().cpu().numpy()
        out["conf"] = pr["depth_conf"][0].float().cpu().numpy()
    if need_point:
        out["points"] = pr["world_points"][0].float()
        out["points_conf"] = pr["world_points_conf"][0].float()
    return out


def point_corres(points, conf, hw_proc, hw_img, window=5, stride=4, per_pair=500):
    import torch
    n, h, w = conf.shape
    v, u = torch.meshgrid(torch.arange(0, h, stride, device=points.device), torch.arange(0, w, stride, device=points.device), indexing="ij")
    P, C, X = [], [], []
    for i in range(n):
        p_, c_ = points[i][v, u].reshape(-1, 3), conf[i][v, u].reshape(-1)
        keep = (c_ >= c_.median()) & torch.isfinite(p_).all(-1)
        P.append(p_[keep])
        C.append(c_[keep])
        X.append(torch.stack([(u.reshape(-1)[keep] + 0.5) * (hw_img[1] / float(hw_proc[1])), (v.reshape(-1)[keep] + 0.5) * (hw_img[0] / float(hw_proc[0]))], -1))
    g = torch.Generator(device="cpu").manual_seed(0)
    pairs = []
    for i in range(n):
        for j in range(i + 1, min(n, i + window + 1)):
            d = torch.cdist(P[i], P[j])
            dij, nij = d.min(1)
            nji = d.argmin(0)
            mutual = nji[nij] == torch.arange(len(nij), device=d.device)
            if int(mutual.sum()) < 8:
                continue
            ii = torch.nonzero(mutual).reshape(-1)
            dd = dij[ii]
            ii = ii[dd <= 2.0 * dd.median()]
            if len(ii) < 8:
                continue
            sel = ii[torch.randperm(len(ii), generator=g)[:per_pair].to(ii.device)]
            jj = nij[sel]
            wgt = torch.sqrt(C[i][sel] * C[j][jj])
            pairs.append((i, j, X[i][sel].cpu().numpy(), X[j][jj].cpu().numpy(), (wgt / wgt.mean()).cpu().numpy()))
    return pairs


def describe(model, imgs, dev):
    import torch
    agg = model.aggregator
    x = imgs.to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dtype_for(dev), enabled=dev.type == "cuda"):
        t = agg.patch_embed(((x - agg._resnet_mean.view(1, 3, 1, 1)) / agg._resnet_std.view(1, 3, 1, 1)))
        if isinstance(t, dict):
            t = t["x_norm_patchtokens"]
    g = t.float().mean(1)
    return torch.nn.functional.normalize(g, dim=-1).cpu().numpy()


def scale_K(K, hw_proc, hw_img):
    sy, sx = hw_img[0] / float(hw_proc[0]), hw_img[1] / float(hw_proc[1])
    out = K.copy()
    out[:, 0, :] *= sx
    out[:, 1, :] *= sy
    return out


def unproject(depth, K, c2w):
    n, h, w = depth.shape
    v, u = np.meshgrid(np.arange(h, dtype=np.float64) + 0.5, np.arange(w, dtype=np.float64) + 0.5, indexing="ij")
    pts = np.empty((n, h, w, 3), dtype=np.float64)
    for i in range(n):
        d = depth[i].astype(np.float64)
        xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * d, (v - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
        pts[i] = xc @ c2w[i, :3, :3].T + c2w[i, :3, 3]
    return pts


def qvec_of(R):
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q = np.array([0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def write_colmap(ws, names, src_images, c2w, K_img, hw_img, pts, cols, all_names=None):
    sp = ws / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    im = ws / "images"
    im.mkdir(parents=True, exist_ok=True)
    all_names = sorted(all_names or names)
    json.dump(dict(split_mode="localization split, map frames train, queries test", train_files=sorted(names),
                   test_files=[x for x in all_names if x not in set(names)], all_files=all_names), open(ws / "split.json", "w"), indent=1)
    for n in all_names:
        dst = im / n
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.realpath(src_images / n), dst)
    h, w = hw_img
    with open(sp / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: %d\n" % len(names))
        for i in range(len(names)):
            f.write("%d PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (i + 1, w, h, K_img[i, 0, 0], K_img[i, 1, 1], K_img[i, 0, 2], K_img[i, 1, 2]))
    with open(sp / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: %d\n" % len(names))
        for i, n in enumerate(names):
            R = c2w[i, :3, :3].T
            t = -R @ c2w[i, :3, 3]
            q = qvec_of(R)
            f.write("%d %.10f %.10f %.10f %.10f %.10f %.10f %.10f %d %s\n\n" % (i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], i + 1, n))
    with open(sp / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                "# Number of points: %d\n" % len(pts))
        for j in range(len(pts)):
            f.write("%d %.6f %.6f %.6f %d %d %d 0.0\n" % (j + 1, pts[j, 0], pts[j, 1], pts[j, 2], cols[j, 0], cols[j, 1], cols[j, 2]))


def chunk_spans(n, size, overlap):
    if size <= 0 or size >= n:
        return [(0, n)]
    step = max(1, size - overlap)
    out, s = [], 0
    while True:
        e = min(n, s + size)
        out.append((max(0, e - size), e))
        if e == n:
            return out
        s += step


def forward_chunked(model, imgs, dev, size, overlap):
    import torch
    import loc_geom as G
    n = int(imgs.shape[0])
    spans = chunk_spans(n, size, overlap)
    c2w, K = np.tile(np.eye(4), (n, 1, 1)), np.zeros((n, 3, 3))
    depth, conf, pts, pconf = [None] * n, [None] * n, [None] * n, [None] * n
    done = np.zeros(n, dtype=bool)
    secs, junctions = 0.0, []
    for s, e in spans:
        sync()
        t0 = time.time()
        m = forward(model, imgs[s:e], dev)
        sync()
        secs += time.time() - t0
        mp = forward(model, imgs[s:e], dev, need_depth=False, need_point=True)
        idx = np.arange(s, e)
        old = idx[done[idx]]
        sc, R, t = 1.0, np.eye(3), np.zeros(3)
        if len(old):
            fit = G.fit_poses(m["c2w"][old - s], c2w[old])
            if fit is None:
                raise RuntimeError("the frames %d to %d share no usable overlap with the frames before" % (s, e))
            sc, R, t = fit
            moved = np.stack([G.move_pose(sc, R, t, p) for p in m["c2w"][old - s]])
            ext = float(np.linalg.norm(np.ptp(c2w[done][:, :3, 3], axis=0))) or 1.0
            junctions.append(dict(span=[int(s), int(e)], overlap=int(len(old)), scale=float(sc),
                                  rot=float(np.median([G.angle(a[:3, :3], b[:3, :3]) for a, b in zip(moved, c2w[old])])),
                                  pos=float(np.median(np.linalg.norm(moved[:, :3, 3] - c2w[old][:, :3, 3], axis=1)) / ext)))
        Rt = torch.as_tensor(R, dtype=torch.float32, device=mp["points"].device)
        tt = torch.as_tensor(t, dtype=torch.float32, device=mp["points"].device)
        for j, i in enumerate(idx):
            if done[i]:
                continue
            c2w[i] = G.move_pose(sc, R, t, m["c2w"][j])
            K[i] = m["K"][j]
            depth[i] = m["depth"][j] * sc
            conf[i] = m["conf"][j]
            pts[i] = float(sc) * mp["points"][j] @ Rt.T + tt
            pconf[i] = mp["points_conf"][j]
            done[i] = True
        del mp
    return dict(c2w=c2w, K=K, depth=np.stack(depth), conf=np.stack(conf)), dict(points=torch.stack(pts), points_conf=torch.stack(pconf)), secs, spans, junctions


def build_map(args, scene, O, refs, queries):
    import torch
    from PIL import Image
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = scene / "images"
    model = load_model(dev)
    hw_img = Image.open(images / refs[0]).size[::-1]
    imgs = preprocess([images / r for r in refs])
    hw_proc = tuple(int(s) for s in imgs.shape[-2:])
    forward(model, imgs[:2], dev)
    sync()
    if args.chunk > 0:
        m, mp, t_map, spans, junctions = forward_chunked(model, imgs, dev, args.chunk, args.overlap)
        print("[wat3r] map in %d windows of %d frames with %d frames overlap, joined by a pose aware similarity on the shared frames; "
              "junction residual median rotation %.2f deg, position %.2f %% of the extent so far" % (
                  len(spans), args.chunk, args.overlap, float(np.median([j["rot"] for j in junctions])) if junctions else 0.0,
                  100 * float(np.median([j["pos"] for j in junctions])) if junctions else 0.0), flush=True)
    else:
        t0 = time.time()
        m = forward(model, imgs, dev)
        sync()
        t_map = time.time() - t0
        mp = forward(model, imgs, dev, need_depth=False, need_point=True)
        spans, junctions = [(0, len(refs))], []
    corres = point_corres(mp["points"], mp["points_conf"], tuple(int(s_) for s_ in imgs.shape[-2:]), Image.open(images / refs[0]).size[::-1])
    del mp
    gdesc = describe(model, imgs, dev)
    peak = float(torch.cuda.max_memory_allocated(dev) / 2 ** 30) if dev.type == "cuda" else 0.0
    K_img = scale_K(m["K"], hw_proc, hw_img)
    work = O / "wat3r"
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "map.npz", names=np.array(refs), c2w=m["c2w"], K=K_img, K_proc=m["K"], hw_proc=np.array(hw_proc), hw_img=np.array(hw_img),
             depth=m["depth"].astype(np.float16), conf=m["conf"].astype(np.float16), gdesc=gdesc.astype(np.float32))
    conf = m["conf"]
    keep = (conf >= np.percentile(conf, args.conf_pct)) & np.isfinite(m["depth"]) & (m["depth"] > 0)
    pts = unproject(m["depth"], m["K"], m["c2w"])[keep]
    rgb = (imgs.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)[keep]
    rng = np.random.default_rng(0)
    if len(pts) > args.max_points:
        sel = np.sort(rng.choice(len(pts), args.max_points, replace=False))
        pts, rgb = pts[sel], rgb[sel]
    write_colmap(O / "ws", refs, images, m["c2w"], K_img, hw_img, pts, rgb, all_names=list(refs) + list(queries))
    from ws_corres import save as save_corres
    E_, nc_ = save_corres(str(O / "ws"), list(refs), corres, 500, "mutual nearest neighbours of the Wat3R point maps (point head) within 5 frames")
    print("[wat3r] correspondences for the 3R-GS epipolar term: %d pairs, %d matches (mutual nearest points of the point head, frames within 5)" % (E_, nc_), flush=True)
    ctr = m["c2w"][:, :3, 3]
    info = dict(frames=len(refs), refs=list(refs), seconds=t_map, host=socket.gethostname(), device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                peak_gib=peak, hw_proc=list(hw_proc), hw_img=list(hw_img), weights=os.environ.get("WAT3R_WEIGHTS", "lsxi77777/Wat3R"),
                points=int(len(pts)), conf_pct=args.conf_pct, depth_median=float(np.median(m["depth"][keep])),
                path_length=float(np.linalg.norm(np.diff(ctr, axis=0), axis=1).sum()), focal_median=float(np.median(K_img[:, 0, 0])),
                chunk=int(args.chunk), overlap=int(args.overlap), windows=[list(map(int, s_)) for s_ in spans], junctions=junctions)
    json.dump(info, open(work / "map_info.json", "w"), indent=1)
    print("[wat3r] map: %d map frames in %s, %.1f s on %s (peak %.1f GiB), Wat3R size %dx%d, focal median %.1f px at %dx%d, depth median %.3f, "
          "WaterSplatting input %s with %d points (confidence above the %g percentile)" % (
              len(refs), "one pass" if len(spans) == 1 else "%d windows" % len(spans), t_map, info["device"], peak, hw_proc[1], hw_proc[0],
              info["focal_median"], hw_img[1], hw_img[0], info["depth_median"], O / "ws", len(pts), args.conf_pct), flush=True)


def align(pred, mp):
    import loc_geom as G
    fit = G.fit_poses(pred[1:], mp)
    if fit is None:
        return None, 0
    s, R, t = fit
    moved = np.stack([G.move_pose(s, R, t, p) for p in pred[1:]])
    err = np.linalg.norm(moved[:, :3, 3] - mp[:, :3, 3], axis=1)
    keep = err <= max(2.0 * float(np.median(err)), 1e-12)
    if 3 <= int(keep.sum()) < len(keep):
        fit = G.fit_poses(pred[1:][keep], mp[keep])
        if fit is not None:
            s, R, t = fit
    return G.move_pose(s, R, t, pred[0]), int(keep.sum())


def localize(args, scene, O, refs, queries):
    import torch
    work = O / "wat3r"
    if not (work / "map.npz").exists():
        raise SystemExit("no Wat3R map at %s, run --stage map on sia and fetch it with fetch_maps.sh" % work)
    X = np.load(work / "map.npz")
    info = json.load(open(work / "map_info.json"))
    mnames = [str(x) for x in X["names"]]
    if mnames != list(refs):
        raise SystemExit("the map frames of the Wat3R map differ from the split of this scene")
    mposes = np.asarray(X["c2w"], dtype=np.float64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(dev)
    images = scene / "images"
    mimg = preprocess([images / r for r in mnames])
    gd = torch.from_numpy(describe(model, mimg, dev)).to(dev)
    k = min(args.retrieval, len(mnames))
    forward(model, torch.cat([mimg[:1], mimg[:k]]), dev, need_depth=False)
    describe(model, mimg[:1], dev)
    sync()
    est, secs, used = {}, {}, []
    for q in queries:
        sync()
        t0 = time.perf_counter()
        qi = preprocess([images / q])
        top = torch.topk(gd @ torch.from_numpy(describe(model, qi, dev)[0]).to(dev), k).indices.tolist()
        out = forward(model, torch.cat([qi, mimg[top]]), dev, need_depth=False)
        pose, n_used = align(out["c2w"], mposes[top])
        sync()
        secs[q] = time.perf_counter() - t0
        if pose is not None:
            est[q] = pose
            used.append(n_used)
    dname = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    peak = float(torch.cuda.max_memory_allocated(dev) / 2 ** 30) if dev.type == "cuda" else 0.0
    print("[wat3r] localized %d of %d queries on %s | batch 1: Wat3R descriptor of the query, retrieval of %d map frames, one Wat3R pass over the "
          "query and them, similarity of their predicted poses onto the map (%.1f frames kept on average) | %.3f s per query, p95 %.3f s, peak %.1f GiB" % (
              len(est), len(queries), dname, k, float(np.mean(used)) if used else 0.0, float(np.mean(list(secs.values()))),
              float(np.percentile(list(secs.values()), 95)), peak), flush=True)
    meta = dict(frames=info["frames"], seconds=info["seconds"], host=info["host"], device_map=info.get("device"), weights=info.get("weights"))
    extra = dict(stage="loc", device=dname, peak_gib=peak, retrieval=k,
                 timing="batch 1, model loaded and warmed up before the clock, map frames preprocessed and described in memory")
    return est, secs, mnames, mposes, meta, extra


def score(args, scene, O, v, queries, mnames, mposes, est, secs, map_meta, extra, label):
    import loc_geom as G
    ref = str(args.ref or scene / "ref.json")
    rn, rp = G.read_poses(ref)
    got = G.transfer_poses(rn, rp, mnames, mposes, queries)
    if got is None:
        raise SystemExit("the reference shares fewer than 3 frames with the Wat3R map")
    _, fit = got
    meta_p = ref[:-5] + "_meta.json" if ref.endswith(".json") else ref
    dref = float(json.load(open(meta_p))["depth_median"])
    den = float(fit["scale"]) * dref
    lg = G.transfer_poses_local(rn, rp, mnames, mposes, queries, args.ref_local)
    lv = G.validate_transfer_local(rn, rp, mnames, mposes, args.ref_local)
    if lg is None or lv is None:
        raise SystemExit("fewer than %d map frames in common with the reference" % (args.ref_local + 1))
    ref_q, lf = lg
    ht, hr = 100.0 * np.asarray(lv["et"]) / den, np.asarray(lv["er"])
    rows = []
    for q in queries:
        sec = float(secs.get(q, 0.0))
        if q in est and q in ref_q:
            dt, dr = G.motion(est[q], ref_q[q])
            rows.append(dict(t=100.0 * dt / den, r=dr, ok=True, sec=sec, pose=np.asarray(est[q]).tolist()))
        else:
            rows.append(dict(t=float("inf"), r=180.0, ok=False, sec=sec, pose=None))
    t = np.array([r["t"] for r in rows])
    a = np.array([r["r"] for r in rows])
    fit_out = dict(n=fit["n"], scale=float(fit["scale"]), depth_ref=dref, depth_common=den,
                   holdout=dict(local=args.ref_local, n=len(lv["et"]), t_med=float(np.median(ht)), t_p95=float(np.percentile(ht, 95)), t_max=float(ht.max()),
                                r_med=float(np.median(hr)), r_p95=float(np.percentile(hr, 95)), r_max=float(hr.max())),
                   local=dict(k=args.ref_local, queries=len(ref_q), fallback=len(lf["fallback"])))
    sp = O / "loc" / "scores.json"
    old = json.load(open(sp)).get("gscpe") if sp.exists() else None
    per = dict(old.get("per_query") or {}) if old and old.get("names") == list(queries) else {}
    per[label] = rows
    res = dict(names=list(queries), frames=len(queries), skipped=0, depth_units=den, fit=fit_out, per_query=per, map=map_meta,
               reference=os.path.basename(ref)[:-5], **extra)
    json.dump({"gscpe": res}, open(sp, "w"), indent=1)
    print("[wat3r] %s %s: reference check on held out map frames %.2f %% / %.2f deg (median) | queries within (10 %%, 5 deg) %.1f, (5 %%, 5 deg) %.1f, "
          "(2 %%, 2 deg) %.1f | median %.2f %% / %.2f deg | %.2f s per query | %s" % (
              v, label, fit_out["holdout"]["t_med"], fit_out["holdout"]["r_med"], 100 * np.mean((t <= 10) & (a <= 5)), 100 * np.mean((t <= 5) & (a <= 5)),
              100 * np.mean((t <= 2) & (a <= 2)), np.median(t), np.median(a), float(np.mean([r["sec"] for r in rows])), sp), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="map", choices=("map", "loc"))
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--conf_pct", type=float, default=50.0)
    ap.add_argument("--max_points", type=int, default=2000000)
    ap.add_argument("--chunk", type=int, default=0, help="map frames per Wat3R pass (its training uses 2 to 12 frames), 0 for one pass over all")
    ap.add_argument("--overlap", type=int, default=6, help="--chunk: frames shared by consecutive windows, the similarity that joins them")
    ap.add_argument("--retrieval", type=int, default=10)
    ap.add_argument("--ref", default=None, help="reference poses (default SCENE/ref.json)")
    ap.add_argument("--ref_local", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="localize only the first N queries (a quick check), 0 for all")
    ap.add_argument("--fixed_split", action="store_true", help="map frames from SCENE/train_files.txt, queries the test_files of SCENE/split.json (run_pamir.sh)")
    args = ap.parse_args()
    scene = Path(args.scene).resolve()
    v = scene.name
    tag = "" if v == "video1" else "_" + v
    names = sorted(x for x in os.listdir(scene / "images") if x.lower().endswith((".jpg", ".jpeg", ".png")))
    if args.fixed_split:
        O = Path(args.out).resolve() / ("wat3r_%s_fixed_moved" % v)
        refs = [l.strip() for l in open(scene / "train_files.txt") if l.strip()]
        queries = sorted(json.load(open(scene / "split.json"))["test_files"])
        if not set(refs) <= set(names) or not set(queries) <= set(names) or set(refs) & set(queries):
            raise SystemExit("train_files.txt and the test_files of split.json must be disjoint frames of %s/images" % scene)
    else:
        O = Path(args.out).resolve() / ("wat3r%s_hold%db%dw5_moved" % (tag, args.hold, args.block))
        refs, queries = split(names, args.hold, args.block)
    (O / "loc").mkdir(parents=True, exist_ok=True)
    print("[wat3r] %s: %d frames, %d map frames, %d queries, stage %s" % (v, len(names), len(refs), len(queries), args.stage), flush=True)
    if args.stage == "map":
        build_map(args, scene, O, refs, queries)
        return
    if args.limit > 0:
        queries = queries[:args.limit]
        print("[wat3r] quick check: the first %d queries only" % len(queries), flush=True)
    est, secs, mnames, mposes, meta, extra = localize(args, scene, O, refs, queries)
    score(args, scene, O, v, queries, mnames, mposes, est, secs, meta, extra, "wat3r: retrieval, Wat3R relative pose")


if __name__ == "__main__":
    main()
