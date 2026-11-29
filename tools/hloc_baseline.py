"""hloc baseline on the localization split of run.sh (HOLD=12 BLOCK=3 HOLD_MAP=moved), in three stages.

all (default, needs pycolmap): an SfM map of the map frames from SuperPoint and LightGlue (COLMAP incremental mapping through
pycolmap, one camera), NetVLAD retrieval of the 10 nearest map frames for every query, SuperPoint and LightGlue matches to them
and PnP with RANSAC (hloc localize_sfm).
map (needs pycolmap): builds that SfM map, or reuses the one an earlier run left in the same folder, and exports it for a device
without pycolmap: hloc/map_export.npz (registered map frames, their poses, the 3D point of every keypoint), hloc/map_info.json
(camera, mapping seconds and host) and the SuperPoint and NetVLAD features of the map frames alone (hloc/features_map.h5,
hloc/global_map.h5). tools/pack_hloc.py packs these four files for fetch_maps.sh.
loc (no pycolmap needed, the Orin): reads that export and localizes the queries one by one (batch 1), with the models loaded and
warmed up before the clock starts and the map features held in memory: NetVLAD of the query, retrieval of the 10 nearest map
frames, SuperPoint, LightGlue to each of them, the 2D to 3D correspondences of hloc pose_from_cluster, keypoints undistorted with
the map camera, PnP with RANSAC of OpenCV and the refit of our own runs (loc_geom.solve_pnp) at the same pixel threshold.
Every stage scores exactly as the render based runs: the reference poses (REF, GLUEMAP) moved into the hloc map by a similarity on
the 10 map frames nearest to the query, translation in percent of the reference depth moved into the map. Writes
OUT/hloc<_videoN>_hold12b3w5_moved/loc/scores.json in the form tools/paper_table.py reads.

    python tools/hloc_baseline.py --scene data/video1 --out out_v20 [--stage all|map|loc]
"""
import argparse
import json
import os
import socket
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loc_geom as G

EXPORT = ("map_export.npz", "map_info.json", "features_map.h5", "global_map.h5")


def split(names, hold, block):
    c = (hold - block) // 2
    n = len(names)
    keep = []
    for i in range(1, n + 1):
        r = (i - 1) % hold
        h = (i % hold == 0) if block == 1 else (c <= r < c + block)
        if i == 1 or i == n or (block > 1 and i - r + hold - 1 > n):
            h = False
        if not h:
            keep.append(names[i - 1])
    return keep, [x for x in names if x not in set(keep)]


def c2w_of(cfw):
    m = cfw.matrix() if hasattr(cfw, "matrix") else np.concatenate([cfw.rotation.matrix(), np.asarray(cfw.translation).reshape(3, 1)], 1)
    m = np.asarray(m, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def image_pose(img):
    cfw = img.cam_from_world() if callable(getattr(img, "cam_from_world", None)) else img.cam_from_world
    return c2w_of(cfw)


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def colmap_stub():
    try:
        import pycolmap
        return pycolmap is None
    except ImportError:
        pass
    m = types.ModuleType("pycolmap")
    m.__version__ = "dev"

    class Missing:
        def __init__(self, *a, **k):
            raise RuntimeError("pycolmap is not installed here, only the loc stage of hloc_baseline.py runs on this machine")

    def attr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Missing

    m.__getattr__ = attr
    sys.modules["pycolmap"] = m
    return True


def camera_model_name(cam):
    m = getattr(cam, "model", None)
    return getattr(m, "name", None) or getattr(cam, "model_name", None) or str(m).split(".")[-1]


def camera_matrix(model, params):
    p = [float(x) for x in params]
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        K = np.array([[p[0], 0.0, p[1]], [0.0, p[0], p[2]], [0.0, 0.0, 1.0]])
        d = {"SIMPLE_PINHOLE": [], "SIMPLE_RADIAL": p[3:4], "RADIAL": p[3:5]}[model]
    elif model in ("PINHOLE", "OPENCV"):
        K = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]])
        d = [] if model == "PINHOLE" else p[4:8]
    else:
        raise SystemExit("camera model %s of the hloc map is not handled by the loc stage" % model)
    dist = np.zeros(4)
    dist[:len(d)] = d
    return K, dist


def undistort(p2d, K, dist):
    p2d = np.asarray(p2d, dtype=np.float64)
    if not np.any(dist):
        return p2d
    import cv2
    return cv2.undistortPoints(p2d.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def copy_h5(src, dst, names):
    import h5py
    with h5py.File(str(src), "r") as a, h5py.File(str(dst), "w") as b:
        for n in names:
            a.copy(a[n], b, name=n)


def build_map(args, O, work, images, refs, reuse):
    import pycolmap
    from hloc import extract_features, match_features, pairs_from_exhaustive, reconstruction
    fconf = extract_features.confs[args.features]
    mconf = match_features.confs[args.matcher]
    rconf = extract_features.confs["netvlad"]
    feats, matches = work / "features.h5", work / "matches.h5"
    gdesc = work / (rconf["output"] + ".h5")
    sfm = work / "sfm"
    if reuse and (sfm / "images.bin").exists() and feats.exists() and gdesc.exists():
        best = None
        for p in [sfm] + sorted((sfm / "models").glob("*")):
            if (p / "images.bin").exists():
                m = pycolmap.Reconstruction(str(p))
                if best is None or len(m.images) > len(best[1].images):
                    best = (p, m)
        prev = O / "loc" / "scores.json"
        pm = json.load(open(prev))["gscpe"]["map"] if prev.exists() else {}
        if pm.get("registered") is not None and int(pm["registered"]) != len(best[1].images):
            raise SystemExit("the SfM model in %s has %d images, the earlier run registered %d, not reusing it" % (best[0], len(best[1].images), pm["registered"]))
        t_map = float(pm.get("seconds", float("nan")))
        print("[hloc] map: reusing the SfM map of the earlier run in %s (built in %.0f s)" % (best[0], t_map), flush=True)
        return best[1], t_map, feats, matches, gdesc
    sfm_pairs = work / "pairs_map.txt"
    t0 = time.time()
    extract_features.main(fconf, images, image_list=refs, feature_path=feats)
    pairs_from_exhaustive.main(sfm_pairs, image_list=refs)
    match_features.main(mconf, sfm_pairs, features=feats, matches=matches)
    gdesc = extract_features.main(rconf, images, export_dir=work, image_list=refs)
    model = reconstruction.main(sfm, images, sfm_pairs, feats, matches, image_list=refs, camera_mode=pycolmap.CameraMode.SINGLE)
    return model, time.time() - t0, feats, matches, gdesc


def export_map(args, model, work, refs, feats, gdesc, t_map):
    imgs = sorted(model.images.values(), key=lambda im: im.name)
    names = [im.name for im in imgs]
    ids, offs = [], [0]
    for im in imgs:
        a = np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D], dtype=np.int64)
        ids.append(a)
        offs.append(offs[-1] + len(a))
    pids = np.array(sorted(int(i) for i in model.points3D.keys()), dtype=np.int64)
    xyz = np.stack([np.asarray(model.points3D[int(i)].xyz, dtype=np.float64) for i in pids])
    np.savez(work / EXPORT[0], names=np.array(names), c2w=np.stack([image_pose(im) for im in imgs]), kp_point_ids=np.concatenate(ids),
             kp_offsets=np.array(offs, dtype=np.int64), point_ids=pids, point_xyz=xyz)
    cam = next(iter(model.cameras.values()))
    info = dict(frames=len(refs), registered=len(names), points=int(len(pids)), seconds=float(t_map), host=socket.gethostname(),
                camera=dict(model=camera_model_name(cam), params=[float(x) for x in cam.params], width=int(cam.width), height=int(cam.height)),
                camera_str=str(cam), features=args.features, matcher=args.matcher, refs=list(refs))
    json.dump(info, open(work / EXPORT[1], "w"), indent=1)
    copy_h5(feats, work / EXPORT[2], refs)
    copy_h5(gdesc, work / EXPORT[3], refs)
    size = sum(os.path.getsize(work / x) for x in EXPORT)
    print("[hloc] export: %d registered map frames, %d points, camera %s, %.0f MB in %s" % (
        len(names), len(pids), info["camera"]["model"], size / 1e6, work), flush=True)


def score(args, scene, O, v, queries, refs, mnames, mposes, est, secs, map_meta, extra):
    rn, rp = G.read_poses(str(args.ref or scene / "ref.json"))
    got = G.transfer_poses(rn, rp, mnames, mposes, queries)
    if got is None:
        raise SystemExit("the reference shares fewer than 3 frames with the hloc map")
    _, fit = got
    meta_p = str(args.ref or scene / "ref.json")
    meta_p = meta_p[:-5] + "_meta.json" if meta_p.endswith(".json") else meta_p
    if not os.path.exists(meta_p):
        raise SystemExit("no %s with the median reference depth, the one denominator of the table" % meta_p)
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
    res = dict(names=list(queries), frames=len(queries), skipped=0, depth_units=den, fit=fit_out, per_query={"hloc": rows},
               map=map_meta, features=args.features, matcher=args.matcher, retrieval=args.retrieval, **extra)
    json.dump({"gscpe": res}, open(O / "loc" / "scores.json", "w"), indent=1)
    print("[hloc] %s: reference check on held out map frames %.2f %% / %.2f deg (median) | queries within (10 %%, 5 deg) %.1f, (5 %%, 5 deg) %.1f, "
          "(2 %%, 2 deg) %.1f | median %.2f %% / %.2f deg | %.2f s per query | %s" % (
              v, fit_out["holdout"]["t_med"], fit_out["holdout"]["r_med"], 100 * np.mean((t <= 10) & (a <= 5)), 100 * np.mean((t <= 5) & (a <= 5)),
              100 * np.mean((t <= 2) & (a <= 2)), np.median(t), np.median(a), float(np.mean([r["sec"] for r in rows])), O / "loc" / "scores.json"), flush=True)


def localize_colmap(args, model, work, images, refs, queries, feats, matches, gdesc):
    import pycolmap
    from hloc import extract_features, match_features, pairs_from_retrieval
    from hloc.localize_sfm import QueryLocalizer, pose_from_cluster
    fconf = extract_features.confs[args.features]
    mconf = match_features.confs[args.matcher]
    rconf = extract_features.confs["netvlad"]
    reg = {img.name: image_pose(img) for img in model.images.values()}
    cam = next(iter(model.cameras.values()))
    loc_pairs = work / "pairs_loc.txt"
    t1 = time.time()
    sync()
    extract_features.main(rconf, images, export_dir=work, image_list=queries, overwrite=False)
    pairs_from_retrieval.main(gdesc, loc_pairs, num_matched=args.retrieval, query_list=queries, db_list=[r for r in refs if r in reg])
    extract_features.main(fconf, images, image_list=queries, feature_path=feats, overwrite=False)
    match_features.main(mconf, loc_pairs, features=feats, matches=matches, overwrite=False)
    sync()
    t_front = time.time() - t1
    pairs = {}
    for line in open(loc_pairs):
        q, r = line.split()
        pairs.setdefault(q, []).append(r)
    localizer = QueryLocalizer(model, {"estimation": {"ransac": {"max_error": args.ransac_px}},
                                       "refinement": {"refine_focal_length": False, "refine_extra_params": False}})
    est, pnp_sec = {}, {}
    for q in queries:
        ids = [model.find_image_with_name(r).image_id for r in pairs.get(q, []) if model.find_image_with_name(r) is not None]
        t2 = time.time()
        ret = None
        if ids:
            try:
                ret, _ = pose_from_cluster(localizer, q, cam, ids, feats, matches)
            except Exception as e:
                print("[hloc] %s failed: %s" % (q, e), flush=True)
        pnp_sec[q] = time.time() - t2
        if ret is not None and ret.get("success", True):
            if "cam_from_world" in ret:
                est[q] = c2w_of(ret["cam_from_world"])
            elif "qvec" in ret:
                est[q] = c2w_of(pycolmap.Rigid3d(pycolmap.Rotation3d(np.roll(np.asarray(ret["qvec"]), -1)), np.asarray(ret["tvec"])))
    per_front = t_front / max(len(queries), 1)
    print("[hloc] localized %d of %d queries | front end %.3f s per query (NetVLAD, SuperPoint, LightGlue to %d map frames, batched), PnP %.3f s per query" % (
        len(est), len(queries), per_front, args.retrieval, float(np.mean(list(pnp_sec.values()))) if pnp_sec else 0.0), flush=True)
    secs = {q: per_front + pnp_sec.get(q, 0.0) for q in queries}
    mnames = [r for r in refs if r in reg]
    return est, secs, mnames, np.stack([reg[r] for r in mnames]), str(cam)


def localize_export(args, O, work, images, refs, queries):
    stub = colmap_stub()
    import h5py
    import torch
    from hloc import extract_features, extractors, match_features, matchers
    from hloc.utils.base_model import dynamic_load
    need = [work / x for x in EXPORT]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit("no exported hloc map at %s, fetch it with fetch_maps.sh or run --stage map where pycolmap is installed" % miss[0])
    X = np.load(need[0], allow_pickle=False)
    info = json.load(open(need[1]))
    if info.get("refs") and list(info["refs"]) != list(refs):
        raise SystemExit("the map frames of the exported hloc map differ from the split of this scene")
    mnames = [str(x) for x in X["names"]]
    mposes = np.asarray(X["c2w"], dtype=np.float64)
    offs, kid = X["kp_offsets"], X["kp_point_ids"]
    kp3d = {n: kid[offs[i]:offs[i + 1]] for i, n in enumerate(mnames)}
    row = {int(p): i for i, p in enumerate(X["point_ids"])}
    xyz = np.asarray(X["point_xyz"], dtype=np.float64)
    K, dist = camera_matrix(info["camera"]["model"], info["camera"]["params"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fconf = extract_features.confs[args.features]
    mconf = match_features.confs[args.matcher]
    rconf = extract_features.confs["netvlad"]
    sp = dynamic_load(extractors, fconf["model"]["name"])(fconf["model"]).eval().to(dev)
    nv = dynamic_load(extractors, rconf["model"]["name"])(rconf["model"]).eval().to(dev)
    lg = dynamic_load(matchers, mconf["model"]["name"])(mconf["model"]).eval().to(dev)
    with h5py.File(str(need[2]), "r") as fd:
        dbf = {n: {k: torch.from_numpy(fd[n][k].__array__()).float().to(dev) for k in fd[n].keys()} for n in mnames}
    with h5py.File(str(need[3]), "r") as fd:
        dbg = torch.from_numpy(np.stack([fd[n]["global_descriptor"].__array__() for n in mnames])).float().to(dev)

    def features(model, conf, name):
        data = extract_features.ImageDataset(images, conf["preprocessing"], [name])[0]
        img = torch.from_numpy(data["image"])[None].to(dev)
        pred = {k: v[0].cpu().numpy() for k, v in model({"image": img}).items()}
        osz = np.asarray(data["original_size"])
        pred["image_size"] = osz
        if "keypoints" in pred:
            sc = (osz / np.array(img.shape[-2:][::-1])).astype(np.float32)
            pred["keypoints"] = (pred["keypoints"] + 0.5) * sc[None] - 0.5
        return {k: (x.astype(np.float16) if x.dtype == np.float32 else x) for k, x in pred.items()}

    def match(fq, name):
        data = {k + "0": torch.from_numpy(np.asarray(x)).float()[None].to(dev) for k, x in fq.items()}
        data["image0"] = torch.empty((1, 1) + tuple(int(s) for s in fq["image_size"])[::-1], device=dev)
        for k, x in dbf[name].items():
            data[k + "1"] = x[None]
        data["image1"] = torch.empty((1, 1) + tuple(int(s) for s in dbf[name]["image_size"].tolist())[::-1], device=dev)
        m = lg(data)["matches0"][0].cpu().short().numpy()
        i = np.where(m != -1)[0]
        return np.stack([i, m[i]], -1)

    def retrieve(gq):
        s = dbg @ torch.from_numpy(np.asarray(gq)).float().to(dev)
        s = torch.where(s < 0, torch.full_like(s, float("-inf")), s)
        top = torch.topk(s, min(args.retrieval, len(mnames)))
        return [mnames[i] for i, x in zip(top.indices.tolist(), top.values.tolist()) if np.isfinite(x)]

    est, secs, fronts, pnps = {}, {}, [], []
    with torch.no_grad():
        w = features(sp, fconf, mnames[0])
        features(nv, rconf, mnames[0])
        match(w, mnames[min(1, len(mnames) - 1)])
        sync()
        for q in queries:
            sync()
            t0 = time.perf_counter()
            ids = retrieve(features(nv, rconf, q)["global_descriptor"])
            fq = features(sp, fconf, q)
            ms = {r: match(fq, r) for r in ids}
            sync()
            t1 = time.perf_counter()
            kpq = fq["keypoints"].copy()
            kpq += np.float16(0.5)
            seen = {}
            for r in ids:
                pid = kp3d[r]
                if not (pid != -1).any():
                    continue
                m = ms[r]
                m = m[pid[m[:, 1]] != -1]
                for i, j in m:
                    lst = seen.setdefault(int(i), [])
                    p = int(pid[j])
                    if p not in lst:
                        lst.append(p)
            qi = [i for i in seen for _ in seen[i]]
            pi = [p for i in seen for p in seen[i]]
            ret = None
            if len(qi) >= 6:
                ret = G.solve_pnp(xyz[[row[p] for p in pi]], undistort(kpq[qi].astype(np.float64), K, dist), K, args.ransac_px, iters=args.ransac_iters)
            t2 = time.perf_counter()
            if ret is not None:
                est[q] = ret["c2w"]
            fronts.append(t1 - t0)
            pnps.append(t2 - t1)
            secs[q] = t2 - t0
    dname = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print("[hloc] localized %d of %d queries on %s | batch 1: front end %.3f s per query (NetVLAD, retrieval, SuperPoint, LightGlue to %d map frames), "
          "PnP %.3f s per query, p95 of the whole %.3f s%s" % (
              len(est), len(queries), dname, float(np.mean(fronts)), args.retrieval, float(np.mean(pnps)),
              float(np.percentile(list(secs.values()), 95)), ", pycolmap absent (stub)" if stub else ""), flush=True)
    meta = dict(frames=info["frames"], registered=info["registered"], points=info["points"], seconds=info["seconds"], host=info["host"],
                camera=info["camera_str"])
    extra = dict(stage="loc", device=dname, timing="batch 1, models loaded and warmed up before the clock, map features in memory",
                 pnp="OpenCV RANSAC SQPNP with the refit of loc_geom.solve_pnp, %.0f px" % args.ransac_px)
    return est, secs, mnames, mposes, meta, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=("all", "map", "loc"))
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--ref", default=None, help="reference poses (default SCENE/ref.json)")
    ap.add_argument("--ref_local", type=int, default=10)
    ap.add_argument("--retrieval", type=int, default=10)
    ap.add_argument("--features", default="superpoint_max")
    ap.add_argument("--matcher", default="superpoint+lightglue")
    ap.add_argument("--ransac_px", type=float, default=12.0)
    ap.add_argument("--ransac_iters", type=int, default=10000)
    args = ap.parse_args()
    scene = Path(args.scene).resolve()
    v = scene.name
    tag = "" if v == "video1" else "_" + v
    O = Path(args.out).resolve() / ("hloc%s_hold%db%dw5_moved" % (tag, args.hold, args.block))
    work = O / "hloc"
    (O / "loc").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    images = scene / "images"
    names = sorted(x for x in os.listdir(images) if x.lower().endswith((".jpg", ".jpeg", ".png")))
    refs, queries = split(names, args.hold, args.block)
    print("[hloc] %s: %d frames, %d map frames, %d queries (%d consecutive of every %d, first and last mapped), stage %s" % (
        v, len(names), len(refs), len(queries), args.block, args.hold, args.stage), flush=True)
    if args.stage == "loc":
        est, secs, mnames, mposes, meta, extra = localize_export(args, O, work, images, refs, queries)
        score(args, scene, O, v, queries, refs, mnames, mposes, est, secs, meta, extra)
        return
    model, t_map, feats, matches, gdesc = build_map(args, O, work, images, refs, reuse=args.stage == "map")
    print("[hloc] map: %d of %d map frames registered, %d points, %.0f s" % (len(model.images), len(refs), model.num_points3D(), t_map), flush=True)
    if args.stage == "map":
        export_map(args, model, work, refs, feats, gdesc, t_map)
        return
    est, secs, mnames, mposes, cam = localize_colmap(args, model, work, images, refs, queries, feats, matches, gdesc)
    meta = dict(frames=len(refs), registered=len(mnames), points=int(model.num_points3D()), seconds=t_map, camera=cam, host=socket.gethostname())
    score(args, scene, O, v, queries, refs, mnames, mposes, est, secs, meta, dict(stage="all"))


if __name__ == "__main__":
    main()
