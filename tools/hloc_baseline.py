"""hloc baseline on the localization split of run.sh (HOLD=12 BLOCK=3 HOLD_MAP=moved): an SfM map of the map frames from
SuperPoint and LightGlue (COLMAP incremental mapping through pycolmap, one camera), NetVLAD retrieval of the 10 nearest map
frames for every query, SuperPoint and LightGlue matches to them and PnP with RANSAC (hloc localize_sfm), scored exactly as the
render based runs: the reference poses (REF, GLUEMAP) moved into this SfM map by a similarity on the 10 map frames nearest to
the query, translation in percent of the reference depth moved into the map. Writes OUT/hloc<_videoN>_hold12b3w5_moved/loc/scores.json
in the form tools/paper_table.py reads.

    python tools/hloc_baseline.py --scene data/video1 --out out_v20
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loc_geom as G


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--ref", default=None, help="reference poses (default SCENE/ref.json)")
    ap.add_argument("--ref_local", type=int, default=10)
    ap.add_argument("--retrieval", type=int, default=10)
    ap.add_argument("--features", default="superpoint_max")
    ap.add_argument("--matcher", default="superpoint+lightglue")
    ap.add_argument("--ransac_px", type=float, default=12.0)
    args = ap.parse_args()
    import pycolmap
    from hloc import extract_features, match_features, pairs_from_exhaustive, pairs_from_retrieval, reconstruction
    from hloc.localize_sfm import QueryLocalizer, pose_from_cluster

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
    print("[hloc] %s: %d frames, %d map frames, %d queries (%d consecutive of every %d, first and last mapped), pycolmap %s" % (
        v, len(names), len(refs), len(queries), args.block, args.hold, pycolmap.__version__), flush=True)
    fconf = extract_features.confs[args.features]
    mconf = match_features.confs[args.matcher]
    rconf = extract_features.confs["netvlad"]
    feats, matches = work / "features.h5", work / "matches.h5"
    sfm_pairs, loc_pairs = work / "pairs_map.txt", work / "pairs_loc.txt"
    t0 = time.time()
    extract_features.main(fconf, images, image_list=refs, feature_path=feats)
    pairs_from_exhaustive.main(sfm_pairs, image_list=refs)
    match_features.main(mconf, sfm_pairs, features=feats, matches=matches)
    gdesc = extract_features.main(rconf, images, export_dir=work, image_list=refs)
    model = reconstruction.main(work / "sfm", images, sfm_pairs, feats, matches, image_list=refs, camera_mode=pycolmap.CameraMode.SINGLE)
    t_map = time.time() - t0
    reg = {img.name: image_pose(img) for img in model.images.values()}
    print("[hloc] map: %d of %d map frames registered, %d points, %.0f s" % (len(reg), len(refs), model.num_points3D(), t_map), flush=True)
    cam = next(iter(model.cameras.values()))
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
    rn, rp = G.read_poses(str(args.ref or scene / "ref.json"))
    mnames = [r for r in refs if r in reg]
    mposes = np.stack([reg[r] for r in mnames])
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
        sec = per_front + pnp_sec.get(q, 0.0)
        if q in est and q in ref_q:
            dt, dr = G.motion(est[q], ref_q[q])
            rows.append(dict(t=100.0 * dt / den, r=dr, ok=True, sec=sec, pose=est[q].tolist()))
        else:
            rows.append(dict(t=float("inf"), r=180.0, ok=False, sec=sec, pose=None))
    t = np.array([r["t"] for r in rows])
    a = np.array([r["r"] for r in rows])
    fit_out = dict(n=fit["n"], scale=float(fit["scale"]), depth_ref=dref, depth_common=den,
                   holdout=dict(local=args.ref_local, n=len(lv["et"]), t_med=float(np.median(ht)), t_p95=float(np.percentile(ht, 95)), t_max=float(ht.max()),
                                r_med=float(np.median(hr)), r_p95=float(np.percentile(hr, 95)), r_max=float(hr.max())),
                   local=dict(k=args.ref_local, queries=len(ref_q), fallback=len(lf["fallback"])))
    res = dict(names=list(queries), frames=len(queries), skipped=0, depth_units=den, fit=fit_out, per_query={"hloc": rows},
               map=dict(frames=len(refs), registered=len(reg), points=int(model.num_points3D()), seconds=t_map, camera=str(cam)),
               features=args.features, matcher=args.matcher, retrieval=args.retrieval)
    json.dump({"gscpe": res}, open(O / "loc" / "scores.json", "w"), indent=1)
    print("[hloc] %s: reference check on held out map frames %.2f %% / %.2f deg (median) | queries within (10 %%, 5 deg) %.1f, (5 %%, 5 deg) %.1f, "
          "(2 %%, 2 deg) %.1f | median %.2f %% / %.2f deg | %.2f s per query | %s" % (
              v, fit_out["holdout"]["t_med"], fit_out["holdout"]["r_med"], 100 * np.mean((t <= 10) & (a <= 5)), 100 * np.mean((t <= 5) & (a <= 5)),
              100 * np.mean((t <= 2) & (a <= 2)), np.median(t), np.median(a), float(np.mean([r["sec"] for r in rows])), O / "loc" / "scores.json"), flush=True)


if __name__ == "__main__":
    main()
