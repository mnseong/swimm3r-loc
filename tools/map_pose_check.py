"""Poses of Stage 1 maps against a reference, for diagnosis only (the reference never enters a method).

python tools/map_pose_check.py --ref data/video4/ref.json --out check.json "label=path/to/scene.pkl" ["label=..."]

Per map: the shared focal (against --ref_focal when given), one similarity for the whole map, every frame placed by the pose aware
similarity of its --k nearest other map frames (what a query gets as its reference), and the relative rotation between frames
s apart in the coordinates of the first camera: its error, its size against the reference (gain along the reference axis), the
error split over the camera axes (x pitch, y yaw, z roll), and the baseline length against the reference.
"""
import argparse
import io
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import loc_geom as G


def load_map(path):
    if path.endswith(".npz"):
        z = np.load(path)
        f = float(z["focal"]) if "focal" in z else None
        return [str(x) for x in z["names"]], np.asarray(z["c2w"], dtype=np.float64), f
    import torch
    import mast3r.utils.path_to_dust3r
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    with open(path, "rb") as fh:
        sc = pickle.load(fh)
    names = [os.path.basename(x) for x in sc.img_paths]
    print("[posecheck] %s: cam2w stored as %s" % (path, sc.cam2w.dtype), flush=True)
    c2w = sc.cam2w.detach().cpu().numpy().astype(np.float64)
    try:
        f = float(np.median([float(k[0][0]) for k in sc.intrinsics]))
    except Exception:
        f = None
    return names, c2w, f


def rotvec(R):
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(v))
    th = float(np.arctan2(n, np.trace(R) - 1.0))
    return np.zeros(3) if n < 1e-12 else v / n * th


def rigid(P):
    P = np.array(P, dtype=np.float64)
    off = 0.0
    for i in range(len(P)):
        off = max(off, float(np.abs(P[i, :3, :3].T @ P[i, :3, :3] - np.eye(3)).max()))
        P[i, :3, :3] = G.ortho(P[i, :3, :3])
    return P, off


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()))


def check(names, c2w, ref, k, seps):
    keep = [i for i, n in enumerate(names) if n in ref]
    order = sorted(keep, key=lambda i: int(os.path.splitext(names[i])[0]))
    nm = [names[i] for i in order]
    M, off_m = rigid(c2w[order])
    Rf, off_r = rigid([ref[n] for n in nm])
    pm, pr = M[:, :3, 3], Rf[:, :3, 3]
    n = len(nm)
    out = dict(frames=n, off_orthonormal=dict(map=off_m, ref=off_r))
    s, R, t = G.similarity(pm, pr)
    res = np.linalg.norm((s * pm @ R.T + t) - pr, axis=1)
    out["global"] = dict(scale=float(s), centre=stats(res), rot_deg=stats([G.angle(R @ M[i, :3, :3], Rf[i, :3, :3]) for i in range(n)]))
    dref = np.linalg.norm(pr[:, None] - pr[None], axis=2)
    lt, lr, ls = [], [], []
    for i in range(n):
        j = np.argsort(dref[i])[1:k + 1]
        fit = G.fit_poses(M[j], Rf[j])
        if fit is None:
            continue
        moved = G.move_pose(*fit, M[i])
        dt, dr = G.motion(moved, Rf[i])
        lt.append(dt)
        lr.append(dr)
        ls.append(fit[0] / s)
    out["local"] = dict(k=k, centre=stats(lt), rot_deg=stats(lr), above_5_deg=float((np.array(lr) > 5.0).mean()),
                        scale_over_global=dict(p10=float(np.percentile(ls, 10)), median=float(np.median(ls)), p90=float(np.percentile(ls, 90))))
    out["relative"] = {}
    for sp in seps:
        if n <= sp:
            continue
        err, gain, comp, size_e, size_r, base = [], [], [], [], [], []
        for i in range(n - sp):
            j = i + sp
            Re = M[i, :3, :3].T @ M[j, :3, :3]
            Rr = Rf[i, :3, :3].T @ Rf[j, :3, :3]
            we, wr = rotvec(Re), rotvec(Rr)
            d = rotvec(Rr.T @ Re)
            err.append(np.degrees(np.linalg.norm(d)))
            comp.append(np.degrees(np.abs(d)))
            size_e.append(np.degrees(np.linalg.norm(we)))
            size_r.append(np.degrees(np.linalg.norm(wr)))
            if np.linalg.norm(wr) > np.radians(1.0):
                gain.append(float(we @ wr) / float(wr @ wr))
            br = float(np.linalg.norm(pr[j] - pr[i]))
            if br > 1e-9:
                base.append(s * float(np.linalg.norm(pm[j] - pm[i])) / br)
        comp = np.array(comp)
        out["relative"][str(sp)] = dict(pairs=len(err), err_deg=stats(err), size_sum_ratio=float(np.sum(size_e) / max(np.sum(size_r), 1e-12)),
                                        gain_median=float(np.median(gain)) if gain else None, gain_pairs=len(gain),
                                        axis_err_deg=dict(x=float(np.median(comp[:, 0])), y=float(np.median(comp[:, 1])), z=float(np.median(comp[:, 2]))),
                                        ref_size_deg=float(np.median(size_r)), baseline_ratio=float(np.median(base)) if base else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="+", help="label=scene.pkl (or a map.npz with names, c2w and focal)")
    ap.add_argument("--ref", required=True, help="reference poses (json with c2w per frame, or a COLMAP model folder)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seps", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--depth", type=float, default=None, help="reference depth, the centre residuals are also given in percent of it")
    ap.add_argument("--ref_focal", type=float, default=None, help="reference focal at the width of the maps, for the printed ratio only")
    args = ap.parse_args()
    rn, rp = G.read_poses(args.ref)
    ref = {n: p for n, p in zip(rn, rp)}
    depth = args.depth
    meta = args.ref[:-5] + "_meta.json" if args.ref.endswith(".json") else None
    if depth is None and meta and os.path.isfile(meta):
        depth = json.load(open(meta)).get("depth_median")
    res = {}
    for item in args.maps:
        label, path = item.split("=", 1)
        try:
            names, c2w, focal = load_map(path)
            r = check(names, c2w, ref, args.k, args.seps)
        except Exception as e:
            print("[posecheck] %s: %s: %s" % (label, type(e).__name__, e), flush=True)
            continue
        r["focal"] = focal
        res[label] = r
        pct = (lambda x: 100.0 * x / depth) if depth else (lambda x: float("nan"))
        g, l = r["global"], r["local"]
        msg = "[posecheck] %s | %d frames | focal %s" % (label, r["frames"], "-" if focal is None else "%.1f" % focal)
        if focal is not None and args.ref_focal:
            msg += " (%.3f of the reference %.1f)" % (focal / args.ref_focal, args.ref_focal)
        msg += " | one similarity: centre %.2f %% p90 %.2f %% of the depth, rotation %.2f p90 %.2f deg" % (
            pct(g["centre"]["median"]), pct(g["centre"]["p90"]), g["rot_deg"]["median"], g["rot_deg"]["p90"])
        msg += " | %d nearest frames: centre %.2f %% p90 %.2f %%, rotation %.2f p90 %.2f deg, above 5 deg %.2f, local scale p10 / p90 %.3f / %.3f" % (
            l["k"], pct(l["centre"]["median"]), pct(l["centre"]["p90"]), l["rot_deg"]["median"], l["rot_deg"]["p90"], l["above_5_deg"],
            l["scale_over_global"]["p10"], l["scale_over_global"]["p90"])
        msg += " | rotation blocks off orthonormal by %.1e (map) %.1e (reference) before the projection" % (r["off_orthonormal"]["map"], r["off_orthonormal"]["ref"])
        print(msg, flush=True)
        for sp, v in r["relative"].items():
            print("[posecheck] %s | frames %s apart (%d pairs, reference turn %.2f deg): relative rotation error %.2f p90 %.2f deg | turn over the reference: "
                  "sum %.3f, along the reference axis %s | error about x / y / z %.2f / %.2f / %.2f deg | baseline over the reference %s" % (
                      label, sp, v["pairs"], v["ref_size_deg"], v["err_deg"]["median"], v["err_deg"]["p90"], v["size_sum_ratio"],
                      "-" if v["gain_median"] is None else "%.3f (%d pairs above 1 deg)" % (v["gain_median"], v["gain_pairs"]),
                      v["axis_err_deg"]["x"], v["axis_err_deg"]["y"], v["axis_err_deg"]["z"],
                      "-" if v["baseline_ratio"] is None else "%.3f" % v["baseline_ratio"]), flush=True)
    if args.out:
        json.dump(dict(ref=args.ref, depth=depth, maps=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
