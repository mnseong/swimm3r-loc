import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loc_geom as G

OUT = {"v27post": "out_v27", "s3rws": "out_s3rws"}
NAMES = {"v27post": "Swimm3R v27 + post hoc", "s3rws": "Splatt3R-Public + WaterSplatting"}
LABELS = ("fast + check, TensorRT encoder", "fast + check (decoder when it fails)")
VIDEOS = ("video1", "video2", "video3", "video4")

THR = (1, 2, 5, 10, 15)


def load(m, v):
    tag = "" if v == "video1" else "_" + v
    p = os.path.join(OUT.get(m, "out_" + m), "%s%s_hold12b3w5_moved" % (m, tag), "loc", "gscpe.json")
    if not os.path.isfile(p):
        return None, None, p
    d = json.load(open(p))
    for lab in LABELS:
        if lab in (d.get("per_query") or {}):
            return d["per_query"][lab], d, lab
    return None, None, p


def map_poses(mdir):
    lite = os.path.join(mdir, "scene_lite.npz")
    if os.path.isfile(lite):
        z = np.load(lite)
        return [str(x) for x in z["names"]], np.asarray(z["c2w"], dtype=np.float64)
    import map_pose_check as MPC
    n, c, _ = MPC.load_map(os.path.join(mdir, "scene.pkl"))
    return n, c


def fnum(n):
    return int(os.path.splitext(os.path.basename(n))[0])


def scores(q, names, mnames, mc2w, ref, depth, k_fit, anchors):
    mp = dict(zip(mnames, mc2w))
    keep = [n for n in mnames if n in ref]
    knum = np.array([fnum(n) for n in keep])
    kref = np.stack([ref[n] for n in keep])
    out = []
    for j, n in enumerate(names):
        rec = dict(name=n, ok=False, t=np.inf, r=180.0)
        x = q[j] if j < len(q) else None
        if x is None or not x.get("ok", True) or x.get("pose") is None or n not in ref:
            out.append(rec)
            continue
        E = np.asarray(x["pose"], dtype=np.float64)
        Q = ref[n]
        near = np.argsort(np.linalg.norm(kref[:, :3, 3] - Q[:3, 3], axis=1))[:k_fit]
        fit = G.fit_poses(np.stack([mp[keep[i]] for i in near]), kref[near])
        if fit is None:
            out.append(rec)
            continue
        s = fit[0]
        order = np.argsort(np.abs(knum - fnum(n)) + 1e-3 * (knum > fnum(n)))[:anchors]
        ts, rs = [], []
        for i in order:
            M = mp[keep[i]]
            Rf = kref[i]
            Re = G.ortho(M[:3, :3]).T @ G.ortho(E[:3, :3])
            Rr = G.ortho(Rf[:3, :3]).T @ G.ortho(Q[:3, :3])
            te = s * (G.ortho(M[:3, :3]).T @ (E[:3, 3] - M[:3, 3]))
            tr = G.ortho(Rf[:3, :3]).T @ (Q[:3, 3] - Rf[:3, 3])
            rs.append(G.angle(Re, Rr))
            ts.append(100.0 * float(np.linalg.norm(te - tr)) / depth)
        rec.update(ok=True, t=float(np.mean(ts)), r=float(np.mean(rs)), anchors=[keep[i] for i in order],
                   gap=[int(abs(knum[i] - fnum(n))) for i in order])
        out.append(rec)
    return out


def summary(recs):
    ok = np.array([r["ok"] for r in recs])
    t = np.array([r["t"] for r in recs], dtype=np.float64)
    r = np.array([r["r"] for r in recs], dtype=np.float64)
    s = dict(n=len(recs), fails=int((~ok).sum()), rte=float(np.median(t)), rre=float(np.median(r)),
             ate=float(np.sqrt(np.mean(np.square(t[ok])))) if ok.any() else float("nan"))
    for k in THR:
        s["both_%d" % k] = 100.0 * float(np.mean((t <= k) & (r <= k)))
        s["rot_%d" % k] = 100.0 * float(np.mean(r <= k))
    return s


def main():
    ap = argparse.ArgumentParser(description="Relative relocalization scores of the saved fast path estimates: the pose of each query relative to its "
                                             "nearest map frame(s) in the map, against the same relative pose in the reference (map free relocalization "
                                             "style), so the error of the map frame itself cancels")
    ap.add_argument("models", nargs="*", default=["v27post", "s3rws"])
    ap.add_argument("--anchors", type=int, default=1, help="map frames nearest in frame number to the query, errors averaged over them")
    ap.add_argument("--k_fit", type=int, default=10, help="map frames nearest in the reference whose similarity gives the map scale")
    ap.add_argument("--ref_name", default="ref.json")
    a = ap.parse_args()
    print("Barbados, fast path estimates saved by run_fast_post.sh, scored RELATIVE to the nearest map frame (%d anchor%s): rotation error of the "
          "query to anchor rotation, translation error of the query to anchor offset in percent of the reference depth (map offset scaled by the "
          "similarity on the %d nearest map frames); reference %s" % (a.anchors, "" if a.anchors == 1 else "s averaged", a.k_fit, a.ref_name))
    print("%-34s %-7s | %4s %3s | %-29s | %-29s | %6s %6s %6s" % ("model", "video", "n", "nop", "recall 1/2/5/10/15", "rotation only 1/2/5/10/15",
                                                                  "RTE %", "RRE", "ATE %"))
    dump = {}
    for m in a.models:
        allr = []
        for v in VIDEOS:
            q, d, lab = load(m, v)
            if q is None:
                print("%-34s %-7s | missing %s" % (NAMES.get(m, m), v, lab))
                continue
            tag = "" if v == "video1" else "_" + v
            od = OUT.get(m, "out_" + m)
            names = d.get("names") or []
            mdir = os.path.join(od, "map_%s%s_hold12b3w5" % (m, tag))
            mnames, mc2w = map_poses(mdir)
            rn, rp = G.read_poses(os.path.join("data", v, a.ref_name))
            ref = {n: np.asarray(p, dtype=np.float64) for n, p in zip(rn, rp)}
            meta = os.path.join("data", v, a.ref_name[:-5] + "_meta.json")
            depth = float(json.load(open(meta)).get("depth_median", 1.0)) if os.path.isfile(meta) else 1.0
            recs = scores(q, names, mnames, mc2w, ref, depth, a.k_fit, a.anchors)
            s = summary(recs)
            allr += recs
            dump.setdefault(m, {})[v] = dict(summary=s, queries=recs)
            print("%-34s %-7s | %4d %3d | %s | %s | %6.2f %6.2f %6.2f" % (NAMES.get(m, m), v, s["n"], s["fails"], " ".join("%5.1f" % s["both_%d" % k] for k in THR),
                                                                        " ".join("%5.1f" % s["rot_%d" % k] for k in THR), s["rte"], s["rre"], s["ate"]))
        if allr:
            s = summary(allr)
            dump.setdefault(m, {})["pooled"] = dict(summary=s)
            print("%-34s %-7s | %4d %3d | %s | %s | %6.2f %6.2f %6.2f" % (NAMES.get(m, m), "pooled", s["n"], s["fails"], " ".join("%5.1f" % s["both_%d" % k] for k in THR),
                                                                        " ".join("%5.1f" % s["rot_%d" % k] for k in THR), s["rte"], s["rre"], s["ate"]))
    json.dump(dump, open("rel_table.json", "w"), indent=1, default=float)
    print("per query errors: rel_table.json")


if __name__ == "__main__":
    main()
