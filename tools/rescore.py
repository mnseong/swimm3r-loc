"""Score the stored localization estimates again against another reference, without localizing again.

For every model of MODELS and every video, the query poses stored in OUT/<model><_videoN>_hold12b3w5_moved/loc/scores.json (in the
frame of that model's own map) are compared with the reference data/videoN/ref_<REF>.json (its depth in ref_<REF>_meta.json), moved
into the map exactly as the benchmark does it: a pose aware similarity on the 10 map frames nearest to the query in the reference, one
denominator for every method from the similarity on all map frames. The map frame poses come from OUT/map_<model>..._hold12b3w5/scene.pkl
(hloc: its exported map). Before that, the stored reference data/videoN/ref.json is put through the same code and the stored errors
must come back, so a difference in the frame of the poses cannot pass unnoticed. Queries the new reference does not hold are left out.
Writes OUT_<REF>/<same folders>/loc/scores.json and the paper table there.

    python tools/rescore.py out_v20 glomap
"""
import io
import json
import os
import pickle
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import loc_geom as G

OUT, REF = sys.argv[1], sys.argv[2]
NEW = sys.argv[3] if len(sys.argv) > 3 else OUT.rstrip("/") + "_" + REF
K = int(os.environ.get("REF_LOCAL", "10"))
VIDEOS = os.environ.get("VIDEOS", "video1 video2 video3 video4").split()
MODELS = os.environ.get("MODELS", "v20 v20post splatt3r wat3r hloc").split()


def map_poses(model, tag):
    if model == "hloc":
        p = os.path.join(OUT, "hloc%s_hold12b3w5_moved" % tag, "hloc", "map_export.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        return [str(x) for x in z["names"]], np.asarray(z["c2w"], dtype=np.float64)
    if model == "wat3r":
        p = os.path.join(OUT, "wat3r%s_hold12b3w5_moved" % tag, "wat3r", "map.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        return [str(x) for x in z["names"]], np.asarray(z["c2w"], dtype=np.float64)
    p = os.path.join(OUT, "map_%s%s_hold12b3w5" % ({"v20sia": "v20post"}.get(model, model), tag), "scene.pkl")
    if not os.path.exists(p):
        return None
    import torch
    import mast3r.utils.path_to_dust3r  # noqa: F401
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    with open(p, "rb") as f:
        sc = pickle.load(f)
    return [os.path.basename(x) for x in sc.img_paths], sc.cam2w.detach().cpu().numpy().astype(np.float64)


def reference(video, name):
    p = os.path.join(ROOT, "data", video, name + ".json")
    rn, rp = G.read_poses(p)
    meta = json.load(open(p[:-5] + "_meta.json"))
    return list(rn), np.asarray(rp), float(meta["depth_median"])


def score(g, mn, mp, rn, rp, dref):
    names = list(g.get("names") or [])
    keep = [q for q in names if q in set(rn)]
    glob = G.transfer_poses(rn, rp, mn, mp, keep)
    lg = G.transfer_poses_local(rn, rp, mn, mp, keep, K)
    lv = G.validate_transfer_local(rn, rp, mn, mp, K)
    if glob is None or lg is None or lv is None:
        return None
    den = float(glob[1]["scale"]) * dref
    ref_q = lg[0]
    ht, hr = 100.0 * np.asarray(lv["et"]) / den, np.asarray(lv["er"])
    out = {}
    for lab, rows in (g.get("per_query") or {}).items():
        if len(rows) != len(names):
            continue
        new = []
        for q, r in zip(names, rows):
            if q not in ref_q:
                continue
            r = dict(r)
            if r.get("pose") is not None and r.get("ok", True):
                dt, dr = G.motion(np.asarray(r["pose"], dtype=np.float64), ref_q[q])
                r["t"], r["r"] = float(100.0 * dt / den), float(dr)
            else:
                r["t"], r["r"] = float("inf"), 180.0
            new.append(r)
        out[lab] = new
    fit = dict(g.get("fit") or {})
    fit.update(depth_ref=dref, depth_common=den, scale=float(glob[1]["scale"]), n=int(glob[1]["n"]),
               holdout=dict(local=K, n=len(lv["et"]), t_med=float(np.median(ht)), t_p95=float(np.percentile(ht, 95)), t_max=float(ht.max()),
                            r_med=float(np.median(hr)), r_p95=float(np.percentile(hr, 95)), r_max=float(hr.max())))
    return dict(g, names=[q for q in names if q in ref_q], frames=len([q for q in names if q in ref_q]), per_query=out, fit=fit,
                skipped=int(g.get("skipped") or 0) + len(names) - len([q for q in names if q in ref_q]), reference=REF)


print("[rescore] stored estimates of %s against the reference ref_%s, written to %s" % (OUT, REF, NEW), flush=True)
for m in MODELS:
    for v in VIDEOS:
        tag = "" if v == "video1" else "_" + v
        d = "%s%s_hold12b3w5_moved" % (m, tag)
        sp = os.path.join(OUT, d, "loc", "scores.json")
        if not os.path.exists(sp):
            continue
        g = json.load(open(sp)).get("gscpe")
        mpz = map_poses(m, tag)
        if g is None or mpz is None:
            print("[rescore] %s %s: no scores or no map poses, skipped" % (m, v), flush=True)
            continue
        mn, mp = mpz
        rn0, rp0, d0 = reference(v, "ref")
        chk = score(g, mn, mp, rn0, rp0, d0)
        worst = 0.0
        if chk is not None:
            for lab, rows in chk["per_query"].items():
                for a, b in zip(rows, (g["per_query"] or {}).get(lab) or []):
                    if np.isfinite(a["t"]) and np.isfinite(b.get("t", np.inf)):
                        worst = max(worst, abs(a["t"] - b["t"]), abs(a["r"] - b["r"]))
        if chk is None or worst > 1e-3:
            print("[rescore] %s %s: the stored errors do not come back with the stored reference (largest difference %s), skipped" % (
                m, v, "%.3g" % worst if chk is not None else "no fit"), flush=True)
            continue
        rn, rp, dref = reference(v, "ref_" + REF)
        new = score(g, mn, mp, rn, rp, dref)
        if new is None:
            print("[rescore] %s %s: the new reference shares too few frames with the map, skipped" % (m, v), flush=True)
            continue
        os.makedirs(os.path.join(NEW, d, "loc"), exist_ok=True)
        json.dump({"gscpe": new}, open(os.path.join(NEW, d, "loc", "scores.json"), "w"))
        h = new["fit"]["holdout"]
        print("[rescore] %s %s: check with the stored reference passed (largest difference %.1e); %d of %d queries scored, map frames against the new "
              "reference %.2f %% / %.2f deg median" % (m, v, worst, new["frames"], len(g.get("names") or []), h["t_med"], h["r_med"]), flush=True)
env = dict(os.environ, MODELS=" ".join(MODELS))
subprocess.run([sys.executable, os.path.join(HERE, "paper_table.py"), NEW, "moved"], env=env)
