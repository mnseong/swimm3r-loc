"""Localization table in the form of the paper: per scene and pooled over all queries, median RTE (percent of the reference
depth moved into each map, one denominator for every method) and RRE (deg), recall at (10 %, 5 deg) and (5 %, 5 deg), the
(2 %, 2 deg) recall marked where the reference itself is not that precise, an ATE like RMSE of the translation error of the
localized queries, frames per second (1 / mean seconds per query), and a bootstrap 95 % interval over the queries.

    python tools/paper_table.py OUT [moved]

reads OUT/<model><_videoN>_hold12b3w<WIN>_<mode>/loc/scores.json (key gscpe, per query errors against the reference moved in
by a similarity on the nearest map frames) for the models of MODELS (env, default "v20 splatt3r_ft splatt3r hloc"), writes
OUT/paper_table_<mode>.txt, .csv and .json.
"""
import csv
import json
import os
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
MODE = sys.argv[2] if len(sys.argv) > 2 else "moved"
WIN = os.environ.get("WIN", "5")
VIDEOS = os.environ.get("VIDEOS", "video1 video2 video3 video4").split()
MODELS = os.environ.get("MODELS", "v20 splatt3r_ft splatt3r hloc").split()
NAMES = {"v20": "Swimm3R (ours, v20)", "splatt3r_ft": "Splatt3R-FT-old", "splatt3r": "Splatt3R-Public", "splatt3r_v20map": "Splatt3R-Public on Swimm3R map", "v20sia": "Swimm3R v20 (sia map, feed fwd)", "v20post": "Swimm3R v20 + post hoc", "hloc": "hloc (SuperPoint + LightGlue)", "wat3r": "Wat3R"}
ROWS = {"coarse: render, match, PnP": "render, match, PnP", "fast + check, TensorRT encoder": "fast path (TensorRT)", "hloc": "SfM map, retrieval, PnP", "wat3r: retrieval, Wat3R relative pose": "retrieval, feed forward relative pose", "coarse: render with the query's water, match, PnP": "render (query water), match, PnP"}
BOOT = int(os.environ.get("BOOT", "2000"))


def load(m, v):
    tag = "" if v == "video1" else "_" + v
    p = os.path.join(OUT, "%s%s_hold12b3w%s_%s" % (m, tag, WIN, MODE), "loc", "scores.json")
    try:
        return json.load(open(p)).get("gscpe")
    except Exception:
        return None


def errors(g, lab):
    rows = (g.get("per_query") or {}).get(lab)
    names = list(g.get("names") or [])
    if not rows or len(rows) != len(names):
        return None
    t = np.array([r["t"] if r.get("pose") is not None or r.get("ok", True) else np.inf for r in rows], dtype=np.float64)
    a = np.array([r["r"] if r.get("pose") is not None or r.get("ok", True) else 180.0 for r in rows], dtype=np.float64)
    ok = np.array([bool(r.get("ok", True)) and np.isfinite(r["t"]) for r in rows])
    sec = np.array([r["sec"] if r.get("sec") is not None else np.nan for r in rows], dtype=np.float64)
    return t, a, ok, sec


def stats(t, a, ok, sec):
    rec = lambda x, y: float(100.0 * np.mean((t <= x) & (a <= y)))
    fin = ok & np.isfinite(t)
    return dict(n=int(len(t)), fails=int((~ok).sum()), fps=float(1.0 / np.nanmean(sec)) if np.isfinite(sec).any() else None,
                rte=float(np.median(t)), rre=float(np.median(a)), r10_5=rec(10.0, 5.0), r5_5=rec(5.0, 5.0), r2_2=rec(2.0, 2.0),
                ate=float(np.sqrt(np.mean(t[fin] ** 2))) if fin.any() else None)


def boot(t, a, seed=0):
    rng = np.random.default_rng(seed)
    n = len(t)
    r55, rte, rre = [], [], []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        r55.append(100.0 * np.mean((t[i] <= 5.0) & (a[i] <= 5.0)))
        rte.append(np.median(t[i]))
        rre.append(np.median(a[i]))
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(r5_5=q(r55), rte=q(rte), rre=q(rre))


def f(x, spec, none="-"):
    return none if x is None or (isinstance(x, float) and not np.isfinite(x)) else spec % x


res, refchk, table = {}, {}, []
for m in MODELS:
    for v in VIDEOS:
        res[(m, v)] = load(m, v)
        h = ((res[(m, v)] or {}).get("fit") or {}).get("holdout")
        if h:
            refchk[(m, v)] = (h.get("t_med"), h.get("r_med"))
labs = {}
for m in MODELS:
    for v in VIDEOS:
        for lab in ((res[(m, v)] or {}).get("per_query") or {}):
            if lab in ROWS:
                labs.setdefault(m, [])
                if lab not in labs[m]:
                    labs[m].append(lab)
for m in MODELS:
    for lab in sorted(labs.get(m, []), key=list(ROWS).index):
        per, pool = {}, [[], [], [], []]
        for v in VIDEOS:
            g = res[(m, v)]
            e = errors(g, lab) if g else None
            if e is None:
                continue
            per[v] = stats(*e)
            for k in range(4):
                pool[k].append(e[k])
        if not per:
            continue
        P = [np.concatenate(x) for x in pool]
        row = dict(model=m, name=NAMES.get(m, m), method=ROWS[lab], label=lab, per=per, pooled=stats(*P), ci=boot(P[0], P[1]),
                   complete=len(per) == len(VIDEOS))
        table.append(row)
ref_t = [x[0] for x in refchk.values() if x[0] is not None]
ref_r = [x[1] for x in refchk.values() if x[1] is not None]
flag22 = bool(ref_t and ref_r and (max(ref_t) > 2.0 or max(ref_r) > 2.0))
REFNAME = {"glomap": "GLOMAP (SIFT, non deep)"}.get(next((g.get("reference") for g in res.values() if g and g.get("reference")), None), "GLUEMAP")
W = 150
L = ["=" * W,
     " Localization on Barbados videos %s, split of GS-CPE (3 of every 12 frames are queries, never mapped), reference %s moved into each map by a" % (", ".join(v.replace("video", "") for v in VIDEOS), REFNAME),
     " similarity on the 10 map frames nearest to the query, RTE in percent of the reference depth moved into that map (one denominator for every method),",
     " RRE in degrees, recall in percent of the queries, ATE = RMSE of the RTE of the localized queries, FPS = 1 / mean seconds per query on the device of the run",
     "-" * W,
     " %-30s %-24s | %-27s | %6s %6s %7s %7s %7s %7s %6s %5s | %-15s %-15s %-15s" % ("method", "", "per scene recall (5 %, 5 deg)", "FPS", "RTE %", "RRE deg",
                                                                                "10/5", "5/5", "2/2" + ("*" if flag22 else ""), "ATE %", "fail", "5/5 95% CI", "RTE 95% CI", "RRE 95% CI")]
for r in table:
    p, ci = r["pooled"], r["ci"]
    pv = " ".join(f(r["per"].get(v, {}).get("r5_5"), "%6.1f") for v in VIDEOS)
    L.append(" %-30s %-24s | %-27s | %6s %6s %7s %7s %7s %7s %6s %5d | %-15s %-15s %-15s%s" % (
        r["name"], r["method"], pv, f(p["fps"], "%6.2f"), f(p["rte"], "%6.2f"), f(p["rre"], "%7.2f"), f(p["r10_5"], "%7.1f"), f(p["r5_5"], "%7.1f"),
        f(p["r2_2"], "%7.1f"), f(p["ate"], "%6.2f"), p["fails"], "%.1f to %.1f" % tuple(ci["r5_5"]), "%.2f to %.2f" % tuple(ci["rte"]),
        "%.2f to %.2f" % tuple(ci["rre"]), "" if r["complete"] else "  (not all scenes)"))
L.append("-" * W)
L.append(" queries per scene: %s, pooled %d" % (", ".join("%s %s" % (v.replace("video", "v"), f(next((r["per"][v]["n"] for r in table if v in r["per"]), None), "%d")) for v in VIDEOS),
                                              max([r["pooled"]["n"] for r in table] or [0])))
for m in MODELS:
    hs = ["%s %s" % (v.replace("video", "v"), "-" if (m, v) not in refchk else "%.2f %% / %.2f deg" % refchk[(m, v)]) for v in VIDEOS]
    if any(not x.endswith("-") for x in hs):
        L.append(" reference precision, held out map frames of the %s map (median): %s" % (NAMES.get(m, m), ", ".join(hs)))
if flag22:
    L.append(" * the reference differs from the map frames by more than 2 % or 2 deg in some scenes, so the (2 %, 2 deg) recall is not resolved by the reference there")
missing = ["%s %s" % (NAMES.get(m, m), v) for m in MODELS for v in VIDEOS if res[(m, v)] is None]
if missing:
    L.append(" no scores for: " + ", ".join(missing))
L.append("=" * W)
text = "\n".join(L)
base = os.path.join(OUT, "paper_table_%s%s" % (MODE, "" if WIN == "5" else "_w" + WIN))
open(base + ".txt", "w").write(text + "\n")
json.dump(dict(rows=table, reference_precision={"%s %s" % k: v for k, v in refchk.items()}, flag_2_2=flag22), open(base + ".json", "w"), indent=1)
with open(base + ".csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["method", "path", "scene", "n", "fps", "rte_pct", "rre_deg", "recall_10_5", "recall_5_5", "recall_2_2", "ate_pct", "fails"])
    for r in table:
        for v, s in list(r["per"].items()) + [("pooled", r["pooled"])]:
            w.writerow([r["name"], r["method"], v, s["n"], s["fps"], s["rte"], s["rre"], s["r10_5"], s["r5_5"], s["r2_2"], s["ate"], s["fails"]])
print(text)
