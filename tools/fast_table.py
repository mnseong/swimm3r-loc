import json
import os
import sys

import numpy as np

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
            row = next((r for r in d.get("rows", []) if r.get("label") == lab), {})
            return d["per_query"][lab], row, lab
    return None, None, p


def stats(q):
    ok = np.array([bool(x.get("ok", True)) for x in q])
    t = np.array([x["t"] if o else np.inf for x, o in zip(q, ok)], dtype=np.float64)
    r = np.array([x["r"] if o else 180.0 for x, o in zip(q, ok)], dtype=np.float64)
    out = dict(n=len(q), fails=int((~ok).sum()), rte=float(np.median(t)), rre=float(np.median(r)),
               ate=float(np.sqrt(np.mean(np.square(t[ok])))) if ok.any() else float("nan"),
               rte_mean=float(np.mean(t[ok])) if ok.any() else float("nan"), rre_mean=float(np.mean(r[ok])) if ok.any() else float("nan"))
    for k in THR:
        out["both_%d" % k] = 100.0 * float(np.mean((t <= k) & (r <= k)))
        out["rot_%d" % k] = 100.0 * float(np.mean(r <= k))
        out["trans_%d" % k] = 100.0 * float(np.mean(t <= k))
    return out


def line(name, v, s, sec):
    rec = " ".join("%5.1f" % s["both_%d" % k] for k in THR)
    rot = " ".join("%5.1f" % s["rot_%d" % k] for k in THR)
    fps = 1.0 / sec if sec == sec and sec > 0 else float("nan")
    return "%-34s %-7s | %4d %3d | %s | %s | %6.2f %6.2f %6.2f | %6.3f %5.2f" % (name, v, s["n"], s["fails"], rec, rot, s["rte"], s["rre"], s["ate"], sec, fps)


models = sys.argv[1:] or ["v27post", "s3rws"]
print("Barbados, fast path only (fast + check, TensorRT encoder), GLUEMAP common reference, GS-CPE split. RTE in percent of the reference depth, RRE in degrees.")
print("recall X: RTE <= X % and RRE <= X deg; rotation only: RRE <= X deg; a query without a pose is a miss. RTE and RRE are medians over all queries (a miss counts as")
print("infinite), ATE is the RMSE of RTE over the queries with a pose. s is the mean time per query after the warm up.")
print("%-34s %-7s | %4s %3s | %-29s | %-29s | %6s %6s %6s | %6s %5s" % ("model", "video", "n", "nop", "recall 1/2/5/10/15", "rotation only 1/2/5/10/15", "RTE %", "RRE", "ATE %", "s", "FPS"))
dump = {}
for m in models:
    allq, secs = [], []
    for v in VIDEOS:
        q, row, lab = load(m, v)
        if q is None:
            print("%-34s %-7s | missing %s" % (NAMES.get(m, m), v, lab))
            continue
        s = stats(q)
        sec = row.get("s_mean") if row.get("s_mean") is not None else float("nan")
        allq += q
        if sec == sec:
            secs.append((sec, s["n"]))
        dump.setdefault(m, {})[v] = dict(s, s_mean=sec, label=lab, per_query=[dict(t=x.get("t"), r=x.get("r"), ok=bool(x.get("ok", True)), sec=x.get("sec")) for x in q])
        print(line(NAMES.get(m, m), v, s, sec))
    if allq:
        s = stats(allq)
        sm = sum(a * n for a, n in secs) / max(sum(n for _, n in secs), 1) if secs else float("nan")
        dump.setdefault(m, {})["pooled"] = dict(s, s_mean=sm)
        print(line(NAMES.get(m, m), "pooled", s, sm))
json.dump(dump, open("fast_table.json", "w"), indent=1)
print("per query errors and every number above: fast_table.json")
