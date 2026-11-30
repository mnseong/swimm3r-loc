import json
import os
import sys

import numpy as np

OUT = {"v27post": "out_v27", "s3rws": "out_s3rws"}
NAMES = {"v27post": "Swimm3R v27 + post hoc", "s3rws": "Splatt3R-Public + WaterSplatting"}
LABELS = ("fast + check, TensorRT encoder", "fast + check (decoder when it fails)")
VIDEOS = ("video1", "video2", "video3", "video4")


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
    t = np.array([x["t"] if x.get("ok", True) else np.inf for x in q], dtype=np.float64)
    r = np.array([x["r"] if x.get("ok", True) else 180.0 for x in q], dtype=np.float64)
    return dict(n=len(q), r5=100.0 * float(np.mean((t <= 5) & (r <= 5))), r2=100.0 * float(np.mean((t <= 2) & (r <= 2))),
                t=float(np.median(t)), r=float(np.median(r)), fails=int(sum(1 for x in q if not x.get("ok", True))))


models = sys.argv[1:] or ["v27post", "s3rws"]
print("Barbados fast path only (fast + check, TensorRT encoder), GLUEMAP common reference, GS-CPE split; recall within 5 % of depth and 5 deg, within 2 % and 2 deg")
print("%-34s %-7s | %4s | %6s %6s | %7s %7s | %6s %5s | %s" % ("model", "video", "n", "5/5", "2/2", "RTE %", "RRE deg", "s", "FPS", "no pose"))
for m in models:
    allq, secs = [], []
    for v in VIDEOS:
        q, row, lab = load(m, v)
        if q is None:
            print("%-34s %-7s | missing %s" % (NAMES.get(m, m), v, lab))
            continue
        s = stats(q)
        allq += q
        if row.get("s_mean") is not None:
            secs.append((row["s_mean"], s["n"]))
        print("%-34s %-7s | %4d | %6.1f %6.1f | %7.2f %7.2f | %6.3f %5.2f | %d" % (NAMES.get(m, m), v, s["n"], s["r5"], s["r2"], s["t"], s["r"],
              row.get("s_mean") or float("nan"), row.get("fps") or float("nan"), s["fails"]))
    if allq:
        s = stats(allq)
        sm = sum(a * n for a, n in secs) / max(sum(n for _, n in secs), 1) if secs else float("nan")
        print("%-34s %-7s | %4d | %6.1f %6.1f | %7.2f %7.2f | %6.3f %5.2f | %d" % (NAMES.get(m, m), "pooled", s["n"], s["r5"], s["r2"], s["t"], s["r"], sm,
              1.0 / sm if sm == sm and sm > 0 else float("nan"), s["fails"]))
