"""Compact localization table in the form of the paper, for the end of a run.

    python tools/final_table.py [OUT] [--glomap DIR] [--pamir DIR]

OUT holds the Barbados runs (GS-CPE split, reference GLUEMAP), DIR of --glomap the same estimates scored against GLOMAP by
tools/rescore.py (default OUT_glomap when it exists), DIR of --pamir the Pamir runs of run_pamir.sh and run_wat3r.sh (default
the env PAMIR_OUT). Models from the env MODELS (default v20 v20post splatt3r wat3r hloc), rows without scores are left
out, the models of the env RUN_MODELS without any score are named. One line per method and path: recall within 5 % and
5 deg, median RTE (percent of the reference depth moved into the map) and RRE (deg), failed queries, frames per second,
then the recall per scene.
"""
import argparse
import json
import os
import sys
import textwrap

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_table as PT

NAME = {"v20": "Swimm3R (ours)", "v20post": "Swimm3R + post hoc", "v20sia": "Swimm3R (sia map)", "splatt3r": "Splatt3R-Public",
        "splatt3r_v20map": "Splatt3R-Public, our map", "splatt3r_ft": "Splatt3R-FT-old", "wat3r": "Wat3R", "hloc": "hloc"}
PATH = {"fast + check, TensorRT encoder": "fast, TRT", "coarse: render, match, PnP": "render, PnP",
        "coarse: render with the query's water, match, PnP": "render qw, PnP", "wat3r: retrieval, Wat3R relative pose": "rel. pose",
        "hloc": "SfM, PnP"}
ORDER = ["v20", "v20post", "v20sia", "splatt3r", "splatt3r_v20map", "splatt3r_ft", "wat3r", "hloc"]
DEFAULT_MODELS = "v20 v20post splatt3r wat3r hloc"


def pamir(pdir, models, scene="pamir_a"):
    rows, refchk = {}, {}
    for m in models:
        try:
            g = json.load(open(os.path.join(pdir, "%s_%s_fixed_moved" % (m, scene), "loc", "scores.json"))).get("gscpe")
        except Exception:
            continue
        if not g:
            continue
        names = list(g.get("names") or [])
        s2 = [i for i, n in enumerate(names) if os.path.basename(n).startswith("1")]
        s1 = [i for i in range(len(names)) if i not in set(s2)]
        h = (g.get("fit") or {}).get("holdout")
        if h:
            refchk[m] = (h.get("t_med"), h.get("r_med"))
        for lab in (g.get("per_query") or {}):
            if lab not in PT.ROWS:
                continue
            d = {}
            for key, idx in (("s1", s1), ("s2", s2)):
                e = PT.errors(g, lab, idx) if idx else None
                if e is not None:
                    d[key] = PT.stats(*e)
            if d:
                rows[(m, lab)] = d
    return rows, refchk


def cell(x, spec, w, mark=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-".rjust(w - 1) + " "
    return (spec % x).rjust(w - 1) + ("*" if mark else " ")


def best(values, high):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if len(v) < 2:
        return None
    return max(v) if high else min(v)


def block(title, heads, widths):
    w = sum(widths) + len(widths) - 1
    return " | " + title[:w].ljust(w), " | " + " ".join(h.rjust(x - 1) + " " for h, x in zip(heads, widths))


def wrap(text, width):
    return textwrap.fill(text, width=width, initial_indent=" ", subsequent_indent="   ")


def render(barbados=None, glomap=None, pamir_rows=None, pamir_ref=None, videos=PT.VIDEOS, missing=()):
    btab = {(r["model"], r["label"]): r for r in (barbados or {}).get("table", [])}
    gtab = {(r["model"], r["label"]): r for r in (glomap or {}).get("table", [])}
    prow = pamir_rows or {}
    keys = sorted(set(btab) | set(prow), key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else len(ORDER), list(PT.ROWS).index(k[1])))
    if not keys:
        return " [table] no scores found" + ("" if not missing else " for " + ", ".join(NAME.get(m, m) for m in missing))
    fin = lambda x: x is not None and np.isfinite(x)
    B0 = lambda k, s: (btab[k]["pooled"].get(s) if k in btab else None)
    B = lambda k, s: (None if s == "rre" and not fin(B0(k, "rte")) else B0(k, s))
    G = lambda k: (gtab[k]["pooled"]["r5_5"] if k in gtab else None)
    P0 = lambda k, grp, s: ((prow.get(k) or {}).get(grp) or {}).get(s)
    P = lambda k, grp, s: (None if s == "rre" and not fin(P0(k, grp, "rte")) else P0(k, grp, s))
    hb = dict(r5=best([B(k, "r5_5") for k in keys], True), rte=best([B(k, "rte") for k in keys], False),
              rre=best([B(k, "rre") for k in keys], False), fps=best([B(k, "fps") for k in keys], True), g=best([G(k) for k in keys], True),
              p5=best([P(k, "s2", "r5_5") for k in keys], True), prte=best([P(k, "s2", "rte") for k in keys], False),
              prre=best([P(k, "s2", "rre") for k in keys], False))
    nb = max([r["pooled"]["n"] for r in btab.values()] or [0])
    ng = max([r["pooled"]["n"] for r in gtab.values()] or [0])
    np2 = max([(d.get("s2") or {}).get("n", 0) for d in prow.values()] or [0])
    np1 = max([(d.get("s1") or {}).get("n", 0) for d in prow.values()] or [0])
    has_b, has_g, has_p = bool(btab), bool(gtab), bool(prow)
    label = lambda k: "%-19s %-14s" % (NAME.get(k[0], k[0])[:19], PATH.get(k[1], PT.ROWS.get(k[1], k[1]))[:14])
    WB, WG, WP = (6, 6, 6, 5, 6), (6,), (6, 6, 6)
    h1, h2 = " " + " " * 34, " " + "%-19s %-14s" % ("Method", "Path")
    if has_b:
        x = block("Barbados, %d queries, %s" % (nb, "GLOMAP" if barbados.get("reference", "").startswith("GLOMAP") else "GLUEMAP"),
                  ("5/5", "RTE %", "RRE", "fail", "FPS"), WB)
        h1, h2 = h1 + x[0], h2 + x[1]
    if has_g:
        x = block("GLOMAP", ("5/5",), WG)
        h1, h2 = h1 + x[0], h2 + x[1]
    if has_p:
        x = block("Pamir s2, %d queries" % np2, ("5/5", "RTE %", "RRE"), WP)
        h1, h2 = h1 + x[0], h2 + x[1]
    title = " Localization: recall at 5 % / 5 deg, median RTE (% of depth) and RRE (deg)"
    W = max(len(h1), len(h2), len(title) + 1)
    L = ["=" * W, title, "-" * W, h1, h2, "-" * W]
    for k in keys:
        s = " " + label(k)
        if has_b:
            s += " | " + " ".join((cell(B(k, "r5_5"), "%.1f", WB[0], B(k, "r5_5") == hb["r5"]), cell(B(k, "rte"), "%.2f", WB[1], B(k, "rte") == hb["rte"]),
                                   cell(B(k, "rre"), "%.2f", WB[2], B(k, "rre") == hb["rre"]), cell(B(k, "fails"), "%d", WB[3]),
                                   cell(B(k, "fps"), "%.2f", WB[4], B(k, "fps") == hb["fps"])))
        if has_g:
            s += " | " + cell(G(k), "%.1f", WG[0], G(k) == hb["g"])
        if has_p:
            s += " | " + " ".join((cell(P(k, "s2", "r5_5"), "%.1f", WP[0], P(k, "s2", "r5_5") == hb["p5"]),
                                   cell(P(k, "s2", "rte"), "%.2f", WP[1], P(k, "s2", "rte") == hb["prte"]),
                                   cell(P(k, "s2", "rre"), "%.2f", WP[2], P(k, "s2", "rre") == hb["prre"])))
        L.append(s)
    cols = [v.replace("video", "v") for v in videos] if has_b else []
    if has_p and np1 > 0:
        cols.append("Pamir s1")
    if cols:
        L.append("-" * W)
        L.append(" " + "%-34s" % "5/5 recall per scene" + " | " + " ".join(x.rjust(8) + " " for x in cols))
        for k in keys:
            vals = [btab[k]["per"].get(v, {}).get("r5_5") if k in btab else None for v in videos] if has_b else []
            if has_p and np1 > 0:
                vals.append(P(k, "s1", "r5_5"))
            L.append(" " + label(k) + " | " + " ".join(cell(x, "%.1f", 9) for x in vals))
    L.append("-" * W)
    notes = ["* best in column, fail = queries without a pose (counted as misses), - = no score, or the median falls on a query without a pose, FPS = 1 / mean seconds per query on this device."]
    if has_b:
        notes.append("Barbados: GS-CPE split of videos %s, reference moved into each map by a similarity on the 10 nearest map frames." % " ".join(
            v.replace("video", "") for v in videos))
        worst = {}
        for (m, v), (t, r) in (barbados.get("refchk") or {}).items():
            if t is not None and r is not None:
                a, b = worst.get(m, (0.0, 0.0))
                worst[m] = (max(a, t), max(b, r))
        if worst:
            notes.append("Reference against held out map frames, worst video: " + ", ".join(
                "%s %.1f %% / %.1f deg" % (NAME.get(m, m), t, r) for m, (t, r) in sorted(worst.items(), key=lambda x: ORDER.index(x[0]) if x[0] in ORDER else 99)) + ".")
        part = sorted({r["model"] for r in btab.values() if not r["complete"]})
        if part:
            notes.append("Not all videos: " + ", ".join("%s (no %s)" % (NAME.get(m, m), " ".join(
                v.replace("video", "v") for v in videos if not any(v in r["per"] for r in btab.values() if r["model"] == m))) for m in part) + ".")
    if has_g:
        notes.append("GLOMAP: the same estimates against the SIFT reference (tools/rescore.py), the %d queries it registers." % ng)
    if has_p:
        notes.append("Pamir: session 1 is mapped, s2 = %d queries of session 2%s, SIFT reference." % (np2, ", s1 = %d held out frames of session 1" % np1 if np1 else ""))
        if pamir_ref:
            notes.append("Pamir reference against held out map frames: " + ", ".join(
                "%s %.1f %% / %.1f deg" % (NAME.get(m, m), t, r) for m, (t, r) in pamir_ref.items() if t is not None and r is not None) + ".")
    if missing:
        notes.append("No scores: " + ", ".join(NAME.get(m, m) for m in missing) + ".")
    L += [wrap(x, W) for x in notes]
    L.append("=" * W)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--glomap", default=None)
    ap.add_argument("--pamir", default=os.environ.get("PAMIR_OUT") or None)
    args = ap.parse_args()
    models = os.environ.get("MODELS", DEFAULT_MODELS).split()
    barb = glom = None
    if args.out:
        barb = PT.collect(args.out, models, PT.VIDEOS, "moved", PT.WIN, with_ci=False)
        gd = args.glomap or args.out.rstrip("/") + "_glomap"
        if os.path.isdir(gd):
            glom = PT.collect(gd, models, PT.VIDEOS, "moved", PT.WIN, with_ci=False)
    prow, pref = pamir(args.pamir, models) if args.pamir and os.path.isdir(args.pamir) else ({}, {})
    have = {r["model"] for r in (barb or {}).get("table", [])} | {m for m, _ in prow}
    miss = [m for m in os.environ.get("RUN_MODELS", "").split() if m not in have]
    print(render(barb, glom, prow, pref, PT.VIDEOS, miss))


if __name__ == "__main__":
    main()
