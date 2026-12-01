import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loc_geom as G
import rel_table as RT

RUNS = {"swimm3r": ("Swimm3R (Ours)", "out_v27", "v27post", "anchor", None),
        "splatt3r_ws": ("Splatt3R + WS", "out_s3rws", "s3rws", "anchor_s3rff", None),
        "3rgs_ws": ("3R-GS + WS", "out_s3rws", "s3rws", "anchor_r3ws", "overrides/r3ws/%s/poses.json")}
LABELS = (("anchors, PnP only, TensorRT encoder", "trt_anchor_pnp"), ("anchors, PnP only", "anchor_pnp"))
VIDEOS = ("video1", "video2", "video3", "video4")
REL = (1, 2, 5)


def load(key, v):
    label, od, m, otag, poses = RUNS[key]
    tag = "" if v == "video1" else "_" + v
    p = os.path.join(od, "%s%s_%s_hold12b3w5_moved" % (m, tag, otag), "loc", "gscpe.json")
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    for lab, k in LABELS:
        if lab in (d.get("per_query") or {}):
            row = next((r for r in d.get("rows", []) if r.get("label") == lab), {})
            st = ((d.get("fast") or {}).get(k) or {}).get("stages") or {}
            mdir = os.path.join(od, "map_%s%s_hold12b3w5" % (m, tag))
            if poses and os.path.isfile(poses % v):
                pj = json.load(open(poses % v))
                mnames = sorted(pj)
                mc2w = np.array([pj[n] for n in mnames], dtype=np.float64)
            else:
                mnames, mc2w = RT.map_poses(mdir)
            other = {l2: [x["sec"] for x in d["per_query"][l2][2:] if x.get("sec") is not None] for l2, _ in LABELS if l2 in d["per_query"]}
            return dict(q=d["per_query"][lab], names=d.get("names") or [], row=row, stages=st, label=lab, mnames=mnames, mc2w=mc2w, secs=other,
                        trt=(d.get("fast") or {}).get("trt"), device=d.get("device"), anchors=(d.get("fast") or {}).get("anchors"))
    return None


def main():
    keys = [k for k in (sys.argv[1:] or list(RUNS)) if k in RUNS]
    print("Barbados, render free relocalization on this device (query: TensorRT encoder, tokens matched to the landmarks of the map, PnP; no render, "
          "no decoder), every query of the 1:3 split; recall RELATIVE to the nearest map frame against the GLUEMAP reference (data/videoN/ref.json), "
          "translation in percent of the reference depth, rotation in degrees")
    print("%-16s %-7s | %4s | %6s %8s | %8s %8s %8s | %-17s | %8s %8s | %s" % ("map", "video", "n", "FPS", "ms med", "encoder", "match", "PnP", "rel recall 1/2/5",
                                                                     "FPS TRT", "FPS torch", "row"))
    dump = {}
    for k in keys:
        secs, recs_all, allsec = [], [], {}
        for v in VIDEOS:
            r = load(k, v)
            if r is None:
                print("%-16s %-7s | missing" % (RUNS[k][0], v))
                continue
            rn, rp = G.read_poses(os.path.join("data", v, "ref.json"))
            ref = {n: np.asarray(p, dtype=np.float64) for n, p in zip(rn, rp)}
            meta = os.path.join("data", v, "ref_meta.json")
            depth = float(json.load(open(meta)).get("depth_median", 1.0)) if os.path.isfile(meta) else 1.0
            recs = RT.scores(r["q"], r["names"], r["mnames"], r["mc2w"], ref, depth, 10, 1)
            s = RT.summary(recs)
            recs_all += recs
            sec = [x["sec"] for x in r["q"][2:] if x.get("sec") is not None]
            secs += sec
            st = r["stages"]
            fps = 1.0 / max(float(np.mean(sec)), 1e-9) if sec else float("nan")
            fb = {l2: (1.0 / max(float(np.mean(x)), 1e-9) if x else float("nan")) for l2, x in r["secs"].items()}
            for l2, x in r["secs"].items():
                allsec.setdefault(l2, []).extend(x)
            print("%-16s %-7s | %4d | %6.2f %8.1f | %8.1f %8.1f %8.1f | %5.1f %5.1f %5.1f | %8.2f %8.2f | %s" % (
                RUNS[k][0], v, s["n"], fps, 1000 * float(np.median(sec)) if sec else float("nan"), 1000 * st.get("encoder", float("nan")),
                1000 * st.get("tokens", float("nan")), 1000 * st.get("pnp", float("nan")), s["both_1"], s["both_2"], s["both_5"],
                fb.get(LABELS[0][0], float("nan")), fb.get(LABELS[1][0], float("nan")), r["label"]))
            dump.setdefault(k, {})[v] = dict(fps=fps, ms_median=1000 * float(np.median(sec)) if sec else None, stages=st, rel=[s["both_%d" % t] for t in REL],
                                             anchors=r["anchors"], trt=r["trt"], device=r["device"])
        if secs:
            s = RT.summary(recs_all)
            fps = 1.0 / max(float(np.mean(secs)), 1e-9)
            print("%-16s %-7s | %4d | %6.2f %8.1f | %26s | %5.1f %5.1f %5.1f |" % (RUNS[k][0], "pooled", s["n"], fps, 1000 * float(np.median(secs)), "",
                                                                                 s["both_1"], s["both_2"], s["both_5"]))
            fpl = {l2: 1.0 / max(float(np.mean(x)), 1e-9) for l2, x in allsec.items() if x}
            dump.setdefault(k, {})["pooled"] = dict(fps=fps, ms_median=1000 * float(np.median(secs)), rel=[s["both_%d" % t] for t in REL],
                                                    fps_trt=fpl.get(LABELS[0][0]), fps_torch=fpl.get(LABELS[1][0]))
            print("%-16s %-7s | pooled FPS with the TensorRT encoder %s, with the PyTorch encoder %s" % (
                RUNS[k][0], "", "%.2f" % fpl[LABELS[0][0]] if LABELS[0][0] in fpl else "-", "%.2f" % fpl[LABELS[1][0]] if LABELS[1][0] in fpl else "-"))
    json.dump(dump, open("anchor_table.json", "w"), indent=1, default=float)
    sh = lambda x: "-" if x is None else "%.2f" % x
    print("In short: FPS pooled over all queries per map (TensorRT / PyTorch encoder), " + ", ".join(
        "%s %s / %s" % (RUNS[k][0], sh(dump[k]["pooled"].get("fps_trt")), sh(dump[k]["pooled"].get("fps_torch"))) for k in keys if "pooled" in dump.get(k, {})))
    print("details: anchor_table.json")


if __name__ == "__main__":
    main()
