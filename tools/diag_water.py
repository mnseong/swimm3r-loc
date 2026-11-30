"""Render against query, model by model: the reference check of the GS-CPE runs (render at the reference pose of every query against the
query: LPIPS and PSNR with the map's water and, for a map with a medium field, with the water fitted to the query), the matches and
inliers of render, match, PnP, and the recall of the render rows.

    python tools/diag_water.py out_pamir_v2c15 out_pamir_w
"""
import json
import os
import sys

ROWS = ("coarse: render, match, PnP", "coarse: render with the query's water, match, PnP")
for out in sys.argv[1:]:
    for dp, _, fs in sorted(os.walk(out)):
        if "gscpe.json" not in fs:
            continue
        g = json.load(open(os.path.join(dp, "gscpe.json")))
        rc = g.get("reference_check") or {}
        st = g.get("stages") or {}
        wr = g.get("water_render") or {}
        name = os.path.relpath(dp, out)
        print("== %s/%s" % (out, name))
        print("   render at the reference pose against the query: LPIPS %s, PSNR %s (map water) | LPIPS %s, PSNR %s (water fitted to the query)" % (
            "%.4f" % rc["lpips"] if rc.get("lpips") is not None else "-", "%.2f" % rc["psnr"] if rc.get("psnr") is not None else "-",
            "%.4f" % rc["lpips_query_water"] if rc.get("lpips_query_water") is not None else "-",
            "%.2f" % rc["psnr_query_water"] if rc.get("psnr_query_water") is not None else "-"))
        print("   render, match, PnP: %.0f inliers of %.0f matches per query (map water)%s" % (
            st.get("inliers", float("nan")), st.get("matches", float("nan")),
            " | %.0f inliers of %.0f (query water), fit %.3f s per pass" % (wr["inliers"], wr["matches"], wr["fit_seconds"]) if wr else ""))
        for r in g.get("rows") or []:
            if r.get("label") in ROWS:
                acc = r.get("acc") or []
                print("   %-50s 10/5 %s 5/5 %s 2/2 %s 1/1 %s | fails %s" % (r["label"], *["%.1f" % x for x in acc[:4]], r.get("fails")))
