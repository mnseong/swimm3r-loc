"""Pack the exported hloc map of one scene (tools/hloc_baseline.py --stage map) for another device. The archive puts the four
export files below the folder given as the second argument, relative to the repository root, so fetch_maps.sh (tar -xf in the
root of another checkout) leaves them where run_hloc.sh looks for them.

    python tools/pack_hloc.py /data/runs/hloc_bench/out/hloc_video2_hold12b3w5_moved out_v20/hloc_video2_hold12b3w5_moved maps/out_v20__hloc_video2_hold12b3w5_moved.tar
"""
import os
import sys
import tarfile

EXPORT = ("map_export.npz", "map_info.json", "features_map.h5", "global_map.h5")

src, arc, dst = sys.argv[1:4]
files = [os.path.join(src, "hloc", n) for n in EXPORT]
miss = [f for f in files if not os.path.isfile(f)]
if miss:
    raise SystemExit("no exported hloc map, first missing file %s (run tools/hloc_baseline.py --stage map)" % miss[0])
if os.path.isabs(arc) or ".." in arc.split(os.sep):
    raise SystemExit("the folder in the archive must be relative to the repository root: %s" % arc)
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
with tarfile.open(dst, "w") as tf:
    for f, n in zip(files, EXPORT):
        tf.add(f, arcname=os.path.join(arc, "hloc", n), recursive=False)
print("[pack] %s: %d files, %.0f MB -> %s (unpacks to %s/hloc)" % (src, len(files), sum(os.path.getsize(f) for f in files) / 1e6, dst, arc))
