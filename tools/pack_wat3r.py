"""Pack the Wat3R map of one scene (tools/wat3r_baseline.py --stage map) for the Orin: the map frame names, poses, intrinsics and
descriptors of wat3r/map.npz (the depth and confidence maps stay behind, localization does not read them) and map_info.json, below
the folder given as the second argument, relative to the repository root, so fetch_maps.sh leaves them where run_wat3r.sh looks.

    python tools/pack_wat3r.py out_v20/wat3r_video2_hold12b3w5_moved out_v20/wat3r_video2_hold12b3w5_moved packs/out_v20__wat3r_video2_hold12b3w5_moved.tar
"""
import io
import os
import sys
import tarfile

import numpy as np

src, arc, dst = sys.argv[1:4]
mp, info = os.path.join(src, "wat3r", "map.npz"), os.path.join(src, "wat3r", "map_info.json")
for f in (mp, info):
    if not os.path.isfile(f):
        raise SystemExit("no Wat3R map, missing %s (run tools/wat3r_baseline.py --stage map)" % f)
if os.path.isabs(arc) or ".." in arc.split(os.sep):
    raise SystemExit("the folder in the archive must be relative to the repository root: %s" % arc)
z = np.load(mp)
keep = {k: z[k] for k in ("names", "c2w", "K", "K_proc", "hw_proc", "hw_img", "gdesc") if k in z.files}
buf = io.BytesIO()
np.savez(buf, **keep)
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
with tarfile.open(dst, "w") as tf:
    ti = tarfile.TarInfo(os.path.join(arc, "wat3r", "map.npz"))
    ti.size = buf.tell()
    buf.seek(0)
    tf.addfile(ti, buf)
    tf.add(info, arcname=os.path.join(arc, "wat3r", "map_info.json"), recursive=False)
print("[pack] %s: %d map frames, %.1f MB -> %s (unpacks to %s/wat3r)" % (src, len(keep["names"]), os.path.getsize(dst) / 1e6, dst, arc))
