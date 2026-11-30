"""Pack a map folder of run.sh for another device: scene.pkl, the canonical views it reads (cache/canon_views, relative to the
repository root, as run.sh writes them), the images and the split and timing files; the pair cache and the depth exports are left
out. The archive keeps the path of the folder below the repository root, so tar -xf in the root of another checkout puts it where
run.sh looks for it and the mapping is skipped there.

    python tools/pack_map.py out_pamir_v2/map_v20_pamir_a_fixed maps/out_pamir_v2__map_v20_pamir_a_fixed.tar
"""
import os
import pickle
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mast3r.utils.path_to_dust3r  # noqa: E402,F401

lite = "--lite" in sys.argv[1:]
pos = [x for x in sys.argv[1:] if x != "--lite"]
src, dst = os.path.abspath(pos[0]), os.path.abspath(pos[1])
os.chdir(ROOT)
src = os.path.relpath(src, ROOT)
if lite:
    import io
    import numpy as np
    import torch
    import torch.storage
    torch.storage._load_from_bytes = lambda bb: torch.load(io.BytesIO(bb), map_location="cpu", weights_only=False)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import eval_gaussian_map as E
    sc = E.load_scene(src, torch.device("cpu"), clean_depth=True)
    lp = os.path.join(src, "scene_lite.npz")
    np.savez_compressed(lp, names=np.array(sc["names"]), imgs=(sc["imgs"].permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8),
                        depth=sc["depth"].numpy().astype(np.float16), conf=sc["conf"].numpy().astype(np.float16),
                        intr=sc["intr"].numpy().astype(np.float32), c2w=sc["c2w"].numpy().astype(np.float32), clean_depth=np.bool_(True))
    back = np.load(lp)
    rel = np.abs(back["depth"].astype(np.float32) - sc["depth"].numpy()) / np.maximum(np.abs(sc["depth"].numpy()), 1e-6)
    keep = [lp]
    for name in ("frames.txt", "split.json", "all.txt", "mapping_seconds", "mapping_host"):
        p = os.path.join(src, name)
        if os.path.isfile(p):
            keep.append(p)
    phd = os.path.join(src, "posthoc")
    if os.path.isdir(phd):
        keep += [os.path.join(phd, x) for x in sorted(os.listdir(phd))]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with tarfile.open(dst, "w") as tf:
        for p in keep:
            tf.add(p, arcname=p, recursive=False)
    size = sum(os.path.getsize(p) for p in keep)
    print(f"[pack] {src}: lite, {len(keep)} files, {len(sc['names'])} map frames, depth float16 max relative change {float(rel.max()):.1e}, "
          f"{size / 1e6:.0f} MB -> {dst}")
    raise SystemExit(0)
with open(os.path.join(src, "scene.pkl"), "rb") as f:
    scene = pickle.load(f)
canon = list(scene.canonical_paths or [])
bad = [p for p in canon if os.path.isabs(p) or not os.path.isfile(p)]
if bad:
    raise SystemExit(f"{len(bad)} canonical views are absolute or missing, first {bad[0]}")
outside = [p for p in canon if not os.path.normpath(p).startswith(os.path.normpath(src) + os.sep)]
if outside:
    raise SystemExit(f"{len(outside)} canonical views lie outside {src}, first {outside[0]}")
keep = [os.path.join(src, "scene.pkl")] + canon
for name in ("frames.txt", "split.json", "all.txt", "mapping_seconds", "mapping_host"):
    p = os.path.join(src, name)
    if os.path.isfile(p):
        keep.append(p)
phd = os.path.join(src, "posthoc")
if os.path.isdir(phd):
    keep += [os.path.join(phd, x) for x in sorted(os.listdir(phd))]
imd = os.path.join(src, "images")
if os.path.isdir(imd):
    keep += [os.path.join(imd, x) for x in sorted(os.listdir(imd))]
os.makedirs(os.path.dirname(dst), exist_ok=True)
with tarfile.open(dst, "w") as tf:
    for p in keep:
        tf.add(p, arcname=p, recursive=False)
size = sum(os.path.getsize(p) for p in keep)
print(f"[pack] {src}: {len(keep)} files, {len(canon)} canonical views, {size / 1e6:.0f} MB -> {dst}")
