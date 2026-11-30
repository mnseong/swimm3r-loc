"""WaterSplatting input from a Stage 1 map folder of run.sh (scene.pkl of the MASt3R sparse alignment, as the Splatt3R baseline uses).

Writes OUT/<model><_videoN>_hold12b3w5_moved/ws/: images/ (the map frames only) and sparse/0/{cameras,images,points3D}.txt with one
PINHOLE camera per frame at the image size, the poses of the map and the dense points of the map above the confidence filter of
the localization runs, subsampled as in tools/wat3r_baseline.py.

    python tools/ws_from_scene.py --map out_v20/map_splatt3r_video2_hold12b3w5 --scene data/video2 --model splatt3r --out out_v20
"""
import argparse
import io
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from wat3r_baseline import write_colmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_conf_thr", type=float, default=1.5)
    ap.add_argument("--max_points", type=int, default=2000000)
    args = ap.parse_args()
    import torch
    from PIL import Image
    import mast3r.utils.path_to_dust3r  # noqa: F401
    load = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    with open(os.path.join(args.map, "scene.pkl"), "rb") as f:
        sc = pickle.load(f)
    torch.storage._load_from_bytes = load
    scene = Path(args.scene).resolve()
    v = scene.name
    base = os.path.basename(os.path.normpath(args.map))
    if not base.startswith("map_" + args.model + "_") and base != "map_%s_hold12b3w5" % args.model:
        raise SystemExit("the map folder %s is not a map of %s" % (base, args.model))
    O = Path(args.out).resolve() / (base[4:] + "_moved")
    names = [os.path.basename(p) for p in sc.img_paths]
    frames = [l.strip() for l in open(os.path.join(args.map, "frames.txt")) if l.strip()] if os.path.exists(os.path.join(args.map, "frames.txt")) else names
    if sorted(frames) != sorted(names):
        raise SystemExit("the map holds other frames than its frames.txt")
    c2w = sc.get_im_poses().detach().cpu().double().numpy()
    focals = sc.get_focals().detach().cpu().double().numpy().reshape(-1)
    pp = sc.get_principal_points().detach().cpu().double().numpy()
    hp, wp = sc.imgs[0].shape[:2]
    hw_img = Image.open(scene / "images" / names[0]).size[::-1]
    sy, sx = hw_img[0] / float(hp), hw_img[1] / float(wp)
    K = np.zeros((len(names), 3, 3))
    K[:, 0, 0], K[:, 1, 1] = focals * sx, focals * sy
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = pp[:, 0] * sx, pp[:, 1] * sy, 1.0
    pts3d, _, confs = sc.get_dense_pts3d(clean_depth=True)
    P, C = [], []
    for i in range(len(names)):
        p = pts3d[i].detach().cpu().numpy().reshape(-1, 3) if hasattr(pts3d[i], "detach") else np.asarray(pts3d[i]).reshape(-1, 3)
        c = confs[i].detach().cpu().numpy().reshape(-1) if hasattr(confs[i], "detach") else np.asarray(confs[i]).reshape(-1)
        im = np.asarray(sc.imgs[i])
        im = (im * 255.0).clip(0, 255).astype(np.uint8) if im.max() <= 1.0 else im.astype(np.uint8)
        keep = (c > args.min_conf_thr) & np.isfinite(p).all(1)
        P.append(p[keep])
        C.append(im.reshape(-1, 3)[keep])
    P, C = np.concatenate(P), np.concatenate(C)
    n_all = len(P)
    if len(P) > args.max_points:
        sel = np.sort(np.random.default_rng(0).choice(len(P), args.max_points, replace=False))
        P, C = P[sel], C[sel]
    alln = sorted(x for x in os.listdir(scene / "images") if x.lower().endswith((".jpg", ".jpeg", ".png")))
    write_colmap(O / "ws", names, scene / "images", c2w, K, hw_img, P, C, all_names=alln)
    json.dump(dict(map=os.path.abspath(args.map), frames=len(names), points=int(len(P)), points_above_filter=int(n_all), min_conf_thr=args.min_conf_thr,
                   hw_proc=[hp, wp], hw_img=list(hw_img)), open(O / "ws" / "source.json", "w"), indent=1)
    print("[ws] %s %s: %d map frames, %d of %d points above confidence %g, WaterSplatting input %s" % (
        args.model, v, len(names), len(P), n_all, args.min_conf_thr, O / "ws"), flush=True)


if __name__ == "__main__":
    main()
