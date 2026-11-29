"""Wat3R baseline on the localization split of run.sh (HOLD=12 BLOCK=3 HOLD_MAP=moved).

map: one Wat3R forward pass over all map frames gives their cameras and depth maps. Writes OUT/wat3r<_videoN>_hold12b3w5_moved/wat3r/
map.npz (map frame names, camera to world poses, intrinsics at the image size, depth and confidence at the Wat3R size, a global
descriptor per frame from the Wat3R patch tokens) and map_info.json, and the input of WaterSplatting below ws/: images/ (the map
frames only) and sparse/0/{cameras,images,points3D}.txt (one PINHOLE camera per frame at the image size, the Wat3R poses, points
unprojected from the Wat3R depth of the map frames with their colours, the most confident fraction, subsampled).

    python tools/wat3r_baseline.py --scene data/video1 --out out_v20 --stage map
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hloc_baseline import split, sync


def wat3r_paths():
    root = os.environ.get("WAT3R_ROOT", os.path.join(ROOT, ".cache", "wat3r", "Wat3R"))
    lib = os.path.join(os.path.dirname(root), "pylib")
    for p in (lib, root):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    return root


def load_model(dev):
    wat3r_paths()
    from wat3r.models.wat3r import Wat3R
    return Wat3R.from_pretrained(os.environ.get("WAT3R_WEIGHTS", "lsxi77777/Wat3R")).to(dev).eval()


def dtype_for(dev):
    import torch
    if dev.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16


def preprocess(paths):
    wat3r_paths()
    from wat3r.utils.load_fn import load_and_preprocess_images
    return load_and_preprocess_images([str(p) for p in paths], mode="max", target_size=518)


def forward(model, imgs, dev, need_depth=True):
    import torch
    from wat3r.utils.pose_enc import pose_encoding_to_extri_intri
    x = imgs.to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dtype_for(dev), enabled=dev.type == "cuda"):
        pr = model(x, need_point=False, need_depth=need_depth)
    ext, intr = pose_encoding_to_extri_intri(pr["pose_enc"], x.shape[-2:])
    e = ext[0].float().cpu().numpy().astype(np.float64)
    c2w = np.tile(np.eye(4), (e.shape[0], 1, 1))
    c2w[:, :3, :3] = np.transpose(e[:, :3, :3], (0, 2, 1))
    c2w[:, :3, 3] = -np.einsum("nji,nj->ni", e[:, :3, :3], e[:, :3, 3])
    out = dict(c2w=c2w, K=intr[0].float().cpu().numpy().astype(np.float64))
    if need_depth:
        out["depth"] = pr["depth"][0, ..., 0].float().cpu().numpy()
        out["conf"] = pr["depth_conf"][0].float().cpu().numpy()
    return out


def describe(model, imgs, dev):
    import torch
    agg = model.aggregator
    x = imgs.to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=dtype_for(dev), enabled=dev.type == "cuda"):
        t = agg.patch_embed(((x - agg._resnet_mean.view(1, 3, 1, 1)) / agg._resnet_std.view(1, 3, 1, 1)))
        if isinstance(t, dict):
            t = t["x_norm_patchtokens"]
    g = t.float().mean(1)
    return torch.nn.functional.normalize(g, dim=-1).cpu().numpy()


def scale_K(K, hw_proc, hw_img):
    sy, sx = hw_img[0] / float(hw_proc[0]), hw_img[1] / float(hw_proc[1])
    out = K.copy()
    out[:, 0, :] *= sx
    out[:, 1, :] *= sy
    return out


def unproject(depth, K, c2w):
    n, h, w = depth.shape
    v, u = np.meshgrid(np.arange(h, dtype=np.float64) + 0.5, np.arange(w, dtype=np.float64) + 0.5, indexing="ij")
    pts = np.empty((n, h, w, 3), dtype=np.float64)
    for i in range(n):
        d = depth[i].astype(np.float64)
        xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * d, (v - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
        pts[i] = xc @ c2w[i, :3, :3].T + c2w[i, :3, 3]
    return pts


def qvec_of(R):
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q = np.array([0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def write_colmap(ws, names, src_images, c2w, K_img, hw_img, pts, cols):
    sp = ws / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    im = ws / "images"
    im.mkdir(parents=True, exist_ok=True)
    for n in names:
        dst = im / n
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.realpath(src_images / n), dst)
    h, w = hw_img
    with open(sp / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: %d\n" % len(names))
        for i in range(len(names)):
            f.write("%d PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (i + 1, w, h, K_img[i, 0, 0], K_img[i, 1, 1], K_img[i, 0, 2], K_img[i, 1, 2]))
    with open(sp / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: %d\n" % len(names))
        for i, n in enumerate(names):
            R = c2w[i, :3, :3].T
            t = -R @ c2w[i, :3, 3]
            q = qvec_of(R)
            f.write("%d %.10f %.10f %.10f %.10f %.10f %.10f %.10f %d %s\n\n" % (i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], i + 1, n))
    with open(sp / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                "# Number of points: %d\n" % len(pts))
        for j in range(len(pts)):
            f.write("%d %.6f %.6f %.6f %d %d %d 0.0\n" % (j + 1, pts[j, 0], pts[j, 1], pts[j, 2], cols[j, 0], cols[j, 1], cols[j, 2]))


def build_map(args, scene, O, refs):
    import torch
    from PIL import Image
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = scene / "images"
    model = load_model(dev)
    hw_img = Image.open(images / refs[0]).size[::-1]
    imgs = preprocess([images / r for r in refs])
    hw_proc = tuple(int(s) for s in imgs.shape[-2:])
    forward(model, imgs[:2], dev)
    sync()
    t0 = time.time()
    m = forward(model, imgs, dev)
    sync()
    t_map = time.time() - t0
    gdesc = describe(model, imgs, dev)
    peak = float(torch.cuda.max_memory_allocated(dev) / 2 ** 30) if dev.type == "cuda" else 0.0
    K_img = scale_K(m["K"], hw_proc, hw_img)
    work = O / "wat3r"
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "map.npz", names=np.array(refs), c2w=m["c2w"], K=K_img, K_proc=m["K"], hw_proc=np.array(hw_proc), hw_img=np.array(hw_img),
             depth=m["depth"].astype(np.float16), conf=m["conf"].astype(np.float16), gdesc=gdesc.astype(np.float32))
    conf = m["conf"]
    keep = (conf >= np.percentile(conf, args.conf_pct)) & np.isfinite(m["depth"]) & (m["depth"] > 0)
    pts = unproject(m["depth"], m["K"], m["c2w"])[keep]
    rgb = (imgs.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)[keep]
    rng = np.random.default_rng(0)
    if len(pts) > args.max_points:
        sel = np.sort(rng.choice(len(pts), args.max_points, replace=False))
        pts, rgb = pts[sel], rgb[sel]
    write_colmap(O / "ws", refs, images, m["c2w"], K_img, hw_img, pts, rgb)
    ctr = m["c2w"][:, :3, 3]
    info = dict(frames=len(refs), refs=list(refs), seconds=t_map, host=socket.gethostname(), device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                peak_gib=peak, hw_proc=list(hw_proc), hw_img=list(hw_img), weights=os.environ.get("WAT3R_WEIGHTS", "lsxi77777/Wat3R"),
                points=int(len(pts)), conf_pct=args.conf_pct, depth_median=float(np.median(m["depth"][keep])),
                path_length=float(np.linalg.norm(np.diff(ctr, axis=0), axis=1).sum()), focal_median=float(np.median(K_img[:, 0, 0])))
    json.dump(info, open(work / "map_info.json", "w"), indent=1)
    print("[wat3r] map: %d map frames in one pass, %.1f s on %s (peak %.1f GiB), Wat3R size %dx%d, focal median %.1f px at %dx%d, depth median %.3f, "
          "WaterSplatting input %s with %d points (confidence above the %g percentile)" % (
              len(refs), t_map, info["device"], peak, hw_proc[1], hw_proc[0], info["focal_median"], hw_img[1], hw_img[0], info["depth_median"],
              O / "ws", len(pts), args.conf_pct), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="map", choices=("map",))
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--conf_pct", type=float, default=50.0)
    ap.add_argument("--max_points", type=int, default=300000)
    args = ap.parse_args()
    scene = Path(args.scene).resolve()
    v = scene.name
    tag = "" if v == "video1" else "_" + v
    O = Path(args.out).resolve() / ("wat3r%s_hold%db%dw5_moved" % (tag, args.hold, args.block))
    (O / "loc").mkdir(parents=True, exist_ok=True)
    names = sorted(x for x in os.listdir(scene / "images") if x.lower().endswith((".jpg", ".jpeg", ".png")))
    refs, queries = split(names, args.hold, args.block)
    print("[wat3r] %s: %d frames, %d map frames, %d queries, stage %s" % (v, len(names), len(refs), len(queries), args.stage), flush=True)
    build_map(args, scene, O, refs)


if __name__ == "__main__":
    main()
