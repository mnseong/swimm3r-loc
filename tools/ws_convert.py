import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

C0 = 0.28209479177387814


def quat_to_rot(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def rot_to_quat(m):
    t = np.trace(m, axis1=1, axis2=2)
    q = np.zeros((m.shape[0], 4))
    c0 = t > 0
    s = np.sqrt(np.clip(t[c0] + 1.0, 1e-12, None)) * 2
    q[c0] = np.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s, (m[c0, 1, 0] - m[c0, 0, 1]) / s], 1)
    r = ~c0
    i = np.argmax(np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1), 1)
    for k in range(3):
        c = r & (i == k)
        if not c.any():
            continue
        a, b, d = k, (k + 1) % 3, (k + 2) % 3
        s = np.sqrt(np.clip(1.0 + m[c, a, a] - m[c, b, b] - m[c, d, d], 1e-12, None)) * 2
        qq = np.zeros((int(c.sum()), 4))
        qq[:, 0] = (m[c, d, b] - m[c, b, d]) / s
        qq[:, 1 + a] = 0.25 * s
        qq[:, 1 + b] = (m[c, b, a] + m[c, a, b]) / s
        qq[:, 1 + d] = (m[c, d, a] + m[c, a, d]) / s
        q[c] = qq
    return q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)


def world_to_ws(transform, scale, axis_swap):
    A = np.eye(3)
    if axis_swap:
        A = A[[0, 2, 1], :]
        A[2, :] *= -1
    T = np.asarray(transform, dtype=np.float64)
    M = T[:3, :3] @ A
    return M, T[:3, 3], float(scale)


def main():
    ap = argparse.ArgumentParser(description="WaterSplatting checkpoint to a post hoc map of run.sh: Gaussians in the Stage 1 frame of the map "
                                             "WaterSplatting was trained on (posthoc/map_trained.npz) and its direction only medium baked to a table (posthoc/ws_medium.npz)")
    ap.add_argument("--run", required=True, help="the WaterSplatting output folder holding config.yml, dataparser_transforms.json and nerfstudio_models/")
    ap.add_argument("--points", required=True, help="npz with xyz, confident points of the Stage 1 map the WaterSplatting input was made from "
                    "(the frame check picks the coordinate convention that puts the Gaussians on them)")
    ap.add_argument("--out", required=True, help="posthoc folder to write")
    ap.add_argument("--table", type=int, nargs=2, default=[128, 256], help="rows (elevation) and columns (azimuth) of the medium table")
    ap.add_argument("--min_opacity", type=float, default=0.0)
    a = ap.parse_args()
    ck = torch.load(sorted(glob.glob(os.path.join(a.run, "nerfstudio_models", "*.ckpt")))[-1], map_location="cpu", weights_only=False)
    sd = ck["pipeline"]
    gp = {k.split(".")[-1]: v.float().numpy() for k, v in sd.items() if ".gauss_params." in k and "medium" not in k and "direction" not in k}
    dt = json.load(open(os.path.join(a.run, "dataparser_transforms.json")))
    P = np.load(a.points)["xyz"].astype(np.float64)
    means_ws = gp["means"].astype(np.float64)
    best = None
    for swap in (True, False):
        M, t, s = world_to_ws(dt["transform"], dt["scale"], swap)
        xyz = ((means_ws / s) - t) @ M
        sub = xyz[np.random.default_rng(1).choice(len(xyz), min(len(xyz), 20000), replace=False)]
        import scipy.spatial
        d, _ = scipy.spatial.cKDTree(P).query(sub, k=1)
        med = float(np.median(d))
        print(f"[ws] axis swap {swap}: median distance of the Gaussians to the Stage 1 points {med:.4f} Stage 1 units", flush=True)
        if best is None or med < best[0]:
            best = (med, swap, M, t, s, xyz)
    med, swap, M, t, s, xyz = best
    extent = float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1)))
    print(f"[ws] chosen axis swap {swap}, median distance {med:.4f} ({med / max(extent, 1e-9) * 100:.2f} % of the median point radius {extent:.3f})", flush=True)
    scales = np.exp(gp["scales"].astype(np.float64)) / s
    R_ws = quat_to_rot(gp["quats"].astype(np.float64))
    R_s1 = np.einsum("ij,njk->nik", M.T, R_ws)
    quat = rot_to_quat(R_s1)
    opacity = 1.0 / (1.0 + np.exp(-gp["opacities"].astype(np.float64).reshape(-1)))
    rgb = np.clip(gp["features_dc"].astype(np.float64) * C0 + 0.5, 0.0, 1.0)
    keep = np.isfinite(xyz).all(1) & np.isfinite(scales).all(1) & (opacity >= a.min_opacity)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "map_trained.npz"), xyz=xyz[keep].astype(np.float32), scales=scales[keep].astype(np.float16),
                        quat=quat[keep].astype(np.float16), opacity=opacity[keep].astype(np.float16),
                        color_clean=np.round(rgb[keep] * 255).astype(np.uint8), source=np.array("watersplatting"), ws_axis_swap=np.bool_(swap),
                        ws_scale=np.float64(s), ws_sh_rest_dropped=np.bool_(True))
    print(f"[ws] {int(keep.sum())} of {len(keep)} Gaussians written, opacity mean {opacity[keep].mean():.3f}, scale median "
          f"{np.median(scales[keep].max(1)):.4f} Stage 1 units", flush=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from pathlib import Path
    _, pipe, _, _ = eval_setup(Path(os.path.join(a.run, "config.yml")), test_mode="inference")
    mdl = pipe.model
    nr, nc = a.table
    el = (np.arange(nr) + 0.5) / nr * np.pi - np.pi / 2
    az = (np.arange(nc) + 0.5) / nc * 2 * np.pi - np.pi
    E, A = np.meshgrid(el, az, indexing="ij")
    d_s1 = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)
    d_ws = d_s1 @ M.T
    d_ws = d_ws / np.linalg.norm(d_ws, axis=1, keepdims=True)
    with torch.no_grad():
        dv = torch.from_numpy(d_ws).float().to(mdl.device)
        enc = mdl.direction_encoding(dv)
        out = mdl.medium_mlp(enc) if mdl.config.mlp_type == "tcnn" else mdl.medium_mlp(enc.float())
        out = out.float()
        rgb_m = mdl.colour_activation(out[:, :3]).cpu().numpy()
        bs = mdl.sigma_activation(out[:, 3:6] + mdl.medium_density_bias).cpu().numpy()
        at = mdl.sigma_activation(out[:, 6:] + mdl.medium_density_bias).cpu().numpy()
    np.savez_compressed(os.path.join(a.out, "ws_medium.npz"), rgb=rgb_m.reshape(nr, nc, 3).astype(np.float32),
                        bs=(bs * s).reshape(nr, nc, 3).astype(np.float32), attn=(at * s).reshape(nr, nc, 3).astype(np.float32),
                        layout=np.array("rows elevation -pi/2..pi/2, columns azimuth -pi..pi, direction (cos e sin a, sin e, cos e cos a) in the Stage 1 frame; "
                                        "bs and attn per Stage 1 unit"))
    print(f"[ws] medium table {nr}x{nc}: colour mean {rgb_m.mean(0).round(3).tolist()}, backscatter {(bs * s).mean(0).round(4).tolist()}, "
          f"attenuation {(at * s).mean(0).round(4).tolist()} per Stage 1 unit", flush=True)


if __name__ == "__main__":
    main()
