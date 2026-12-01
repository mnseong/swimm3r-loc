#!/usr/bin/env python3
"""Splatt3R Gaussian map of a Swimm3R Stage 1 output, coupled to the Swimm3R physics head (no Stage 2).

Every Stage 1 frame is passed once with its next frame as partner; the Splatt3R head (model/splatt3r_head.py)
reads the decoder tokens of the frame. A primitive sits at the Stage 1 depth of its pixel along the ray of the
Stage 1 camera plus the predicted offset (offset and scale taken from the units of the pass to the Stage 1
units by the median depth ratio), its colour is the Stage 1 restored colour of the pixel (descattered/<frame>.jpg
of the Stage 1 output, the restored points; the inversion of training/physics_splat.py when the file is
missing) plus the head's residual, so the restored render is the restored points drawn as Gaussians. The
frames are fused in voxels as tools/eval_gaussian_map.py fuses them.

Rendering: restored = J with a black background; underwater = every primitive J exp(-beta_D z) + B_inf
(1 - exp(-beta_B z)) at its depth z in the camera, background B_inf, with the medium of the physics head (the
mean of the two Stage 1 frames nearest in frame number, beta_D scaled as in Stage 1 with --phys_beta_D_scale).

Evaluation as tools/eval_gaussian_map.py: the Stage 1 frames themselves, and with --data_dir the held out frames
of split.json at the interpolated pose, before and after --pose_iters steps of photometric pose refinement
(underwater render against the frame), PSNR on plain MSE, torchmetrics SSIM, LPIPS alex. Restored renders of the
held out frames are saved (no restored ground truth). map.npz for tools/viz/view_ff_map.py.

    tools/stage1_splatt3r.py --scene_dir STAGE1/video1 --data_dir SEG/video1 --lora LORA --physics PHYS \\
        --head HEAD.pth | --splatt3r_ckpt epoch=19-step=1200.ckpt --out_dir OUT [--phys_beta_D_scale 0.6 1 1]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from utils import cuda_linalg_cpu  # noqa: E402

cuda_linalg_cpu.install()
import mast3r.utils.path_to_dust3r  # noqa: E402,F401
import eval_gaussian_map as E  # noqa: E402
from model.anchor_head import AnchorHead, ScaffoldHead, band_limit, build_anchors, describe, pixel_normals, slot_at_time  # noqa: E402
from model.splatt3r_head import Splatt3RHead, load_splatt3r  # noqa: E402
from model.disc_head import DiscHead, build_discs, dedup_views, describe_disc, head_chunks  # noqa: E402
from training.gaussian_branch import NEAR_UNITS, quat_mul, render_view, render_view_beta, rotmat_to_quat, voxel_fuse  # noqa: E402
from training.primitives4d import EPS2D_BETA4, K_BETA4, frame_gaps  # noqa: E402
from training.physics_splat import background, beta_at, invert, load_physics, medium, underwater_colours, water_terms  # noqa: E402
from training import medium_raster as MR  # noqa: E402


def frame_passes(net, head, imgs, chunk=4, features=False):
    """Head output, depth of the pass and encoder tokens of every frame, partner the next frame. With features also
    the 128 channel features of the head before its last convolution (float16)."""
    n, _, h, w = imgs.shape
    dev = imgs.device
    shape = torch.tensor([[h, w]], device=dev)
    feats, poss = [], []
    for s in range(0, n, chunk):
        f, p, _ = net._encode_image(imgs[s:s + chunk] * 2.0 - 1.0, shape.repeat(min(chunk, n - s), 1))
        feats.append(f)
        poss.append(p)
    feat, pos = torch.cat(feats), torch.cat(poss)
    partner = torch.arange(n, device=dev) + 1
    partner[-1] = n - 2
    raws, zs, fps = [], [], []
    for s in range(0, n, chunk):
        i = torch.arange(s, min(s + chunk, n), device=dev)
        dec1, _ = net._decoder(feat[i], pos[i], feat[partner[i]], pos[partner[i]])
        dec1 = [t.float() for t in dec1]
        with torch.autocast("cuda", enabled=False):
            res1 = net._downstream_head(1, dec1, shape.repeat(len(i), 1))
            if features:
                r, fpx = head.forward_features(dec1, (h, w))
                raws.append(r)
                fps.append(fpx.half())
            else:
                raws.append(head(dec1, (h, w)))
        zs.append(res1["pts3d"][..., 2].float())
    if features:
        return torch.cat(raws), torch.cat(zs), feat.float(), torch.cat(fps)
    return torch.cat(raws), torch.cat(zs), feat.float()


def stage1_restored(scene_dir, names, h, w, dev):
    """Stage 1 restored frames descattered/<stem>.jpg at the processed size, or None for a missing one."""
    from PIL import Image
    out = []
    for nm in names:
        p = os.path.join(scene_dir, "descattered", os.path.splitext(nm)[0] + ".jpg")
        if not os.path.isfile(p):
            p = os.path.join(scene_dir, "descattered", nm)
        if not os.path.isfile(p):
            out.append(None)
            continue
        im = Image.open(p).convert("RGB")
        if im.size != (w, h):
            out.append(None)
            continue
        out.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).to(dev))
    return out


def frame_image(args, name):
    p =os.path.join(args.scene_dir, "images", name)
    if os.path.isfile(p) or not args.data_dir:
        return p
    q = os.path.join(args.data_dir, "images", name)
    return q if os.path.isfile(q) else p


def map_stats(g, c2w, fnums, fps, focal):
    """Water left in the in air colour (its blue green share by the distance to the camera that saw a slot) and the
    shares of far and of faint wide slots."""
    if "t_src" not in g or g["xyz"].shape[0] < 100:
        return None
    t_cam = torch.tensor([x / float(fps) for x in fnums], device=g["xyz"].device, dtype=torch.float32)
    src = (g["t_src"].float().reshape(-1, 1) - t_cam[None]).abs().argmin(1)
    cam = c2w[src]
    z = ((g["xyz"].float() - cam[:, :3, 3]) * cam[:, :3, 2]).sum(-1)
    J = g["J"].float()
    q = torch.quantile(z[:: max(1, z.numel() // 200000)], torch.tensor([0.25, 0.5, 0.75], device=z.device))
    edges = [z.min() - 1.0] + [x for x in q] + [z.max() + 1.0]
    ratio = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (z > a) & (z <= b)
        j = J[m].mean(0) if bool(m.any()) else J.new_zeros(3)
        ratio.append(float(0.5 * (j[1] + j[2]) / j[0].clamp_min(1e-3)))
    fp = z.clamp_min(1e-3) / float(focal)
    big = (g["scales"].float() / g["unit"]).max(-1).values / fp
    faint = (g["opacity"].float().reshape(-1) < 0.1) & (big > 4.0)
    par = g["slot"].reshape(-1) == 0 if "slot" in g else torch.zeros_like(faint)
    return dict(gb_over_r=ratio, far_share=float((z > 2.0 * z.median()).float().mean()), faint_wide=float(faint.float().mean()),
                faint_wide_parent=float(faint[par].float().mean()) if bool(par.any()) else 0.0, quarter_edges=[float(x) for x in q])


def parser():
    ap = argparse.ArgumentParser(description="Splatt3R Gaussian map of a Stage 1 output with the physics coupling")
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--physics", required=True)
    ap.add_argument("--head", default=None, help="trained head (train_gaussian_head.py --gs_head splatt3r, *_splatt3r.pth)")
    ap.add_argument("--splatt3r_ckpt", default=None, help="public Splatt3R checkpoint, used when --head is not given")
    ap.add_argument("--no_water", action="store_true",
                    help="no water model, the public Splatt3R baseline: the colours are the observed frames plus the head's residual, every "
                         "render is the plain render of the map with a black background, no physics head, no medium field; the Gaussians are "
                         "drawn by the same rasteriser as the maps of our model")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mast3r", default="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric")
    ap.add_argument("--phys_beta_D_scale", type=float, nargs=3, default=None)
    ap.add_argument("--voxel_px", type=float, default=1.0)
    ap.add_argument("--min_conf_thr", type=float, default=1.5)
    ap.add_argument("--anchor_px", type=float, default=None,
                    help="anchor edge in pixel footprints when the head has an anchor head (default 8)")
    ap.add_argument("--pose_iters", type=int, default=300)
    ap.add_argument("--pose_lr", type=float, default=8e-4)
    ap.add_argument("--save_images", type=int, default=8)
    ap.add_argument("--medium", choices=("nearest", "field", "views", "both", "all"), default="field",
                    help="medium of a held out view: the mean of the two map frames nearest in frame number (nearest), "
                         "the medium field fitted to the map frames (field, model/medium_field.py, saved as "
                         "medium_field.pt), the B_inf maps of the map frames that saw each ray direction with no fitting "
                         "(views), nearest and field (both), or all three, each scored separately (keys with _field, _views)")
    ap.add_argument("--medium_iters", type=int, default=1500)
    ap.add_argument("--fps", type=float, default=5.0,
                    help="frames per second of the frame numbers: the time of a frame is its number / fps (4D scaffold heads)")
    ap.add_argument("--scaffold_mode", choices=("infer", "soft"), default="infer",
                    help="scaffold heads with use probabilities: keep the slots with use > 0.5 (infer), or draw every slot "
                         "at opacity times use as in the soft training, leaving out those up to opacity 1/255 (soft). "
                         "Heads trained always on draw the same map either way")
    ap.add_argument("--diag", type=int, default=0,
                    help="diagnosis of the map on N evenly spaced map frames (key diag of scores.json): the fused map and a map "
                         "built from that frame alone, both with the frame's own medium, PSNR on all pixels, on the pixels the "
                         "map covers (alpha > 0.5) and on the rest, the share of the squared error in uncovered pixels, the fused "
                         "map with the medium of the two nearest other frames, and the water alone (B_inf, no Gaussians)")
    ap.add_argument("--no_clean_depth", action="store_true",
                    help="read the Stage 1 depth without MASt3R's cleaning, which sets the confidence of every point in front of the "
                         "depth of another view to 0, so every pixel keeps its own confidence for the filter")
    ap.add_argument("--no_parent", action="store_true",
                    help="probe on a trained scaffold head: the parent Gaussians are left out of the map")
    ap.add_argument("--detail", type=float, nargs=2, default=None, metavar=("S", "FRAC"),
                    help="probe on a scaffold head trained without the detail layer: the FRAC of the cells with the most colour "
                         "detail drawn as S x S untrained fine slots (the fine cells themselves) in place of their child")
    ap.add_argument("--beta_fixed", type=float, default=None,
                    help="probe on a trained Beta scaffold head: every slot drawn with this Beta shape")
    ap.add_argument("--band", type=float, default=None, metavar="C",
                    help="probe: 3D band limit of the map (model/anchor_head.py band_limit) with the interval C slot pitches of a "
                         "scaffold head or C pixel footprints of the per pixel head, opacity unchanged")
    ap.add_argument("--medium_raster", choices=("s2", "preshade"), default="s2",
                    help="underwater render of a Beta kernel map: s2 gives the rasteriser the medium as three per pixel maps (veiling "
                         "light, beta_B, beta_D at the depth of the pixel) and it accumulates the water between the primitives along "
                         "the ray with its attenuation aware alpha, as the per scene renderer of Stage 2 does; preshade shades every "
                         "primitive before the rasteriser (the render up to v9c)")
    ap.add_argument("--time_bucket", type=int, default=0, metavar="K",
                    help="probe of a time local map: next to the map of all frames, one map per window of K consecutive map frames "
                         "(windows start every K // 2 frames), and every view is drawn from the window whose mean time is nearest to "
                         "the time of the view, so a primitive only exists on its stretch of the trajectory (0 off)")
    ap.add_argument("--exist_scale", type=float, default=1.0,
                    help="maps of a head with existence intervals: the width of every slot times this factor (0 draws every slot at every "
                         "time, the map without time)")
    ap.add_argument("--grad_deconf", action="store_true",
                    help="--medium_raster s2: the pose steps use the gradient separation of the final Stage 2 runs (the error the medium "
                         "explains is kept out of the gradient of the projected centres)")
    ap.add_argument("--far_layer", action="store_true",
                    help="anchor head maps: the pixels the confidence filter leaves out also get primitives, at the depth of the backbone, "
                         "as a second map drawn behind the map (and behind the time window). No ray is empty then, and the colour of a "
                         "far region comes from the attenuation and the backscatter at its depth as everywhere else; nothing is taken "
                         "as open water. Old render path only")
    ap.add_argument("--light_eval", choices=("median", "one", "veil"), default="median",
                    help="light colour E of a physics head that has one: median (default) multiplies the in air colours of every underwater "
                         "render by the median E of the map frames; one renders with E = 1; veil also multiplies the dry renders of the veil "
                         "fit of the medium field by that E (as the v20 evaluation)")
    ap.add_argument("--binf_veil", action="store_true",
                    help="medium field: B_inf is fitted to the map frames themselves through the image formation at the depth of every "
                         "pixel, not to the B_inf of the physics head alone. Where the map has a primitive the frame equals its water "
                         "free colour times exp(-beta_D z) plus B_inf (1 - exp(-beta_B z)) at the rendered depth; where it has none "
                         "the surface colour is unknown between 0 and 1 and the depth is the one of the backbone, so the frame lies "
                         "between B_inf (1 - exp(-beta_B z)) and that plus exp(-beta_D z). A far pixel fixes B_inf, a near one says "
                         "nothing, no pixel is declared water. The B_inf of the head stays as a prior of weight --binf_prior")
    ap.add_argument("--disc_dedup", type=float, default=None,
                    help="disc head maps: relative depth tolerance of the one view per surface point rule over all map frames "
                         "(default: the value the head was trained with, 0 off)")
    ap.add_argument("--load_map", default=None,
                    help="map_trained.npz of the post hoc training (Swimm3R-RSS tools/refine_gaussian_map.py) on this same Stage 1 map: its Gaussians "
                         "replace the feed forward ones (positions, sizes, rotations, opacities, in air colours, the Gaussian shape of the map)")
    ap.add_argument("--ws_medium", default=None,
                    help="direction table of a WaterSplatting medium (tools/ws_convert.py, posthoc/ws_medium.npz): the underwater render takes its colour, backscatter and attenuation per pixel direction through the s2 rasteriser, with no physics head")
    ap.add_argument("--load_field", default=None,
                    help="medium_field_trained.pt of that post hoc training: replaces the medium field fitted at map time (no veil fit then)")
    ap.add_argument("--binf_prior", type=float, default=0.06,
                    help="--binf_veil: weight of the squared difference to the B_inf of the head against the squared excess of the frame")
    ap.add_argument("--time_fill", action="store_true",
                    help="with --time_bucket and --medium_raster preshade: the primitives of the window are drawn in front of the map of "
                         "all frames, which shows wherever the window has none, so the window decides what a view shows where it has "
                         "seen the surface and nothing is left uncovered")
    ap.add_argument("--scale_cap", type=float, default=None, metavar="R",
                    help="probe: soft bound R on the positive log size output of every slot of a scaffold head (ScaffoldHead scale_cap)")
    ap.add_argument("--overlap", type=int, default=0,
                    help="overlap of the map (key overlap of scores.json, tools/map_overlap.py): the in plane sigma over the distance "
                         "to the nearest neighbours, and on N map frames the share of the confident pixels with alpha > 0.5 at 1, 2 "
                         "and 4 times the focal length")
    ap.add_argument("--gate_test", type=int, default=0,
                    help="4D scaffold maps: whether the gate encodes content (key gate_test of scores.json, tools/gate_metric.py): "
                         "variance share of the slot kind, rank agreement inside every kind with the see through share and the "
                         "colour difference over the map frames, and on N held out frames the PSNR with the gate of the map, with "
                         "the gate shuffled inside every kind and with gate 0")
    ap.add_argument("--bench", action="store_true",
                    help="benchmark of the localization in place of the standard evaluation of the held out frames "
                         "(tools/bench_loc.py): tracking FPS at several numbers of pose steps, rendering FPS and the memory "
                         "footprint, printed as one table and saved as benchmark.txt")
    ap.add_argument("--bench_steps", type=int, nargs="+", default=[10, 25, 50, 100, 200, 300])
    ap.add_argument("--bench_init", nargs="+", choices=("interp", "motion"), default=["interp", "motion"])
    ap.add_argument("--bench_render_reps", type=int, default=5)
    ap.add_argument("--bench_warmup", type=int, default=2)
    ap.add_argument("--bench_mapping_seconds", type=float, default=None)
    ap.add_argument("--proto", action="store_true",
                    help="efficient localization protocol in place of --bench (tools/bench_proto.py): reference poses by an offline "
                         "registration, tracking with a causal start pose, relocalization without a start pose, convergence from "
                         "known offsets, with feed forward matching and PnP (tools/loc_ff.py), render and compare, and both "
                         "together; one table, saved as protocol.txt")
    ap.add_argument("--proto_public", action="store_true", help="--proto: also the public MASt3R weights in the same pipeline on the same map")
    ap.add_argument("--proto_quick", action="store_true", help="--proto: shorter runs (render and compare up to 100 steps, reference 100 and 200 steps)")
    ap.add_argument("--proto_rc_steps", type=int, nargs="+", default=[10, 25, 50, 100, 300])
    ap.add_argument("--proto_ff_steps", type=int, nargs="+", default=[5, 10, 25])
    ap.add_argument("--proto_topk", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--proto_strides", type=int, nargs="*", default=[4, 8], help="--proto: the store of map frames thinned to every Nth")
    ap.add_argument("--split_json", default=None, help="queries of --proto and --bench from this file in place of split.json of --data_dir")
    ap.add_argument("--proto_ref_scene", default=None, help="--proto: Stage 1 output of all frames, its poses moved into this map are the reference")
    ap.add_argument("--proto_tasks", nargs="*", default=None, choices=["track", "reloc", "conv", "exact", "thinned"])
    ap.add_argument("--proto_only_thinned", action="store_true", help="--proto: only the reference (read back when it exists) and the thinned map tasks")
    ap.add_argument("--proto_gaps", type=int, nargs="*", default=[8, 16], help="--proto: stretches of this many frames taken out of the store")
    ap.add_argument("--proto_ref_steps", type=int, default=200)
    ap.add_argument("--proto_ref_check", type=int, default=300)
    ap.add_argument("--proto_ref_frames", type=int, default=6)
    ap.add_argument("--proto_ref_tol", type=float, default=2.0, help="--proto: a reference pose counts when its two runs shift the map points by at most this many px")
    ap.add_argument("--proto_px", type=float, default=2.0, help="--proto: a pose counts as registered when the map points shift by at most this many px")
    ap.add_argument("--loc_subsample", type=int, default=8, help="--proto: grid of the matching in px")
    ap.add_argument("--loc_geometry", choices=("map", "stage1"), default="map",
                    help="--proto, --gscpe: where a matched pixel of a map frame gets its 3D point from. map: the water free render of the "
                         "Gaussian map at the pose of that frame (depth where alpha > 0.5), so the pose estimate rests on the map itself; "
                         "stage1: the Stage 1 depth of that frame above --min_conf_thr, as before. The reference bookkeeping keeps Stage 1.")
    ap.add_argument("--loc_reproj", type=float, default=None, help="--proto: PnP threshold in px (default 0.008 of the image diagonal)")
    ap.add_argument("--gscpe", action="store_true",
                    help="localization protocol of GS-CPE (arXiv 2608.10938, tools/bench_gscpe.py): the queries of --split_json never enter the "
                         "mapping, their reference poses come from a reconstruction of all frames (--proto_ref_scene or --proto_ref_poses); "
                         "retrieval, render of the map with depth, matching, PnP in passes, warping refinement (tools/loc_warp.py); median "
                         "errors, accuracy at four thresholds and runtime per query, saved as gscpe.txt and gscpe.json")
    ap.add_argument("--gscpe_passes", type=int, default=3, help="--gscpe: passes of render, match and PnP in the coarse stage")
    ap.add_argument("--gscpe_levels", type=int, default=2, help="--gscpe: halvings of the image pyramid of the refinement")
    ap.add_argument("--gscpe_steps", type=int, default=20, help="--gscpe: Adam steps on every pyramid level")
    ap.add_argument("--gscpe_lr", type=float, default=3e-4)
    ap.add_argument("--gscpe_views", type=int, default=4, help="--gscpe: nearby views that vote the visibility mask")
    ap.add_argument("--gscpe_no_ablation", action="store_true", help="--gscpe: leave out the rows without the pyramid, the mask and the water model")
    ap.add_argument("--landmark_diag", action="store_true",
                    help="--gscpe: instead of the benchmark, the day one test of landmarks at the encoder's resolution (tools/landmark_diag.py); "
                         "writes landmark_diag.json and landmark_diag.txt")
    ap.add_argument("--landmark_splitgs_ply", default=None, help="--landmark_diag: landmark_gs.ply of SplitGS-Loc on this map")
    ap.add_argument("--landmark_splitgs_eval", default=None, help="--landmark_diag: per query result json of unchanged SplitGS-Loc on this map")
    ap.add_argument("--landmark_fast_json", default=None, help="--landmark_diag: gscpe.json of the fast path run on this map")
    ap.add_argument("--landmark_agree", type=int, default=2)
    ap.add_argument("--landmark_min_views", type=int, default=2)
    ap.add_argument("--transport_diag", action="store_true",
                    help="--gscpe: instead of the benchmark, the day one test of the transport pose solver (tools/transport_diag.py): the reference "
                         "pose of every query against perturbed poses under geometry, exposure, appearance, dry, frozen water, transport and "
                         "nine factor medium scores; writes transport_diag.json and transport_diag.txt")
    ap.add_argument("--transport_diag_level", type=int, default=2)
    ap.add_argument("--transport_diag_points", type=int, default=4096)
    ap.add_argument("--transport_diag_max_queries", type=int, default=0)
    ap.add_argument("--map_poses_json", default=None,
                    help="poses of the map frames by image name (camera to world, the frame of --load_map); map frames missing from it are dropped")
    ap.add_argument("--gscpe_rows", choices=("all", "paper", "fast", "anchors"), default="all",
                    help="--gscpe: paper runs only the rows of the paper table (render, match, PnP and fast + check with the TensorRT encoder, or without it where TensorRT is missing); fast runs only that fast + check row, no render, match, PnP pass")
    ap.add_argument("--gscpe_no_fast", action="store_true", help="--gscpe: leave out the rows of the fast path (tools/loc_fast.py)")
    ap.add_argument("--fast_topk", type=int, default=2, help="--gscpe fast path: map frames whose tokens are matched to the tokens of the query")
    ap.add_argument("--fast_photo", choices=("lcn", "affine"), default="lcn",
                    help="--gscpe fast path: the direct alignment compares the locally normalised intensity (lcn) or the colours with one gain "
                         "and offset per channel (affine)")
    ap.add_argument("--fast_cell", type=float, default=0.25,
                    help="--gscpe fast path: tokens of the map inside one cell of this share of the footprint of a token are merged into one anchor")
    ap.add_argument("--fast_dim", type=int, default=128, help="--gscpe fast path: dimensions of the reduced anchors in the ablation row, 0 leaves the row out")
    ap.add_argument("--no_water_align", dest="water_align", action="store_false",
                    help="--gscpe fast path: leave out the rows that align the query through the water model of the map (tools/loc_water.py)")
    ap.add_argument("--trt_encoder", action="store_true",
                    help="--gscpe: build (once, cached in .cache/trt) an FP16 TensorRT engine of the encoder with the LoRA merged, check its tokens "
                         "against PyTorch and add the fast path rows with it (tools/trt_encoder.py); without TensorRT the rows are left out")
    ap.add_argument("--fast_min_corr", type=float, default=0.25,
                    help="--gscpe fast path: the check accepts a pose when render and query correlate at least this much after the alignment")
    ap.add_argument("--gscpe_depth_m", type=float, default=None,
                    help="--gscpe: median depth of the map in metres when it is known, the table is then also given in cm")
    ap.add_argument("--verify_bench", "--verify", dest="verify", action="store_true",
                    help="--gscpe: pose verification after the benchmark (tools/bench_verify.py), candidate poses of every scored query checked with "
                         "and without the Gaussian map, saved as verify.txt and verify.json, appended to gscpe.txt")
    ap.add_argument("--verify_cap", type=int, default=16, help="--verify_bench: candidate poses per query")
    ap.add_argument("--verify_seed", type=int, default=0, help="--verify_bench: seed of the perturbed poses, the far map frames and the query resampling")
    ap.add_argument("--verify_boot", type=int, default=1000, help="--verify_bench: draws of the queries for the intervals, 0 leaves them out")
    ap.add_argument("--verify_checks", nargs="+", default=None,
                    choices=["a_tok", "a_dec", "b", "c", "d", "e", "b_rgb", "c_rgb", "d_rgb", "e_rgb", "f", "g", "h"],
                    help="--verify_bench: checks to compute, all by default")
    ap.add_argument("--gap_bench", action="store_true",
                    help="--gscpe: also the viewpoint gap experiment (tools/bench_gap.py), every row against a second reference lifted by the depth of "
                         "the Gaussian map, the queries without a reference, accuracy by the distance to the nearest map frame and a simulated "
                         "navigation prior sweep, saved as gap.txt and gap.json, appended to gscpe.txt")
    ap.add_argument("--gap_priors", nargs="+", default=["2:0", "5:0", "10:0", "20:0", "0:2", "0:5", "0:10"],
                    help="--gap_bench: errors of the simulated navigation prior as T:R, T in %% of the median depth, R in deg, both 0 or below 0 is refused")
    ap.add_argument("--gap_seed", type=int, default=0, help="--gap_bench: seed of the direction of the simulated prior error of every query")
    ap.add_argument("--gap_queries", type=int, default=0, help="--gap_bench: at most this many evenly spaced queries in the prior sweep, 0 all")
    ap.add_argument("--medium_adapt", "--gscpe_medium", dest="medium_adapt", action="store_true",
                    help="--gscpe: also the rows that adapt only the medium to the query (tools/bench_medium.py), the Gaussians and their in air colour "
                         "stay fixed, saved as medium.txt and medium.json, appended to gscpe.txt")
    ap.add_argument("--gscpe_medium_bound", type=float, default=3.0, help="--medium_adapt: every scale of the water stays within this factor of 1")
    ap.add_argument("--gscpe_medium_prior", type=float, default=0.02, help="--medium_adapt: weight of the pull of the log scales towards 0")
    ap.add_argument("--gscpe_medium_min_reg", type=float, default=0.4,
                    help="--medium_adapt: the water is fitted only when the locally normalised query and render correlate at least this much, not to "
                         "be tuned on the evaluated queries")
    ap.add_argument("--gscpe_ref_metric", action="store_true",
                    help="--medium_adapt: the poses of --proto_ref_poses are in metres, the median depth of the map in metres then follows from the "
                         "similarity between the reference and the map")
    ap.add_argument("--map_holdout", default=None,
                    help="ground truth as GS-CPE takes it (COLMAP or SLAM poses of all images, the map trained on the training images only): "
                         "--scene_dir is the Stage 1 output of all frames, the test_files of this split are left out of the Gaussian map, "
                         "the medium field and the store of map frames, and their own poses in that same reconstruction are the reference "
                         "of --gscpe and --proto (same frame and intrinsics, nothing moved between reconstructions)")
    ap.add_argument("--ref_register", type=int, default=0, metavar="K",
                    help="reference poses of --gscpe and --proto by registering every query into this map with the map fixed (the map is "
                         "made from the map frames alone, the queries never entered Stage 1): matches to the K map frames nearest in time "
                         "lifted by the points of the map, PnP with RANSAC and a refit on all matches; a reference counts when the "
                         "registrations on the earlier and on the later map frames alone agree within --proto_ref_tol px (tools/loc_ref.py)")
    ap.add_argument("--ref_matcher", choices=("ours", "loftr"), default="ours",
                    help="--ref_register: match the queries to the map frames with the backbone of the map (ours) or with LoFTR of kornia, "
                         "a matcher no method of the benchmark uses (loftr, outdoor weights)")
    ap.add_argument("--ref_loftr_conf", type=float, default=0.5, help="--ref_matcher loftr: lowest LoFTR confidence of a match")
    ap.add_argument("--proto_ref_poses", default=None,
                    help="--proto and --gscpe: reference poses of all frames from another reconstruction, a COLMAP model (folder, images.bin "
                         "or images.txt) or a json of name to camera to world 4 x 4, moved into this map like --proto_ref_scene")
    ap.add_argument("--proto_ref_depth", default=None,
                    help="--proto_ref_poses: json with depth_median, the median depth of the frames in the units of the reference; translation "
                         "errors are then given in percent of that depth moved into this map by the fitted scale, one denominator for every "
                         "method, instead of the median depth of this map")
    ap.add_argument("--proto_ref_local", type=int, default=0,
                    help="--proto_ref_poses or --proto_ref_scene: move the reference pose of each query into this map by a similarity on the map "
                         "frames nearest to it in the reference, this many (0: one similarity on all map frames); the queries are then also scored "
                         "against the one similarity, kept as global_poses in the reference fit")
    ap.add_argument("--device", default="cuda")
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    if (args.verify or args.gap_bench or args.medium_adapt) and not args.gscpe:
        print("[strategies] --verify_bench, --gap_bench and --medium_adapt run only after --gscpe, they are left out of this run", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device(args.device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    t0 = time.time()

    sc = E.load_scene(args.scene_dir, dev, clean_depth=not args.no_clean_depth)
    names, imgs, depth, conf, intr, c2w = sc["names"], sc["imgs"], sc["depth"], sc["conf"], sc["intr"], sc["c2w"]
    print(f"[s3r] Stage 1 depth {'without' if args.no_clean_depth else 'with'} the cleaning of points in front of other views, "
          f"confidence exactly 0 for {float((conf <= 0).float().mean()):.3f} of the pixels", flush=True)
    held_ref, held_info = None, None
    if args.map_holdout:
        hold = set(json.load(open(args.map_holdout))["test_files"])
        keep = [i for i, nm in enumerate(names) if nm not in hold]
        held = [i for i, nm in enumerate(names) if nm in hold]
        if len(keep) < 3 or not held:
            ap.error(f"--map_holdout leaves {len(keep)} map frames and {len(held)} queries in {args.scene_dir}")
        held_ref = {names[i]: c2w[i].detach().cpu().numpy().astype(np.float64) for i in held}
        held_info = dict(map_frames=len(keep), queries=len(held), focal_map=float(intr[keep, 0, 0].median()),
                         focal_queries=float(intr[held, 0, 0].median()))
        kk = torch.as_tensor(keep, device=imgs.device)
        names = [names[i] for i in keep]
        imgs, depth, conf, intr, c2w = imgs[kk], depth[kk], conf[kk], intr[kk], c2w[kk]
        print(f"[holdout] {len(held)} queries of {args.map_holdout} left out of the map of {args.scene_dir}: {len(keep)} map frames build the "
              f"Gaussians, the medium field and the store; the reference is the pose of every query in this same reconstruction (focal of the "
              f"map frames {held_info['focal_map']:.2f}, of the queries {held_info['focal_queries']:.2f})", flush=True)
    if args.map_poses_json:
        mp_ = json.load(open(args.map_poses_json))
        keep = [i for i, nm in enumerate(names) if nm in mp_]
        if len(keep) < 3:
            ap.error(f"--map_poses_json {args.map_poses_json} holds {len(keep)} of the {len(names)} map frames")
        kk = torch.as_tensor(keep, device=imgs.device)
        old_ = c2w[kk].detach().clone()
        names = [names[i] for i in keep]
        imgs, depth, conf, intr = imgs[kk], depth[kk], conf[kk], intr[kk]
        c2w = torch.stack([torch.as_tensor(np.asarray(mp_[nm], dtype=np.float32), dtype=c2w.dtype, device=c2w.device) for nm in names])
        dt_ = (c2w[:, :3, 3] - old_[:, :3, 3]).norm(dim=1)
        print(f"[poses] {len(keep)} map frames take their poses from {args.map_poses_json} (the frame of the loaded map), the other frames are dropped; "
              f"camera centres moved by a median of {float(dt_.median()):.4f} units from the Stage 1 poses", flush=True)
    n, _, h, w = imgs.shape
    diag_idx = sorted(set(np.linspace(0, n - 1, args.diag).round().astype(int).tolist())) if args.diag > 0 else []
    from model.lora_model import LoRAMast3r
    net = LoRAMast3r.from_pretrained(args.mast3r)
    if args.lora:
        net.load_pretrained_lora(args.lora)
    else:
        print("[s3r] no LoRA: the public MASt3R backbone (the backbone inside the public Splatt3R checkpoint) maps, retrieves and matches", flush=True)
    net = net.to(dev).eval()
    head = Splatt3RHead(net).to(dev).eval()
    anchor = None
    if args.head:
        ck = torch.load(args.head, map_location="cpu")
        head.load_state_dict(ck["head"])
        src = args.head
        if "anchor" in ck and args.anchor_px is not None and args.anchor_px <= 0:
            ap.error("this head was trained with the anchor head, its last 14 channel convolution never trained: give --anchor_px > 0")
        if "anchor" in ck:
            cfg = dict(ck["anchor_cfg"])
            if cfg.get("disc"):
                anchor = DiscHead(**DiscHead.kwargs(cfg))
                anchor.load_state_dict(ck["anchor"])
                anchor = anchor.to(dev).eval()
                src = f"{args.head} ({describe_disc(anchor)})"
            else:
                probe = {}
                if cfg.get("scaffold"):
                    if args.no_parent:
                        probe["parent_slot"] = False
                    if args.detail:
                        probe.update(detail=int(args.detail[0]), detail_frac=float(args.detail[1]))
                    if args.beta_fixed is not None:
                        probe["beta_fixed"] = float(args.beta_fixed)
                    if args.band is not None:
                        probe["band"] = float(args.band)
                    if args.scale_cap is not None:
                        probe["scale_cap"] = float(args.scale_cap)
                    cfg.update(probe)
                    anchor = ScaffoldHead(**cfg)
                    anchor.mode = "infer_soft" if args.scaffold_mode == "soft" else "infer"
                else:
                    anchor = AnchorHead(feat_dim=cfg["feat_dim"], width=cfg["width"], blocks=cfg["blocks"], opacity_bias=cfg["opacity_bias"])
                miss = anchor.load_state_dict(ck["anchor"], strict=not probe)
                if probe:
                    if [k for k in miss.missing_keys if not k.startswith("detail_")] or miss.unexpected_keys:
                        ap.error(f"the head does not fit the probe {probe}: missing {miss.missing_keys[:6]}, unexpected {miss.unexpected_keys[:6]}")
                    print(f"[probe] {probe}" + (f", {len(miss.missing_keys)} detail tensors untrained" if miss.missing_keys else ""), flush=True)
                anchor = anchor.to(dev).eval()
                if args.anchor_px is None:
                    args.anchor_px = 8.0
                src = f"{args.head} ({describe(anchor)}, trained on edges {ck.get('anchor_px')}, map edge {args.anchor_px:g})"
    elif args.splatt3r_ckpt:
        load_splatt3r(head, args.splatt3r_ckpt)
        src = args.splatt3r_ckpt + " (public Splatt3R head, not trained on our data)"
    else:
        ap.error("--head or --splatt3r_ckpt")
    if args.no_water:
        if anchor is not None:
            ap.error("--no_water is the public Splatt3R baseline: give --splatt3r_ckpt, not a head of our model")
        args.medium, args.binf_veil, args.water_align = "nearest", False, False
    phys = None if args.no_water else load_physics(args.physics, dev, betaB_le_betaD=True)
    print(f"[s3r] {n} Stage 1 frames at {h}x{w} | head {src} | physics {'none, no water model' if phys is None else phys.coupling}", flush=True)
    observed = anchor is not None and getattr(anchor, "opt", {}).get("colour_base", "restored") == "observed"
    if observed and args.phys_beta_D_scale is not None:
        ap.error("this head was trained on the water of the physics head as it is: no --phys_beta_D_scale")
    sync()
    t_load = time.time() - t0

    with torch.no_grad():
        if anchor is not None:
            raw, zpass, feat, featpx = frame_passes(net, head, imgs, features=True)
        else:
            raw, zpass, feat = frame_passes(net, head, imgs)
        act = Splatt3RHead.activate(raw)
        med = None if phys is None else medium(phys, feat, depth, beta_D_scale=args.phys_beta_D_scale)
        light_scene = med["light"].median(0).values if (med is not None and "light" in med) else None
        if light_scene is not None and args.light_eval == "one":
            print(f"[s3r] light colour E {[round(float(x), 4) for x in light_scene]} of the map frames is not used, the renders take E = 1", flush=True)
            light_scene = None
        if light_scene is not None and args.light_eval == "veil":
            print("[s3r] the veil fit of the medium field renders the in air colours times the light colour E", flush=True)
        if light_scene is not None:
            print(f"[s3r] light colour of the water column: E per channel {[round(float(x), 4) for x in light_scene]} (median of the map frames), "
                  f"it multiplies the in air colours in every underwater render", flush=True)
        wt, n_s1 = None, 0
        if phys is None:
            J = imgs.clone()
            print("[s3r] colour: the observed frames plus the residual of the public Splatt3R head, no water model", flush=True)
        elif observed:
            J = imgs.clone()
            wt = water_terms(med, depth)
            print("[s3r] colour: the head's own in air colour from the observed frames and the water of the physics head in front of every pixel; "
                  "no inversion, the descattered frames of Stage 1 are not read", flush=True)
        else:
            J = invert(phys, imgs, depth, med)
            s1 = stage1_restored(args.scene_dir, names, h, w, dev)
            n_s1 = sum(1 for x in s1 if x is not None)
            for i, x in enumerate(s1):
                if x is not None:
                    J[i] = x
            print(f"[s3r] restored colour: Stage 1 descattered frames for {n_s1}/{n}, inversion for the rest", flush=True)
        # units of the pass to the Stage 1 units
        ok = (depth > 1e-4) & (zpass > 1e-4)
        ratio = torch.stack([(depth[i][ok[i]] / zpass[i][ok[i]]).median() for i in range(n)])
        v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
                              torch.arange(w, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
        parts = {k: [] for k in ("xyz", "fp", "conf", "zsrc", "opacity", "scales", "quat", "J", "raw", "vid")}
        for i in range(n):
            f_, cx, cy = intr[i, 0, 0], intr[i, 0, 2] + 0.5, intr[i, 1, 2] + 0.5
            z = depth[i]
            cam = torch.stack([(u - cx) / f_ * z, (v - cy) / f_ * z, z], -1) + act["offset"][i] * ratio[i]
            xyz = cam @ c2w[i, :3, :3].T + c2w[i, :3, 3]
            good = torch.isfinite(xyz).all(-1) & (z > 1e-4) & (conf[i] > args.min_conf_thr)
            parts["xyz"].append(xyz[good])
            parts["fp"].append((z / f_)[good])
            parts["conf"].append(conf[i][good])
            parts["zsrc"].append(z[good])
            parts["opacity"].append(act["opacity"][i][good])
            sc_i = (act["scales"][i] * ratio[i])[good]
            parts["scales"].append(band_limit(sc_i, float(args.band) * (z / f_)[good]) if (args.band and anchor is None) else sc_i)
            parts["quat"].append(quat_mul(rotmat_to_quat(c2w[i, :3, :3])[None, None].expand(h, w, 4), act["quat"][i])[good])
            parts["J"].append(Splatt3RHead.colour(act["sh_dc"][i], J[i].permute(1, 2, 0))[good])
            parts["raw"].append(imgs[i].permute(1, 2, 0)[good])
            parts["vid"].append(torch.full((int(good.sum()),), i, device=dev, dtype=torch.long))
        pr = {k: torch.cat(vv) for k, vv in parts.items()}
        n_in = pr["xyz"].shape[0]
        tmaps = []
        g_far = None
        zs = depth[depth > 1e-4]
        unit = NEAR_UNITS / torch.quantile(zs[:: max(1, zs.numel() // 200000)], 0.01).clamp_min(1e-4)
        disc = anchor is not None and getattr(anchor, "disc", False)
        if disc:
            if args.far_layer or args.time_bucket > 0:
                ap.error("--far_layer and --time_bucket are probes of the anchor heads, not of the disc head")
            tf = torch.tensor([E.fnum(x) / args.fps for x in names], device=dev, dtype=torch.float32)
            gap = float(frame_gaps(tf).median()) if n > 1 else 1.0
            fl = intr[:, 0, 0]
            cxy = torch.stack([intr[:, 0, 2] + 0.5, intr[:, 1, 2] + 0.5], dim=-1)
            cam0 = torch.stack([(u[None] - cxy[:, 0, None, None]) / fl[:, None, None] * depth,
                                (v[None] - cxy[:, 1, None, None]) / fl[:, None, None] * depth, depth], dim=-1)
            xyz0 = torch.einsum("kij,khwj->khwi", c2w[:, :3, :3], cam0) + c2w[:, None, None, :3, 3]
            del cam0
            gvalid = torch.isfinite(xyz0).all(-1) & (depth > 1e-4)
            kept0 = gvalid & (conf > args.min_conf_thr)
            tol = float(anchor.cfg.get("dedup", 0.0) or 0.0) if args.disc_dedup is None else float(args.disc_dedup)
            td0 = time.time()
            drop = dedup_views(xyz0, depth, conf, kept0, c2w[:, :3, :3], c2w[:, :3, 3], fl, tol, pp=cxy) if tol > 0 else torch.zeros_like(kept0)
            kept = kept0 & ~drop
            nrm0 = pixel_normals(xyz0, depth)
            fp0 = depth / fl[:, None, None]
            Jp, rawp = J.permute(0, 2, 3, 1), imgs.permute(0, 2, 3, 1)
            wtp = wt.permute(0, 2, 3, 1) if observed else None
            fid = torch.arange(n, device=dev)[:, None, None].expand(n, h, w)

            def disc_map(mask):
                a_ = build_discs(xyz0, depth, mask, gvalid, c2w[:, :3, 3], c2w[:, :3, 0], nrm0, fp0, featpx, Jp, rawp, med=wtp,
                                 times=tf if anchor.cfg.get("four_d") else None, s_min=float(anchor.cfg["s_min"]), s_max=float(anchor.cfg["s_max"]))
                o_ = head_chunks(anchor, a_)
                gm = dict(xyz=o_["means"], means=o_["means"] * unit, scales=o_["scales"] * unit, quat=o_["quat"], opacity=o_["opacity"],
                          J=o_["J"], raw=o_["raw"], unit=unit, n_in=int(mask.sum()), n_out=o_["means"].shape[0], beta=o_["beta"], slot=o_["slot"])
                if "gate" in o_:
                    gm.update(gate=o_["gate"], tw=o_["tw_rel"], tb=o_["tb"], vel=o_["vel"], t_src=o_["t_src"])
                if "transient" in o_:
                    gm["transient"] = float(o_["transient"])
                return a_, o_, gm

            def single_map(i):
                m_ = kept0 & (fid == i)
                return disc_map(m_)[2] if int(m_.sum()) >= 16 else None

            da, ga, g = disc_map(kept)
            sp = (ga["scales"][:, :2] / da["s"]).float()
            q3 = torch.tensor([0.1, 0.5, 0.9], device=dev)
            qs = torch.quantile(sp.min(dim=-1).values[:: max(1, sp.shape[0] // 500000)], q3)
            print(f"[disc] {g['n_out'] / 1e6:.3f}M discs from {int(kept0.sum()) / 1e6:.2f}M kept pixels ({int(kept.sum()) / max(1, int(kept0.sum())):.3f} "
                  f"after one view per surface point within {tol:g}, {time.time() - td0:.0f}s), footprint from the point map on "
                  f"{float(da['shaped'].float().mean()):.3f} | in plane sigma over the spacing, smaller axis p10 / p50 / p90 "
                  f"{float(qs[0]):.2f} / {float(qs[1]):.2f} / {float(qs[2]):.2f} | largest axis {float(ga['scale_edges'].median()):.2f} median footprints | "
                  f"opacity mean {float(ga['opacity'].mean()):.3f}, below 0.5 on {float((ga['opacity'] < 0.5).float().mean()):.4f} | centre moved "
                  f"{float(ga['offset'].norm(dim=-1).mean()):.4f}"
                  + (f" | transient share (gate) mean {float(ga['gate'].mean()):.4f}, above 0.5 on {float((ga['gate'] > 0.5).float().mean()):.4f}, "
                     f"window {float(ga['transient']):g} s, frame gap {gap:.3f} s" if "gate" in ga else ""), flush=True)
            del da, drop
        elif anchor is not None:
            pa = {k: [] for k in ("xyz", "fp", "conf", "cam", "camx", "nrm", "vid", "feat", "J", "raw", "t") + (("med",) if observed else ())}
            pf = {k: [] for k in pa}
            tf = torch.tensor([E.fnum(x) / args.fps for x in names], device=dev, dtype=torch.float32)
            for i in range(n):
                f_, cx, cy = intr[i, 0, 0], intr[i, 0, 2] + 0.5, intr[i, 1, 2] + 0.5
                z = depth[i]
                xyz0 = torch.stack([(u - cx) / f_ * z, (v - cy) / f_ * z, z], -1) @ c2w[i, :3, :3].T + c2w[i, :3, 3]
                nrm = pixel_normals(xyz0[None], z[None])[0]
                good = torch.isfinite(xyz0).all(-1) & (z > 1e-4) & (conf[i] > args.min_conf_thr)
                k = int(good.sum())
                pa["xyz"].append(xyz0[good])
                pa["fp"].append((z / f_)[good])
                pa["conf"].append(conf[i][good])
                pa["cam"].append(c2w[i, :3, 3].expand(k, 3))
                pa["camx"].append(c2w[i, :3, 0].expand(k, 3))
                pa["nrm"].append(nrm[good])
                pa["vid"].append(torch.full((k,), i, device=dev, dtype=torch.long))
                pa["feat"].append(featpx[i][good])
                pa["J"].append(J[i].permute(1, 2, 0)[good])
                pa["raw"].append(imgs[i].permute(1, 2, 0)[good])
                pa["t"].append(tf[i].expand(k))
                if observed:
                    pa["med"].append(wt[i].permute(1, 2, 0)[good])
                if args.far_layer:
                    far = torch.isfinite(xyz0).all(-1) & (z > 1e-4) & ~good
                    kf = int(far.sum())
                    for k_, v_ in dict(xyz=xyz0[far], fp=(z / f_)[far], conf=conf[i][far], cam=c2w[i, :3, 3].expand(kf, 3), camx=c2w[i, :3, 0].expand(kf, 3),
                                       nrm=nrm[far], vid=torch.full((kf,), i, device=dev, dtype=torch.long), feat=featpx[i][far],
                                       J=J[i].permute(1, 2, 0)[far], raw=imgs[i].permute(1, 2, 0)[far], t=tf[i].expand(kf)).items():
                        pf[k_].append(v_)
                    if observed:
                        pf["med"].append(wt[i].permute(1, 2, 0)[far])
            del featpx
            pa_single = {i: {k: pa[k][i] for k in pa} for i in diag_idx}
            pa = {k: torch.cat(vv) for k, vv in pa.items()}
            gap = float(frame_gaps(tf).median()) if n > 1 else 1.0

            def anchor_map(p):
                a_ = build_anchors(p["xyz"], p["fp"], p["conf"], p["cam"], p["camx"], p["nrm"], p["vid"], p["feat"], p["J"],
                                   p["raw"], args.anchor_px, quadrants=bool(getattr(anchor, "scaffold", False)),
                                   cells=int(getattr(anchor, "cells", 2)),
                                   times=p["t"] if getattr(anchor, "cfg", {}).get("four_d") else None,
                                   detail=int(getattr(anchor, "cfg", {}).get("detail", 0)),
                                   detail_frac=float(getattr(anchor, "cfg", {}).get("detail_frac", 0.0)), med=p.get("med"))
                o_ = anchor(a_)
                gm = dict(xyz=o_["means"], means=o_["means"] * unit, scales=o_["scales"] * unit, quat=o_["quat"], opacity=o_["opacity"],
                          J=o_["J"], raw=o_["raw"], unit=unit, n_in=int(p["xyz"].shape[0]), n_out=o_["means"].shape[0])
                if "beta" in o_:
                    gm["beta"] = o_["beta"]
                if "gate" in o_:
                    gm.update(gate=o_["gate"], tw=o_["tw_rel"] * gap, tb=o_["tb"], vel=o_["vel"], t_src=o_["t_src"])
                if "transient" in o_:
                    gm["transient"] = o_["transient"]
                if "exist" in o_:
                    gm["exist"] = o_["exist"]
                if "slot" in o_:
                    gm["slot"] = o_["slot"]
                return a_, o_, gm

            def single_map(i):
                return anchor_map(pa_single[i])[2] if pa_single[i]["xyz"].shape[0] >= 16 else None

            anc, ga, g = anchor_map(pa)
            if args.far_layer:
                pf = {k: torch.cat(vv) for k, vv in pf.items()}
                if pf["xyz"].shape[0] >= 1000:
                    g_far = anchor_map(pf)[2]
                    zc_, zf_ = pa["fp"].median(), pf["fp"].median()
                    print(f"[far] {g_far['n_out'] / 1e6:.3f}M Gaussians from the {pf['xyz'].shape[0] / 1e6:.2f}M pixels the confidence filter leaves out "
                          f"({pf['xyz'].shape[0] / max(1, pf['xyz'].shape[0] + n_in):.3f} of the pixels with a depth), median footprint "
                          f"{float(zf_ / zc_.clamp_min(1e-9)):.2f} times the one of the map, opacity mean {float(g_far['opacity'].mean()):.3f}; "
                          f"drawn behind the map", flush=True)
            del pf
            if args.time_bucket > 0:
                order = torch.argsort(tf).tolist()
                kb, sb = int(args.time_bucket), max(1, int(args.time_bucket) // 2)
                for s0 in range(0, max(1, n - kb + sb), sb):
                    idx = order[s0:s0 + kb]
                    sel_ = torch.isin(pa["vid"], torch.tensor(idx, device=dev))
                    if not idx or int(sel_.sum()) < 1000:
                        continue
                    tmaps.append((float(tf[idx].mean()), anchor_map({k: v[sel_] for k, v in pa.items()})[2]))
                print(f"[time] {len(tmaps)} windows of {kb} map frames every {sb}: {sum(m_['n_out'] for _, m_ in tmaps) / 1e6:.2f}M Gaussians in all, "
                      f"{np.mean([m_['n_out'] for _, m_ in tmaps]) / 1e6:.3f}M per window (the map of all frames has {g['n_out'] / 1e6:.2f}M), a view "
                      f"is drawn from the window nearest in time", flush=True)
            del pa["feat"]
            if "exist" in ga:
                wq_ = torch.quantile(ga["tw_rel"].float()[:: max(1, ga["tw_rel"].numel() // 200000)], torch.tensor([0.05, 0.5, 0.95], device=dev))
                print(f"[4d] existence intervals: width p05/p50/p95 {float(wq_[0]):.2f}/{float(wq_[1]):.2f}/{float(wq_[2]):.2f} frame gaps "
                      f"(gap {gap:.3f} s), drawn with the widths times {args.exist_scale:g}", flush=True)
            elif "gate" in ga:
                dyn = (ga["opacity"] * ga["gate"].clamp(0, 1)) > 1.0 / 255.0
                print(f"[4d] gate mean {float(ga['gate'].mean()):.4f}, {int(dyn.sum())} slots with a dynamic copy "
                      f"({float(dyn.float().mean()):.4f}), velocity median {float(ga['vel'].norm(dim=-1).median()):.5f} units per s, "
                      f"frame gap {gap:.3f} s, beta mean {float(ga['beta'].mean()) if 'beta' in ga else 4.0:.2f}", flush=True)
            elif "beta" in ga:
                print(f"[beta] beta mean {float(ga['beta'].mean()):.2f}", flush=True)
            fpa = pa["fp"].median()
            se = ga["scale_edges"]
            print(f"[anchor] edge {args.anchor_px:g} footprints: {g['n_out'] / 1e6:.3f}M Gaussians from {n_in / 1e6:.2f}M pixels "
                  f"({g['n_out'] / n_in:.4f} per pixel), {float(anc['views'].mean()):.1f} views per anchor, largest axis "
                  f"{float((ga['scales'].max(-1).values / fpa).median()):.2f} median footprints, in edges median / p99 / max "
                  f"{float(se.median()):.2f} / {float(torch.quantile(se, 0.99)):.2f} / {float(se.max()):.2f}, offset "
                  f"{float(ga['offset'].norm(dim=-1).mean()):.3f} edges, non finite {int((~torch.isfinite(g['means']).all(-1)).sum())}",
                  flush=True)
            if "parent_kept" in ga:
                na = max(1, ga["n_anchor"])
                how = "always on" if anchor.cfg.get("always_on") else f"mode {anchor.mode}"
                print(f"[scaffold] {how}, {ga['n_anchor']} anchors: parents kept {ga['parent_kept'] / na:.2f}, children kept "
                      f"{ga['child_kept'] / na:.2f} of {ga['n_child'] / na:.2f} per anchor, {g['n_out'] / n_in:.4f} Gaussians per pixel, "
                      f"opacity mean {float(ga['opacity'].mean()):.3f}"
                      + (f", detail slots {ga['detail_kept'] / na:.2f} per anchor ({ga['detail_kept'] / max(1, g['n_out']):.2f} of the slots)"
                         if "detail_kept" in ga else ""), flush=True)
        else:
            def pixel_map(q):
                xyz_, m_, p_ = voxel_fuse(q["xyz"], q["conf"], q["fp"], dict(opacity=q["opacity"], J=q["J"], raw=q["raw"], zsrc=q["zsrc"]),
                                          dict(scales=q["scales"], quat=q["quat"]), args.voxel_px)
                return dict(xyz=xyz_, means=xyz_ * unit, scales=p_["scales"] * unit, quat=p_["quat"], opacity=m_["opacity"], J=m_["J"],
                            raw=m_["raw"], unit=unit, n_in=int(q["xyz"].shape[0]), n_out=xyz_.shape[0])

            def single_map(i):
                sel_ = pr["vid"] == i
                return pixel_map({k: v[sel_] for k, v in pr.items()}) if int(sel_.sum()) >= 16 else None

            g = pixel_map(pr)
            if phys is None:
                g["beta"] = torch.full((g["n_out"],), 4.0, device=dev)
    if args.load_map:
        mz_ = np.load(args.load_map)
        t32_ = lambda k: torch.from_numpy(mz_[k].astype(np.float32)).to(dev)
        xyz_ = t32_("xyz")
        g = dict(xyz=xyz_, means=xyz_ * unit, scales=t32_("scales") * unit, quat=F.normalize(t32_("quat"), dim=-1), opacity=t32_("opacity").reshape(-1),
                 J=t32_("color_clean") / 255.0, unit=unit, n_in=int(xyz_.shape[0]), n_out=int(xyz_.shape[0]),
                 beta=t32_("beta").reshape(-1) if "beta" in mz_.files else torch.full((int(xyz_.shape[0]),), 4.0, device=dev))
        g["raw"] = g["J"]
        g_far = None
        print(f"[map] post hoc map {args.load_map}: {g['n_out'] / 1e6:.2f}M Gaussians replace the feed forward ones, opacity mean "
              f"{float(g['opacity'].mean()):.3f} | kernel shape b " + ("learned or saved, median %.2f, p10 %.2f, p90 %.2f" % tuple(
                  float(x) for x in torch.quantile(g["beta"][:: max(1, g["n_out"] // 100000)], torch.tensor([0.5, 0.1, 0.9], device=dev)))
                  if "beta" in mz_.files else "not saved in the map, 4 for every primitive"), flush=True)
    sync()
    t_map = time.time() - t0
    print(f"[map] confidence > {args.min_conf_thr}: {n_in / 1e6:.2f}M of {n * h * w / 1e6:.2f}M pixels", flush=True)
    print(f"[map] {n_in / 1e6:.2f}M primitives, {g['n_out'] / 1e6:.2f}M after fusion, offset/depth "
          f"{float((act['offset'].norm(dim=-1) * ratio[:, None, None] / depth.clamp_min(1e-4))[ok].mean()):.4f}, "
          f"opacity {float(g['opacity'].mean()):.3f}, {t_map:.0f}s", flush=True)
    focal = float(intr[:, 0, 0].median())
    pp = (float(intr[:, 0, 2].median()) + 0.5, float(intr[:, 1, 2].median()) + 0.5)
    fnums = [E.fnum(x) for x in names]

    def med_of(order):
        if med is None:
            return {}
        idx = torch.as_tensor(np.asarray(order), device=dev)
        out = dict(params_D=med["params_D"][idx].mean(0), params_B=med["params_B"][idx].mean(0), B_inf=med["B_inf"][idx].mean(0))
        if "B_inf_map" in med:
            out["B_inf_map"] = med["B_inf_map"][idx].mean(0)
        if "beta_D_scale" in med:
            out["beta_D_scale"] = med["beta_D_scale"]
        return out

    def med_near(num):
        return med_of(np.argsort([abs(k - num) for k in fnums])[:2])

    def med_others(i):
        return med_of([j for j in np.argsort([abs(k - fnums[i]) for k in fnums]) if j != i][:2])

    want = dict(nearest=["nearest"], field=["field"], views=["views"], both=["nearest", "field"],
                all=["nearest", "field", "views"])[args.medium]
    field, views, medium_info, t_field = None, None, None, None
    if "field" in want or "views" in want:
        try:
            from model.medium_field import ViewMedium, binf_error, fit_medium_field, held_out_check
            tf = time.time()
            ho = held_out_check(med, c2w, intr, h, w, fnums, iters=args.medium_iters)
            sync()
            tfit = time.time()
            obs_w, veil_info = None, None
            if "field" in want and args.binf_veil and not args.load_field:
                from training.physics_splat import veil_terms
                al_, jp_, zs_ = [], [], []
                with torch.no_grad():
                    for i in range(n):
                        cu_ = c2w[i].clone()
                        cu_[:3, 3] = c2w[i, :3, 3] * unit
                        fi_, ci_ = float(intr[i, 0, 0]), (float(intr[i, 0, 2]) + 0.5, float(intr[i, 1, 2]) + 0.5)
                        one_ = lambda gm_: (render_view_beta(gm_["means"], gm_["opacity"], gm_["scales"], gm_["quat"],
                                                             gm_["J"] * light_scene[None] if (light_scene is not None and args.light_eval == "veil") else gm_["J"], cu_, fi_, h, w,
                                                             torch.zeros(3, device=dev), pp=ci_, betas=gm_["beta"], scale_factor=K_BETA4, eps2d=EPS2D_BETA4)
                                            if "beta" in gm_ else
                                            render_view(gm_["means"], gm_["opacity"], gm_["scales"], gm_["quat"], gm_["J"], cu_, fi_, h, w,
                                                        torch.zeros(3, device=dev), pp=ci_))
                        ji_, di_, a_ = one_(g)
                        if g_far is not None:
                            jf_, df_, af_ = one_(g_far)
                            ji_, di_, a_ = ji_ + (1.0 - a_) * jf_, di_ + (1.0 - a_) * df_, a_ + (1.0 - a_) * af_
                        al_.append(a_.reshape(h, w))
                        jp_.append(ji_.reshape(3, h, w))
                        zs_.append(MR.expected_depth(di_, a_, unit))
                    al_ = torch.stack(al_)
                    m_all = med_of(list(range(n)))
                    obs_w = dict(veil_terms(phys, m_all, al_, torch.stack(jp_), torch.stack(zs_), depth.float()), img=imgs.float())
                    em_ = al_ < 0.5
                    vr_, vs_ = obs_w["veil_reference"].mean(1), obs_w["veil_surface"].mean(1)
                    zr_ok = torch.isfinite(depth) & (depth > 1e-6)
                    veil_info = dict(empty=float(em_.float().mean()), veil_empty=float(vr_[em_].mean()) if bool(em_.any()) else 0.0,
                                     veil_empty_above_half=float((vr_[em_] > 0.5).float().mean()) if bool(em_.any()) else 0.0,
                                     veil_covered=float(vs_[~em_].mean()) if bool((~em_).any()) else 0.0,
                                     depth_empty_over_covered=float(depth[em_ & zr_ok].median() / depth[~em_ & zr_ok].median().clamp_min(1e-6))
                                     if bool((em_ & zr_ok).any()) and bool((~em_ & zr_ok).any()) else 0.0,
                                     empty_without_depth=float((em_ & ~zr_ok).float().sum() / em_.float().sum().clamp_min(1.0)), prior=args.binf_prior)
                print(f"[medium field] veil fit: {veil_info['empty']:.3f} of the map frame pixels have no primitive, their backbone depth is "
                      f"{veil_info['depth_empty_over_covered']:.2f} times the depth of the covered pixels (median), veil share 1 - exp(-beta_B z) there "
                      f"{veil_info['veil_empty']:.3f} (above 0.5 on {veil_info['veil_empty_above_half']:.2f} of them, no depth on "
                      f"{veil_info['empty_without_depth']:.2f}), on the covered pixels {veil_info['veil_covered']:.3f}", flush=True)
            if "field" in want and args.load_field:
                from model.medium_field import MediumField
                field = MediumField.from_state(torch.load(args.load_field, map_location="cpu", weights_only=False)).to(dev).eval()
                print(f"[medium field] post hoc field {args.load_field} replaces the field fitted at map time", flush=True)
            elif "field" in want:
                field = (fit_medium_field(med, c2w, intr, h, w, iters=args.medium_iters) if obs_w is None else
                         fit_medium_field(med, c2w, intr, h, w, iters=args.medium_iters, step=8, obs=obs_w, prior=args.binf_prior))
                sync()
                t_field = time.time() - tfit
                torch.save(field.state(), os.path.join(args.out_dir, "medium_field.pt"))
                if veil_info is not None:
                    veil_info["moved"] = binf_error(field, med, c2w, intr, list(range(n)), h, w)
                    print(f"[medium field] veil fit: B_inf of the field differs from the B_inf of the head by {veil_info['moved']:.4f} on the map frames (mean absolute)", flush=True)
            if "views" in want:
                tv = time.time()
                views = ViewMedium(med, c2w, intr, h, w)
                sync()
                t_field = (t_field or 0.0) + time.time() - tv
            medium_info = dict(ho, seconds=time.time() - tf, seconds_fit=t_field, seconds_check=tfit - tf)
            if veil_info is not None:
                medium_info["binf_veil"] = veil_info
            print(f"[medium field] B_inf error on {ho['n_left_out']} left out map frames: field {ho['field']:.4f}, views "
                  f"{ho['views']:.4f}, mean of the two nearest frames {ho['nearest']:.4f} | spread over the frames of params_D "
                  f"{ho['spread_params_D']:.4f}, of B_inf {ho['spread_binf']:.4f} | fit of the medium {t_field or 0.0:.0f} s (counted in the mapping), "
                  f"held out check {tfit - tf:.0f} s (not counted)", flush=True)
        except Exception as e:
            print(f"[medium field] failed, only the medium of the nearest frames is scored: {type(e).__name__}: {e}", flush=True)
            field, views, t_field = None, None, None
    modes = [m for m in want if m == "nearest" or (m == "field" and field is not None) or (m == "views" and views is not None)]
    if not modes:
        modes = ["nearest"]
    sfx = {m: ("" if m == modes[0] else "_" + m) for m in ("nearest", "field", "views")}
    tag = {m: ("" if m == modes[0] else " " + m) for m in ("nearest", "field", "views")}
    print(f"[medium] held out views use {modes[0]}" + (f", also scored with {', '.join(modes[1:])}" if len(modes) > 1 else ""), flush=True)

    ws_tab = None
    if args.ws_medium:
        wz_ = np.load(args.ws_medium)
        ws_tab = torch.from_numpy(np.concatenate([wz_["rgb"], wz_["bs"], wz_["attn"]], -1)).float().permute(2, 0, 1)[None].to(dev)
        print(f"[medium] WaterSplatting medium table {args.ws_medium}: {ws_tab.shape[2]}x{ws_tab.shape[3]} directions, colour mean "
              f"{[round(float(x), 3) for x in ws_tab[0, :3].mean((1, 2))]}, backscatter {[round(float(x), 4) for x in ws_tab[0, 3:6].mean((1, 2))]}, "
              f"attenuation {[round(float(x), 4) for x in ws_tab[0, 6:].mean((1, 2))]} per Stage 1 unit", flush=True)

    def ws_maps(pose, f, c, hw):
        hh, ww = hw
        v_, u_ = torch.meshgrid(torch.arange(hh, device=dev, dtype=torch.float32) + 0.5, torch.arange(ww, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
        d_ = torch.stack([(u_ - c[0]) / f, (v_ - c[1]) / f, torch.ones_like(u_)], -1)
        d_ = F.normalize(d_ @ pose[:3, :3].float().T, dim=-1)
        el_ = torch.asin(d_[..., 1].clamp(-1.0, 1.0))
        az_ = torch.atan2(d_[..., 0], d_[..., 2])
        grid_ = torch.stack([az_ / np.pi, el_ / (np.pi / 2)], -1)[None]
        s_ = torch.nn.functional.grid_sample(ws_tab, grid_, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
        return s_[..., :3].contiguous(), s_[..., 3:6].contiguous(), s_[..., 6:].contiguous()

    def medium_for(mode, num, pose, f=focal, c=pp):
        if phys is None:
            return {}
        if mode == "field":
            return field.medium_at(pose, f, c, h, w)
        if mode == "views":
            return views.medium_at(pose, f, c, h, w)
        return med_near(num)

    def at_time(t, gm=None):
        """The map gm (default g) at time t: the static and dynamic copies of a 4D scaffold (model/anchor_head.py
        slot_at_time) with xyz in Stage 1 units and means in render units, gm itself for a static map."""
        if gm is None and tmaps and t is not None:
            gm = tmaps[min(range(len(tmaps)), key=lambda j_: abs(tmaps[j_][0] - float(t)))][1]
        gm = g if gm is None else gm
        if t is None or "gate" not in gm or (float(gm.get("exist", 0.0) or 0.0) > 0.0 and args.exist_scale <= 0.0):
            return gm
        gt_ = slot_at_time(dict(means=gm["xyz"], opacity=gm["opacity"], scales=gm["scales"], quat=gm["quat"], J=gm["J"],
                                beta=gm["beta"], gate=gm["gate"], tw=gm["tw"] * (float(args.exist_scale) if gm.get("exist") else 1.0),
                                tb=gm["tb"], vel=gm["vel"], t_src=gm["t_src"],
                                transient=gm.get("transient", 0.0), exist=gm.get("exist", 0.0)), t)
        return dict(gt_, xyz=gt_["means"], means=gt_["means"] * unit)

    def rv(gg, colors, cu, f, hh, ww, bg, c):
        if "beta" in gg:
            return render_view_beta(gg["means"], gg["opacity"], gg["scales"], gg["quat"], colors, cu, f, hh, ww, bg, pp=c,
                                    betas=gg["beta"], scale_factor=K_BETA4, eps2d=EPS2D_BETA4)
        return render_view(gg["means"], gg["opacity"], gg["scales"], gg["quat"], colors, cu, f, hh, ww, bg, pp=c)

    def stack(t, gm):
        if gm is not None:
            return [gm]
        fill = bool(args.time_fill and tmaps and t is not None)
        return ([None, g] if fill else [None]) + ([g_far] if g_far is not None else [])

    def zmap(dacc, a, hw):
        a = a.reshape(hw[0], hw[1])
        d = dacc.reshape(hw[0], hw[1]) / a.clamp_min(1e-6) / float(unit)
        return torch.where((a > 0.05) & torch.isfinite(d) & (d > 1e-6), d, torch.zeros_like(d))

    def render(pose, m1, f=focal, c=pp, hw=(h, w), which="underwater", t=None, gm=None, alpha=False, depth=False, dry=False):
        ls = stack(t, gm)
        if len(ls) == 1 or not (args.medium_raster == "preshade" and (which == "restored" or "B_inf_map" in m1)):
            return render_one(pose, m1, f, c, hw, which, t, gm, alpha, depth=depth, dry=dry)
        img_, tr_, dz_ = 0.0, 1.0, 0.0
        if which == "restored":
            cu_ = pose.clone()
            cu_[:3, 3] = pose[:3, 3] * unit
            for l_ in ls:
                gl_ = at_time(t, l_)
                r_, d_, a_ = rv(gl_, gl_["J"], cu_, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
                img_ = img_ + tr_ * r_
                dz_ = dz_ + tr_ * d_.reshape(1, hw[0], hw[1])
                tr_ = tr_ * (1.0 - a_.reshape(1, hw[0], hw[1]))
            return (img_, 1.0 - tr_[0], zmap(dz_, 1.0 - tr_, hw)) if depth else img_
        for l_ in ls:
            o_, a_, d_ = render_one(pose, m1, f, c, hw, which, t, l_, True, obj=True)
            img_ = img_ + tr_ * o_
            dz_ = dz_ + tr_ * d_.reshape(1, hw[0], hw[1])
            tr_ = tr_ * (1.0 - a_.reshape(1, hw[0], hw[1]))
        img_ = img_ + tr_ * background(m1, hw[0], hw[1]).float()
        if depth:
            return img_, 1.0 - tr_[0], zmap(dz_, 1.0 - tr_, hw)
        return (img_, 1.0 - tr_[0]) if alpha else img_

    def render_one(pose, m1, f=focal, c=pp, hw=(h, w), which="underwater", t=None, gm=None, alpha=False, obj=False, depth=False, dry=False):
        gg = at_time(t, gm)
        cu = pose.clone()
        cu[:3, 3] = pose[:3, 3] * unit
        if which == "restored":
            im_, d_, a_ = rv(gg, gg["J"], cu, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
            return (im_, a_.reshape(hw[0], hw[1]), zmap(d_, a_, hw)) if depth else im_
        if ws_tab is not None:
            with torch.no_grad():
                dry_, dacc, a0 = rv(gg, gg["J"], cu, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
                m_rgb, m_bs, m_attn = ws_maps(pose, f, c, hw)
            img, _, _ = MR.render_medium_view(gg["means"], gg["opacity"], gg["scales"], gg["quat"], gg["J"], gg["beta"], cu, f, hw[0], hw[1],
                                              c, m_rgb, m_bs / float(unit), m_attn / float(unit), scale_factor=K_BETA4, eps2d=EPS2D_BETA4)
            if depth:
                return (img, a0.reshape(hw[0], hw[1]), zmap(dacc, a0, hw), dry_) if dry else (img, a0.reshape(hw[0], hw[1]), zmap(dacc, a0, hw))
            if obj:
                return img, a0.reshape(hw[0], hw[1]), dacc
            return (img, a0.reshape(hw[0], hw[1])) if alpha else img
        if phys is None:
            im_, d_, a_ = rv(gg, gg["J"], cu, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
            if depth:
                return (im_, a_.reshape(hw[0], hw[1]), zmap(d_, a_, hw), im_) if dry else (im_, a_.reshape(hw[0], hw[1]), zmap(d_, a_, hw))
            if obj:
                return im_, a_.reshape(hw[0], hw[1]), d_
            return (im_, a_.reshape(hw[0], hw[1])) if alpha else im_
        Jw = gg["J"] * light_scene[None] if light_scene is not None else gg["J"]
        if args.medium_raster == "s2" and "beta" in gg:
            with torch.no_grad():
                dry_, dacc, a0 = rv(gg, Jw, cu, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
                m_rgb, m_bs, m_attn = MR.medium_maps(phys, m1, MR.expected_depth(dacc, a0, unit), unit)
            img, _, _ = MR.render_medium_view(gg["means"], gg["opacity"], gg["scales"], gg["quat"], Jw, gg["beta"], cu, f, hw[0], hw[1],
                                              c, m_rgb, m_bs, m_attn, scale_factor=K_BETA4, eps2d=EPS2D_BETA4, deconf=bool(args.grad_deconf))
            if depth:
                return (img, a0.reshape(hw[0], hw[1]), zmap(dacc, a0, hw), dry_) if dry else (img, a0.reshape(hw[0], hw[1]), zmap(dacc, a0, hw))
            return (img, a0.reshape(hw[0], hw[1])) if alpha else img
        xc = (gg["xyz"] - pose[:3, 3]) @ pose[:3, :3]
        zc = xc[:, 2]
        if "B_inf_map" not in m1:
            col = underwater_colours(phys, Jw, zc, m1)
            img, d_, alp = rv(gg, col, cu, f, hw[0], hw[1], m1["B_inf"].float().contiguous(), c)
            if depth:
                return img, alp.reshape(hw[0], hw[1]), zmap(d_, alp, hw)
            return (img, alp.reshape(hw[0], hw[1])) if alpha else img
        # direction dependent B_inf: the map of the Stage 1 grid (h, w) sampled at the pixel of every primitive,
        # open water the map resampled to the render size
        zs = torch.where(zc > 1e-6, zc, torch.ones_like(zc))
        uv = torch.stack([(f * xc[:, 0] / zs + c[0]) * w / hw[1], (f * xc[:, 1] / zs + c[1]) * h / hw[0]], dim=-1)
        col = underwater_colours(phys, Jw, zc, m1, uv)
        img, d_, alp = rv(gg, col, cu, f, hw[0], hw[1], torch.zeros(3, device=dev), c)
        if obj:
            return img, alp.reshape(hw[0], hw[1]), d_
        img = img + (1.0 - alp.reshape(1, hw[0], hw[1])) * background(m1, hw[0], hw[1]).float()
        if depth:
            return img, alp.reshape(hw[0], hw[1]), zmap(d_, alp, hw)
        return (img, alp.reshape(hw[0], hw[1])) if alpha else img

    water_ok = bool(args.water_align and modes[0] == "field" and args.medium_raster == "s2")
    if args.water_align and not water_ok:
        print(f"[water] the water modelled alignment needs the medium field and the s2 rasteriser (medium {modes[0]}, rasteriser {args.medium_raster}), "
              f"its rows are left out", flush=True)

    def water_parts(pose, num, half=True):
        p_ = pose if torch.is_tensor(pose) else torch.as_tensor(np.asarray(pose), dtype=torch.float32, device=dev)
        p_ = p_.float().to(dev)
        m_ = medium_for(modes[0], num, p_)
        k_ = 2 if half and h % 2 == 0 and w % 2 == 0 else 1
        I_, a_, z_, J_ = render(p_, m_, f=focal / k_, c=(pp[0] / k_, pp[1] / k_), hw=(h // k_, w // k_), which="underwater", t=num / args.fps, depth=True,
                                dry=True)
        B_ = background(m_, h, w).float()
        if k_ > 1:
            B_ = F.avg_pool2d(B_[None], k_)[0]

        def betas_(zz):
            bD_, bB_ = beta_at(phys, m_, zz)
            return bD_.float(), bB_.float()

        return dict(I=I_, J=J_.clamp_min(0.0), alpha=a_.reshape(h // k_, w // k_), depth=z_, binf=B_, betas=betas_, level=0 if k_ == 1 else 1, medium=m_)

    def refine(p0, gt, m1, t=None):
        if args.pose_iters <= 0:
            return p0
        dr = torch.zeros(3, device=dev, requires_grad=True)
        dt = torch.zeros(3, device=dev, requires_grad=True)
        opt = torch.optim.Adam([dr, dt], lr=args.pose_lr)

        def pose():
            d = torch.eye(4, device=dev)
            d[:3, :3] = E.axis_angle_to_matrix(dr)
            d[:3, 3] = dt / float(unit)
            return p0 @ d

        for _ in range(args.pose_iters):
            opt.zero_grad(set_to_none=True)
            F.l1_loss(render(pose(), m1, t=t), gt).backward()
            opt.step()
        return pose().detach()

    from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)

    def score(img, gt):
        img = img.clamp(0.0, 1.0)
        return [float(-10.0 * torch.log10(((img - gt) ** 2).mean() + 1e-12)), float(tm_ssim(img[None], gt[None], data_range=1.0)),
                float(lp(img[None], gt[None]))]

    out = {"scene": args.scene_dir, "head": src, "lora": args.lora, "physics": args.physics, "frames_in_map": n,
           "primitives_before_fusion": n_in, "primitives": g["n_out"], "seconds_map": t_map, "seconds_load": t_load, "seconds_gaussian_map": t_map - t_load,
           "seconds_medium_field": t_field, "stage1_restored_frames": n_s1,
           "beta_D_scale": args.phys_beta_D_scale, "clean_depth": not args.no_clean_depth, "medium": modes, "medium_primary": modes[0], "medium_field": medium_info, "far_layer": int(g_far["n_out"]) if g_far is not None else 0,
           "medium_raster": args.medium_raster if "beta" in g else "preshade",
           "time_fill": bool(args.time_fill and tmaps),
           "time_bucket": ({"frames": int(args.time_bucket), "windows": len(tmaps), "primitives_all_windows": int(sum(m_["n_out"] for _, m_ in tmaps)),
                            "primitives_per_window": float(np.mean([m_["n_out"] for _, m_ in tmaps]))} if tmaps else None),
           "scaffold_mode": None if anchor is None or not getattr(anchor, "scaffold", False) else ("always on" if anchor.cfg.get("always_on") else anchor.mode),
           "beta_fixed": float(getattr(anchor, "cfg", {}).get("beta_fixed", 0.0) or 0.0) if anchor is not None else 0.0,
           "anchor_cfg": dict(anchor.cfg) if anchor is not None else None}
    refined = []
    with torch.no_grad():
        for mode in modes:
            own, own_r = [], []
            for i in range(0, n, max(1, n // 12)):
                fi, ci = float(intr[i, 0, 0]), (float(intr[i, 0, 2]) + 0.5, float(intr[i, 1, 2]) + 0.5)
                m1 = medium_for(mode, fnums[i], c2w[i], fi, ci)
                ti_ = fnums[i] / args.fps
                own.append(score(render(c2w[i], m1, fi, ci, t=ti_), imgs[i]))
                if mode == modes[0] and not observed:
                    own_r.append(score(render(c2w[i], m1, fi, ci, which="restored", t=ti_), J[i]))
            out["map_frames_underwater" + sfx[mode]] = np.mean(own, 0).tolist()
            if own_r:
                out["map_frames_restored_vs_stage1"] = np.mean(own_r, 0).tolist()
            print("[map frames%s] underwater %.2f / %.4f / %.4f" % (tag[mode], *out["map_frames_underwater" + sfx[mode]])
                  + (" | restored against the Stage 1 restored frame %.2f / %.4f / %.4f" % tuple(out["map_frames_restored_vs_stage1"])
                     if own_r else ""), flush=True)
        if "beta" in g and args.medium_raster == "s2":
            pair, other = [], []
            for i in range(0, n, max(1, n // 12)):
                fi, ci = float(intr[i, 0, 0]), (float(intr[i, 0, 2]) + 0.5, float(intr[i, 1, 2]) + 0.5)
                m1 = medium_for(modes[0], fnums[i], c2w[i], fi, ci)
                r_s2 = render(c2w[i], m1, fi, ci, t=fnums[i] / args.fps)
                args.medium_raster = "preshade"
                r_pre = render(c2w[i], m1, fi, ci, t=fnums[i] / args.fps)
                args.medium_raster = "s2"
                pair.append(float(-10.0 * torch.log10((r_s2.clamp(0, 1) - r_pre.clamp(0, 1)).square().mean() + 1e-12)))
                other.append(score(r_pre, imgs[i]))
            out["raster_check"] = {"psnr_s2_against_preshade": float(np.mean(pair)), "psnr_min": float(np.min(pair)),
                                   "map_frames_underwater_preshade": np.mean(other, 0).tolist()}
            print("[raster] s2 against preshade on %d map frames: %.2f dB (lowest %.2f) | preshade underwater %.2f / %.4f / %.4f"
                  % (len(pair), np.mean(pair), np.min(pair), *out["raster_check"]["map_frames_underwater_preshade"]), flush=True)

    if diag_idx:
        def psnr_m(img, gt_, m=None):
            e = (img.clamp(0.0, 1.0) - gt_).square()
            if m is not None:
                if int(m.sum()) < 50:
                    return float("nan")
                e = e[:, m]
            return float(-10.0 * torch.log10(e.mean() + 1e-12))

        drows = []
        with torch.no_grad():
            for i in diag_idx:
                fi, ci = float(intr[i, 0, 0]), (float(intr[i, 0, 2]) + 0.5, float(intr[i, 1, 2]) + 0.5)
                ti_ = fnums[i] / args.fps
                gt_i = imgs[i]
                m_own, m_nb = med_of([i]), med_others(i)
                img_f, a_f = render(c2w[i], m_own, fi, ci, t=ti_, alpha=True)
                img_n = render(c2w[i], m_nb, fi, ci, t=ti_)
                gs = single_map(i)
                water = background(m_own, h, w).float() if "B_inf_map" in m_own else m_own["B_inf"].float()[:, None, None].expand(3, h, w)
                if gs is not None and gs["n_out"] > 0:
                    img_s, a_s = render(c2w[i], m_own, fi, ci, t=ti_, gm=gs, alpha=True)
                else:
                    img_s, a_s = water, torch.zeros(h, w, device=dev)
                cf, cs = a_f > 0.5, a_s > 0.5
                ef = (img_f.clamp(0.0, 1.0) - gt_i).square().sum(0)
                r = dict(frame=fnums[i], cover_fused=float(cf.float().mean()), cover_single=float(cs.float().mean()), gauss_single=0 if gs is None else int(gs["n_out"]),
                         fused=psnr_m(img_f, gt_i), single=psnr_m(img_s, gt_i), fused_nearest_other_medium=psnr_m(img_n, gt_i),
                         water=psnr_m(water, gt_i), fused_covered=psnr_m(img_f, gt_i, cf), fused_uncovered=psnr_m(img_f, gt_i, ~cf),
                         fused_on_single_cover=psnr_m(img_f, gt_i, cs), single_on_single_cover=psnr_m(img_s, gt_i, cs),
                         uncovered_error_share=float(ef[~cf].sum() / ef.sum().clamp_min(1e-12)))
                drows.append(r)
                del gs
                print(f"[diag] frame {r['frame']}: cover fused {r['cover_fused']:.2f} single {r['cover_single']:.2f} | PSNR fused {r['fused']:.2f} "
                      f"(covered {r['fused_covered']:.2f}, uncovered {r['fused_uncovered']:.2f}, {100 * r['uncovered_error_share']:.0f}% of the "
                      f"squared error uncovered) | on the single view cover: fused {r['fused_on_single_cover']:.2f} single "
                      f"{r['single_on_single_cover']:.2f} | fused with the medium of the two nearest other frames "
                      f"{r['fused_nearest_other_medium']:.2f} | water alone {r['water']:.2f}", flush=True)
        dmean = {k: float(np.nanmean([r[k] for r in drows])) for k in drows[0] if k != "frame"}
        out["diag"] = dict(frames=drows, mean=dmean)
        print(f"[diag mean] {len(drows)} map frames, own medium: fused {dmean['fused']:.2f} dB, single view {dmean['single']:.2f} dB, "
              f"water alone {dmean['water']:.2f} dB | cover fused {dmean['cover_fused']:.2f} single {dmean['cover_single']:.2f} | fused "
              f"covered {dmean['fused_covered']:.2f} uncovered {dmean['fused_uncovered']:.2f}, {100 * dmean['uncovered_error_share']:.0f}% of the "
              f"squared error uncovered | on the single view cover: fused {dmean['fused_on_single_cover']:.2f} single "
              f"{dmean['single_on_single_cover']:.2f} | medium of the nearest other frames {dmean['fused_nearest_other_medium']:.2f}", flush=True)

    if args.data_dir and not (args.bench or args.proto or args.gscpe):
        split = json.load(open(os.path.join(args.data_dir, "split.json")))
        centre = set(E.fnum(x) for x in split.get("centre_files", []))
        tests = sorted(split["test_files"], key=E.fnum)
        start = E.interpolate_poses(c2w.cpu().numpy().astype(np.float64), [E.fnum(x) for x in tests], fnums)
        from PIL import Image
        os.makedirs(os.path.join(args.out_dir, "restored"), exist_ok=True)
        out["eval_hw"] = [h, w]
        for mode in modes:
            rows = []
            for j, name in enumerate(tests):
                gt = E.load_image(frame_image(args, name), max(h, w)).to(dev)
                num = E.fnum(name)
                p0 = torch.tensor(start[j], dtype=torch.float32, device=dev)
                m0 = medium_for(mode, num, p0)
                with torch.no_grad():
                    before = score(render(p0, m0, t=num / args.fps), gt)
                p1 = refine(p0, gt, m0, t=num / args.fps)
                with torch.no_grad():
                    m1 = medium_for(mode, num, p1)
                    pred = render(p1, m1, t=num / args.fps)
                    after = score(pred, gt)
                    rest = render(p1, m1, which="restored", t=num / args.fps).clamp(0, 1)
                    if mode == modes[0]:
                        Image.fromarray((rest.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
                            os.path.join(args.out_dir, "restored", os.path.splitext(name)[0] + ".jpg"), quality=95)
                    if j < args.save_images:
                        row = torch.cat([gt, pred.clamp(0, 1), rest], dim=2)
                        Image.fromarray((row.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
                            os.path.join(args.out_dir, "%s_gt_underwater_restored%s.jpg" % (os.path.splitext(name)[0], sfx[mode])),
                            quality=92)
                if mode == modes[0] and len(refined) < args.gate_test:
                    refined.append((num, p1, m1, gt))
                rows.append({"frame": num, "centre": num in centre, "dist": min(abs(num - k) for k in fnums), "before": before, "after": after})
                print("%06d %s%s before %.2f / %.4f / %.4f after %.2f / %.4f / %.4f" % (
                    num, "centre" if num in centre else "side  ", tag[mode], *before, *after), flush=True)

            def agg(sel):
                r = [x for x in rows if sel(x)]
                return {"n": len(r), **{k: np.mean([x[k] for x in r], 0).tolist() for k in ("before", "after")}} if r else None

            s = sfx[mode]
            out.update({"all" + s: agg(lambda r: True), "centre" + s: agg(lambda r: r["centre"]),
                        "side" + s: agg(lambda r: not r["centre"]), "frames" + s: rows})
            for k in ("all", "centre", "side"):
                a = out[k + s]
                if a:
                    print("[%s%s] n %d | underwater before %.3f / %.4f / %.4f after %.3f / %.4f / %.4f" % (
                        k, tag[mode], a["n"], *a["before"], *a["after"]))
    if args.overlap > 0:
        import map_overlap as MO
        with torch.no_grad():
            ov = MO.overlap_stats(g["xyz"].cpu().numpy(), (g["scales"] / unit).cpu().numpy(), g["beta"].cpu().numpy() if "beta" in g else None)
            rows = {1: [], 2: [], 4: []}
            for i in sorted(set(np.linspace(0, n - 1, args.overlap).round().astype(int).tolist())):
                fi, ci = float(intr[i, 0, 0]), (float(intr[i, 0, 2]) + 0.5, float(intr[i, 1, 2]) + 0.5)
                m_own = med_of([i])
                solid = (conf[i] > args.min_conf_thr)[None].float()
                for zf in rows:
                    _, alp = render(c2w[i], m_own, fi * zf, (zf * (ci[0] - 0.5 * w * (1 - 1 / zf)), zf * (ci[1] - 0.5 * h * (1 - 1 / zf))),
                                    t=fnums[i] / args.fps, alpha=True)
                    x0, y0 = 0.5 * w * (1 - 1 / zf), 0.5 * h * (1 - 1 / zf)
                    ys = ((torch.arange(h, device=dev) + 0.5) / zf + y0).long().clamp(0, h - 1)
                    xs = ((torch.arange(w, device=dev) + 0.5) / zf + x0).long().clamp(0, w - 1)
                    m = solid[0][ys][:, xs] > 0.5
                    if int(m.sum()) >= 50:
                        rows[zf].append(float((alp[m] > 0.5).float().mean()))
            ov["cover"] = {f"x{zf}": float(np.mean(v)) if v else None for zf, v in rows.items()}
        out["overlap"] = ov
        print(f"[overlap] sigma over the nearest neighbour distance, percentiles 10 / 50 / 90: largest axis "
              f"{' / '.join('%.2f' % v for v in ov['major_over_nn'])}, middle axis {' / '.join('%.2f' % v for v in ov['middle_over_nn'])} | "
              f"confident pixels with alpha > 0.5 at 1x / 2x / 4x focal: {ov['cover']['x1']} / {ov['cover']['x2']} / {ov['cover']['x4']}", flush=True)
    if args.gate_test > 0 and anchor is not None and "gate" in g and "slot" in g:
        import gate_metric as GM
        with torch.no_grad():
            kind = GM.slot_kind(g["slot"], anchor.cells)
            cs = GM.cross_frame_scores(g["xyz"], g["raw"], imgs, depth, conf, intr, c2w, args.min_conf_thr)
            seen = cs["n_seen"] >= 3
            gt_ = dict(type_r2=GM.type_r2(g["gate"], kind), slots_seen_by_3_frames=float(seen.float().mean()),
                       see_through_mean=float(cs["see_through"][seen].mean()),
                       auc_see_through=GM.within_type_auc(g["gate"][seen], cs["see_through"][seen], kind[seen]),
                       auc_colour=GM.within_type_auc(g["gate"][seen], cs["resid"][seen], kind[seen]))
            gen = torch.Generator().manual_seed(0)
            gates = dict(map=g["gate"], shuffled=GM.shuffle_within_type(g["gate"].cpu(), kind.cpu(), gen).to(dev), zero=torch.zeros_like(g["gate"]))
            ps = {k: [] for k in gates}
            for num, p1, m1, gt in refined:
                for k, gv in gates.items():
                    ps[k].append(score(render(p1, m1, t=num / args.fps, gm=dict(g, gate=gv)), gt)[0])
            gt_.update(frames=[r[0] for r in refined], psnr={k: float(np.mean(v)) if v else None for k, v in ps.items()})
            if refined:
                gt_["psnr_map_minus_shuffled"] = gt_["psnr"]["map"] - gt_["psnr"]["shuffled"]
                gt_["psnr_map_minus_zero"] = gt_["psnr"]["map"] - gt_["psnr"]["zero"]
        out["gate_test"] = gt_
        print(f"[gate test] kind explains {gt_['type_r2']:.3f} of the gate variance | rank agreement inside a kind (0.5 = none): see "
              f"through {gt_['auc_see_through']['mean']:.3f}, colour change {gt_['auc_colour']['mean']:.3f} | held out PSNR on "
              f"{len(refined)} frames: map gate {gt_['psnr']['map']}, shuffled inside a kind {gt_['psnr']['shuffled']}, gate 0 {gt_['psnr']['zero']}",
              flush=True)
    with torch.no_grad():
        ms = map_stats(g, c2w, fnums, args.fps, focal)
    if ms:
        out["map_stats"] = ms
        print("[map stats] in air colour by the distance to the nearest map camera in time, quarters near to far, (G+B)/2 over R: %s (flat when no "
              "water is left in it) | slots farther than twice the median distance %.3f | faint wide slots (opacity < 0.1, largest axis > 4 pixel "
              "footprints) %.3f of the slots, %.3f of the parent slots" % (" / ".join("%.2f" % x for x in ms["gb_over_r"]), ms["far_share"],
                                                                             ms["faint_wide"], ms["faint_wide_parent"]), flush=True)
    u8 = lambda c: (c.clamp(0, 1) * 255).round().byte().cpu().numpy()
    extra = {k: g[k].detach().float().cpu().numpy() for k in ("beta", "gate", "tw", "tb", "vel", "t_src") if k in g}
    if "slot" in g:
        extra["slot"] = g["slot"].cpu().numpy().astype(np.int16)
    if field is not None:
        from model.medium_field import export_arrays
        extra.update(export_arrays(field, phys.coupling))
    np.savez_compressed(os.path.join(args.out_dir, "map.npz"), xyz=g["xyz"].float().cpu().numpy(),
                        scales=(g["scales"] / unit).half().cpu().numpy(), quat=g["quat"].half().cpu().numpy(),
                        opacity=g["opacity"].reshape(-1).half().cpu().numpy(), color_clean=u8(g["J"]),
                        kf_c2w=c2w.cpu().numpy(), frame_c2w=c2w.cpu().numpy(), focal=np.float32(focal), pp=np.float32(pp),
                        hw=np.int32([h, w]), kernel="beta" if "beta" in g else "gauss",
                        restored="head_observed" if observed else "swimm3r_stage1", **extra)
    text, gshort = None, None
    if (args.proto or args.gscpe) and args.data_dir:
        import bench_proto
        import loc_ff
        import loc_geom
        split = json.load(open(args.split_json or os.path.join(args.data_dir, "split.json")))
        tests = sorted(split["test_files"], key=E.fnum)
        poses_np = c2w.cpu().numpy().astype(np.float64)
        loc = loc_ff.Localizer(net, feat, depth, conf, intr, c2w, focal, pp, args.min_conf_thr, dev, subsample=args.loc_subsample,
                               reproj=args.loc_reproj)
        map_geo = None
        if args.loc_geometry == "map":
            with torch.no_grad():
                dz_, al_ = [], []
                for i_ in range(n):
                    _, a1_, d1_ = render(c2w[i_], None, which="restored", t=E.fnum(names[i_]) / args.fps, depth=True)
                    dz_.append(d1_.reshape(h, w).float())
                    al_.append(a1_.reshape(h, w).float())
                map_geo = (torch.stack(dz_), torch.stack(al_))
                gi_ = loc.set_map_geometry(*map_geo)
            print(f"[loc] 3D points of the map frames from the Gaussian map (water free render at the pose of each frame, alpha > 0.5): on "
                  f"{gi_['valid_map']:.3f} of the pixels, the Stage 1 depth above confidence {args.min_conf_thr:g} holds {gi_['valid_stage1']:.3f}, "
                  f"both {gi_['both']:.3f} | rendered depth against the Stage 1 depth where both hold: median "
                  + ("%.2f %%, p90 %.2f %%" % (100 * gi_["rel_median"], 100 * gi_["rel_p90"]) if gi_["rel_median"] is not None else "no common pixel"),
                  flush=True)
        else:
            print(f"[loc] 3D points of the map frames from the Stage 1 depth above confidence {args.min_conf_thr:g} (--loc_geometry stage1)", flush=True)
        if args.trt_encoder and args.gscpe and dev.type == "cuda":
            try:
                import trt_encoder
                trt_encoder.attach(loc, net, args.lora or "public_mast3r", h, w, dev, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "trt"),
                                   [imgs[i] for i in range(min(3, n))], log=lambda m: print(m, flush=True),
                                   modes=tuple(m_ for m_ in os.environ.get("TRT_MODES", "fp16,mixed,tf32,fp32").split(",") if m_))
            except Exception as e:
                print(f"[trt] the TensorRT encoder is not used: {type(e).__name__}: {str(e)[:300]}", flush=True)
        ref_poses, ref_fit, ref_text, ref_src = None, None, None, None
        ref_cache = {} if args.gap_bench else None
        load_query = lambda name: E.load_image(frame_image(args, name), max(h, w)).to(dev)
        if args.ref_register > 0 and held_ref is None:
            import loc_ref
            rm = loc_ref.loftr_matcher(dev, conf_min=args.ref_loftr_conf) if args.ref_matcher == "loftr" else None
            ref_poses, ref_fit, ref_rows = loc_ref.register_queries(
                loc, tests, load_query, fnums, E.interpolate_poses(poses_np, [E.fnum(x) for x in tests], fnums), k=args.ref_register,
                tol=args.proto_ref_tol, matcher=rm, images=imgs if rm is not None else None, cache=ref_cache)
            del rm
            ref_text = "every query registered into the fixed map" + (" with LoFTR" if args.ref_matcher == "loftr" else "")
            ref_src = (None, None, "registration into the fixed map", ref_text)
            json.dump(bench_proto.clean(dict(fit=ref_fit, queries=ref_rows, poses=ref_poses)), open(os.path.join(args.out_dir, "reference_register.json"), "w"), indent=1)
            print("[ref] %d of %d queries have a reference: the registrations on the earlier and the later map frames differ by a median of %s px" % (
                ref_fit["n"], ref_fit["total"], "-" if ref_fit["half_px_med"] is None else "%.2f" % ref_fit["half_px_med"]), flush=True)
        elif held_ref is not None:
            ref_poses = {k: v for k, v in held_ref.items() if k in set(tests)}
            ref_fit = dict(same=True, n=int(held_info["map_frames"]), focal_map=held_info["focal_map"], focal_queries=held_info["focal_queries"])
            ref_text = ("poses of the queries in the same Stage 1 reconstruction of all frames as the map (as GS-CPE takes the COLMAP or SLAM poses "
                        "of all images); the queries are left out of the Gaussian map, the medium field and the retrieval store")
            ref_src = (None, None, args.map_holdout, ref_text)
        elif args.proto_ref_poses:
            rn, rp = loc_geom.read_poses(args.proto_ref_poses)
            ref_src = (rn, rp, args.proto_ref_poses, "poses of an external reconstruction of all frames, the queries included (%s)" % args.proto_ref_poses)
        elif args.proto_ref_scene:
            import pickle
            with open(os.path.join(args.proto_ref_scene, "scene.pkl"), "rb") as f:
                rs = pickle.load(f)
            ref_src = ([os.path.basename(q) for q in rs.img_paths], rs.cam2w.detach().float().cpu().numpy(), args.proto_ref_scene,
                       "poses of an offline mapping of all frames by the same model (map frames and queries together), no external reconstruction")
            del rs
        if ref_src is not None and ref_src[0] is not None:
            got = loc_geom.transfer_poses(ref_src[0], ref_src[1], list(names), poses_np, tests)
            if got is None:
                print("[proto] the reference shares fewer than 3 frames with this map, the reference is made on this map", flush=True)
            else:
                ref_poses, fit = got
                tp = 100.0 * np.asarray(fit["et"]) / loc.depths[fit["idx"]]
                ref_fit = dict(n=fit["n"], scale=fit["scale"], t_med=float(np.median(tp)), t_max=float(tp.max()), r_med=float(np.median(fit["er"])),
                               r_max=float(np.max(fit["er"])))
                ref_text = ref_src[3]
                print("[proto] reference from %s: %d of %d queries, fitted on %d map frames, scale %.3f, map frames differ by a median of %.2f %% of depth "
                      "and %.2f deg" % (ref_src[2], len(ref_poses), len(tests), fit["n"], fit["scale"], ref_fit["t_med"], ref_fit["r_med"]), flush=True)
                if args.proto_ref_depth and args.proto_ref_poses:
                    rmeta = json.load(open(args.proto_ref_depth))
                    dref = float(rmeta["depth_median"])
                    ref_fit.update(depth_ref=dref, depth_common=float(fit["scale"]) * dref, depth_map=float(np.median(loc.depths)))
                    tp = 100.0 * np.asarray(fit["et"]) / ref_fit["depth_common"]
                    ref_fit.update(t_med=float(np.median(tp)), t_max=float(tp.max()))
                    print("[proto] one denominator for every method: the median depth of the reference frames %.4f moved into this map by the scale gives "
                          "%.4f map units (the median depth of this map is %.4f); the map frames then differ by a median of %.2f %%, at most %.2f %%" % (
                              dref, ref_fit["depth_common"], ref_fit["depth_map"], ref_fit["t_med"], ref_fit["t_max"]), flush=True)
                hv = loc_geom.validate_transfer(ref_src[0], ref_src[1], list(names), poses_np, blocks=4)
                if hv is not None:
                    den = ref_fit.get("depth_common") or float(np.median(loc.depths))
                    ht, hr = 100.0 * np.asarray(hv["et"]) / den, np.asarray(hv["er"])
                    ref_fit["holdout"] = dict(blocks=hv["blocks"], t_med=float(np.median(ht)), t_p95=float(np.percentile(ht, 95)), t_max=float(ht.max()),
                                              r_med=float(np.median(hr)), r_p95=float(np.percentile(hr, 95)), r_max=float(hr.max()),
                                              scale_spread=float(100.0 * (max(hv["scales"]) - min(hv["scales"])) / np.mean(hv["scales"])))
                    hold = ref_fit["holdout"]
                    print("[proto] reference check on held out map frames (the similarity fitted on 3 of 4 time blocks, tested on the fourth): %.2f %% median, "
                          "%.2f %% p95, %.2f %% max of depth, %.2f / %.2f / %.2f deg, scale spread %.2f %% over the blocks; accuracy thresholds below this "
                          "are not resolved by the reference" % (hold["t_med"], hold["t_p95"], hold["t_max"], hold["r_med"], hold["r_p95"], hold["r_max"], hold["scale_spread"]), flush=True)
                if args.proto_ref_local > 0:
                    kl = int(args.proto_ref_local)
                    lg = loc_geom.transfer_poses_local(ref_src[0], ref_src[1], list(names), poses_np, tests, kl)
                    lv = loc_geom.validate_transfer_local(ref_src[0], ref_src[1], list(names), poses_np, kl)
                    if lg is None or lv is None:
                        print("[proto] fewer than %d map frames in common with the reference, the one similarity on all map frames is kept" % (kl + 1), flush=True)
                    else:
                        den = ref_fit.get("depth_common") or float(np.median(loc.depths))
                        ref_fit["global_poses"] = dict(ref_poses)
                        ref_fit["holdout_global"] = ref_fit.pop("holdout", None)
                        ref_poses, lf = lg
                        gs = float(lf["scale"])
                        qs = 100.0 * (np.array(list(lf["scales"].values())) / gs - 1.0)
                        near, far = 100.0 * gs * np.asarray(lf["near"]) / den, 100.0 * gs * np.asarray(lf["far"]) / den
                        ref_fit["local"] = dict(k=kl, queries=len(ref_poses), near_med=float(np.median(near)), near_max=float(near.max()),
                                                far_med=float(np.median(far)), far_max=float(far.max()), scale_p5=float(np.percentile(qs, 5)),
                                                scale_p95=float(np.percentile(qs, 95)), fallback=len(lf["fallback"]))
                        lo = ref_fit["local"]
                        print("[proto] reference moved in query by query: a similarity on the %d map frames nearest to the query in the reference (chosen from the "
                              "reference poses alone); nearest frame %.2f %% median, %.2f %% max of depth away, the %d th %.2f %% median, %.2f %% max; local scale "
                              "%.2f %% to %.2f %% (p5 to p95) from the scale on all map frames; %d queries fell back to the one similarity" % (
                                  kl, lo["near_med"], lo["near_max"], kl, lo["far_med"], lo["far_max"], lo["scale_p5"], lo["scale_p95"], lo["fallback"]), flush=True)
                        ht, hr = 100.0 * np.asarray(lv["et"]) / den, np.asarray(lv["er"])
                        ls = 100.0 * (np.asarray(lv["scales"]) / gs - 1.0)
                        ref_fit["holdout"] = dict(local=kl, n=len(lv["et"]), t_med=float(np.median(ht)), t_p95=float(np.percentile(ht, 95)), t_max=float(ht.max()),
                                                  r_med=float(np.median(hr)), r_p95=float(np.percentile(hr, 95)), r_max=float(hr.max()),
                                                  scale_spread=float(np.percentile(ls, 95) - np.percentile(ls, 5)))
                        hold = ref_fit["holdout"]
                        print("[proto] reference check on held out map frames (each map frame left out in turn, the similarity fitted on its %d nearest map frames "
                              "in the reference): %.2f %% median, %.2f %% p95, %.2f %% max of depth, %.2f / %.2f / %.2f deg over %d frames; accuracy thresholds below "
                              "this are not resolved by the reference" % (kl, hold["t_med"], hold["t_p95"], hold["t_max"], hold["r_med"], hold["r_p95"], hold["r_max"],
                                                                         hold["n"]), flush=True)
        loc_pub = None
        if args.proto_public:
            from mast3r.model import AsymmetricMASt3R
            net_pub = AsymmetricMASt3R.from_pretrained(args.mast3r).to(dev).eval()
            loc_pub = loc_ff.Localizer(net_pub, loc_ff.encode_frames(net_pub, imgs), depth, conf, intr, c2w, focal, pp, args.min_conf_thr, dev,
                                       subsample=args.loc_subsample, reproj=args.loc_reproj, name="public MASt3R")
            if map_geo is not None:
                loc_pub.set_map_geometry(*map_geo)
        mb = lambda q: os.path.getsize(q) / 1e6 if q and os.path.isfile(q) else 0.0
        n_far = int(g_far["n_out"]) if g_far is not None else 0
        n_win = int(sum(m_["n_out"] for _, m_ in tmaps)) if tmaps else 0
        map_mb = sum(g[k].numel() for k in ("xyz", "scales", "quat", "opacity", "J", "gate", "tw", "tb", "vel", "t_src") if k in g) * 4 / 1e6
        weights_mb = {"LoRA": mb(args.lora), "physics head": mb(args.physics), "Gaussian head": mb(args.head)}
        tail = (f"\nrender path {args.medium_raster}, veil fit {'on' if args.binf_veil else 'off'}, time windows "
                f"{args.time_bucket if tmaps else 0} ({n_win} primitives), far layer {n_far} primitives")
        if args.proto:
            quick = bool(args.proto_quick)
            res = bench_proto.run(dict(
                dev=dev, tests=tests, centre=split.get("centre_files", []), fps=args.fps, unit=unit, lr=args.pose_lr, warmup=args.bench_warmup,
                map_nums=fnums, map_poses=poses_np, interp=E.interpolate_poses(poses_np, [E.fnum(x) for x in tests], fnums), load=load_query,
                medium=lambda num, pose: medium_for(modes[0], num, pose), render=render, score=score, loc=loc, loc_public=loc_pub,
                out_dir=args.out_dir, rc_steps=[k for k in args.proto_rc_steps if not quick or k <= 100], ff_steps=args.proto_ff_steps,
                topk=args.proto_topk, ref_steps=min(args.proto_ref_steps, 100) if quick else args.proto_ref_steps,
                ref_check=min(args.proto_ref_check, 200) if quick else args.proto_ref_check, ref_frames=args.proto_ref_frames,
                ref_tol=args.proto_ref_tol, px_tol=args.proto_px, levels=bench_proto.LEVELS[:2] if quick else bench_proto.LEVELS,
                map_names=list(names), strides=args.proto_strides, gaps=args.proto_gaps, only_thinned=args.proto_only_thinned,
                tasks=args.proto_tasks, ref_poses=ref_poses, ref_fit=ref_fit))
            text = bench_proto.report(res, dict(
                scene=args.scene_dir, map_frames=n, hw=[h, w], primitives=int(g["n_out"]) + n_far + n_win, warmup=args.bench_warmup,
                map_mb=map_mb, mapping_seconds=args.bench_mapping_seconds, model=args.lora, public=loc_pub is not None, weights_mb=weights_mb)) + tail
            open(os.path.join(args.out_dir, "protocol.txt"), "w").write(text + "\n")
            out["proto"] = res
        if args.gscpe and not ref_poses:
            print("[gscpe] no reference poses of the queries (--proto_ref_scene or --proto_ref_poses), the GS-CPE protocol is left out", flush=True)
        elif args.gscpe:
            import bench_gscpe
            import bench_strategies
            gctx = dict(
                dev=dev, tests=tests, fps=args.fps, warmup=args.bench_warmup, map_nums=fnums, load=load_query,
                medium=lambda num, pose: medium_for(modes[0], num, pose), render=render, score=score, loc=loc, loc_public=loc_pub,
                out_dir=args.out_dir, ref_poses=ref_poses, ref_fit=ref_fit, ref_source=ref_src[2], coarse_iters=args.gscpe_passes,
                levels=args.gscpe_levels, steps=args.gscpe_steps, lr=args.gscpe_lr, views=args.gscpe_views,
                ablation=not args.gscpe_no_ablation, rows=args.gscpe_rows, depth_m=args.gscpe_depth_m, fast=not args.gscpe_no_fast, fast_topk=args.fast_topk,
                fast_photo=args.fast_photo, fast_check=dict(min_corr=args.fast_min_corr), fast_cell=args.fast_cell, fast_dim=args.fast_dim, water=water_parts if water_ok else None)
            if args.landmark_diag:
                import landmark_diag
                landmark_diag.run(dict(gctx, data_dir=args.data_dir, map_names=list(names), splitgs_ply=args.landmark_splitgs_ply,
                                       splitgs_eval=args.landmark_splitgs_eval, fast_json=args.landmark_fast_json,
                                       video=os.path.basename(os.path.normpath(args.data_dir)), agree=args.landmark_agree, min_views=args.landmark_min_views))
                return
            if args.transport_diag:
                import transport_diag
                transport_diag.run(dict(gctx, water_parts=water_parts, level=args.transport_diag_level, points=args.transport_diag_points,
                                        max_queries=args.transport_diag_max_queries))
                return
            gres = bench_gscpe.run(gctx)
            ginfo = dict(
                scene=args.scene_dir, map_frames=n, hw=[h, w], primitives=int(g["n_out"]) + n_far + n_win, map_mb=map_mb,
                mapping_seconds=args.bench_mapping_seconds, model=args.lora, weights_mb=weights_mb, reference=ref_text,
                mapping_frames=n + (held_info["queries"] if held_info else 0), load_seconds=t_load, map_seconds=t_map - t_load, field_seconds=t_field,
                split="test : train = 1 : %.1f" % (n / max(len(tests), 1)))
            gtext = bench_gscpe.report(gres, ginfo) + tail
            gpath = os.path.join(args.out_dir, "gscpe.txt")
            open(gpath, "w").write(gtext + "\n")
            out["gscpe"] = gres
            want_s = bench_strategies.options(args, map_images=imgs, ref_cache=ref_cache, ref_fit=ref_fit, law=lambda m_, z_: beta_at(phys, m_, z_),
                                              query_info=bench_strategies.scene_queries(args.data_dir) if args.medium_adapt else None)
            sshort = []
            if want_s:
                stexts, sshort, sres = bench_strategies.run(gctx, gres, want_s, args.out_dir, text=gtext, path=gpath)
                if "verify" in sres:
                    out["verify"] = {k: v for k, v in sres["verify"].items() if k != "candidates"}
                gtext = "\n".join([gtext] + stexts)
            text = gtext if text is None else text + "\n" + gtext
            gshort = "\n".join(["=" * bench_gscpe.W] + bench_gscpe.in_short(gres, ginfo) + sshort + ["=" * bench_gscpe.W])
            open(os.path.join(args.out_dir, "short.txt"), "w").write(gshort + "\n")
            if want_s:
                open(gpath, "w").write(gtext + "\n" + gshort + "\n")
    elif args.bench and args.data_dir:
        import bench_loc
        tests = sorted(json.load(open(args.split_json or os.path.join(args.data_dir, "split.json")))["test_files"], key=E.fnum)
        poses_np = c2w.cpu().numpy().astype(np.float64)
        res = bench_loc.run(dict(
            dev=dev, tests=tests, steps=args.bench_steps, inits=args.bench_init, fps=args.fps, unit=unit, lr=args.pose_lr,
            warmup=args.bench_warmup, render_reps=args.bench_render_reps, map_nums=fnums, map_poses=poses_np,
            interp=E.interpolate_poses(poses_np, [E.fnum(x) for x in tests], fnums),
            load=lambda name: E.load_image(frame_image(args, name), max(h, w)).to(dev),
            medium=lambda num, pose: medium_for(modes[0], num, pose), render=render, score=score))
        mb = lambda q: os.path.getsize(q) / 1e6 if q and os.path.isfile(q) else 0.0
        n_far = int(g_far["n_out"]) if g_far is not None else 0
        n_win = int(sum(m_["n_out"] for _, m_ in tmaps)) if tmaps else 0
        text = bench_loc.report(res, dict(
            scene=args.scene_dir, map_frames=n, hw=[h, w], primitives=int(g["n_out"]) + n_far + n_win, warmup=args.bench_warmup,
            kernel="Gaussian", dynamic=("gate" in g and not g.get("transient") and not g.get("exist")),
            map_mb=sum(g[k].numel() for k in ("xyz", "scales", "quat", "opacity", "J", "gate", "tw", "tb", "vel", "t_src") if k in g) * 4 / 1e6,
            map_file_mb=mb(os.path.join(args.out_dir, "map.npz")), mapping_seconds=args.bench_mapping_seconds,
            weights_mb={"LoRA": mb(args.lora), "physics head": mb(args.physics), "Gaussian head": mb(args.head)}))
        text += (f"\nrender path {args.medium_raster}, veil fit {'on' if args.binf_veil else 'off'}, time windows "
                 f"{args.time_bucket if tmaps else 0} ({n_win} primitives), far layer {n_far} primitives")
        open(os.path.join(args.out_dir, "benchmark.txt"), "w").write(text + "\n")
        out["bench"] = res
    if dev.type == "cuda":
        out["gpu_peak_gib"] = max(torch.cuda.max_memory_allocated() / 2 ** 30, out.get("bench", {}).get("memory", {}).get("gpu_peak_gib", 0.0),
                                  out.get("proto", {}).get("memory", {}).get("gpu_peak_gib", 0.0),
                                  out.get("gscpe", {}).get("memory", {}).get("gpu_peak_gib", 0.0))
        print(f"[memory] peak GPU memory of the map and the localization {out['gpu_peak_gib']:.2f} GiB", flush=True)
    out["seconds_total"] = time.time() - t0
    json.dump(out, open(os.path.join(args.out_dir, "scores.json"), "w"), indent=1)
    print(f"[done] {args.out_dir}/scores.json and map.npz in {out['seconds_total']:.0f}s", flush=True)
    if text:
        print(text, flush=True)
    if gshort:
        print("\n" + gshort, flush=True)


if __name__ == "__main__":
    main()
