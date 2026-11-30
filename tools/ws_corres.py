"""Correspondences between the map frames for the 3R-GS epipolar term of WaterSplatting (WS_CORRES), written as WS/corres.npz:
names (map frames), ei, ej (pair indices into names), pts_i, pts_j (pairs x M x 2, pixels at the image size in the frame of the
cameras.txt intrinsics), weight (pairs x M, 0 for padding), source.

mast3r: the MASt3R matches the sparse alignment of a Stage 1 map folder cached (forward_mast3r_pairs.pkl), as 3R-GS uses the
matches of MASt3R-SfM, subsampled uniformly to M per pair, weighted by their confidence.

    python tools/ws_corres.py --map out_v20/map_splatt3r_video2_hold12b3w5 --ws out_v20/splatt3r_video2_hold12b3w5_moved/ws
"""
import argparse
import json
import os
import pickle

import numpy as np


def save(ws, names, pairs, M, source):
    E = len(pairs)
    pi = np.zeros((E, M, 2), np.float32)
    pj = np.zeros((E, M, 2), np.float32)
    w = np.zeros((E, M), np.float32)
    ei = np.zeros(E, np.int64)
    ej = np.zeros(E, np.int64)
    for k, (a, b, xa, xb, c) in enumerate(pairs):
        n = len(xa)
        ei[k], ej[k] = a, b
        pi[k, :n], pj[k, :n], w[k, :n] = xa, xb, c
    np.savez(os.path.join(ws, "corres.npz"), names=np.array(names), ei=ei, ej=ej, pts_i=pi, pts_j=pj, weight=w, source=np.array(source))
    return E, int((w > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--ws", required=True)
    ap.add_argument("--per_pair", type=int, default=500)
    args = ap.parse_args()
    import torch
    src = json.load(open(os.path.join(args.ws, "source.json")))
    sy, sx = src["hw_img"][0] / float(src["hw_proc"][0]), src["hw_img"][1] / float(src["hw_proc"][1])
    names = sorted(json.load(open(os.path.join(args.ws, "split.json")))["train_files"])
    pos = {n: i for i, n in enumerate(names)}
    data = pickle.load(open(os.path.join(args.map, "forward_mast3r_pairs.pkl"), "rb"))
    pairs, skipped = [], 0
    for (pa, pb), val in data["pairs"].items():
        a, b = os.path.basename(pa), os.path.basename(pb)
        cp = val[1]
        if a not in pos or b not in pos or not os.path.exists(cp):
            skipped += 1
            continue
        cd = torch.load(cp, map_location="cpu", weights_only=False)
        if not (isinstance(cd, tuple) and len(cd) == 2):
            skipped += 1
            continue
        xy1, xy2, conf = [np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=np.float64) for x in cd[1]]
        if len(xy1) < 8:
            skipped += 1
            continue
        idx = np.linspace(0, len(xy1) - 1, min(args.per_pair, len(xy1))).round().astype(int)
        sc = np.array([sx, sy])
        pairs.append((pos[a], pos[b], xy1[idx] * sc, xy2[idx] * sc, conf[idx]))
    E, nc = save(args.ws, names, pairs, args.per_pair, "MASt3R matches of the Stage 1 sparse alignment (%s)" % os.path.basename(os.path.normpath(args.map)))
    print("[corres] %s: %d pairs, %d correspondences (MASt3R matches, up to %d per pair), %d pairs skipped -> %s" % (
        os.path.basename(os.path.normpath(args.map)), E, nc, args.per_pair, skipped, os.path.join(args.ws, "corres.npz")), flush=True)


if __name__ == "__main__":
    main()
