"""Day one test of landmarks at the encoder's resolution (Astra redesign of the fast relocalisation, 2026-12-01).

Surface observations: the token centres of every map frame lifted by the water free map geometry (token_points), kept where the depth of
at least --agree other map frames agrees within 3 %. They are grouped at two nested resolutions, one token footprint (coarse) and half a
footprint (fine), each group a landmark at its observed medoid with the normalised mean of its PCA 128 underwater token features.

The proposed bank chooses the resolution per coarse region by a cross fold test on withheld mapping views: banks are built from the even
(odd) map frames and the deployed matcher (mutual nearest neighbour plus sub token refinement) is replayed on the tokens of the odd (even)
frames; a region is split into its fine landmarks only if, in both folds, the mean patch loss min(err^2 / tau^2, 1) (1 when unmatched,
tau half a token) of its patches drops by at least 0.02 per added landmark and at least two of its fine landmarks get correct matches.

Every bank row matches the raw underwater query tokens directly to the bank (no retrieval, no decoder, no render) and solves PnP without
a retrieval or a reference: its start is the map frame that sees most matched points (vote_frame, as the fast path). Rows from files: unchanged SplitGS-Loc on the same map and the current fast path. Relative pose to the nearest map frame
(one global scale from the map frames, fixed depth denominator) is the primary metric; the pass rule is fixed in gate()."""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import eval_gaussian_map as E
import loc_fast as LF
import loc_geom as G

ROWS = (("tokens", "token matching to the 2 retrieved map frames, PnP from the first (current coarse path)"),
        ("anchors", "TokenAnchors (voxel quarter footprint), full dimension, direct matching, PnP without start"),
        ("anchors128", "TokenAnchors, PCA 128"),
        ("splitgs_feat", "SplitGS-Loc landmark Gaussians with our underwater tokens (feature substitution)"),
        ("coarse", "surface landmarks at one token footprint, plain averaging (ordinary aggregation control)"),
        ("fine", "surface landmarks at half a footprint, plain averaging"),
        ("validated", "resolution chosen per region by the cross fold correspondence test (proposed)"),
        ("splitgs", "unchanged SplitGS-Loc on the same map (SuperPoint, its own matching and PnP)"),
        ("fast", "current fast path with check and decoder fallback"))
CONTROLS = ("anchors128", "splitgs_feat", "coarse", "fine")
BANK_ROWS = ("anchors", "anchors128", "splitgs_feat", "coarse", "fine", "validated")


def project(loc, X, j):
    c = loc.c2w[j]
    pc = (X - c[:3, 3]) @ c[:3, :3]
    z = pc[:, 2]
    zs = torch.where(z > 1e-6, z, torch.ones_like(z))
    return float(loc.K[0, 0]) * pc[:, 0] / zs + float(loc.K[0, 2]), float(loc.K[1, 1]) * pc[:, 1] / zs + float(loc.K[1, 2]), z


def geo_depth(loc, j):
    return ((loc.geo_xyz[j] - loc.centres[j]) * loc.forward[j]).sum(-1)


def agreeing(loc, X, frm, rel_tol):
    out = torch.zeros(X.shape[0], device=X.device)
    for j in range(loc.n):
        u, v, z = project(loc, X, j)
        ui, vi = torch.round(u).long(), torch.round(v).long()
        ins = (z > 1e-6) & (ui >= 0) & (ui < loc.w) & (vi >= 0) & (vi < loc.h) & (frm != j)
        uc, vc = ui.clamp(0, loc.w - 1), vi.clamp(0, loc.h - 1)
        zg = geo_depth(loc, j)[vc, uc]
        ok = ins & loc.geo_valid[j][vc, uc] & ((z - zg).abs() <= rel_tol * zg.clamp_min(1e-6))
        out += ok.float()
    return out


def pca_basis(Fo, dim):
    cov = (Fo.t() @ Fo).double().cpu()
    w, v = torch.linalg.eigh(cov)
    return v[:, -int(dim):].float().to(Fo.device), float(w[-int(dim):].sum() / w.sum().clamp_min(1e-12))


def feats(loc, tok, P):
    f = F.normalize(tok.float() - loc.mean_token, dim=-1)
    return F.normalize(f @ P, dim=-1) if P is not None else f


def build_bank(X, Fo, frm, gid, sel, n_frames, min_views):
    idx = torch.nonzero(sel).reshape(-1)
    if idx.numel() == 0:
        return None
    uniq, g = torch.unique(gid[idx], return_inverse=True)
    m = int(uniq.numel())
    dev = X.device
    cnt = torch.zeros(m, device=dev).index_add_(0, g, torch.ones(idx.numel(), device=dev))
    mean = torch.zeros(m, 3, device=dev).index_add_(0, g, X[idx]) / cnt[:, None]
    d = (X[idx] - mean[g]).norm(dim=1)
    dmin = torch.full((m,), float("inf"), device=dev).scatter_reduce(0, g, d, reduce="amin")
    first = torch.full((m,), -1, dtype=torch.long, device=dev)
    hit = torch.nonzero(d <= dmin[g]).reshape(-1)
    first[g[hit]] = idx[hit]
    feat = F.normalize(torch.zeros(m, Fo.shape[1], device=dev).index_add_(0, g, Fo[idx]), dim=-1)
    pairs = torch.unique(g * n_frames + frm[idx])
    views = torch.zeros(m, device=dev).index_add_(0, torch.div(pairs, n_frames, rounding_mode="floor"), torch.ones(pairs.numel(), device=dev))
    keep = views >= float(min_views)
    return dict(xyz=X[first[keep]], feat=feat[keep], views=views[keep], gid=uniq[keep])


def subtoken(sim, qi, ai, ps, gh, gw, temp=0.07):
    qy, qx = torch.div(qi, gw, rounding_mode="floor"), qi % gw
    row = F.pad(sim[:, ai].t().reshape(-1, 1, gh, gw), (1, 1, 1, 1), value=-1e4)
    ar = torch.arange(len(qi), device=sim.device)
    win = torch.stack([row[ar, 0, qy + dy, qx + dx] for dy in range(3) for dx in range(3)], 1)
    w = torch.softmax(win / float(temp), dim=1)
    off = torch.tensor([[dx - 1.0, dy - 1.0] for dy in range(3) for dx in range(3)], device=sim.device)
    dd = w @ off
    return torch.stack([(qx.float() + 0.5 + dd[:, 0]) * ps - 0.5, (qy.float() + 0.5 + dd[:, 1]) * ps - 0.5], 1)


def match(feat, q, ps, gh, gw):
    sim = q @ feat.t()
    best_a = sim.argmax(1)
    best_q = sim.argmax(0)
    t = torch.arange(sim.shape[0], device=sim.device)
    mutual = best_q[best_a] == t
    cnt = torch.bincount(best_a, minlength=feat.shape[0])
    shared = float((cnt[best_a] > 1).float().mean())
    qi, ai = t[mutual], best_a[mutual]
    px = subtoken(sim, qi, ai, ps, gh, gw) if qi.numel() else torch.zeros(0, 2, device=q.device)
    return qi, ai, px, shared


def fold_losses(loc, bank, frames, obs_frm, obs_tok, obs_par, obs_chi, P, ps, gh, gw, tau):
    """Patch losses of the observations of the withheld frames under one bank: per observation the loss and whether its match is correct,
    and the fine landmark id of the correct match (-1 otherwise)."""
    N = obs_frm.shape[0]
    loss = torch.ones(N, device=obs_frm.device)
    corr_gid = torch.full((N,), -1, dtype=torch.long, device=obs_frm.device)
    for v in frames:
        sel = torch.nonzero(obs_frm == v).reshape(-1)
        if sel.numel() == 0:
            continue
        q = feats(loc, loc.tokens[v], P)
        qi, ai, px, _ = match(bank["feat"], q, ps, gh, gw)
        if qi.numel() == 0:
            continue
        u, w_, z = project(loc, bank["xyz"][ai], v)
        err = torch.where(z > 1e-6, (torch.stack([u, w_], 1) - px).norm(dim=1), torch.full_like(u, float("inf")))
        pos = torch.full((gh * gw,), -1, dtype=torch.long, device=q.device)
        pos[obs_tok[sel]] = sel
        o = pos[qi]
        ok = o >= 0
        loss[o[ok]] = torch.clamp(err[ok] ** 2 / tau ** 2, max=1.0)
        good = ok & (err <= tau)
        corr_gid[o[good]] = bank["gid"][ai[good]]
    return loss, corr_gid


def read_ply_xyz(path):
    raw = open(path, "rb").read()
    e = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:e].decode(errors="replace").splitlines()
    n = int([l for l in head if l.startswith("element vertex")][0].split()[-1])
    tmap = dict(float="<f4", float32="<f4", double="<f8", uchar="u1", uint8="u1", char="i1", int8="i1", short="<i2", ushort="<u2",
                int="<i4", int32="<i4", uint="<u4", uint32="<u4")
    props = [(l.split()[2], tmap[l.split()[1]]) for l in head if l.startswith("property ") and len(l.split()) == 3]
    a = np.frombuffer(raw[e:e + n * np.dtype(props).itemsize], dtype=np.dtype(props), count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32)


def splitgs_bank(loc, path, P, ps, gh, gw, rel_tol, min_views):
    X = torch.as_tensor(read_ply_xyz(path), device=loc.dev)
    m = X.shape[0]
    acc = torch.zeros(m, P.shape[1] if P is not None else loc.tokens.shape[-1], device=loc.dev)
    views = torch.zeros(m, device=loc.dev)
    for j in range(loc.n):
        u, v, z = project(loc, X, j)
        ui, vi = torch.round(u).long(), torch.round(v).long()
        ins = (z > 1e-6) & (ui >= 0) & (ui < loc.w) & (vi >= 0) & (vi < loc.h)
        uc, vc = ui.clamp(0, loc.w - 1), vi.clamp(0, loc.h - 1)
        zg = geo_depth(loc, j)[vc, uc]
        ok = ins & loc.geo_valid[j][vc, uc] & ((z - zg).abs() <= rel_tol * zg.clamp_min(1e-6))
        if not bool(ok.any()):
            continue
        tx = torch.div(uc + 0, ps, rounding_mode="floor").clamp(0, gw - 1)
        ty = torch.div(vc + 0, ps, rounding_mode="floor").clamp(0, gh - 1)
        k = torch.nonzero(ok).reshape(-1)
        acc[k] += feats(loc, loc.tokens[j][(ty * gw + tx)[k]], P)
        views[k] += 1.0
    keep = views >= float(min_views)
    return dict(xyz=X[keep], feat=F.normalize(acc[keep], dim=-1), views=views[keep], gid=torch.nonzero(keep).reshape(-1))


def vote_start(loc, p3d):
    if len(p3d) == 0:
        return None
    v = LF.vote_frame(loc, p3d)
    return None if v is None else loc.poses[v]


def pnp_row(p2d, p3d, K, thr, init, hw):
    if len(p2d) < 6:
        return None, 0, 0
    sol = G.solve_pnp(p3d, p2d, K, thr, init)
    if sol is None or not np.isfinite(sol["c2w"]).all():
        return None, 0, 0
    c2w = np.asarray(sol["c2w"], dtype=np.float64)
    inl = G._errors(G._to_x(c2w), p3d, p2d, K) < thr
    if int(inl.sum()) < 6:
        return None, int(inl.sum()), 0
    u, v = p2d[inl, 0], p2d[inl, 1]
    cells = np.unique(np.clip((u / (hw[1] / 8.0)).astype(int), 0, 7) * 6 + np.clip((v / (hw[0] / 6.0)).astype(int), 0, 5)).size
    return c2w, int(inl.sum()), int(cells)


def rel_error(est, name, ref_all, kref, kmap, s, D):
    if est is None or name not in ref_all:
        return float("inf"), 180.0
    Q = ref_all[name]
    m = int(np.argmin(np.linalg.norm(kref[:, :3, 3] - Q[:3, 3], axis=1)))
    Tm = np.linalg.inv(kmap[m]) @ np.asarray(est, dtype=np.float64)
    Tr = np.linalg.inv(kref[m]) @ Q
    return 100.0 * float(np.linalg.norm(Tm[:3, 3] - s * Tr[:3, 3])) / D, float(G.angle(Tm[:3, :3], Tr[:3, :3]))


def run(ctx):
    t0 = time.time()
    dev, loc = ctx["dev"], ctx["loc"]
    given = ctx["ref_poses"]
    tests = sorted([x for x in ctx["tests"] if x in given], key=E.fnum)
    rf = ctx.get("ref_fit") or {}
    D = float(rf["depth_common"]) if rf.get("depth_common") else float(np.median(loc.depths))
    ps, gh, gw = LF.token_grid(loc)
    thr, tau = 0.5 * ps, 0.5 * ps
    hw = (loc.h, loc.w)
    agree_k, rel_tol, min_views, cap, dim, delta = int(ctx.get("agree", 2)), 0.03, int(ctx.get("min_views", 2)), int(ctx.get("cap", 32768)), 128, 0.02
    rn, rp = G.read_poses(os.path.join(ctx["data_dir"], "ref.json"))
    ref_all = {n: np.asarray(p, dtype=np.float64) for n, p in zip(rn, rp)}
    mnames = list(ctx["map_names"])
    keep_m = [i for i, n in enumerate(mnames) if n in ref_all]
    kref = np.stack([ref_all[mnames[i]] for i in keep_m])
    kmap = np.stack([loc.poses[i] for i in keep_m])
    s_fit = float(G.fit_poses(kref, kmap)[0])
    info = dict(depth_units=D, ps=ps, grid=[gh, gw], tau=tau, scale_ref_to_map=s_fit, agree=agree_k, rel_tol=rel_tol, min_views=min_views, cap=cap,
                delta=delta, map_frames=loc.n)
    print(f"[ldiag] {len(tests)} queries, {loc.n} map frames, token grid {gh} x {gw} ({ps} px), relative pose to the nearest map frame with one "
          f"scale {s_fit:.4f} from the map frames, translation in percent of {D:.4f} map units", flush=True)
    with torch.no_grad():
        X, frm, tok = [], [], []
        for i in range(loc.n):
            p, ok = LF.token_points(loc, i, ps)
            k = torch.nonzero(ok).reshape(-1)
            X.append(p[k].float())
            frm.append(torch.full((k.numel(),), i, dtype=torch.long, device=dev))
            tok.append(k)
        X, frm, tok = torch.cat(X), torch.cat(frm), torch.cat(tok)
        n_all = int(X.shape[0])
        ag = agreeing(loc, X, frm, rel_tol)
        good = ag >= agree_k
        X, frm, tok = X[good], frm[good], tok[good]
        Fall = F.normalize(loc.tokens[frm, tok].float() - loc.mean_token, dim=-1)
        P, kept_var = pca_basis(Fall, dim)
        Fo = F.normalize(Fall @ P, dim=-1)
        depth_own = ((X - loc.centres[frm]) * loc.forward[frm]).sum(-1)
        fp = ps * float(depth_own.median()) / float(loc.focal)
        org = X.min(0).values
        key_c = torch.floor((X - org) / (0.5 * fp)).long()
        key_p = torch.div(key_c, 2, rounding_mode="floor")

        def flat(k):
            dims = k.max(0).values + 1
            return (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
        chi = torch.unique(flat(key_c), return_inverse=True)[1]
        par = torch.unique(flat(key_p), return_inverse=True)[1]
        allsel = torch.ones(X.shape[0], dtype=torch.bool, device=dev)
        coarse = build_bank(X, Fo, frm, par, allsel, loc.n, min_views)
        fine = build_bank(X, Fo, frm, chi, allsel, loc.n, min_views)
        c2p = torch.zeros(int(chi.max()) + 1, dtype=torch.long, device=dev)
        c2p[chi] = par
        info.update(observations=n_all, agreeing=int(X.shape[0]), footprint=fp, pca_variance=kept_var, coarse=int(coarse["xyz"].shape[0]),
                    fine=int(fine["xyz"].shape[0]))
        folds = [[i for i in range(loc.n) if i % 2 == 0], [i for i in range(loc.n) if i % 2 == 1]]
        n_par = int(par.max()) + 1
        ok_split = torch.ones(n_par, dtype=torch.bool, device=dev)
        benefit = torch.full((n_par,), float("inf"), device=dev)
        considered = torch.zeros(n_par, dtype=torch.bool, device=dev)
        for k_ in (0, 1):
            build_f, eval_f = folds[k_], folds[1 - k_]
            selb = torch.isin(frm, torch.as_tensor(build_f, device=dev))
            bp = build_bank(X, Fo, frm, par, selb, loc.n, 1)
            bc = build_bank(X, Fo, frm, chi, selb, loc.n, 1)
            ev = torch.isin(frm, torch.as_tensor(eval_f, device=dev))
            have_p = torch.zeros(n_par, dtype=torch.bool, device=dev)
            have_p[bp["gid"]] = True
            nch = torch.zeros(n_par, device=dev).index_add_(0, c2p[bc["gid"]], torch.ones(bc["gid"].numel(), device=dev))
            lp, _ = fold_losses(loc, bp, eval_f, frm, tok, par, chi, P, ps, gh, gw, tau)
            lc, cg = fold_losses(loc, bc, eval_f, frm, tok, par, chi, P, ps, gh, gw, tau)
            use = ev & have_p[par] & (nch[par] >= 2)
            r = par[use]
            npatch = torch.zeros(n_par, device=dev).index_add_(0, r, torch.ones(r.numel(), device=dev))
            sp = torch.zeros(n_par, device=dev).index_add_(0, r, lp[use])
            sc = torch.zeros(n_par, device=dev).index_add_(0, r, lc[use])
            drop = (sp - sc) / npatch.clamp_min(1.0) / (nch - 1.0).clamp_min(1.0)
            cu = use & (cg >= 0)
            cg_ok = cu & (c2p[cg.clamp_min(0)] == par)
            pairs = torch.unique(par[cg_ok] * (int(chi.max()) + 1) + cg[cg_ok])
            distinct = torch.zeros(n_par, device=dev).index_add_(0, torch.div(pairs, int(chi.max()) + 1, rounding_mode="floor"),
                                                                torch.ones(pairs.numel(), device=dev))
            this = (npatch >= 3) & (drop >= delta) & (distinct >= 2)
            ok_split &= this
            considered |= npatch >= 3
            benefit = torch.minimum(benefit, torch.where(npatch >= 3, drop, torch.full_like(drop, -1.0)))
        fine_par = c2p[fine["gid"]]
        split_par = ok_split & considered
        n_child = torch.zeros(n_par, device=dev).index_add_(0, fine_par, torch.ones(fine_par.numel(), device=dev))
        split_par &= n_child >= 2

        def assemble(sp_):
            take_c = sp_[fine_par]
            take_p = ~sp_[coarse["gid"]]
            return dict(xyz=torch.cat([fine["xyz"][take_c], coarse["xyz"][take_p]]), feat=torch.cat([fine["feat"][take_c], coarse["feat"][take_p]]),
                        views=torch.cat([fine["views"][take_c], coarse["views"][take_p]]),
                        gid=torch.cat([fine["gid"][take_c], -1 - coarse["gid"][take_p]]))
        validated = assemble(split_par)
        while validated["xyz"].shape[0] > cap and bool(split_par.any()):
            cand = torch.nonzero(split_par).reshape(-1)
            worst = cand[torch.argsort(benefit[cand])[: max(1, cand.numel() // 10)]]
            split_par[worst] = False
            validated = assemble(split_par)
        if validated["xyz"].shape[0] > cap:
            top = torch.argsort(validated["views"], descending=True)[:cap]
            validated = {k: v[top] for k, v in validated.items()}
        info.update(regions_considered=int(considered.sum()), regions_split=int(split_par.sum()), validated=int(validated["xyz"].shape[0]))
        anchors = LF.TokenAnchors(loc, cell=0.25, min_views=1, dim=0)
        anchors128 = LF.TokenAnchors(loc, cell=0.25, min_views=1, dim=128)
        sgb = splitgs_bank(loc, ctx["splitgs_ply"], P, ps, gh, gw, rel_tol, min_views) if ctx.get("splitgs_ply") and os.path.isfile(ctx["splitgs_ply"]) else None
        info.update(anchors=anchors.m, anchors128=anchors128.m, splitgs_feat=int(sgb["xyz"].shape[0]) if sgb is not None else 0,
                    bank_seconds=time.time() - t0)
    print(f"[ldiag] {n_all} token observations, {info['agreeing']} with {agree_k} agreeing views, footprint {fp:.4f}, PCA 128 keeps {kept_var:.3f}; banks "
          f"coarse {info['coarse']}, fine {info['fine']}, validated {info['validated']} ({info['regions_split']} of {info['regions_considered']} tested "
          f"regions split), TokenAnchors {anchors.m}, SplitGS geometry with our tokens {info['splitgs_feat']}, {time.time() - t0:.0f}s", flush=True)
    sg_est, fast_est = {}, {}
    if ctx.get("splitgs_eval") and os.path.isfile(ctx["splitgs_eval"]):
        for r in json.load(open(ctx["splitgs_eval"]))["rows"]:
            sg_est[r["name"]] = (r.get("est_c2w"), r.get("inliers"), r.get("sec"))
    if ctx.get("fast_json") and os.path.isfile(ctx["fast_json"]):
        d = json.load(open(ctx["fast_json"]))
        for lab in ("fast + check, TensorRT encoder", "fast + check (decoder when it fails)"):
            if lab in (d.get("per_query") or {}):
                for n, x in zip(d["names"], d["per_query"][lab]):
                    fast_est[n] = (x.get("pose") if x.get("ok", True) else None, x.get("inliers"), x.get("sec"))
                info["fast_label"] = lab
                break
    banks = dict(coarse=coarse, fine=fine, validated=validated, splitgs_feat=sgb)
    rows = []
    for qi_, name in enumerate(tests):
        img = ctx["load"](name)
        refm = np.asarray(given[name], dtype=np.float64)
        rec = dict(name=name, video=ctx.get("video", ""), rows={})
        with torch.no_grad():
            fq = loc.encode(img)
            q = feats(loc, fq[0], P)
        for row, _ in ROWS:
            a = time.time()
            est, inl, cells, shared = None, 0, 0, None
            if row == "tokens":
                with torch.no_grad():
                    idx, _ = loc.retrieve(fq, 2)
                    p2d, p3d, _ = LF.token_matches(loc, fq, idx)
                est, inl, cells = pnp_row(p2d, p3d, loc.K, thr, loc.poses[idx[0]], hw)
            elif row in ("anchors", "anchors128"):
                an = anchors if row == "anchors" else anchors128
                with torch.no_grad():
                    p2d, p3d, _, st = an.match(loc, fq)
                    ba = st["sim"].argmax(1)
                    shared = float((torch.bincount(ba, minlength=an.m)[ba] > 1).float().mean())
                est, inl, cells = pnp_row(p2d, p3d, loc.K, thr, vote_start(loc, p3d), hw)
            elif row in banks:
                b = banks[row]
                if b is None or b["xyz"].shape[0] < 16:
                    rec["rows"][row] = None
                    continue
                with torch.no_grad():
                    qi, ai, px, shared = match(b["feat"], q, ps, gh, gw)
                    p2d, p3d = px.double().cpu().numpy(), b["xyz"][ai].double().cpu().numpy()
                est, inl, cells = pnp_row(p2d, p3d, loc.K, thr, vote_start(loc, p3d), hw)
            elif row == "splitgs":
                if name not in sg_est:
                    rec["rows"][row] = None
                    continue
                est, inl, sec = sg_est[name]
            elif row == "fast":
                if name not in fast_est:
                    rec["rows"][row] = None
                    continue
                est, inl, sec = fast_est[name]
            ms = 1e3 * (time.time() - a) if row not in ("splitgs", "fast") else (1e3 * float(sec) if sec is not None else None)
            et, er = rel_error(est, name, ref_all, kref, kmap, s_fit, D)
            if est is not None:
                dt, dr = G.motion(np.asarray(est, dtype=np.float64), refm)
                at, ar = 100.0 * dt / D, dr
            else:
                at, ar = float("inf"), 180.0
            rec["rows"][row] = dict(ok=est is not None, rel_t=et, rel_r=er, abs_t=at, abs_r=ar, inliers=inl, cells=cells, shared=shared, ms=ms)
        rows.append(rec)
        if qi_ % 10 == 0 or qi_ == len(tests) - 1:
            v = rec["rows"].get("validated") or {}
            print(f"[ldiag] {qi_ + 1}/{len(tests)} {name}: validated relative {v.get('rel_t', float('nan')):.2f} % / {v.get('rel_r', float('nan')):.2f} deg, "
                  f"{v.get('inliers')} inliers, {time.time() - t0:.0f}s", flush=True)
    res = dict(info=info, rows=rows, seconds=time.time() - t0)
    json.dump(res, open(os.path.join(ctx["out_dir"], "landmark_diag.json"), "w"), indent=1, default=float)
    text = report([res])
    open(os.path.join(ctx["out_dir"], "landmark_diag.txt"), "w").write(text + "\n")
    print(text, flush=True)
    return res


def succ(r, t=5.0, a=5.0, key="rel"):
    return r is not None and r[key + "_t"] <= t and r[key + "_r"] <= a


def gate(rows):
    """Pass rule fixed before the run (Astra day one protocol), all must hold on the pooled queries."""
    names = [(x["video"], x["name"]) for x in rows]
    S = {k: {nm for nm, x in zip(names, rows) if succ(x["rows"].get(k))} for k, _ in ROWS}
    med = lambda k, f: float(np.median([x["rows"][k][f] for x in rows if x["rows"].get(k) and x["rows"][k][f] is not None])) if rows else float("nan")
    mean_ms = lambda k: float(np.mean([x["rows"][k]["ms"] for x in rows if x["rows"].get(k) and x["rows"][k]["ms"] is not None]))
    best_c = max(CONTROLS, key=lambda k: len(S[k]))
    out = []
    out.append(("construction benefit: validated succeeds on at least 4 more queries than the best control (%s)" % best_c,
                len(S["validated"]) >= len(S[best_c]) + 4, "%d vs %d" % (len(S["validated"]), len(S[best_c]))))
    for other in ("splitgs", "fast"):
        lost = S[other] - S["validated"]
        vids = sorted({v for v, _ in names})
        per = {v: len([1 for vv, _ in lost if vv == v]) for v in vids}
        have = any(x["rows"].get(other) is not None for x in rows)
        out.append(("keeps deployed quality: at most 2 queries lost against %s overall and per video" % other,
                    have and len(lost) <= 2 and all(c <= 2 for c in per.values()), "lost %d, per video %s" % (len(lost), per) if have else "no rows"))
    out.append(("no gain from rejection: median inliers and occupied cells at least 90 % of the coarse control",
                med("validated", "inliers") >= 0.9 * med("coarse", "inliers") and med("validated", "cells") >= 0.9 * med("coarse", "cells"),
                "inliers %.0f vs %.0f, cells %.0f vs %.0f" % (med("validated", "inliers"), med("coarse", "inliers"), med("validated", "cells"), med("coarse", "cells"))))
    out.append(("less ambiguity: median pre filter shared top 1 rate at most 75 % of the coarse control",
                med("validated", "shared") <= 0.75 * med("coarse", "shared"), "%.3f vs %.3f" % (med("validated", "shared"), med("coarse", "shared"))))
    out.append(("bounded cost: matching plus PnP time at most 1.25 times the coarse control",
                mean_ms("validated") <= 1.25 * mean_ms("coarse"), "%.1f vs %.1f ms" % (mean_ms("validated"), mean_ms("coarse"))))
    return out


def report(results):
    rows = [x for r in results for x in r["rows"]]
    n = len(rows)
    lines = ["Landmark day one test, %d queries; success = relative pose to the nearest map frame within 5 %% and 5 deg (primary)" % n,
             "%-13s%8s%8s%8s%9s%9s%8s%7s%8s%9s" % ("row", "rel5", "rel2", "abs5", "rel t", "rel r", "inl", "cells", "shared", "ms")]
    for k, _ in ROWS:
        rr = [x["rows"].get(k) for x in rows]
        got = [r for r in rr if r is not None]
        if not got:
            lines.append("%-13s%8s" % (k, "missing"))
            continue
        f = lambda key: [r[key] for r in got if r[key] is not None and np.isfinite(r[key])]
        lines.append("%-13s%8d%8d%8d%9.2f%9.2f%8.0f%7.0f%8s%9s" % (
            k, sum(succ(r) for r in rr), sum(succ(r, 2.0, 2.0) for r in rr), sum(succ(r, key="abs") for r in rr),
            float(np.median([r["rel_t"] for r in got])), float(np.median([r["rel_r"] for r in got])),
            float(np.median(f("inliers"))) if f("inliers") else float("nan"), float(np.median(f("cells"))) if f("cells") else float("nan"),
            "%.3f" % float(np.median(f("shared"))) if f("shared") else "-", "%.1f" % float(np.mean(f("ms"))) if f("ms") else "-"))
    lines.append("")
    lines += ["%-13s %s" % (k, d) for k, d in ROWS]
    for r in results:
        i = r["info"]
        lines.append("bank sizes %s: coarse %s, fine %s, validated %s (%s of %s regions split), TokenAnchors %s, SplitGS geometry %s; footprint %.4f, "
                     "observations %s of %s agreeing" % (r["rows"][0]["video"] if r["rows"] else "", i.get("coarse"), i.get("fine"), i.get("validated"),
                                                        i.get("regions_split"), i.get("regions_considered"), i.get("anchors"), i.get("splitgs_feat"),
                                                        i.get("footprint", float("nan")), i.get("agreeing"), i.get("observations")))
    lines.append("")
    lines.append("Pass rule (fixed before the run):")
    allp = True
    for desc, ok, val in gate(rows):
        allp &= bool(ok)
        lines.append("  %s %s: %s" % ("PASS" if ok else "FAIL", desc, val))
    lines.append("DECISION: %s" % ("GO" if allp else "NO GO"))
    return "\n".join(lines)
