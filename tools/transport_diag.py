"""Day one test of the transport pose solver: do the underwater transport of the medium field and the water free Gaussian map tell the
reference pose of a query apart from perturbed poses better than geometry alone, an exposure fit, a generic appearance fit, the dry render,
a water frozen at the retrieved map frame and the nine factor medium refit of loc_medium_adapt?

For every query the reference pose (moved into this map query by query) and perturbed copies of it (along the optical axis, sideways, yaw
and pitch) are rendered with water_parts. Every photometric score uses the same pooled samples: its nuisance is fitted on one parity of the
cells and the score is the mean absolute error on the other parity. A score is lower for a better pose. The table gives, per kind and size
of perturbation, the share of (query, perturbation) pairs where the reference scores better (ties count half), and how often the reference
is the best of all candidates."""
import json
import math
import os
import time

import numpy as np
import torch

import eval_gaussian_map as E
import loc_fast as LF
import loc_geom as G
import loc_medium_adapt as LMA
import loc_warp as Wp

PERT = (("depth", 2.0), ("depth", -2.0), ("depth", 5.0), ("depth", -5.0), ("depth", 10.0), ("depth", -10.0),
        ("side", 2.0), ("side", -2.0), ("side", 5.0), ("side", -5.0), ("side", 10.0), ("side", -10.0), ("up", 5.0), ("up", -5.0),
        ("yaw", 1.0), ("yaw", -1.0), ("yaw", 2.0), ("yaw", -2.0), ("yaw", 5.0), ("yaw", -5.0), ("pitch", 2.0), ("pitch", -2.0))
GROUPS = (("along the axis 2 %", ("depth",), 2.0), ("along the axis 5 %", ("depth",), 5.0), ("along the axis 10 %", ("depth",), 10.0),
          ("sideways 2 %", ("side",), 2.0), ("sideways 5 %", ("side", "up"), 5.0), ("sideways 10 %", ("side",), 10.0),
          ("rotation 1 deg", ("yaw",), 1.0), ("rotation 2 deg", ("yaw", "pitch"), 2.0), ("rotation 5 deg", ("yaw",), 5.0))
SCORES = (("geo", "geometry: inlier count of the query token matches at the pose"),
          ("raw", "underwater render, no fit"),
          ("lcn", "underwater render, local contrast correlation"),
          ("wet_gain", "underwater render, exposure gains"),
          ("wet_affine", "underwater render, gain and offset per channel"),
          ("dry_affine", "water free render, gain and offset per channel (no water model)"),
          ("frozen_gain", "water of the retrieved map frame held fixed in the image, exposure gains"),
          ("transport", "underwater render, exposure gains and two field scales (attenuation, backscatter)"),
          ("legacy9", "nine factor medium refit of loc_medium_adapt"))


def perturb(c2w, kind, v, scale):
    T = np.eye(4)
    if kind == "depth":
        T[2, 3] = v / 100.0 * scale
    elif kind == "side":
        T[0, 3] = v / 100.0 * scale
    elif kind == "up":
        T[1, 3] = v / 100.0 * scale
    else:
        T[:3, :3] = LF.rodrigues(np.radians(v) * (np.array([0.0, 1.0, 0.0]) if kind == "yaw" else np.array([1.0, 0.0, 0.0])))
    return np.asarray(c2w, dtype=np.float64) @ T


def pooled(parts, query, level, min_alpha):
    s, lv0 = LMA.coarse_level(parts, query, level)
    Q = Wp.pool_image(query.float(), s)
    I = Wp.pool_image(parts["I"].float(), s - lv0)
    if I.shape[-2:] != Q.shape[-2:]:
        return None
    J = Wp.pool_image(parts["J"].float().clamp_min(0.0), s - lv0)
    B = Wp.pool_image(parts["binf"].float(), s - lv0)
    al, dz = parts["alpha"].float(), parts["depth"].float()
    ok = torch.isfinite(dz) & (dz > 1e-6) & (al > min_alpha)
    d, mk = Wp.pool_depth(torch.where(ok, dz, torch.zeros_like(dz)), ok, s - lv0)
    alp = Wp.pool_image(al[None], s - lv0)[0]
    sel = mk & (alp > min_alpha) & torch.isfinite(Q).all(0) & torch.isfinite(I).all(0)
    zc = d.clamp_min(1e-6)
    bD, bB = [x.float().reshape(3, *zc.shape) for x in parts["betas"](zc.reshape(-1))]
    return dict(Q=Q, I=I, J=J, B=B, z=d, sel=sel, tD=torch.exp(-bD * zc[None]), tB=torch.exp(-bB * zc[None]), s=s)


def pick(sel, cells, block, max_points):
    m = sel & (LMA.cell_parity(sel.shape[0], sel.shape[1], block, sel.device) == int(cells))
    idx = torch.nonzero(m.reshape(-1)).reshape(-1)
    if idx.numel() > max_points:
        idx = idx[::int(math.ceil(idx.numel() / float(max_points)))]
    return idx


def take(x, idx):
    return x.reshape(x.shape[0], -1)[:, idx] if x.dim() == 3 else x.reshape(-1)[idx]


def affine_fit(q, x, iters=6, huber_k=1.345, bound=3.0):
    g = torch.ones(q.shape[0], 1, device=q.device)
    o = torch.zeros_like(g)
    for _ in range(int(iters)):
        r = q - (g * x + o)
        c = huber_k * LMA.mad_scale(r)
        w = (c / r.abs().clamp_min(1e-12)).clamp(max=1.0)
        sw = w.sum(1, keepdim=True).clamp_min(1e-12)
        mx, mq = (w * x).sum(1, keepdim=True) / sw, (w * q).sum(1, keepdim=True) / sw
        g = ((w * (x - mx) * (q - mq)).sum(1, keepdim=True) / (w * (x - mx) ** 2).sum(1, keepdim=True).clamp_min(1e-12)).clamp(1.0 / bound, bound)
        o = mq - g * mx
    return g, o


def gain_fit(q, x, bound=3.0):
    return ((q * x).sum(1, keepdim=True) / (x * x).sum(1, keepdim=True).clamp_min(1e-12)).clamp(1.0 / bound, bound)


def transport_fit(q, i, j, b, tD, tB, iters=60, lr=0.05, bound=3.0):
    lim = math.log(bound)
    th = torch.zeros(5, device=q.device, requires_grad=True)
    opt = torch.optim.Adam([th], lr=lr)

    def pred(t):
        g = torch.exp(t[2:5])[:, None]
        return g * (i + j * (tD ** torch.exp(t[0]) - tD) + b * (tB - tB ** torch.exp(t[1])))

    with torch.enable_grad():
        for _ in range(int(iters)):
            opt.zero_grad(set_to_none=True)
            r = pred(th) - q
            loss = torch.sqrt(r * r + 1e-6).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                th.clamp_(-lim, lim)
    return th.detach(), pred


def corr_err(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(1.0 - (a * b).sum() / ((a * a).sum().sqrt() * (b * b).sum().sqrt()).clamp_min(1e-12))


def score_candidate(query, parts, anchor, geo, ctx):
    level, block, mp, ma = ctx["level"], ctx["block"], ctx["points"], ctx["min_alpha"]
    pc = pooled(parts, query, level, ma)
    out = {"geo": geo}
    if pc is None:
        return dict(out, **{k: float("inf") for k, _ in SCORES if k != "geo"}), 0
    fi, si = pick(pc["sel"], 0, block, mp), pick(pc["sel"], 1, block, mp)
    if fi.numel() < 64 or si.numel() < 64:
        return dict(out, **{k: float("inf") for k, _ in SCORES if k != "geo"}), int(si.numel())
    f = {k: take(pc[k], fi) for k in ("Q", "I", "J", "B", "tD", "tB")}
    s = {k: take(pc[k], si) for k in ("Q", "I", "J", "B", "tD", "tB")}
    mae = lambda p, q: float((p - q).abs().mean())
    out["raw"] = mae(s["I"], s["Q"])
    m = torch.zeros(pc["sel"].numel(), dtype=torch.bool, device=pc["sel"].device)
    m[si] = True
    m = m.reshape(pc["sel"].shape)
    out["lcn"] = corr_err(LF.contrast(pc["I"])[0][m], LF.contrast(pc["Q"])[0][m])
    out["wet_gain"] = mae(gain_fit(f["Q"], f["I"]) * s["I"], s["Q"])
    g, o = affine_fit(f["Q"], f["I"])
    out["wet_affine"] = mae(g * s["I"] + o, s["Q"])
    g, o = affine_fit(f["Q"], f["J"])
    out["dry_affine"] = mae(g * s["J"] + o, s["Q"])
    if anchor is not None and anchor["tD"].shape == pc["tD"].shape:
        ok_a = anchor["sel"].reshape(-1)

        def frozen(d, idx):
            keep = ok_a[idx][None].float()
            tDa, tBa, Ba = take(anchor["tD"], idx), take(anchor["tB"], idx), take(anchor["B"], idx)
            own = d["J"] * d["tD"] + d["B"] * (1.0 - d["tB"])
            held = d["J"] * tDa + Ba * (1.0 - tBa)
            return d["I"] + keep * (held - own)
        xf, xs = frozen(f, fi), frozen(s, si)
        out["frozen_gain"] = mae(gain_fit(f["Q"], xf) * xs, s["Q"])
    else:
        out["frozen_gain"] = float("inf")
    th, pred = transport_fit(f["Q"], f["I"], f["J"], f["B"], f["tD"], f["tB"])
    i_, j_, b_, tD_, tB_ = s["I"], s["J"], s["B"], s["tD"], s["tB"]
    g = torch.exp(th[2:5])[:, None]
    out["transport"] = mae(g * (i_ + j_ * (tD_ ** torch.exp(th[0]) - tD_) + b_ * (tB_ - tB_ ** torch.exp(th[1]))), s["Q"])
    out["transport_scales"] = [float(torch.exp(th[0])), float(torch.exp(th[1]))]
    fit = LMA.adapt_medium(query, parts, level=level, cells=0, block=block, min_reg=None, max_points=mp, min_alpha=ma)
    if fit.get("ok"):
        betas_of, _ = LMA.water_law(parts)
        zs = take(pc["z"], si).clamp_min(1e-6)
        pr = LMA.per_pixel(dict(z=zs, j=s["J"], b=s["B"]), betas_of, LMA.as_factors(fit["factors"]))
        out["legacy9"] = mae(pr, s["Q"])
    else:
        out["legacy9"] = float("inf")
    return out, int(si.numel())


def run(ctx):
    t0 = time.time()
    dev, loc = ctx["dev"], ctx["loc"]
    given = ctx["ref_poses"]
    tests = sorted([x for x in ctx["tests"] if x in given], key=E.fnum)
    if ctx.get("max_queries"):
        tests = tests[:int(ctx["max_queries"])]
    rf = ctx.get("ref_fit") or {}
    scale = float(rf["depth_common"]) if rf.get("depth_common") else float(np.median(loc.depths))
    water = ctx["water_parts"]
    ps = LF.token_grid(loc)[0]
    thr = 0.5 * ps
    cfg = dict(level=int(ctx.get("level", 2)), block=4, points=int(ctx.get("points", 4096)), min_alpha=0.9)
    print(f"[tdiag] {len(tests)} queries, {len(PERT)} perturbations each, translation in percent of {scale:.4f} map units, samples at level "
          f"{cfg['level']} (cells of {cfg['block']}), fit on one cell parity and scored on the other", flush=True)
    rows = []
    for qi, name in enumerate(tests):
        num = E.fnum(name)
        img = ctx["load"](name)
        ref = np.asarray(given[name], dtype=np.float64)
        with torch.no_grad():
            fq = loc.encode(img)
            idx, _ = loc.retrieve(fq, 2)
            p2d, p3d, _ = LF.token_matches(loc, fq, idx)
        sol = G.solve_pnp(p3d, p2d, loc.K, thr, loc.poses[idx[0]]) if len(p2d) >= 6 else None
        pnp = np.asarray(sol["c2w"], dtype=np.float64) if sol is not None and np.isfinite(sol["c2w"]).all() else None

        def geo(c2w):
            if len(p2d) < 6:
                return 0.0
            return -float((G._errors(G._to_x(c2w), p3d, p2d, loc.K) < thr).sum())

        with torch.no_grad():
            pa = water(loc.poses[idx[0]], num)
            anchor = pooled(pa, img, cfg["level"], cfg["min_alpha"])
            cands = [("ref", 0.0, ref)] + [(k, v, perturb(ref, k, v, scale)) for k, v in PERT] + ([("pnp", 0.0, pnp)] if pnp is not None else [])
            sc, nsc = {}, 0
            for k, v, c2w in cands:
                parts = water(c2w, num)
                key = "ref" if k == "ref" else ("pnp" if k == "pnp" else f"{k}{v:+g}")
                sc[key], n_ = score_candidate(img, parts, anchor, geo(c2w), cfg)
                if k == "ref":
                    nsc = n_
        row = dict(name=name, scored_samples=nsc, matches=int(len(p2d)), scores=sc)
        if pnp is not None:
            dt, dr = G.motion(pnp, ref)
            row["pnp_error"] = [100.0 * dt / scale, dr]
        rows.append(row)
        if qi % 10 == 0 or qi == len(tests) - 1:
            print(f"[tdiag] {qi + 1}/{len(tests)} {name}: {len(p2d)} matches, {nsc} scored samples at the reference, transport scales at the "
                  f"reference {sc['ref'].get('transport_scales')}, {time.time() - t0:.0f}s", flush=True)
    res = dict(scale=scale, config=cfg, perturbations=[list(p) for p in PERT], scores=[k for k, _ in SCORES], rows=rows, seconds=time.time() - t0)
    json.dump(res, open(os.path.join(ctx["out_dir"], "transport_diag.json"), "w"), indent=1)
    text = report(res)
    open(os.path.join(ctx["out_dir"], "transport_diag.txt"), "w").write(text + "\n")
    print(text, flush=True)
    return res


def win(a, b):
    if not (np.isfinite(a) or np.isfinite(b)):
        return 0.5
    return 1.0 if a < b else (0.5 if a == b else 0.0)


def report(res):
    rows = res["rows"]
    lines = ["Transport discrimination test: share of (query, perturbed pose) pairs where the reference pose scores better (ties half), %d queries"
             % len(rows), "%-12s" % "score" + "".join("%11s" % g[0].replace("along the axis", "axis").replace("sideways", "side").replace("rotation", "rot")
                                                      for g in GROUPS) + "%9s%9s%10s" % ("all", "best", "vs PnP")]
    for k, desc in SCORES:
        cells = []
        allw = []
        for _, kinds, size in GROUPS:
            w = [win(r["scores"]["ref"][k], r["scores"][f"{kd}{sg * size:+g}"][k]) for r in rows for kd in kinds for sg in (1.0, -1.0)
                 if f"{kd}{sg * size:+g}" in r["scores"]]
            allw += w
            cells.append(100.0 * np.mean(w) if w else float("nan"))
        best = []
        for r in rows:
            vals = [v[k] for key, v in r["scores"].items() if key != "pnp"]
            ref_v = r["scores"]["ref"][k]
            lower = sum(1 for x in vals if x < ref_v)
            equal = sum(1 for x in vals if x == ref_v)
            best.append(1.0 if lower == 0 and equal == 1 else (1.0 / equal if lower == 0 else 0.0))
        vp = [win(r["scores"]["ref"][k], r["scores"]["pnp"][k]) for r in rows if "pnp" in r["scores"]]
        lines.append("%-12s" % k + "".join("%11.1f" % c for c in cells) + "%9.1f%9.1f%10.1f" % (100.0 * np.mean(allw), 100.0 * np.mean(best),
                                                                                          100.0 * np.mean(vp) if vp else float("nan")))
    pe = np.array([r["pnp_error"] for r in rows if "pnp_error" in r])
    lines.append("")
    lines += ["%-12s %s" % (k, d) for k, d in SCORES]
    if len(pe):
        lines.append("PnP of the token matches against the reference: median %.2f %% / %.2f deg over %d queries; 'vs PnP' is the share where the reference "
                     "scores better than the PnP pose" % (float(np.median(pe[:, 0])), float(np.median(pe[:, 1])), len(pe)))
    ts = np.array([r["scores"]["ref"]["transport_scales"] for r in rows if r["scores"]["ref"].get("transport_scales")])
    if len(ts):
        lines.append("fitted field scales at the reference (attenuation, backscatter), median %.3f %.3f, p10 %.3f %.3f, p90 %.3f %.3f"
                     % tuple([float(x) for x in np.median(ts, 0)] + [float(x) for x in np.percentile(ts, 10, 0)] + [float(x) for x in np.percentile(ts, 90, 0)]))
    return "\n".join(lines)
