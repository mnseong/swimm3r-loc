import json
import os
import resource
import sys
import time

import numpy as np
import torch

import bench_loc as B
import bench_proto as P
import eval_gaussian_map as E
import loc_fast as LF
import loc_geom as G
import loc_ref as R
import loc_warp as Wp

THRESHOLDS = ((10.0, 5.0), (5.0, 5.0), (2.0, 2.0), (1.0, 1.0))
W = 138


def summary(rows, warm, depth_m=None):
    if not rows:
        return None
    t = np.array([r["ev"]["t"] if r.get("ok", True) else np.inf for r in rows], dtype=np.float64)
    a = np.array([r["ev"]["r"] if r.get("ok", True) else 180.0 for r in rows], dtype=np.float64)
    px = np.array([r["ev"]["px"] for r in rows], dtype=np.float64)
    out = dict(n=len(rows), t=float(np.median(t)), r=float(np.median(a)), px=float(np.nanmedian(px)) if np.isfinite(px).any() else None,
               acc=[float(100.0 * np.mean((t <= x) & (a <= y))) for x, y in THRESHOLDS], fails=int(sum(1 for r in rows if not r.get("ok", True))))
    if depth_m:
        cm = t * float(depth_m)
        out.update(cm=float(np.median(cm)), acc_cm=[float(100.0 * np.mean((cm <= x) & (a <= y))) for x, y in THRESHOLDS])
    for k in ("lpips", "ssim", "psnr"):
        v = [r["ev"][k] for r in rows if k in r["ev"]]
        if v:
            out[k] = float(np.mean(v))
    fl = [r["ev"]["flow"] for r in rows if r["ev"].get("flow") is not None and np.isfinite(r["ev"]["flow"])]
    if fl:
        out["flow"] = float(np.median(fl))
    s = np.array([r["sec"] for r in rows[min(warm, max(len(rows) - 1, 0)):] if r.get("sec") is not None], dtype=np.float64)
    if len(s):
        out.update(s_mean=float(s.mean()), s_med=float(np.median(s)), s_p90=float(np.percentile(s, 90)), fps=float(1.0 / max(s.mean(), 1e-9)))
    return out


def run(ctx):
    anchor_only = ctx.get("rows", "all") == "anchors"
    fast_only = ctx.get("rows", "all") in ("fast", "anchors")
    paper = ctx.get("rows", "all") in ("paper", "fast", "anchors")
    dev, loc, fps = ctx["dev"], ctx["loc"], float(ctx["fps"])
    given = ctx["ref_poses"]
    tests = sorted([x for x in ctx["tests"] if x in given], key=E.fnum)
    hw = (loc.h, loc.w)
    warm = int(ctx.get("warmup", 2))
    map_nums = [int(x) for x in ctx["map_nums"]]
    rf = ctx.get("ref_fit") or {}
    scale = float(rf["depth_common"]) if rf.get("depth_common") else float(np.median(loc.depths))
    stop_scale = float(np.median(loc.depths))
    print("[gscpe] queries: %d held out, %d with a reference pose, %d left out for lack of one | translation in percent of %s %.4f map units" % (
        len(ctx["tests"]), len(tests), len(ctx["tests"]) - len(tests),
        "the reference depth moved into this map (one denominator for every method)" if rf.get("depth_common") else "the median depth of this map", scale), flush=True)
    if rf.get("local"):
        print("[gscpe] reference poses of the queries moved in query by query (similarity on the %d nearest map frames in the reference); the same estimates "
              "are also scored against the one similarity on all map frames (tools/split_scores.py)" % rf["local"]["k"], flush=True)
    depth_m = ctx.get("depth_m")
    n_c = int(ctx.get("coarse_iters", 3))
    eps_t, eps_r = float(ctx.get("eps_t", 0.0002)), float(ctx.get("eps_r", 0.02))
    levels, steps = int(ctx.get("levels", 2)), int(ctx.get("steps", 20))
    wp = dict(levels=levels, steps=steps, lr=float(ctx.get("lr", 3e-4)), views=int(ctx.get("views", 4)), shift=float(ctx.get("shift", 0.02)),
              tau_d=float(ctx.get("tau_d", 0.01)), tau_e=float(ctx.get("tau_e", 0.3)), tau_alpha=float(ctx.get("tau_alpha", 0.5)),
              eps_t=float(ctx.get("rerender_t", 0.005)), eps_r=float(ctx.get("rerender_r", 0.5)))
    whole_peak = torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tegra = B.Tegra()
    res = dict(frames=len(tests), skipped=len(ctx["tests"]) - len(tests), rows=[], notes=[], thresholds=[list(x) for x in THRESHOLDS],
               depth_units=scale, depth_m=depth_m, coarse_iters=n_c, eps=[eps_t, eps_r], warp=wp, fit=ctx.get("ref_fit"),
               ref_source=ctx.get("ref_source", ""), names=list(tests), per_query={})
    res["geometry"] = getattr(loc, "geometry", "stage1")
    print("[gscpe] 3D points of the map frames in the estimates: %s" % (
        "the Gaussian map (water free render at the pose of each map frame)" if res["geometry"] == "map" else "the Stage 1 depth of each map frame"), flush=True)

    def save():
        try:
            json.dump(P.clean(res), open(os.path.join(ctx["out_dir"], "gscpe.json"), "w"), indent=1)
        except Exception as e:
            print("[gscpe] gscpe.json not written: %s" % e, flush=True)

    def tens(p):
        return torch.tensor(np.asarray(p), dtype=torch.float32, device=dev)

    def rgbd(p, num, which):
        if which not in ("underwater", "restored"):
            raise ValueError("unknown render %r" % (which,))
        pt = tens(p)
        with torch.no_grad():
            return ctx["render"](pt, ctx["medium"](num, pt) if which == "underwater" else None, t=num / fps, which=which, depth=True)

    imgs = [ctx["load"](x) for x in tests]
    ref = []
    for x in tests:
        p = np.asarray(given[x], dtype=np.float64)
        near = int(loc.near(p, 1)[0])
        dt, dr = G.motion(loc.poses[near], p)
        seen = max(G.covisible(loc.K, p, loc.poses[k], loc.points[near], hw) for k in loc.near(p, 6))
        ref.append(dict(pose=p, near=near, points=loc.points[near], gap_t=100.0 * dt / scale, gap_r=dr, seen=float(seen)))

    def flow_of(j, img, alpha):
        return G.flow_residual(imgs[j].permute(1, 2, 0).cpu().numpy(), img.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy(), (alpha > 0.5).cpu().numpy())

    def evaluate(j, pose, num):
        dt, dr = G.motion(pose, ref[j]["pose"])
        out = dict(t=100.0 * dt / scale, r=dr, px=G.pixel_shift(loc.K, ref[j]["pose"], pose, ref[j]["points"], hw))
        if ctx.get("score") is not None:
            pt = tens(pose)
            with torch.no_grad():
                img, alpha = ctx["render"](pt, ctx["medium"](num, pt), t=num / fps, alpha=True)
                sc = ctx["score"](img, imgs[j])
            out.update(psnr=sc[0], ssim=sc[1], lpips=sc[2], flow=flow_of(j, img, alpha))
        return out

    def water_terms(parts, z):
        bD, bB = [x.float() for x in parts["betas"](z.reshape(-1).clamp_min(1e-6))]
        hw_ = z.shape[-2:]
        return torch.exp(-bD * z.reshape(1, -1)).reshape(3, *hw_), torch.exp(-bB * z.reshape(1, -1)).reshape(3, *hw_)

    def water_fit(query, parts, iters=60, pool=8, lr=0.05):
        F_ = torch.nn.functional
        I, J, B = parts["I"].float(), parts["J"].float(), parts["binf"].float()
        al, z = parts["alpha"].float().reshape(1, *I.shape[-2:]), parts["depth"].float().reshape(1, *I.shape[-2:])
        if tuple(query.shape[-2:]) != tuple(I.shape[-2:]):
            return None
        k = max(1, int(pool))
        lo = lambda x: F_.avg_pool2d(x[None], k)[0]
        Q, Il, Jl, Bl, al_l = lo(query.float()), lo(I), lo(J), lo(B), lo(al)
        zl = F_.avg_pool2d((z * al)[None], k)[0] / al_l.clamp_min(1e-6)
        tD, tB = water_terms(parts, zl)
        v0 = (1.0 - tB) * al_l + (1.0 - al_l)
        prm = torch.zeros(3, 3, device=I.device, requires_grad=True)
        opt = torch.optim.Adam([prm], lr=lr)
        with torch.enable_grad():
            for _ in range(int(iters)):
                sD, sB, gB = torch.exp(prm[0])[:, None, None], torch.exp(prm[1])[:, None, None], torch.exp(prm[2])[:, None, None]
                pred = Il + Jl * (tD ** sD - tD) + Bl * (gB * ((1.0 - tB ** sB) * al_l + (1.0 - al_l)) - v0)
                loss = F_.huber_loss(pred, Q, delta=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return torch.exp(prm.detach())

    def water_compose(parts, g):
        I, J, B = parts["I"].float(), parts["J"].float(), parts["binf"].float()
        al, z = parts["alpha"].float().reshape(1, *I.shape[-2:]), parts["depth"].float().reshape(1, *I.shape[-2:])
        tD, tB = water_terms(parts, z)
        v0 = (1.0 - tB) * al + (1.0 - al)
        sD, sB, gB = g[0][:, None, None], g[1][:, None, None], g[2][:, None, None]
        return (I + J * (tD ** sD - tD) + B * (gB * ((1.0 - tB ** sB) * al + (1.0 - al)) - v0)).clamp(0.0, 1.0)

    def check_reference():
        fl, sc, scw = [], [], []
        for j in range(len(tests)):
            num = E.fnum(tests[j])
            if not min(map_nums) <= num <= max(map_nums):
                num = map_nums[ref[j]["near"]]
            pt = tens(ref[j]["pose"])
            with torch.no_grad():
                img, alpha = ctx["render"](pt, ctx["medium"](num, pt), t=num / fps, alpha=True)
                if ctx.get("score") is not None:
                    sc.append(ctx["score"](img, imgs[j]))
            fl.append(flow_of(j, img, alpha))
            if ctx.get("water") is not None and ctx.get("score") is not None:
                with torch.no_grad():
                    parts = ctx["water"](pt, num, half=False)
                g = water_fit(imgs[j], parts)
                if g is not None:
                    with torch.no_grad():
                        scw.append(ctx["score"](water_compose(parts, g), imgs[j]))
        fl = [x for x in fl if x is not None and np.isfinite(x)]
        out = dict(n=len(tests), flow=float(np.median(fl)) if fl else None, lpips=float(np.mean([x[2] for x in sc])) if sc else None,
                   psnr=float(np.mean([x[0] for x in sc])) if sc else None)
        if scw:
            out.update(lpips_query_water=float(np.mean([x[2] for x in scw])), psnr_query_water=float(np.mean([x[0] for x in scw])))
        return out

    def coarse(fq, p0, num, which, lz=loc):
        T = np.asarray(p0, dtype=np.float64)
        sec = dict(render=0.0, encoder=0.0, decoder=0.0, matching=0.0, pnp=0.0)
        its, ok, matches, inliers, conv, solver = 0, False, 0, 0, False, "none"
        for _ in range(n_c):
            B.sync(dev)
            a = time.time()
            ir, al, dp = rgbd(T, num, which)
            B.sync(dev)
            sec["render"] += time.time() - a
            p2d, p3d, _, st = lz.match_render(fq, ir, dp, al, T)
            for k in st:
                sec[k] += st[k]
            a = time.time()
            sol = G.solve_pnp(p3d, p2d, lz.K, lz.reproj, T) if len(p2d) >= 6 else None
            sec["pnp"] += time.time() - a
            its += 1
            if sol is None or not np.isfinite(sol["c2w"]).all():
                break
            ok, matches, inliers, solver = True, int(len(p2d)), int(sol["inliers"]), sol["solver"]
            dt, dr = G.motion(T, sol["c2w"])
            T = np.asarray(sol["c2w"], dtype=np.float64)
            if dt <= eps_t * stop_scale and dr <= eps_r:
                conv = True
                break
        return dict(pose=T, ok=ok, iters=its, matches=matches, inliers=inliers, converged=conv, solver=solver, stages=sec,
                    seconds=float(sum(sec.values())))

    def coarse_water(fq, p0, num, j, lz=loc):
        T = np.asarray(p0, dtype=np.float64)
        sec = dict(render=0.0, water=0.0, encoder=0.0, decoder=0.0, matching=0.0, pnp=0.0)
        its, ok, matches, inliers, conv, solver, gains = 0, False, 0, 0, False, "none", None
        for _ in range(n_c):
            B.sync(dev)
            a = time.time()
            with torch.no_grad():
                parts = ctx["water"](tens(T), num, half=False)
            B.sync(dev)
            sec["render"] += time.time() - a
            a = time.time()
            g = water_fit(imgs[j], parts)
            with torch.no_grad():
                ir = water_compose(parts, g) if g is not None else parts["I"].float()
            B.sync(dev)
            sec["water"] += time.time() - a
            gains = None if g is None else g.cpu().numpy().round(4).tolist()
            p2d, p3d, _, st = lz.match_render(fq, ir, parts["depth"].float(), parts["alpha"].float(), T)
            for k in st:
                sec[k] += st[k]
            a = time.time()
            sol = G.solve_pnp(p3d, p2d, lz.K, lz.reproj, T) if len(p2d) >= 6 else None
            sec["pnp"] += time.time() - a
            its += 1
            if sol is None or not np.isfinite(sol["c2w"]).all():
                break
            ok, matches, inliers, solver = True, int(len(p2d)), int(sol["inliers"]), sol["solver"]
            dt, dr = G.motion(T, sol["c2w"])
            T = np.asarray(sol["c2w"], dtype=np.float64)
            if dt <= eps_t * stop_scale and dr <= eps_r:
                conv = True
                break
        return dict(pose=T, ok=ok, iters=its, matches=matches, inliers=inliers, converged=conv, solver=solver, stages=sec,
                    seconds=float(sum(sec.values())), gains=gains)

    def warp(j, pose, num, which, **over):
        return Wp.refine(imgs[j], pose, loc.K, lambda p: rgbd(p, num, which), lambda p: rgbd(p, num, "restored")[2],
                         sync=lambda: B.sync(dev), **dict(wp, **over))

    def pipeline(which, label, lz=loc):
        out = []
        w0 = time.time()
        for j in range(len(tests)):
            B.sync(dev)
            a = time.time()
            fq = lz.encode(imgs[j])
            idx, _ = lz.retrieve(fq, 1)
            B.sync(dev)
            t_ret = time.time() - a
            num = map_nums[idx[0]]
            c = coarse(fq, loc.poses[idx[0]], num, which, lz)
            r = None if paper else warp(j, c["pose"], num, which)
            out.append(dict(idx=int(idx[0]), num=num, retrieval=t_ret, start=np.asarray(loc.poses[idx[0]], dtype=np.float64), coarse=c, refine=r))
            print("[gscpe] %s, frame %06d: map frame %06d, coarse %d inliers of %d matches in %d passes (%.2f s)%s" % (
                label, E.fnum(tests[j]), num, c["inliers"], c["matches"], c["iters"], t_ret + c["seconds"],
                "" if r is None else ", refinement %d steps, %d new anchors (%.2f s)" % (r["steps"], r["rerenders"], r["seconds"])), flush=True)
        return out, (w0, time.time())

    def add(label, family, rows, window=None):
        a = summary(rows, warm, depth_m)
        if a is None:
            return
        a.update(label=label, family=family)
        res["per_query"][label] = [dict(r["ev"], ok=bool(r.get("ok", True)), sec=r.get("sec"), pose=r.get("pose")) for r in rows]
        p = B.power_summary(tegra.window(*window)) if window else None
        if p and "s_mean" in a:
            a.update(power_w=p["total_w"], joule=p["total_w"] * a["s_mean"])
        res["rows"].append(a)
        save()

    def stage_means(runs):
        use = runs[min(warm, max(len(runs) - 1, 0)):]
        m = lambda f: float(np.mean([f(x) for x in use]))
        rf = all(x["refine"] is not None for x in use)
        mr = lambda f: m(f) if rf else 0.0
        out = dict(retrieval=m(lambda x: x["retrieval"]), coarse=m(lambda x: x["coarse"]["seconds"]), refine=mr(lambda x: x["refine"]["seconds"]),
                   iters=m(lambda x: x["coarse"]["iters"]), converged=m(lambda x: 100.0 * float(x["coarse"]["converged"])),
                   steps=mr(lambda x: x["refine"]["steps"]), rerenders=mr(lambda x: x["refine"]["rerenders"]),
                   mask_share=mr(lambda x: 100.0 * float(x["refine"]["mask_share"] or 0.0)),
                   inliers=m(lambda x: x["coarse"]["inliers"]), matches=m(lambda x: x["coarse"]["matches"]))
        for k in ("render", "encoder", "decoder", "matching", "pnp"):
            out["coarse_" + k] = m(lambda x, k=k: x["coarse"]["stages"][k] / max(x["coarse"]["iters"], 1))
        for k in ("render", "mask", "steps"):
            out["refine_" + k] = mr(lambda x, k=k: x["refine"]["stages"][k])
        return out

    def rows_of(runs, key):
        if key == "start":
            return [dict(ok=True, sec=x["retrieval"], pose=x["start"], ev=evaluate(j, x["start"], x["num"])) for j, x in enumerate(runs)]
        if key == "coarse":
            return [dict(ok=x["coarse"]["ok"], sec=x["retrieval"] + x["coarse"]["seconds"], pose=x["coarse"]["pose"], ev=evaluate(j, x["coarse"]["pose"], x["num"])) for j, x in enumerate(runs)]
        return [dict(ok=x["coarse"]["ok"] and x["refine"]["valid"], sec=x["retrieval"] + x["coarse"]["seconds"] + x["refine"]["seconds"],
                     pose=x["refine"]["pose"], ev=evaluate(j, x["refine"]["pose"], x["num"])) for j, x in enumerate(runs)]

    if tests and not fast_only:
        j0 = 0
        fq = loc.encode(imgs[j0])
        i0, _ = loc.retrieve(fq, 1)
        c0 = coarse(fq, loc.poses[i0[0]], map_nums[i0[0]], "underwater")
        if not paper:
            warp(j0, c0["pose"], map_nums[i0[0]], "underwater")
        print("[gscpe] first query: %d inliers of %d matches after %d passes" % (c0["inliers"], c0["matches"], c0["iters"]), flush=True)

    try:
        res["reference_check"] = check_reference() if tests else None
    except Exception as e:
        res["notes"].append("check of the reference failed: %s: %s" % (type(e).__name__, e))
    res["difficulty"] = dict(t=float(np.median([r["gap_t"] for r in ref])) if ref else None, r=float(np.median([r["gap_r"] for r in ref])) if ref else None,
                             t_max=float(np.max([r["gap_t"] for r in ref])) if ref else None, r_max=float(np.max([r["gap_r"] for r in ref])) if ref else None,
                             seen=float(np.median([r["seen"] for r in ref])) if ref else None)
    runs, win = ([], None) if fast_only else pipeline("underwater", "GS-CPE pipeline")
    cov = float(ctx.get("covisible", 0.3))
    res["retrieval"] = dict(n=len(runs), covisible=cov,
                            top1=float(100.0 * np.mean([G.covisible(loc.K, ref[j]["pose"], loc.poses[x["idx"]], ref[j]["points"], hw) >= cov
                                                        for j, x in enumerate(runs)])) if runs else None)
    res["stages"] = stage_means(runs) if runs else None
    solvers = [x["coarse"]["solver"] for x in runs if x["coarse"]["ok"]]
    res["solver"] = max(set(solvers), key=solvers.count) if solvers else "none"
    if solvers and not res["solver"].startswith("cv2"):
        res["notes"].append("OpenCV is missing here, PnP ran as a robust least squares fit from the start pose in place of RANSAC")
    if not fast_only:
        add("pose of the retrieved map frame", "start", rows_of(runs, "start"))
        add("coarse: render, match, PnP", "coarse", rows_of(runs, "coarse"), win)
    if ctx.get("water") is not None and runs:
        rw, w0 = [], time.time()
        for j in range(len(tests)):
            B.sync(dev)
            a = time.time()
            fq = loc.encode(imgs[j])
            idx, _ = loc.retrieve(fq, 1)
            B.sync(dev)
            t_ret = time.time() - a
            num = map_nums[idx[0]]
            c = coarse_water(fq, loc.poses[idx[0]], num, j)
            rw.append(dict(ok=c["ok"], sec=t_ret + c["seconds"], pose=c["pose"], ev=evaluate(j, c["pose"], num), inliers=c["inliers"], matches=c["matches"],
                           gains=c["gains"], water_s=c["stages"]["water"] / max(c["iters"], 1)))
            print("[gscpe] render with the query's water, frame %06d: %d inliers of %d matches in %d passes, gains of attenuation / backscatter / veil "
                  "colour %s (%.2f s)" % (E.fnum(tests[j]), c["inliers"], c["matches"], c["iters"], c["gains"], t_ret + c["seconds"]), flush=True)
        add("coarse: render with the query's water, match, PnP", "coarse_water", rw, (w0, time.time()))
        use = rw[min(warm, max(len(rw) - 1, 0)):]
        res["water_render"] = dict(inliers=float(np.mean([r["inliers"] for r in use])), matches=float(np.mean([r["matches"] for r in use])),
                                   inliers_map_water=float(np.mean([x["coarse"]["inliers"] for x in runs[min(warm, max(len(runs) - 1, 0)):]])),
                                   fit_seconds=float(np.mean([r["water_s"] for r in use])))
        print("[gscpe] render with the query's water: %.0f inliers per query against %.0f with the map's water, water fit %.3f s per pass" % (
            res["water_render"]["inliers"], res["water_render"]["inliers_map_water"], res["water_render"]["fit_seconds"]), flush=True)
    if not paper:
        add("refine: + masked warping", "refine", rows_of(runs, "refine"), win)

    try:
        if paper:
            raise StopIteration
        rows, w0 = [], time.time()
        for j in range(len(tests)):
            r = loc.localize(imgs[j], topk=1)
            rows.append(dict(ok=bool(r["ok"]), sec=r["seconds"], pose=np.asarray(r["pose"], dtype=np.float64), num=map_nums[r["idx"][0]]))
        win_ff = (w0, time.time())
        for j, r in enumerate(rows):
            r["ev"] = evaluate(j, r["pose"], r["num"])
        add("no render: match the map frame, PnP", "ours", rows, win_ff)
    except StopIteration:
        pass
    except Exception as e:
        res["notes"].append("matching against the retrieved map frame failed: %s: %s" % (type(e).__name__, e))

    if ctx.get("ablation", True) and runs and not paper:
        for label, over in (("refine without the pyramid", dict(levels=0, steps=steps * (levels + 1))), ("refine without the mask", dict(use_mask=False)),
                            ("refine with a brightness fit", dict(gain=True))):
            try:
                rows = []
                for j, x in enumerate(runs):
                    r = warp(j, x["coarse"]["pose"], x["num"], "underwater", **over)
                    rows.append(dict(ok=x["coarse"]["ok"] and r["valid"], sec=x["retrieval"] + x["coarse"]["seconds"] + r["seconds"],
                                     pose=r["pose"], ev=evaluate(j, r["pose"], x["num"])))
                add(label, "ablation", rows)
            except Exception as e:
                res["notes"].append("%s failed: %s: %s" % (label, type(e).__name__, e))
        try:
            dry, win_dry = pipeline("restored", "no water model")
            res["stages_no_water"] = stage_means(dry)
            add("no water model: coarse", "no water", rows_of(dry, "coarse"), win_dry)
            add("no water model: refine", "no water", rows_of(dry, "refine"), win_dry)
        except Exception as e:
            res["notes"].append("the run without the water model failed: %s: %s" % (type(e).__name__, e))

    if ctx.get("loc_public") is not None and not paper:
        try:
            lp = ctx["loc_public"]
            rows, w0 = [], time.time()
            for j in range(len(tests)):
                r = lp.localize(imgs[j], topk=1)
                rows.append(dict(ok=bool(r["ok"]), sec=r["seconds"], pose=np.asarray(r["pose"], dtype=np.float64), num=map_nums[r["idx"][0]]))
            win_pub = (w0, time.time())
            for j, r in enumerate(rows):
                r["ev"] = evaluate(j, r["pose"], r["num"])
            add("public MASt3R, no render: match, PnP", "public", rows, win_pub)
            pub, win_pub = pipeline("underwater", "public MASt3R as retrieval and matcher", lp)
            res["stages_public"] = stage_means(pub)
            add("public MASt3R matcher: coarse", "public", rows_of(pub, "coarse"), win_pub)
            add("public MASt3R matcher: refine", "public", rows_of(pub, "refine"), win_pub)
        except Exception as e:
            res["notes"].append("public MASt3R failed: %s: %s" % (type(e).__name__, e))

    if ctx.get("fast", True) and tests:
        fk = dict(topk=int(ctx.get("fast_topk", 2)), photo=str(ctx.get("fast_photo", "lcn")), levels=tuple(ctx.get("fast_levels", (3, 2, 1))),
                  iters=tuple(ctx.get("fast_iters", (5, 4, 3))))
        chk = dict(ctx.get("fast_check") or {})
        at = lambda which: (lambda p, i: rgbd(p, map_nums[i], which))
        half = dev.type == "cuda"
        if half:
            try:
                loc.match(loc.encode(imgs[0], half=True), [0], lean=True, half=True)
            except Exception as e:
                half = False
                res["notes"].append("half precision is not usable here: %s: %s" % (type(e).__name__, e))
        info = dict(options=dict(fk, check=chk), half=bool(half))
        ak = dict(photo=fk["photo"], levels=fk["levels"], iters=fk["iters"], support=int(ctx.get("fast_support", 64)))
        anchors, low = None, None
        try:
            if paper and not anchor_only:
                raise StopIteration
            anchors = LF.TokenAnchors(loc, cell=float(ctx.get("fast_cell", 0.25)))
            info["anchors"] = dict(n=anchors.m, tokens=anchors.n_tokens, cell=anchors.cell, voxel=anchors.voxel, dim=anchors.dim, mb=anchors.megabytes(),
                                   seconds=anchors.seconds, support=ak["support"])
            d = int(ctx.get("fast_dim", 128))
            if ctx.get("ablation", True) and 0 < d < anchors.dim:
                low = LF.TokenAnchors(loc, cell=anchors.cell, dim=d)
                info["anchors"].update(low_dim=low.dim, low_mb=low.megabytes(), low_kept=low.kept)
        except StopIteration:
            pass
        except Exception as e:
            res["notes"].append("the anchors of the map could not be built: %s: %s" % (type(e).__name__, e))

        def coarse_only(r):
            return dict(r, pose=r["coarse"], seconds=r["seconds"] - r["stages"]["render"] - r["stages"]["align"])

        keep_paper = {"fast + check, TensorRT encoder"} if getattr(loc, "trt", None) is not None else {"fast + check (decoder when it fails)"}
        if anchor_only:
            keep_paper = {"anchors, PnP only", "anchors, PnP only, TensorRT encoder"}
        if paper:
            info["rows"] = ("anchors only: " if anchor_only else "fast only: " if fast_only else "paper: ") + ", ".join(sorted(keep_paper))

        def timed(label, family, fn, keep=None):
            if paper and label not in keep_paper:
                return
            try:
                fn(imgs[0])
                rows, w0 = [], time.time()
                for j in range(len(tests)):
                    r = fn(imgs[j])
                    r.pop("fq", None)
                    rows.append(dict(ok=bool(r["ok"]), sec=r["seconds"], pose=np.asarray(r["pose"], dtype=np.float64), num=map_nums[r["idx"][0]], raw=r))
                win_f = (w0, time.time())
                for j, r in enumerate(rows):
                    r["ev"] = evaluate(j, r["pose"], r["num"])
                add(label, family, rows, win_f)
                if keep:
                    use = [r["raw"] for r in rows[min(warm, max(len(rows) - 1, 0)):]]
                    mean = lambda f: float(np.mean([f(x) for x in use]))
                    st = {k: mean(lambda x, k=k: x["stages"].get(k, 0.0)) for k in ("encoder", "tokens", "pnp", "render", "align", "select", "decoder", "matching")}
                    st.update({"fallback_" + k: mean(lambda x, k=k: x["stages"].get("fallback_" + k, 0.0)) for k in ("decoder", "matching", "pnp")})
                    extra = {}
                    if "corr" in use[0]:
                        extra = dict(matches=mean(lambda x: x["matches"]), inliers=mean(lambda x: x["inliers"]), steps=mean(lambda x: x["steps"]),
                                     agree=mean(lambda x: x.get("agree", 0)), seen=mean(lambda x: x.get("seen", 0)),
                                     densified=mean(lambda x: 100.0 * float(x.get("densified", False))),
                                     corr=float(np.median([x["corr"] for x in use if x["corr"] is not None])) if any(x["corr"] is not None for x in use) else None,
                                     valid=mean(lambda x: x["valid"]), fallback=mean(lambda x: 100.0 * float(x.get("fallback", False))))
                    info[keep] = dict(stages=st, backend=use[0].get("backend"), **extra)
            except Exception as e:
                res["notes"].append("%s failed: %s: %s" % (label, type(e).__name__, e))

        def with_trt(fn):
            def run(im):
                loc.use_trt = True
                try:
                    return fn(im)
                finally:
                    loc.use_trt = False
            return run

        timed("no render, descriptor branch only", "lean", lambda im: loc.localize(im, topk=1, lean=True), "lean")
        if half:
            timed("no render, branch only, half prec.", "lean", lambda im: loc.localize(im, topk=1, lean=True, half=True), "lean_half")
        timed("fast: tokens, PnP, direct alignment", "fast", lambda im: LF.localize_fast(loc, im, at("underwater"), **fk), "fast")
        timed("fast + check (decoder when it fails)", "fast", lambda im: LF.localize_tiered(loc, im, at("underwater"), check=chk, **fk), "tiered")
        if half:
            timed("fast + check, half precision", "fast", lambda im: LF.localize_tiered(loc, im, at("underwater"), check=chk, half=True, **fk), "tiered_half")
        if ctx.get("ablation", True):
            timed("fast, render without the water model", "fast", lambda im: LF.localize_fast(loc, im, at("restored"), **fk))
        if getattr(loc, "trt", None) is not None:
            info["trt"] = dict(loc.trt_info)
            timed("fast: TensorRT encoder", "trt", with_trt(lambda im: LF.localize_fast(loc, im, at("underwater"), **fk)), "trt_fast")
            timed("fast + check, TensorRT encoder", "trt",
                  with_trt(lambda im: LF.localize_tiered(loc, im, at("underwater"), check=chk, half=half, **fk)), "trt_tiered")
            timed("no render: TensorRT encoder", "trt", with_trt(lambda im: loc.localize(im, topk=1)), "trt_norender")
            timed("no render, branch only, TensorRT encoder", "trt", with_trt(lambda im: loc.localize(im, topk=1, lean=True)), "trt_lean")
        if ctx.get("loc_public") is not None:
            timed("public MASt3R: tokens, PnP, alignment", "public", lambda im: LF.localize_fast(ctx["loc_public"], im, at("underwater"), **fk))
        if anchors is not None:
            timed("anchors, PnP only", "anchor", lambda im: LF.localize_anchor(loc, im, anchors, support=ak["support"]), "anchor_pnp")
            if getattr(loc, "trt", None) is not None:
                timed("anchors, PnP only, TensorRT encoder", "trt", with_trt(lambda im: LF.localize_anchor(loc, im, anchors, support=ak["support"])), "trt_anchor_pnp")
            timed("anchors: map tokens in 3D, alignment", "anchor", lambda im: LF.localize_fast(loc, im, at("underwater"), anchors=anchors, **ak), "anchor")
            timed("anchors + check (decoder if it fails)", "anchor", lambda im: LF.localize_tiered(loc, im, at("underwater"), check=chk, anchors=anchors, **ak),
                  "anchor_tiered")
            if half:
                timed("anchors + check, half precision", "anchor",
                      lambda im: LF.localize_tiered(loc, im, at("underwater"), check=chk, half=True, anchors=anchors, **ak), "anchor_tiered_half")
            if ctx.get("ablation", True):
                timed("anchors, PnP only, no alignment", "anchor", lambda im: coarse_only(LF.localize_fast(loc, im, at("underwater"), anchors=anchors, **ak)))
                timed("anchors without the second pass", "anchor", lambda im: LF.localize_fast(loc, im, at("underwater"), anchors=anchors, guided=False, **ak))
                timed("anchors, render without the water", "anchor", lambda im: LF.localize_fast(loc, im, at("restored"), anchors=anchors, **ak))
                if low is not None:
                    timed("anchors in %d dimensions" % low.dim, "anchor", lambda im: LF.localize_fast(loc, im, at("underwater"), anchors=low, **ak), "anchor_low")
            wat = ctx.get("water")
            if wat is not None:
                import loc_water as LW
                wf = lambda p, i: wat(p, map_nums[i])
                wk = dict(levels=tuple(ctx.get("water_levels", fk["levels"])), iters=tuple(ctx.get("water_iters", fk["iters"])), support=ak["support"])
                info["water_cfg"] = dict(ext=bool(LW.self_check(dev)), levels=list(wk["levels"]), iters=list(wk["iters"]))
                timed("anchors: water aligned", "water", lambda im: LF.localize_fast(loc, im, None, anchors=anchors, water=wf, **wk), "water")
                timed("anchors + check: water aligned", "water", lambda im: LF.localize_tiered(loc, im, None, check=chk, anchors=anchors, water=wf, **wk),
                      "water_tiered")
                if half:
                    timed("anchors + check, water, half prec.", "water",
                          lambda im: LF.localize_tiered(loc, im, None, check=chk, half=True, anchors=anchors, water=wf, **wk), "water_tiered_half")
                if ctx.get("ablation", True):
                    timed("anchors: water aligned, frozen water", "water",
                          lambda im: LF.localize_fast(loc, im, None, anchors=anchors, water=wf, transport=False, **wk), "water_frozen")
                    if info["water_cfg"]["ext"]:
                        timed("anchors: water aligned, PyTorch steps", "water",
                              lambda im: LF.localize_fast(loc, im, None, anchors=anchors, water=wf, backend="torch", **wk), "water_torch")
            if ctx.get("loc_public") is not None:
                try:
                    pub_anchors = LF.TokenAnchors(ctx["loc_public"], cell=anchors.cell)
                    timed("public MASt3R: anchors, alignment", "public",
                          lambda im: LF.localize_fast(ctx["loc_public"], im, at("underwater"), anchors=pub_anchors, **ak))
                except Exception as e:
                    res["notes"].append("public MASt3R anchors failed: %s: %s" % (type(e).__name__, e))
        info.update(lean_ok=loc.lean_ok, lean_diff=loc.lean_diff)
        res["fast"] = info
        save()

    ram = [r for r in tegra.window(0, time.time()) if "ram_used_mb" in r]
    tegra.stop()
    peak = torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0
    res["memory"] = {"gpu_peak_gib": max(whole_peak, peak) / 2 ** 30, "gpu_peak_localization_gib": peak / 2 ** 30,
                     "rss_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 2 ** 30,
                     "store_mb": loc.megabytes()}
    if ram:
        res["memory"].update(system_ram_peak_mb=max(r["ram_used_mb"] for r in ram), system_ram_total_mb=ram[-1]["ram_total_mb"])
    res["device"] = dict(zip(("gpu", "board", "power_mode"), B.device_lines(dev)))
    res["reproj_px"], res["subsample"], res["warmup"] = float(loc.reproj), int(loc.subsample), warm
    res = P.clean(res)
    save()
    return res


def fmt(v, spec):
    return "-" if v is None else spec % v


def table(rows, key_t, key_acc, unit):
    head = "   %-38s %6s %6s %6s %6s | %8s %7s %6s %5s | %6s %6s %6s | %7s %7s %6s %7s" % (
        "method", "10/5", "5/5", "2/2", "1/1", "t " + unit, "rot deg", "px", "flow", "LPIPS", "SSIM", "PSNR", "s mean", "s med", "FPS", "J")
    out = [head]
    for r in rows:
        if r.get(key_acc) is None:
            continue
        out.append("   %-38s %6.1f %6.1f %6.1f %6.1f | %8.3f %7.3f %6s %5s | %6s %6s %6s | %7s %7s %6s %7s" % (
            r["label"], r[key_acc][0], r[key_acc][1], r[key_acc][2], r[key_acc][3], r[key_t], r["r"], fmt(r.get("px"), "%.2f"), fmt(r.get("flow"), "%.1f"),
            fmt(r.get("lpips"), "%.3f"), fmt(r.get("ssim"), "%.3f"), fmt(r.get("psnr"), "%.2f"), fmt(r.get("s_mean"), "%.3f"),
            fmt(r.get("s_med"), "%.3f"), fmt(r.get("fps"), "%.2f"), fmt(r.get("joule"), "%.1f")))
    return out


KEY_ROWS = ("no render: match the map frame, PnP", "no render, descriptor branch only", "no render, branch only, half prec.", "coarse: render, match, PnP",
            "refine: + masked warping", "fast: tokens, PnP, direct alignment",
            "fast + check (decoder when it fails)", "fast + check, half precision", "anchors: map tokens in 3D, alignment",
            "anchors + check (decoder if it fails)", "anchors + check, half precision", "anchors: water aligned", "anchors + check: water aligned",
            "anchors + check, water, half prec.", "fast: TensorRT encoder", "fast + check, TensorRT encoder",
            "no render: TensorRT encoder", "no render, branch only, TensorRT encoder")


def mapping_parts(info):
    ms = info.get("mapping_seconds")
    if not ms:
        return None, None
    parts = [("Stage 1", ms)]
    if info.get("load_seconds") is not None:
        parts.append(("reading the Stage 1 output and loading the networks", info["load_seconds"]))
    gm = info.get("map_seconds")
    parts.append(("Gaussian map", gm) if "field_seconds" in info else ("Gaussian map and medium field", gm))
    if "field_seconds" in info:
        parts.append(("medium field fit", info["field_seconds"]))
    tot = sum(float(v) for _, v in parts if v is not None)
    say = lambda k, v: "%s %.0f s" % (k, float(v)) if v is not None else ("no medium field fitted" if k == "medium field fit" else "%s not timed" % k)
    return tot, ", ".join(say(k, v) for k, v in parts)


def in_short(res, info):
    L = []
    mf = int(info.get("mapping_frames") or info["map_frames"])
    tot, how = mapping_parts(info)
    if tot is not None:
        L.append(" In short    mapping, run once: %d frames in %.0f s, %.1f s per frame" % (mf, tot, tot / mf))
        L.append("             %s" % how)
    L.append(" %s localization of one query: seconds (FPS) | queries within 2 %% and 2 deg, within 5 %% and 5 deg | median error %% of depth, deg"
             " | flow px (no reference)" % ("           " if tot is not None else "In short   "))
    nq, sk = int(res.get("frames") or 0), int(res.get("skipped") or 0)
    L.append("             %d queries scored, %d of the %d queries of the split have no accepted reference and are left out" % (nq, sk, nq + sk))
    by = {r["label"]: r for r in res["rows"]}
    for lab in KEY_ROWS:
        r = by.get(lab)
        if r is None or r.get("acc") is None or r.get("s_mean") is None:
            continue
        L.append("               %-38s %5.2f s (%s FPS) | %5.1f %%  %5.1f %% | %5.2f %%  %5.2f deg | %s" % (
            lab, r["s_mean"], fmt(r.get("fps"), "%4.2f"), r["acc"][2], r["acc"][1], r["t"], r["r"], fmt(r.get("flow"), "%.1f")))
    return L


def report(res, info):
    L = ["=" * W, " Swimm3R localization, protocol of GS-CPE (arXiv 2608.10938): split, pipeline, metrics and pseudo ground truth", "-" * W]
    d = res["device"]
    L.append(" device      %s%s%s | torch %s%s" % (
        d["gpu"], " | " + d["board"] if d["board"] else "", " | power mode " + d["power_mode"] if d["power_mode"] else "",
        torch.__version__, " | CUDA " + str(torch.version.cuda) if torch.version.cuda else ""))
    L.append(" scene       %s | %d x %d" % (info["scene"], info["hw"][0], info["hw"][1]))
    L.append(" split       %d map frames (training set: the map and the retrieval database) | %d queries (test set, never in the mapping)%s" % (
        info["map_frames"], res["frames"], " | %s" % info["split"] if info.get("split") else ""))
    st = res["memory"]["store_mb"]
    L.append(" map         %.2f M primitives, one feed forward pass, no training on the scene | %.1f MB as float32 tensors | tokens %.1f MB | points %.1f MB" % (
        info["primitives"] / 1e6, info["map_mb"], st["tokens"], st["points"]))
    L.append(" model       %s" % info["model"])
    tot, how = mapping_parts(info)
    if tot is not None:
        mf = int(info.get("mapping_frames") or info["map_frames"])
        L.append(" mapping     %.0f s for %d frames (%.2f s per frame), run once before localization" % (tot, mf, tot / mf))
        L.append("             %s%s" % (how, ". The poses of the queries come from this same reconstruction" if mf != info["map_frames"] else ""))
    L += ["-" * W] + in_short(res, info)
    L += ["-" * W] + R.reference_lines(res.get("fit"), info.get("reference"), res.get("skipped"))
    rc = res.get("reference_check") or {}
    if rc.get("n"):
        L.append(" Check       render of the map at the reference poses against the queries, no estimate involved: optical flow median %s px, LPIPS %s, PSNR %s (%d queries)" % (
            fmt(rc.get("flow"), "%.2f"), fmt(rc.get("lpips"), "%.3f"), fmt(rc.get("psnr"), "%.2f"), rc["n"]))
    df = res.get("difficulty") or {}
    if df.get("t") is not None:
        L.append(" Queries     a median of %.1f %% of depth and %.1f deg from the nearest map frame (largest %.1f %%, %.1f deg), the map frames near it see %.0f %% of the view" % (
            df["t"], df["r"], df["t_max"], df["r_max"], 100.0 * df["seen"]))
    q = res.get("retrieval") or {}
    if q.get("top1") is not None:
        L.append(" Retrieval   best map frame by the similarity of the encoder tokens, it sees at least %.0f %% of the view for %.1f %% of the %d queries" % (
            100.0 * q["covisible"], q["top1"], q["n"]))
    wp = res["warp"]
    L += ["-" * W, " Pipeline    retrieval -> render of the map at the pose (underwater RGB and depth in one pass) -> matching of the query and the render with the backbone",
          "             -> the matches of the render lifted by the rendered depth -> PnP with RANSAC, at most %d passes -> warping refinement: mask voted by" % res["coarse_iters"],
          "             %d nearby views, %d pyramid levels of %d Adam steps at rate %g on a quaternion and a translation, new anchor render after %.1f %% of depth or %.1f deg" % (
              wp["views"], wp["levels"] + 1, wp["steps"], wp["lr"], 100.0 * wp["eps_t"], wp["eps_r"]),
          " Accuracy    share of the queries within both thresholds, translation / rotation in deg. Median errors next to it.",
          " Units       the map has no metric scale. Translation is given in % of the median depth of the map, so 1 % is 1 cm at 1 m range (thresholds 10, 5, 2, 1 %)."]
    L += table(res["rows"], "t", "acc", "%")
    if res.get("depth_m"):
        L += ["   the same in cm with the median depth of the map taken as %.2f m (given by the user, not measured here): thresholds 10cm/5deg, 5cm/5deg, 2cm/2deg, 1cm/1deg" % res["depth_m"]]
        L += table(res["rows"], "cm", "acc_cm", "cm")
    bad = ["%s %d" % (r["label"], r["fails"]) for r in res["rows"] if r.get("fails")]
    if bad:
        L.append("   queries for which PnP gave no pose or the refinement had no valid pixel (the pose before that step is scored): " + " | ".join(bad))
    s = res.get("stages")
    if s:
        L += ["-" * W, " Runtime     mean per query, the first %d queries left out as warm-up" % res["warmup"],
              "   retrieval %.0f ms (encoder of the query and map frame choice) | coarse %.0f ms in %.2f passes, a pass: render %.0f ms, encoder of the render %.0f ms," % (
                  1e3 * s["retrieval"], 1e3 * s["coarse"], s["iters"], 1e3 * s["coarse_render"], 1e3 * s["coarse_encoder"]),
              "   decoder and heads %.0f ms, matching %.0f ms, PnP %.0f ms | refinement %.0f ms: anchor renders %.0f ms, mask %.0f ms, %.0f steps %.0f ms, %.2f new anchors" % (
                  1e3 * s["coarse_decoder"], 1e3 * s["coarse_matching"], 1e3 * s["coarse_pnp"], 1e3 * s["refine"], 1e3 * s["refine_render"], 1e3 * s["refine_mask"],
                  s["steps"], 1e3 * s["refine_steps"], s["rerenders"]),
              "   coarse stage: %.0f inliers of %.0f matches on average, stopped before the last pass for %.0f %% of the queries | the mask keeps %.0f %% of the pixels" % (
                  s["inliers"], s["matches"], s["converged"], s["mask_share"])]
    fa = res.get("fast")
    if fa:
        o = fa["options"]
        L += ["-" * W, " Fast path   one encoder pass of the query and no decoder: its tokens are matched to the tokens of the best %d map frames (mutual nearest" % o["topk"],
              "             neighbours, refined inside the 3 x 3 neighbours), the matches are lifted by the points of the map at the token centres and PnP gives a",
              "             first pose. The query is then aligned directly to the underwater render of the map at that pose, Gauss-Newton on %s over the" % (
                  "the locally normalised intensity" if o["photo"] == "lcn" else "the colours with one gain and offset per channel"),
              "             pyramid levels 1/%s, no network. The check accepts the result or sends the query through the decoder (descriptor branch only)." % (
                  ", 1/".join(str(2 ** int(x)) for x in o["levels"]))]
        ms = lambda d, k: 1e3 * d["stages"].get(k, 0.0)
        for key, name in (("fast", "fast"), ("tiered", "fast + check"), ("tiered_half", "fast + check, half precision"), ("trt_fast", "fast, TensorRT encoder"),
                          ("trt_tiered", "fast + check, TensorRT")):
            d = fa.get(key)
            if not d:
                continue
            L.append("   %-28s encoder %.0f ms | tokens %.0f ms | PnP %.0f ms | render %.0f ms | alignment %.0f ms in %.1f steps | %.0f inliers of %.0f token matches | "
                     "correlation %s" % (name, ms(d, "encoder"), ms(d, "tokens"), ms(d, "pnp"), ms(d, "render"), ms(d, "align"), d["steps"], d["inliers"], d["matches"],
                                         fmt(d.get("corr"), "%.2f")))
            if key != "fast":
                L.append("   %-28s %.0f %% of the queries fail the check and go through the decoder (mean over all queries: decoder %.0f ms, matching %.0f ms, PnP %.0f ms)" % (
                    "", d["fallback"], ms(d, "fallback_decoder"), ms(d, "fallback_matching"), ms(d, "fallback_pnp")))
        an = fa.get("anchors")
        if an:
            L += ["   Anchors: the tokens of all map frames placed at their points of the map, tokens inside one cell (%.2f of the footprint of a token at the median depth)" % an["cell"],
                  "   are merged. %d anchors from %d tokens, %d dimensions, %.1f MB, built in %.2f s. The query tokens are matched to all anchors at once (no retrieval, no" % (
                      an["n"], an["tokens"], an["dim"], an["mb"], an["seconds"]),
                  "   map frame is chosen first), PnP with RANSAC gives the pose. Second pass: every anchor is projected with that pose and counts as agreeing when the query",
                  "   token it matches best lies at most one token from its projection. With fewer than %d inliers the pose is refitted on the agreeing anchors." % an["support"]]
            if an.get("low_dim"):
                L.append("   In %d dimensions (principal directions of the anchors, %.0f %% of the energy) the anchors take %.1f MB." % (
                    an["low_dim"], 100.0 * an["low_kept"], an["low_mb"]))
        tr = fa.get("trt")
        if tr:
            L.append("   TensorRT encoder: FP16 engine of the encoder with the LoRA merged (%s), tokens against PyTorch cosine mean %.5f, lowest %.4f, "
                     "encoder %.1f ms against %.1f ms in PyTorch" % ("built in %.0f s" % tr["seconds_build"] if tr.get("built") else "cached engine",
                                                                     tr["cos_mean"], tr["cos_min"], tr["ms_trt"], tr["ms_torch"]))
        wa = fa.get("water_cfg")
        if wa:
            L += ["   Water aligned: one render of the in air colour, depth and opacity of the map at the PnP pose (half resolution when the levels allow it),",
                  "   then Gauss-Newton on the query against J exp(-beta_D z) + B_inf (1 - exp(-beta_B z)) with z the depth of every point in the moved camera,",
                  "   so the attenuation and the veil change with the pose inside the solve (frozen water: the water of the start depth, as a fixed render). One",
                  "   gain per colour channel. Levels 1/%s, %s steps. Steps of a level run %s." % (
                      ", 1/".join(str(2 ** int(x)) for x in wa["levels"]), "/".join(str(x) for x in wa["iters"]),
                      "in the C++ extension (tools/csrc, one loop per level, two kernels and one copy to the host per step)" if wa["ext"] else
                      "in PyTorch (the C++ extension is not built or did not match on this device)")]
        for key, name in (("anchor", "anchors"), ("anchor_tiered", "anchors + check"), ("anchor_tiered_half", "anchors + check, half prec."),
                          ("anchor_low", "anchors, fewer dimensions"), ("water", "water aligned"), ("water_tiered", "water aligned + check"),
                          ("water_tiered_half", "water + check, half prec."), ("water_frozen", "water aligned, frozen water"),
                          ("water_torch", "water aligned, PyTorch steps")):
            d = fa.get(key)
            if not d:
                continue
            L.append("   %-28s encoder %.0f ms | tokens %.0f ms | PnP %.0f ms | render %.0f ms | alignment %.0f ms in %.1f steps | %.0f inliers of %.0f matches | "
                     "%.0f of %.0f anchors in view agree | refit for %.0f %% | correlation %s" % (
                         name, ms(d, "encoder"), ms(d, "tokens"), ms(d, "pnp"), ms(d, "render"), ms(d, "align"), d["steps"], d["inliers"], d["matches"],
                         d["agree"], d["seen"], d["densified"], fmt(d.get("corr"), "%.2f")))
            if "tiered" in key:
                L.append("   %-28s %.0f %% of the queries fail the check and go through the decoder (mean over all queries: decoder %.0f ms, matching %.0f ms, PnP %.0f ms)" % (
                    "", d["fallback"], ms(d, "fallback_decoder"), ms(d, "fallback_matching"), ms(d, "fallback_pnp")))
        for key, name in (("lean", "descriptor branch only"), ("lean_half", "branch only, half precision")):
            d = fa.get(key)
            if d:
                L.append("   %-28s encoder %.0f ms | map frame choice %.1f ms | decoder and heads %.0f ms | matching %.0f ms | PnP %.0f ms" % (
                    name, ms(d, "encoder"), ms(d, "select"), ms(d, "decoder"), ms(d, "matching"), ms(d, "pnp")))
        L.append("   the descriptors without the pointmap branch %s; half precision %s" % (
            "differ from the full head by at most %.1e" % fa["lean_diff"] if fa.get("lean_ok") else "are not available here, those rows use the full head",
            "available" if fa.get("half") else "not available on this device"))
    m = res["memory"]
    L += ["-" * W, " Footprint   GPU memory peak %.2f GiB allocated (%.2f GiB during localization) | process memory peak %.2f GiB" % (
        m["gpu_peak_gib"], m["gpu_peak_localization_gib"], m["rss_peak_gib"])]
    if "system_ram_peak_mb" in m:
        L.append("             system memory peak %d MB of %d MB (tegrastats, CPU and GPU share it)" % (m["system_ram_peak_mb"], m["system_ram_total_mb"]))
    L.append("             weights %s (the MASt3R base weights are not counted)" % " + ".join("%s %.1f MB" % (k, v) for k, v in info["weights_mb"].items()))
    L += ["-" * W,
          " px: median shift of the map points in the image between the estimate and the reference. flow: median optical flow in px between the query and the",
          " render at the estimated pose, no reference involved. LPIPS, SSIM, PSNR: underwater render at the estimated pose against the query. The reference",
          (" is matched with another matcher (LoFTR) than every method below, its 3D points are those of the map." if (res.get("fit") or {}).get("matcher") else
           " is made with the matcher of the map itself, so the rows that match with the same backbone are not independent of it.")
          + " Time per query runs from the query on the GPU to the pose. Image loading and scoring are not timed. J: mean power of the pass",
          " (tegrastats) times the mean time per query. PnP threshold %.1f px, solver: %s. Matching grid every %d px." % (
              res["reproj_px"], res.get("solver", "none"), res["subsample"]),
          " Taken from the paper: test 1 to train 3 split with unseen queries, pose of the best retrieved frame as the start, render, match, lift by the rendered",
          " depth, PnP with RANSAC (2000 draws) in at most 3 passes, warping refinement with a visibility mask (consistency share 0.3), 3 pyramid levels of 20 Adam steps at",
          " rate 3e-4, median errors and accuracy at four thresholds, runtime per query. Different here: the map is one feed forward pass in place of a 3DGS",
          " trained for 30000 steps, the retrieval and the matcher are the backbone of the map in place of NetVLAD and VGGT, lengths are relative to the depth",
          " (the paper gives 0.02 m for the depth agreement of the mask, here %.1f %% of the depth; stop of the coarse stage below %.2f %% and %.2f deg)." % (
              100.0 * wp["tau_d"], 100.0 * res["eps"][0], res["eps"][1]),
          " Not stated in the paper, chosen here: %d mask views shifted sideways by %.0f %% of the depth, opacity threshold %.1f." % (
              wp["views"], 100.0 * wp["shift"], wp["tau_alpha"]),
          " Rows 'refine without ...' start from the same coarse poses (without the pyramid: the same number of steps at full resolution). 'refine with a",
          " brightness fit' is not in the paper: before every step one gain and offset per colour channel is fitted between the warped query and the render.",
          " 'no water model' renders the restored colours of the map without the medium in both stages. 'no render' matches the query to the retrieved",
          " map frame itself, with no rendering at all.",
          " 'public MASt3R matcher' runs the same pipeline on the same map with the public weights for the retrieval and the matching.",
          " 'descriptor branch only' skips the pointmap regression of both views, which localization never reads; the descriptors are the same.",
          " 'anchors' rows use no retrieval and no decoder: one encoder pass of the query, one product with the anchors of the map, PnP, one render, alignment."]
    for n in res.get("notes", []):
        L.append(" note: %s" % n)
    L.append("=" * W)
    return "\n".join(L)
