import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 128
N_OUT = 14
N_X = 7
BETA_GAUSS = 4.0


def rot_to_quat(m):
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q0 = torch.stack([1 + t, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1)
    q1 = torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1)
    q2 = torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], m[:, 1, 2] + m[:, 2, 1]], -1)
    q3 = torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1)
    cand = torch.stack([q0, q1, q2, q3], 1)
    pick = torch.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1).argmax(-1)
    return F.normalize(cand[torch.arange(m.shape[0], device=m.device), pick], dim=-1)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def dedup_views(xyz, z, conf, valid, rot, trans, focal, tol=0.05, passes=3, pp=None):
    k, h, w = z.shape
    none = torch.zeros_like(valid)
    if k < 2 or tol <= 0:
        return none
    dev, hw = z.device, h * w
    fl = torch.as_tensor(focal, dtype=z.dtype, device=dev).reshape(-1)
    fl = fl.expand(k) if fl.numel() == 1 else fl
    if pp is None:
        cx, cy = torch.full((k,), w / 2.0, device=dev, dtype=z.dtype), torch.full((k,), h / 2.0, device=dev, dtype=z.dtype)
    else:
        cx, cy = pp[:, 0].to(z.dtype), pp[:, 1].to(z.dtype)
    xf, zf, cf, vf = xyz.reshape(k, hw, 3), z.reshape(k, hw), conf.reshape(k, hw), valid.reshape(k, hw)
    src, dst = [], []
    for i in range(k):
        own = torch.nonzero(vf[i]).squeeze(1)
        if own.numel() == 0:
            continue
        xi, zi, ci = xf[i][own], zf[i][own], cf[i][own]
        for j in range(k):
            if i == j:
                continue
            xc = (xi - trans[j]) @ rot[j]
            d = xc[:, 2]
            ok = d > 1e-6
            ds = torch.where(ok, d, torch.ones_like(d))
            iu = torch.floor(fl[j] * xc[:, 0] / ds + cx[j]).long()
            iv = torch.floor(fl[j] * xc[:, 1] / ds + cy[j]).long()
            ok = ok & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
            flat = iv.clamp(0, h - 1) * w + iu.clamp(0, w - 1)
            zj, cj = zf[j][flat], cf[j][flat]
            better = (zj < zi) | ((zj == zi) & ((cj > ci) | ((cj == ci) & (j < i))))
            cand = ok & vf[j][flat] & ((d - zj).abs() < tol * zj) & better
            if bool(cand.any()):
                src.append(i * hw + own[cand])
                dst.append(j * hw + flat[cand])
    if not src:
        return none
    src, dst = torch.cat(src), torch.cat(dst)
    vflat = valid.reshape(-1)

    def beaten(owner):
        out = torch.zeros_like(vflat)
        out[src[owner[dst]]] = True
        return out

    keep = vflat
    for _ in range(max(1, int(passes))):
        keep = vflat & ~beaten(keep)
    return (vflat & beaten(keep)).reshape(k, h, w)


def footprint_frames(xyz, z, gvalid, cam, camx, nrm, fp, s_min=0.7, s_max=4.0, edge_tol=0.1):
    ray = F.normalize(xyz - cam[:, None, None], dim=-1)
    none = ~torch.isfinite(nrm).all(-1) | (nrm.norm(dim=-1) < 0.5)
    n = torch.where(none[..., None], -ray, nrm)
    n = torch.where(((n * ray).sum(-1) > 0)[..., None], -n, n)
    grazing = (n * ray).sum(-1).abs() < 0.1
    n = F.normalize(torch.where(grazing[..., None], -ray, n), dim=-1)
    cosv = (-(n * ray).sum(-1)).clamp(0.1, 1.0)
    x0 = torch.where(gvalid[..., None], xyz, torch.zeros_like(xyz))
    g = gvalid

    z0 = torch.where(gvalid, z, torch.ones_like(z))

    def diff(dim):
        a, b = x0.roll(-1, dims=dim), x0.roll(1, dims=dim)
        ga, gb = g.roll(-1, dims=dim), g.roll(1, dims=dim)
        size = xyz.shape[dim]
        idx = torch.arange(size, device=xyz.device)
        shape = [1, 1, 1]
        shape[dim] = size
        first, last = (idx == 0).view(shape), (idx == size - 1).view(shape)
        ga = ga & ~last & ((z0.roll(-1, dims=dim) - z0).abs() < edge_tol * z0)
        gb = gb & ~first & ((z0 - z0.roll(1, dims=dim)).abs() < edge_tol * z0)
        both = ga & gb & g
        d = torch.where(both[..., None], 0.5 * (a - b), torch.where((ga & g)[..., None], a - x0, torch.where((gb & g)[..., None], x0 - b, torch.zeros_like(x0))))
        return d, (ga | gb) & g

    du, oku = diff(2)
    dv, okv = diff(1)
    cx = camx[:, None, None].expand_as(xyz)
    t1 = cx - (cx * n).sum(-1, keepdim=True) * n
    alt = torch.cross(n, ray.roll(1, dims=-1), dim=-1)
    t1 = F.normalize(torch.where((t1.norm(dim=-1, keepdim=True) > 1e-3), t1, alt), dim=-1)
    t2 = torch.cross(n, t1, dim=-1)
    m00, m01 = (du * t1).sum(-1), (dv * t1).sum(-1)
    m10, m11 = (du * t2).sum(-1), (dv * t2).sum(-1)
    a = m00 * m00 + m01 * m01
    b = m00 * m10 + m01 * m11
    d = m10 * m10 + m11 * m11
    half = 0.5 * (a + d)
    disc = torch.sqrt((0.25 * (a - d) ** 2 + b * b).clamp_min(0.0))
    s1 = torch.sqrt((half + disc).clamp_min(0.0))
    s2 = torch.sqrt((half - disc).clamp_min(0.0))
    th = 0.5 * torch.atan2(2.0 * b, a - d)
    ok = oku & okv & torch.isfinite(s1) & torch.isfinite(s2) & (s1 > 0)
    iso = fp / cosv.sqrt()
    s1 = torch.where(ok, s1, iso)
    s2 = torch.where(ok, s2, iso)
    th = torch.where(ok, th, torch.zeros_like(th))
    lo, hi = s_min * fp, s_max * fp
    s1 = torch.minimum(torch.maximum(s1, lo), hi)
    s2 = torch.minimum(torch.maximum(s2, lo), hi)
    c, s = torch.cos(th)[..., None], torch.sin(th)[..., None]
    e1 = c * t1 + s * t2
    e2 = torch.cross(n, e1, dim=-1)
    return torch.stack([e1, e2, n], dim=-1), torch.stack([s1, s2], dim=-1), cosv, ok


def build_discs(xyz, z, valid, gvalid, cam, camx, nrm, fp, feat, J, raw, med=None, times=None, s_min=0.7, s_max=4.0):
    with torch.no_grad():
        frame, s, cosv, ok = footprint_frames(xyz, z, gvalid, cam, camx, nrm, fp, s_min, s_max)
        k, h, w = valid.shape
        vid = torch.arange(k, device=xyz.device)[:, None, None].expand(k, h, w)[valid]
        out = dict(centre=xyz[valid], frame=frame[valid], s=s[valid], fp=fp[valid], cosv=cosv[valid], shaped=ok[valid], vid=vid)
        if times is not None:
            out["t"] = times.float()[vid]
    out.update(feat=feat[valid], J=J[valid], raw=raw[valid], n_pix=int(valid.sum()))
    if med is not None:
        out["med"] = med[valid].detach()
    return out


class _Res(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.f(x)


class DiscHead(nn.Module):
    disc = True
    scaffold = False

    def __init__(self, feat_dim=FEAT_DIM, width=128, blocks=2, opacity_bias=3.0, k=0.6, thick=0.15, pos_range=0.0, depth_range=0.0,
                 scale_lo=0.2, scale_hi=0.7, thick_range=0.7, rot_deg=30.0, four_d=False, gate_init=0.0, transient=0.0,
                 colour_base="observed", med_in=6, dedup=0.05, s_min=0.7, s_max=4.0):
        super().__init__()
        if colour_base not in ("restored", "observed"):
            raise ValueError(f"colour_base {colour_base} is neither restored nor observed")
        if colour_base == "observed" and int(med_in) <= 0:
            raise ValueError("an observed colour base needs the water of every pixel as input (med_in > 0)")
        if four_d and not (float(gate_init) > 0.0 and float(transient) > 0.0):
            raise ValueError("the 4D disc head is the transient share: gate_init > 0 and transient > 0")
        self.cfg = dict(feat_dim=int(feat_dim), width=int(width), blocks=int(blocks), opacity_bias=float(opacity_bias), k=float(k),
                        thick=float(thick), pos_range=float(pos_range), depth_range=float(depth_range), scale_lo=float(scale_lo),
                        scale_hi=float(scale_hi), thick_range=float(thick_range), rot_deg=float(rot_deg),
                        four_d=bool(four_d), gate_init=float(gate_init), transient=float(transient),
                        colour_base=str(colour_base), med_in=int(med_in), dedup=float(dedup), s_min=float(s_min), s_max=float(s_max), disc=True)
        self.opt = dict(self.cfg)
        self.colour_only = False
        in_dim = feat_dim + 3 + 4
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width))
        self.med = None
        if int(med_in) > 0:
            self.med = nn.Linear(int(med_in), width)
        self.blocks = nn.ModuleList([_Res(width) for _ in range(int(blocks))])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, N_OUT + N_X))
        with torch.no_grad():
            if self.med is not None:
                self.med.weight.zero_()
                self.med.bias.zero_()
            last = self.out[-1]
            last.weight.zero_()
            last.bias.zero_()
            last.bias[13] = float(opacity_bias)
        start = torch.zeros(N_OUT + N_X)
        start[13] = float(opacity_bias)
        keep = torch.zeros(N_OUT + N_X, dtype=torch.bool)
        keep[10:13] = True
        self.register_buffer("start", start, persistent=False)
        self.register_buffer("colour_rows", keep, persistent=False)

    @staticmethod
    def kwargs(cfg):
        return {k: v for k, v in cfg.items() if k != "disc"}

    def forward(self, a):
        from model.splatt3r_head import Splatt3RHead
        c = self.cfg
        s, fp = a["s"], a["fp"]
        geo = torch.stack([a["cosv"], torch.log(s[:, 0] / fp), torch.log(s[:, 1] / fp), a["shaped"].float()], dim=-1)
        f = self.inp(torch.cat([a["feat"].float(), a["J"].float(), geo.float()], dim=-1))
        if self.med is not None:
            if "med" not in a:
                raise ValueError("this head reads the water in front of every pixel: build_discs(..., med=...)")
            f = f + self.med(a["med"].to(f.dtype))
        for blk in self.blocks:
            f = blk(f)
        o = self.out(f)
        if self.colour_only:
            o = torch.where(self.colour_rows[None], o, self.start[None].to(o.dtype))
        fr = a["frame"]
        uv = c["pos_range"] * torch.tanh(o[:, 0:2]) * s
        dn = c["depth_range"] * torch.tanh(o[:, 2]) * fp
        means = a["centre"] + fr[:, :, 0] * uv[:, 0:1] + fr[:, :, 1] * uv[:, 1:2] + fr[:, :, 2] * dn[:, None]

        def bound(x, lo, hi):
            up = hi * torch.tanh(x / hi) if hi > 0 else torch.zeros_like(x)
            down = lo * torch.tanh(x / lo) if lo > 0 else torch.zeros_like(x)
            return torch.where(x >= 0, up, down)

        lr = torch.cat([bound(o[:, 3:5], c["scale_lo"], c["scale_hi"]), bound(o[:, 5:6], c["thick_range"], c["thick_range"])], dim=-1)
        base = torch.stack([c["k"] * s[:, 0], c["k"] * s[:, 1], c["thick"] * fp], dim=-1)
        scales = base * torch.exp(lr)
        half = math.tan(math.radians(c["rot_deg"]) / 2.0)
        rv = o[:, 7:10]
        rn = torch.sqrt(rv.square().sum(dim=-1, keepdim=True) + 1e-12)
        dq = torch.cat([torch.ones_like(o[:, :1]), half * torch.tanh(rn) * rv / rn], dim=-1)
        quat = quat_mul(rot_to_quat(fr), F.normalize(dq, dim=-1))
        colour = Splatt3RHead.colour(o[:, 10:13], a["J"].float())
        opacity = torch.sigmoid(o[:, 13])
        n = means.shape[0]
        out = dict(means=means, scales=scales, quat=quat, opacity=opacity, J=colour, raw=a["raw"],
                   offset=torch.cat([c["pos_range"] * torch.tanh(o[:, 0:2]), (c["depth_range"] * torch.tanh(o[:, 2]))[:, None]], dim=-1),
                   scale_edges=(scales.detach() / fp[:, None]).max(dim=-1).values,
                   slot=torch.zeros(n, dtype=torch.long, device=means.device),
                   beta=torch.full((n,), BETA_GAUSS, device=means.device, dtype=means.dtype))
        if c["four_d"]:
            gate = torch.sigmoid(o[:, N_OUT + 1] + math.log(c["gate_init"] / (1.0 - c["gate_init"])))
            t0 = a["t"] if "t" in a else torch.zeros(n, device=means.device)
            out.update(gate=gate, tw_rel=torch.full_like(gate, c["transient"]), tb=torch.zeros_like(gate), vel=torch.zeros_like(means),
                       t_src=t0.to(means.dtype), transient=c["transient"])
        return out


def head_chunks(head, a, size=400000):
    n = a["centre"].shape[0]
    if n <= size:
        return head(a)
    outs = []
    for i in range(0, n, size):
        outs.append(head({k: (v[i:i + size] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v) for k, v in a.items()}))
    return {k: (torch.cat([o[k] for o in outs]) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in outs[0].items()}


def describe_disc(m):
    return f"disc head {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M parameters, {m.cfg}"
