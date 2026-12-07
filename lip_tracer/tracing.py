from __future__ import annotations

import torch
from torch import Tensor


def sphere_entry(o: Tensor, d: Tensor, radius: float) -> Tensor:
    """Distance to the first intersection with the origin-centred sphere (0 if inside or missed)."""
    b = (o * d).sum(-1)
    disc = b * b - ((o * o).sum(-1) - radius * radius)
    t = -b - disc.clamp(min=0.0).sqrt()
    return torch.where((disc > 0) & (t > 0), t, torch.zeros_like(t))


@torch.no_grad()
def march(f, o: Tensor, d: Tensor, iters: int, eps: float, t_far: float, t0: Tensor):
    """Sphere trace from t0. A sign change between two samples brackets the root.
    Returns t, converged, bracketed and the bracket [lo, hi].
    """
    B = o.shape[0]
    t = t0.clone()
    conv = torch.zeros(B, dtype=torch.bool, device=o.device)
    brk = torch.zeros_like(conv)
    have_prev = torch.zeros_like(conv)
    prev_t, prev_f = torch.zeros_like(t), torch.zeros_like(t)
    lo, hi = torch.zeros_like(t), torch.zeros_like(t)
    for _ in range(iters):
        idx = (~conv & (t < t_far)).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        ta = t[idx]
        fa = f(o[idx] + ta.unsqueeze(-1) * d[idx])
        cross = have_prev[idx] & (prev_f[idx] * fa < 0)
        new = cross | (fa.abs() < eps)
        lo[idx], hi[idx] = prev_t[idx], ta          # only read where bracketed
        brk[idx], conv[idx] = cross, new
        prev_t[idx], prev_f[idx] = ta, fa
        have_prev[idx] = True
        t[idx] = torch.where(new, ta, ta + fa)
    return t, conv, brk, lo, hi


@torch.no_grad()
def refine(f, o: Tensor, d: Tensor, lo: Tensor, hi: Tensor, steps: int, eps: float) -> Tensor:
    """Root of f(o + t d) in [lo, hi]: Newton steps with a finite-difference slope, bisection fallback."""
    flo = f(o + lo.unsqueeze(-1) * d)
    t = 0.5 * (lo + hi)
    act = torch.arange(t.numel(), device=t.device)
    for _ in range(steps):
        x = o[act] + t[act].unsqueeze(-1) * d[act]
        fx = f(x)
        keep = fx.abs() > eps
        act, x, fx = act[keep], x[keep], fx[keep]
        if act.numel() == 0:
            break
        da, ta, la, ha = d[act], t[act], lo[act], hi[act]
        fpm = f(torch.cat([x + 1e-3 * da, x - 1e-3 * da]))
        slope = (fpm[:act.numel()] - fpm[act.numel():]) / 2e-3
        newton = ta - fx / slope
        inside = (slope.abs() > 1e-6) & (newton > la) & (newton < ha)
        cand = torch.where(inside, newton, 0.5 * (la + ha))
        fc = f(o[act] + cand.unsqueeze(-1) * da)
        left = flo[act] * fc <= 0
        hi[act] = torch.where(left, cand, ha)
        lo[act] = torch.where(left, la, cand)
        flo[act] = torch.where(left, flo[act], fc)
        t[act] = cand
    return t


@torch.no_grad()
def surface(f, o: Tensor, d: Tensor, cfg, iters: int | None = None, eps: float | None = None):
    """March + bracket refinement. Returns t, converged (refined roots must reach |f| <= eps), bracketed."""
    iters = cfg.iters if iters is None else iters
    eps = cfg.eps if eps is None else eps
    t0 = sphere_entry(o, d, cfg.start_radius)
    t, conv, brk, lo, hi = march(f, o, d, iters, eps, cfg.t_far, t0)
    bidx = brk.nonzero(as_tuple=True)[0]
    if bidx.numel() > 0:
        ob, db = o[bidx], d[bidx]
        lb, hb = lo[bidx], hi[bidx]
        tb = refine(f, ob, db, torch.minimum(lb, hb), torch.maximum(lb, hb), cfg.bracket_iters, eps)
        t[bidx] = tb
        conv[bidx] = f(ob + tb.unsqueeze(-1) * db).abs() <= eps
    return t, conv, brk


@torch.no_grad()
def hits(f, o: Tensor, d: Tensor, cfg, iters: int, eps: float) -> Tensor:
    """Coarse hit test; rays that run out of iterations count if they end within eps of the surface."""
    t, conv, _ = surface(f, o, d, cfg, iters, eps)
    rest = (~conv & (t < cfg.t_far)).nonzero(as_tuple=True)[0]
    conv[rest] = f(o[rest] + t[rest].unsqueeze(-1) * d[rest]).abs() < eps
    return conv & (t < cfg.t_far) & (t >= 0)


def _newton_step(f, o: Tensor, d: Tensor, t: Tensor, idx: Tensor, eps: float) -> Tensor:
    # always one grad-enabled call, so the CPL power iteration advances the same way every step
    sel = idx if idx.numel() > 0 else idx.new_zeros(1)
    with torch.enable_grad():
        x = (o[sel] + t[sel].unsqueeze(-1) * d[sel]).detach().requires_grad_(True)
        fx = f(x)
        g, = torch.autograd.grad(fx.sum(), x)
    if idx.numel() == 0:
        return t
    s = (g * d[sel]).sum(-1)
    s = torch.where(s >= 0, s.clamp(min=1e-6), s.clamp(max=-1e-6))
    t = t.clone()
    t[idx] = t[sel] - (fx.detach() / s).clamp(-3 * eps, 3 * eps)
    return t


def trace(f, o: Tensor, d: Tensor, cfg):
    """Differentiable hit points x(theta) = x* - f(x*) / (n.d) d with x* found without gradients.

    Returns x_theta, hit, escaped (left t_far without a hit) and the detached normal at x*.
    """
    t, conv, brk = surface(f, o, d, cfg)
    hit = conv & (t < cfg.t_far) & (t >= 0)
    escaped = ~hit & (t >= cfg.t_far - cfg.eps)
    idx = (hit & ~brk).nonzero(as_tuple=True)[0]
    for _ in range(cfg.newton_steps):
        t = _newton_step(f, o, d, t, idx, cfg.eps)

    x_star = (o + t.unsqueeze(-1) * d).detach().requires_grad_(True)
    with torch.enable_grad():
        n, = torch.autograd.grad(f(x_star).sum(), x_star)
        f_star = f(x_star)
    nd = (n * d).sum(-1)
    nd = torch.where(nd != 0, nd.sign(), torch.ones_like(nd)) * nd.abs().clamp(min=1e-3)
    # forward value stays x*; only the parameter gradient goes through f(x*)
    step = torch.where(hit, (f_star - f_star.detach()) / nd, torch.zeros_like(f_star))
    x_theta = x_star - step.unsqueeze(-1) * d
    return x_theta, hit, escaped, n.detach()


@torch.no_grad()
def visible(f, o: Tensor, d: Tensor, t_max: Tensor, cfg) -> Tensor:
    """True where no surface lies on o + t d for t < t_max. Undecided rays count as occluded."""
    eps = cfg.occ_eps
    t = torch.minimum(sphere_entry(o, d, cfg.start_radius), t_max)
    vis = torch.zeros(o.shape[0], dtype=torch.bool, device=o.device)
    done = torch.zeros_like(vis)
    have_prev = torch.zeros_like(vis)
    prev_f = torch.zeros_like(t)
    for _ in range(cfg.occ_iters):
        idx = (~done).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        ta, tm = t[idx], t_max[idx]
        fa = f(o[idx] + ta.unsqueeze(-1) * d[idx])
        at_end = ta >= tm
        crossed = have_prev[idx] & (prev_f[idx] * fa < 0)
        inside = ~have_prev[idx] & (fa <= -eps)
        occluded = crossed | inside | ((fa.abs() < eps) & ~at_end)
        v = at_end & ~occluded
        keep = ~(occluded | v)
        vis[idx], done[idx] = v, ~keep
        prev_f[idx] = fa
        have_prev[idx] = True
        t[idx] = torch.where(keep, torch.minimum(ta + fa, tm), ta)
    return vis
