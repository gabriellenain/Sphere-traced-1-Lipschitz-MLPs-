"""Multi-view patch ZNCC at the sphere-traced surface points."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .tracing import visible


def _bmv(A: Tensor, x: Tensor) -> Tensor:
    return (A * x.unsqueeze(-2)).sum(-1)


def _project(K: Tensor, w2c: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
    """Pixel coordinates and camera depth of x (..., 3) for cameras broadcast over the leading dims."""
    xc = _bmv(w2c[..., :3, :3], x) + w2c[..., :3, 3]
    uvw = _bmv(K, xc)
    return uvw[..., :2] / uvw[..., 2:3].clamp(min=1e-6), xc[..., 2]


def _in_frame(uv: Tensor, z: Tensor, H: int, W: int) -> Tensor:
    return (z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)


def _bilinear(images: Tensor, vi: Tensor, uv: Tensor) -> Tensor:
    """images (V, H, W, C), vi (B,), uv (B, P, 2) -> (B, P, C)."""
    H, W = images.shape[1:3]
    u, v = uv[..., 0].clamp(0, W - 1), uv[..., 1].clamp(0, H - 1)
    u0, v0 = u.long(), v.long()
    u1, v1 = (u0 + 1).clamp(max=W - 1), (v0 + 1).clamp(max=H - 1)
    wu, wv = (u - u0.float()).unsqueeze(-1), (v - v0.float()).unsqueeze(-1)
    vi = vi[:, None]
    return (images[vi, v0, u0].float() * (1 - wu) * (1 - wv) + images[vi, v0, u1].float() * wu * (1 - wv)
            + images[vi, v1, u0].float() * (1 - wu) * wv + images[vi, v1, u1].float() * wu * wv)


def _patch_points(x: Tensor, n: Tensor, K: Tensor, w2c: Tensor, P: int, half_pix: float) -> Tensor:
    """(B, P*P, 3) grid on the tangent plane at x, spanning +-half_pix pixels in the reference view."""
    n = F.normalize(n, dim=-1)
    up = n.new_zeros(n.shape[0], 3)
    vertical = n[:, 1].abs() > 0.9
    up[:, 1] = (~vertical).float()
    up[:, 0] = vertical.float()
    t1 = F.normalize(torch.cross(n, up, dim=-1), dim=-1)
    t2 = torch.cross(n, t1, dim=-1)
    z = (_bmv(w2c[:, :3, :3], x) + w2c[:, :3, 3])[:, 2].clamp(min=1e-3)
    step = ((2.0 * half_pix / max(P - 1, 1)) * z / K[:, 0, 0]).detach()
    offs = torch.linspace(-(P - 1) / 2, (P - 1) / 2, P, device=x.device)
    oi, oj = (g.reshape(-1) for g in torch.meshgrid(offs, offs, indexing="ij"))
    return x.unsqueeze(1) + step[:, None, None] * (oi[None, :, None] * t1.unsqueeze(1)
                                                   + oj[None, :, None] * t2.unsqueeze(1))


def patch_zncc(images: Tensor, x: Tensor, n: Tensor, ref: Tensor, src: Tensor, pair_point: Tensor,
               K: Tensor, w2c: Tensor, P: int, half_pix: float) -> Tensor:
    """ZNCC (mean over RGB channels) of the patch at each point, seen from its reference view and a source view.

    x, n, ref are per point; src and pair_point (index into the points) are per pair.
    Returns (n_pairs,), NaN where the patch leaves an image or is textureless.
    """
    H, W = images.shape[1:3]
    pts = _patch_points(x, n, K[ref], w2c[ref], P, half_pix)
    uv_a, z_a = _project(K[ref, None], w2c[ref, None], pts)
    uv_b, z_b = _project(K[src, None], w2c[src, None], pts[pair_point])
    valid = _in_frame(uv_a, z_a, H, W).all(1)[pair_point] & _in_frame(uv_b, z_b, H, W).all(1)
    zf = x.new_full((pair_point.numel(),), float("nan"))
    if not valid.any():
        return zf
    pa = _bilinear(images, ref, uv_a)[pair_point[valid]]
    pb = _bilinear(images, src[valid], uv_b[valid])
    pa = pa - pa.mean(dim=1, keepdim=True)
    pb = pb - pb.mean(dim=1, keepdim=True)
    sa, sb = pa.norm(dim=1), pb.norm(dim=1)
    textured = (sa > 1e-4).all(1) & (sb > 1e-4).all(1)
    pa = pa[textured] / sa[textured].unsqueeze(1).clamp(min=1e-6)
    pb = pb[textured] / sb[textured].unsqueeze(1).clamp(min=1e-6)
    zncc = (pa * pb).sum(dim=1).mean(dim=1).clamp(-1.0, 1.0)
    zf = zf.clone()
    zf[valid.nonzero(as_tuple=True)[0][textured]] = zncc
    return zf


def ncc_loss(f, x: Tensor, hit: Tensor, n: Tensor, vi: Tensor, cams: dict, cfg) -> tuple[Tensor, dict]:
    """Mean over source slots of the mean (1 - ZNCC) over pairs with ZNCC > 0 whose point the source sees.

    x (B, 3) carries the gradient; n is the detached unit normal.
    """
    images, K, w2c, centers, neighbours = (cams[k] for k in ("images", "K", "w2c", "centers", "neighbours"))
    H, W = images.shape[1:3]
    B, S = x.shape[0], cfg.n_src
    src = neighbours[vi]                                                  # (B, S)
    xd = x.detach().unsqueeze(1).expand(B, S, 3)
    to_src = centers[src] - xd
    dist = to_src.norm(dim=-1).clamp(min=1e-6)
    dirs = to_src / dist.unsqueeze(-1)
    uv, z = _project(K[src], w2c[src], xd)
    ok = (hit.unsqueeze(1) & _in_frame(uv, z, H, W)
          & ((n.unsqueeze(1) * dirs).sum(-1).abs() > cfg.cos_thresh))     # (B, S)

    slot, point = ok.t().nonzero(as_tuple=True)                           # source-slot-major pairs
    if point.numel() == 0:
        return x.sum() * 0.0, {"pairs": 0, "kept": ok.new_zeros(0), "zncc": x.new_zeros(0)}
    used = ok.any(1)
    pts = used.nonzero(as_tuple=True)[0]
    pair_point = (used.cumsum(0) - 1)[point]
    zf = patch_zncc(images, x[pts], n[pts], vi[pts], src[point, slot], pair_point,
                    K, w2c, cfg.ncc_patch, cfg.ncc_half_pix)
    valid = ~torch.isnan(zf)
    z0 = torch.where(valid, zf, torch.zeros_like(zf))
    keep = valid & (z0 > 0.0)

    # occlusion: trace from the source camera to each kept point (only those can enter the loss)
    kidx = keep.nonzero(as_tuple=True)[0]
    if kidx.numel() > 0:
        p, s = point[kidx], slot[kidx]
        keep[kidx] = visible(f, centers[src[p, s]], -dirs[p, s], dist[p, s] - cfg.occ_slack, cfg)

    terms, has = [], []
    for k in range(S):
        mk = keep & (slot == k)
        count = mk.sum()
        terms.append(torch.where(mk, 1.0 - z0, 0.0).sum() / count.clamp(min=1))
        has.append(count > 0)
    has = torch.stack(has).float()
    loss = (torch.stack(terms) * has).sum() / has.sum().clamp(min=1)
    return loss, {"pairs": point.numel(), "kept": keep, "zncc": z0}
