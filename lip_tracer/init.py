"""Initialise the SDF by regressing the distance transform of a carved occupancy grid."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from .model import SDF


def grid_sdf(occ: np.ndarray, bound: float) -> np.ndarray:
    """Signed Euclidean distance transform, negative inside, in scene units."""
    voxel = 2 * bound / max(occ.shape[0] - 1, 1)
    return ((distance_transform_edt(~occ) - distance_transform_edt(occ)) * voxel).astype(np.float32)


def fit_to_grid(f: SDF, occ: np.ndarray, cam_centers: torch.Tensor, cfg, log=print) -> SDF:
    """occ is indexed [z, y, x] over [-bound, bound]^3. Half of each batch is drawn within 4 voxels of the surface;
    a hinge keeps every camera centre outside."""
    device = cam_centers.device
    res, bound = occ.shape[0], cfg.bound
    sdf = torch.from_numpy(grid_sdf(occ, bound)).reshape(-1).to(device)
    lin = torch.from_numpy(np.linspace(-bound, bound, res, dtype=np.float32)).to(device)
    band = (sdf.abs() <= 4.0 * (2 * bound / (res - 1))).nonzero(as_tuple=True)[0]
    n_band = min(cfg.init_batch // 2, band.numel())
    opt = torch.optim.Adam(f.parameters(), lr=cfg.init_lr)
    for step in range(cfg.init_steps):
        idx = torch.cat([torch.randint(sdf.numel(), (cfg.init_batch - n_band,), device=device),
                         band[torch.randint(band.numel(), (n_band,), device=device)]])
        x = torch.stack([lin[idx % res], lin[idx // res % res], lin[idx // (res * res)]], -1)
        loss = F.mse_loss(f(x), sdf[idx]) + F.relu(-f(cam_centers)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == cfg.init_steps - 1:
            log(f"[init {step:6d}/{cfg.init_steps}] loss {loss.item():.6f}")
    return f
