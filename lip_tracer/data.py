"""DTU scenes in the IDR layout: image/*.png and cameras.npz (world_mat_i, scale_mat_i)."""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.linalg import rq
from torch import Tensor


def decompose_camera(world_mat: np.ndarray, scale_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """K (3, 3) and camera-to-world c2w (4, 4) in the normalised frame where the object fits the unit sphere."""
    P = world_mat[:3, :4].astype(np.float64)
    K, R = rq(P[:, :3])
    T = np.diag(np.where(np.diag(K) == 0, 1.0, np.sign(np.diag(K))))
    K, R = K @ T, T @ R
    if np.linalg.det(R) < 0:
        K[:, 2] *= -1.0
        R[2, :] *= -1.0
    K = (K / K[2, 2]).astype(np.float32)
    center = -R.T @ np.linalg.solve(K.astype(np.float64), P[:, 3])
    center = (np.linalg.inv(scale_mat) @ np.append(center, 1.0))[:3]
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = center
    return K, c2w


def load_cameras(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    cams = np.load(scene / "cameras.npz")
    n = len([k for k in cams.files if k.startswith("world_mat_") and "inv" not in k])
    Ks, c2ws = zip(*(decompose_camera(cams[f"world_mat_{i}"], cams[f"scale_mat_{i}"]) for i in range(n)))
    return np.stack(Ks), np.stack(c2ws)


def load_scene(scene: Path) -> dict:
    """Images (V, H, W, 3) in [0, 1], intrinsics K (V, 3, 3) and c2w (V, 4, 4)."""
    paths = sorted(p for p in (scene / "image").glob("*.png") if not p.name.startswith("."))
    images = np.stack([imageio.imread(p)[..., :3].astype(np.float32) / 255.0 for p in paths])
    K, c2w = load_cameras(scene)
    assert len(K) >= len(images), f"{len(images)} images but {len(K)} cameras in {scene}"
    return {"images": torch.from_numpy(images), "K": torch.from_numpy(K[:len(images)]),
            "c2w": torch.from_numpy(c2w[:len(images)])}


def pixel_rays(K: Tensor, c2w: Tensor, H: int, W: int, idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Origins, unit directions and view index of the rays through pixel centres, idx = (view * H + y) * W + x."""
    vi = idx // (H * W)
    pix = idx % (H * W)
    x, y = (pix % W).double(), (pix // W).double()
    Kv = K[vi].double()
    d = torch.stack([(x - Kv[:, 0, 2]) / Kv[:, 0, 0], (y - Kv[:, 1, 2]) / Kv[:, 1, 1], torch.ones_like(x)], -1)
    d = (d.unsqueeze(-2) * c2w[vi, :3, :3].double()).sum(-1)
    d = d / d.norm(dim=-1, keepdim=True)
    return c2w[vi, :3, 3], d.float(), vi


def nearest_cameras(c2w: Tensor, n: int) -> Tensor:
    """(V, n) indices of the n closest other camera centres."""
    dist = torch.cdist(c2w[:, :3, 3], c2w[:, :3, 3])
    dist.fill_diagonal_(float("inf"))
    return dist.topk(n, largest=False, dim=1).indices
