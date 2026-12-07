"""Carve the initial shape: a sphere around the sparse SfM points minus the space ACMMP depths see as empty.

python -m lip_tracer.carve --scene data/dtu/scan24 --acmmp work/scan24 --out init/scan24
writes init_sdf.npy (signed distance on a res^3 grid over [-bound, bound]^3, indexed [z, y, x]) and init_mesh.ply.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.ndimage import binary_closing, label
from skimage.measure import marching_cubes

from .acmmp import read_dmb
from .data import load_cameras
from .init import grid_sdf


def acmmp_depth(work: Path, view: int, conf_thresh: float, cost_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Geometrically consistent ACMMP depth and its mask of pixels with clip(1 - cost / cost_scale) > conf_thresh."""
    out = work / "ACMMP" / f"2333_{view:08d}"
    depth = read_dmb(out / "depths_geom.dmb").astype(np.float32)
    depth[~np.isfinite(depth) | (depth < 0)] = 0.0
    cost = read_dmb(out / "costs.dmb").astype(np.float32)
    if cost.shape != depth.shape:
        cost = F.interpolate(torch.from_numpy(cost)[None, None], size=depth.shape, mode="bilinear",
                             align_corners=False)[0, 0].numpy()
    cost[~np.isfinite(cost)] = cost_scale
    conf = np.clip(1.0 - cost / cost_scale, 0.0, 1.0) * (depth > 1e-6)
    return depth, (conf > conf_thresh) & (depth > 1e-3)


def carve(scene: Path, work: Path, res: int = 512, bound: float = 1.5, conf: float = 0.5, votes_req: int = 3,
          margin_vox: float = 3.0, clip_vox: float = 2.0, close_iters: int = 2) -> np.ndarray:
    voxel = 2 * bound / (res - 1)
    sfm = np.loadtxt(scene / "sparse_sfm_points.txt", dtype=np.float64).reshape(-1, 3)
    sfm = sfm[np.isfinite(sfm).all(1) & (np.abs(sfm) <= bound).all(1)]
    sfm32 = sfm.astype(np.float32)
    center = ((sfm32.min(0) + sfm32.max(0)) * 0.5).astype(np.float32)
    dist = np.linalg.norm(sfm32.astype(np.float64) - center.astype(np.float64), axis=1)
    radius = min(bound, float(np.percentile(dist, 99.9)) + 0.02)

    lin = np.linspace(-bound, bound, res, dtype=np.float32)
    z, y, x = lin[:, None, None] - center[2], lin[None, :, None] - center[1], lin[None, None, :] - center[0]
    occ = (x * x + y * y + z * z) <= float(radius * radius)
    idx = np.argwhere(occ)
    pts = np.stack([lin[idx[:, 2]], lin[idx[:, 1]], lin[idx[:, 0]]], -1).astype(np.float64)
    print(f"sphere centre {np.round(center, 3).tolist()} radius {radius:.3f}: {len(idx)} voxels")

    # a voxel seen in front of a valid depth (by more than the margin) in votes_req views is empty
    K, c2w = load_cameras(scene)
    votes = np.zeros(len(idx), dtype=np.uint16)
    margin = margin_vox * voxel
    for v in range(len(list((work / "ACMMP").glob("2333_*")))):
        depth, valid = acmmp_depth(work, v, conf)
        h, w = depth.shape
        R, c = c2w[v, :3, :3].astype(np.float64), c2w[v, :3, 3].astype(np.float64)
        for s in range(0, len(pts), 500_000):
            cam = (pts[s:s + 500_000] - c) @ R
            front = cam[:, 2] > 1e-5
            zs = np.where(front, cam[:, 2], 1.0)
            u = np.rint(cam[:, 0] / zs * K[v, 0, 0] + K[v, 0, 2]).astype(np.int64)
            r = np.rint(cam[:, 1] / zs * K[v, 1, 1] + K[v, 1, 2]).astype(np.int64)
            inb = front & (u >= 0) & (u < w) & (r >= 0) & (r < h)
            d = np.zeros(len(cam))
            ok = np.zeros(len(cam), dtype=bool)
            d[inb], ok[inb] = depth[r[inb], u[inb]], valid[r[inb], u[inb]]
            votes[s:s + 500_000] += inb & ok & (cam[:, 2] < d - margin)
        print(f"view {v:3d}: {int((votes >= votes_req).sum())} voxels carved so far")
    empty = idx[votes >= votes_req]
    occ[empty[:, 0], empty[:, 1], empty[:, 2]] = False

    lo, hi = sfm.min(0) - clip_vox * voxel, sfm.max(0) + clip_vox * voxel
    inside = [(lin >= lo[a]) & (lin <= hi[a]) for a in range(3)]
    occ &= inside[2][:, None, None] & inside[1][None, :, None] & inside[0][None, None, :]
    occ = binary_closing(occ, structure=np.ones((3, 3, 3), dtype=bool), iterations=close_iters)
    labels, n = label(occ, structure=np.ones((3, 3, 3), dtype=np.int8))
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        occ = labels == sizes.argmax()
    return occ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--acmmp", type=Path, required=True, help="ACMMP work folder (python -m lip_tracer.acmmp)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()
    bound = 1.5
    occ = carve(args.scene, args.acmmp, args.res, bound)
    args.out.mkdir(parents=True, exist_ok=True)
    sdf = grid_sdf(occ, bound)
    np.save(args.out / "init_sdf.npy", sdf)
    spacing = 2 * bound / (args.res - 1)
    verts, faces, *_ = marching_cubes(sdf, 0.0, spacing=(spacing,) * 3)
    scale_mat = np.load(args.scene / "cameras.npz")["scale_mat_0"].astype(np.float64)
    mesh = trimesh.Trimesh(verts[:, ::-1] - bound, faces[:, ::-1], process=False)
    mesh.apply_transform(scale_mat)
    mesh.export(args.out / "init_mesh.ply")
    print(f"{occ.mean():.2%} of the grid inside -> {args.out}")
