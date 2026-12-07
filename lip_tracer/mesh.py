"""Marching-cubes mesh of a trained SDF in world coordinates.

python -m lip_tracer.mesh <checkpoint.pt> --scene <dtu scan dir> --out mesh.ply
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from .model import SDF


@torch.no_grad()
def extract_mesh(f: SDF, scale_mat: np.ndarray, res: int = 512, bound: float = 1.0) -> trimesh.Trimesh:
    """Largest connected component of the zero level set inside [-bound, bound]^3, mapped by scale_mat."""
    device = next(f.parameters()).device
    lin = torch.linspace(-bound, bound, res, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1).reshape(-1, 3)
    vol = torch.cat([f(p) for p in grid.split(1 << 18)]).reshape(res, res, res).cpu().numpy()
    spacing = 2 * bound / (res - 1)
    verts, faces, *_ = marching_cubes(vol, level=0.0, spacing=(spacing,) * 3)
    mesh = trimesh.Trimesh(verts - bound, faces, process=False)
    mesh = max(mesh.split(only_watertight=False), key=lambda m: m.area)
    mesh.apply_transform(scale_mat)
    return mesh


def load_sdf(path: Path, device: str = "cpu") -> SDF:
    ckpt = torch.load(path, map_location=device)
    f = SDF(**ckpt.get("model", {}))
    f.load_state_dict(ckpt["f"])
    return f.to(device).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale_mat = np.load(args.scene / "cameras.npz")["scale_mat_0"].astype(np.float64)
    extract_mesh(load_sdf(args.checkpoint, device), scale_mat, args.res).export(args.out)
