"""Write a DTU scene in the layout ACMMP reads (images/, cams/, pair.txt), in the normalised frame.

python -m lip_tracer.acmmp --scene data/dtu/scan24 --work work/scan24 && ACMMP work/scan24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from .data import load_cameras


def read_dmb(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        _, h, w, nb = np.fromfile(f, dtype="<i4", count=4)
        data = np.fromfile(f, dtype="<f4", count=int(h * w * nb))
    return data.reshape((h, w) if nb == 1 else (h, w, nb))


def write_cam(path: Path, K: np.ndarray, c2w: np.ndarray, n_depth: int = 192) -> None:
    R = c2w[:3, :3].T.astype(np.float64)
    c = c2w[:3, 3].astype(np.float64)
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, -R @ c
    d_min, d_max = max(0.1, np.linalg.norm(c) - 1.1), np.linalg.norm(c) + 1.1
    lines = ["extrinsic", *(" ".join(f"{v:.10f}" for v in row) for row in E), "",
             "intrinsic", *(" ".join(f"{v:.10f}" for v in row) for row in K.astype(np.float64)), "",
             f"{d_min:.6f} {(d_max - d_min) / n_depth:.6f} {n_depth} {d_max:.6f}", ""]
    path.write_text("\n".join(lines))


def stage(scene: Path, work: Path, n_src: int = 10) -> None:
    (work / "images").mkdir(parents=True, exist_ok=True)
    (work / "cams").mkdir(exist_ok=True)
    K, c2w = load_cameras(scene)
    paths = sorted(p for p in (scene / "image").glob("*.png") if not p.name.startswith("."))
    for i, p in enumerate(paths):
        imageio.imwrite(work / "images" / f"{i:08d}.jpg", imageio.imread(p)[..., :3], quality=95)
        write_cam(work / "cams" / f"{i:08d}_cam.txt", K[i], c2w[i])
    centers = c2w[:len(paths), :3, 3].astype(np.float64)
    pairs = [str(len(paths))]
    for i, c in enumerate(centers):
        dist = np.linalg.norm(centers - c, axis=1)
        dist[i] = np.inf
        near = np.argsort(dist)[:n_src]
        pairs += [str(i), f"{n_src} " + " ".join(f"{j} {1.0 / max(dist[j], 1e-3):.4f}" for j in near)]
    (work / "pair.txt").write_text("\n".join(pairs) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    stage(args.scene, args.work)
