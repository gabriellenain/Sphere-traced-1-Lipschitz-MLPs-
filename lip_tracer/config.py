"""Hyper-parameters. The defaults are the recipe used for the DTU results."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    # network
    hidden: int = 256
    depth: int = 8
    multires: int = 6

    # sphere tracing (normalised frame, object inside the unit sphere)
    iters: int = 64
    eps: float = 1e-4
    t_far: float = 5.0
    start_radius: float = 1.2       # rays start where they enter this sphere
    bracket_iters: int = 16
    newton_steps: int = 2

    # visibility of a surface point from a source camera
    occ_iters: int = 32
    occ_eps: float = 1e-3
    occ_slack: float = 0.01

    # photo-consistency
    n_src: int = 6                  # nearest cameras used as source views
    cos_thresh: float = 0.1
    ncc_patch: int = 5
    ncc_half_pix: float = 2.0

    # initialisation from the carved grid
    bound: float = 1.5
    init_steps: int = 40000
    init_batch: int = 4096
    init_lr: float = 0.1

    # training
    steps: int = 300000
    batch: int = 16384
    lr: float = 1e-3
    fg_fraction: float = 0.9        # share of rays drawn among those hitting the initial surface
    grad_clip: float = 1.0
