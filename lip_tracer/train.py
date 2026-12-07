from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import load_scene, nearest_cameras, pixel_rays
from .init import fit_to_grid
from .mesh import extract_mesh
from .model import SDF
from .ncc import ncc_loss
from .tracing import hits, trace


class Log:
    def __init__(self, path: Path) -> None:
        self.file = open(path, "a", buffering=1)

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        self.file.write(msg + "\n")


def save(path: Path, **payload) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def initial_hits(f, K, c2w, H: int, W: int, cfg: Config, chunk: int = 1 << 21) -> torch.Tensor:
    """One boolean per pixel ray: does it hit the initial surface?"""
    n = c2w.shape[0] * H * W
    out = torch.empty(n, dtype=torch.bool, device=c2w.device)
    for s in range(0, n, chunk):
        o, d, _ = pixel_rays(K, c2w, H, W, torch.arange(s, min(s + chunk, n), device=c2w.device))
        out[s:s + chunk] = hits(f, o, d, cfg, cfg.occ_iters, max(cfg.occ_eps, cfg.eps))
    return out


def train(scene_dir: Path, init_grid: Path, out: Path, cfg: Config, seed: int = 0, compile: bool = True) -> SDF:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    log = Log(out / "train.log")
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    model_args = {"hidden": cfg.hidden, "depth": cfg.depth, "multires": cfg.multires}

    scene = load_scene(scene_dir)
    V, H, W = scene["images"].shape[:3]
    neighbours = nearest_cameras(scene["c2w"], cfg.n_src)
    K, c2w = scene["K"].to(device), scene["c2w"].to(device)
    cams = {"images": scene["images"].to(device).half(), "K": K, "w2c": torch.linalg.inv(c2w),
            "centers": c2w[:, :3, 3], "neighbours": neighbours.to(device)}
    log(f"{scene_dir}: {V} views {W}x{H}")

    f = SDF(**model_args).to(device)
    latest, init_ckpt = out / "ckpt" / "latest.pt", out / "ckpt" / "init.pt"
    ckpt = torch.load(latest, map_location=device) if latest.exists() else None
    if ckpt is not None:
        f.load_state_dict(ckpt["f"])
        log(f"resuming from step {ckpt['step']}")
    elif init_ckpt.exists():
        f.load_state_dict(torch.load(init_ckpt, map_location=device)["f"])
    else:
        occ = np.load(init_grid) < 0
        log(f"fitting the initial SDF to {init_grid} ({occ.shape[0]}^3, {occ.mean():.1%} inside)")
        fit_to_grid(f, occ, cams["centers"], cfg, log)
        save(init_ckpt, f=f.state_dict(), model=model_args, step=-1)
    field = torch.compile(f, dynamic=True) if compile and device == "cuda" else f

    hit_file = out / "init_hits.npz"
    if hit_file.exists():
        fg = torch.from_numpy(np.unpackbits(np.load(hit_file)["bits"], count=V * H * W).astype(bool)).to(device)
    else:
        fg = initial_hits(field, K, c2w, H, W, cfg)
        np.savez(hit_file, bits=np.packbits(fg.cpu().numpy()))
    fg_idx, bg_idx = fg.nonzero(as_tuple=True)[0], (~fg).nonzero(as_tuple=True)[0]
    n_fg = cfg.batch if bg_idx.numel() == 0 else int(cfg.batch * cfg.fg_fraction)
    log(f"{fg_idx.numel() / fg.numel():.1%} of the rays hit the initial surface")

    opt = torch.optim.Adam(f.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr / 10)
    start = 0
    if ckpt is not None:
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start = ckpt["step"] + 1

    t0 = time.time()
    for step in range(start, cfg.steps):
        idx = fg_idx[torch.randint(fg_idx.numel(), (n_fg,), device=device)]
        if n_fg < cfg.batch:
            idx = torch.cat([idx, bg_idx[torch.randint(bg_idx.numel(), (cfg.batch - n_fg,), device=device)]])
        o, d, vi = pixel_rays(K, c2w, H, W, idx)
        x, hit, escaped, n = trace(field, o, d, cfg)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        # escaped foreground rays still enter the loss, without gradient
        loss, stats = ncc_loss(field, x, hit | (escaped & fg[idx]), n, vi, cams, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        if step % 50 == 0:
            kept = stats["kept"]
            zncc = stats["zncc"][kept].mean().item() if kept.any() else 0.0
            log(f"step {step:6d}  loss {loss.item():.4f}  hit {hit.float().mean().item():.1%}  "
                f"pairs {int(kept.sum())}/{stats['pairs']}  zncc {zncc:.3f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  {(time.time() - t0) / (step - start + 1):.3f} s/step")
        if step % 500 == 0 or step == cfg.steps - 1:
            save(latest, f=f.state_dict(), model=model_args, opt=opt.state_dict(),
                 sched=sched.state_dict(), step=step)
        if step % 10000 == 0 and step > 0:
            save(out / "ckpt" / f"step_{step:06d}.pt", f=f.state_dict(), model=model_args, step=step)

    save(out / "ckpt" / "final.pt", f=f.state_dict(), model=model_args, step=cfg.steps - 1)
    scale_mat = np.load(scene_dir / "cameras.npz")["scale_mat_0"].astype(np.float64)
    extract_mesh(f, scale_mat).export(out / "mesh.ply")
    log(f"done: {out / 'mesh.ply'}")
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True, help="DTU scan in the IDR layout")
    ap.add_argument("--init-grid", type=Path, required=True, help="carved SDF grid from init/carve.py")
    ap.add_argument("--out", type=Path, required=True, help="run directory; an existing run is resumed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    for field in dataclasses.fields(Config):
        ap.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    args = ap.parse_args()
    cfg = Config(**{k.name: getattr(args, k.name) for k in dataclasses.fields(Config)})
    train(args.scene, args.init_grid, args.out, cfg, args.seed, not args.no_compile)


if __name__ == "__main__":
    main()
