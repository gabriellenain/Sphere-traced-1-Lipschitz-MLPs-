# Sphere-traced 1-Lipschitz MLPs

Multi-view surface reconstruction with a signed distance field that is 1-Lipschitz by construction, so plain sphere tracing finds its surface exactly. Training uses only images, with no masks.

- **Field.** Fourier features are fed into a stack of convex potential layers (CPL) with MaxMin activations. A one-step power iteration keeps every layer 1-Lipschitz.
- **Rendering.** Each pixel ray is sphere traced to the surface. Bracketed roots are refined with Newton/bisection steps. The hit point `x(θ)` gets its gradient from the implicit function theorem (IDR).
- **Loss.** A small patch on the tangent plane at `x(θ)` is compared, by RGB zero-mean NCC, between the reference view and its 6 nearest views. A pair counts only if the source camera sees the point, which is checked by tracing from that camera, and if the patch correlates positively.
- **Initialisation.** A sphere around the sparse SfM points is carved by [ACMMP](https://github.com/GhiXu/ACMMP) depth maps. The network is fitted to the signed distance of the carved volume.

## Layout

```
lip_tracer/
  model.py    1-Lipschitz SDF (CPL + MaxMin, Fourier features)
  tracing.py  sphere tracing, root refinement, implicit gradient, visibility
  ncc.py      multi-view patch ZNCC loss
  data.py     DTU scenes in the IDR layout, cameras and rays
  acmmp.py    export a scene for ACMMP and read its output
  carve.py    carved initial volume from ACMMP depths
  init.py     fit the network to the carved volume
  train.py    training loop
  mesh.py     marching cubes
  config.py   hyper-parameters (defaults = DTU recipe)
scripts/run_dtu.sh   whole pipeline for one scan
```

## Install

```bash
pip install -r requirements.txt
```

ACMMP is only needed to build the initialisation. Build it from the [upstream repository](https://github.com/GhiXu/ACMMP), which needs CUDA and OpenCV. Its `CMakeLists.txt` targets `sm_60` only, so set `-gencode` to match your GPU.

## Data

DTU in the IDR/NeuS layout, one folder per scan:

```
scan24/
  image/000000.png ...
  cameras.npz                 world_mat_i, scale_mat_i
  sparse_sfm_points.txt       SfM points in the normalised frame (from Geo-NeuS)
```

The `sparse_sfm_points.txt` files come with the [Geo-NeuS](https://github.com/GhiXu/Geo-Neus) DTU data. The carve uses them to place the initial sphere and to clip the volume.

## Run

```bash
scripts/run_dtu.sh 24
```

The script runs these steps, which can also be run one at a time:

```bash
python -m lip_tracer.acmmp --scene data/dtu/scan24 --work work/scan24    # images/, cams/, pair.txt
ACMMP work/scan24                                                         # depth maps in work/scan24/ACMMP
python -m lip_tracer.carve --scene data/dtu/scan24 --acmmp work/scan24 --out init/scan24
python -m lip_tracer.train --scene data/dtu/scan24 --init-grid init/scan24/init_sdf.npy --out runs/scan24
python -m lip_tracer.mesh runs/scan24/ckpt/step_100000.pt --scene data/dtu/scan24 --out scan24.ply
```
