# PC-Side AI Depth Enhancement, 3DGS Avatars & Motion Branching

This guide covers running the PC-side real-data depth enhancer (`--enhance`),
spawning counterfactual 3D motion branches (`spawn_branch`), and dropping in
optional local GPU models (ONNX / PyTorch depth denoisers, 3D Gaussian Splatting
human avatars, and Human Motion Diffusion Models) on a wired Windows RTX PC
without modifying `central/preview_server.py`.

## 1. Zero-Copy Guarantee

By default (`--wire cpv4`, `--enhance` OFF), the relay forwards incoming
RVL depth + cropped JPEG color verbatim at ~0.01 ms/frame with zero RVL or
JPEG decoding.

Enabling PC-side enhancement (either via `--enhance` at startup or live from
the viewer's `set_enhance` toggle) activates on-demand RVL decode, enhancement,
and C-accelerated RVL re-encode while keeping cropped JPEG color pass-through
untouched. Turning `enabled: false` via `set_enhance` immediately restores
100% zero-copy `CPV4` pass-through.

## 2. Running the Built-In Real-Data Depth Enhancer

No PyTorch or ONNX Runtime installation is required for the built-in vectorized
`DepthEnhancer` (`central/depth_enhance.py`):

```bash
python3 -m central.preview_server --wire cpv4 --enhance \
  --enhance-hole-fill 2 --enhance-smooth-sigma 25.0
```

Stages applied per sensor (cropped to the active foreground bounding box):
1. **Spatial + temporal outlier rejection**: drops isolated flying pixels
   (< 2 consistent 8-neighbors within 60 mm) and uncorroborated single-frame
   multipath spikes (> 120 mm jump against a stable 2-frame history).
2. **Edge-preserving hole infill**: iteratively fills 1x1 to 3x3 interior ToF
   dropout holes up to `hole_fill_px` passes, strictly rejecting any hole whose
   neighbor depth span exceeds `discontinuity_mm` (60 mm) and requiring
   opposing-side enclosure so outer silhouettes never dilate.
3. **Edge-preserving bilateral smooth**: 3x3 Gaussian range filter
   (`smooth_sigma` mm, `0` disables).

### Live WebSocket Control (`set_enhance`)

```json
{"cmd": "set_enhance", "enabled": true, "hole_fill_px": 2, "smooth_sigma": 25.0}
```

The relay latches the active config under `relay_state.settings.enhance` and
broadcasts an updated `relay_state` to all connected viewers.

## 3. Dropping In Local GPU Models (Windows RTX PC)

Install GPU runtime dependencies only on the central Windows PC (never needed
on Jetson capture nodes):

```powershell
pip install onnxruntime-gpu   # or onnxruntime-directml for AMD/Intel GPUs
```

### A. Neural Depth Denoiser / Completion (`NeuralDepthBackend`)

Drop in any ONNX depth denoiser taking `[1, 1, H, W]` float32 metres and
emitting `[1, 1, H, W]` float32 metres:

```python
from central.depth_enhance import DepthEnhancer, OnnxDepthBackend
from central.preview_server import PreviewServer

backend = OnnxDepthBackend("models/kinect_depth_denoiser.onnx",
                           replaces_heuristic=False)
enhancer = DepthEnhancer(enabled=True, neural_backend=backend)
server = PreviewServer(wire="cpv4", depth_enhancer=enhancer)
server.run("0.0.0.0", 9000, "0.0.0.0", 8080)
```

For PyTorch models, subclass `NeuralDepthBackend` and implement
`enhance_depth(self, sensor_id, depth_u16, rgb_grid=None, timestamp_s=None)`.

### B. Canonical Rigged 3DGS Human Avatar (`central/avatar_3dgs.py`)

`CanonicalAvatar3DGSFitter` (subclass of `Avatar3DGSBackend`) fits a rigged,
canonical-space 3D Gaussian Splatting (3DGS) human avatar from a short
360-degree turnaround `CPR1`/`CPR2` recording (1-camera or multi-camera) paired
with a companion `<take_id>.skel.json` (`CPSK1`) COCO-17 skeleton track.

#### Recording a Turnaround Take (`--pose-joints full`)

For accurate elbow, knee, and ankle articulation during both fitting and live
avatar driving, run capture nodes with the full 17-joint COCO skeleton instead
of the default `minimal` 7-joint preset (which omits elbows, knees, and ankles):

```bash
# On each capture node (real Azure Kinect + MoveNet):
python3 -m node.kinect_node --host auto --sensor 0 --frames 0 \
  --pose-model models/movenet.onnx --pose-joints full

# Or with the K4AS synthetic live harness:
python3 scripts/run_k4as_live.py --no-discovery --skeleton
```

When a take is recorded in `preview_server`, fused world-frame skeletons are
written automatically to `<recordings_dir>/<take_id>.skel.json` (with
`"has_skeleton": true` in `<take_id>.json`), keeping the `CPR1`/`CPR2` binary
container 100% backward-compatible and `CPV4` zero-copy pass-through untouched.
If a live viewer only receives the `minimal` 7-joint set (`0, 5, 6, 9, 10, 11,
12`), `central/avatar_rig.py` (and its JS mirror) gracefully falls back using
deterministic 2-bone IK for missing elbows/knees and torso-relative rest-pose
inheritance for missing legs.

Have the subject stand upright in a slightly open, relaxed A-pose (clear gap
between arms and torso, feet shoulder-width apart) and slowly turn 360 degrees
for ~5-10 seconds.

#### Pipeline & LOD Tiers

1. **Rest-pose selection** (`select_rest_pose`): picks the most open, upright,
   planted-feet skeleton consistent with sequence-median bone lengths, yaw-aligns
   it to face `+Z`, centers horizontally, and grounds the soles at `y = 0`.
2. **10-bone SO(3)-equivariant rig** (`central/avatar_rig.py`): `torso`, `head`,
   `l_upper_arm`, `l_forearm`, `r_upper_arm`, `r_forearm`, `l_thigh`, `l_shin`,
   `r_thigh`, `r_shin`. Uses torso/parent-referenced shortest-arc swing so limbs
   never flip 180 deg across turns or walking, and kinematic-tree-localized
   capsule SDF weights so inner arms do not stick to the torso and inner thighs
   do not glue together.
3. **Inverse skinning & denoising**: rejects ToF flying pixels and grazing-angle
   edges, unprojects through distortion-aware Brown-Conrady ray tables, aligns
   normals outward toward each camera, inverse-skins with fixed-point refinement
   and forward-LBS residual gating, prunes low-support ghost/halo voxels, and
   runs one-pass normal-consistent MLS smoothing.
4. **Oriented anisotropic PCA + independent LOD tiers**: fits `cKDTree` local
   3x3 covariance Gaussians (`sx, sy` tangent plane, thin `sz` along normal)
   with view-angle-weighted linear-space RGB fusion and calibrated solid opacity.
   Both tiers are independently refit at their own voxel scale so `standalone`
   remains watertight (not a holey subsample):
   - `high` (`avatar_high.cpg1`): ~35k-65k Gaussians (~9 mm voxel, auto-coarsened
     if above 65k) for Desktop, PCVR, and Vision Pro.
   - `standalone` (`avatar_standalone.cpg1`): ~10k-20k Gaussians (~15 mm voxel,
     auto-coarsened if above 20k) for Quest 3 and Pixel Fold.
   - `avatar_high.ply`: standard INRIA / SuperSplat binary little-endian `.ply`
     (`x,y,z, nx,ny,nz, f_dc_0..2, opacity(logit), scale_0..2(log), rot_0..3(w,x,y,z)`).

#### `CPG1` Binary Format (Little-Endian, 4-Byte Aligned)

- **Header (32 bytes, `<4sHHIIIIII`)**: `magic="CPG1"`, `version=1`, `flags`
  (`bit0=has_normals`, `bit1=has_rig`), `num_gaussians`, `num_bones`, `meta_len`
  (raw UTF-8 JSON length; zero-padded on wire to `(meta_len + 3) & ~3`),
  `record_stride=56`, `reserved0=0`, `reserved1=0`.
- **Meta JSON (`meta_padded` bytes)**: `id`, `name`, `tier`
  (`"high"|"standalone"`), `backend`, `created_at`, `source_take`, `bone_names`,
  `bone_parents`, `rest_joints` (`{str(jid): [x,y,z,conf]}`), `rest_bones`
  (`[{name, parent, origin, end, R (9 row-major floats)}]`), `bounds`
  (`{min, max}`), `metrics`.
- **Records (`num_gaussians * 56` bytes)**:
  - `0..11`: `float32 x, y, z` (canonical Y-up metres)
  - `12..23`: `float32 sx, sy, sz` (linear std-dev in metres, `> 0`, `sz` = normal)
  - `24..39`: `float32 qx, qy, qz, qw` (unit quaternion, local -> canonical)
  - `40..43`: `uint8 r, g, b, opacity` (sRGB `0..255`, linear alpha `0..255`)
  - `44..47`: `uint8 b0, b1, b2, b3` (top-4 LBS bone indices, `b0` dominant)
  - `48..51`: `uint8 w0, w1, w2, w3` (top-4 LBS weights summing to `255`)
  - `52..55`: `int8 nx, ny, nz` (unit normal `* 127`), `uint8 conf` (`0..255`)

#### Relay HTTP & WebSocket API (`--avatars-dir`, default `avatars`)

HTTP (served on the browser port with CORS and path-traversal protection):
- `GET /avatars` -> JSON array of `meta.json` summaries (newest first).
- `GET /avatars/<id>?tier=high|standalone` -> `CPG1` binary (`ETag`/304, `Range`).
- `GET /avatars/<id>/meta` -> `meta.json`.
- `GET /avatars/<id>.ply` -> standard 3DGS `.ply` download (`ETag`/304, `Range`).

WebSocket commands (Browser -> Relay):
```json
{"cmd": "list_avatars"}
{"cmd": "fit_avatar", "take_id": "synth-turnaround-3cam", "name": "my-avatar", "backend": "auto", "max_frames": 72}
{"cmd": "select_avatar", "id": "synth-mannequin"}
{"cmd": "delete_avatar", "id": "avatar-20261219-134000"}
{"cmd": "set_client_tier", "tier": "standalone"}
```

Relay -> Viewers broadcasts `{"type": "avatar_status", "state": "fitting"|"done"|"error", "progress": 0.0..1.0, "message": "...", "take_id": "...", "avatar"?: {...}}` and `{"type": "avatars", "items": [...]}` (also replayed on viewer connect). `select_avatar` latches `relay_state.settings.avatar_id`.

Python API:
```python
from central.avatar_3dgs import AvatarStore, CanonicalAvatar3DGSFitter

store = AvatarStore("avatars")
fitter = CanonicalAvatar3DGSFitter(backend="auto")  # "auto"|"pca"|"torch"|"gsplat"
res = fitter.fit_from_recording("recordings/synth-turnaround-3cam.cpr",
                                name="synth-mannequin", store=store)
```

#### Optional Windows RTX PC / Cloud GPU Refiner (`central/avatar_3dgs_torch.py`)

`TorchAvatar3DGSRefiner` initializes from the canonical PCA Gaussians and
optimizes `pos`, `log_scale`, `quat`, `rgb`, and `logit_opacity` through
differentiable 4-bone forward LBS against undistorted multi-view RGB-D
turnaround frames (L1 + SSIM RGB loss, masked depth L1, silhouette alpha loss,
flatness/scale/opacity regularizers, and periodic prune/split). It supports a
`gsplat` CUDA fast-path (`backend="gsplat"`) and a pure-PyTorch differentiable
tile-based EWA fallback (`backend="torch"`, CUDA/MPS/CPU). `backend="auto"`
picks `gsplat` (or `torch`) **only** when `torch.cuda.is_available()` is True,
and otherwise stays on the fast CPU `pca` backend (`canonical-pca`).

Setup on a Windows RTX PC (Python 3.10+, matching CUDA toolkit):
```powershell
pip install numpy scipy pillow
pip install torch --index-url https://download.pytorch.org/whl/cu124
# Optional CUDA-accelerated rasterizer (requires CUDA + MSVC Build Tools or prebuilt wheel):
pip install gsplat
python -c "from central.avatar_3dgs_torch import probe_torch_backend; print(probe_torch_backend())"
```

> **Verification note:** `TorchAvatar3DGSRefiner` CUDA and `gsplat` execution
> are **untested** on the CPU-only development environment (no GPU,
> `torch`, or `gsplat` installed). Only Python AST compatibility, lazy-import
> guards, pinhole undistortion helpers, and backend routing are verified on
> CPU-only hosts; test and benchmark `backend="gsplat"` / `backend="torch"` on
> your RTX PC before relying on it for live sessions.

### C. Human Motion Diffusion Model (`MotionDiffusionBackend`)

`central/motion_branch.py` records a rolling buffer of fused 3D `COCO-17`
skeletons from `SkeletonFuser` and generates smooth, floor-grounded
counterfactual branches with exact C1 continuity at `t = 0`.

To override the built-in procedural kinematic generator with a local ONNX or
PyTorch MDM:

```python
from central.motion_branch import MotionBranchEngine, OnnxMotionDiffusionBackend
from central.preview_server import PreviewServer

mdm = OnnxMotionDiffusionBackend("models/human_mdm_coco17.onnx", hist_frames=15)
engine = MotionBranchEngine(backend=mdm)
server = PreviewServer(wire="cpv4", motion_branch_engine=engine)
```

### Live WebSocket Commands (`spawn_branch` / `clear_branches`)

Browser -> Relay:
```json
{"cmd": "spawn_branch", "count": 2, "style": "diverge", "horizon_s": 4.0}
{"cmd": "clear_branches"}
```

Relay -> Viewers (`motion_branch`):
```json
{
  "type": "motion_branch",
  "action": "spawn",
  "t0": 1797592972.123,
  "horizon_s": 4.0,
  "fps": 30,
  "branches": [
    {
      "id": "branch-1",
      "style": "diverge_left",
      "fps": 30,
      "horizon_s": 4.0,
      "origin": [0.0, 0.94, 0.0],
      "velocity": [0.0, 0.0, 0.8],
      "heading": 0.0,
      "frames": [
        {"t": 0.0, "root": [0.0, 0.94, 0.0], "yaw": 0.0, "joints": {"0": [0.0, 1.62, 0.06, 0.95]}}
      ]
    }
  ]
}
```
