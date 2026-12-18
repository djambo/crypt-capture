# crypt-capture

Distributed multi-Kinect volumetric capture, live relay, and WebGL2/WebXR studio.

Capture live and recorded volumetric video of a performer with up to **4 Azure
Kinect DK** sensors (one per edge node), stream depth + RGB over Ethernet to
the central relay, and render live + prerecorded takes side by side in the
built-in WebGL2 HDR + WebXR viewer (`web/`).

---

## Architecture

```
[Azure Kinect DK ×N] ── HW-synced via 3.5mm daisy-chain (frame-accurate) ──┐
   │ each USB3 -> its own edge node (Jetson Orin / Nano / x86)             │
[Node ×N]  capture -> background plate / denoise -> RVL depth + RGB/CTEX ──┘
   │  TCP (FRM1 / CCAL / CEXT / CCLR / CIMU / CPOS / CTEX / CSTA + CTL1)
[Central]  central/preview_server.py (modular relay + HTTP + CPR1 recorder)
   │  same HTTP/WS/TLS port: CPV1/2/3 binary clouds + JSON control + /web
[Web app]  web/ zero-build WebGL2 HDR + WebXR studio (live + replay + demo)
```

**Why one sensor per node:** 4 Kinects on a single PC saturate USB3 controllers
(the #1 failure of single-box rigs). One sensor per node sidesteps that *and*
distributes the expensive AI matting across the nodes' GPUs, so each node
streams **only the masked foreground** — far less network data, no central ML
bottleneck.

**Sync vs trigger:** frame sync is *hardware* (daisy-chained sync cables between
the cameras, independent of which node hosts them). The central app only sends a
network *trigger* (arm / record / stop); the hardware sync guarantees frames
with the same `frame_id` are simultaneous.

---

## Key decisions (and why)

- **Representation: TSDF fusion → watertight mesh sequence** (approach "B").
  Real depth sensors give clean metric geometry, so we lean into geometry, not
  Gaussian splatting (which would throw the depth away and re-estimate it via
  per-scene training). Fusion also *dissolves multi-sensor seams* by averaging
  all views into one signed-distance field. Trade-off: variable topology per
  frame → stream as per-frame meshes (not VAT). Upgrade path "C": fit/track a
  human template (SMPL-X) for consistent topology → VAT-able + tiny.
- **Cleanup: per-view AI matting** (Robust Video Matting, or BackgroundMattingV2
  with a background plate since the rig is static) beats sparse skeleton
  clipping for clean hair/finger edges; run it **on the node** to cut bandwidth.
  Note RVM is GPL-3.0 — check licensing for a closed product.
- **Depth transport: RVL** (Microsoft Research's lossless depth codec, designed
  for exactly this — many Kinects over LAN). ~12–14× on masked depth, lossless.
  See `protocol/rvl.py`.
- **Color transport: NVENC** H.264/H.265 on the node (placeholder in the sim).
- **Web delivery: glTF + `meshopt` (NOT Draco)** for animated sequences — Draco
  is static-geometry-only and breaks morph/animation. Vertex color for now;
  texture-as-video later if photoreal is needed.
- **Node hardware:** the Azure Kinect SDK is archived and x86-first; **Body
  Tracking does not run on ARM/Jetson**, and new Jetson OS (Orin/JetPack 5-6)
  fights the old depth-engine binary. Lowest-risk node is an **x86 mini-PC + a
  small NVIDIA GPU**. A **1st-gen Jetson Nano** (JetPack 4 / Ubuntu 18.04) is a
  *proven* combo and a great zero-cost way to validate this spine — too weak for
  fast matting, fine for capture+stream. See `docs/hardware.md`.

---

## Status

| Piece | State |
|---|---|
| RVL depth codec (`protocol/rvl.py`) | Implemented + tested (vectorized NumPy + pure-Python fallback) |
| Wire protocol (`protocol/frame.py`, `protocol/control.py`) | Implemented + tested (Python 3.6-safe for Jetson Nano) |
| Real Kinect node (`node/kinect_node.py`) | Live-validated on Jetson Nano & Orin (30 fps Orin) |
| Simulated node (`node/sim_node.py`) | Synthetic + multi-cam `K4AS` replay (`--k4as`, `--with-floor`, `CTEX`, `IR`, `CPOS`) |
| Central live relay (`central/preview_server.py` + `geometry.py`, `wire_preview.py`, `transport.py`, `calib_session.py`, `skeleton_fusion.py`, `recording.py`) | Modular relay, `CPV1`/`CPV2`/`CPV3` (default `cpv3`), `CPR1` recording with calibration sidecars, HTTP + static serving |
| WebGL2 HDR + WebXR Studio (`web/`) | Built-in zero-build viewer: 5 render modes, seam fusion, GPU particles, WebXR stereo + room align, live + take overlay, offline `K4AS` demo |
| Offline TSDF fusion & glTF/meshopt export | Planned |

## Run live studio (no hardware)

Start the central relay + 3 simulated `K4AS` Azure Kinect cameras (requires
`web/data/calibration.json` and `web/data/walk_nfov_unbinned.k4as.gz`):

```bash
python3 scripts/run_k4as_live.py --ws-port 8795 --wire cpv3 --sensors 3 --fps 15 --skeleton --no-discovery
```

Open `http://localhost:8795/` in a WebGL2 browser (append `?source=demo` for
offline playback without live sensors).

## Run the capture spine (no hardware)

```bash
python3 scripts/run_demo.py --sensors 4 --frames 15
```

Spins up the recorder + 4 simulated nodes on loopback, records a synchronized
take to `takes/demo/`, and verifies depth decodes losslessly.

## Tests

```bash
# Python backend & protocol tests
for t in tests/test_*.py; do python3 -m "${t%.py}"; done

# Browser JS protocol, shader/WebGL2, engine, and UI static tests (Node 22+)
for t in tests_js/test_*.mjs; do node "$t"; done
```

Standalone:
```bash
python3 -m central.recorder --port 9000 --sensors 4 --out takes/t1
python3 -m node.sim_node --port 9000 --sensor 0 --frames 30   # ×4, sensor 0..3
```

Pure stdlib for the spine (Python 3.8+). Real-node and offline-processing
dependencies (pyk4a, torch, open3d, …) are introduced with those modules.

## Roadmap

- **Phase 1** — spine (✅ sim) → swap in real Kinect node.
- **Phase 2** — calibration (marker + ICP) + TSDF fusion → watertight mesh/frame.
- **Phase 3** — web library app: capture trigger, recording browser, playback.
- **Phase 4** — creative FX rendering; SMPL-X template tracking (approach C) for
  fixed-topology / streamable compression.
