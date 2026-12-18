# web/

Zero-build pure WebGL2 HDR + WebXR volumetric studio for `crypt-capture`, served
directly by `central/preview_server.py` on the same HTTP/WebSocket/TLS port.

## Features

- Dual-source studio: offline 3-camera `K4AS` walking-human demo (`/?source=demo`)
  and live `CPV1`/`CPV2`/`CPV3` relay streaming (`/?source=live`, auto-detected
  from `/api/health`).
- Five subject render modes sharing a single WebGL2 HDR (`RGBA16F` + 4x MSAA +
  Bloom + ACES filmic) pipeline: Points, Mesh (with per-view JPEG `CTEX`
  texturing and multi-camera depth-test seam fusion), Gaussian Splats, Imverse-style
  Voxels, and Persistent temporal accumulation.
- GPU transform-feedback particle layer (subject + frozen environment plate),
  studio floor reflections, 1:1 Azure Kinect DK camera rigs on tripods with
  frustums and active-emitter beams, 3D COCO-17 skeletons (fused + per-camera),
  and 2D per-camera Depth/RGB/IR feeds tray.
- Full live relay control: Background plate capture and frozen EnvironmentLayer
  re-registration, Rough/Fine rig alignment (`CPV3` -> `CPV2` -> `CPV3`),
  automatic floor detection, live `CPR1` scene recording and simultaneous
  overlay playback ("step out of your own body"), and WebXR stereo presentation
  with 1-point and 2-point room alignment and controller flashlight.

## Layout

```text
web/
  index.html
  style.css
  data/                       # gitignored offline K4AS demo dataset (optional)
  js/
    app.js                    # application controller & URL/relay/playback wiring
    protocol/
      k4a_data.js             # K4AS v1 decoder, Brown-Conrady LUT, PLY export
      cpv.js                  # CPV1/CPV2/CPV3 frame parser & header peek
      cpr.js                  # CPR1 recording parser & time-indexed player
      relay_client.js         # WebSocket + HTTP client, mailbox, watchdog
    engine/
      engine.js               # CryptEngine (WebGL2 HDR pipeline + WebXR loop)
      math3d.js, palette.js, gl_utils.js, shader_common.js, shaders.js
      particles.js            # GPU transform-feedback particle system
      rig_mesh.js             # 1:1 Azure Kinect DK CAD mesh, tripods, frustums
      floor_detector.js       # RANSAC + SVD live floor plane alignment
      xr.js, xr_align.js      # WebXR stereo session & 1-pt/2-pt room align
      overlays.js             # 3D skeletons, gravity, calibration balls, XR gizmo
      environment.js          # frozen room plate with rigid rig re-registration
      renderers/
        frame_geom.js         # shared unprojection, transforms, grid helpers
        points.js, mesh.js, splats.js, voxels.js, persist.js
        subject_layer.js      # mode dispatcher for live and playback layers
    ui/
      hud.js, drawer.js, feeds.js, transport.js
```

## Running

Start the relay with 3 simulated `K4AS` Azure Kinect cameras (no hardware):

```bash
python3 scripts/run_k4as_live.py --ws-port 8795 --wire cpv3 --sensors 3 --fps 15 --skeleton --no-discovery
```

Then open `http://localhost:8795/` (auto-selects Live when sensors are streaming;
append `?source=demo` for the offline demo).

## URL parameters

- `?source=live|demo` - force initial source (default: auto-detect via `/api/health`)
- `?ws=ws://host:port` - connect to a remote relay instead of same-origin
- `?render=points|mesh|splats|voxels|persist`
- `?color=sensor|hologram|rgb|depth|ir`
- `?beams=both|points|rays|off`
- `?tex=0|1`, `?fusion=1`, `?ir=1`, `?particles=1`, `?skeleton=1`, `?preset=<id>`

## Keyboard shortcuts

- `1`..`5`: Points, Mesh, Splats, Voxels, Persist
- `C`: cycle color mode, `B`: cycle emitter beams, `P`: toggle GPU particles
- `G`: toggle Controls drawer, `F`: toggle 2D camera feeds, `R`: reset camera
- `Space`: play/pause (Demo or active Take), `[` / `]`: step frames
