# Rig extrinsic calibration — the marker-ball ("wand") procedure

Goal: solve, for every sensor `i`, the rigid transform `T_i = [R|t]` that maps
its points into **one shared metric world frame**, so N inward-facing Kinects
render as one registered scene. This is the M5 milestone's first half (the
seam-dissolving TSDF fusion builds on top of it).

## Two tiers of alignment (design decision)

Alignment serves two different needs, with different accuracy/effort budgets:

1. **Tier 1 — rough, zero props, seconds** (good enough to start scene editing
   in the web app; ~5–10 cm / a few degrees). Composed from what the pipeline
   already measures, per camera:
   - **IMU gravity** → roll + pitch (already streams; the viewer levels today);
   - **floor-plane detection** → height (already built, `FloorDetector`);
   - **the operator's body as the landmark** → yaw + XY: each camera sees the
     person; match the foreground **centroid track** across cameras (stand
     centre, raise an arm / walk a small "L" so the track isn't a point). No
     props, fully automatic — the "walk in and it lines up" experience.
2. **Tier 2 — fine, the marker-ball wand pass, ~mm** (recording / VR /
   fusion-ready). The rest of this doc. Optional later stack-ons for the last
   millimetre: pair-wise **ICP refinement on overlapping static geometry**
   (floor/walls adjacent cameras share) and a **joint bundle solve** — they
   *refine* the wand result, never replace it.

**Why the body can't be Tier 2:** the body is non-rigid and each camera sees a
*different side* of it — there is no observable "same physical point" across
opposing views, so body-based alignment caps out around centimetres no matter
how good the detector is. Centroids are for rough; a view-invariant landmark
(a sphere's centre) is what reaches millimetres.

## Accuracy: sphere (depth) vs ChArUco (color) vs IR — the honest math

- **Sphere/depth:** ToF noise ~1–2 mm random + a few mm systematic per camera.
  A cap fit over hundreds of points averages the random part to ~0.3 mm; the
  rigid solve over a 30 s volume-filling trajectory averages further, and
  rotation error ≈ residual ÷ trajectory extent (~3 mm / 1.5 m ≈ 0.1°).
  **Expected end-to-end: ~2–5 mm** (synthetic floor <1 mm; real ToF bias sets
  the ceiling).
- **ChArUco/color:** subpixel corners are sharper *laterally* (~0.3 mm at 2 m
  at 4K), but (a) pose-from-a-flat-board is weakly conditioned along Z/tilt
  (~5–15 mm per shot at 2 m for a 40 cm board), (b) an inward-facing circle
  forces **pair chaining** (a board faces ≤2 cameras) → errors compound to
  **~1–2 cm cross-rig** without a bundle solve, and (c) — decisive — it
  minimises error in *color-image space* while the thing that must register is
  the *depth clouds*: per-camera depth↔color systematic offsets can leave the
  rendered clouds ~1 cm apart with no knob to fix. **Calibrate in the modality
  you render.**
- **IR:** not a competing method — the depth cam doubles as an IR camera, and a
  **retroreflective ball** glows in active IR, making detection trivial. It's a
  *segmentation upgrade* to the same sphere math if background-subtraction
  detection ever proves flaky. Same accuracy after detection.

**Verdict:** the sphere wins for this rig — per-pair accuracy on par or better,
no chaining, all cameras solved simultaneously against the same trajectory, and
matched modality (residuals measured in exactly the space we render).

## Why a ball, not ICP or a board

- **ICP is out** (user-confirmed intuition): the sensors stand on a circle
  looking inward, so two cameras see mostly *different sides* of the subject —
  there is almost no shared surface to converge on, and ICP needs a good
  initial transform anyway. (It remains useful later as a *fine refinement*
  between adjacent, already-roughly-registered views.)
- **Flat boards (checker/ArUco) are awkward**: a board faces at most ~2 cameras
  at once, so a 4-camera circle needs board repositioning + transform chaining
  (0→1→2→3), accumulating error, plus OpenCV and the color intrinsics path.
- **A sphere looks the same from everywhere.** Every camera sees its facing
  cap, but the fitted *center* is the same physical point for all of them.
  Wave the ball through the volume and every camera records the same 3D
  trajectory in its own frame — dense 3D↔3D correspondences, solved in closed
  form (Kabsch/Umeyama), no initial guess, no chaining, all cameras at once —
  and it reuses the existing depth/foreground pipeline end to end.

## The rough (Tier-1) procedure — operator's view

Zero props, ~10 s, good to ~5–10 cm. The landmark is **your own body's
foreground centroid**, so what matters is that every camera sees the same
person tracing a path with real spatial extent:

1. All nodes streaming. **Capture background** on every sensor with the scene
   empty. (The IMU orientation toggle is NOT needed — each node already sent
   its gravity vector at connect, and the solve uses that for roll/pitch.)
2. **ONE person** walks in — you must be the only foreground on every camera.
3. Press **Rough Align** (or `send_command calibrate-rough`), then for the
   ~10 s window:
   - **walk a slow "L"** — roughly 2 m in one direction, turn, 2 m
     perpendicular — through the **middle** of the capture volume. Two legs in
     different directions are what pin down yaw + XY; a straight line or
     standing still leaves the solve degenerate.
   - **raise an arm** for part of it (vertical variation helps the height
     match), and move at a normal walking pace or slower.
   - stay **fully visible to every camera** the whole time — if you leave one
     camera's view its track has holes and it may come back "unsolved."
4. Watch the status line: the per-camera sample counters should all climb at
   roughly the same rate. On "done" the clouds snap to within ~5–10 cm —
   enough for scene editing; run the wand pass (below) before recording.
5. Not right? Press **Reset** (clears the calibration, cancels a running pass,
   back to raw camera frames) and go again.

Accuracy honesty: the centroid each camera sees is biased toward that camera
by ~half your body depth, which is exactly why this tier stops at centimetres
and why the solver only takes yaw/XY from it (roll/pitch come from the IMU).

## Per-sensor floor leveling (`calibrate_floor`, "floor" tier)

One rigid correction can only flatten ONE plane — with several uncalibrated
(or IMU-rough-aligned) cameras each cloud carries its **own** floor tilt, so
"make every cloud sit flush on the floor" is inherently a per-sensor fix. The
relay's `calibrate_floor` session (~3 s) fits each camera's floor plane in its
own raw cloud (`fit_floor`: lower-bounded height histogram, RANSAC, and
orthogonal least-squares refinement) and composes a per-sensor correction
(floor normal onto +Y about the floor centroid, shifted to `y = 0` via
`solve_floor_level`) onto the current rig transforms, starting uncalibrated
cameras from their 90-degree roll. Yaw/XY stay whatever the rough solve set.

Operator's view: keep the floor in view on every camera (background subtraction
OFF, because the plate removes the floor), then click **Detect Floor** in the
viewer (on an uncalibrated or rough multi-camera rig it sends `calibrate_floor`
and levels directly to `y = 0`) or click **Pick Floor** to click a visible
floor patch in each 2D feed (sends `seeds` and skips IMU tilt gating, updating
only the picked cameras). You can also run `send_command calibrate-floor`.
Sub-mm plane-fit rms on the sim; on real ToF expect a few mm.

Scope honesty: this levels **roll/pitch/height** per camera; it cannot
recover yaw/XY (a floor is rotation/translation-invariant in its own plane) —
that's what the centroid track (rough) and the wand (fine) are for. And do
NOT run it on top of a fine wand calibration: the wand already registers the
clouds to ~mm (floors coplanar by construction), and independent per-sensor
re-leveling would inject its own fit error into that registration — the
viewer's Detect Floor therefore goes straight to the local grid snap on
fine-calibrated rigs.

## The calibration ball (what to build)

A plain **rigid matte sphere on a stick**. Specifics that matter, learned from
the detection math:

- **Size: ~15–20 cm diameter** (the panel default is 5 cm *radius* = 10 cm; go
  bigger). A bigger cap gives more surface points AND a better-conditioned
  centre fit (`fit_sphere` variance ≈ ToF noise ÷ √N and the arc pins the centre
  harder), and it segments out of the foreground more reliably. Too big is just
  unwieldy; 15–20 cm is the sweet spot for a subject at 1.5–3 m.
- **Matte, light-coloured** (white/grey PLA is ideal). **NOT black** — ToF/IR is
  absorbed, so a black ball reads as a *hole*, not a sphere. **NOT glossy** —
  specular highlights corrupt the depth of the facing cap.
- **Measure the printed radius with calipers and enter it exactly** in the
  viewer's *ball radius* field. `fit_sphere` assumes a KNOWN radius; a wrong
  radius biases each camera's centre differently (the bias depends on how much
  cap it sees), which shows up as extra residual. The live LOCK sphere is drawn
  at the entered radius, so if it doesn't hug the real ball on screen, your
  number is off.
- **Held out on a thin stick, away from the body.** Segmentation separates the
  ball from you by spatial clustering; a thin dowel rarely bridges the gap, but
  a fat/short handle can fuse ball+hand into one blob that fails the fit.

3D-printing a hollow ~18 cm sphere in light PLA on a ~30 cm dowel is exactly
right.

## The fine (Tier-2) wand procedure — operator's view (STOP & GO, default)

The fine pass is now **stop-and-go**: move the ball to a spot, **hold it still**,
it captures that position, move to the next. This is the default because it is
*more accurate* on this rig, not just easier — see "Why stop-and-go" below.

1. All nodes streaming. **Capture Background** on every sensor with the scene
   empty — **required** (the viewer refuses Fine Align without it): the ball is
   segmented out of the *background-subtracted foreground*, so the room/floor
   must be gone, leaving only you + the ball to cluster.
2. Walk in holding the **calibration ball** (see above) out on its stick. Press
   **Fine Align**. The relay finds the ball as the best *spherical cluster* per
   frame (`segment_ball`), so **your body in frame is fine**.
3. **Move the ball to a position and HOLD it still.** When a camera's detection
   settles (its speed over the ~0.8 s window drops under ~1.5 cm/s — a velocity
   gate, so a slow transition between spots does NOT count as a hold) its **LOCK
   sphere turns green**;
   when ≥2 cameras are settled at the same instant the relay **captures** that
   position (one averaged sample per still camera) and the status line's capture
   count ticks up. A camera whose sample is committed turns **GOLD** (`★in` on
   the status line) — and the capture stays **open for late joins**
   (`late_join_window`, default 2.5 s): a slower camera that settles after the
   commit appends its sample to the SAME capture (correct because the held ball
   is at one physical spot regardless of when each camera sampled it). **Keep
   holding until every camera that can see the ball is gold**, THEN move to a
   new spot (≥ ~8 cm away) and hold again. Green alone is NOT confirmation —
   before late joins existed, an inward 120° ring systematically starved the
   slowest-settling camera (the quorum-2 commit fired before it settled, every
   hold, so its solve edges never accumulated and it came back "kept at prior
   align" despite all markers showing green).
4. **Cover the whole volume** — ~12+ spots, spread near/far, high/low, and
   across every camera's view; on an inward ring hold the ball out to the side
   or overhead so your body doesn't hide it from the camera behind you. It
   **auto-finishes** once the target number of
   captures is reached (or the time cap); each camera must contribute to enough
   shared holds (`min_pairs`, default 6) or it comes back unsolved.
5. On "done" it reports per-sensor RMS residual — **millimetres = good**. A bad
   pass is undone with the viewer's **Reset** button (`clear_rig_calib`), which
   also cancels a running collection.

**Why stop-and-go (and not continuous waving).** Without hardware frame-sync —
and especially on a slow node (an old Nano at ~10–15 fps) — the cameras grab the
ball at *different instants*. While the ball MOVES, each camera therefore sees it
at a different physical position, so the paired 3D points don't correspond: the
error is `speed × time-skew`, tens of millimetres, present in *every* pair, and
no amount of averaging or RANSAC removes a bias that is in all of them. Holding
the ball **still** eliminates it outright — a stationary ball is at the same
place no matter when each camera sampled it — and averaging the still window also
beats down ToF noise. (`central/calibration.StationaryBallSampler`; unit-tested:
two cameras sampled at different instants recover the pose to 0.02°/0.4 mm.)

**Continuous mode** (the old wave-continuously behaviour, `BallTracker`) remains
available for **hardware-synced** rigs via `{cmd:"calibrate_fine",
mode:"continuous"}` (or `send_command … --mode continuous`), where it's faster.
The viewer's button uses `mode:"stationary"`.

**Detection (`segment_ball`, `central/calibration.py`).** The old path fit a
sphere to the *whole* per-sensor cloud, so it only worked when the ball was the
only foreground — impossible on an inward-facing rig where your body is always
visible to some camera (the point-count gate then dropped every such frame, and
nothing told the operator). Now the cloud is voxel-clustered (one cell per
radius, 26-neighbour connected components) and `fit_sphere` runs only on the
compact, ball-sized clusters; the one whose fit best matches the known radius
wins. Each candidate cluster must pass three gates: **extent** ~[0.5·r, 2.6·r]
(reject specks and merged blobs), a **sphericity** gate (the two largest PCA
eigenvalues must be comparable — `√(λ2/λ1) ≥ 0.5` — which rejects *elongated*
body parts: legs, arms, torso strips, the reported "the lock jumped onto my
leg" false positives), and the **sphere-fit rms** (`< 12 mm`). Capturing the
background first keeps this cheap and unambiguous — only you and the ball to
score. A **bigger ball helps discrimination**: forcing the known (larger)
radius onto a smaller-curvature body bump (fist, knee) blows the fit rms, so
the ball stands out.

**Robust solve (`solve_rigid_ransac`).** No detector is perfect — a frame where
one camera locks the real ball while another briefly locks a leg produces a
garbage correspondence, and a plain least-squares Kabsch is destroyed by even a
handful of them (this is why a fine pass could snap to *completely wrong* poses,
worse than the rough one). `solve_rig` now solves each sensor with **RANSAC**:
minimal 3-point rigid fits, scored by how many pairs register within 3 cm, keep
the largest consensus set, refit on it. It shrugs off ~20–30 % outliers and
recovers the pose to millimetres (unit-tested). Sensors with no clean consensus
are reported unsolved rather than shipped wrong.

**Leveled world (continuity with rough).** The fine solve registers everything
into the reference sensor's frame; it is now post-rotated by the **reference
sensor's IMU leveling** (`gravities` → `level_rotation`), so the fine world comes
out gravity-aligned like the rough tier's — a fine pass *refines* the rough
frame instead of snapping to a differently-tilted one. Detect Floor then
perfects the level.

**Live feedback wire (relay → viewer).** During a fine pass the relay stashes
each sensor's latest detected centre (transformed into the same frame as its
wire cloud) and includes it in the ~1 Hz `calib_status` `collecting` message as
`balls: { "<sid>": { c:[x,y,z], rms, n } }` (pruned ~1.5 s after a sensor's last
detection). The viewer draws the LOCK spheres from it (`CalibBallMarker`) and
formats the per-sensor lock indicator into the status line.

## The math (implemented + unit-tested)

`central/calibration.py` (NumPy-only; `python3 -m tests.test_calibration`):

- `fit_sphere(points, radius)` — Gauss-Newton center fit with **known radius**.
  The visible cap's centroid alone is biased toward each camera by ~r/2
  (measured in the test: 30 mm bias for a 10 cm ball vs 0.3 mm fitted), which
  would poison the solve with per-camera offsets — that's why we fit.
- `segment_ball(points, radius)` — pull the ball out of a body-in-frame cloud:
  voxel connected-components → per-cluster `fit_sphere`, gated on extent +
  **sphericity** (PCA `√(λ2/λ1)`) + fit rms; best radius match wins.
- `pair_tracks(a, b, max_dt)` — nearest-timestamp correspondence pairing.
  Hardware sync (3.5 mm cables) makes this exact; free-running works if the
  ball moves slowly (0.5 m/s × 16 ms skew = 8 mm, folded into the residual).
- `solve_rigid(A, B)` — Kabsch/Umeyama closed-form `R, t` + RMS.
- `solve_rigid_ransac(A, B, threshold)` — outlier-robust wrapper (3-point
  consensus + refit); the fine solve uses this so a few ball/leg mis-locks
  can't corrupt the pose.
- `solve_rig(tracks, ref, gravities)` — everything per sensor into the reference
  frame (RANSAC per sensor; optional ref-IMU leveling so the world stays
  gravity-aligned). Synthetic end-to-end (3 sensors on a circle, noisy caps,
  dropped frames, clock skew): rotation <0.01°, translation <1 mm; with 20 %
  outlier mis-locks it still recovers to 0.02°/0.3 mm.

## Wiring (BUILT 2026-07-02 — how it actually works)

1. ✅ **`scripts/calibrate_rig.py`** (central): connects to the relay WebSocket
   like `scripts/preview_client.py`, collects per-sensor `CPV1` frames for
   `--seconds 30`, runs `fit_sphere` per frame (`--ball-radius`, default
   0.05 m), `solve_rig`, prints residuals, writes `rig_calib.json`
   (per-sensor R 3×3 row-major, t metres, rms, pairs; + `tier`/`ref`/
   `ball_radius`). Frames implausible for the ball are gated (count bounds +
   sphere-fit rms; `--min-points/--max-points/--max-fit-rms`); the frame-level
   collection lives in `central/calibration.BallTracker` (shared with the
   relay sessions below). Correspondence time = client arrival time (hardware
   sync + a slowly-waved ball keep the pairing error in the residual).
2. ✅ **Relay applies the calib** (`central/preview_server.py --rig-calib`,
   default `rig_calib.json`, absent file = exact no-op): after unprojection
   (view space), each sensor's points get `P_world = R_i·P + t_i` (and its
   gravity vector is rotated with them). One canonical world frame **on the
   wire** — the viewer needs no change to see registered clouds, and
   recording/fusion inherit the same frame (live == recorded, per the north
   star). The file is **mtime-watched** (re-running the script re-registers
   live) and re-readable via a `reload_rig_calib` command.
3. ✅ **Camera poses to the viewer** (gizmos): the relay sends a
   `{"type":"rig_poses"}` JSON text message on client connect and on every
   calib (re)load/clear, listing per-sensor `[R|t]` + rms/pairs; the viewer
   places each sensor's `CameraGizmo` at its true pose (empty = back to the
   origin). Spec: `docs/preview_protocol.md` §downstream.
4. ✅ **Viewer-driven runs + Tier-1 rough**: the viewer's `Fine Align (wand)` /
   `Rough Align` buttons send `calibrate_fine {seconds, ball_radius}` /
   `calibrate_rough {seconds}`; the RELAY collects (off the raw pre-transform
   clouds, so re-runs are correct), broadcasts `calib_status` progress ~1 Hz,
   solves, writes `rig_calib.json` and applies it. Rough =
   `central/calibration.solve_rough`: per-sensor IMU leveling
   (`level_rotation`) + a yaw-only Kabsch (`solve_yaw_translation`) on the
   body-centroid tracks — yaw-only because the centroid is biased toward each
   camera (~half the body depth) and a full 3D solve would turn that bias into
   a bogus tilt; roll/pitch come from the IMU instead. The rough world frame
   is the reference sensor's LEVELED frame (floor flat by construction).
5. ✅ **Ball segmentation + live LOCK feedback (2026-07-03)**: `segment_ball`
   (largest spherical cluster) replaced the whole-cloud fit, so the operator's
   body can be in frame; the relay streams the detected centre per sensor in
   `calib_status.balls` and the viewer draws a LOCK sphere + per-sensor lock
   indicator. Fine Align now requires background subtraction (viewer-enforced).
6. Later polish: per-pair ICP fine refinement on overlapping static
   environment; joint (bundle) solve over all pairs instead of star-to-ref;
   **retroreflective ball in IR** (stream the Kinect active-IR amplitude image
   and threshold the glowing marker) as a more robust segmentation upgrade if
   background-subtraction clustering ever proves flaky on real ToF — same
   `fit_sphere`/`solve_rig` math after detection.

**Headless verification** (no hardware): `node/sim_node.py --ball 0.05 --pose
"yaw_deg,x,y,z"` ray-renders a shared wall-clock-driven sphere from a known
pose. Two posed sim nodes + the relay: `calibrate_rig.py` recovered a
50°/1.2 m ground-truth pose to **0.16° / 3 mm**; the on-the-wire clouds then
register (paired ball centers coincide); the viewer flow (buttons → status →
gizmo poses) verified in headless Chromium. Unit tests:
`python3 -m tests.test_rig` (trackers/gates, rough solve, JSON round-trip,
apply step) alongside the original `tests/test_calibration.py` math tests.

## Related future work (noted here so the design accounts for it)

**Hand positions as particle attractors (Phase 3):** does NOT need the Kinect
Body Tracking SDK (x86-only, not on Jetson). Modern open-source 2D pose/hands
(MediaPipe Pose/Hands, RTMPose, MoveNet) runs realtime on the Orin against the
node's color image, which is already pixel-aligned with depth → keypoint (u,v)
→ depth lookup → true 3D hand positions, shipped as a tiny per-frame metadata
message and fed to the viewer's particle fields as attractors. Rig calibration
makes those hand positions valid in the shared world frame automatically.

## Status

- ✅ Math core + headless tests (`central/calibration.py`,
  `tests/test_calibration.py`).
- ✅ Viewer: per-sensor tinted gizmos + per-sensor IMU down sticks (crypt).
- ✅ **Wiring steps 1–4 (2026-07-02)**: `scripts/calibrate_rig.py`, relay
  `--rig-calib` apply + mtime watch, `rig_poses`/`calib_status` JSON to the
  viewer, viewer-driven `calibrate_fine`/`calibrate_rough` sessions, Tier-1
  rough solve (`solve_rough`), sim-node ball/pose test mode, `tests/test_rig.py`.
  Viewer side (crypt) wired the same day: live Align buttons + ball-radius
  input + posed gizmos. Verified headless end-to-end (see above).
- ⏳ Remaining: the real-hardware wand pass (2 Jetsons; set the true ball
  radius); then TSDF fusion on the registered frames (step 5 polish as needed).
