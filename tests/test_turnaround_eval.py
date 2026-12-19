"""
Fast, deterministic unit and smoke tests for scripts/generate_turnaround.py
and scripts/eval_avatar_3dgs.py.

All file outputs go strictly into tempfile.TemporaryDirectory() so
recordings/, avatars/, web/data/, and ~/kinect_hologram_sim are never
modified.

Run:
    python3 tests/test_turnaround_eval.py
    python3 -m unittest tests.test_turnaround_eval
"""

import ast
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from central import recording
from scripts import eval_avatar_3dgs as ev
from scripts import generate_turnaround as gt


def _make_fake_k4as_frame(w=64, h=64):
    """Build a synthetic decoded K4AS frame with a foreground box and a
    background step (to exercise depth-discontinuity flying pixels)."""
    yy, xx = np.mgrid[10:54, 12:52]
    u = xx.ravel().astype(np.uint16)
    v = yy.ravel().astype(np.uint16)
    n = u.size
    clean = np.where(u < 32, 2000, 2220).astype(np.uint16)
    delta = np.zeros(n, dtype=np.int16)
    delta[::3] = 3
    delta[1::3] = -2
    flags = np.zeros(n, dtype=np.uint8)
    # Mark a few edge pixels as original flying pixels.
    edge = np.flatnonzero(u == 31)[:6]
    flags[edge] = 1
    delta[edge] = 110
    ir16 = np.full(n, 5000, dtype=np.uint16)
    ir16[u == 12] = 600
    rgb = np.full((n, 3), 180, dtype=np.uint8)
    rgb[:, 0] = 200
    return {
        "width": w,
        "height": h,
        "count": n,
        "u": u,
        "v": v,
        "clean_mm": clean,
        "noise_delta_mm": delta,
        "ir16": ir16,
        "rgb": rgb,
        "flags": flags,
    }


def _has_sim_assets():
    mod_p = os.path.join(gt.DEFAULT_SIM_DIR, "tools", "generate_k4a_dataset.py")
    exe_p = os.path.join(gt.DEFAULT_SIM_DIR, "tools", "k4a_raycast")
    if not (os.path.isfile(mod_p) and os.path.isfile(exe_p)):
        return False
    try:
        gt.resolve_glb_path()
        return True
    except FileNotFoundError:
        return False


class TestTurnaroundUnit(unittest.TestCase):

    def test_ast_compat_and_no_em_dash(self):
        for rel in (
            "scripts/generate_turnaround.py",
            "scripts/eval_avatar_3dgs.py",
            "tests/test_turnaround_eval.py",
        ):
            path = os.path.join(REPO_ROOT, rel)
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn("\u2014", src, "Unicode em-dash found in %s" % rel)
            ast.parse(src, filename=rel, feature_version=(3, 9))

        sim_path = os.path.join(REPO_ROOT, "node", "sim_node.py")
        with open(sim_path, "r", encoding="utf-8") as f:
            ast.parse(f.read(), filename="node/sim_node.py",
                      feature_version=(3, 6))

    def test_write_guards(self):
        with self.assertRaises(ValueError):
            gt._assert_not_sim_dir(
                os.path.join(gt.DEFAULT_SIM_DIR, "data", "out.cpr"))

    def test_apply_tof_artifacts_clean_seed_and_dropout(self):
        fc = _make_fake_k4as_frame()
        # Clean (noise_scale=0, dropout_rate=0) preserves clean_mm exactly.
        d0, rgb0, m0, st0 = gt.apply_tof_artifacts(
            fc, 0, 0, noise_scale=0.0, dropout_rate=0.0, seed=42)
        self.assertEqual(st0["dropped_pixels"], 0)
        self.assertEqual(st0["flying_pixels"], 0)
        self.assertTrue(np.array_equal(d0[fc["v"], fc["u"]], fc["clean_mm"]))
        self.assertTrue(np.array_equal(rgb0[fc["v"], fc["u"]], fc["rgb"]))
        self.assertEqual(int(m0.sum()), fc["count"])

        # seed=42, noise_scale=1.0 preserves k4a_raycast noise_delta_mm verbatim.
        d42, _, _, st42 = gt.apply_tof_artifacts(
            fc, 0, 0, noise_scale=1.0, dropout_rate=0.0, seed=42)
        expected = (fc["clean_mm"].astype(np.int32)
                    + fc["noise_delta_mm"].astype(np.int32)).astype(np.uint16)
        self.assertTrue(np.array_equal(d42[fc["v"], fc["u"]], expected))
        self.assertEqual(st42["flying_pixels"], 6)

        # Determinism & seed sensitivity.
        da, _, ma, _ = gt.apply_tof_artifacts(
            fc, 0, 3, noise_scale=1.0, dropout_rate=0.10, seed=7)
        db, _, mb, _ = gt.apply_tof_artifacts(
            fc, 0, 3, noise_scale=1.0, dropout_rate=0.10, seed=7)
        dc, _, _, _ = gt.apply_tof_artifacts(
            fc, 0, 3, noise_scale=1.0, dropout_rate=0.10, seed=19)
        self.assertTrue(np.array_equal(da, db))
        self.assertTrue(np.array_equal(ma, mb))
        self.assertFalse(np.array_equal(da, dc))
        drop_frac = 1.0 - float(ma.sum()) / float(fc["count"])
        self.assertGreater(drop_frac, 0.03)
        self.assertLess(drop_frac, 0.35)

        # Higher noise_scale raises RMS axial error.
        d_lo, _, _, _ = gt.apply_tof_artifacts(
            fc, 0, 1, noise_scale=0.5, dropout_rate=0.0, seed=11)
        d_hi, _, _, _ = gt.apply_tof_artifacts(
            fc, 0, 1, noise_scale=2.5, dropout_rate=0.0, seed=11)
        rms_lo = float(np.sqrt(np.mean(
            (d_lo[fc["v"], fc["u"]].astype(float) - fc["clean_mm"]) ** 2)))
        rms_hi = float(np.sqrt(np.mean(
            (d_hi[fc["v"], fc["u"]].astype(float) - fc["clean_mm"]) ** 2)))
        self.assertGreater(rms_hi, rms_lo * 1.5)

    def test_textured_albedo_asymmetry(self):
        pts = np.array([
            [0.0, 1.15, 0.08],    # torso front
            [0.0, 1.15, -0.08],   # torso back (spine stripe)
            [0.08, 1.15, -0.08],  # torso back (cobalt)
            [0.25, 1.43, 0.0],    # left upper arm
            [-0.25, 1.43, 0.0],   # right upper arm
            [0.08, 0.70, 0.05],   # left leg
            [-0.08, 0.70, 0.05],  # right leg
            [0.0, 1.65, 0.08],    # head front
            [0.0, 1.65, -0.08],   # head back
        ], dtype=np.float32)
        mat = np.zeros(len(pts), dtype=np.uint8)
        reg = np.array([0, 0, 0, 3, 9, 5, 6, 1, 1], dtype=np.int32)

        alb_m = gt.compute_vertex_albedo(pts, mat, reg, "mannequin")
        self.assertTrue(np.allclose(alb_m[0], gt.MANNEQUIN_ALBEDO_SHELL))

        alb_t = gt.compute_vertex_albedo(pts, mat, reg, "textured")
        # Front vs back, left vs right must be strongly distinct.
        self.assertGreater(np.linalg.norm(alb_t[0] - alb_t[2]), 0.5)
        self.assertGreater(np.linalg.norm(alb_t[3] - alb_t[4]), 0.5)
        self.assertGreater(np.linalg.norm(alb_t[5] - alb_t[6]), 0.4)
        self.assertGreater(np.linalg.norm(alb_t[7] - alb_t[8]), 0.5)

    def test_pinhole_camera_conventions(self):
        cam = gt.make_pinhole_camera(
            "k0_rear", 145.0, 2.30, 1.20, target_y=0.90, width=160, height=192)
        r = np.asarray(cam["R_c2w"])
        t = np.asarray(cam["t_c2w"])
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=6)
        self.assertTrue(np.allclose(r.T @ r, np.eye(3), atol=1e-6))
        v = np.asarray(cam["view_mat_gl"])
        origin_cam = v @ np.append(t, 1.0)
        self.assertTrue(np.allclose(origin_cam[:3], 0.0, atol=1e-6))
        tgt = np.array([0.0, 0.90, 0.0, 1.0])
        tgt_cam = v @ tgt
        dist = float(np.linalg.norm(tgt[:3] - t))
        self.assertTrue(np.allclose(tgt_cam[:3], [0.0, 0.0, -dist], atol=1e-6))

    def test_cpv4_cpr2_and_cpsk1_roundtrip_long_timestamps(self):
        fc = _make_fake_k4as_frame(64, 64)
        d, rgb, _, _ = gt.apply_tof_artifacts(
            fc, 0, 0, noise_scale=0.0, dropout_rate=0.0)
        calibs = {
            "0": {
                "type": "sensor_calib", "sensor": 0,
                "depth": {"w": 64, "h": 64, "fx": 50.0, "fy": 50.0,
                          "cx": 32.0, "cy": 32.0, "dist": [0.0] * 8},
                "color": None, "extrinsic": None,
                "rig": {"R": [1, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0]},
            }
        }
        rig_poses = {
            "type": "rig_poses", "tier": "fine", "ref": 0,
            "sensors": {"0": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                              "t": [0, 0, 0], "rms": 0.0, "pairs": 0}},
        }
        # Timestamps span 4.5 s (> TakeRecorder's 2.0 s wall-clock drift guard).
        ts_list = [0.0, 1.5, 3.0, 4.5]
        frames = []
        skels = []
        for fi, t_s in enumerate(ts_list):
            p = gt.encode_cpv4_frame(
                0, fi, d, rgb, gravity_view=(0.0, -1.0, 0.0), jpeg_quality=92)
            self.assertEqual(p[:4], b"CPV4")
            frames.append((t_s, p))
            skels.append((t_s, {"0": [0.0, 1.6, 0.0, 1.0],
                                "5": [0.15, 1.4, 0.0, 1.0]}))

        with tempfile.TemporaryDirectory(prefix="crypt_test_ta_") as tmp:
            meta, cpr_p, _json_p, skel_p = gt.write_cpr2_take(
                tmp, "unit-turn", "Unit Turn", frames, calibs, rig_poses,
                skel_samples=skels, fps=1.0)
            self.assertEqual(meta["format"], "CPR2")
            self.assertTrue(meta["has_skeleton"])
            self.assertEqual(meta["skeleton_frames"], 4)
            self.assertAlmostEqual(meta["duration"], 4.5, places=2)

            with open(skel_p, "r", encoding="utf-8") as f:
                sk_doc = json.load(f)
            self.assertEqual(sk_doc["format"], "CPSK1")
            self.assertNotIn("id", sk_doc)
            self.assertEqual(len(sk_doc["frames"]), 4)

            listed = recording.list_recordings(tmp)
            self.assertEqual([r["id"] for r in listed], ["unit-turn"])

            decoded = list(recording.iter_take_frames(cpr_p))
            self.assertEqual(len(decoded), 4)
            for got, want_t in zip(decoded, ts_list):
                self.assertAlmostEqual(got["t"], want_t, places=4)
                self.assertTrue(np.array_equal(got["depth_u16"], d))
                self.assertIsNotNone(got["skeleton_joints"])
                self.assertLess(abs(got["skeleton_dt"]), 1e-3)
                # Edge-bled JPEG keeps valid-pixel color accurate.
                m = d > 0
                err = np.abs(got["rgb_u8"][m].astype(float)
                             - rgb[m].astype(float)).mean()
                self.assertLess(err, 6.0)


class TestEvalMetricsUnit(unittest.TestCase):

    def test_3d_metrics_and_occlusion_recall(self):
        # Two separated halves: front (z=+0.15) visible to K0, back (z=-0.15) hidden.
        xs = np.linspace(-0.2, 0.2, 10)
        ys = np.linspace(0.0, 1.0, 20)
        xx, yy = np.meshgrid(xs, ys)
        front = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.15)])
        back = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, -0.15)])
        full = np.vstack([front, back]).astype(np.float32)

        m_k0 = ev.compute_3d_metrics(front, full, front)
        self.assertAlmostEqual(m_k0["completeness_25mm_pct"], 50.0, places=3)
        self.assertAlmostEqual(m_k0["occluded_recall_25mm_pct"], 0.0, places=3)
        self.assertAlmostEqual(m_k0["occluded_gt_frac"], 0.5, places=3)

        m_full = ev.compute_3d_metrics(full, full, front)
        self.assertAlmostEqual(m_full["completeness_15mm_pct"], 100.0, places=3)
        self.assertAlmostEqual(m_full["occluded_recall_25mm_pct"], 100.0, places=3)
        self.assertAlmostEqual(m_full["chamfer_mm"], 0.0, places=5)

        # Shift by exactly 20 mm along +Z: fails @15mm, passes @25mm.
        shifted = full + np.array([0.0, 0.0, 0.020], dtype=np.float32)
        m_sh = ev.compute_3d_metrics(shifted, full, front)
        self.assertAlmostEqual(m_sh["completeness_15mm_pct"], 0.0, places=3)
        self.assertAlmostEqual(m_sh["completeness_25mm_pct"], 100.0, places=3)
        self.assertAlmostEqual(m_sh["chamfer_mm"], 20.0, places=2)

        # Hybrid merge keeps front once and adds back.
        hyb = ev.merge_hybrid_cloud(front, full, dedup_radius_m=0.010)
        self.assertEqual(len(hyb), len(full))

        # Empty prediction stays safe.
        m_empty = ev.compute_3d_metrics(np.zeros((0, 3)), full, front)
        self.assertEqual(m_empty["completeness_25mm_pct"], 0.0)
        self.assertTrue(math.isinf(m_empty["chamfer_mm"]))

    def test_point_cloud_render_and_hybrid_composite(self):
        cam = gt.make_pinhole_camera(
            "front", 0.0, 2.0, 0.9, target_y=0.9, width=32, height=32)
        # Two points along the optical axis: closer red, farther blue, plus one behind.
        xyz = np.array([
            [0.0, 0.9, -0.2],  # z_cam = 2.2 (far, blue)
            [0.0, 0.9, 0.2],   # z_cam = 1.8 (near, red)
            [0.0, 0.9, 3.0],   # behind camera
        ], dtype=np.float32)
        rgb = np.array([[0, 0, 255], [255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        prgb, pa, pd = ev.render_point_cloud_view(xyz, rgb, cam, splat_radius_px=0)
        self.assertEqual(int((pa > 0.5).sum()), 1)
        vy, ux = np.nonzero(pa > 0.5)
        self.assertEqual(prgb[vy[0], ux[0]].tolist(), [255, 0, 0])
        self.assertAlmostEqual(float(pd[vy[0], ux[0]]), 1.8, places=3)

        # Hybrid composite: 3 pixels (front within bias, rear occluded, gap).
        raw_rgb = np.array([[[220, 10, 10], [220, 10, 10], [0, 0, 0]]], dtype=np.uint8)
        raw_a = np.array([[1.0, 1.0, 0.0]], dtype=np.float32)
        raw_d = np.array([[2.00, 2.30, 0.0]], dtype=np.float32)
        av_rgb = np.array([[[10, 40, 220], [10, 40, 220], [10, 200, 80]]], dtype=np.uint8)
        av_a = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        av_d = np.array([[1.99, 2.10, 2.05]], dtype=np.float32)
        hrgb, ha, hd = ev.composite_hybrid_view(
            raw_rgb, raw_a, raw_d, av_rgb, av_a, av_d, depth_bias_m=0.018)
        # Pixel 0: raw 2.00 <= 1.99 + 0.018 => raw wins.
        self.assertEqual(hrgb[0, 0].tolist(), [220, 10, 10])
        self.assertAlmostEqual(float(hd[0, 0]), 2.00, places=3)
        # Pixel 1: avatar 2.10 + 0.018 < raw 2.30 => avatar back occludes raw front shell.
        self.assertEqual(hrgb[0, 1].tolist(), [10, 40, 220])
        self.assertAlmostEqual(float(hd[0, 1]), 2.10, places=3)
        # Pixel 2: raw missing => avatar fills.
        self.assertEqual(hrgb[0, 2].tolist(), [10, 200, 80])
        self.assertAlmostEqual(float(ha[0, 2]), 1.0, places=3)

    def test_2d_metrics_and_comparison_png(self):
        gt_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        gt_mask = np.zeros((16, 16), dtype=bool)
        gt_mask[4:12, 4:12] = True
        gt_rgb[gt_mask] = (120, 160, 200)
        gt_d = np.where(gt_mask, 2.0, 0.0).astype(np.float32)

        m_eq = ev.compute_2d_metrics(
            gt_rgb, gt_mask.astype(np.float32), gt_d, gt_rgb, gt_mask, gt_d)
        self.assertAlmostEqual(m_eq["silhouette_iou"], 1.0)
        self.assertAlmostEqual(m_eq["surface_iou_30mm"], 1.0)
        self.assertAlmostEqual(m_eq["psnr_masked_db"], 60.0)
        self.assertAlmostEqual(m_eq["depth_mae_mm"], 0.0)

        # Same silhouette, wrong depth (inside-out front shell 200 mm behind).
        wrong_d = np.where(gt_mask, 2.2, 0.0).astype(np.float32)
        m_wd = ev.compute_2d_metrics(
            gt_rgb, gt_mask.astype(np.float32), wrong_d, gt_rgb, gt_mask, gt_d)
        self.assertAlmostEqual(m_wd["silhouette_iou"], 1.0)
        self.assertAlmostEqual(m_wd["surface_iou_30mm"], 0.0)
        self.assertAlmostEqual(m_wd["depth_mae_mm"], 200.0, places=2)

        with tempfile.TemporaryDirectory(prefix="crypt_test_png_") as tmp:
            out_p = os.path.join(tmp, "cmp.png")
            panels = {
                ("front", "GT"): (gt_rgb, "ref"),
                ("front", "Raw 1-cam (K0)"): (gt_rgb, "IoU 1.00"),
            }
            ev.save_comparison_png(
                out_p, "Test", "Sub", "walk_00", panels,
                (("GT", "GT"), ("Raw 1-cam (K0)", "K0")),
                (("front", "Front", "az=0"),),
                {"Raw 1-cam (K0)": {"all_heldout": {
                    "completeness_25mm_pct": 50.0,
                    "occluded_recall_25mm_pct": 0.0,
                    "chamfer_mm": 60.0,
                }}},
                panel_w=64, panel_h=76,
            )
            with Image.open(out_p) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 200)


@unittest.skipUnless(_has_sim_assets(), "kinect_hologram_sim or Xbot.glb absent")
class TestTurnaroundSmoke(unittest.TestCase):

    def test_generate_small_turnaround_and_gt(self):
        pycache = os.path.join(gt.DEFAULT_SIM_DIR, "tools", "__pycache__")
        had_pycache = os.path.exists(pycache)
        with tempfile.TemporaryDirectory(prefix="crypt_test_gen_") as tmp:
            gt_dir = os.path.join(tmp, "gt")
            ws_path = os.path.join(tmp, "walk_skeletons.json")
            res = gt.generate_turnaround(
                out_dir=tmp,
                take_id="smoke-3cam",
                also_1cam_id="smoke-1cam",
                cameras=3,
                n_frames=2,
                fps=6.0,
                noise_scale=1.0,
                dropout_rate=0.03,
                color_pattern="mannequin",
                seed=42,
                gt_out=gt_dir,
                gt_poses=("walk_00",),
                gt_width=80,
                gt_height=96,
                walk_skeletons_out=ws_path,
            )
            m3 = res["takes"]["smoke-3cam"]["meta"]
            m1 = res["takes"]["smoke-1cam"]["meta"]
            self.assertEqual(m3["frames"], 6)
            self.assertEqual(m1["frames"], 2)
            self.assertEqual(m3["sensors"], [0, 1, 2])
            self.assertEqual(m1["sensors"], [0])
            self.assertLess(
                m1["synthetic_meta"]["tof_stats"]["in_pixels"],
                m3["synthetic_meta"]["tof_stats"]["in_pixels"],
            )
            self.assertEqual(len(recording.list_recordings(tmp)), 2)

            # Verify GT manifest and files.
            man = res["gt"]
            self.assertGreater(man["canonical_surface_points"], 20000)
            self.assertEqual(len(man["poses"]), 1)
            self.assertEqual(man["poses"][0]["kind"], "walk")
            self.assertTrue(os.path.isfile(
                os.path.join(gt_dir, "poses", "walk_00", "views", "k0_rear_rgb.png")))

            # Verify walk_skeletons.json matches web/data/calibration.json if present.
            with open(ws_path, "r", encoding="utf-8") as f:
                ws = json.load(f)
            self.assertEqual(ws["frame_count"], 32)
            self.assertEqual(len(ws["frames"]), 32)
            cal_p = os.path.join(REPO_ROOT, "web", "data", "calibration.json")
            if os.path.isfile(cal_p):
                with open(cal_p, "r", encoding="utf-8") as f:
                    cal = json.load(f)
                head_cal = np.asarray(cal["skeleton"]["frames"][0][4])
                head_ws = np.asarray(ws["frames"][0]["0"][:3])
                self.assertLess(float(np.linalg.norm(head_cal - head_ws)), 1e-4)

            # Verify textured 1-cam 1-frame path runs cleanly.
            res_t = gt.generate_turnaround(
                out_dir=tmp,
                take_id="smoke-tex",
                cameras=1,
                n_frames=1,
                fps=6.0,
                color_pattern="textured",
                seed=99,
            )
            self.assertEqual(res_t["takes"]["smoke-tex"]["meta"]["frames"], 1)

            # Verify eval_avatar_3dgs leakage guard rejects turnaround poses.
            leak_dir = os.path.join(tmp, "gt_leak")
            os.makedirs(leak_dir)
            with open(os.path.join(leak_dir, "manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump({
                    "views": [],
                    "poses": [{"name": "turn_00", "kind": "turnaround"}],
                }, f)
            with self.assertRaises(ValueError):
                ev.evaluate(
                    res["takes"]["smoke-3cam"]["cpr"],
                    res["takes"]["smoke-1cam"]["cpr"],
                    leak_dir,
                )

            # End-to-end eval smoke test on the tiny 2-frame temp takes.
            rep_p = os.path.join(tmp, "report.json")
            png_p = os.path.join(tmp, "cmp.png")
            av_dir = os.path.join(tmp, "avatars")
            demo_dir = os.path.join(tmp, "demo")
            rep = ev.evaluate(
                take_3cam=res["takes"]["smoke-3cam"]["cpr"],
                take_1cam=res["takes"]["smoke-1cam"]["cpr"],
                gt_dir=gt_dir,
                report_out=rep_p,
                png_out=png_p,
                backend="pca",
                vis_pose="walk_00",
                install_avatar_id="smoke-av",
                avatars_dir=av_dir,
                install_demo_dir=demo_dir,
            )
            self.assertTrue(os.path.isfile(rep_p))
            self.assertTrue(os.path.isfile(png_p))
            self.assertTrue(os.path.isfile(
                os.path.join(av_dir, "smoke-av", "avatar_high.cpg1")))
            self.assertTrue(os.path.isfile(
                os.path.join(av_dir, "smoke-av", "avatar_standalone.cpg1")))
            self.assertTrue(os.path.isfile(
                os.path.join(av_dir, "smoke-av", "avatar_high.ply")))
            self.assertTrue(os.path.isfile(
                os.path.join(demo_dir, "demo_avatar_high.cpg1")))
            self.assertTrue(os.path.isfile(
                os.path.join(demo_dir, "demo_avatar_standalone.cpg1")))
            for mname in ev.METHOD_ORDER:
                self.assertIn(mname, rep["summary"])

        if not had_pycache:
            self.assertFalse(
                os.path.exists(pycache),
                "generate_turnaround must not write __pycache__ into sim dir")


if __name__ == "__main__":
    unittest.main(verbosity=2)
