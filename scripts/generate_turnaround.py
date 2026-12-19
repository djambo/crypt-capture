#!/usr/bin/env python3
"""Generate a realistic synthetic 360-degree Azure Kinect DK turnaround take.

Reuses the exact articulated Mixamo Xbot rig, factory 14-parameter
Brown-Conrady 3-camera calibration, and multi-threaded C++ BVH raycaster
(``k4a_raycast``) from ``~/kinect_hologram_sim/tools/`` strictly read-only
(no bytecode or temporary files are ever written into that directory).

Outputs:
  - A valid ``CPR2`` recording (``<out_dir>/<take_id>.cpr``) containing
    ``CPV4`` frames (RVL depth + edge-bled cropped JPEG color + view-frame
    gravity), sidecar ``<take_id>.json`` (``calibrations``, ``rig_poses``,
    ``has_skeleton``), and companion ``<take_id>.skel.json``.
  - Optional ``--gt-out <dir>`` with dense, unoccluded, exterior-only 360-deg
    ground-truth surface point clouds (``xyz``, ``normals``, ``rgb``),
    held-out walking/novel-pose clean pinhole RGB/depth/mask views (including
    ``k0_rear``, directly opposite K0), and matching noisy/clean K0..K2
    Azure Kinect observations for ``scripts/eval_avatar_3dgs.py``.
  - Optional ``--walk-skeletons-out <path>`` exporting exact per-frame (0..31)
    COCO-17 Y-up world-frame joints aligned to ``walk_nfov_unbinned.k4as.gz``
    and ``web/data/calibration.json``.

Example:
    python3 scripts/generate_turnaround.py \\
        --cameras 3 --frames 48 --take-id synth-turnaround-3cam \\
        --out-dir recordings --walk-skeletons-out web/data/walk_skeletons.json
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from central import geometry, recording, wire_preview
from node import sim_node
from protocol import rvl

DEFAULT_SIM_DIR = (
    os.environ.get("CRYPT_SIM_DIR")
    or os.path.expanduser("~/kinect_hologram_sim")
)
FALLBACK_GLB_PATHS = (
    os.path.join(REPO_ROOT, "models", "Xbot.glb"),
    os.path.join(DEFAULT_SIM_DIR, "data", "Xbot.glb"),
)

# Exact base linear albedos from k4a_raycast.cpp (shell=0, joint=1).
MANNEQUIN_ALBEDO_SHELL = np.array([0.84, 0.82, 0.78], dtype=np.float32)
MANNEQUIN_ALBEDO_JOINT = np.array([0.24, 0.28, 0.33], dtype=np.float32)

# Exact Mixamo -> COCO-17 mapping. Joint 0 uses mixamorig:Head to match
# node/sim_node.py and tests/test_sim_k4as.py (calibration.json HEAD).
COCO17_BODY_NODES = (
    (0, "mixamorig:Head"),
    (5, "mixamorig:LeftArm"),
    (6, "mixamorig:RightArm"),
    (7, "mixamorig:LeftForeArm"),
    (8, "mixamorig:RightForeArm"),
    (9, "mixamorig:LeftHand"),
    (10, "mixamorig:RightHand"),
    (11, "mixamorig:LeftUpLeg"),
    (12, "mixamorig:RightUpLeg"),
    (13, "mixamorig:LeftLeg"),
    (14, "mixamorig:RightLeg"),
    (15, "mixamorig:LeftFoot"),
    (16, "mixamorig:RightFoot"),
)

# Ear offsets in mixamorig:Head local space (centimetres; Armature scale=0.01).
# Centered symmetrically on HEAD origin so 0.5*(J3+J4) == J0 (zero tilt shift
# relative to sim_node.py's 0, 5..16 stream).
_LEFT_EAR_LOCAL_CM = np.array([7.8, 0.0, 0.0, 1.0], dtype=np.float64)
_RIGHT_EAR_LOCAL_CM = np.array([-7.8, 0.0, 0.0, 1.0], dtype=np.float64)

# Default held-out poses (strictly disjoint from the A-pose turnaround).
DEFAULT_GT_POSES = (
    "walk_00",
    "walk_08",
    "walk_16",
    "walk_24",
    "idle_00",
    "walk_04_yaw90",
)

# Default held-out novel pinhole camera views around the subject (Y-up meters).
# K0 sits at azimuth -35 deg, so k0_rear at +145 deg faces K0's direct blind spot.
DEFAULT_GT_VIEWS = (
    {"name": "front", "azimuth_deg": 0.0, "radius_m": 2.30, "height_m": 1.12, "target_y": 0.90},
    {"name": "back", "azimuth_deg": 180.0, "radius_m": 2.30, "height_m": 1.12, "target_y": 0.90},
    {"name": "k0_rear", "azimuth_deg": 145.0, "radius_m": 2.30, "height_m": 1.20, "target_y": 0.90},
    {"name": "side_left", "azimuth_deg": 90.0, "radius_m": 2.30, "height_m": 1.12, "target_y": 0.90},
    {"name": "side_right", "azimuth_deg": -90.0, "radius_m": 2.30, "height_m": 1.12, "target_y": 0.90},
    {"name": "elevated", "azimuth_deg": 135.0, "radius_m": 2.15, "height_m": 2.10, "target_y": 0.88},
)

# Clean multi-threaded C++17 pinhole BVH raycaster for --gt-out only.
# Uses the exact same 3-point studio lighting and key-light self-shadow formula
# as k4a_raycast.cpp, with zero ToF noise, zero grazing-angle dropout, zero
# PV0 parallax offset, and per-vertex linear albedo interpolation.
_CLEAN_GT_RAYCAST_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

struct Vec3 {
  float x, y, z;
  Vec3() : x(0), y(0), z(0) {}
  Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};
static inline float dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Vec3 normalize(const Vec3& a) {
  float l = std::sqrt(dot(a, a));
  return l > 1e-12f ? a * (1.0f / l) : Vec3(0, 1, 0);
}
static inline Vec3 vmin(const Vec3& a, const Vec3& b) {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
static inline Vec3 vmax(const Vec3& a, const Vec3& b) {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct Tri {
  Vec3 v0, e1, e2, n0, n1, n2, c0, c1, c2;
};
struct Node {
  Vec3 bmin, bmax;
  uint32_t left_first, count;
};
struct BVH {
  std::vector<Tri> tris;
  std::vector<Node> nodes;
  std::vector<Vec3> cents;

  void build(const float* pos, const float* nrm, const float* alb,
             const uint32_t* idx, uint32_t ntris) {
    tris.resize(ntris);
    cents.resize(ntris);
    for (uint32_t i = 0; i < ntris; ++i) {
      uint32_t i0 = idx[3*i], i1 = idx[3*i+1], i2 = idx[3*i+2];
      Vec3 p0(pos[3*i0], pos[3*i0+1], pos[3*i0+2]);
      Vec3 p1(pos[3*i1], pos[3*i1+1], pos[3*i1+2]);
      Vec3 p2(pos[3*i2], pos[3*i2+1], pos[3*i2+2]);
      tris[i].v0 = p0; tris[i].e1 = p1 - p0; tris[i].e2 = p2 - p0;
      tris[i].n0 = Vec3(nrm[3*i0], nrm[3*i0+1], nrm[3*i0+2]);
      tris[i].n1 = Vec3(nrm[3*i1], nrm[3*i1+1], nrm[3*i1+2]);
      tris[i].n2 = Vec3(nrm[3*i2], nrm[3*i2+1], nrm[3*i2+2]);
      tris[i].c0 = Vec3(alb[3*i0], alb[3*i0+1], alb[3*i0+2]);
      tris[i].c1 = Vec3(alb[3*i1], alb[3*i1+1], alb[3*i1+2]);
      tris[i].c2 = Vec3(alb[3*i2], alb[3*i2+1], alb[3*i2+2]);
      cents[i] = (p0 + p1 + p2) * (1.0f / 3.0f);
    }
    nodes.clear();
    nodes.reserve(ntris * 2);
    nodes.push_back({});
    build_rec(0, 0, ntris);
  }

  void build_rec(uint32_t ni, uint32_t first, uint32_t count) {
    Vec3 bmin(1e30f,1e30f,1e30f), bmax(-1e30f,-1e30f,-1e30f);
    Vec3 cmin(1e30f,1e30f,1e30f), cmax(-1e30f,-1e30f,-1e30f);
    for (uint32_t i = first; i < first + count; ++i) {
      const Tri& t = tris[i];
      Vec3 p1 = t.v0 + t.e1, p2 = t.v0 + t.e2;
      bmin = vmin(bmin, vmin(t.v0, vmin(p1, p2)));
      bmax = vmax(bmax, vmax(t.v0, vmax(p1, p2)));
      cmin = vmin(cmin, cents[i]);
      cmax = vmax(cmax, cents[i]);
    }
    nodes[ni].bmin = bmin; nodes[ni].bmax = bmax;
    if (count <= 6) { nodes[ni].left_first = first; nodes[ni].count = count; return; }
    Vec3 ext = cmax - cmin;
    int axis = 0;
    if (ext.y > ext.x) axis = 1;
    if (ext.z > (axis == 0 ? ext.x : ext.y)) axis = 2;
    float ea = axis == 0 ? ext.x : (axis == 1 ? ext.y : ext.z);
    if (ea < 1e-6f) { nodes[ni].left_first = first; nodes[ni].count = count; return; }
    float c0 = axis == 0 ? cmin.x : (axis == 1 ? cmin.y : cmin.z);
    float split = c0 + 0.5f * ea;
    uint32_t i = first, j = first + count - 1;
    while (i <= j) {
      float cv = axis == 0 ? cents[i].x : (axis == 1 ? cents[i].y : cents[i].z);
      if (cv < split) ++i;
      else { std::swap(tris[i], tris[j]); std::swap(cents[i], cents[j]); if (j == 0) break; --j; }
    }
    uint32_t mid = (i == first || i == first + count) ? (first + count / 2) : i;
    uint32_t li = (uint32_t)nodes.size();
    nodes.push_back({}); nodes.push_back({});
    nodes[ni].left_first = li; nodes[ni].count = 0;
    build_rec(li, first, mid - first);
    build_rec(li + 1, mid, first + count - mid);
  }

  static inline float hit_aabb(const Vec3& mn, const Vec3& mx, const Vec3& o,
                               const Vec3& invd, float tmax) {
    float tx1 = (mn.x - o.x) * invd.x, tx2 = (mx.x - o.x) * invd.x;
    float tmin = std::min(tx1, tx2), tm = std::max(tx1, tx2);
    float ty1 = (mn.y - o.y) * invd.y, ty2 = (mx.y - o.y) * invd.y;
    tmin = std::max(tmin, std::min(ty1, ty2)); tm = std::min(tm, std::max(ty1, ty2));
    float tz1 = (mn.z - o.z) * invd.z, tz2 = (mx.z - o.z) * invd.z;
    tmin = std::max(tmin, std::min(tz1, tz2)); tm = std::min(tm, std::max(tz1, tz2));
    return (tm >= std::max(tmin, 0.0f) && tmin < tmax) ? tmin : 1e30f;
  }

  struct Hit { float t = 1e30f, u = 0, v = 0; int tri = -1; };

  bool intersect(const Vec3& orig, const Vec3& dir, float tmin, float tmax,
                 Hit& best, bool any_hit) const {
    Vec3 invd(std::abs(dir.x) > 1e-12f ? 1.0f / dir.x : 1e12f,
              std::abs(dir.y) > 1e-12f ? 1.0f / dir.y : 1e12f,
              std::abs(dir.z) > 1e-12f ? 1.0f / dir.z : 1e12f);
    if (hit_aabb(nodes[0].bmin, nodes[0].bmax, orig, invd, tmax) >= 1e29f) return false;
    uint32_t stack[64]; int sp = 0; uint32_t cur = 0;
    best.t = tmax; best.tri = -1;
    while (true) {
      const Node& n = nodes[cur];
      if (n.count > 0) {
        for (uint32_t i = n.left_first; i < n.left_first + n.count; ++i) {
          const Tri& tr = tris[i];
          Vec3 pvec = cross(dir, tr.e2);
          float det = dot(tr.e1, pvec);
          if (std::abs(det) < 1e-10f) continue;
          float inv = 1.0f / det;
          Vec3 tvec = orig - tr.v0;
          float u = dot(tvec, pvec) * inv;
          if (u < 0.0f || u > 1.0f) continue;
          Vec3 qvec = cross(tvec, tr.e1);
          float v = dot(dir, qvec) * inv;
          if (v < 0.0f || u + v > 1.0f) continue;
          float t = dot(tr.e2, qvec) * inv;
          if (t > tmin && t < best.t) {
            best.t = t; best.u = u; best.v = v; best.tri = (int)i;
            if (any_hit) return true;
          }
        }
        if (sp == 0) break;
        cur = stack[--sp];
      } else {
        uint32_t c0 = n.left_first, c1 = c0 + 1;
        float d0 = hit_aabb(nodes[c0].bmin, nodes[c0].bmax, orig, invd, best.t);
        float d1 = hit_aabb(nodes[c1].bmin, nodes[c1].bmax, orig, invd, best.t);
        if (d0 > d1) { std::swap(d0, d1); std::swap(c0, c1); }
        if (d0 >= 1e29f) { if (sp == 0) break; cur = stack[--sp]; }
        else { cur = c0; if (d1 < 1e29f && sp < 63) stack[sp++] = c1; }
      }
    }
    return best.tri >= 0;
  }
};

struct Cam {
  uint32_t w, h;
  float fx, fy, cx, cy;
  float R[9];
  Vec3 t;
};

int main(int argc, char** argv) {
  if (argc < 3) return 1;
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return 1;
  uint32_t n_poses = 0, n_cams = 0, n_verts = 0, n_tris = 0;
  in.read((char*)&n_poses, 4);
  in.read((char*)&n_cams, 4);
  in.read((char*)&n_verts, 4);
  in.read((char*)&n_tris, 4);
  std::vector<Cam> cams(n_cams);
  size_t total_px_per_pose = 0;
  std::vector<size_t> cam_off(n_cams);
  for (uint32_t ci = 0; ci < n_cams; ++ci) {
    Cam& c = cams[ci];
    in.read((char*)&c.w, 4); in.read((char*)&c.h, 4);
    in.read((char*)&c.fx, 4); in.read((char*)&c.fy, 4);
    in.read((char*)&c.cx, 4); in.read((char*)&c.cy, 4);
    in.read((char*)c.R, 36);
    in.read((char*)&c.t, 12);
    cam_off[ci] = total_px_per_pose;
    total_px_per_pose += (size_t)c.w * c.h;
  }
  std::vector<uint32_t> idx((size_t)n_tris * 3);
  std::vector<float> alb((size_t)n_verts * 3);
  in.read((char*)idx.data(), idx.size() * 4);
  in.read((char*)alb.data(), alb.size() * 4);
  size_t sv = (size_t)n_verts * 3;
  std::vector<float> all_pos((size_t)n_poses * sv);
  std::vector<float> all_nrm((size_t)n_poses * sv);
  in.read((char*)all_pos.data(), all_pos.size() * 4);
  in.read((char*)all_nrm.data(), all_nrm.size() * 4);
  in.close();

  const Vec3 L_key = normalize(Vec3(0.55f, 0.72f, 0.68f));
  const Vec3 L_fill = normalize(Vec3(-0.75f, 0.35f, 0.30f));
  const Vec3 L_rim = normalize(Vec3(-0.15f, 0.60f, -0.78f));

  size_t total_px = (size_t)n_poses * total_px_per_pose;
  std::vector<float> out_depth(total_px, 0.0f);
  std::vector<float> out_nrm(total_px * 3, 0.0f);
  std::vector<uint8_t> out_rgb(total_px * 3, 0);

  std::vector<BVH> bvhs(n_poses);
  uint32_t nthreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  {
    std::vector<std::thread> pool;
    for (uint32_t tid = 0; tid < nthreads; ++tid) {
      pool.emplace_back([&, tid]() {
        for (uint32_t pi = tid; pi < n_poses; pi += nthreads) {
          bvhs[pi].build(all_pos.data() + (size_t)pi * sv,
                         all_nrm.data() + (size_t)pi * sv,
                         alb.data(), idx.data(), n_tris);
        }
      });
    }
    for (auto& th : pool) th.join();
  }

  auto to_srgb = [](float c) -> uint8_t {
    c = std::clamp(c, 0.0f, 1.0f);
    return (uint8_t)std::clamp(std::lround(std::pow(c, 1.0f / 2.2f) * 255.0f), 0L, 255L);
  };

  uint32_t njobs = n_poses * n_cams;
  {
    std::vector<std::thread> pool;
    for (uint32_t tid = 0; tid < nthreads; ++tid) {
      pool.emplace_back([&, tid]() {
        for (uint32_t job = tid; job < njobs; job += nthreads) {
          uint32_t pi = job / n_cams;
          uint32_t ci = job % n_cams;
          const BVH& bvh = bvhs[pi];
          const Cam& c = cams[ci];
          size_t base = (size_t)pi * total_px_per_pose + cam_off[ci];
          for (uint32_t v = 0; v < c.h; ++v) {
            float yy = ((float)v - c.cy) / c.fy;
            for (uint32_t u = 0; u < c.w; ++u) {
              float xx = ((float)u - c.cx) / c.fx;
              Vec3 dir(c.R[0]*xx + c.R[1]*yy + c.R[2],
                       c.R[3]*xx + c.R[4]*yy + c.R[5],
                       c.R[6]*xx + c.R[7]*yy + c.R[8]);
              BVH::Hit hit;
              if (!bvh.intersect(c.t, dir, 0.1f, 10.0f, hit, false)) continue;
              const Tri& tr = bvh.tris[hit.tri];
              float bw = 1.0f - hit.u - hit.v;
              Vec3 n = normalize(tr.n0 * bw + tr.n1 * hit.u + tr.n2 * hit.v);
              Vec3 du = normalize(dir);
              if (dot(n, du) > 0.0f) n = n * -1.0f;
              Vec3 col = tr.c0 * bw + tr.c1 * hit.u + tr.c2 * hit.v;
              Vec3 pw = c.t + dir * hit.t;
              float nk = std::max(0.0f, dot(n, L_key));
              float nf = std::max(0.0f, dot(n, L_fill));
              float nr = std::max(0.0f, dot(n, L_rim));
              float hemi = 0.5f + 0.5f * n.y;
              BVH::Hit sh;
              bool in_sh = bvh.intersect(pw + n * 0.0025f, L_key, 0.003f, 2.0f, sh, true);
              float kv = in_sh ? 0.28f : 1.0f;
              float lr = col.x * (0.20f + 0.14f*hemi + 0.78f*nk*kv + 0.26f*nf + 0.30f*nr);
              float lg = col.y * (0.21f + 0.15f*hemi + 0.75f*nk*kv + 0.30f*nf + 0.34f*nr);
              float lb = col.z * (0.24f + 0.17f*hemi + 0.70f*nk*kv + 0.36f*nf + 0.40f*nr);
              size_t o = base + (size_t)v * c.w + u;
              out_depth[o] = hit.t;
              out_nrm[3*o + 0] = n.x;
              out_nrm[3*o + 1] = n.y;
              out_nrm[3*o + 2] = n.z;
              out_rgb[3*o + 0] = to_srgb(lr);
              out_rgb[3*o + 1] = to_srgb(lg);
              out_rgb[3*o + 2] = to_srgb(lb);
            }
          }
        }
      });
    }
    for (auto& th : pool) th.join();
  }

  std::ofstream out(argv[2], std::ios::binary);
  out.write((const char*)out_depth.data(), out_depth.size() * 4);
  out.write((const char*)out_nrm.data(), out_nrm.size() * 4);
  out.write((const char*)out_rgb.data(), out_rgb.size());
  return 0;
}
"""


def _assert_not_sim_dir(path, sim_dir=DEFAULT_SIM_DIR):
    """Guard against writing into the read-only simulator repo."""
    ap = os.path.realpath(os.path.abspath(path))
    if sim_dir:
        sp = os.path.realpath(os.path.abspath(sim_dir))
        if ap == sp or ap.startswith(sp + os.sep):
            raise ValueError("Refusing to write into read-only sim dir: %s" % path)


def load_sim_module(sim_dir=DEFAULT_SIM_DIR):
    """Import ``generate_k4a_dataset.py`` without emitting ``__pycache__``."""
    mod_path = os.path.join(sim_dir, "tools", "generate_k4a_dataset.py")
    if not os.path.isfile(mod_path):
        raise FileNotFoundError("Simulator module not found: %s" % mod_path)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            "_kinect_hologram_sim_gkd", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def resolve_glb_path(glb_path=None, sim_mod=None):
    """Locate the Mixamo ``Xbot.glb`` mesh used by ``walk_nfov_unbinned``."""
    candidates = []
    if glb_path:
        candidates.append(glb_path)
    env_glb = os.environ.get("CRYPT_XBOT_GLB")
    if env_glb:
        candidates.append(env_glb)
    candidates.extend(FALLBACK_GLB_PATHS)
    if sim_mod is not None and hasattr(sim_mod, "DEFAULT_GLB"):
        candidates.append(sim_mod.DEFAULT_GLB)
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Could not locate Xbot.glb (tried: %s)" % ", ".join(candidates))


def resolve_raycast_binary(sim_dir=DEFAULT_SIM_DIR, tmp_dir=None):
    """Return the precompiled ``k4a_raycast`` binary (or compile into tmp)."""
    exe = os.path.join(sim_dir, "tools", "k4a_raycast")
    if os.path.isfile(exe) and os.access(exe, os.X_OK):
        return exe
    cpp = os.path.join(sim_dir, "tools", "k4a_raycast.cpp")
    if not os.path.isfile(cpp):
        raise FileNotFoundError("k4a_raycast binary/source not found in %s" % sim_dir)
    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()
    out_exe = os.path.join(tmp_dir, "k4a_raycast_tmp")
    _assert_not_sim_dir(out_exe, sim_dir)
    subprocess.check_call(["g++", "-O3", "-std=c++17", "-pthread", cpp, "-o", out_exe])
    return out_exe


def _get_clean_gt_raycaster():
    """Compile the clean pinhole GT BVH raycaster into a cached /tmp binary."""
    digest = hashlib.sha256(_CLEAN_GT_RAYCAST_CPP.encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(tempfile.gettempdir(), "crypt_gt_raycast")
    _assert_not_sim_dir(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    exe = os.path.join(cache_dir, "gt_raycast_%s" % digest)
    if os.path.isfile(exe) and os.access(exe, os.X_OK):
        return exe
    cpp = os.path.join(cache_dir, "gt_raycast_%s_%d.cpp" % (digest, os.getpid()))
    tmp_exe = "%s.%d.tmp" % (exe, os.getpid())
    try:
        with open(cpp, "w", encoding="utf-8") as f:
            f.write(_CLEAN_GT_RAYCAST_CPP)
        subprocess.check_call(
            ["g++", "-O3", "-std=c++17", "-pthread", cpp, "-o", tmp_exe])
        os.replace(tmp_exe, exe)
    finally:
        for p in (cpp, tmp_exe):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    return exe


def _quat_axis_angle(axis, angle_deg):
    """Return (x, y, z, w) unit quaternion for rotation around ``axis``."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    half = 0.5 * math.radians(float(angle_deg))
    s = math.sin(half)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(half)],
                    dtype=np.float64)


def _quat_mul(q1, q2):
    """Hamilton product of two (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _quat_euler_xyz(rx_deg=0.0, ry_deg=0.0, rz_deg=0.0):
    """Compose intrinsic R_y * R_x * R_z (order: yaw, pitch, roll)."""
    q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if ry_deg:
        q = _quat_mul(q, _quat_axis_angle((0.0, 1.0, 0.0), ry_deg))
    if rx_deg:
        q = _quat_mul(q, _quat_axis_angle((1.0, 0.0, 0.0), rx_deg))
    if rz_deg:
        q = _quat_mul(q, _quat_axis_angle((0.0, 0.0, 1.0), rz_deg))
    return q


def _classify_joint_region(joint_name):
    """Map a Mixamo bone name to a coarse anatomical region id (0..8)."""
    nm = joint_name or ""
    if "Head" in nm or "Eye" in nm or "Neck" in nm:
        return 1  # head/neck
    if "LeftFoot" in nm or "LeftToe" in nm:
        return 7  # left foot
    if "RightFoot" in nm or "RightToe" in nm:
        return 8  # right foot
    if "LeftUpLeg" in nm or "LeftLeg" in nm:
        return 5  # left leg
    if "RightUpLeg" in nm or "RightLeg" in nm:
        return 6  # right leg
    if "LeftForeArm" in nm or "LeftHand" in nm:
        return 2  # left forearm/hand
    if "LeftArm" in nm:
        return 3  # left upper arm
    if "RightForeArm" in nm or "RightHand" in nm:
        return 4  # right forearm/hand
    if "RightArm" in nm:
        return 9  # right upper arm
    return 0  # torso/hips/spine/clavicle


def compute_vertex_albedo(rest_vp, vert_mat, vert_region, color_pattern="mannequin"):
    """Compute per-vertex linear RGB albedo in [0, 1].

    ``mannequin`` matches ``k4a_raycast.cpp`` (warm ceramic-ivory shell and
    slate-graphite joints). ``textured`` paints a strongly asymmetric
    front/back/left/right clothing palette with crisp stripes and markers so
    any flip, mirror, or limb-twist error immediately lowers PSNR and stands
    out visually.
    """
    n = len(rest_vp)
    is_joint = vert_mat == 1
    if color_pattern == "mannequin":
        out = np.empty((n, 3), dtype=np.float32)
        out[~is_joint] = MANNEQUIN_ALBEDO_SHELL
        out[is_joint] = MANNEQUIN_ALBEDO_JOINT
        return out
    if color_pattern != "textured":
        raise ValueError("Unknown color_pattern: %r" % (color_pattern,))

    x = rest_vp[:, 0]
    y = rest_vp[:, 1]
    z = rest_vp[:, 2]
    out = np.empty((n, 3), dtype=np.float32)

    # Torso (0): crimson front + cream chest band + left gold badge;
    # cobalt back + crisp white vertical spine stripe.
    front = z >= -0.005
    out[:] = np.array([0.15, 0.34, 0.80], dtype=np.float32)
    m_torso = vert_region == 0
    out[m_torso & front] = (0.76, 0.19, 0.17)
    out[m_torso & front & (y >= 1.24) & (y <= 1.30)] = (0.90, 0.86, 0.76)
    out[m_torso & front & (x >= 0.04) & (x <= 0.10)
        & (y >= 1.32) & (y <= 1.38)] = (0.92, 0.72, 0.14)
    out[m_torso & (~front)] = (0.14, 0.33, 0.80)
    out[m_torso & (~front) & (np.abs(x) <= 0.028)] = (0.86, 0.90, 0.94)
    # Belt band for vertical alignment readability.
    out[m_torso & (y >= 0.99) & (y <= 1.03)] = (0.18, 0.18, 0.20)

    # Head/neck (1): warm ivory face, dark espresso back, asymmetric temples.
    m_head = vert_region == 1
    out[m_head & (z >= 0.0)] = (0.85, 0.74, 0.63)
    out[m_head & (z < 0.0)] = (0.19, 0.14, 0.13)
    out[m_head & (y >= 1.63) & (y <= 1.69) & (x > 0.055)] = (0.18, 0.75, 0.78)
    out[m_head & (y >= 1.63) & (y <= 1.69) & (x < -0.055)] = (0.90, 0.56, 0.15)

    # Left arm (subject +X): emerald upper arm, bright mint forearm,
    # slightly darker dorsal side to catch axial twist errors.
    m_lu = vert_region == 3
    m_lf = vert_region == 2
    out[m_lu] = (0.14, 0.68, 0.32)
    out[m_lu & (z < -0.05)] = (0.08, 0.42, 0.22)
    out[m_lf] = (0.36, 0.84, 0.56)
    out[m_lf & (z < -0.05)] = (0.18, 0.54, 0.38)

    # Right arm (subject -X): amber-gold upper arm, burnt-orange forearm.
    m_ru = vert_region == 9
    m_rf = vert_region == 4
    out[m_ru] = (0.88, 0.62, 0.12)
    out[m_ru & (z < -0.05)] = (0.58, 0.36, 0.08)
    out[m_rf] = (0.84, 0.36, 0.12)
    out[m_rf & (z < -0.05)] = (0.54, 0.20, 0.08)

    # Left leg (subject +X): teal-cyan with bright front shin stripe.
    m_ll = vert_region == 5
    out[m_ll] = (0.12, 0.58, 0.66)
    out[m_ll & (z < -0.01)] = (0.08, 0.34, 0.44)
    out[m_ll & (y >= 0.48) & (y <= 0.55)] = (0.78, 0.90, 0.90)

    # Right leg (subject -X): violet-plum with warm knee band.
    m_rl = vert_region == 6
    out[m_rl] = (0.56, 0.22, 0.74)
    out[m_rl & (z < -0.01)] = (0.34, 0.12, 0.48)
    out[m_rl & (y >= 0.48) & (y <= 0.55)] = (0.90, 0.78, 0.92)

    # Feet (7 left, 8 right) with bright toe caps.
    m_lfoot = vert_region == 7
    m_rfoot = vert_region == 8
    out[m_lfoot] = (0.10, 0.36, 0.38)
    out[m_lfoot & (z > 0.06)] = (0.52, 0.86, 0.82)
    out[m_rfoot] = (0.34, 0.14, 0.40)
    out[m_rfoot & (z > 0.06)] = (0.88, 0.58, 0.78)

    # Darken anodized joint surfaces while keeping subtle regional tint.
    if is_joint.any():
        out[is_joint] = (0.45 * out[is_joint]
                         + 0.55 * MANNEQUIN_ALBEDO_JOINT[None, :])
    return np.clip(out, 0.02, 0.98).astype(np.float32)


class XbotRig:
    """Linear-blend-skinned Mixamo Xbot rig sharing ``generate_k4a_dataset``'s
    exact glTF loading, skinning, and joint definitions."""

    def __init__(self, glb_path, sim_mod):
        self.sim_mod = sim_mod
        self.glb_path = glb_path
        gltf, blob = sim_mod.load_glb(glb_path)
        skin = gltf["skins"][0]
        self.ibm = sim_mod.read_acc(
            gltf, blob, skin["inverseBindMatrices"]).astype(np.float64)
        self.skin_joints = list(skin["joints"])
        mat_names = [m.get("name", "") for m in gltf.get("materials", [])]

        pos_l, nrm_l, j_l, w_l, idx_l, tm_l, vm_l = [], [], [], [], [], [], []
        v_off = 0
        for node in gltf["nodes"]:
            if "mesh" not in node:
                continue
            mesh = gltf["meshes"][node["mesh"]]
            for pr in mesh["primitives"]:
                p = sim_mod.read_acc(
                    gltf, blob, pr["attributes"]["POSITION"]).astype(np.float32)
                n = sim_mod.read_acc(
                    gltf, blob, pr["attributes"]["NORMAL"]).astype(np.float32)
                ji = sim_mod.read_acc(
                    gltf, blob, pr["attributes"]["JOINTS_0"]).astype(np.int32)
                wt = sim_mod.read_acc(
                    gltf, blob, pr["attributes"]["WEIGHTS_0"]).astype(np.float32)
                wt /= np.maximum(wt.sum(axis=1, keepdims=True), 1e-8)
                ix = sim_mod.read_acc(
                    gltf, blob, pr["indices"]).astype(np.uint32) + v_off
                mname = mat_names[pr.get("material", 0)]
                mid = 1 if "Joint" in mname else 0
                pos_l.append(p)
                nrm_l.append(n)
                j_l.append(ji)
                w_l.append(wt)
                idx_l.append(ix)
                tm_l.append(np.full(len(ix) // 3, mid, dtype=np.uint8))
                vm_l.append(np.full(len(p), mid, dtype=np.uint8))
                v_off += len(p)

        self.pos = np.vstack(pos_l)
        self.nrm = np.vstack(nrm_l)
        self.jidx = np.vstack(j_l)
        self.wts = np.vstack(w_l)
        self.indices = np.concatenate(idx_l).astype(np.uint32)
        self.tri_mat = np.concatenate(tm_l).astype(np.uint8)
        self.vert_mat = np.concatenate(vm_l).astype(np.uint8)
        self.n_verts = len(self.pos)
        self.n_tris = len(self.tri_mat)

        self.rest_t = [
            np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
            for n in gltf["nodes"]
        ]
        self.rest_r = [
            np.array(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
            for n in gltf["nodes"]
        ]
        self.rest_s = [
            np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
            for n in gltf["nodes"]
        ]
        self.children = [n.get("children", []) for n in gltf["nodes"]]
        self.roots = gltf["scenes"][gltf.get("scene", 0)]["nodes"]
        self.name_to_node = {
            n.get("name"): i for i, n in enumerate(gltf["nodes"])
        }
        self.node_names = [n.get("name", "") for n in gltf["nodes"]]

        # Parse all animation clips.
        self.animations = {}
        for anim in gltf.get("animations", []):
            aname = anim.get("name")
            if not aname:
                continue
            channels = []
            tmax = 0.0
            for ch in anim["channels"]:
                s = anim["samplers"][ch["sampler"]]
                inp = sim_mod.read_acc(gltf, blob, s["input"]).astype(np.float64)
                out = sim_mod.read_acc(gltf, blob, s["output"]).astype(np.float64)
                tmax = max(tmax, float(inp[-1]))
                channels.append(
                    (ch["target"]["node"], ch["target"]["path"], inp, out))
            self.animations[aname] = (channels, tmax)

        # Precompute rest-pose world vertices and dominant anatomical region.
        dom_skin = self.jidx[np.arange(self.n_verts), np.argmax(self.wts, axis=1)]
        skin_regions = np.array([
            _classify_joint_region(self.node_names[j]) for j in self.skin_joints
        ], dtype=np.int32)
        self.vert_region = skin_regions[dom_skin]
        rest_vp, _, _, _ = self._skin(self.rest_t, self.rest_r, self.rest_s)
        self.rest_vp = rest_vp
        self._walk_offset = None

    def _skin(self, ts, rs, ss, root_mat=None):
        n_nodes = len(self.rest_t)
        world = [None] * n_nodes
        q2m = self.sim_mod.quat_to_mat
        base = np.eye(4, dtype=np.float64) if root_mat is None else root_mat

        def dfs(i, pm):
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = q2m(rs[i]) * ss[i][None, :]
            m[:3, 3] = ts[i]
            wm = pm @ m
            world[i] = wm
            for c in self.children[i]:
                dfs(c, wm)

        for r in self.roots:
            dfs(r, base)

        jmats = np.array(
            [world[j] @ self.ibm[k] for k, j in enumerate(self.skin_joints)],
            dtype=np.float32)
        m = (jmats[self.jidx[:, 0]] * self.wts[:, 0, None, None]
             + jmats[self.jidx[:, 1]] * self.wts[:, 1, None, None]
             + jmats[self.jidx[:, 2]] * self.wts[:, 2, None, None]
             + jmats[self.jidx[:, 3]] * self.wts[:, 3, None, None])
        vp = np.einsum("nij,nj->ni", m[:, :3, :3], self.pos) + m[:, :3, 3]
        vn = np.einsum("nij,nj->ni", m[:, :3, :3], self.nrm)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        k4abt = np.array(
            [world[self.name_to_node[jn]][:3, 3]
             for _, jn in self.sim_mod.K4ABT_JOINTS],
            dtype=np.float32)
        coco = self._extract_coco17(world)
        return vp, vn, coco, k4abt

    def _extract_coco17(self, world):
        """Extract all 17 COCO-17 world-frame joints (0 = mixamorig:Head)."""
        out = {}
        for jid, jname in COCO17_BODY_NODES:
            p = world[self.name_to_node[jname]][:3, 3]
            out[jid] = np.array([p[0], p[1], p[2]], dtype=np.float64)
        if "mixamorig:LeftEye" in self.name_to_node:
            out[1] = world[self.name_to_node["mixamorig:LeftEye"]][:3, 3].copy()
        if "mixamorig:RightEye" in self.name_to_node:
            out[2] = world[self.name_to_node["mixamorig:RightEye"]][:3, 3].copy()
        hw = world[self.name_to_node["mixamorig:Head"]]
        out[3] = (hw @ _LEFT_EAR_LOCAL_CM)[:3].copy()
        out[4] = (hw @ _RIGHT_EAR_LOCAL_CM)[:3].copy()
        return out

    def eval_animation(self, anim_name, t_sec, yaw_deg=0.0):
        """Evaluate a named glTF animation clip at ``t_sec`` (wrapping)."""
        if anim_name not in self.animations:
            raise ValueError("Unknown animation %r (have: %s)"
                             % (anim_name, sorted(self.animations)))
        channels, tmax = self.animations[anim_name]
        t = float(t_sec) % tmax if tmax > 0 else 0.0
        ts = [v.copy() for v in self.rest_t]
        rs = [v.copy() for v in self.rest_r]
        ss = [v.copy() for v in self.rest_s]
        slerp = self.sim_mod.slerp
        for node, path, inp, out in channels:
            tc = max(inp[0], min(inp[-1], t))
            k = int(np.searchsorted(inp, tc, side="right")) - 1
            k = max(0, min(len(inp) - 1, k))
            if k + 1 < len(inp) and inp[k + 1] > inp[k]:
                u = (tc - inp[k]) / (inp[k + 1] - inp[k])
                val = (slerp(out[k], out[k + 1], u)
                       if path == "rotation"
                       else out[k] * (1.0 - u) + out[k + 1] * u)
            else:
                val = out[k]
            if path == "translation":
                ts[node] = val
            elif path == "rotation":
                rs[node] = val
            elif path == "scale":
                ss[node] = val
        root_mat = None
        if yaw_deg:
            root_mat = np.eye(4, dtype=np.float64)
            root_mat[:3, :3] = self.sim_mod.quat_to_mat(
                _quat_axis_angle((0.0, 1.0, 0.0), yaw_deg))
        return self._skin(ts, rs, ss, root_mat=root_mat)

    def eval_turnaround(self, phase):
        """Evaluate a realistic 360-deg relaxed A-pose turnaround at ``phase``
        in ``[0, 1)``.

        Starts in a clean, symmetric, slightly open relaxed A-pose facing +Z
        (``phase == 0``), then turns a full 360 deg around +Y with 6 gentle
        alternating in-place mini-steps, subtle weight shift/breathing, and
        gentle arm-clearance oscillation (36..47 deg from vertical) so
        underarms, inner thighs, and back are all cleanly exposed.
        """
        p = float(phase) % 1.0
        two_pi = 2.0 * math.pi
        # Smooth ramp so phase=0 (and loop closure) is a crisp planted A-pose.
        edge = min(p, 1.0 - p)
        ramp = 0.08
        if edge >= ramp:
            env = 1.0
        else:
            env = 0.5 * (1.0 - math.cos(math.pi * edge / ramp))

        # 3 full L/R step cycles = 6 gentle in-place turning steps over 360 deg.
        step_ang = two_pi * 3.0 * p
        l_lift = env * max(0.0, math.sin(step_ang)) ** 1.6
        r_lift = env * max(0.0, -math.sin(step_ang)) ** 1.6

        # Smooth yaw with subtle natural step-cadence modulation (0 at p=0).
        yaw_deg = 360.0 * p + env * 2.5 * math.sin(two_pi * 6.0 * p)

        # Arm abduction from vertical (-Y): 42 deg at rest, gently breathing
        # between ~37 and ~47 deg to expose underarms without hitting FOV edges.
        arm_abduct_l = 42.0 + env * (4.5 * math.sin(two_pi * 2.0 * p)
                                     + 1.5 * math.sin(step_ang))
        arm_abduct_r = 42.0 + env * (4.5 * math.sin(two_pi * 2.0 * p + 0.4)
                                     - 1.5 * math.sin(step_ang))
        # Rest T-pose is 90 deg from vertical; split drop across clavicle & arm.
        clav_drop_l = 6.0
        clav_drop_r = 6.0
        arm_drop_l = (90.0 - arm_abduct_l) - clav_drop_l
        arm_drop_r = (90.0 - arm_abduct_r) - clav_drop_r
        arm_fwd_l = 6.0 + env * 3.0 * math.sin(step_ang + math.pi)
        arm_fwd_r = 6.0 + env * 3.0 * math.sin(step_ang)
        elbow_l = 12.0 + env * 3.5 * math.sin(two_pi * 2.0 * p + 0.8)
        elbow_r = 12.0 + env * 3.5 * math.sin(two_pi * 2.0 * p + 1.2)

        # Leg abduction (from vertical -Y) keeps inner thighs cleanly separated.
        leg_abduct_l = 9.0 + env * 1.2 * math.sin(two_pi * 2.0 * p)
        leg_abduct_r = 9.0 + env * 1.2 * math.sin(two_pi * 2.0 * p)
        hip_flex_l = 8.5 * l_lift
        knee_flex_l = 15.0 * l_lift
        hip_flex_r = 8.5 * r_lift
        knee_flex_r = 15.0 * r_lift

        # Subtle torso breathing / counter-sway.
        sway_roll = env * 1.4 * math.sin(step_ang)
        breath_pitch = env * 1.2 * math.sin(two_pi * 2.0 * p)
        spine_twist = env * 2.0 * math.sin(step_ang)

        ts = [v.copy() for v in self.rest_t]
        rs = [v.copy() for v in self.rest_r]
        ss = [v.copy() for v in self.rest_s]

        def set_rot(name, rx=0.0, ry=0.0, rz=0.0):
            idx = self.name_to_node.get(name)
            if idx is not None:
                rs[idx] = _quat_mul(self.rest_r[idx], _quat_euler_xyz(rx, ry, rz))

        set_rot("mixamorig:Hips", rx=0.0, ry=0.0, rz=sway_roll * 0.6)
        set_rot("mixamorig:Spine", rx=breath_pitch * 0.5,
                ry=spine_twist * 0.5, rz=-sway_roll * 0.4)
        set_rot("mixamorig:Spine2", rx=breath_pitch * 0.5,
                ry=spine_twist * 0.5, rz=-sway_roll * 0.3)
        set_rot("mixamorig:Head", rx=-breath_pitch * 0.4,
                ry=-spine_twist * 0.5, rz=0.0)

        # Left arm (+X in rest): -Z drops toward -Y, -Y swings forward (+Z).
        set_rot("mixamorig:LeftShoulder", rz=-clav_drop_l)
        set_rot("mixamorig:LeftArm", ry=-arm_fwd_l, rz=-arm_drop_l)
        set_rot("mixamorig:LeftForeArm", ry=-elbow_l)
        # Right arm (-X in rest): +Z drops toward -Y, +Y swings forward (+Z).
        set_rot("mixamorig:RightShoulder", rz=clav_drop_r)
        set_rot("mixamorig:RightArm", ry=arm_fwd_r, rz=arm_drop_r)
        set_rot("mixamorig:RightForeArm", ry=elbow_r)

        # Gentle natural finger curl so hands are relaxed, matching walk.
        for finger in ("Index", "Middle", "Ring", "Pinky"):
            for seg, ang in (("1", 14.0), ("2", 18.0), ("3", 10.0)):
                set_rot("mixamorig:LeftHand%s%s" % (finger, seg), rz=-ang)
                set_rot("mixamorig:RightHand%s%s" % (finger, seg), rz=ang)
        set_rot("mixamorig:LeftHandThumb1", ry=10.0, rz=-10.0)
        set_rot("mixamorig:RightHandThumb1", ry=-10.0, rz=10.0)

        # Legs (-Y in rest): +Z abducts left to +X; -X flexes hip forward (+Z);
        # +X bends knee backward (-Z). Counter-roll ankle to keep soles flat.
        set_rot("mixamorig:LeftUpLeg", rx=-hip_flex_l, rz=leg_abduct_l)
        set_rot("mixamorig:LeftLeg", rx=knee_flex_l)
        set_rot("mixamorig:LeftFoot", rx=-0.35 * knee_flex_l, rz=-leg_abduct_l)

        set_rot("mixamorig:RightUpLeg", rx=-hip_flex_r, rz=-leg_abduct_r)
        set_rot("mixamorig:RightLeg", rx=knee_flex_r)
        set_rot("mixamorig:RightFoot", rx=-0.35 * knee_flex_r, rz=leg_abduct_r)

        root_mat = np.eye(4, dtype=np.float64)
        root_mat[:3, :3] = self.sim_mod.quat_to_mat(
            _quat_axis_angle((0.0, 1.0, 0.0), yaw_deg))
        # Subtle ~1.2 cm natural in-place drift while stepping around.
        root_mat[0, 3] = env * 0.012 * math.sin(step_ang)
        root_mat[2, 3] = env * 0.010 * math.sin(two_pi * p)
        return self._skin(ts, rs, ss, root_mat=root_mat)

    def get_walk_offset(self, cams, n_frames=32, fps=30.0):
        """Return the exact centering offset used by ``generate_k4a_dataset``
        for ``walk_nfov_unbinned.k4as.gz``."""
        if self._walk_offset is not None and n_frames == 32 and fps == 30.0:
            return self._walk_offset.copy()
        _, anim_dur = self.animations["walk"]
        time_scale = anim_dur / (n_frames / fps)
        pelvis_xz = []
        min_y = 1e9
        for fi in range(n_frames):
            t_master = fi / fps
            for ci, cam in enumerate(cams):
                t_cam = t_master + cam["sync_delay_usec"] * 1e-6
                vp, _, _, k4 = self.eval_animation("walk", t_cam * time_scale)
                min_y = min(min_y, float(vp[:, 1].min()))
                if ci == 0:
                    pelvis_xz.append([float(k4[0, 0]), float(k4[0, 2])])
        mean_xz = np.mean(pelvis_xz, axis=0)
        off = np.array([-mean_xz[0], -min_y, -mean_xz[1]], dtype=np.float32)
        if n_frames == 32 and fps == 30.0:
            self._walk_offset = off.copy()
        return off


def format_coco_dict(coco_np, offset=None, include_face_joints=False,
                     conf=1.0, decimals=5):
    """Convert ``{jid: ndarray(3)}`` into JSON-ready ``{str(jid): [x,y,z,c]}``."""
    off = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(
        offset, dtype=np.float64)
    out = {}
    for jid in sorted(coco_np.keys()):
        if not include_face_joints and jid in (1, 2, 3, 4):
            continue
        p = coco_np[jid] + off
        out[str(int(jid))] = [
            round(float(p[0]), decimals),
            round(float(p[1]), decimals),
            round(float(p[2]), decimals),
            round(float(conf), 3),
        ]
    return out


def run_k4a_raycast(raycast_exe, cams, indices, tri_mat, all_pos, all_nrm,
                    mode_name="NFOV_UNBINNED", sim_dir=DEFAULT_SIM_DIR):
    """Invoke ``k4a_raycast`` on ``all_pos/all_nrm`` shaped
    ``(n_frames, n_cams, n_verts, 3)`` using a temp directory in ``/tmp``.

    Returns ``(decoded_k4as, xy_tables, stats_dict)`` where ``xy_tables[ci]``
    is ``(xy_x, xy_y, xy_valid)`` of shape ``(H, W)``.
    """
    n_frames, n_cams, n_verts, _ = all_pos.shape
    n_tris = len(tri_mat)
    with tempfile.TemporaryDirectory(prefix="crypt_k4a_rc_") as tmp:
        _assert_not_sim_dir(tmp, sim_dir)
        in_bin = os.path.join(tmp, "scene.bin")
        out_k4as = os.path.join(tmp, "out.k4as")
        raw_dir = os.path.join(tmp, "raw0")
        os.makedirs(raw_dir)
        with open(in_bin, "wb") as f:
            f.write(struct.pack("<IIII", n_cams, n_frames, n_verts, n_tris))
            for cam in cams:
                mc = cam["modes"][mode_name]
                pr = mc["parameters"]
                f.write(struct.pack(
                    "<II", mc["resolution_width"], mc["resolution_height"]))
                vals = [
                    pr["cx"], pr["cy"], pr["fx"], pr["fy"],
                    pr["k1"], pr["k2"], pr["k3"], pr["k4"], pr["k5"], pr["k6"],
                    pr["codx"], pr["cody"], pr["p2"], pr["p1"],
                    mc["metric_radius"],
                ]
                f.write(struct.pack("<15d", *vals))
                f.write(struct.pack("<9f", *cam["extrinsics"]["depth_to_world_R"]))
                f.write(struct.pack("<3f", *cam["extrinsics"]["depth_to_world_t_m"]))
                f.write(struct.pack("<3f", *cam["extrinsics"]["color_to_world_t_m"]))
                f.write(struct.pack(
                    "<2f",
                    mc["operating_range_mm"][0] / 1000.0,
                    mc["operating_range_mm"][1] / 1000.0,
                ))
            f.write(np.ascontiguousarray(indices, dtype="<u4").tobytes())
            f.write(np.ascontiguousarray(tri_mat, dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(all_pos, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(all_nrm, dtype="<f4").tobytes())

        proc = subprocess.run(
            [raycast_exe, in_bin, out_k4as, raw_dir],
            capture_output=True, text=True, check=True)
        stats = {}
        for line in proc.stdout.splitlines():
            if line.startswith("STATS "):
                for tok in line.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        try:
                            stats[k] = float(v)
                        except ValueError:
                            stats[k] = v
        ds = sim_node.load_k4as(out_k4as)
        xy_tables = []
        for ci, cam in enumerate(cams):
            mc = cam["modes"][mode_name]
            w, h = int(mc["resolution_width"]), int(mc["resolution_height"])
            n = w * h
            with open(os.path.join(raw_dir, "k%d_xy.raw" % ci), "rb") as fx:
                buf = fx.read()
            xx = np.frombuffer(buf, dtype="<f4", count=n, offset=0).reshape(h, w).copy()
            yy = np.frombuffer(buf, dtype="<f4", count=n, offset=n * 4).reshape(h, w).copy()
            vv = np.frombuffer(buf, dtype=np.uint8, count=n, offset=n * 8).reshape(h, w).copy()
            xy_tables.append((xx, yy, vv))
        return ds, xy_tables, stats


def recolor_k4as_frame_textured(frame_cam, cam, xy_table, posed_vp,
                                vert_mat, vert_albedo, tris):
    """Replace ``k4a_raycast``'s mannequin RGB with the asymmetric ``textured``
    albedo while preserving exact BVH 3-point irradiance, self-shadows, and
    PV0 32 mm occlusion darkening."""
    if frame_cam["count"] == 0:
        return frame_cam["rgb"].copy()
    xx, yy, _ = xy_table
    u = frame_cam["u"]
    v = frame_cam["v"]
    z = frame_cam["clean_mm"].astype(np.float32) * 0.001
    po = np.column_stack((xx[v, u] * z, yy[v, u] * z, z))
    r_d2w = np.asarray(cam["extrinsics"]["depth_to_world_R"],
                       dtype=np.float32).reshape(3, 3)
    t_d2w = np.asarray(cam["extrinsics"]["depth_to_world_t_m"],
                       dtype=np.float32)
    pw = po @ r_d2w.T + t_d2w

    # Combine posed vertices + triangle centroids per material for <3 mm lookup.
    tri_pts = posed_vp[tris].mean(axis=1)
    tri_alb = vert_albedo[tris].mean(axis=1)
    tri_m = vert_mat[tris[:, 0]]
    ref_pts = np.vstack((posed_vp, tri_pts))
    ref_alb = np.vstack((vert_albedo, tri_alb))
    ref_mat = np.concatenate((vert_mat, tri_m))

    is_joint = (frame_cam["flags"] & 4) != 0
    new_alb = np.empty((frame_cam["count"], 3), dtype=np.float32)
    base_alb = np.empty((frame_cam["count"], 3), dtype=np.float32)
    for m_id, base in ((0, MANNEQUIN_ALBEDO_SHELL), (1, MANNEQUIN_ALBEDO_JOINT)):
        sel = is_joint if m_id == 1 else (~is_joint)
        if not sel.any():
            continue
        rm = ref_mat == m_id
        tree = cKDTree(ref_pts[rm])
        _, nn = tree.query(pw[sel], k=1)
        new_alb[sel] = ref_alb[rm][nn]
        base_alb[sel] = base

    lin = np.power(frame_cam["rgb"].astype(np.float32) / 255.0, 2.2)
    irrad = lin / np.maximum(base_alb, 1e-4)
    lit = np.clip(irrad * new_alb, 0.0, 1.0)
    return np.clip(np.rint(np.power(lit, 1.0 / 2.2) * 255.0), 0, 255).astype(
        np.uint8)


def apply_tof_artifacts(frame_cam, cam_idx, frame_idx, noise_scale=1.0,
                        dropout_rate=0.03, seed=42, min_mm=500, max_mm=3860,
                        rgb_override=None):
    """Apply configurable Azure Kinect ToF noise, flying pixels, grazing-angle
    dropout, and small random ToF dropout patches to a decoded K4AS frame.

    When ``seed == 42`` and ``noise_scale == 1.0``, the exact axial noise and
    flying pixels produced by ``k4a_raycast`` are preserved verbatim.
    """
    w = int(frame_cam["width"])
    h = int(frame_cam["height"])
    depth_grid = np.zeros((h, w), dtype=np.uint16)
    rgb_grid = np.zeros((h, w, 3), dtype=np.uint8)
    count = int(frame_cam["count"])
    if count == 0:
        return depth_grid, rgb_grid, np.zeros((h, w), dtype=bool), {
            "in_pixels": 0, "out_pixels": 0, "flying_pixels": 0,
            "dropped_pixels": 0,
        }

    u = frame_cam["u"]
    v = frame_cam["v"]
    clean = frame_cam["clean_mm"].astype(np.float32)
    delta = frame_cam["noise_delta_mm"].astype(np.float32)
    ir = frame_cam["ir16"].astype(np.float32)
    flags = frame_cam["flags"]
    rgb = frame_cam["rgb"] if rgb_override is None else rgb_override

    rng = np.random.default_rng(
        (int(seed) * 1000003 + int(frame_idx) * 10007 + int(cam_idx) * 977)
        & 0xFFFFFFFFFFFFFFFF)

    ns = max(0.0, float(noise_scale))
    dr = max(0.0, min(0.5, float(dropout_rate)))
    is_fly_orig = (flags & 1) != 0

    clean_grid = np.zeros((h, w), dtype=np.float32)
    clean_grid[v, u] = clean

    # 4-neighbor depth jumps for edge/flying-pixel and grazing-angle modeling.
    pad = np.pad(clean_grid, 1, mode="constant", constant_values=0.0)
    zl = pad[1:-1, :-2][v, u]
    zr = pad[1:-1, 2:][v, u]
    zu = pad[:-2, 1:-1][v, u]
    zd = pad[2:, 1:-1][v, u]
    is_outer = (zl == 0) | (zr == 0) | (zu == 0) | (zd == 0)
    max_bg_jump = np.maximum.reduce([
        np.where(zl > clean + 60.0, zl - clean, 0.0),
        np.where(zr > clean + 60.0, zr - clean, 0.0),
        np.where(zu > clean + 60.0, zu - clean, 0.0),
        np.where(zd > clean + 60.0, zd - clean, 0.0),
    ])

    if ns == 0.0:
        d_noisy = clean.copy()
        flying_mask = np.zeros(count, dtype=bool)
    elif int(seed) == 42:
        d_noisy = clean + delta * ns
        flying_mask = is_fly_orig.copy()
        if ns < 1.0 and is_fly_orig.any():
            drop_fly = is_fly_orig & (rng.random(count) >= ns)
            d_noisy[drop_fly] = clean[drop_fly]
            flying_mask[drop_fly] = False
        elif ns > 1.0:
            extra_p = min(0.5, 0.15 * (ns - 1.0))
            cand = (~flying_mask) & (max_bg_jump > 60.0) & (max_bg_jump < 550.0)
            add = cand & (rng.random(count) < extra_p)
            if add.any():
                alpha = rng.uniform(0.15, 0.80, size=int(add.sum())).astype(np.float32)
                d_noisy[add] = clean[add] + alpha * max_bg_jump[add]
                flying_mask[add] = True
    else:
        z_m = clean * 0.001
        ir_norm = np.clip(ir / 6500.0, 0.08, 2.5)
        # Approximate grazing factor from local depth gradient (mm/px).
        gx = np.where((zl > 0) & (zr > 0), 0.5 * np.abs(zr - zl), 12.0)
        gy = np.where((zu > 0) & (zd > 0), 0.5 * np.abs(zd - zu), 12.0)
        slope = np.minimum(np.hypot(gx, gy) / np.maximum(z_m * 2.0, 1.0), 4.0)
        ndv_est = np.clip(1.0 / np.sqrt(1.0 + slope * slope), 0.25, 1.0)
        sigma_mm = np.clip(
            (1.05 + 0.42 * z_m * z_m) / np.sqrt(ir_norm)
            * (0.68 + 0.32 / ndv_est),
            1.0, 13.5)
        sync_phase = float(cam_idx) * 2.094395
        sys_mm = 1.2 * np.sin(z_m * 5.0 + sync_phase) + 0.5 * (z_m - 2.0)
        noise = (sys_mm + rng.normal(0.0, 1.0, size=count) * sigma_mm) * ns
        flying_mask = np.zeros(count, dtype=bool)
        p_int = min(0.65, 0.28 * ns)
        p_out = min(0.30, 0.10 * ns)
        f_int = (max_bg_jump > 60.0) & (max_bg_jump < 550.0) & (
            rng.random(count) < p_int)
        f_out = (~f_int) & is_outer & (rng.random(count) < p_out)
        if f_int.any():
            noise[f_int] = (rng.uniform(0.15, 0.80, size=int(f_int.sum()))
                            * max_bg_jump[f_int])
        if f_out.any():
            noise[f_out] += rng.uniform(18.0, 60.0, size=int(f_out.sum())) * min(ns, 2.0)
        flying_mask = f_int | f_out
        d_noisy = clean + noise.astype(np.float32)

    d_u16 = np.clip(np.rint(d_noisy), min_mm, max_mm).astype(np.uint16)
    keep = np.ones(count, dtype=bool)

    if dr > 0.0:
        # 1) Grazing-angle / low-IR dropout (~25% of target dropout budget).
        ir_p15 = float(np.percentile(ir, 15.0))
        grazing = is_outer | (ir <= ir_p15)
        if grazing.any():
            p_g = min(0.6, dr * 0.25 * count / max(1, int(grazing.sum())))
            keep &= ~(grazing & (rng.random(count) < p_g))

        # 2) Random small elliptical ToF dropout patches (~65% of budget).
        target_patch_px = int(round(count * dr * 0.65))
        dropped_patch = 0
        max_patches = 24
        u_f = u.astype(np.float32)
        v_f = v.astype(np.float32)
        for _ in range(max_patches):
            if dropped_patch >= target_patch_px:
                break
            ci_px = int(rng.integers(0, count))
            cu, cv = float(u[ci_px]), float(v[ci_px])
            rx = float(rng.uniform(3.5, 10.5))
            ry = float(rng.uniform(3.5, 10.5))
            ang = float(rng.uniform(0.0, math.pi))
            ca, sa = math.cos(ang), math.sin(ang)
            du = u_f - cu
            dv = v_f - cv
            ru = (ca * du + sa * dv) / rx
            rv = (-sa * du + ca * dv) / ry
            in_patch = (ru * ru + rv * rv <= 1.0) & keep
            n_hit = int(in_patch.sum())
            if n_hit > 0:
                keep[in_patch] = False
                dropped_patch += n_hit

        # 3) Sparse isolated pixel speckle dropout (~10% of budget).
        keep &= rng.random(count) >= (dr * 0.10)

    uk, vk = u[keep], v[keep]
    depth_grid[vk, uk] = d_u16[keep]
    rgb_grid[vk, uk] = rgb[keep]
    valid_mask = depth_grid != 0
    return depth_grid, rgb_grid, valid_mask, {
        "in_pixels": count,
        "out_pixels": int(uk.size),
        "flying_pixels": int((flying_mask & keep).sum()),
        "dropped_pixels": int(count - uk.size),
    }


def build_sensor_calibs_and_rig(cams, mode_name="NFOV_UNBINNED"):
    """Build ``(calibrations, rig_poses, gravities_view)`` matching
    ``PreviewServer._sensor_calib_message`` and ``_rig_poses_message``."""
    rig_sol = sim_node.k4as_calib_to_rig({"cameras": cams}, num_sensors=len(cams))
    calibrations = {}
    rig_sensors = {}
    gravities_view = []
    ident9 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    for sid, cam in enumerate(cams):
        w, h, fx, fy, cx, cy, dist, _ = sim_node.k4as_mode_intrinsics(
            cam, mode_name)
        r_rig = rig_sol[sid]["R"]
        t_rig = rig_sol[sid]["t"]
        r_flat = [float(v) for row in r_rig for v in row]
        dist_l = [float(v) for v in dist]
        calibrations[str(sid)] = {
            "type": "sensor_calib",
            "sensor": sid,
            "depth": {
                "w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "dist": dist_l,
            },
            "color": {
                "w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "dist": list(dist_l),
                "R": list(ident9),
                "t": [0.0, 0.0, 0.0],
            },
            "extrinsic": None,
            "rig": {"R": r_flat, "t": [float(v) for v in t_rig]},
        }
        rig_sensors[str(sid)] = {
            "R": [[float(v) for v in row] for row in r_rig],
            "t": [float(v) for v in t_rig],
            "rms": 0.0,
            "pairs": 0,
        }
        r_d2w = cam["extrinsics"]["depth_to_world_R"]
        g_opt = (-float(r_d2w[3]), -float(r_d2w[4]), -float(r_d2w[5]))
        gravities_view.append(geometry.gravity_to_view(g_opt))

    rig_poses = {
        "type": "rig_poses",
        "tier": "fine",
        "ref": 0,
        "sensors": rig_sensors,
    }
    return calibrations, rig_poses, gravities_view


def encode_cpv4_frame(sensor_id, frame_id, depth_grid, rgb_grid,
                      gravity_view=None, jpeg_quality=90):
    """Encode an aligned ``(depth_u16, rgb_u8)`` frame into a CPV4 message."""
    gh, gw = depth_grid.shape
    depth_c = np.ascontiguousarray(depth_grid, dtype=np.uint16)
    valid = depth_c != 0
    count = int(np.count_nonzero(valid))
    depth_rvl = rvl.compress(depth_c)

    color_bytes = b""
    color_jpeg = False
    color_rect = (0, 0, 0, 0)
    if count > 0:
        if jpeg_quality and jpeg_quality > 0:
            packed = sim_node.encode_color_bbox_jpeg(
                rgb_grid, valid, quality=int(jpeg_quality))
            if packed is not None and len(packed) > 8 and (len(packed) - 8) < count * 3:
                x0, y0, bw, bh = struct.unpack_from("<HHHH", packed, 0)
                color_bytes = packed[8:]
                color_jpeg = True
                color_rect = (x0, y0, bw, bh)
        if not color_jpeg:
            color_bytes = np.ascontiguousarray(rgb_grid[valid], dtype=np.uint8).tobytes()

    return wire_preview.build_message_v4(
        sensor_id=sensor_id,
        frame_id=frame_id,
        depth_bytes=depth_rvl,
        grid_w=gw,
        grid_h=gh,
        step_u=1,
        step_v=1,
        count=count,
        depth_rvl=True,
        color_bytes=color_bytes,
        color_jpeg=color_jpeg,
        color_rect=color_rect,
        gravity=gravity_view,
    )


def write_skeleton_sidecar(path, skel_samples, take_id=None, fps=None):
    """Write companion ``<take_id>.skel.json`` in ``CPSK1`` format (omits
    top-level ``id`` so ``recording.list_recordings`` skips it)."""
    _assert_not_sim_dir(path)
    if take_id is None:
        base = os.path.basename(path)
        take_id = base[:-10] if base.endswith(".skel.json") else base
    doc = {
        "format": "CPSK1",
        "version": 1,
        "take_id": str(take_id),
        "joint_format": "coco17",
        "frames": [
            {"t": round(float(t_s), 6), "joints": joints}
            for t_s, joints in skel_samples
        ],
    }
    if fps is not None:
        doc["fps"] = float(fps)
    tmp_p = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    os.replace(tmp_p, path)
    return doc


def write_cpr2_take(out_dir, take_id, name, frames_ts_payload, calibrations,
                    rig_poses, skel_samples=None, fps=None, gop_ms=1000,
                    extra_meta=None):
    """Write a deterministic ``CPR2`` take + sidecar ``.json`` + ``.skel.json``.

    Uses ``central.recording.TakeRecorder`` directly when it supports explicit
    ``rec_id`` and ``t_sec`` (preserving exact simulated timestamps without
    sleeping), falling back to ``recording.convert_cpr1_to_cpr2`` otherwise.
    """
    _assert_not_sim_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dst_cpr = os.path.join(out_dir, take_id + ".cpr")
    dst_json = os.path.join(out_dir, take_id + ".json")
    dst_skel = os.path.join(out_dir, take_id + ".skel.json")

    start_params = inspect.signature(recording.TakeRecorder.start).parameters
    add_params = inspect.signature(recording.TakeRecorder.add_frame).parameters
    can_use_recorder = (
        "rec_id" in start_params
        and "t_sec" in add_params
        and hasattr(recording.TakeRecorder, "record_skeleton")
    )

    with tempfile.TemporaryDirectory(prefix="crypt_cpr2_src_") as tmp:
        _assert_not_sim_dir(tmp)
        if can_use_recorder:
            rec = recording.TakeRecorder(
                directory=tmp, fmt="CPR2", gop_ms=int(gop_ms),
                compress_gops=True)
            rm = rec.start(
                name=name or take_id,
                calibrations=calibrations,
                rig_poses=rig_poses,
                rec_id=take_id,
            )
            for t_s, payload in frames_ts_payload:
                rec.add_frame(payload, t_sec=float(t_s))
            if skel_samples:
                for t_s, joints in skel_samples:
                    rec.record_skeleton(float(t_s), joints)
            meta = rec.stop()
            rid = rm["id"]
            shutil.move(os.path.join(tmp, rid + ".cpr"), dst_cpr)
            gen_skel = os.path.join(tmp, rid + ".skel.json")
            if skel_samples:
                if os.path.isfile(gen_skel):
                    shutil.move(gen_skel, dst_skel)
                else:
                    write_skeleton_sidecar(
                        dst_skel, skel_samples, take_id=take_id, fps=fps)
                meta["has_skeleton"] = True
                meta["skeleton_frames"] = len(skel_samples)
        else:
            src_cpr1 = os.path.join(tmp, "src.cpr")
            with open(src_cpr1, "wb") as f:
                f.write(struct.pack("<4sHH", recording.RECORDING_MAGIC,
                                    recording.RECORDING_VERSION, 0))
                for t_s, payload in frames_ts_payload:
                    f.write(struct.pack("<dI", float(t_s), len(payload)))
                    f.write(payload)
            src_meta = {
                "id": take_id,
                "name": name or take_id,
                "created": time.time(),
                "dropped": 0,
                "calibrations": calibrations,
                "rig_poses": rig_poses,
            }
            tmp_cpr2 = os.path.join(tmp, take_id + ".cpr")
            meta = recording.convert_cpr1_to_cpr2(
                src_cpr1, tmp_cpr2, meta=src_meta, reencode_cpv4=False,
                gop_ms=int(gop_ms), compress_gops=True, write_meta=False)
            shutil.move(tmp_cpr2, dst_cpr)
            if skel_samples:
                write_skeleton_sidecar(
                    dst_skel, skel_samples, take_id=take_id, fps=fps)
                meta["has_skeleton"] = True
                meta["skeleton_frames"] = len(skel_samples)

    meta["id"] = take_id
    meta["name"] = name or take_id
    if extra_meta:
        meta.update(extra_meta)
    tmp_json = "%s.tmp.%d" % (dst_json, os.getpid())
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp_json, dst_json)

    # Sanity-verify CPR2 header, embedded calib JSON, and CRC32 seek index.
    recording.read_cpr2_info(dst_cpr)
    return meta, dst_cpr, dst_json, (dst_skel if skel_samples else None)


def make_pinhole_camera(name, azimuth_deg, radius_m, height_m, target_y=0.90,
                        width=320, height=384, vfov_deg=50.0):
    """Build a clean pinhole camera dict with both OpenCV (``R_c2w``: +X right,
    +Y down, +Z forward) and OpenGL (``view_mat``: world->cam, +X right, +Y up,
    -Z forward, row-major 4x4) extrinsics."""
    az = math.radians(float(azimuth_deg))
    pos = np.array([
        float(radius_m) * math.sin(az),
        float(height_m),
        float(radius_m) * math.cos(az),
    ], dtype=np.float64)
    target = np.array([0.0, float(target_y), 0.0], dtype=np.float64)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    up = -down

    # OpenCV optical camera->world (matches k4a_raycast & gt_raycast).
    r_c2w = np.column_stack([right, down, fwd])
    # OpenGL view matrix (world->cam, +X right, +Y up, -Z forward).
    r_gl_c2w = np.column_stack([right, up, -fwd])
    view_gl = np.eye(4, dtype=np.float64)
    view_gl[:3, :3] = r_gl_c2w.T
    view_gl[:3, 3] = -r_gl_c2w.T @ pos

    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(float(vfov_deg)))
    fx = fy
    cx = 0.5 * (float(width) - 1.0)
    cy = 0.5 * (float(height) - 1.0)
    return {
        "name": name,
        "azimuth_deg": float(azimuth_deg),
        "radius_m": float(radius_m),
        "height_m": float(height_m),
        "target": target.tolist(),
        "width": int(width),
        "height": int(height),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "vfov_deg": float(vfov_deg),
        "R_c2w": r_c2w.tolist(),
        "t_c2w": pos.tolist(),
        "view_mat_gl": view_gl.tolist(),
    }


def render_clean_gt_views(poses_vp, poses_vn, indices, vert_albedo, cams):
    """Render exact, noise-free, dropout-free pinhole GT views using the cached
    C++ BVH raycaster.

    Returns list of length ``n_poses``, each a list of length ``n_cams`` of
    ``(rgb_u8, depth_m_f32, nrm_f32, mask_bool)``.
    """
    exe = _get_clean_gt_raycaster()
    n_poses = len(poses_vp)
    n_cams = len(cams)
    n_verts = poses_vp[0].shape[0]
    n_tris = len(indices) // 3
    all_pos = np.ascontiguousarray(np.stack(poses_vp, axis=0), dtype="<f4")
    all_nrm = np.ascontiguousarray(np.stack(poses_vn, axis=0), dtype="<f4")
    with tempfile.TemporaryDirectory(prefix="crypt_gt_rc_") as tmp:
        _assert_not_sim_dir(tmp)
        in_bin = os.path.join(tmp, "in.bin")
        out_bin = os.path.join(tmp, "out.bin")
        with open(in_bin, "wb") as f:
            f.write(struct.pack("<IIII", n_poses, n_cams, n_verts, n_tris))
            for c in cams:
                f.write(struct.pack(
                    "<IIffff", int(c["width"]), int(c["height"]),
                    float(c["fx"]), float(c["fy"]),
                    float(c["cx"]), float(c["cy"])))
                r_flat = np.asarray(c["R_c2w"], dtype="<f4").reshape(9)
                t_flat = np.asarray(c["t_c2w"], dtype="<f4").reshape(3)
                f.write(r_flat.tobytes())
                f.write(t_flat.tobytes())
            f.write(np.ascontiguousarray(indices, dtype="<u4").tobytes())
            f.write(np.ascontiguousarray(vert_albedo, dtype="<f4").tobytes())
            f.write(all_pos.tobytes())
            f.write(all_nrm.tobytes())
        subprocess.run([exe, in_bin, out_bin], check=True)
        with open(out_bin, "rb") as f:
            raw = f.read()

    px_per_pose = sum(int(c["width"]) * int(c["height"]) for c in cams)
    total_px = n_poses * px_per_pose
    d_all = np.frombuffer(raw, dtype="<f4", count=total_px, offset=0)
    n_all = np.frombuffer(
        raw, dtype="<f4", count=total_px * 3, offset=total_px * 4).reshape(
            total_px, 3)
    rgb_all = np.frombuffer(
        raw, dtype=np.uint8, count=total_px * 3,
        offset=total_px * 16).reshape(total_px, 3)

    results = []
    off = 0
    for _ in range(n_poses):
        p_res = []
        for c in cams:
            w, h = int(c["width"]), int(c["height"])
            cnt = w * h
            d = d_all[off:off + cnt].reshape(h, w).copy()
            nrm = n_all[off:off + cnt].reshape(h, w, 3).copy()
            rgb = rgb_all[off:off + cnt].reshape(h, w, 3).copy()
            p_res.append((rgb, d, nrm, d > 0.0))
            off += cnt
        results.append(p_res)
    return results


def _make_sphere_gt_cameras(width=256, height=320):
    """Build 30 surrounding pinhole cameras covering all azimuths and
    elevations (-32 deg to +60 deg) to extract the true exterior-only 360-deg
    surface (excluding hidden interior Xbot joint-socket cavities)."""
    rings = (
        (-32.0, 6, 15.0),
        (-12.0, 6, 0.0),
        (8.0, 8, 22.5),
        (32.0, 6, 0.0),
        (58.0, 4, 45.0),
    )
    cams = []
    dist = 2.35
    target_y = 0.90
    for elev_deg, n_az, az0 in rings:
        el = math.radians(elev_deg)
        rad = dist * math.cos(el)
        hy = target_y + dist * math.sin(el)
        for k in range(n_az):
            az = az0 + 360.0 * k / n_az
            cams.append(make_pinhole_camera(
                "sph_%d_%d" % (int(elev_deg), k),
                az, rad, hy, target_y=target_y,
                width=width, height=height, vfov_deg=54.0))
    return cams


def _merge_exterior_surface(cam_renders, cams, voxel_m=0.006):
    """Unproject multi-view clean GT renders and voxel-average into a uniform,
    dense, exterior-only 3D surface cloud (excluding flat floor-contact soles
    that no floor-standing camera can ever observe)."""
    pts_l, nrm_l, rgb_l = [], [], []
    for (rgb, depth, nrm, mask), c in zip(cam_renders, cams):
        vs, us = np.nonzero(mask)
        if vs.size == 0:
            continue
        z = depth[vs, us]
        x = (us.astype(np.float32) - c["cx"]) / c["fx"] * z
        y = (vs.astype(np.float32) - c["cy"]) / c["fy"] * z
        po = np.column_stack((x, y, z))
        r = np.asarray(c["R_c2w"], dtype=np.float32)
        t = np.asarray(c["t_c2w"], dtype=np.float32)
        pw = po @ r.T + t
        nw = nrm[vs, us]
        # Exclude unobservable bottom-of-shoe sole touching y=0.
        keep = ~((pw[:, 1] < 0.012) & (nw[:, 1] < -0.80))
        if keep.any():
            pts_l.append(pw[keep])
            nrm_l.append(nw[keep])
            rgb_l.append(rgb[vs, us][keep].astype(np.float32))

    pts = np.vstack(pts_l)
    nrms = np.vstack(nrm_l)
    rgbs = np.vstack(rgb_l)
    keys = np.floor(pts / float(voxel_m)).astype(np.int64)
    kmin = keys.min(axis=0)
    ks = keys - kmin
    span = ks.max(axis=0) + 1
    flat = (ks[:, 0] * span[1] + ks[:, 1]) * span[2] + ks[:, 2]
    uniq, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
    m = len(uniq)
    out_p = np.zeros((m, 3), dtype=np.float64)
    out_n = np.zeros((m, 3), dtype=np.float64)
    out_c = np.zeros((m, 3), dtype=np.float64)
    np.add.at(out_p, inv, pts)
    np.add.at(out_n, inv, nrms)
    np.add.at(out_c, inv, rgbs)
    inv_cnt = 1.0 / cnt[:, None]
    out_p *= inv_cnt
    out_c *= inv_cnt
    nlen = np.maximum(np.linalg.norm(out_n, axis=1, keepdims=True), 1e-8)
    out_n /= nlen
    return (
        out_p.astype(np.float32),
        out_n.astype(np.float32),
        np.clip(np.rint(out_c), 0, 255).astype(np.uint8),
    )


def _unproject_k4a_grid(depth_grid, rgb_grid, cam, xy_table):
    """Unproject a distorted K4A depth grid into world-frame (xyz, rgb)."""
    xx, yy, _ = xy_table
    vs, us = np.nonzero(depth_grid > 0)
    if vs.size == 0:
        return (np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8))
    z = depth_grid[vs, us].astype(np.float32) * 0.001
    po = np.column_stack((xx[vs, us] * z, yy[vs, us] * z, z))
    r = np.asarray(cam["extrinsics"]["depth_to_world_R"],
                   dtype=np.float32).reshape(3, 3)
    t = np.asarray(cam["extrinsics"]["depth_to_world_t_m"], dtype=np.float32)
    return (po @ r.T + t).astype(np.float32), rgb_grid[vs, us].copy()


def _eval_gt_pose(rig, pose_name, cams_all, include_face_joints=False):
    """Evaluate a named held-out pose (``walk_XX``, ``walk_XX_yawYY``,
    ``idle_XX``) returning ``(vp_cams, vn_cams, coco_dict, meta)``."""
    n_cams = len(cams_all)
    if pose_name.startswith("walk_"):
        parts = pose_name.split("_")
        fi = int(parts[1])
        yaw_deg = 0.0
        if len(parts) >= 3 and parts[2].startswith("yaw"):
            yaw_deg = float(parts[2][3:])
        _, anim_dur = rig.animations["walk"]
        fps = 30.0
        time_scale = anim_dur / (32.0 / fps)
        walk_off = rig.get_walk_offset(cams_all, n_frames=32, fps=fps)
        t_master = (fi % 32) / fps
        vp_c = np.empty((n_cams, rig.n_verts, 3), dtype=np.float32)
        vn_c = np.empty((n_cams, rig.n_verts, 3), dtype=np.float32)
        coco0 = None
        if yaw_deg == 0.0:
            for ci, cam in enumerate(cams_all):
                tc = (t_master + cam["sync_delay_usec"] * 1e-6) * time_scale
                vp, vn, coco, _ = rig.eval_animation("walk", tc)
                vp_c[ci] = vp + walk_off[None, :]
                vn_c[ci] = vn
                if ci == 0:
                    coco0 = format_coco_dict(
                        coco, offset=walk_off,
                        include_face_joints=include_face_joints)
        else:
            ry = rig.sim_mod.quat_to_mat(
                _quat_axis_angle((0.0, 1.0, 0.0), yaw_deg)).astype(np.float32)
            for ci, cam in enumerate(cams_all):
                tc = (t_master + cam["sync_delay_usec"] * 1e-6) * time_scale
                vp, vn, coco, _ = rig.eval_animation("walk", tc)
                vp_c[ci] = (vp + walk_off[None, :]) @ ry.T
                vn_c[ci] = vn @ ry.T
                if ci == 0:
                    coco_rot = {
                        k: (ry.astype(np.float64) @ (v + walk_off))
                        for k, v in coco.items()
                    }
                    coco0 = format_coco_dict(
                        coco_rot, include_face_joints=include_face_joints)
        return vp_c, vn_c, coco0, {
            "name": pose_name,
            "kind": "walk" if yaw_deg == 0.0 else "walk_rotated",
            "walk_frame": fi % 32,
            "yaw_deg": yaw_deg,
        }

    if pose_name.startswith("idle_"):
        idx = int(pose_name.split("_")[1])
        _, anim_dur = rig.animations["idle"]
        t_master = (idx * 0.5) % max(anim_dur, 1e-3)
        vp_c = np.empty((n_cams, rig.n_verts, 3), dtype=np.float32)
        vn_c = np.empty((n_cams, rig.n_verts, 3), dtype=np.float32)
        off = None
        coco0 = None
        for ci, cam in enumerate(cams_all):
            tc = t_master + cam["sync_delay_usec"] * 1e-6
            vp, vn, coco, k4 = rig.eval_animation("idle", tc)
            if ci == 0:
                off = np.array(
                    [-float(k4[0, 0]), -float(vp[:, 1].min()), -float(k4[0, 2])],
                    dtype=np.float32)
                coco0 = format_coco_dict(
                    coco, offset=off, include_face_joints=include_face_joints)
            vp_c[ci] = vp + off[None, :]
            vn_c[ci] = vn
        return vp_c, vn_c, coco0, {
            "name": pose_name, "kind": "idle", "t_sec": t_master,
        }

    raise ValueError("Unsupported GT pose spec: %r" % (pose_name,))


def write_walk_skeletons(out_path, rig, cams_all, include_face_joints=False,
                         n_frames=32, fps=30.0):
    """Write ``web/data/walk_skeletons.json`` with exact per-frame (0..31)
    COCO-17 Y-up world-frame joints matching ``walk_nfov_unbinned.k4as.gz``."""
    _assert_not_sim_dir(out_path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    _, anim_dur = rig.animations["walk"]
    time_scale = anim_dur / (n_frames / fps)
    walk_off = rig.get_walk_offset(cams_all, n_frames=n_frames, fps=fps)
    frames = []
    for fi in range(n_frames):
        _, _, coco, _ = rig.eval_animation("walk", (fi / fps) * time_scale)
        frames.append(format_coco_dict(
            coco, offset=walk_off,
            include_face_joints=include_face_joints,
            conf=1.0, decimals=4))
    doc = {
        "schema": "crypt_walk_skeletons_v1",
        "source": "walk_nfov_unbinned.k4as.gz",
        "format": "coco17",
        "joint_0_semantic": "HEAD",
        "fps": float(fps),
        "frame_count": int(n_frames),
        "joint_ids": sorted(int(k) for k in frames[0].keys()),
        "frames": frames,
    }
    tmp_p = "%s.tmp.%d" % (out_path, os.getpid())
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    os.replace(tmp_p, out_path)
    return doc


def generate_ground_truth(gt_out, rig, cams_all, raycast_exe,
                          color_pattern="mannequin", pose_names=DEFAULT_GT_POSES,
                          gt_width=320, gt_height=384, surface_voxel_m=0.006,
                          noise_scale=1.0, dropout_rate=0.03, seed=42,
                          include_face_joints=False, sim_dir=DEFAULT_SIM_DIR):
    """Generate clean 360-deg GT surface clouds, held-out novel-view pinhole
    RGB/depth/mask frames, and matching raw K0..K2 Kinect observations."""
    _assert_not_sim_dir(gt_out, sim_dir)
    os.makedirs(gt_out, exist_ok=True)
    vert_albedo = compute_vertex_albedo(
        rig.rest_vp, rig.vert_mat, rig.vert_region, color_pattern)
    tris = rig.indices.reshape(-1, 3)

    # Canonical frame-0 A-pose surface + all held-out poses.
    vp_a, vn_a, coco_a, k4_a = rig.eval_turnaround(0.0)
    off_a = np.array(
        [-float(k4_a[0, 0]), -float(vp_a[:, 1].min()), -float(k4_a[0, 2])],
        dtype=np.float32)
    vp_a = vp_a + off_a[None, :]
    coco_a_dict = format_coco_dict(
        coco_a, offset=off_a, include_face_joints=include_face_joints)

    pose_names = list(pose_names)
    n_poses = len(pose_names)
    n_cams = len(cams_all)
    k4a_pos = np.empty((n_poses, n_cams, rig.n_verts, 3), dtype=np.float32)
    k4a_nrm = np.empty((n_poses, n_cams, rig.n_verts, 3), dtype=np.float32)
    pose_metas = []
    pose_skels = []
    for pi, pname in enumerate(pose_names):
        vpc, vnc, coco_d, pmeta = _eval_gt_pose(
            rig, pname, cams_all, include_face_joints=include_face_joints)
        k4a_pos[pi] = vpc
        k4a_nrm[pi] = vnc
        pose_metas.append(pmeta)
        pose_skels.append(coco_d)

    # 1) Exact noisy + clean K0..K2 Kinect observations of each held-out pose.
    ds, xy_tables, _ = run_k4a_raycast(
        raycast_exe, cams_all, rig.indices, rig.tri_mat,
        k4a_pos, k4a_nrm, sim_dir=sim_dir)

    # 2) Clean pinhole novel views for every held-out pose.
    view_cams = [
        make_pinhole_camera(
            v["name"], v["azimuth_deg"], v["radius_m"], v["height_m"],
            target_y=v["target_y"], width=gt_width, height=gt_height,
            vfov_deg=50.0)
        for v in DEFAULT_GT_VIEWS
    ]
    master_vps = [vp_a] + [k4a_pos[pi, 0] for pi in range(n_poses)]
    master_vns = [vn_a] + [k4a_nrm[pi, 0] for pi in range(n_poses)]

    sph_cams = _make_sphere_gt_cameras(width=256, height=320)
    sph_renders = render_clean_gt_views(
        master_vps, master_vns, rig.indices, vert_albedo, sph_cams)
    view_renders = render_clean_gt_views(
        master_vps[1:], master_vns[1:], rig.indices, vert_albedo, view_cams)

    # Save canonical A-pose 360-deg exterior surface cloud.
    c_xyz, c_nrm, c_rgb = _merge_exterior_surface(
        sph_renders[0], sph_cams, voxel_m=surface_voxel_m)
    np.savez_compressed(
        os.path.join(gt_out, "canonical_surface.npz"),
        xyz=c_xyz, normals=c_nrm, rgb=c_rgb)

    for pi, pname in enumerate(pose_names):
        pdir = os.path.join(gt_out, "poses", pname)
        os.makedirs(pdir, exist_ok=True)
        s_xyz, s_nrm, s_rgb = _merge_exterior_surface(
            sph_renders[pi + 1], sph_cams, voxel_m=surface_voxel_m)
        np.savez_compressed(
            os.path.join(pdir, "surface.npz"),
            xyz=s_xyz, normals=s_nrm, rgb=s_rgb)

        raw_arrays = {}
        for ci, cam in enumerate(cams_all):
            fc = ds["frames"][pi][ci]
            rgb_ov = None
            if color_pattern == "textured":
                rgb_ov = recolor_k4as_frame_textured(
                    fc, cam, xy_tables[ci], k4a_pos[pi, ci],
                    rig.vert_mat, vert_albedo, tris)
            d_noisy, rgb_noisy, _, _ = apply_tof_artifacts(
                fc, ci, 1000 + pi, noise_scale=noise_scale,
                dropout_rate=dropout_rate, seed=seed, rgb_override=rgb_ov)
            d_clean, rgb_clean, _, _ = apply_tof_artifacts(
                fc, ci, 1000 + pi, noise_scale=0.0,
                dropout_rate=0.0, seed=seed, rgb_override=rgb_ov)
            xyz_n, c_n = _unproject_k4a_grid(
                d_noisy, rgb_noisy, cam, xy_tables[ci])
            xyz_c, c_c = _unproject_k4a_grid(
                d_clean, rgb_clean, cam, xy_tables[ci])
            raw_arrays["k%d_noisy_xyz" % ci] = xyz_n
            raw_arrays["k%d_noisy_rgb" % ci] = c_n
            raw_arrays["k%d_clean_xyz" % ci] = xyz_c
            raw_arrays["k%d_clean_rgb" % ci] = c_c
        np.savez_compressed(os.path.join(pdir, "raw_cams.npz"), **raw_arrays)

        vdir = os.path.join(pdir, "views")
        os.makedirs(vdir, exist_ok=True)
        for vc, (rgb, depth, _nrm, mask) in zip(view_cams, view_renders[pi]):
            vn = vc["name"]
            Image.fromarray(rgb, "RGB").save(os.path.join(vdir, "%s_rgb.png" % vn))
            Image.fromarray((mask.astype(np.uint8) * 255), "L").save(
                os.path.join(vdir, "%s_mask.png" % vn))
            np.savez_compressed(
                os.path.join(vdir, "%s_depth.npz" % vn), depth_m=depth)

        pose_metas[pi]["surface_points"] = int(len(s_xyz))
        pose_metas[pi]["skeleton"] = pose_skels[pi]

    manifest = {
        "schema": "crypt_avatar_gt_v1",
        "color_pattern": color_pattern,
        "surface_voxel_m": float(surface_voxel_m),
        "noise_scale": float(noise_scale),
        "dropout_rate": float(dropout_rate),
        "seed": int(seed),
        "include_face_joints": bool(include_face_joints),
        "canonical_surface_points": int(len(c_xyz)),
        "canonical_skeleton": coco_a_dict,
        "views": view_cams,
        "poses": pose_metas,
        "note": (
            "Held-out poses are drawn from Xbot walk and idle clips and are "
            "strictly disjoint from the relaxed A-pose 360-deg turnaround."
        ),
    }
    with open(os.path.join(gt_out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def generate_turnaround(
    out_dir,
    take_id="synth-turnaround-3cam",
    name=None,
    cameras=3,
    n_frames=48,
    fps=12.0,
    noise_scale=1.0,
    dropout_rate=0.03,
    color_pattern="mannequin",
    jpeg_quality=90,
    seed=42,
    include_face_joints=False,
    sim_dir=DEFAULT_SIM_DIR,
    glb_path=None,
    gt_out=None,
    gt_poses=DEFAULT_GT_POSES,
    gt_width=320,
    gt_height=384,
    walk_skeletons_out=None,
    also_1cam_id=None,
):
    """Render a synthetic 360-deg turnaround and write a CPR2 take.

    When ``cameras == 3`` and ``also_1cam_id`` is provided, also writes a
    matching 1-camera (K0-only) CPR2 take from the same raycast pass without
    re-running ``k4a_raycast``.
    """
    if cameras not in (1, 3):
        raise ValueError("--cameras must be 1 or 3, got %r" % (cameras,))
    if n_frames < 1:
        raise ValueError("--frames must be >= 1, got %r" % (n_frames,))
    if fps <= 0:
        raise ValueError("--fps must be > 0, got %r" % (fps,))

    sim_mod = load_sim_module(sim_dir)
    glb = resolve_glb_path(glb_path, sim_mod)
    cams_all = sim_mod.make_camera_rig()
    cams = cams_all[:cameras]
    rig = XbotRig(glb, sim_mod)

    if walk_skeletons_out:
        write_walk_skeletons(
            walk_skeletons_out, rig, cams_all,
            include_face_joints=include_face_joints)

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="crypt_rc_bin_") as bin_tmp:
        raycast_exe = resolve_raycast_binary(sim_dir, tmp_dir=bin_tmp)

        result = {"takes": {}}
        if out_dir is not None:
            _assert_not_sim_dir(out_dir, sim_dir)
            all_pos = np.empty(
                (n_frames, cameras, rig.n_verts, 3), dtype=np.float32)
            all_nrm = np.empty(
                (n_frames, cameras, rig.n_verts, 3), dtype=np.float32)
            skel_samples = []
            dur_s = float(n_frames) / float(fps)

            # Anchor horizontal origin to frame-0 pelvis XZ; keep each frame's
            # lowest vertex planted on y=0.0 while keeping natural XZ sway.
            _, _, _, k4_0 = rig.eval_turnaround(0.0)
            base_xz = np.array([float(k4_0[0, 0]), float(k4_0[0, 2])],
                               dtype=np.float32)

            for fi in range(n_frames):
                t_master = fi / float(fps)
                off = None
                for ci, cam in enumerate(cams):
                    t_cam = t_master + cam["sync_delay_usec"] * 1e-6
                    phase = (t_cam / dur_s) % 1.0
                    vp, vn, coco, _ = rig.eval_turnaround(phase)
                    if ci == 0:
                        off = np.array(
                            [-base_xz[0], -float(vp[:, 1].min()), -base_xz[1]],
                            dtype=np.float32)
                        skel_samples.append((
                            t_master,
                            format_coco_dict(
                                coco, offset=off,
                                include_face_joints=include_face_joints),
                        ))
                    all_pos[fi, ci] = vp + off[None, :]
                    all_nrm[fi, ci] = vn

            ds, xy_tables, rc_stats = run_k4a_raycast(
                raycast_exe, cams, rig.indices, rig.tri_mat,
                all_pos, all_nrm, sim_dir=sim_dir)

            vert_albedo = None
            tris = None
            if color_pattern == "textured":
                vert_albedo = compute_vertex_albedo(
                    rig.rest_vp, rig.vert_mat, rig.vert_region, "textured")
                tris = rig.indices.reshape(-1, 3)

            calibs, rig_poses, gravs = build_sensor_calibs_and_rig(cams)
            frames_all = []
            frames_k0 = []
            tot_in = tot_out = tot_fly = tot_drop = 0
            k0_in = k0_out = k0_fly = k0_drop = 0
            for fi in range(n_frames):
                t_master = fi / float(fps)
                for ci, cam in enumerate(cams):
                    fc = ds["frames"][fi][ci]
                    rgb_ov = None
                    if color_pattern == "textured":
                        rgb_ov = recolor_k4as_frame_textured(
                            fc, cam, xy_tables[ci], all_pos[fi, ci],
                            rig.vert_mat, vert_albedo, tris)
                    d_grid, rgb_grid, _, st = apply_tof_artifacts(
                        fc, ci, fi, noise_scale=noise_scale,
                        dropout_rate=dropout_rate, seed=seed,
                        rgb_override=rgb_ov)
                    tot_in += st["in_pixels"]
                    tot_out += st["out_pixels"]
                    tot_fly += st["flying_pixels"]
                    tot_drop += st["dropped_pixels"]
                    payload = encode_cpv4_frame(
                        ci, fi, d_grid, rgb_grid,
                        gravity_view=gravs[ci], jpeg_quality=jpeg_quality)
                    t_cam = t_master + cam["sync_delay_usec"] * 1e-6
                    frames_all.append((t_cam, payload))
                    if ci == 0:
                        frames_k0.append((t_cam, payload))
                        k0_in += st["in_pixels"]
                        k0_out += st["out_pixels"]
                        k0_fly += st["flying_pixels"]
                        k0_drop += st["dropped_pixels"]

            synth_info = {
                "synthetic": True,
                "generator": "scripts/generate_turnaround.py",
                "color_pattern": color_pattern,
                "turnaround_frames": int(n_frames),
                "fps": float(fps),
                "noise_scale": float(noise_scale),
                "dropout_rate": float(dropout_rate),
                "seed": int(seed),
                "tof_stats": {
                    "in_pixels": tot_in,
                    "out_pixels": tot_out,
                    "flying_pixels": tot_fly,
                    "dropped_pixels": tot_drop,
                    "dropped_frac": round(tot_drop / max(1, tot_in), 4),
                    "flying_frac": round(tot_fly / max(1, tot_out), 4),
                    "raycast": rc_stats,
                },
            }
            meta, cpr_p, json_p, skel_p = write_cpr2_take(
                out_dir, take_id,
                name or ("Synthetic 360 Turnaround (%d-cam)" % cameras),
                frames_all, calibs, rig_poses,
                skel_samples=skel_samples, fps=fps,
                extra_meta={"synthetic_meta": synth_info})
            result["takes"][take_id] = {
                "meta": meta, "cpr": cpr_p, "json": json_p, "skel": skel_p,
            }

            if also_1cam_id and cameras == 3:
                cal1, rig1, _ = build_sensor_calibs_and_rig(cams[:1])
                synth_info_1 = dict(synth_info, cameras=1, tof_stats={
                    "in_pixels": k0_in,
                    "out_pixels": k0_out,
                    "flying_pixels": k0_fly,
                    "dropped_pixels": k0_drop,
                    "dropped_frac": round(k0_drop / max(1, k0_in), 4),
                    "flying_frac": round(k0_fly / max(1, k0_out), 4),
                })
                meta1, cpr1, json1, skel1 = write_cpr2_take(
                    out_dir, also_1cam_id,
                    "Synthetic 360 Turnaround (1-cam K0)",
                    frames_k0, cal1, rig1,
                    skel_samples=skel_samples, fps=fps,
                    extra_meta={"synthetic_meta": synth_info_1})
                result["takes"][also_1cam_id] = {
                    "meta": meta1, "cpr": cpr1, "json": json1, "skel": skel1,
                }

        if gt_out:
            result["gt"] = generate_ground_truth(
                gt_out, rig, cams_all, raycast_exe,
                color_pattern=color_pattern, pose_names=gt_poses,
                gt_width=gt_width, gt_height=gt_height,
                noise_scale=noise_scale, dropout_rate=dropout_rate, seed=seed,
                include_face_joints=include_face_joints, sim_dir=sim_dir)

    result["elapsed_s"] = round(time.monotonic() - t0, 3)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generate a realistic synthetic 360-deg Azure Kinect "
                    "turnaround CPR2 take (and optional GT / walk skeletons).")
    ap.add_argument("--out-dir", default="recordings",
                    help="output directory for .cpr/.json/.skel.json "
                         "(pass '' to skip take generation)")
    ap.add_argument("--take-id", default=None,
                    help="take id (default: synth-turnaround-<N>cam)")
    ap.add_argument("--name", default=None, help="human-readable take name")
    ap.add_argument("--cameras", type=int, default=3, choices=(1, 3),
                    help="number of Kinect cameras (1 = K0 only, 3 = K0..K2)")
    ap.add_argument("--also-1cam-id", default=None,
                    help="when --cameras 3, also emit a K0-only take with this id")
    ap.add_argument("--frames", type=int, default=48,
                    help="number of turnaround frames across 360 deg (default 48)")
    ap.add_argument("--fps", type=float, default=12.0,
                    help="turnaround capture cadence in Hz (default 12.0 -> 4 s)")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="ToF axial noise & flying-pixel scale (0 = clean)")
    ap.add_argument("--dropout-rate", type=float, default=0.03,
                    help="extra grazing + patch ToF dropout fraction (0..0.5)")
    ap.add_argument("--color-pattern", default="mannequin",
                    choices=("mannequin", "textured"),
                    help="mannequin (matches walk K4AS) or textured (asymmetric)")
    ap.add_argument("--jpeg-quality", type=int, default=90,
                    help="CPV4 cropped JPEG quality (0 = raw RGB)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed")
    ap.add_argument("--include-face-joints", action="store_true",
                    help="also emit COCO-17 joints 1..4 (eyes/ears)")
    ap.add_argument("--sim-dir", default=DEFAULT_SIM_DIR,
                    help="read-only path to kinect_hologram_sim")
    ap.add_argument("--glb", default=None, help="optional override path to Xbot.glb")
    ap.add_argument("--gt-out", default=None,
                    help="optional output directory for clean GT clouds & views")
    ap.add_argument("--gt-poses", default=",".join(DEFAULT_GT_POSES),
                    help="comma-separated held-out pose specs for --gt-out")
    ap.add_argument("--gt-width", type=int, default=320)
    ap.add_argument("--gt-height", type=int, default=384)
    ap.add_argument("--walk-skeletons-out", default=None,
                    help="optional path to write walk_skeletons.json (frames 0..31)")
    args = ap.parse_args(argv)

    take_id = args.take_id or ("synth-turnaround-%dcam" % args.cameras)
    out_dir = args.out_dir if args.out_dir else None
    gt_poses = [p.strip() for p in args.gt_poses.split(",") if p.strip()]
    res = generate_turnaround(
        out_dir=out_dir,
        take_id=take_id,
        name=args.name,
        cameras=args.cameras,
        n_frames=args.frames,
        fps=args.fps,
        noise_scale=args.noise_scale,
        dropout_rate=args.dropout_rate,
        color_pattern=args.color_pattern,
        jpeg_quality=args.jpeg_quality,
        seed=args.seed,
        include_face_joints=args.include_face_joints,
        sim_dir=args.sim_dir,
        glb_path=args.glb,
        gt_out=args.gt_out,
        gt_poses=gt_poses,
        gt_width=args.gt_width,
        gt_height=args.gt_height,
        walk_skeletons_out=args.walk_skeletons_out,
        also_1cam_id=args.also_1cam_id,
    )
    for tid, info in res["takes"].items():
        m = info["meta"]
        st = m.get("synthetic_meta", {}).get("tof_stats", {})
        print("[turnaround] %s: %d CPV4 frames, %.2f s, %.2f MB, "
              "sensors=%s, drop=%.1f%%, fly=%.2f%% -> %s"
              % (tid, m["frames"], m["duration"], m["bytes"] / 1e6,
                 m["sensors"], 100.0 * st.get("dropped_frac", 0.0),
                 100.0 * st.get("flying_frac", 0.0), info["cpr"]))
    if "gt" in res:
        g = res["gt"]
        print("[turnaround] GT (%s): canonical=%d pts, %d poses x %d views -> %s"
              % (g["color_pattern"], g["canonical_surface_points"],
                 len(g["poses"]), len(g["views"]), args.gt_out))
    if args.walk_skeletons_out:
        print("[turnaround] walk skeletons -> %s" % args.walk_skeletons_out)
    print("[turnaround] done in %.2f s" % res["elapsed_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
