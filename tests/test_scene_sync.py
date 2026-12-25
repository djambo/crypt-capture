"""
SceneBundler (relay scene-coherent broadcast) behaviour.

The bundler holds each sensor's freshest finished frame and releases ALL
sensors' frames together, so the multi-camera body refreshes as one unit in
the viewer. Barrier-with-timeout semantics:

  - a bundle flushes the moment every ACTIVE sensor has contributed
    (no added latency beyond the cameras' own phase spread);
  - a missing/stalled sensor only delays a bundle up to `timeout`;
  - a newer frame from the same sensor overwrites its pending slot
    (freshness beats completeness);
  - a single-sensor rig flushes immediately per frame (old behaviour);
  - a sensor silent for ACTIVE_TTL drops out of the barrier.
"""

import threading
import time

from central.preview_server import SceneBundler


class _Collector(object):
    def __init__(self):
        self.bundles = []
        self.event = threading.Event()

    def __call__(self, items):
        self.bundles.append(items)
        self.event.set()

    def wait(self, n, timeout=2.0):
        deadline = time.monotonic() + timeout
        while len(self.bundles) < n and time.monotonic() < deadline:
            self.event.wait(0.05)
            self.event.clear()
        return len(self.bundles) >= n


def test_complete_bundle_flushes_before_timeout():
    got = _Collector()
    b = SceneBundler(got, timeout=0.5)      # long timeout: must NOT be the trigger
    try:
        t0 = time.monotonic()
        b.add(0, b"f0", 100)
        b.add(1, b"f1", 200)
        b.add(2, b"f2", 300)
        assert got.wait(1), "complete bundle never flushed"
        took = time.monotonic() - t0
        assert took < 0.4, "flush waited for the timeout (%.3fs) despite " \
                           "being complete" % took
        (bundle,) = got.bundles
        assert [sid for sid, _ in bundle] == [0, 1, 2]
        assert [p for _, p in bundle] == [b"f0", b"f1", b"f2"]
    finally:
        b.close()


def test_missing_sensor_flushes_at_timeout():
    got = _Collector()
    b = SceneBundler(got, timeout=0.15)
    try:
        # Register three active sensors with a first complete bundle.
        for sid in (0, 1, 2):
            b.add(sid, b"x", 0)
        assert got.wait(1)
        # Next round: sensor 2 never delivers.
        t0 = time.monotonic()
        b.add(0, b"a", 0)
        b.add(1, b"b", 0)
        assert got.wait(2), "incomplete bundle never timed out"
        took = time.monotonic() - t0
        assert took >= 0.1, "flushed before the timeout despite missing sensor"
        assert [sid for sid, _ in got.bundles[1]] == [0, 1]
    finally:
        b.close()


def test_newer_frame_overwrites_pending():
    got = _Collector()
    b = SceneBundler(got, timeout=0.15)
    try:
        for sid in (0, 1):
            b.add(sid, b"x", 0)
        assert got.wait(1)
        # Sensor 0 delivers twice while sensor 1 stays silent: the second
        # frame supersedes the first, and the timeout flush carries only it.
        b.add(0, b"old", 0)
        b.add(0, b"new", 0)
        assert got.wait(2)
        assert got.bundles[1] == [(0, b"new")]
    finally:
        b.close()


def test_single_sensor_flushes_immediately():
    got = _Collector()
    b = SceneBundler(got, timeout=0.5)
    try:
        for i in range(3):
            t0 = time.monotonic()
            b.add(0, ("f%d" % i).encode(), i)
            assert got.wait(i + 1), "single-sensor frame stuck in bundler"
            assert time.monotonic() - t0 < 0.4
        assert [bun[0][1] for bun in got.bundles] == [b"f0", b"f1", b"f2"]
    finally:
        b.close()


def test_dead_sensor_leaves_barrier():
    got = _Collector()
    b = SceneBundler(got, timeout=0.15)
    b.ACTIVE_TTL = 0.3                     # fast decay for the test
    try:
        for sid in (0, 1):
            b.add(sid, b"x", 0)
        assert got.wait(1)
        time.sleep(0.4)                    # sensor 1 goes silent past the TTL
        t0 = time.monotonic()
        b.add(0, b"solo", 0)
        assert got.wait(2)
        took = time.monotonic() - t0
        assert took < 0.1, "dead sensor still held the barrier (%.3fs)" % took
        assert got.bundles[1] == [(0, b"solo")]
    finally:
        b.close()


def test_frame_id_prevents_phase_lock_after_late_sensor():
    """A single delayed sensor frame past timeout must be dropped when it
    arrives late instead of permanently phase-locking subsequent bundles to a
    1-frame cross-camera skew."""
    got = _Collector()
    b = SceneBundler(got, timeout=0.04)
    try:
        # Synchronized start on fid=10.
        for sid in (0, 1, 2):
            b.add(sid, 10, 10_000_000_000, frame_id=10)
        assert got.wait(1)
        assert {s: p for s, p in got.bundles[0]} == {0: 10, 1: 10, 2: 10}

        # fid=11: sensor 2 misses timeout -> {0, 1} flush on timeout.
        b.add(0, 11, 10_033_333_333, frame_id=11)
        b.add(1, 11, 10_033_333_333, frame_id=11)
        assert got.wait(2)
        assert {s: p for s, p in got.bundles[1]} == {0: 11, 1: 11}

        # Sensor 2's late fid=11 arrives AFTER bundle 11 flushed -> must drop!
        b.add(2, 11, 10_033_333_333, frame_id=11)
        time.sleep(0.005)

        # fid=12..15 arrive normally -> every bundle must be perfectly aligned!
        for fid in range(12, 16):
            cap = 10_000_000_000 + (fid - 10) * 33_333_333
            b.add(0, fid, cap, frame_id=fid)
            b.add(1, fid, cap, frame_id=fid)
            b.add(2, fid, cap, frame_id=fid)
            assert got.wait(len(got.bundles) + 1)
            fids = {s: p for s, p in got.bundles[-1]}
            assert fids == {0: fid, 1: fid, 2: fid}, \
                "phase-lock skew on fid=%d: %r" % (fid, fids)
    finally:
        b.close()


def test_capture_ns_fallback_when_frame_ids_diverge():
    """Un-updated/mixed nodes with independent local frame_id counters
    (e.g. 5000 vs 10) must fall back to +/-16 ms capture_ns bucketing and
    still prevent permanent 1-frame phase lock."""
    got = _Collector()
    b = SceneBundler(got, timeout=0.04)
    try:
        base_ns = 1_700_000_000_000_000_000
        # Bundle 0: divergent frame_ids (5000, 10, 800), synced capture_ns.
        b.add(0, "t0", base_ns, frame_id=5000)
        b.add(1, "t0", base_ns + 2_000_000, frame_id=10)
        b.add(2, "t0", base_ns + 4_000_000, frame_id=800)
        assert got.wait(1)
        assert {s: p for s, p in got.bundles[0]} == {0: "t0", 1: "t0", 2: "t0"}

        # Bundle 1 (t + 33.3ms): sensor 2 misses timeout.
        t1 = base_ns + 33_333_333
        b.add(0, "t1", t1, frame_id=5001)
        b.add(1, "t1", t1 + 1_000_000, frame_id=11)
        assert got.wait(2)
        assert {s: p for s, p in got.bundles[1]} == {0: "t1", 1: "t1"}

        # Late t1 from sensor 2 arrives after bundle 1 flushed -> dropped!
        b.add(2, "t1", t1 + 3_000_000, frame_id=801)
        time.sleep(0.005)

        # Bundle 2 (t + 66.6ms): all 3 arrive -> must match t2 with zero skew!
        t2 = base_ns + 66_666_666
        b.add(0, "t2", t2, frame_id=5002)
        b.add(1, "t2", t2 + 2_000_000, frame_id=12)
        b.add(2, "t2", t2 + 4_000_000, frame_id=802)
        assert got.wait(3)
        assert {s: p for s, p in got.bundles[2]} == {0: "t2", 1: "t2", 2: "t2"}, \
            got.bundles[2]
    finally:
        b.close()


def test_unsynced_wall_clocks_fall_back_to_latest_barrier():
    """Nodes with 200 ms wall-clock offset (no PTP/NTP sync) must NOT enter
    +/-16 ms cap mode and drop the slower-clock sensor; they must fall back to
    latest-slot barrier mode and flush complete multi-sensor bundles."""
    got = _Collector()
    b = SceneBundler(got, timeout=0.15)
    try:
        base_ns = 1_700_000_000_000_000_000
        for i in range(3):
            t0 = base_ns + i * 33_333_333
            # Sensor 0 clock is 200 ms behind sensor 2 clock!
            b.add(0, f"k0_{i}", t0 - 200_000_000, frame_id=100 + i)
            b.add(2, f"k2_{i}", t0, frame_id=5000 + i)
            assert got.wait(i + 1), f"bundle {i} stuck with 200 ms clock skew"
            assert {s: p for s, p in got.bundles[-1]} == {0: f"k0_{i}", 2: f"k2_{i}"}
        assert b._stat["late_dropped"] == 0, "must not drop frames on unsynced clocks"
    finally:
        b.close()


def test_skewed_frame_ids_fall_back_instead_of_starving():
    """If cameras have a small constant frame_id offset (e.g. NTP clock offset
    crossing the 16.7 ms rounding boundary so K0 stamps N+1, K1 stamps N, K2
    stamps N-1 at the same wall instant), SceneBundler must NOT starve K1/K2
    at 0% complete in 'fid' mode; it must fall back and emit complete 3-sensor
    bundles."""
    got = _Collector()
    b = SceneBundler(got, timeout=0.04)
    try:
        base_ns = 1_700_000_000_000_000_000
        # Stream 18 frames where K0/K1/K2 arrive together every 33ms, but their
        # frame_ids differ by +/-1 (within FID_SYNC_MAX_DIFF=8) and clocks are
        # skewed by +/-35ms (outside +/-16ms cap window).
        for i in range(18):
            t_cap = base_ns + i * 33_333_333
            b.add(0, f"k0_{i}", t_cap + 35_000_000, frame_id=1000 + i + 1)
            b.add(1, f"k1_{i}", t_cap,              frame_id=1000 + i)
            b.add(2, f"k2_{i}", t_cap - 35_000_000, frame_id=1000 + i - 1)
            time.sleep(0.036)
        assert got.wait(8), "bundles stalled"
        tail = got.bundles[-5:]
        complete = [bun for bun in tail if len(bun) == 3]
        assert len(complete) >= 4, (
            "expected complete 3-sensor bundles after fid skew fallback, got: %r"
            % (tail,))
    finally:
        b.close()


if __name__ == "__main__":
    test_complete_bundle_flushes_before_timeout()
    test_missing_sensor_flushes_at_timeout()
    test_newer_frame_overwrites_pending()
    test_single_sensor_flushes_immediately()
    test_dead_sensor_leaves_barrier()
    test_frame_id_prevents_phase_lock_after_late_sensor()
    test_capture_ns_fallback_when_frame_ids_diverge()
    test_unsynced_wall_clocks_fall_back_to_latest_barrier()
    test_skewed_frame_ids_fall_back_instead_of_starving()
    print("scene sync OK")
