"""
Launch a local live-preview relay + N simulated K4AS walking-human nodes.

Generates a crypt-capture `rig_calib.json` from a K4AS `calibration.json`
(`R_rig = R_d2w @ diag(1, -1, -1)`, `t_rig = t_d2w`), starts
`central.preview_server`, waits for its node-ingest TCP port, and spawns
`--sensors` `node.sim_node --k4as ...` subprocesses. Cleanly terminates all
children on SIGINT/SIGTERM.

Run:
    python3 scripts/run_k4as_live.py --no-discovery --skeleton
    python3 scripts/run_k4as_live.py --ws-port 8080 --tcp-port 9000 --with-floor
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from central import calibration
from node import sim_node


def write_rig_calib(calib_path, out_path, num_sensors=None):
    """Build a crypt-capture rig_calib.json from a K4AS calibration.json."""
    with open(calib_path, "r", encoding="utf-8") as f:
        calib_data = json.load(f)
    sol = sim_node.k4as_calib_to_rig(calib_data, num_sensors=num_sensors)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    calibration.save_rig_calib(out_path, sol, tier="fine", ref=0)
    return sol


def _wait_for_port(host, port, proc, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _terminate_procs(procs, timeout=3.0):
    alive = [p for p in procs if p is not None and p.poll() is None]
    for p in alive:
        try:
            p.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    for p in alive:
        rem = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
            except OSError:
                pass
            try:
                p.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass


def main(argv=None):
    default_k4as = os.path.join(REPO_ROOT, "web", "data",
                                "walk_nfov_unbinned.k4as.gz")
    default_calib = os.path.join(REPO_ROOT, "web", "data", "calibration.json")

    ap = argparse.ArgumentParser(
        description="Run preview_server + K4AS-replaying sim_node processes")
    ap.add_argument("--ws-host", default="0.0.0.0")
    ap.add_argument("--ws-port", type=int, default=8080)
    ap.add_argument("--node-host", default="127.0.0.1")
    ap.add_argument("--tcp-port", type=int, default=9000)
    ap.add_argument("--wire", default="cpv4",
                    choices=("cpv1", "cpv2", "cpv3", "cpv4"))
    ap.add_argument("--sensors", type=int, default=3,
                    help="number of sim_node processes (wraps cam = sid %% n_cams)")
    ap.add_argument("--k4as", default=default_k4as,
                    help="path to K4AS v1 dataset (.k4as or .k4as.gz)")
    ap.add_argument("--k4as-calib", default=default_calib,
                    help="path to K4AS calibration.json")
    ap.add_argument("--rig-calib", default=None,
                    help="output rig_calib.json path (default: temp file)")
    ap.add_argument("--recordings-dir", default="recordings")
    ap.add_argument("--web-dir", default=None,
                    help="optional override for preview_server --web-dir")
    ap.add_argument("--demo-dir", default=None,
                    help="optional override for preview_server --demo-dir")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--skeleton", action="store_true",
                    help="stream CPOS skeleton keypoints from calibration.json")
    ap.add_argument("--with-floor", action="store_true",
                    help="include synthetic y=0 floor plane until capture_bg")
    ap.add_argument("--no-discovery", action="store_true",
                    help="disable relay UDP LAN discovery responder")
    ap.add_argument("--temporal-denoise", action="store_true",
                    help="keep relay One-Euro temporal depth denoise enabled "
                         "(off by default for clean synthetic K4AS replay)")
    args = ap.parse_args(argv)

    if args.sensors < 1:
        ap.error("--sensors must be >= 1")
    if not os.path.isfile(args.k4as):
        ap.error("K4AS dataset not found: %s" % args.k4as)
    if not os.path.isfile(args.k4as_calib):
        ap.error("K4AS calibration.json not found: %s" % args.k4as_calib)

    tmp_dir = None
    rig_path = os.path.abspath(args.rig_calib) if args.rig_calib else None
    if not rig_path:
        tmp_dir = tempfile.mkdtemp(prefix="crypt_k4as_")
        rig_path = os.path.join(tmp_dir, "rig_calib.json")

    stop = {"flag": False}

    def _on_signal(signum, _frame):
        stop["flag"] = True

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)

    relay = None
    nodes = []
    rc = 0
    try:
        write_rig_calib(args.k4as_calib, rig_path, num_sensors=args.sensors)
        print("[k4as-live] wrote rig calib (%d sensors) -> %s"
              % (args.sensors, rig_path), flush=True)

        relay_cmd = [
            sys.executable, "-m", "central.preview_server",
            "--node-host", args.node_host,
            "--node-port", str(args.tcp_port),
            "--ws-host", args.ws_host,
            "--ws-port", str(args.ws_port),
            "--wire", args.wire,
            "--rig-calib", rig_path,
            "--recordings-dir", os.path.abspath(args.recordings_dir),
        ]
        if args.web_dir is not None:
            relay_cmd += ["--web-dir",
                          os.path.abspath(args.web_dir) if args.web_dir else ""]
        if args.demo_dir is not None:
            relay_cmd += ["--demo-dir",
                          os.path.abspath(args.demo_dir) if args.demo_dir else ""]
        if args.no_discovery:
            relay_cmd.append("--no-discovery")
        if not args.temporal_denoise:
            relay_cmd.append("--no-temporal-denoise")

        relay = subprocess.Popen(relay_cmd, cwd=REPO_ROOT)
        connect_host = ("127.0.0.1" if args.node_host in ("0.0.0.0", "")
                        else args.node_host)
        if not _wait_for_port(connect_host, args.tcp_port, relay, timeout=10.0):
            print("[k4as-live] relay failed to open tcp:%d" % args.tcp_port,
                  file=sys.stderr, flush=True)
            rc = relay.returncode if relay.returncode is not None else 1
            return rc

        for sid in range(args.sensors):
            node_cmd = [
                sys.executable, "-m", "node.sim_node",
                "--host", connect_host,
                "--port", str(args.tcp_port),
                "--sensor", str(sid),
                "--frames", "0",
                "--fps", str(args.fps),
                "--k4as", os.path.abspath(args.k4as),
                "--k4as-calib", os.path.abspath(args.k4as_calib),
            ]
            if args.skeleton:
                node_cmd.append("--skeleton")
            if args.with_floor:
                node_cmd.append("--with-floor")
            nodes.append((sid, subprocess.Popen(node_cmd, cwd=REPO_ROOT)))

        print("[k4as-live] running: ws://127.0.0.1:%d/ (%d sensors, wire=%s, "
              "fps=%.1f)" % (args.ws_port, args.sensors, args.wire, args.fps),
              flush=True)

        reported_dead = set()
        while not stop["flag"]:
            r_code = relay.poll()
            if r_code is not None:
                print("[k4as-live] relay exited with code %d" % r_code,
                      file=sys.stderr, flush=True)
                rc = r_code
                break
            for sid, proc in nodes:
                if sid not in reported_dead and proc.poll() is not None:
                    reported_dead.add(sid)
                    print("[k4as-live] sensor %d exited (code %d)"
                          % (sid, proc.returncode), flush=True)
            time.sleep(0.2)
    finally:
        _terminate_procs([p for _, p in nodes])
        _terminate_procs([relay])
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
