"""Local USB Azure Kinect supervisor for `central.preview_server`.

Provides seamless, zero-config parity between locally USB-attached Azure
Kinects (e.g. plugged straight into the Windows/Linux relay PC) and remote
Ethernet Jetson nodes:
  - Auto-discovers locally attached USB Azure Kinects via `node.k4a_ctypes`
    and watches for hotplug reconnects without restarting `preview_server`.
  - Assigns stable, persistent `serial -> sensor_id` mappings in
    `usb_sensors.json` (avoiding IDs already occupied by Ethernet nodes or
    `rig_calib.json`, so adding a 4th USB Kinect to K0..K2 deterministically
    assigns and remembers `K3`).
  - Launches `node.kinect_node` with full Jetson Orin capture parity
    (1536P color, 4 workers, `--sync auto`, `--rotation auto`, `--local-usb`,
    and MoveNet Thunder skeleton tracking when `models/movenet.onnx` +
    `onnxruntime` are present).
  - Acts like `systemd` on the Jetsons: cleanly relaunches the USB node
    after `node_admin restart`, `Sync Restart Rig`, or temporary USB glitches,
    and tears down all child processes on server shutdown.
"""

import json
import os
import subprocess
import sys
import threading
import time

from node import k4a_ctypes


def _load_json_dict(path):
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_json_dict(path, data):
    if not path:
        return
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _pose_ready(model_path):
    if not model_path or not os.path.isfile(model_path):
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def pick_stable_sensor_id(serial, serial_map, reserved_ids, explicit_id=None):
    """Return a deterministic sensor_id for `serial`, persisting new mappings
    into `serial_map` in place."""
    if explicit_id is not None:
        sid = int(explicit_id)
        if serial:
            serial_map[str(serial)] = sid
        return sid
    if serial and str(serial) in serial_map:
        return int(serial_map[str(serial)])
    used = set(int(v) for v in serial_map.values())
    used.update(int(x) for x in reserved_ids)
    sid = 0
    while sid in used:
        sid += 1
    if serial:
        serial_map[str(serial)] = sid
    return sid


class LocalUsbSupervisor(object):
    """Discover, launch, and supervise local USB Azure Kinect node process(es)."""

    def __init__(self, node_port, rig_calib_path=None, usb_map_path=None,
                 explicit_sensor_id=None, sync_mode="auto", sub_delay_us=0,
                 color_resolution="1536P", workers=4, pose_model="models/movenet.onnx",
                 reserved_sensors_fn=None, poll_interval=3.0,
                 restart_delay=0.6, crash_backoff=3.0):
        self.node_port = int(node_port)
        self.rig_calib_path = rig_calib_path
        if usb_map_path is not None:
            self.usb_map_path = usb_map_path
        elif rig_calib_path:
            self.usb_map_path = os.path.join(
                os.path.dirname(os.path.abspath(rig_calib_path)),
                "usb_sensors.json",
            )
        else:
            self.usb_map_path = os.path.abspath("usb_sensors.json")
        self.explicit_sensor_id = explicit_sensor_id
        self.sync_mode = sync_mode or "auto"
        self.sub_delay_us = int(sub_delay_us or 0)
        self.color_resolution = color_resolution or "1536P"
        self.workers = max(1, int(workers or 4))
        self.pose_model = pose_model
        self.reserved_sensors_fn = reserved_sensors_fn
        self.poll_interval = max(0.5, float(poll_interval))
        self.restart_delay = max(0.2, float(restart_delay))
        self.crash_backoff = max(1.0, float(crash_backoff))

        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._serial_map = _load_json_dict(self.usb_map_path)
        # serial -> {"sid": int, "device_id": int, "proc": Popen,
        #            "started_at": float, "next_launch": float}
        self._managed = {}
        self._next_usb_scan = 0.0
        self._thread = None

    def managed_sensor_ids(self):
        with self._lock:
            return set(int(v["sid"]) for v in self._managed.values())

    def _reserved_ids(self):
        ids = set()
        if self.rig_calib_path:
            rc = _load_json_dict(self.rig_calib_path)
            sensors = rc.get("sensors") if isinstance(rc, dict) else None
            if isinstance(sensors, dict):
                for k in sensors:
                    try:
                        ids.add(int(k))
                    except (TypeError, ValueError):
                        pass
        if callable(self.reserved_sensors_fn):
            try:
                for sid in self.reserved_sensors_fn():
                    ids.add(int(sid))
            except Exception:
                pass
        with self._lock:
            for entry in self._managed.values():
                ids.add(int(entry["sid"]))
        return ids

    def _build_node_cmd(self, sid, device_id, serial):
        cmd = [
            sys.executable, "-u", "-m", "node.kinect_node",
            "--host", "127.0.0.1",
            "--port", str(self.node_port),
            "--sensor", str(int(sid)),
            "--device-id", str(int(device_id)),
            "--local-usb",
            "--color-resolution", str(self.color_resolution),
            "--workers", str(self.workers),
            "--sync", str(self.sync_mode),
            "--rotation", "auto",
            "--frames", "0",
        ]
        if serial:
            cmd.extend(["--device-serial", str(serial)])
        if self.sub_delay_us > 0:
            cmd.extend(["--sub-delay-us", str(self.sub_delay_us)])
        if _pose_ready(self.pose_model):
            cmd.extend([
                "--pose-model", str(self.pose_model),
                "--pose-joints", "full",
            ])
        return cmd

    def _pump_output(self, sid, proc):
        prefix = "[usb K%d] " % int(sid)
        try:
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                text = line.rstrip("\r\n")
                if text:
                    print(prefix + text, flush=True)
        except Exception:
            pass

    def _spawn_entry(self, key, sid, device_id, serial):
        cmd = self._build_node_cmd(sid, device_id, serial)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        dll_dir = k4a_ctypes.find_k4a_dll_dir()
        if dll_dir and not env.get("K4A_DLL_DIR"):
            env["K4A_DLL_DIR"] = dll_dir
        print("[preview] local USB: starting K%d (serial=%s, device=%d, sync=%s, %s)"
              % (sid, serial or "unknown", device_id, self.sync_mode,
                 self.color_resolution), flush=True)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            env=env,
        )
        t = threading.Thread(target=self._pump_output, args=(sid, proc), daemon=True)
        t.start()
        return {
            "sid": int(sid),
            "device_id": int(device_id),
            "serial": serial,
            "proc": proc,
            "started_at": time.monotonic(),
            "next_launch": 0.0,
        }

    def _scan_and_supervise_once(self):
        now = time.monotonic()
        # 1. Reap exited children and schedule restart (fast for intentional
        #    admin restart rc==0/42, backed off for rapid crash loops).
        to_relaunch = []
        running_count = 0
        with self._lock:
            for key, entry in list(self._managed.items()):
                proc = entry.get("proc")
                if proc is not None:
                    rc = proc.poll()
                    if rc is not None:
                        uptime = now - float(entry.get("started_at", now))
                        entry["proc"] = None
                        if rc in (0, 42) or uptime >= 5.0:
                            delay = self.restart_delay
                        else:
                            delay = self.crash_backoff
                        entry["next_launch"] = now + delay
                        print("[preview] local USB: K%d exited (rc=%d, up=%.1fs) -- "
                              "relaunching in %.1fs if attached"
                              % (entry["sid"], rc, uptime, delay), flush=True)
                    else:
                        running_count += 1
                if entry.get("proc") is None and now >= float(entry.get("next_launch", 0.0)):
                    to_relaunch.append(key)

        # 2. Avoid USB probe chatter while all attached Kinects are already
        #    streaming. Only scan USB when a relaunch is due or every
        #    `poll_interval` seconds for hotplug detection.
        if not to_relaunch and now < self._next_usb_scan:
            return
        self._next_usb_scan = now + self.poll_interval

        installed = k4a_ctypes.installed_count()
        if installed <= 0:
            # All USB Kinects unplugged — clear pending relaunches until replugged.
            with self._lock:
                for key in list(self._managed.keys()):
                    if self._managed[key].get("proc") is None:
                        del self._managed[key]
            return

        if not to_relaunch and installed <= running_count:
            return

        devices = k4a_ctypes.list_devices()
        free_devs = [d for d in devices if not d.get("busy")]

        # 3. Relaunch any stopped managed device whose serial is now free on USB.
        for key in to_relaunch:
            if self._stop_evt.is_set():
                return
            with self._lock:
                entry = self._managed.get(key)
            if entry is None or entry.get("proc") is not None:
                continue
            want_serial = entry.get("serial")
            match = None
            for d in free_devs:
                if want_serial and d.get("serial") == want_serial:
                    match = d
                    break
            if match is None and not want_serial and free_devs:
                match = free_devs[0]
            if match is None:
                # Still unplugged (or busy); back off next check
                with self._lock:
                    if key in self._managed:
                        self._managed[key]["next_launch"] = time.monotonic() + self.poll_interval
                continue
            free_devs.remove(match)
            new_entry = self._spawn_entry(key, entry["sid"], match["device_id"], match.get("serial"))
            with self._lock:
                self._managed[key] = new_entry

        # 4. Launch any newly discovered (hotplugged) free USB Kinect.
        for d in free_devs:
            if self._stop_evt.is_set():
                return
            serial = d.get("serial") or ("usb-%d" % int(d["device_id"]))
            with self._lock:
                if serial in self._managed:
                    continue
            explicit = (self.explicit_sensor_id
                        if (self.explicit_sensor_id is not None and not self._managed)
                        else None)
            sid = pick_stable_sensor_id(
                serial, self._serial_map, self._reserved_ids(), explicit_id=explicit)
            _save_json_dict(self.usb_map_path, self._serial_map)
            entry = self._spawn_entry(serial, sid, d["device_id"], d.get("serial"))
            with self._lock:
                self._managed[serial] = entry

    def _run_loop(self):
        if not k4a_ctypes.is_available():
            return
        while not self._stop_evt.is_set():
            try:
                self._scan_and_supervise_once()
            except Exception as exc:
                print("[preview] local USB supervisor error: %s" % exc, flush=True)
            # Wake frequently while a child is scheduled for fast restart,
            # otherwise sleep poll_interval.
            wait_s = self.poll_interval
            now = time.monotonic()
            with self._lock:
                for entry in self._managed.values():
                    if entry.get("proc") is None:
                        rem = float(entry.get("next_launch", now)) - now
                        wait_s = min(wait_s, max(0.15, rem))
                    else:
                        wait_s = min(wait_s, 0.25)
            self._stop_evt.wait(wait_s)

    def start(self):
        if self._thread is not None:
            return False
        if not k4a_ctypes.is_available():
            return False
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop_evt.set()
        with self._lock:
            procs = [e.get("proc") for e in self._managed.values() if e.get("proc") is not None]
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in procs:
            try:
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
