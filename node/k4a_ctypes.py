"""Pure-ctypes drop-in `pyk4a` backend for Microsoft Azure Kinect SDK 1.4.x.

Lets `node/kinect_node.py` run natively on Windows (and Linux without a
compiled `pyk4a` C++ extension) directly against Microsoft's official
`k4a.dll` + `depthengine_2_0.dll` with zero compiler dependencies and
full API parity: depth, 1536P color, IR, transformed depth/color/IR,
factory intrinsics/distortion/extrinsics, 1.6 kHz IMU, hardware sync
jack sensing, and live color-camera controls.

Kept Python-3.6-safe like all modules in `node/`.
"""

import ctypes
import ctypes.util
import glob
import os
import sys

import numpy as np


# --- Enumerations (matching k4atypes.h & pyk4a) ----------------------------

class DepthMode(object):
    OFF = 0
    NFOV_2X2BINNED = 1
    NFOV_UNBINNED = 2
    WFOV_2X2BINNED = 3
    WFOV_UNBINNED = 4
    PASSIVE_IR = 5


class ColorResolution(object):
    OFF = 0
    RES_720P = 1
    RES_1080P = 2
    RES_1440P = 3
    RES_1536P = 4
    RES_2160P = 5
    RES_3072P = 6


class ImageFormat(object):
    COLOR_MJPG = 0
    COLOR_NV12 = 1
    COLOR_YUY2 = 2
    COLOR_BGRA32 = 3
    DEPTH16 = 4
    IR16 = 5
    CUSTOM8 = 6
    CUSTOM16 = 7
    CUSTOM = 8


class FPS(object):
    FPS_5 = 0
    FPS_15 = 1
    FPS_30 = 2


class WiredSyncMode(object):
    STANDALONE = 0
    MASTER = 1
    SUBORDINATE = 2


class CalibrationType(object):
    UNKNOWN = -1
    DEPTH = 0
    COLOR = 1
    GYRO = 2
    ACCEL = 3


class ColorControlCommand(object):
    EXPOSURE_TIME_ABSOLUTE = 0
    AUTO_EXPOSURE_PRIORITY = 1
    BRIGHTNESS = 2
    CONTRAST = 3
    SATURATION = 4
    SHARPNESS = 5
    WHITEBALANCE = 6
    BACKLIGHT_COMPENSATION = 7
    GAIN = 8
    POWERLINE_FREQUENCY = 9


class ColorControlMode(object):
    AUTO = 0
    MANUAL = 1


_K4A_RESULT_SUCCEEDED = 0
_K4A_WAIT_RESULT_SUCCEEDED = 0
_K4A_WAIT_RESULT_TIMEOUT = 2
_K4A_BUFFER_RESULT_SUCCEEDED = 0
_K4A_BUFFER_RESULT_TOO_SMALL = 2
_K4A_INTERP_NEAREST = 0


class K4AException(RuntimeError):
    pass


class K4ATimeoutException(TimeoutError):
    pass


# --- C Structures (exact match to Microsoft k4atypes.h 1.4.1) --------------

class _DeviceConfigStruct(ctypes.Structure):
    _fields_ = [
        ("color_format", ctypes.c_int),
        ("color_resolution", ctypes.c_int),
        ("depth_mode", ctypes.c_int),
        ("camera_fps", ctypes.c_int),
        ("synchronized_images_only", ctypes.c_bool),
        ("depth_delay_off_color_usec", ctypes.c_int32),
        ("wired_sync_mode", ctypes.c_int),
        ("subordinate_delay_off_master_usec", ctypes.c_uint32),
        ("disable_streaming_indicator", ctypes.c_bool),
    ]


class _ExtrinsicsStruct(ctypes.Structure):
    _fields_ = [
        ("rotation", ctypes.c_float * 9),
        ("translation", ctypes.c_float * 3),
    ]


class _IntrinsicParamsStruct(ctypes.Structure):
    _fields_ = [
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("k1", ctypes.c_float),
        ("k2", ctypes.c_float),
        ("k3", ctypes.c_float),
        ("k4", ctypes.c_float),
        ("k5", ctypes.c_float),
        ("k6", ctypes.c_float),
        ("codx", ctypes.c_float),
        ("cody", ctypes.c_float),
        ("p2", ctypes.c_float),
        ("p1", ctypes.c_float),
        ("metric_radius", ctypes.c_float),
    ]


class _IntrinsicsStruct(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("parameter_count", ctypes.c_uint),
        ("param", _IntrinsicParamsStruct),
    ]


class _CameraCalibStruct(ctypes.Structure):
    _fields_ = [
        ("extrinsics", _ExtrinsicsStruct),
        ("intrinsics", _IntrinsicsStruct),
        ("resolution_width", ctypes.c_int),
        ("resolution_height", ctypes.c_int),
        ("metric_radius", ctypes.c_float),
    ]


class _CalibrationStruct(ctypes.Structure):
    _fields_ = [
        ("depth_camera_calibration", _CameraCalibStruct),
        ("color_camera_calibration", _CameraCalibStruct),
        ("extrinsics", (_ExtrinsicsStruct * 4) * 4),
        ("depth_mode", ctypes.c_int),
        ("color_resolution", ctypes.c_int),
    ]


class _Float3Struct(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
    ]


class _ImuSampleStruct(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("acc_sample", _Float3Struct),
        ("acc_timestamp_usec", ctypes.c_uint64),
        ("gyro_sample", _Float3Struct),
        ("gyro_timestamp_usec", ctypes.c_uint64),
    ]


# --- DLL Discovery & Binding -----------------------------------------------

_LIB_CACHE = [None]
_DLL_HANDLES = []
_DLL_DIR_CACHE = [None]


def find_k4a_dll_dir():
    """Locate the directory containing `k4a.dll` (+ `depthengine_2_0.dll`) on
    Windows or `libk4a.so*` on Linux. Returns directory path or None."""
    env_dir = os.environ.get("K4A_DLL_DIR")
    if env_dir and os.path.isdir(env_dir):
        if sys.platform.startswith("win"):
            if os.path.isfile(os.path.join(env_dir, "k4a.dll")):
                return env_dir
        else:
            for name in ("libk4a.so.1.4", "libk4a.so.1.4.1", "libk4a.so"):
                if os.path.isfile(os.path.join(env_dir, name)):
                    return env_dir

    if sys.platform.startswith("win"):
        candidates = []
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(os.path.join(local_app, "crypt-capture", "k4a-win64"))
        # Standard Microsoft Azure Kinect Sensor SDK installer locations
        for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(prog_env)
            if not base:
                continue
            pattern = os.path.join(
                base, "Azure Kinect SDK v*", "sdk", "windows-desktop",
                "amd64", "release", "bin",
            )
            candidates.extend(sorted(glob.glob(pattern), reverse=True))
        for d in candidates:
            if os.path.isfile(os.path.join(d, "k4a.dll")):
                return d
    else:
        for d in ("/usr/lib/aarch64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"):
            for name in ("libk4a.so.1.4", "libk4a.so.1.4.1", "libk4a.so"):
                if os.path.isfile(os.path.join(d, name)):
                    return d
    return None


def _load_k4a():
    if _LIB_CACHE[0] is not None:
        return _LIB_CACHE[0]

    dll_dir = find_k4a_dll_dir()
    if dll_dir and sys.platform.startswith("win"):
        _DLL_DIR_CACHE[0] = dll_dir
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(dll_dir))
            except OSError:
                pass
        path_val = os.environ.get("PATH", "")
        if dll_dir.lower() not in path_val.lower():
            os.environ["PATH"] = dll_dir + os.pathsep + path_val

    candidates = []
    if dll_dir:
        if sys.platform.startswith("win"):
            candidates.append(os.path.join(dll_dir, "k4a.dll"))
        else:
            candidates.append(os.path.join(dll_dir, "libk4a.so.1.4"))
            candidates.append(os.path.join(dll_dir, "libk4a.so"))
    if sys.platform.startswith("win"):
        candidates.append("k4a.dll")
    else:
        candidates.extend(["libk4a.so.1.4", "libk4a.so.1.4.1", "libk4a.so"])
    found = ctypes.util.find_library("k4a")
    if found and found not in candidates:
        candidates.append(found)

    lib = None
    last_err = None
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError as exc:
            last_err = exc
    if lib is None:
        raise K4AException(
            "Unable to load Azure Kinect SDK library (k4a.dll / libk4a.so): %s"
            % (last_err,)
        )

    _bind_prototypes(lib)
    _LIB_CACHE[0] = lib
    return lib


def _bind_prototypes(lib):
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_bool = ctypes.c_bool
    P = ctypes.POINTER

    lib.k4a_device_get_installed_count.argtypes = []
    lib.k4a_device_get_installed_count.restype = c_uint32

    lib.k4a_device_open.argtypes = [c_uint32, P(c_void_p)]
    lib.k4a_device_open.restype = c_int

    lib.k4a_device_close.argtypes = [c_void_p]
    lib.k4a_device_close.restype = None

    lib.k4a_device_get_serialnum.argtypes = [c_void_p, ctypes.c_char_p, P(c_size_t)]
    lib.k4a_device_get_serialnum.restype = c_int

    lib.k4a_device_get_sync_jack.argtypes = [c_void_p, P(c_bool), P(c_bool)]
    lib.k4a_device_get_sync_jack.restype = c_int

    lib.k4a_device_start_cameras.argtypes = [c_void_p, P(_DeviceConfigStruct)]
    lib.k4a_device_start_cameras.restype = c_int

    lib.k4a_device_stop_cameras.argtypes = [c_void_p]
    lib.k4a_device_stop_cameras.restype = None

    lib.k4a_device_start_imu.argtypes = [c_void_p]
    lib.k4a_device_start_imu.restype = c_int

    lib.k4a_device_stop_imu.argtypes = [c_void_p]
    lib.k4a_device_stop_imu.restype = None

    lib.k4a_device_get_capture.argtypes = [c_void_p, P(c_void_p), c_int32]
    lib.k4a_device_get_capture.restype = c_int

    lib.k4a_device_get_imu_sample.argtypes = [c_void_p, P(_ImuSampleStruct), c_int32]
    lib.k4a_device_get_imu_sample.restype = c_int

    lib.k4a_device_get_calibration.argtypes = [c_void_p, c_int, c_int, P(_CalibrationStruct)]
    lib.k4a_device_get_calibration.restype = c_int

    lib.k4a_device_get_color_control.argtypes = [c_void_p, c_int, P(c_int), P(c_int32)]
    lib.k4a_device_get_color_control.restype = c_int

    lib.k4a_device_set_color_control.argtypes = [c_void_p, c_int, c_int, c_int32]
    lib.k4a_device_set_color_control.restype = c_int

    lib.k4a_capture_release.argtypes = [c_void_p]
    lib.k4a_capture_release.restype = None

    lib.k4a_capture_get_color_image.argtypes = [c_void_p]
    lib.k4a_capture_get_color_image.restype = c_void_p

    lib.k4a_capture_get_depth_image.argtypes = [c_void_p]
    lib.k4a_capture_get_depth_image.restype = c_void_p

    lib.k4a_capture_get_ir_image.argtypes = [c_void_p]
    lib.k4a_capture_get_ir_image.restype = c_void_p

    lib.k4a_image_create.argtypes = [c_int, c_int, c_int, c_int, P(c_void_p)]
    lib.k4a_image_create.restype = c_int

    lib.k4a_image_release.argtypes = [c_void_p]
    lib.k4a_image_release.restype = None

    lib.k4a_image_get_buffer.argtypes = [c_void_p]
    lib.k4a_image_get_buffer.restype = ctypes.POINTER(ctypes.c_uint8)

    lib.k4a_image_get_size.argtypes = [c_void_p]
    lib.k4a_image_get_size.restype = c_size_t

    lib.k4a_image_get_width_pixels.argtypes = [c_void_p]
    lib.k4a_image_get_width_pixels.restype = c_int

    lib.k4a_image_get_height_pixels.argtypes = [c_void_p]
    lib.k4a_image_get_height_pixels.restype = c_int

    lib.k4a_image_get_stride_bytes.argtypes = [c_void_p]
    lib.k4a_image_get_stride_bytes.restype = c_int

    lib.k4a_image_get_device_timestamp_usec.argtypes = [c_void_p]
    lib.k4a_image_get_device_timestamp_usec.restype = c_uint64

    lib.k4a_transformation_create.argtypes = [P(_CalibrationStruct)]
    lib.k4a_transformation_create.restype = c_void_p

    lib.k4a_transformation_destroy.argtypes = [c_void_p]
    lib.k4a_transformation_destroy.restype = None

    lib.k4a_transformation_color_image_to_depth_camera.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p,
    ]
    lib.k4a_transformation_color_image_to_depth_camera.restype = c_int

    lib.k4a_transformation_depth_image_to_color_camera.argtypes = [
        c_void_p, c_void_p, c_void_p,
    ]
    lib.k4a_transformation_depth_image_to_color_camera.restype = c_int

    lib.k4a_transformation_depth_image_to_color_camera_custom.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_uint32,
    ]
    lib.k4a_transformation_depth_image_to_color_camera_custom.restype = c_int

    lib.k4a_calibration_3d_to_3d.argtypes = [
        P(_CalibrationStruct), P(_Float3Struct), c_int, c_int, P(_Float3Struct),
    ]
    lib.k4a_calibration_3d_to_3d.restype = c_int


# --- Device Discovery Helpers ----------------------------------------------

def is_available():
    """Return True if the Azure Kinect SDK shared library can be loaded."""
    try:
        _load_k4a()
        return True
    except Exception:
        return False


def installed_count():
    """Return number of locally attached USB Azure Kinect devices (0 if none or SDK absent)."""
    try:
        lib = _load_k4a()
        return int(lib.k4a_device_get_installed_count())
    except Exception:
        return 0


def _read_serial_from_handle(lib, handle):
    sz = ctypes.c_size_t(0)
    rc = lib.k4a_device_get_serialnum(handle, None, ctypes.byref(sz))
    if rc not in (_K4A_BUFFER_RESULT_SUCCEEDED, _K4A_BUFFER_RESULT_TOO_SMALL) or sz.value <= 0:
        return ""
    buf = ctypes.create_string_buffer(sz.value)
    rc = lib.k4a_device_get_serialnum(handle, buf, ctypes.byref(sz))
    if rc != _K4A_BUFFER_RESULT_SUCCEEDED:
        return ""
    return buf.value.decode("ascii", "replace").strip()


def list_devices():
    """Probe all locally attached USB Azure Kinect devices.

    Returns list of dicts `{device_id, serial, sync_in, sync_out, busy}`.
    Devices currently opened by another process are reported with `busy=True`
    so supervisors never mistake an already-streaming camera for an unplugged one.
    """
    try:
        lib = _load_k4a()
    except Exception:
        return []
    count = int(lib.k4a_device_get_installed_count())
    out = []
    for idx in range(count):
        handle = ctypes.c_void_p()
        rc = lib.k4a_device_open(ctypes.c_uint32(idx), ctypes.byref(handle))
        if rc != _K4A_RESULT_SUCCEEDED or not handle.value:
            out.append({
                "device_id": idx,
                "serial": None,
                "sync_in": None,
                "sync_out": None,
                "busy": True,
            })
            continue
        try:
            serial = _read_serial_from_handle(lib, handle)
            s_in = ctypes.c_bool(False)
            s_out = ctypes.c_bool(False)
            jrc = lib.k4a_device_get_sync_jack(
                handle, ctypes.byref(s_in), ctypes.byref(s_out))
            out.append({
                "device_id": idx,
                "serial": serial,
                "sync_in": bool(s_in.value) if jrc == _K4A_RESULT_SUCCEEDED else None,
                "sync_out": bool(s_out.value) if jrc == _K4A_RESULT_SUCCEEDED else None,
                "busy": False,
            })
        finally:
            lib.k4a_device_close(handle)
    return out


def find_device_by_serial(target_serial):
    """Return current `device_id` for a locally attached Kinect matching `target_serial`,
    or None if not found."""
    want = str(target_serial or "").strip()
    if not want:
        return None
    for info in list_devices():
        if info.get("serial") == want:
            return int(info["device_id"])
    return None


# --- pyk4a-Compatible Wrapper Classes --------------------------------------

class Config(object):
    def __init__(self,
                 color_format=ImageFormat.COLOR_BGRA32,
                 color_resolution=ColorResolution.RES_720P,
                 depth_mode=DepthMode.NFOV_UNBINNED,
                 camera_fps=FPS.FPS_30,
                 synchronized_images_only=True,
                 depth_delay_off_color_usec=0,
                 wired_sync_mode=WiredSyncMode.STANDALONE,
                 subordinate_delay_off_master_usec=0,
                 disable_streaming_indicator=False):
        self.color_format = int(color_format)
        self.color_resolution = int(color_resolution)
        self.depth_mode = int(depth_mode)
        self.camera_fps = int(camera_fps)
        self.synchronized_images_only = bool(synchronized_images_only)
        self.depth_delay_off_color_usec = int(depth_delay_off_color_usec)
        self.wired_sync_mode = int(wired_sync_mode)
        self.subordinate_delay_off_master_usec = int(subordinate_delay_off_master_usec)
        self.disable_streaming_indicator = bool(disable_streaming_indicator)

    def to_struct(self):
        return _DeviceConfigStruct(
            color_format=self.color_format,
            color_resolution=self.color_resolution,
            depth_mode=self.depth_mode,
            camera_fps=self.camera_fps,
            synchronized_images_only=self.synchronized_images_only,
            depth_delay_off_color_usec=self.depth_delay_off_color_usec,
            wired_sync_mode=self.wired_sync_mode,
            subordinate_delay_off_master_usec=self.subordinate_delay_off_master_usec,
            disable_streaming_indicator=self.disable_streaming_indicator,
        )


class Calibration(object):
    def __init__(self, lib, raw_struct):
        self._lib = lib
        self._raw = raw_struct

    def _cam(self, ctype):
        ct = int(ctype)
        if ct == CalibrationType.DEPTH:
            return self._raw.depth_camera_calibration
        if ct == CalibrationType.COLOR:
            return self._raw.color_camera_calibration
        raise ValueError("Unsupported camera calibration type: %r" % (ctype,))

    def get_camera_matrix(self, ctype):
        p = self._cam(ctype).intrinsics.param
        return np.array([
            [float(p.fx), 0.0, float(p.cx)],
            [0.0, float(p.fy), float(p.cy)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def get_distortion_coefficients(self, ctype):
        p = self._cam(ctype).intrinsics.param
        # OpenCV / pyk4a Brown-Conrady 8-parameter order: k1,k2,p1,p2,k3,k4,k5,k6
        return np.array([
            float(p.k1), float(p.k2), float(p.p1), float(p.p2),
            float(p.k3), float(p.k4), float(p.k5), float(p.k6),
        ], dtype=np.float64)

    def get_extrinsic_parameters(self, source, target):
        """Return `(R 3x3 float64, t 3 float64 in metres)` matching `pyk4a`."""
        src = int(source)
        dst = int(target)
        if not (0 <= src < 4 and 0 <= dst < 4):
            raise ValueError("Invalid calibration types: %r -> %r" % (source, target))
        ext = self._raw.extrinsics[src][dst]
        R = np.array([float(ext.rotation[i]) for i in range(9)],
                     dtype=np.float64).reshape(3, 3)
        # k4a stores millimetres; pyk4a returns metres.
        t = np.array([float(ext.translation[i]) / 1000.0 for i in range(3)],
                     dtype=np.float64)
        return R, t

    def _convert_3d_to_3d(self, pt_mm, src, dst):
        src_p = _Float3Struct(float(pt_mm[0]), float(pt_mm[1]), float(pt_mm[2]))
        dst_p = _Float3Struct()
        rc = self._lib.k4a_calibration_3d_to_3d(
            ctypes.byref(self._raw), ctypes.byref(src_p),
            int(src), int(dst), ctypes.byref(dst_p),
        )
        if rc != _K4A_RESULT_SUCCEEDED:
            raise K4AException("k4a_calibration_3d_to_3d failed (rc=%d)" % rc)
        return (float(dst_p.x), float(dst_p.y), float(dst_p.z))

    def color_to_depth_3d(self, pt_mm):
        return self._convert_3d_to_3d(pt_mm, CalibrationType.COLOR, CalibrationType.DEPTH)

    def depth_to_color_3d(self, pt_mm):
        return self._convert_3d_to_3d(pt_mm, CalibrationType.DEPTH, CalibrationType.COLOR)


def _image_to_numpy(lib, img_handle, dtype, channels):
    if not img_handle:
        return None
    w = int(lib.k4a_image_get_width_pixels(img_handle))
    h = int(lib.k4a_image_get_height_pixels(img_handle))
    stride = int(lib.k4a_image_get_stride_bytes(img_handle))
    buf_ptr = lib.k4a_image_get_buffer(img_handle)
    if w <= 0 or h <= 0 or not buf_ptr:
        return None
    nbytes = stride * h
    raw = ctypes.string_at(buf_ptr, nbytes)
    itemsize = np.dtype(dtype).itemsize
    row_elems = stride // itemsize
    arr = np.frombuffer(raw, dtype=dtype).reshape(h, row_elems)
    if channels == 1:
        return np.ascontiguousarray(arr[:, :w])
    return np.ascontiguousarray(arr[:, :w * channels].reshape(h, w, channels))


class PyK4ACapture(object):
    """Owns a `k4a_capture_t` handle and exposes `pyk4a`-compatible array properties."""

    def __init__(self, lib, cap_handle, tf_handle, color_wh, depth_wh):
        self._lib = lib
        self._cap = cap_handle
        self._tf = tf_handle
        self._color_wh = color_wh
        self._depth_wh = depth_wh
        self._depth = None
        self._depth_loaded = False
        self._depth_ts = None
        self._ir = None
        self._ir_loaded = False
        self._color = None
        self._color_loaded = False
        self._color_ts = None
        self._t_color = None
        self._t_color_loaded = False
        self._t_depth = None
        self._t_depth_loaded = False
        self._t_ir = None
        self._t_ir_loaded = False

    def close(self):
        cap = self._cap
        self._cap = None
        if cap:
            try:
                self._lib.k4a_capture_release(cap)
            except Exception:
                pass

    def __del__(self):
        self.close()

    @property
    def depth(self):
        if not self._depth_loaded:
            self._depth_loaded = True
            if self._cap:
                img = self._lib.k4a_capture_get_depth_image(self._cap)
                if img:
                    try:
                        self._depth_ts = int(self._lib.k4a_image_get_device_timestamp_usec(img))
                        self._depth = _image_to_numpy(self._lib, img, np.uint16, 1)
                    finally:
                        self._lib.k4a_image_release(img)
        return self._depth

    @property
    def depth_timestamp_usec(self):
        if self._depth_ts is None and self._cap:
            img = self._lib.k4a_capture_get_depth_image(self._cap)
            if img:
                try:
                    self._depth_ts = int(self._lib.k4a_image_get_device_timestamp_usec(img))
                finally:
                    self._lib.k4a_image_release(img)
        return self._depth_ts or 0

    @property
    def color_timestamp_usec(self):
        if self._color_ts is None and self._cap:
            img = self._lib.k4a_capture_get_color_image(self._cap)
            if img:
                try:
                    self._color_ts = int(self._lib.k4a_image_get_device_timestamp_usec(img))
                finally:
                    self._lib.k4a_image_release(img)
        return self._color_ts or 0

    @property
    def ir(self):
        if not self._ir_loaded:
            self._ir_loaded = True
            if self._cap:
                img = self._lib.k4a_capture_get_ir_image(self._cap)
                if img:
                    try:
                        self._ir = _image_to_numpy(self._lib, img, np.uint16, 1)
                    finally:
                        self._lib.k4a_image_release(img)
        return self._ir

    @property
    def color(self):
        if not self._color_loaded:
            self._color_loaded = True
            if self._cap:
                img = self._lib.k4a_capture_get_color_image(self._cap)
                if img:
                    try:
                        self._color_ts = int(self._lib.k4a_image_get_device_timestamp_usec(img))
                        self._color = _image_to_numpy(self._lib, img, np.uint8, 4)
                    finally:
                        self._lib.k4a_image_release(img)
        return self._color

    @property
    def transformed_color(self):
        if not self._t_color_loaded:
            self._t_color_loaded = True
            if self._cap and self._tf:
                d_img = self._lib.k4a_capture_get_depth_image(self._cap)
                c_img = self._lib.k4a_capture_get_color_image(self._cap)
                out_img = ctypes.c_void_p()
                try:
                    if d_img and c_img:
                        dw = int(self._lib.k4a_image_get_width_pixels(d_img))
                        dh = int(self._lib.k4a_image_get_height_pixels(d_img))
                        rc = self._lib.k4a_image_create(
                            ImageFormat.COLOR_BGRA32, dw, dh, dw * 4, ctypes.byref(out_img))
                        if rc == _K4A_RESULT_SUCCEEDED and out_img.value:
                            rc2 = self._lib.k4a_transformation_color_image_to_depth_camera(
                                self._tf, d_img, c_img, out_img)
                            if rc2 == _K4A_RESULT_SUCCEEDED:
                                self._t_color = _image_to_numpy(self._lib, out_img, np.uint8, 4)
                finally:
                    if out_img.value:
                        self._lib.k4a_image_release(out_img)
                    if c_img:
                        self._lib.k4a_image_release(c_img)
                    if d_img:
                        self._lib.k4a_image_release(d_img)
        return self._t_color

    @property
    def transformed_depth(self):
        if not self._t_depth_loaded:
            self._t_depth_loaded = True
            if self._cap and self._tf:
                d_img = self._lib.k4a_capture_get_depth_image(self._cap)
                out_img = ctypes.c_void_p()
                try:
                    if d_img:
                        cw, ch = self._color_wh
                        rc = self._lib.k4a_image_create(
                            ImageFormat.DEPTH16, cw, ch, cw * 2, ctypes.byref(out_img))
                        if rc == _K4A_RESULT_SUCCEEDED and out_img.value:
                            rc2 = self._lib.k4a_transformation_depth_image_to_color_camera(
                                self._tf, d_img, out_img)
                            if rc2 == _K4A_RESULT_SUCCEEDED:
                                self._t_depth = _image_to_numpy(self._lib, out_img, np.uint16, 1)
                finally:
                    if out_img.value:
                        self._lib.k4a_image_release(out_img)
                    if d_img:
                        self._lib.k4a_image_release(d_img)
        return self._t_depth

    @property
    def transformed_ir(self):
        if not self._t_ir_loaded:
            self._t_ir_loaded = True
            if self._cap and self._tf:
                d_img = self._lib.k4a_capture_get_depth_image(self._cap)
                ir_img = self._lib.k4a_capture_get_ir_image(self._cap)
                custom_in = ctypes.c_void_p()
                out_d = ctypes.c_void_p()
                out_ir = ctypes.c_void_p()
                try:
                    if d_img and ir_img:
                        dw = int(self._lib.k4a_image_get_width_pixels(ir_img))
                        dh = int(self._lib.k4a_image_get_height_pixels(ir_img))
                        cw, ch = self._color_wh
                        rc0 = self._lib.k4a_image_create(
                            ImageFormat.CUSTOM16, dw, dh, dw * 2, ctypes.byref(custom_in))
                        rc1 = self._lib.k4a_image_create(
                            ImageFormat.DEPTH16, cw, ch, cw * 2, ctypes.byref(out_d))
                        rc2 = self._lib.k4a_image_create(
                            ImageFormat.CUSTOM16, cw, ch, cw * 2, ctypes.byref(out_ir))
                        if (rc0 == 0 and rc1 == 0 and rc2 == 0
                                and custom_in.value and out_d.value and out_ir.value):
                            src_ptr = self._lib.k4a_image_get_buffer(ir_img)
                            dst_ptr = self._lib.k4a_image_get_buffer(custom_in)
                            nbytes = min(int(self._lib.k4a_image_get_size(ir_img)), dw * dh * 2)
                            ctypes.memmove(dst_ptr, src_ptr, nbytes)
                            rc3 = self._lib.k4a_transformation_depth_image_to_color_camera_custom(
                                self._tf, d_img, custom_in, out_d, out_ir,
                                _K4A_INTERP_NEAREST, 0,
                            )
                            if rc3 == _K4A_RESULT_SUCCEEDED:
                                self._t_ir = _image_to_numpy(self._lib, out_ir, np.uint16, 1)
                finally:
                    for h in (out_ir, out_d, custom_in):
                        if h.value:
                            self._lib.k4a_image_release(h)
                    if ir_img:
                        self._lib.k4a_image_release(ir_img)
                    if d_img:
                        self._lib.k4a_image_release(d_img)
        return self._t_ir


class PyK4A(object):
    """Drop-in `pyk4a.PyK4A` implementation backed by `k4a.dll` / `libk4a.so`."""

    def __init__(self, config=None, device_id=0, thread_safe=True):
        self._lib = _load_k4a()
        self.config = config if config is not None else Config()
        self.device_id = int(device_id)
        self._handle = None
        self._started = False
        self._imu_started = False
        self._calib = None
        self._tf = None
        self._color_wh = (0, 0)
        self._depth_wh = (0, 0)

    def open(self):
        if self._handle is not None:
            return
        h = ctypes.c_void_p()
        rc = self._lib.k4a_device_open(ctypes.c_uint32(self.device_id), ctypes.byref(h))
        if rc != _K4A_RESULT_SUCCEEDED or not h.value:
            raise K4AException(
                "k4a_device_open(device_id=%d) failed (rc=%d)" % (self.device_id, rc))
        self._handle = h

    def start(self):
        self.open()
        cfg_s = self.config.to_struct()
        rc = self._lib.k4a_device_start_cameras(self._handle, ctypes.byref(cfg_s))
        if rc != _K4A_RESULT_SUCCEEDED:
            self.close()
            raise K4AException("k4a_device_start_cameras failed (rc=%d)" % rc)
        self._started = True

        # Start IMU (best-effort; matches pyk4a.start() default)
        if self._lib.k4a_device_start_imu(self._handle) == _K4A_RESULT_SUCCEEDED:
            self._imu_started = True

        cal_s = _CalibrationStruct()
        rc_cal = self._lib.k4a_device_get_calibration(
            self._handle,
            self.config.depth_mode,
            self.config.color_resolution,
            ctypes.byref(cal_s),
        )
        if rc_cal != _K4A_RESULT_SUCCEEDED:
            self.stop()
            raise K4AException("k4a_device_get_calibration failed (rc=%d)" % rc_cal)
        self._calib = Calibration(self._lib, cal_s)
        self._color_wh = (
            int(cal_s.color_camera_calibration.resolution_width),
            int(cal_s.color_camera_calibration.resolution_height),
        )
        self._depth_wh = (
            int(cal_s.depth_camera_calibration.resolution_width),
            int(cal_s.depth_camera_calibration.resolution_height),
        )
        self._tf = self._lib.k4a_transformation_create(ctypes.byref(cal_s))

    def stop(self):
        if self._tf:
            try:
                self._lib.k4a_transformation_destroy(self._tf)
            except Exception:
                pass
            self._tf = None
        if self._handle is not None:
            if self._imu_started:
                try:
                    self._lib.k4a_device_stop_imu(self._handle)
                except Exception:
                    pass
                self._imu_started = False
            if self._started:
                try:
                    self._lib.k4a_device_stop_cameras(self._handle)
                except Exception:
                    pass
                self._started = False
        self.close()

    def close(self):
        if self._tf:
            try:
                self._lib.k4a_transformation_destroy(self._tf)
            except Exception:
                pass
            self._tf = None
        if self._handle is not None:
            h = self._handle
            self._handle = None
            self._started = False
            self._imu_started = False
            try:
                self._lib.k4a_device_close(h)
            except Exception:
                pass

    def __del__(self):
        self.stop()

    @property
    def calibration(self):
        if self._calib is None:
            raise K4AException("Calibration unavailable before start()")
        return self._calib

    @property
    def serial(self):
        self.open()
        return _read_serial_from_handle(self._lib, self._handle)

    @property
    def sync_jack_status(self):
        self.open()
        s_in = ctypes.c_bool(False)
        s_out = ctypes.c_bool(False)
        rc = self._lib.k4a_device_get_sync_jack(
            self._handle, ctypes.byref(s_in), ctypes.byref(s_out))
        if rc != _K4A_RESULT_SUCCEEDED:
            raise K4AException("k4a_device_get_sync_jack failed (rc=%d)" % rc)
        return (bool(s_in.value), bool(s_out.value))

    def get_capture(self, timeout=-1):
        if not self._started or self._handle is None:
            raise K4AException("Device not started")
        cap = ctypes.c_void_p()
        rc = self._lib.k4a_device_get_capture(
            self._handle, ctypes.byref(cap), int(timeout))
        if rc == _K4A_WAIT_RESULT_TIMEOUT:
            raise K4ATimeoutException("k4a_device_get_capture timed out")
        if rc != _K4A_WAIT_RESULT_SUCCEEDED or not cap.value:
            raise K4AException("k4a_device_get_capture failed (rc=%d)" % rc)
        return PyK4ACapture(self._lib, cap, self._tf, self._color_wh, self._depth_wh)

    def get_imu_sample(self, timeout=-1):
        if not self._imu_started or self._handle is None:
            return None
        sample = _ImuSampleStruct()
        rc = self._lib.k4a_device_get_imu_sample(
            self._handle, ctypes.byref(sample), int(timeout))
        if rc == _K4A_WAIT_RESULT_TIMEOUT:
            raise K4ATimeoutException("k4a_device_get_imu_sample timed out")
        if rc != _K4A_WAIT_RESULT_SUCCEEDED:
            raise K4AException("k4a_device_get_imu_sample failed (rc=%d)" % rc)
        return {
            "temperature": float(sample.temperature),
            "acc_sample": (
                float(sample.acc_sample.x),
                float(sample.acc_sample.y),
                float(sample.acc_sample.z),
            ),
            "acc_timestamp_usec": int(sample.acc_timestamp_usec),
            "gyro_sample": (
                float(sample.gyro_sample.x),
                float(sample.gyro_sample.y),
                float(sample.gyro_sample.z),
            ),
            "gyro_timestamp_usec": int(sample.gyro_timestamp_usec),
        }

    # --- Color Camera Controls (exact pyk4a property contract) -------------

    def _get_color_ctrl(self, cmd):
        if self._handle is None:
            raise K4AException("Device not opened")
        mode = ctypes.c_int(0)
        val = ctypes.c_int32(0)
        rc = self._lib.k4a_device_get_color_control(
            self._handle, int(cmd), ctypes.byref(mode), ctypes.byref(val))
        if rc != _K4A_RESULT_SUCCEEDED:
            raise K4AException("k4a_device_get_color_control(%d) failed (rc=%d)" % (cmd, rc))
        return int(mode.value), int(val.value)

    def _set_color_ctrl(self, cmd, mode, val):
        if self._handle is None:
            raise K4AException("Device not opened")
        rc = self._lib.k4a_device_set_color_control(
            self._handle, int(cmd), int(mode), ctypes.c_int32(int(val)))
        if rc != _K4A_RESULT_SUCCEEDED:
            raise K4AException(
                "k4a_device_set_color_control(%d, mode=%d, val=%d) failed (rc=%d)"
                % (cmd, mode, val, rc))

    @property
    def exposure(self):
        return self._get_color_ctrl(ColorControlCommand.EXPOSURE_TIME_ABSOLUTE)[1]

    @exposure.setter
    def exposure(self, value):
        self._set_color_ctrl(
            ColorControlCommand.EXPOSURE_TIME_ABSOLUTE,
            ColorControlMode.MANUAL,
            int(value),
        )

    @property
    def exposure_mode_auto(self):
        mode, _ = self._get_color_ctrl(ColorControlCommand.EXPOSURE_TIME_ABSOLUTE)
        return mode == ColorControlMode.AUTO

    @exposure_mode_auto.setter
    def exposure_mode_auto(self, auto):
        if auto:
            self._set_color_ctrl(
                ColorControlCommand.EXPOSURE_TIME_ABSOLUTE,
                ColorControlMode.AUTO,
                0,
            )
        else:
            try:
                cur = self.exposure
            except Exception:
                cur = 16670
            self._set_color_ctrl(
                ColorControlCommand.EXPOSURE_TIME_ABSOLUTE,
                ColorControlMode.MANUAL,
                cur if cur > 0 else 16670,
            )

    @property
    def gain(self):
        return self._get_color_ctrl(ColorControlCommand.GAIN)[1]

    @gain.setter
    def gain(self, value):
        self._set_color_ctrl(ColorControlCommand.GAIN, ColorControlMode.MANUAL, int(value))

    @property
    def brightness(self):
        return self._get_color_ctrl(ColorControlCommand.BRIGHTNESS)[1]

    @brightness.setter
    def brightness(self, value):
        self._set_color_ctrl(ColorControlCommand.BRIGHTNESS, ColorControlMode.MANUAL, int(value))

    @property
    def backlight_compensation(self):
        return self._get_color_ctrl(ColorControlCommand.BACKLIGHT_COMPENSATION)[1]

    @backlight_compensation.setter
    def backlight_compensation(self, value):
        self._set_color_ctrl(
            ColorControlCommand.BACKLIGHT_COMPENSATION,
            ColorControlMode.MANUAL,
            int(value),
        )

    @property
    def powerline_frequency(self):
        return self._get_color_ctrl(ColorControlCommand.POWERLINE_FREQUENCY)[1]

    @powerline_frequency.setter
    def powerline_frequency(self, value):
        self._set_color_ctrl(
            ColorControlCommand.POWERLINE_FREQUENCY,
            ColorControlMode.MANUAL,
            int(value),
        )

    @property
    def whitebalance(self):
        return self._get_color_ctrl(ColorControlCommand.WHITEBALANCE)[1]

    @whitebalance.setter
    def whitebalance(self, value):
        self._set_color_ctrl(
            ColorControlCommand.WHITEBALANCE, ColorControlMode.MANUAL, int(value))

    @property
    def whitebalance_mode_auto(self):
        mode, _ = self._get_color_ctrl(ColorControlCommand.WHITEBALANCE)
        return mode == ColorControlMode.AUTO

    @whitebalance_mode_auto.setter
    def whitebalance_mode_auto(self, auto):
        if auto:
            self._set_color_ctrl(
                ColorControlCommand.WHITEBALANCE, ColorControlMode.AUTO, 0)
        else:
            try:
                cur = self.whitebalance
            except Exception:
                cur = 4500
            self._set_color_ctrl(
                ColorControlCommand.WHITEBALANCE,
                ColorControlMode.MANUAL,
                cur if cur > 0 else 4500,
            )
