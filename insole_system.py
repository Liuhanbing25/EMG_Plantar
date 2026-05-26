"""
智能压力鞋垫System - V3.7 (多鞋码 + 磁力计轴向修正 + 磁场校准)
已修改：增加 Unix_Time_s 绝对时间戳，并修改为模块化以便于合并。
"""

import sys
import struct
import time
import socket
import json
import csv
import os
import datetime
import traceback
from collections import deque

import numpy as np

# --- 可选依赖：缺失时不致命 ---
try:
    from scipy.ndimage import gaussian_filter  # type: ignore
except Exception:
    gaussian_filter = None

try:
    from stl import mesh  # type: ignore
except Exception:
    mesh = None

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl


# ======================= 0. 全局配置 & 路径修正 =======================
UDP_PORT = 44444


def resource_path(relative_path: str) -> str:
    """获取资源绝对路径：
    - 开发运行：以脚本所在目录为基准（避免工作目录不同导致找不到 json/stl，进程直接退出）
    - PyInstaller：以 sys._MEIPASS 为基准
    """
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


# ======================= 鞋码/点位配置 =======================
SIZE_CONFIGS = {
    # Size 42：233点
    "42": {"num_points": 233, "layout_json": "insole_layout.json"},
    # Size 38：192点
    "38": {"num_points": 192, "layout_json": "insole_layout_38.json"},
}

DEFAULT_SIZE_MODE = "AUTO"  # AUTO / 42 / 38


def calc_packet_size(num_points: int) -> int:
    return 2 + (num_points * 2 + 6 + 52 + 52) + 2


PACKET_SIZE_TO_SIZE = {calc_packet_size(cfg["num_points"]): size for size, cfg in SIZE_CONFIGS.items()}
NUM_POINTS_TO_SIZE = {cfg["num_points"]: size for size, cfg in SIZE_CONFIGS.items()}

LAYOUT_FILES = {size: resource_path(cfg["layout_json"]) for size, cfg in SIZE_CONFIGS.items()}
MODEL_FILE = resource_path("Light_shoe.STL")


# ======================= 磁力计轴向修正（仅影响 mag 字段） =======================
# 说明：
# - 3D 姿态显示使用 angle/quaternion，本程序不会对其做额外方向修改。
# - 若你为了对齐旧 JY901S 在“下位机”对 accel/gyro 做了轴取反，则磁力计也必须做同样轴变换，
#   否则一旦做磁融合（9轴），yaw 会出现镜像/反向。
# - 你下位机已经对 MMC 的 Z 做过取反，因此这里默认不再改 Z。
#
# 可选: "NONE" / "FLIP_X" / "FLIP_Y" / "FLIP_XY"
MAG_AXIS_MODE = "FLIP_Y"  # ★默认按你最新数据验证：反 X&Y 最一致

_MAG_SIGN_MAP = {
    "NONE": (1, 1, 1),
    "FLIP_X": (-1, 1, 1),
    "FLIP_Y": (1, 1, 1),
    "FLIP_XY": (-1, -1, 1),
}
MAG_SIGN = _MAG_SIGN_MAP.get(MAG_AXIS_MODE, (1, 1, 1))


# ======================= 辅助类：强力滤波器 =======================
class SignalFilter:
    def __init__(self, median_window: int = 7, ema_alpha: float = 0.08):
        self.median_window = int(median_window)
        self.buffer = deque(maxlen=self.median_window)
        self.ema_alpha = float(ema_alpha)
        self.ema_value = None

    def update(self, val: float) -> float:
        self.buffer.append(val)
        if len(self.buffer) < self.median_window:
            return float(sum(self.buffer) / len(self.buffer))

        sorted_vals = sorted(self.buffer)
        median_val = float(sorted_vals[len(sorted_vals) // 2])

        if self.ema_value is None:
            self.ema_value = median_val
        else:
            self.ema_value = (self.ema_alpha * median_val) + ((1 - self.ema_alpha) * self.ema_value)

        return float(self.ema_value)


# ======================= 1B. 9轴融合（Madgwick, 上位机侧） =======================
import math

def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

def quat_normalize(q):
    n = math.sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
    if n < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return [q[0]/n, q[1]/n, q[2]/n, q[3]/n]

def quat_to_euler_deg(q):
    w, x, y, z = q
    sinr_cosp = 2.0*(w*x + y*z)
    cosr_cosp = 1.0 - 2.0*(x*x + y*y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0*(w*y - z*x)
    sinp = _clamp(sinp, -1.0, 1.0)
    pitch = math.asin(sinp)
    siny_cosp = 2.0*(w*z + x*y)
    cosy_cosp = 1.0 - 2.0*(y*y + z*z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]

class MadgwickAHRS:
    def __init__(self, sample_freq: float = 100.0, beta: float = 0.08):
        self.sample_freq = float(sample_freq)
        self.beta = float(beta)
        self.q = [1.0, 0.0, 0.0, 0.0]

    def set_beta(self, beta: float):
        self.beta = float(beta)

    def reset(self, q_init=None):
        if q_init is None:
            self.q = [1.0, 0.0, 0.0, 0.0]
        else:
            self.q = quat_normalize([float(q_init[0]), float(q_init[1]), float(q_init[2]), float(q_init[3])])

    def update_imu(self, gx: float, gy: float, gz: float, ax: float, ay: float, az: float):
        q1, q2, q3, q4 = self.q
        norm = math.sqrt(ax*ax + ay*ay + az*az)
        if norm < 1e-12:
            return
        ax, ay, az = ax/norm, ay/norm, az/norm
        _2q1, _2q2, _2q3, _2q4 = 2.0*q1, 2.0*q2, 2.0*q3, 2.0*q4
        _4q1, _4q2, _4q3 = 4.0*q1, 4.0*q2, 4.0*q3
        _8q2, _8q3 = 8.0*q2, 8.0*q3
        q1q1, q2q2, q3q3, q4q4 = q1*q1, q2*q2, q3*q3, q4*q4
        s1 = _4q1*q3q3 + _2q3*ax + _4q1*q2q2 - _2q2*ay
        s2 = _4q2*q4q4 - _2q4*ax + 4.0*q1q1*q2 - _2q1*ay - _4q2 + _8q2*q2q2 + _8q2*q3q3 + _4q2*az
        s3 = 4.0*q1q1*q3 + _2q1*ax + _4q3*q4q4 - _2q4*ay - _4q3 + _8q3*q2q2 + _8q3*q3q3 + _4q3*az
        s4 = 4.0*q2q2*q4 - _2q2*ax + 4.0*q3q3*q4 - _2q3*ay
        norm_s = math.sqrt(s1*s1 + s2*s2 + s3*s3 + s4*s4)
        if norm_s < 1e-12:
            return
        s1, s2, s3, s4 = s1/norm_s, s2/norm_s, s3/norm_s, s4/norm_s
        qDot1 = 0.5 * (-q2*gx - q3*gy - q4*gz) - self.beta*s1
        qDot2 = 0.5 * ( q1*gx + q3*gz - q4*gy) - self.beta*s2
        qDot3 = 0.5 * ( q1*gy - q2*gz + q4*gx) - self.beta*s3
        qDot4 = 0.5 * ( q1*gz + q2*gy - q3*gx) - self.beta*s4
        dt = 1.0 / self.sample_freq
        q1 += qDot1 * dt
        q2 += qDot2 * dt
        q3 += qDot3 * dt
        q4 += qDot4 * dt
        self.q = quat_normalize([q1, q2, q3, q4])

    def update(self, gx: float, gy: float, gz: float, ax: float, ay: float, az: float, mx: float, my: float, mz: float):
        q1, q2, q3, q4 = self.q
        norm = math.sqrt(ax*ax + ay*ay + az*az)
        if norm < 1e-12:
            return
        ax, ay, az = ax/norm, ay/norm, az/norm
        norm = math.sqrt(mx*mx + my*my + mz*mz)
        if norm < 1e-12:
            self.update_imu(gx, gy, gz, ax, ay, az)
            return
        mx, my, mz = mx/norm, my/norm, mz/norm
        _2q1mx, _2q1my, _2q1mz = 2.0*q1*mx, 2.0*q1*my, 2.0*q1*mz
        _2q2mx = 2.0*q2*mx
        _2q1, _2q2, _2q3, _2q4 = 2.0*q1, 2.0*q2, 2.0*q3, 2.0*q4
        _2q1q3, _2q3q4 = 2.0*q1*q3, 2.0*q3*q4
        q1q1, q1q2, q1q3, q1q4 = q1*q1, q1*q2, q1*q3, q1*q4
        q2q2, q2q3, q2q4 = q2*q2, q2*q3, q2*q4
        q3q3, q3q4, q4q4 = q3*q3, q3*q4, q4*q4
        hx = mx*q1q1 - _2q1my*q4 + _2q1mz*q3 + mx*q2q2 + _2q2*my*q3 + _2q2*mz*q4 - mx*q3q3 - mx*q4q4
        hy = _2q1mx*q4 + my*q1q1 - _2q1mz*q2 + _2q2mx*q3 - my*q2q2 + my*q3q3 + _2q3*mz*q4 - my*q4q4
        _2bx = math.sqrt(hx*hx + hy*hy)
        _2bz = -_2q1mx*q3 + _2q1my*q2 + mz*q1q1 + _2q2mx*q4 - mz*q2q2 + _2q3*my*q4 - mz*q3q3 + mz*q4q4
        _4bx, _4bz = 2.0*_2bx, 2.0*_2bz
        s1 = (-_2q3*(2.0*(q2q4 - q1q3) - ax) + _2q2*(2.0*(q1q2 + q3q4) - ay)
              - _2bz*q3*(_2bx*(0.5 - q3q3 - q4q4) + _2bz*(q2q4 - q1q3) - mx)
              + (-_2bx*q4 + _2bz*q2)*(_2bx*(q2q3 - q1q4) + _2bz*(q1q2 + q3q4) - my)
              + _2bx*q3*(_2bx*(q1q3 + q2q4) + _2bz*(0.5 - q2q2 - q3q3) - mz))
        s2 = (_2q4*(2.0*(q2q4 - q1q3) - ax) + _2q1*(2.0*(q1q2 + q3q4) - ay) - 4.0*q2*(2.0*(0.5 - q2q2 - q3q3) - az)
              + _2bz*q4*(_2bx*(0.5 - q3q3 - q4q4) + _2bz*(q2q4 - q1q3) - mx)
              + (_2bx*q3 + _2bz*q1)*(_2bx*(q2q3 - q1q4) + _2bz*(q1q2 + q3q4) - my)
              + (_2bx*q4 - _4bz*q2)*(_2bx*(q1q3 + q2q4) + _2bz*(0.5 - q2q2 - q3q3) - mz))
        s3 = (-_2q1*(2.0*(q2q4 - q1q3) - ax) + _2q4*(2.0*(q1q2 + q3q4) - ay) - 4.0*q3*(2.0*(0.5 - q2q2 - q3q3) - az)
              + (-_4bx*q3 - _2bz*q1)*(_2bx*(0.5 - q3q3 - q4q4) + _2bz*(q2q4 - q1q3) - mx)
              + (_2bx*q2 + _2bz*q4)*(_2bx*(q2q3 - q1q4) + _2bz*(q1q2 + q3q4) - my)
              + (_2bx*q1 - _4bz*q3)*(_2bx*(q1q3 + q2q4) + _2bz*(0.5 - q2q2 - q3q3) - mz))
        s4 = (_2q2*(2.0*(q2q4 - q1q3) - ax) + _2q3*(2.0*(q1q2 + q3q4) - ay)
              + (-_4bx*q4 + _2bz*q2)*(_2bx*(0.5 - q3q3 - q4q4) + _2bz*(q2q4 - q1q3) - mx)
              + (-_2bx*q1 + _2bz*q3)*(_2bx*(q2q3 - q1q4) + _2bz*(q1q2 + q3q4) - my)
              + _2bx*q2*(_2bx*(q1q3 + q2q4) + _2bz*(0.5 - q2q2 - q3q3) - mz))
        norm_s = math.sqrt(s1*s1 + s2*s2 + s3*s3 + s4*s4)
        if norm_s < 1e-12:
            return
        s1, s2, s3, s4 = s1/norm_s, s2/norm_s, s3/norm_s, s4/norm_s
        qDot1 = 0.5 * (-q2*gx - q3*gy - q4*gz) - self.beta*s1
        qDot2 = 0.5 * ( q1*gx + q3*gz - q4*gy) - self.beta*s2
        qDot3 = 0.5 * ( q1*gy - q2*gz + q4*gx) - self.beta*s3
        qDot4 = 0.5 * ( q1*gz + q2*gy - q3*gx) - self.beta*s4
        dt = 1.0 / self.sample_freq
        q1 += qDot1 * dt
        q2 += qDot2 * dt
        q3 += qDot3 * dt
        q4 += qDot4 * dt
        self.q = quat_normalize([q1, q2, q3, q4])


# ======================= 1. 通信线程 (UDP) =======================
class UdpReceiverThread(QtCore.QThread):
    data_received_left = QtCore.pyqtSignal(object)
    data_received_right = QtCore.pyqtSignal(object)
    status_updated = QtCore.pyqtSignal(str)
    size_detected = QtCore.pyqtSignal(str)

    def __init__(self, port: int = UDP_PORT):
        super().__init__()
        self.port = int(port)
        self.running = False
        self.sock = None
        self.size_mode = DEFAULT_SIZE_MODE
        self._last_detected_size = None

    def set_size_mode(self, mode: str):
        try:
            m = str(mode).strip().upper().replace("码", "")
        except Exception:
            m = "AUTO"
        if m == "AUTO":
            self.size_mode = "AUTO"
        elif m in SIZE_CONFIGS:
            self.size_mode = m
        else:
            self.size_mode = "AUTO"
        self._last_detected_size = None

    def run(self):
        self.running = True
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.bind(('0.0.0.0', self.port))
            self.sock.settimeout(0.005)
            self.status_updated.emit(f"UDP server started (port: {self.port})")
        except Exception as e:
            self.status_updated.emit(f"Port bind failed: {e}")
            self.running = False
            return

        HEADER_LEFT = b'\xFA\xAA'
        HEADER_RIGHT = b'\xFA\xBB'
        TAIL = b'\xED\x0F'

        while self.running:
            try:
                while True:
                    try:
                        data, addr = self.sock.recvfrom(4096)
                    except socket.timeout:
                        break
                    except Exception:
                        break

                    packet_len = len(data)
                    size_label = PACKET_SIZE_TO_SIZE.get(packet_len)
                    if size_label is None:
                        print(f"⚠️ [鞋垫网络拦截]: 收到未知长度的数据包 {packet_len} bytes，已被丢弃！(预期长度: {list(PACKET_SIZE_TO_SIZE.keys())})")
                        continue
                    if data[-2:] != TAIL:
                        continue
                    if self.size_mode != "AUTO" and size_label != self.size_mode:
                        continue
                    if self.size_mode == "AUTO" and size_label != self._last_detected_size:
                        self._last_detected_size = size_label
                        try:
                            self.size_detected.emit(size_label)
                        except Exception:
                            pass

                    num_points = int(SIZE_CONFIGS[size_label]["num_points"])

                    is_left = data.startswith(HEADER_LEFT)
                    is_right = data.startswith(HEADER_RIGHT)
                    if not (is_left or is_right):
                        continue

                    payload = data[2:-2]
                    try:
                        press_bytes = payload[0: num_points * 2]
                        press_vals = np.frombuffer(press_bytes, dtype='>u2').astype(np.float32)

                        offset = num_points * 2
                        flex1 = struct.unpack(">H", payload[offset:offset + 2])[0]
                        flex2 = struct.unpack(">H", payload[offset + 2:offset + 4])[0]
                        bat = struct.unpack(">H", payload[offset + 4:offset + 6])[0]
                        offset += 6

                        def parse_imu(db: bytes):
                            try:
                                hh = db[3]
                                mi = db[4]
                                ss = db[5]
                                ms = (db[7] << 8) | db[6]
                                time_str = f"\t{hh:02d}:{mi:02d}:{ss:02d}.{ms:03d}"
                            except Exception:
                                time_str = "\t00:00:00.000"

                            acc = struct.unpack("<hhh", db[8:14])
                            gyro = struct.unpack("<hhh", db[14:20])
                            angle = struct.unpack("<hhh", db[20:26])
                            mag = struct.unpack("<hhh", db[26:32])
                            mag = (int(mag[0] * MAG_SIGN[0]), int(mag[1] * MAG_SIGN[1]), int(mag[2] * MAG_SIGN[2]))
                            quat = struct.unpack("<hhhh", db[32:40])

                            f_a, f_w, f_ang, f_q = 16.0 / 32768, 2000.0 / 32768, 180.0 / 32768, 1.0 / 32768
                            return {
                                'time_str': time_str,
                                'acc': [x * f_a for x in acc],
                                'gyro': [x * f_w for x in gyro],
                                'angle': [x * f_ang for x in angle],
                                'mag': [float(mag[0]), float(mag[1]), float(mag[2])],
                                'quat': [x * f_q for x in quat]
                            }

                        imu1_data = parse_imu(payload[offset: offset + 52])
                        imu2_data = parse_imu(payload[offset + 52: offset + 104])

                        ui_imu = {'front': imu1_data['angle'], 'heel': imu2_data['angle']}
                        full_packet = {
                            'press': press_vals,
                            'flex': [flex1, flex2],
                            'bat': bat,
                            'imu1': imu1_data,
                            'imu2': imu2_data,
                            'ip': addr[0],
                            'size': size_label,
                            'num_points': num_points,
                        }

                        emit_data = (press_vals, flex1, flex2, bat, ui_imu, full_packet)
                        if is_left:
                            self.data_received_left.emit(emit_data)
                        elif is_right:
                            self.data_received_right.emit(emit_data)
                    except Exception:
                        continue
            except Exception:
                pass
            time.sleep(0.001)

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        self.wait()


# ======================= 2. 单脚控制面板 =======================
class FootPanel(QtWidgets.QWidget):
    def __init__(self, side: str = "Left", parent=None):
        super().__init__(parent)
        self.side = side
        self.is_right = (side == "Right")
        self.mode = "LIVE"

        self.is_recording = False
        self.csv_file = None
        self.csv_writer = None
        self.latest_data = None
        self.fps_counter = 0
        self.fps_last_time = time.time()
        self.record_frame_count = 0
        self.last_ip = "..."

        self.filter_f1 = SignalFilter(median_window=7, ema_alpha=0.08)
        self.filter_f2 = SignalFilter(median_window=7, ema_alpha=0.08)

        self.replay_data = []
        self.replay_index = 0
        self.replay_timer = QtCore.QTimer()
        self.replay_timer.timeout.connect(self.process_replay_step)
        self.is_playing = False

        self.size = None
        self.num_points = 0
        self.layout_file = None

        self.zero_offset = np.array([], dtype=np.float32)
        self.imu_offsets = {'front': [0.0, 0.0, 0.0], 'heel': [0.0, 0.0, 0.0]}

        self.flex_calib = {'f1_straight': 1800, 'f1_bent': 2500, 'f2_straight': 1800, 'f2_bent': 2500}
        self.calib_file = f"calib_{self.side}.json"
        self.load_calibration()

        self.mag_calib_file = f"mag_calib_{self.side}.json"
        self.mag_apply_calib = True
        self.mag_calib = {
            'imu1': {'offset': [0.0, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0]},
            'imu2': {'offset': [0.0, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0]},
        }
        self.mag_collecting = False
        self.mag_samples = {'imu1': [], 'imu2': []}
        self.mag_collect_frames = 0
        self.load_mag_calibration()

        self.fusion_enabled = True
        self.fusion_use_mag = True
        self.fusion_drive_3d = False
        self.fusion_export_cols = True
        self.fusion_beta = 0.08
        self.fusion = {
            'imu1': MadgwickAHRS(sample_freq=100.0, beta=self.fusion_beta),
            'imu2': MadgwickAHRS(sample_freq=100.0, beta=self.fusion_beta),
        }
        self.fusion_initialized = {'imu1': False, 'imu2': False}
        self.mag_norm_ema = {'imu1': None, 'imu2': None}
        self.mag_valid_last = {'imu1': True, 'imu2': True}
        self.fusion_frame_counter = 0

        self.last_imu_raw = {'front': [0, 0, 0], 'heel': [0, 0, 0]}

        self.grid_w = 60
        self.grid_h = 180
        self.heatmap_grid = np.zeros((self.grid_h, self.grid_w))

        init_size = "42" if os.path.exists(LAYOUT_FILES.get("42", "")) else "38"
        if init_size not in SIZE_CONFIGS:
            init_size = list(SIZE_CONFIGS.keys())[0]
        self.apply_size(init_size, refresh_ui=False)

        self.init_ui()
        self.update_theme(0)
        self.update_colormap(0)

        self.render_timer = QtCore.QTimer()
        self.render_timer.timeout.connect(self.render_ui)
        self.render_timer.start(33)

    def load_calibration(self):
        if os.path.exists(self.calib_file):
            try:
                with open(self.calib_file, 'r', encoding='utf-8') as f:
                    self.flex_calib = json.load(f)
            except Exception:
                pass

    def save_calibration(self):
        try:
            with open(self.calib_file, 'w', encoding='utf-8') as f:
                json.dump(self.flex_calib, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def load_mag_calibration(self):
        if not os.path.exists(self.mag_calib_file):
            return
        try:
            with open(self.mag_calib_file, 'r', encoding='utf-8') as f:
                d = json.load(f)
            for k in ['imu1', 'imu2']:
                if k in d and isinstance(d[k], dict):
                    off = d[k].get('offset', [0, 0, 0])
                    scl = d[k].get('scale', [1, 1, 1])
                    if len(off) == 3 and len(scl) == 3:
                        self.mag_calib[k]['offset'] = [float(x) for x in off]
                        self.mag_calib[k]['scale'] = [float(x) for x in scl]
        except Exception:
            pass

    def save_mag_calibration(self):
        try:
            payload = {
                'created': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'mag_axis_mode': MAG_AXIS_MODE,
                'units': 'counts',
                'imu1': self.mag_calib['imu1'],
                'imu2': self.mag_calib['imu2'],
            }
            with open(self.mag_calib_file, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Save Failed", f"Failed to save mag calibration: {e}")

    def clear_mag_calibration(self):
        self.mag_calib = {
            'imu1': {'offset': [0.0, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0]},
            'imu2': {'offset': [0.0, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0]},
        }
        try:
            if os.path.exists(self.mag_calib_file):
                os.remove(self.mag_calib_file)
        except Exception:
            pass
        if hasattr(self, 'lbl_mag_status'):
            self.lbl_mag_status.setText("Mag Calib: Cleared")

    def _apply_mag_calib(self, imu_key: str, mag_xyz):
        try:
            if (not self.mag_apply_calib) or (imu_key not in self.mag_calib):
                return [float(mag_xyz[0]), float(mag_xyz[1]), float(mag_xyz[2])]
            off = np.array(self.mag_calib[imu_key]['offset'], dtype=np.float32)
            scl = np.array(self.mag_calib[imu_key]['scale'], dtype=np.float32)
            m = np.array(mag_xyz, dtype=np.float32)
            return ((m - off) * scl).astype(np.float32).tolist()
        except Exception:
            return [float(mag_xyz[0]), float(mag_xyz[1]), float(mag_xyz[2])]

    def start_mag_collect(self):
        self.mag_collecting = True
        self.mag_samples = {'imu1': [], 'imu2': []}
        self.mag_collect_frames = 0
        if hasattr(self, 'lbl_mag_status'):
            self.lbl_mag_status.setText("Mag Calib: Sampling...0 frames")

    def finish_mag_collect(self):
        if not self.mag_collecting:
            return
        self.mag_collecting = False
        try:
            n1 = len(self.mag_samples['imu1'])
            n2 = len(self.mag_samples['imu2'])
            if min(n1, n2) < 300:
                QtWidgets.QMessageBox.warning(self, "Not enough samples", f"Not enough frames (imu1={n1}, imu2={n2} ).")
                return

            for k in ['imu1', 'imu2']:
                arr = np.array(self.mag_samples[k], dtype=np.float32)
                mn = arr.min(axis=0)
                mx = arr.max(axis=0)
                offset = (mx + mn) / 2.0
                half = (mx - mn) / 2.0
                half = np.where(np.abs(half) < 1e-3, 1.0, half)
                r = float(np.mean(half))
                scale = (r / half).astype(np.float32)
                self.mag_calib[k]['offset'] = offset.astype(np.float32).tolist()
                self.mag_calib[k]['scale'] = scale.astype(np.float32).tolist()

            self.save_mag_calibration()
            if hasattr(self, 'lbl_mag_status'):
                self.lbl_mag_status.setText(f"Mag Calib: Saved ({self.mag_calib_file})")
            QtWidgets.QMessageBox.information(self, "Done", f"{self.side} mag calibration saved.")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Failed", f"Mag calibration computation failed: {e}")

    def reset_fusion(self):
        try:
            for k in ['imu1', 'imu2']:
                self.fusion[k].reset(None)
                self.fusion_initialized[k] = False
            self.mag_norm_ema = {'imu1': None, 'imu2': None}
            self.mag_valid_last = {'imu1': True, 'imu2': True}
            if hasattr(self, 'lbl_fusion_status'):
                self.lbl_fusion_status.setText("9-axis fusion: reset")
        except Exception:
            pass

    def set_fusion_beta(self, v: float):
        try:
            self.fusion_beta = float(v)
            for k in ['imu1', 'imu2']:
                self.fusion[k].set_beta(self.fusion_beta)
        except Exception:
            pass

    def _mag_is_valid(self, imu_key: str, mag_xyz) -> bool:
        try:
            if mag_xyz is None or len(mag_xyz) != 3:
                return False
            mx, my, mz = float(mag_xyz[0]), float(mag_xyz[1]), float(mag_xyz[2])
            mnorm = (mx*mx + my*my + mz*mz) ** 0.5
            if not (50.0 < mnorm < 50000.0):
                return False
            ema = self.mag_norm_ema.get(imu_key, None)
            if ema is None:
                self.mag_norm_ema[imu_key] = mnorm
                return True
            ema2 = 0.95 * float(ema) + 0.05 * mnorm
            self.mag_norm_ema[imu_key] = ema2
            if abs(mnorm - ema2) / (ema2 + 1e-6) > 0.60:
                return False
            return True
        except Exception:
            return False

    def apply_size(self, size_label: str, refresh_ui: bool = True):
        if size_label not in SIZE_CONFIGS:
            return
        if getattr(self, 'size', None) == size_label and getattr(self, 'layout_file', None):
            return

        self.size = size_label
        self.num_points = int(SIZE_CONFIGS[size_label]["num_points"])
        self.layout_file = LAYOUT_FILES[size_label]
        self.zero_offset = np.full(self.num_points, 1025.0, dtype=np.float32)

        self.load_layout()

        if refresh_ui and hasattr(self, 'view'):
            try:
                self.view.setRange(xRange=(self.phys_min_x, self.phys_max_x), yRange=(self.phys_min_y, self.phys_max_y))
                self.img_item.setRect(QtCore.QRectF(self.phys_min_x, self.phys_min_y,
                                                    self.phys_max_x - self.phys_min_x, self.phys_max_y - self.phys_min_y))
                self.scatter.setData(pos=np.array([d['pos'] for d in self.spots_data]), size=8)
            except Exception as e:
                print(f"[{self.side}] apply_size refresh_ui error: {e}")

        if self.latest_data is not None:
            try:
                if len(self.latest_data[0]) != self.num_points:
                    self.latest_data = None
            except Exception:
                self.latest_data = None

    def _fallback_layout(self):
        n = int(self.num_points) if self.num_points else 1
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))

        coords = []
        spots = []
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx >= n:
                    break
                x = float(c * 10.0)
                y = float(r * 10.0)
                coords.append([x, y])
                spots.append({'pos': (x, y), 'data': idx})
                idx += 1

        self.coords_map = np.array(coords, dtype=np.float32)
        self.spots_data = spots
        self.phys_min_x, self.phys_max_x = float(np.min(self.coords_map[:, 0])), float(np.max(self.coords_map[:, 0]))
        self.phys_min_y, self.phys_max_y = float(np.min(self.coords_map[:, 1])), float(np.max(self.coords_map[:, 1]))

        sx = (self.grid_w - 1) / (self.phys_max_x - self.phys_min_x + 0.1)
        sy = (self.grid_h - 1) / (self.phys_max_y - self.phys_min_y + 0.1)
        self.idx_r = np.array([max(0, min(self.grid_h - 1, int((y - self.phys_min_y) * sy))) for x, y in self.coords_map])
        self.idx_c = np.array([max(0, min(self.grid_w - 1, int((x - self.phys_min_x) * sx))) for x, y in self.coords_map])

    def load_layout(self):
        try:
            with open(self.layout_file, "r", encoding='utf-8') as f:
                data = json.load(f)

            valid = []
            for i in data:
                if not isinstance(i, dict):
                    continue
                if not all(k in i for k in ('r', 'c', 'x', 'y')):
                    continue
                try:
                    rr = int(i['r']) - 1
                    cc = int(i['c']) - 1
                    xx = float(i['x'])
                    yy = float(i['y'])
                except Exception:
                    continue
                valid.append({'r': rr, 'c': cc, 'x': xx, 'y': yy})

            if len(valid) == 0:
                raise Exception("Layout file is empty or invalid")

            valid.sort(key=lambda x: (x['r'], x['c']))
            xs = [p['x'] for p in valid]
            ys = [p['y'] for p in valid]
            self.phys_min_x, self.phys_max_x = float(min(xs)), float(max(xs))
            max_y_src = float(max(ys))

            self.coords_map = []
            self.spots_data = []
            for p in valid:
                rx = self.phys_max_x - (p['x'] - self.phys_min_x) if self.is_right else p['x']
                ry = max_y_src - p['y']
                self.coords_map.append([rx, ry])
                self.spots_data.append({'pos': (rx, ry), 'data': len(self.coords_map) - 1})

            self.coords_map = np.array(self.coords_map, dtype=np.float32)
            self.phys_min_y, self.phys_max_y = float(np.min(self.coords_map[:, 1])), float(np.max(self.coords_map[:, 1]))

            sx = (self.grid_w - 1) / (self.phys_max_x - self.phys_min_x + 0.1)
            sy = (self.grid_h - 1) / (self.phys_max_y - self.phys_min_y + 0.1)
            self.idx_r = np.array([max(0, min(self.grid_h - 1, int((y - self.phys_min_y) * sy))) for x, y in self.coords_map])
            self.idx_c = np.array([max(0, min(self.grid_w - 1, int((x - self.phys_min_x) * sx))) for x, y in self.coords_map])

        except Exception as e:
            print(f"[{self.side}] Layout load failed: {e}")
            self._fallback_layout()

    def init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        self.lbl_title = QtWidgets.QLabel(f"🔷 {self.side} (IP: ...)")
        self.lbl_title.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {'#CCAA00' if self.is_right else '#00AACC'};")
        top.addWidget(self.lbl_title)

        self.btn_mode = QtWidgets.QPushButton("Switch to Replay Mode")
        self.btn_mode.clicked.connect(self.toggle_mode)
        top.addWidget(self.btn_mode)
        layout.addLayout(top)

        content = QtWidgets.QHBoxLayout()
        layout.addLayout(content)

        v_2d = QtWidgets.QVBoxLayout()
        self.pg_win = pg.GraphicsLayoutWidget()
        self.view = self.pg_win.addViewBox(invertY=True)
        self.view.setAspectLocked(True)
        self.view.setRange(xRange=(self.phys_min_x, self.phys_max_x), yRange=(self.phys_min_y, self.phys_max_y))

        self.img_item = pg.ImageItem(image=np.zeros((self.grid_w, self.grid_h)))
        self.view.addItem(self.img_item)
        self.img_item.setRect(QtCore.QRectF(self.phys_min_x, self.phys_min_y,
                                            self.phys_max_x - self.phys_min_x, self.phys_max_y - self.phys_min_y))

        self.scatter = pg.ScatterPlotItem(size=8)
        self.view.addItem(self.scatter)
        self.scatter.setData(pos=np.array([d['pos'] for d in self.spots_data]), size=8)
        self.cop = pg.ScatterPlotItem(size=30, symbol='+', brush='r')
        self.view.addItem(self.cop)
        v_2d.addWidget(self.pg_win)

        self.replay_ctrl = QtWidgets.QWidget()
        h_rep = QtWidgets.QHBoxLayout(self.replay_ctrl)
        b_load = QtWidgets.QPushButton("📂")
        b_load.setFixedWidth(30)
        b_load.clicked.connect(self.load_replay)
        self.b_play = QtWidgets.QPushButton("▶")
        self.b_play.setFixedWidth(30)
        self.b_play.clicked.connect(self.play_replay)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.sliderPressed.connect(self.pause_replay)
        self.slider.sliderReleased.connect(self.seek_replay)
        self.lbl_rep_time = QtWidgets.QLabel("0/0")
        h_rep.addWidget(b_load)
        h_rep.addWidget(self.b_play)
        h_rep.addWidget(self.slider)
        h_rep.addWidget(self.lbl_rep_time)
        v_2d.addWidget(self.replay_ctrl)
        self.replay_ctrl.setVisible(False)
        content.addLayout(v_2d, stretch=2)

        v_3d = QtWidgets.QVBoxLayout()
        self.gl_view = gl.GLViewWidget()
        self.gl_view.setCameraPosition(distance=300, elevation=45, azimuth=90)
        try:
            if mesh is None:
                raise Exception("numpy-stl 未安装")
            stl = mesh.Mesh.from_file(MODEL_FILE)
            if not self.is_right:
                stl.x *= -1
            c = (np.max(stl.vectors, axis=(0, 1)) + np.min(stl.vectors, axis=(0, 1))) / 2
            stl.x -= c[0]
            stl.y -= c[1]
            stl.z -= c[2]
            m = gl.MeshData(vertexes=stl.vectors.reshape(-1, 3), faces=np.arange(len(stl.vectors) * 3).reshape(-1, 3))
            self.mesh = gl.GLMeshItem(meshdata=m, smooth=True, shader='shaded', color=(1.0, 1.0, 1.0, 1.0))
            self.gl_view.addItem(self.mesh)
        except Exception:
            self.mesh = gl.GLBoxItem(size=QtGui.QVector3D(40, 100, 10))
            self.gl_view.addItem(self.mesh)
        self.gl_view.addItem(gl.GLGridItem())
        self.lbl_imu = QtWidgets.QLabel("IMU Ready")
        self.lbl_imu.setStyleSheet("color: #00FF00;")
        v_3d.addWidget(self.gl_view)
        v_3d.addWidget(self.lbl_imu)
        content.addLayout(v_3d, stretch=2)

        tabs = QtWidgets.QTabWidget()
        tabs.setFixedWidth(300)
        tabs.setStyleSheet("QLabel { color: white; } QCheckBox { color: white; } QGroupBox { color: white; }")

        t1 = QtWidgets.QWidget()
        l1 = QtWidgets.QVBoxLayout(t1)
        b_z1 = QtWidgets.QPushButton("Tare Pressure")
        b_z1.clicked.connect(self.tare_press)
        b_z2 = QtWidgets.QPushButton("Tare IMU")
        b_z2.clicked.connect(self.tare_imu)
        l1.addWidget(b_z1)
        l1.addWidget(b_z2)
        l1.addWidget(QtWidgets.QLabel("Noise Threshold:"))
        s1 = QtWidgets.QSlider(1)
        s1.setRange(0, 100)
        s1.setValue(15)
        self.s_th = s1
        l1.addWidget(s1)
        l1.addWidget(QtWidgets.QLabel("Sensitivity:"))
        s2 = QtWidgets.QSlider(1)
        s2.setRange(1, 200)
        s2.setValue(30)
        self.s_sens = s2
        l1.addWidget(s2)
        l1.addWidget(QtWidgets.QLabel("Smoothing:"))
        s3 = QtWidgets.QSlider(1)
        s3.setRange(5, 50)
        s3.setValue(15)
        self.s_blur = s3
        l1.addWidget(s3)
        l1.addStretch()

        t2 = QtWidgets.QWidget()
        l2 = QtWidgets.QVBoxLayout(t2)
        c1 = QtWidgets.QCheckBox("Show Sensors")
        c1.setChecked(True)
        c1.toggled.connect(lambda s: self.scatter.setVisible(s))
        l2.addWidget(c1)
        c2 = QtWidgets.QCheckBox("Show Heatmap")
        c2.setChecked(True)
        c2.toggled.connect(lambda s: self.img_item.setVisible(s))
        l2.addWidget(c2)
        c3 = QtWidgets.QCheckBox("Show COP")
        c3.setChecked(True)
        c3.toggled.connect(lambda s: self.cop.setVisible(s))
        l2.addWidget(c3)
        l2.addWidget(QtWidgets.QLabel("Marker Size:"))
        s4 = QtWidgets.QSlider(1)
        s4.setRange(2, 30)
        s4.setValue(8)
        s4.valueChanged.connect(lambda v: self.scatter.setSize(v))
        l2.addWidget(s4)
        l2.addStretch()

        t3 = QtWidgets.QWidget()
        l3 = QtWidgets.QVBoxLayout(t3)
        l3.addWidget(QtWidgets.QLabel("Battery Voltage:"))
        self.lbl_bat = QtWidgets.QLabel("0.00V")
        l3.addWidget(self.lbl_bat)
        self.pb_bat = QtWidgets.QProgressBar()
        l3.addWidget(self.pb_bat)

        l3.addWidget(QtWidgets.QLabel("Flex Sensor 1:"))
        self.pb_f1 = QtWidgets.QProgressBar()
        self.pb_f1.setRange(0, 100)
        l3.addWidget(self.pb_f1)
        self.lbl_f1 = QtWidgets.QLabel("Raw: 0")
        l3.addWidget(self.lbl_f1)

        l3.addWidget(QtWidgets.QLabel("Flex Sensor 2:"))
        self.pb_f2 = QtWidgets.QProgressBar()
        self.pb_f2.setRange(0, 100)
        l3.addWidget(self.pb_f2)
        self.lbl_f2 = QtWidgets.QLabel("Raw: 0")
        l3.addWidget(self.lbl_f2)

        h_c = QtWidgets.QHBoxLayout()
        b_c1 = QtWidgets.QPushButton("Calibrate Flat")
        b_c1.clicked.connect(self.cal_flat)
        b_c2 = QtWidgets.QPushButton("Calibrate Bent")
        b_c2.clicked.connect(self.cal_bent)
        h_c.addWidget(b_c1)
        h_c.addWidget(b_c2)
        l3.addLayout(h_c)

        g_mag = QtWidgets.QGroupBox("Mag Calibration")
        v_mag = QtWidgets.QVBoxLayout(g_mag)
        self.lbl_mag_status = QtWidgets.QLabel("Mag Calib: Not calibrated" if not os.path.exists(self.mag_calib_file) else f"Mag Calib: Loaded ({self.mag_calib_file})")
        v_mag.addWidget(self.lbl_mag_status)
        v_mag.addWidget(QtWidgets.QLabel(f"Current mag axis fix: {MAG_AXIS_MODE}"))
        self.chk_mag_apply = QtWidgets.QCheckBox("Apply mag calibration")
        self.chk_mag_apply.setChecked(self.mag_apply_calib)
        self.chk_mag_apply.toggled.connect(lambda s: setattr(self, 'mag_apply_calib', bool(s)))
        v_mag.addWidget(self.chk_mag_apply)

        h_mag = QtWidgets.QHBoxLayout()
        self.btn_mag_start = QtWidgets.QPushButton("Start Sampling")
        self.btn_mag_start.clicked.connect(self.start_mag_collect)
        self.btn_mag_save = QtWidgets.QPushButton("Save Parameters")
        self.btn_mag_save.clicked.connect(self.finish_mag_collect)
        self.btn_mag_clear = QtWidgets.QPushButton("Clear Calibration")
        self.btn_mag_clear.clicked.connect(self.clear_mag_calibration)
        h_mag.addWidget(self.btn_mag_start)
        h_mag.addWidget(self.btn_mag_save)
        h_mag.addWidget(self.btn_mag_clear)
        v_mag.addLayout(h_mag)
        l3.addWidget(g_mag)

        g_fusion = QtWidgets.QGroupBox("9-axis Fusion")
        v_fus = QtWidgets.QVBoxLayout(g_fusion)

        self.chk_fusion_en = QtWidgets.QCheckBox("Enable 9-axis fusion")
        self.chk_fusion_en.setChecked(self.fusion_enabled)
        self.chk_fusion_en.toggled.connect(lambda s: setattr(self, 'fusion_enabled', bool(s)))
        v_fus.addWidget(self.chk_fusion_en)

        self.chk_fusion_mag = QtWidgets.QCheckBox("Use magnetometer for yaw update")
        self.chk_fusion_mag.setChecked(self.fusion_use_mag)
        self.chk_fusion_mag.toggled.connect(lambda s: setattr(self, 'fusion_use_mag', bool(s)))
        v_fus.addWidget(self.chk_fusion_mag)

        self.chk_fusion_drive = QtWidgets.QCheckBox("Drive 3D attitude with 9-axis fusion")
        self.chk_fusion_drive.setChecked(self.fusion_drive_3d)
        self.chk_fusion_drive.toggled.connect(lambda s: setattr(self, 'fusion_drive_3d', bool(s)))
        v_fus.addWidget(self.chk_fusion_drive)

        self.chk_fusion_export = QtWidgets.QCheckBox("Append 9-axis fusion columns to CSV")
        self.chk_fusion_export.setChecked(self.fusion_export_cols)
        self.chk_fusion_export.toggled.connect(lambda s: setattr(self, 'fusion_export_cols', bool(s)))
        v_fus.addWidget(self.chk_fusion_export)

        h_beta = QtWidgets.QHBoxLayout()
        h_beta.addWidget(QtWidgets.QLabel("Beta:"))
        self.spin_beta = QtWidgets.QDoubleSpinBox()
        self.spin_beta.setRange(0.01, 1.0)
        self.spin_beta.setSingleStep(0.01)
        self.spin_beta.setValue(self.fusion_beta)
        self.spin_beta.valueChanged.connect(self.set_fusion_beta)
        h_beta.addWidget(self.spin_beta)
        self.btn_fusion_reset = QtWidgets.QPushButton("Reset Fusion")
        self.btn_fusion_reset.clicked.connect(self.reset_fusion)
        h_beta.addWidget(self.btn_fusion_reset)
        v_fus.addLayout(h_beta)

        self.lbl_fusion_status = QtWidgets.QLabel("9-axis fusion: waiting for data")
        v_fus.addWidget(self.lbl_fusion_status)
        l3.addWidget(g_fusion)

        self.lbl_fps = QtWidgets.QLabel("FPS: 0")
        l3.addWidget(self.lbl_fps)
        l3.addStretch()

        tabs.addTab(t1, "Signals")
        tabs.addTab(t2, "Visual")
        tabs.addTab(t3, "System")
        content.addWidget(tabs)

    def receive_data(self, data):
        if self.mode != "LIVE":
            return

        try:
            fp0 = data[5] if len(data) > 5 else None
            size_label = fp0.get('size', None) if isinstance(fp0, dict) else None
            if size_label in SIZE_CONFIGS and size_label != getattr(self, 'size', None):
                self.apply_size(size_label, refresh_ui=True)
        except Exception:
            pass

        fp = data[5]
        raw_f1 = fp['flex'][0]
        raw_f2 = fp['flex'][1]
        smooth_f1 = int(self.filter_f1.update(raw_f1))
        smooth_f2 = int(self.filter_f2.update(raw_f2))
        fp['flex'][0] = smooth_f1
        fp['flex'][1] = smooth_f2

        if self.mag_collecting:
            try:
                for k in ['imu1', 'imu2']:
                    m = fp[k].get('mag', None)
                    if m is not None and len(m) == 3:
                        self.mag_samples[k].append([float(m[0]), float(m[1]), float(m[2])])
                self.mag_collect_frames += 1
                if hasattr(self, 'lbl_mag_status') and (self.mag_collect_frames % 20 == 0):
                    self.lbl_mag_status.setText(f"Mag Calib: Sampling...{self.mag_collect_frames} frames")
            except Exception:
                pass

        try:
            for k in ['imu1', 'imu2']:
                m = fp[k].get('mag', None)
                if m is not None and len(m) == 3:
                    fp[k]['mag'] = self._apply_mag_calib(k, m)
        except Exception:
            pass

        ui_imu_for_display = data[4]
        if self.fusion_enabled:
            try:
                for k in ['imu1', 'imu2']:
                    imu = fp[k]
                    if (not self.fusion_initialized.get(k, False)) and ('quat' in imu) and len(imu['quat']) == 4:
                        q0, q1, q2, q3 = [float(x) for x in imu['quat']]
                        self.fusion[k].reset([q0, q1, q2, q3])
                        self.fusion_initialized[k] = True

                    ax, ay, az = [float(x) for x in imu.get('acc', [0, 0, 0])]
                    gx_d, gy_d, gz_d = [float(x) for x in imu.get('gyro', [0, 0, 0])]
                    gx = gx_d * math.pi / 180.0
                    gy = gy_d * math.pi / 180.0
                    gz = gz_d * math.pi / 180.0

                    mag = imu.get('mag', None)
                    mag_ok = False
                    if self.fusion_use_mag and self._mag_is_valid(k, mag):
                        mag_ok = True
                        mx, my, mz = float(mag[0]), float(mag[1]), float(mag[2])
                        self.fusion[k].update(gx, gy, gz, ax, ay, az, mx, my, mz)
                    else:
                        self.fusion[k].update_imu(gx, gy, gz, ax, ay, az)

                    q9 = self.fusion[k].q
                    imu['quat9'] = [float(q9[0]), float(q9[1]), float(q9[2]), float(q9[3])]
                    imu['angle9'] = quat_to_euler_deg(q9)
                    imu['mag_valid'] = bool(mag_ok)
                    self.mag_valid_last[k] = bool(mag_ok)

                if getattr(self, 'fusion_drive_3d', False):
                    try:
                        ui_imu_for_display = {
                            'front': fp['imu1'].get('angle9', ui_imu_for_display.get('front')),
                            'heel': fp['imu2'].get('angle9', ui_imu_for_display.get('heel')),
                        }
                    except Exception:
                        pass

                self.fusion_frame_counter += 1
                if hasattr(self, 'lbl_fusion_status') and (self.fusion_frame_counter % 20 == 0):
                    s1 = 'OK' if self.mag_valid_last.get('imu1', True) else 'NO'
                    s2 = 'OK' if self.mag_valid_last.get('imu2', True) else 'NO'
                    self.lbl_fusion_status.setText(f"9-axis fusion: running | Mag imu1:{s1} imu2:{s2} | beta={self.fusion_beta:.2f}")
            except Exception:
                pass

        self.latest_data = (data[0], smooth_f1, smooth_f2, data[3], ui_imu_for_display, fp)
        self.last_ip = fp['ip']
        self.lbl_title.setText(f"🔷 {self.side} (IP: {self.last_ip})")

        # =========================================================
        # 录制 CSV（★添加了 Unix_Time_s）
        # =========================================================
        if self.is_recording and self.csv_writer:
            try:
                linear_time = self.record_frame_count * 0.010
                self.record_frame_count += 1
                time_str = f"{linear_time:.3f}"
                
                # ★ 新增：计算精确绝对时间
                current_unix_time = getattr(self, 'record_unix_start', time.time()) + linear_time
                
                # ★ 写入前两列（绝对时间, 相对时间）
                row = [f"{current_unix_time:.6f}", time_str]
                row.extend(fp['press'].tolist())
                row.extend([smooth_f1, smooth_f2])
                row.append(fp['bat'])

                for imu in [fp['imu1'], fp['imu2']]:
                    row.append(imu['time_str'])
                    row.extend([float(x) for x in imu['acc']])
                    row.extend([float(x) for x in imu['gyro']])
                    row.extend([float(x) for x in imu['angle']])
                    row.extend([float(x) for x in imu['mag']])
                    row.extend([float(x) for x in imu['quat']])

                if getattr(self, 'record_export_fusion', False):
                    for imu in [fp['imu1'], fp['imu2']]:
                        ang9 = imu.get('angle9', [0.0, 0.0, 0.0])
                        q9 = imu.get('quat9', [0.0, 0.0, 0.0, 0.0])
                        mv = 1 if imu.get('mag_valid', False) else 0
                        row.extend([float(ang9[0]), float(ang9[1]), float(ang9[2])])
                        row.extend([float(q) for q in q9])
                        row.append(int(mv))

                self.csv_writer.writerow(row)
                self.csv_file.flush()
            except Exception as e:
                print(f"[{self.side}] Write Error: {e}")

    def toggle_mode(self):
        if self.mode == "LIVE":
            self.mode = "REPLAY"
            self.btn_mode.setText("Switch to Live Mode")
            self.replay_ctrl.setVisible(True)
            self.lbl_title.setText(f"🟠 {self.side} (Replay Mode)")
        else:
            self.mode = "LIVE"
            self.btn_mode.setText("Switch to Replay Mode")
            self.replay_ctrl.setVisible(False)
            self.replay_timer.stop()
            self.lbl_title.setText(f"🔷 {self.side} (IP: {self.last_ip})")

    def load_replay(self):
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV (*.csv)")
        if not fname:
            return
        try:
            with open(fname, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    raise Exception("CSV file is empty")

                try:
                    flex1_idx = header.index('Flex1')
                    num_points = flex1_idx - 2 # 考虑了增加的一列 Unix_Time_s
                except Exception:
                    num_points = len([c for c in header if str(c).startswith('P_')])

                size_guess = NUM_POINTS_TO_SIZE.get(num_points, None)
                if size_guess in SIZE_CONFIGS:
                    self.apply_size(size_guess, refresh_ui=True)
                else:
                    raise Exception(f"Unsupported number of points: {num_points}")

                idx_f1 = 2 + num_points # 修改了索引起点
                idx_f2 = idx_f1 + 1
                idx_bat = idx_f1 + 2
                base = 2 + num_points + 3
                imu_block = 17
                roll_off, pitch_off, yaw_off = 7, 8, 9
                idx_r1 = base + roll_off
                idx_p1 = base + pitch_off
                idx_y1 = base + yaw_off
                idx_r2 = base + imu_block + roll_off
                idx_p2 = base + imu_block + pitch_off
                idx_y2 = base + imu_block + yaw_off

                self.replay_data = []
                for row in reader:
                    if not row:
                        continue
                    try:
                        press = np.array([float(x) for x in row[2:2 + num_points]], dtype=np.float32)
                        f1 = int(float(row[idx_f1]))
                        f2 = int(float(row[idx_f2]))
                        bat = int(float(row[idx_bat]))

                        r1 = float(row[idx_r1])
                        p1 = float(row[idx_p1])
                        y1 = float(row[idx_y1])
                        r2 = float(row[idx_r2])
                        p2 = float(row[idx_p2])
                        y2 = float(row[idx_y2])
                        ui_imu = {'front': [r1, p1, y1], 'heel': [r2, p2, y2]}
                        self.replay_data.append((press, f1, f2, bat, ui_imu, None))
                    except Exception:
                        pass

            self.slider.setRange(0, len(self.replay_data) - 1)
            self.lbl_rep_time.setText(f"0/{len(self.replay_data)}")
            self.replay_index = 0
            QtWidgets.QMessageBox.information(self, "Loaded", f"Frames: {len(self.replay_data)}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Error", str(e))

    def play_replay(self):
        if self.is_playing:
            self.is_playing = False
            self.replay_timer.stop()
            self.b_play.setText("▶")
        else:
            self.is_playing = True
            self.replay_timer.start(20)
            self.b_play.setText("||")

    def pause_replay(self):
        self.is_playing = False
        self.replay_timer.stop()
        self.b_play.setText("▶")

    def seek_replay(self):
        self.replay_index = self.slider.value()
        self.process_replay_step()

    def process_replay_step(self):
        if not self.replay_data:
            return
        if self.replay_index >= len(self.replay_data):
            self.pause_replay()
            self.replay_index = 0
            return
        self.slider.blockSignals(True)
        self.slider.setValue(self.replay_index)
        self.slider.blockSignals(False)
        self.latest_data = self.replay_data[self.replay_index]
        self.lbl_rep_time.setText(f"{self.replay_index}/{len(self.replay_data)}")
        self.replay_index += 1

    def render_ui(self):
        if self.latest_data is None:
            return
        press_raw, f1, f2, bat, ui_imu, _ = self.latest_data

        if press_raw is None:
            return
        if len(self.zero_offset) != len(press_raw):
            return
        if hasattr(self, 'coords_map') and len(self.coords_map) != len(press_raw):
            return

        vals = press_raw - self.zero_offset
        vals[vals < self.s_th.value()] = 0
        vals *= (self.s_sens.value() / 10.0)

        if self.scatter.isVisible():
            brushes = [pg.mkBrush(80, 80, 80, 50) if v <= 0 else pg.mkBrush(255, 50, 50, int(min(255, v * 2))) for v in vals]
            self.scatter.setBrush(brushes)

        if self.img_item.isVisible():
            self.heatmap_grid.fill(0)
            mask = vals > 0
            if np.any(mask):
                self.heatmap_grid[self.idx_r[mask], self.idx_c[mask]] = vals[mask]
            if gaussian_filter is None:
                disp = self.heatmap_grid / 50.0
            else:
                disp = gaussian_filter(self.heatmap_grid, sigma=self.s_blur.value() / 10.0) / 50.0
            self.img_item.setImage(disp.T, autoLevels=False, levels=(0, 1.0))

        total = float(np.sum(vals))
        if total > 300:
            cx = float(np.sum(vals * self.coords_map[:, 0]) / total)
            cy = float(np.sum(vals * self.coords_map[:, 1]) / total)
            self.cop.setData([cx], [cy])

        if not self.is_right:
            hr, hp, hy = ui_imu['heel']
            fr, fp, fy = ui_imu['front']
            hr_gl = -hr
            hp_gl = hp
            fr_gl = -fr
            fp_gl = fp
            self.last_imu_raw['heel'] = [hr_gl, hp_gl, hy]
            hr_gl -= self.imu_offsets['heel'][0]
            hp_gl -= self.imu_offsets['heel'][1]
            hy -= self.imu_offsets['heel'][2]
            self.mesh.resetTransform()
            self.mesh.rotate(hy, 0, 0, 1)
            self.mesh.rotate(hp_gl, 1, 0, 0)
            self.mesh.rotate(hr_gl, 0, 1, 0)
            self.lbl_imu.setText(f"R:{hr_gl:.0f} P:{hp_gl:.0f} Y:{hy:.0f}")
        else:
            raw = ui_imu['heel']
            self.last_imu_raw['heel'] = raw
            hx = (raw[1] - self.imu_offsets['heel'][1]) * -1
            hy = (raw[0] - self.imu_offsets['heel'][0]) * 1
            hz = (raw[2] - self.imu_offsets['heel'][2]) * 1
            self.mesh.resetTransform()
            self.mesh.rotate(hz, 0, 0, 1)
            self.mesh.rotate(hy, 0, 1, 0)
            self.mesh.rotate(hx, 1, 0, 0)
            self.lbl_imu.setText(f"R:{hy:.0f} P:{hx:.0f} Y:{hz:.0f}")

        def mapf(v, s, b):
            return int(max(0, min(100, (v - s) / (b - s + 0.1) * 100)))

        v1 = mapf(f1, self.flex_calib['f1_straight'], self.flex_calib['f1_bent'])
        v2 = mapf(f2, self.flex_calib['f2_straight'], self.flex_calib['f2_bent'])
        self.pb_f1.setValue(v1)
        self.lbl_f1.setText(f"Raw: {f1}")
        self.pb_f2.setValue(v2)
        self.lbl_f2.setText(f"Raw: {f2}")

        v_bat = (bat / 4095.0) * 10
        self.lbl_bat.setText(f"{v_bat:.2f}V")
        if v_bat > 4.25:
            pct = 100
        else:
            pct = max(0, min(100, (v_bat - 2.7) / (4.2 - 2.7) * 100))
        self.pb_bat.setValue(int(pct))
        if v_bat < 3.3 and v_bat < 4.2:
            self.pb_bat.setStyleSheet("QProgressBar::chunk { background-color: #FF4444; }")
        else:
            self.pb_bat.setStyleSheet("QProgressBar::chunk { background-color: #00AA00; }")

        self.fps_counter += 1
        if time.time() - self.fps_last_time > 1.0:
            self.lbl_fps.setText(f"FPS: {self.fps_counter}")
            self.fps_counter = 0
            self.fps_last_time = time.time()

    def update_colormap(self, idx):
        maps = [
            ([0, 0.3, 0.7, 1], [[0, 0, 0, 0], [0, 100, 255, 180], [0, 255, 255, 230], [255, 255, 255, 255]]),
            ([0, 0.3, 0.7, 1], [[0, 0, 0, 0], [140, 0, 200, 180], [255, 0, 255, 230], [255, 200, 255, 255]]),
            ([0, 0.3, 0.7, 1], [[0, 0, 0, 0], [0, 180, 0, 180], [50, 255, 50, 230], [255, 255, 0, 255]]),
            ([0, 0.25, 0.6, 1], [[0, 0, 0, 0], [180, 0, 0, 180], [255, 120, 0, 230], [255, 255, 200, 255]]),
            ([0, 0.2, 0.4, 0.6, 0.8, 1],
             [[0, 0, 0, 0], [0, 0, 255, 200], [0, 255, 255, 255], [0, 255, 0, 255], [255, 255, 0, 255], [255, 0, 0, 255]]),
            ([0, 0.3, 0.6, 1], [[0, 0, 0, 0], [0, 200, 150, 180], [100, 255, 100, 220], [150, 100, 255, 255]])
        ]
        if idx >= len(maps):
            idx = 0
        pos, color = maps[idx]
        self.img_item.setLookupTable(pg.ColorMap(np.array(pos), np.array(color, dtype=np.ubyte)).getLookupTable(0, 1, 256))

    def update_theme(self, idx):
        bg = '#252526' if idx == 0 else '#FFFFFF'
        fg = '#ffffff' if idx == 0 else '#000000'
        self.pg_win.setBackground(bg)
        self.gl_view.setBackgroundColor(bg)
        self.cop.setPen(pg.mkPen(fg, width=2))
        self.scatter.setPen(pg.mkPen((100, 100, 100) if idx == 0 else (50, 50, 50), width=1))

    def tare_press(self):
        if self.latest_data:
            self.zero_offset = self.latest_data[0].copy()

    def tare_imu(self):
        self.imu_offsets['front'] = list(self.last_imu_raw['front'])
        self.imu_offsets['heel'] = list(self.last_imu_raw['heel'])

    def cal_flat(self):
        if self.latest_data:
            self.flex_calib['f1_straight'] = self.latest_data[1]
            self.flex_calib['f2_straight'] = self.latest_data[2]
            self.save_calibration()

    def cal_bent(self):
        if self.latest_data:
            self.flex_calib['f1_bent'] = self.latest_data[1]
            self.flex_calib['f2_bent'] = self.latest_data[2]
            self.save_calibration()

    # =========================================================
    # 修改表头写入逻辑
    # =========================================================
    def start_recording(self):
        fname = f"Record_{self.side}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        try:
            self.csv_file = open(fname, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)
            self.record_export_fusion = bool(getattr(self, 'fusion_export_cols', False))
            
            # ★ 新增：记录录制起点绝对时间戳
            self.record_unix_start = time.time()
            
            # ★ 插入 Unix_Time_s 列
            h = ['Unix_Time_s', 'RelativeTime_s'] + [f'P_{i + 1}' for i in range(self.num_points)] + ['Flex1', 'Flex2', 'Bat']
            cols = ['RefTime', 'Ax', 'Ay', 'Az', 'Wx', 'Wy', 'Wz', 'Roll', 'Pitch', 'Yaw', 'Hx', 'Hy', 'Hz', 'Q0', 'Q1', 'Q2', 'Q3']
            for s in ['IMU1', 'IMU2']:
                h += [f'{s}_{c}' for c in cols]
            if self.record_export_fusion:
                cols9 = ['FusedRoll', 'FusedPitch', 'FusedYaw', 'FusedQ0', 'FusedQ1', 'FusedQ2', 'FusedQ3', 'MagValid']
                for s in ['IMU1', 'IMU2']:
                    h += [f'{s}_{c}' for c in cols9]
            self.csv_writer.writerow(h)
            self.csv_file.flush()
            self.record_frame_count = 0
            self.is_recording = True
            return True
        except Exception:
            return False

    def stop_recording(self):
        self.is_recording = False
        if self.csv_file is not None:
            try:
                self.csv_file.close()
            except Exception:
                pass
            self.csv_file = None


# ======================= 3. 主窗口 =======================
class DualMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pressure Acquisition System")
        self.resize(1800, 1000)
        self.setStyleSheet("""
        QMainWindow { background-color: #1e1e1e; color: #e0e0e0; }
        QLabel { color: #e0e0e0; font-family: 'Microsoft YaHei'; }
        QPushButton { background-color: #333; border: 1px solid #555; border-radius: 4px; color: white; padding: 5px; }
        QPushButton:hover { background-color: #444; border-color: #007acc; }
        QProgressBar { border: 1px solid #555; background-color: #2d2d2d; color: white; text-align: center; }
        QProgressBar::chunk { background-color: #007acc; }
        QTabWidget::pane { border: 1px solid #3e3e3e; background: #252526; }
        QTabBar::tab { background: #2d2d2d; color: #aaaaaa; padding: 5px 10px; }
        QTabBar::tab:selected { background: #1e1e1e; color: white; border-bottom: 2px solid #007acc; }
        """)

        self.udp = UdpReceiverThread()
        self.current_size_mode = DEFAULT_SIZE_MODE
        self.init_ui()
        self.set_size_mode(self.current_size_mode)
        self.udp.start()

    def init_ui(self):
        w = QtWidgets.QWidget()
        self.setCentralWidget(w)
        vbox = QtWidgets.QVBoxLayout(w)

        top = QtWidgets.QHBoxLayout()
        self.btn_rec = QtWidgets.QPushButton("🔴 Start Dual-Foot Recording")
        self.btn_rec.clicked.connect(self.toggle_rec)
        self.btn_rec.setMinimumHeight(40)
        self.btn_rec.setStyleSheet("background-color: #AA0000; font-weight: bold; font-size: 14px;")
        top.addWidget(self.btn_rec)

        cb_cmap = QtWidgets.QComboBox()
        cb_cmap.addItems(["Tech Blue", "Neon Purple", "Nuclear Green", "Flame Red", "Rainbow", "Aurora"])
        cb_cmap.currentIndexChanged.connect(self.set_cmap)
        top.addWidget(QtWidgets.QLabel("Global Theme:"))
        top.addWidget(cb_cmap)

        self.btn_size = QtWidgets.QPushButton("Size: Auto")
        self.btn_size.setMinimumHeight(30)
        menu_size = QtWidgets.QMenu(self)
        act_auto = menu_size.addAction("Auto Detect")
        act_42 = menu_size.addAction("Size 42")
        act_38 = menu_size.addAction("Size 38")
        act_auto.triggered.connect(lambda: self.set_size_mode("AUTO"))
        act_42.triggered.connect(lambda: self.set_size_mode("42"))
        act_38.triggered.connect(lambda: self.set_size_mode("38"))
        self.btn_size.setMenu(menu_size)
        top.addWidget(self.btn_size)

        top.addStretch()
        vbox.addLayout(top)

        hbox = QtWidgets.QHBoxLayout()
        self.l_panel = FootPanel("Left")
        self.r_panel = FootPanel("Right")
        self.udp.data_received_left.connect(self.l_panel.receive_data)
        self.udp.data_received_right.connect(self.r_panel.receive_data)
        self.udp.size_detected.connect(self.on_size_detected)
        hbox.addWidget(self.l_panel, stretch=1)
        hbox.addWidget(self.r_panel, stretch=1)
        vbox.addLayout(hbox)

    def toggle_rec(self):
        if not self.l_panel.is_recording:
            if self.l_panel.start_recording() and self.r_panel.start_recording():
                self.btn_rec.setText("⬛ Stop Recording")
                self.btn_rec.setStyleSheet("background-color: #00AA00; font-weight: bold; font-size: 14px;")
        else:
            self.l_panel.stop_recording()
            self.r_panel.stop_recording()
            self.btn_rec.setText("🔴 Start Dual-Foot Recording")
            self.btn_rec.setStyleSheet("background-color: #AA0000; font-weight: bold; font-size: 14px;")
            QtWidgets.QMessageBox.information(self, "Done", "Recording saved")

    def set_cmap(self, idx):
        self.l_panel.update_colormap(idx)
        self.r_panel.update_colormap(idx)

    def set_size_mode(self, mode: str):
        try:
            m = str(mode).strip().upper().replace("码", "")
        except Exception:
            m = "AUTO"

        if m == "AUTO":
            self.current_size_mode = "AUTO"
            self.btn_size.setText("Size: Auto")
            self.udp.set_size_mode("AUTO")
            return

        if m in SIZE_CONFIGS:
            self.current_size_mode = m
            self.btn_size.setText(f"Size: {m}")
            self.udp.set_size_mode(m)
            self.l_panel.apply_size(m, refresh_ui=True)
            self.r_panel.apply_size(m, refresh_ui=True)
        else:
            self.current_size_mode = "AUTO"
            self.btn_size.setText("Size: Auto")
            self.udp.set_size_mode("AUTO")

    def on_size_detected(self, size_label: str):
        if getattr(self, 'current_size_mode', 'AUTO') != 'AUTO':
            return
        if size_label in SIZE_CONFIGS:
            self.btn_size.setText(f"Size: Auto ({size_label})")

    def closeEvent(self, e):
        try:
            self.udp.stop()
        except Exception:
            pass
        try:
            self.l_panel.stop_recording()
            self.r_panel.stop_recording()
        except Exception:
            pass
        e.accept()

# ★ 模块化修改点：取消自动执行主窗口逻辑
if __name__ == "__main__":
    print("This file acts as a module (insole_system.py) for the Master Dashboard.")
    print("Please run the main_unified.py script to start the application.")
