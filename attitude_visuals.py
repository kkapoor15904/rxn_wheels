# ---- Imports ----

import sys
import threading

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from numba import njit
from PySide6 import QtCore
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from scipy.constants import kilo
from vispy import scene
from vispy.geometry import create_cube
from vispy.visuals.transforms import MatrixTransform

from core import (
    M_BO,
    M_EI,
    M_OE,
    BodyInertialRotationState,
    BodyPositionState,
    MagnetorquerDetumbleController,
    MagnetorquerState,
    ReactionWheelStates,
    RwNjitMotorParams,
    attitude_rate,
    magnetic_field_eci,
    omega_IE_I,
    to_WGS,
    to_WGS_rates,
)
from utils import MU, R_EARTH, class_rk85_step, euler_zyx_from_matrix

# ---- Constants ----

# NumPy dtypes
_F64 = np.float64
_F32 = np.float32

# VisPy / ECI display scaling
AXIS_VIS_SIZE = 400 * kilo
AXIS_LABEL_COLOR = (57 / 255, 1.0, 20 / 255, 1.0)  # fluorescent green #39FF14
AXIS_LABEL_FONT_SIZE = 28
AXIS_LABEL_Y_OFFSET = 0.15
ECI_METERS_TO_VISPY = 1.0 / kilo
EARTH_RADIUS_KM = R_EARTH * ECI_METERS_TO_VISPY
# Wall-clock delay between orbit frames at 1.0× playback (ms).
# Inter-step delay = BASE_FRAME_MS / speed_multiplier (e.g. 1500 ms at 0.1×).
BASE_FRAME_MS = 150.0
DEFAULT_CHASE_CAMERA_DISTANCE_KM = 1500.0
DEFAULT_CHASE_ELEVATION_OFFSET_DEG = 0.0
DEFAULT_CHASE_AZIMUTH_OFFSET_DEG = 0.0

# Reaction-wheel control (motor model lives in core.ReactionWheelStates)
DEFAULT_RW_MODEL = ReactionWheelStates()
_RW_MOTOR = RwNjitMotorParams(DEFAULT_RW_MODEL)
RW_SETPOINT = np.array([0.0, 0.0, 25.0], dtype=_F64)
RW_DT = 1e-3
RW_PID_KP, RW_PID_KI, RW_PID_KD = 0.005, 0.01, 0.0
_RW_CANCEL_STRIDE = 250

# Magnetorquers (dipole model in core.MagnetorquerState)
DEFAULT_MT_MODEL = MagnetorquerState()
MT_DIPOLE_COMMAND = np.zeros(3, dtype=_F64)
MT_ENABLED = False

# Detumble mode: magnetorquer-only B-dot + nadir pointing (no reaction-wheel torque)
DETUMBLE_MODE = False
DEFAULT_MT_DETUMBLE = MagnetorquerDetumbleController()
INITIAL_DETUMBLE_OMEGA = np.array([0.1, 0.05, 0.15], dtype=_F64)
# Small-sat inertia for detumble (5 kg, 0.5 m cube); display body stays 1000 kg / 10 m.
DETUMBLE_BODY_M = 5.0
DETUMBLE_BODY_L = 0.5
DETUMBLE_BODY_J = DETUMBLE_BODY_M * DETUMBLE_BODY_L**2 / 6.0

# Default orbit parameters (sidebar spinboxes)
DEFAULT_H_MIN_KM = 500.0
DEFAULT_H_MAX_KM = 36000.0
DEFAULT_RAAN_DEG = 0.0
DEFAULT_AOP_DEG = 0.0
DEFAULT_INC_DEG = 62.5


# ---- Coordinate / attitude helpers ----


def to_vispy_f32(array):
    return np.asarray(array, dtype=_F32)


def frame_vispy_matrix(eci_pos, r_body_in_eci, axis_half_m=AXIS_VIS_SIZE / 2):
    """VisPy row-vector transform: body/NED frame at ``eci_pos`` with basis ``r_body_in_eci``."""
    axis_half = np.float64(axis_half_m) * ECI_METERS_TO_VISPY
    pos = np.asarray(eci_pos, dtype=_F64) * ECI_METERS_TO_VISPY
    rot_scaled = np.asarray(r_body_in_eci, dtype=_F64) * axis_half
    matrix = np.eye(4, dtype=_F64)
    matrix[:3, :3] = rot_scaled.T
    matrix[3, :3] = pos
    return matrix


def y_axis_label_pos(frame_matrix, y_beyond=AXIS_LABEL_Y_OFFSET):
    """World-space VisPy position just past the +Y axis tip of ``frame_matrix``."""
    m = np.asarray(frame_matrix, dtype=_F64)
    local = np.array([0.0, 1.0 + y_beyond, 0.0, 1.0], dtype=_F64)
    world = local @ m
    return tuple(world[:3].astype(_F32))


def attitude_from_r_ib(r_ib, wgs_coords, t):
    """NED Euler ``[roll, pitch, yaw]`` from inertial body orientation and local NED."""
    m_oi = M_OE(wgs_coords) @ M_EI(t)
    r_bo = r_ib @ m_oi.T
    return euler_zyx_from_matrix(r_bo)


def attitude_deg(attitude):
    return np.degrees((attitude + np.pi) % (2 * np.pi) - np.pi)


def wgs_kinematics_from_eci(t, eci_coords, eci_rates):
    """WGS position and rate from ECI ephemeris at time ``t``."""
    m_ei = M_EI(t)
    ecef_coords = m_ei @ eci_coords
    ecef_speed = m_ei @ (eci_rates - np.cross(omega_IE_I, eci_coords))
    return to_WGS(ecef_coords), to_WGS_rates(ecef_coords, ecef_speed)


def ned_attitude_rates_from_frame(t, eci_coords, eci_rates, attitude, omega_ib_b):
    """NED Euler rates ``[roll_rate, pitch_rate, yaw_rate]`` from ephemeris and body ω."""
    wgs_pos, wgs_rate = wgs_kinematics_from_eci(t, eci_coords, eci_rates)
    return attitude_rate([omega_ib_b, attitude, wgs_pos, wgs_rate], t)


def ground_track_lat_lon(simulation, end_frame=None):
    """Sub-satellite lat/lon (degrees) from recorded history up to ``end_frame``."""
    n = simulation.frame_count()
    if n == 0:
        return np.empty(0, dtype=_F64), np.empty(0, dtype=_F64)
    if end_frame is not None:
        n = min(n, int(end_frame) + 1)
    return (
        np.asarray(simulation.ground_track_lats_hist[:n], dtype=_F64),
        np.asarray(simulation.ground_track_lons_hist[:n], dtype=_F64),
    )


def ground_track_trail_lat_lon(lats, lons, max_lon_jump_deg=180.0):
    """Trail lat/lon with NaN breaks where raw longitude jumps (dateline wrap)."""
    lats = np.asarray(lats, dtype=_F64)
    lons = np.asarray(lons, dtype=_F64)
    if len(lats) <= 1:
        return lats, lons

    breaks = np.flatnonzero(np.abs(np.diff(lons)) >= max_lon_jump_deg) + 1
    if breaks.size == 0:
        return lats, lons

    parts_lat = []
    parts_lon = []
    start = 0
    for b in breaks:
        parts_lat.append(lats[start:b])
        parts_lon.append(lons[start:b])
        parts_lat.append(np.array([np.nan], dtype=_F64))
        parts_lon.append(np.array([np.nan], dtype=_F64))
        start = b
    parts_lat.append(lats[start:])
    parts_lon.append(lons[start:])
    return np.concatenate(parts_lat), np.concatenate(parts_lon)


# ---- Numba reaction-wheel integration ----


@njit(cache=True)
def _wheel_torque_njit(omega_bw, omega_bw_dot, omega_ib, omega_ib_dot, jj):
    h = np.zeros(3, dtype=np.float64)
    hdot = np.zeros(3, dtype=np.float64)
    for j in range(3):
        for i in range(3):
            for k in range(3):
                m_bw = omega_ib[k]
                if i == k:
                    m_bw += omega_bw[i]
                m_bwd = omega_ib_dot[k]
                if i == k:
                    m_bwd += omega_bw_dot[i]
                h[j] += jj[i, j, k] * m_bw
                hdot[j] += jj[i, j, k] * m_bwd
    return np.array(
        [
            hdot[0] + omega_ib[1] * h[2] - omega_ib[2] * h[1],
            hdot[1] + omega_ib[2] * h[0] - omega_ib[0] * h[2],
            hdot[2] + omega_ib[0] * h[1] - omega_ib[1] * h[0],
        ],
        dtype=np.float64,
    )


@njit(cache=True)
def _clip_dipole_njit(m_command, dipole_max):
    out = np.empty(3, dtype=np.float64)
    for i in range(3):
        if m_command[i] < -dipole_max:
            out[i] = -dipole_max
        elif m_command[i] > dipole_max:
            out[i] = dipole_max
        else:
            out[i] = m_command[i]
    return out


@njit(cache=True)
def _cross3_njit(a, b):
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


@njit(cache=True)
def _magnetic_field_body_njit(b_eci, r_ib):
    b_b = np.empty(3, dtype=np.float64)
    for i in range(3):
        s = 0.0
        for j in range(3):
            s += r_ib[i, j] * b_eci[j]
        b_b[i] = s
    return b_b


@njit(cache=True)
def _detumble_dipole_command_njit(
    omega_ib_b,
    r_ib,
    b_eci,
    ned_z_i,
    k_bdot,
    k_nadir,
    omega_threshold,
    blend_width,
    dipole_max,
):
    """Numba mirror of core.MagnetorquerDetumbleController.dipole_command."""
    b_b = _magnetic_field_body_njit(b_eci, r_ib)

    m_bdot = _cross3_njit(omega_ib_b, b_b)
    m_bdot[0] = k_bdot * m_bdot[0]
    m_bdot[1] = k_bdot * m_bdot[1]
    m_bdot[2] = k_bdot * m_bdot[2]
    m_bdot = _clip_dipole_njit(m_bdot, dipole_max)

    omega_norm = np.sqrt(
        omega_ib_b[0] * omega_ib_b[0]
        + omega_ib_b[1] * omega_ib_b[1]
        + omega_ib_b[2] * omega_ib_b[2]
    )
    if blend_width <= 0.0:
        w_nadir = 1.0 if omega_norm <= omega_threshold else 0.0
    else:
        t = (omega_threshold + blend_width - omega_norm) / (2.0 * blend_width)
        if t < 0.0:
            w_nadir = 0.0
        elif t > 1.0:
            w_nadir = 1.0
        else:
            w_nadir = t

    if w_nadir <= 0.0:
        return m_bdot

    z_desired = np.empty(3, dtype=np.float64)
    for i in range(3):
        s = 0.0
        for j in range(3):
            s += r_ib[i, j] * ned_z_i[j]
        z_desired[i] = s
    z_norm = np.sqrt(
        z_desired[0] * z_desired[0]
        + z_desired[1] * z_desired[1]
        + z_desired[2] * z_desired[2]
    )
    if z_norm == 0.0:
        z_desired = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        inv_z = 1.0 / z_norm
        z_desired[0] *= inv_z
        z_desired[1] *= inv_z
        z_desired[2] *= inv_z

    error_axis = _cross3_njit(
        np.array([0.0, 0.0, 1.0], dtype=np.float64), z_desired
    )
    m_nadir = _cross3_njit(error_axis, b_b)
    m_nadir[0] *= k_nadir
    m_nadir[1] *= k_nadir
    m_nadir[2] *= k_nadir
    m_nadir = _clip_dipole_njit(m_nadir, dipole_max)

    if w_nadir >= 1.0:
        return m_nadir

    m_blend = np.empty(3, dtype=np.float64)
    one_minus_w = 1.0 - w_nadir
    for i in range(3):
        m_blend[i] = one_minus_w * m_bdot[i] + w_nadir * m_nadir[i]
    return _clip_dipole_njit(m_blend, dipole_max)


@njit(cache=True)
def _magnetorquer_torque_njit(dipole_b, b_eci, r_ib):
    """τ_B = m × (R_IB @ B_I)."""
    b_b = np.empty(3, dtype=np.float64)
    for i in range(3):
        s = 0.0
        for j in range(3):
            s += r_ib[i, j] * b_eci[j]
        b_b[i] = s
    return np.array(
        [
            dipole_b[1] * b_b[2] - dipole_b[2] * b_b[1],
            dipole_b[2] * b_b[0] - dipole_b[0] * b_b[2],
            dipole_b[0] * b_b[1] - dipole_b[1] * b_b[0],
        ],
        dtype=np.float64,
    )


@njit(cache=True)
def _advance_r_ib_njit(r_ib, rotvec):
    x = rotvec[0]
    y = rotvec[1]
    z = rotvec[2]
    theta2 = x * x + y * y + z * z
    if theta2 == 0.0:
        return r_ib
    theta = np.sqrt(theta2)
    c = np.cos(theta)
    s = np.sin(theta) / theta
    c1 = (1.0 - c) / theta2
    k00 = 0.0
    k01 = -z
    k02 = y
    k10 = z
    k11 = 0.0
    k12 = -x
    k20 = -y
    k21 = x
    k22 = 0.0
    r00 = 1.0 + s * k00 + c1 * (k00 * k00 + k01 * k10 + k02 * k20)
    r01 = s * k01 + c1 * (k00 * k01 + k01 * k11 + k02 * k21)
    r02 = s * k02 + c1 * (k00 * k02 + k01 * k12 + k02 * k22)
    r10 = s * k10 + c1 * (k10 * k00 + k11 * k10 + k12 * k20)
    r11 = 1.0 + s * k11 + c1 * (k10 * k01 + k11 * k11 + k12 * k21)
    r12 = s * k12 + c1 * (k10 * k02 + k11 * k12 + k12 * k22)
    r20 = s * k20 + c1 * (k20 * k00 + k21 * k10 + k22 * k20)
    r21 = s * k21 + c1 * (k20 * k01 + k21 * k11 + k22 * k21)
    r22 = 1.0 + s * k22 + c1 * (k20 * k02 + k21 * k12 + k22 * k22)
    out = np.empty((3, 3), dtype=np.float64)
    out[0, 0] = r00 * r_ib[0, 0] + r01 * r_ib[1, 0] + r02 * r_ib[2, 0]
    out[0, 1] = r00 * r_ib[0, 1] + r01 * r_ib[1, 1] + r02 * r_ib[2, 1]
    out[0, 2] = r00 * r_ib[0, 2] + r01 * r_ib[1, 2] + r02 * r_ib[2, 2]
    out[1, 0] = r10 * r_ib[0, 0] + r11 * r_ib[1, 0] + r12 * r_ib[2, 0]
    out[1, 1] = r10 * r_ib[0, 1] + r11 * r_ib[1, 1] + r12 * r_ib[2, 1]
    out[1, 2] = r10 * r_ib[0, 2] + r11 * r_ib[1, 2] + r12 * r_ib[2, 2]
    out[2, 0] = r20 * r_ib[0, 0] + r21 * r_ib[1, 0] + r22 * r_ib[2, 0]
    out[2, 1] = r20 * r_ib[0, 1] + r21 * r_ib[1, 1] + r22 * r_ib[2, 1]
    out[2, 2] = r20 * r_ib[0, 2] + r21 * r_ib[1, 2] + r22 * r_ib[2, 2]
    return out


@njit(cache=True)
def _integrate_reaction_wheels_njit(
    t_orbit,
    n_steps,
    rw_dt,
    omega_ib_b,
    r_ib,
    rw_state,
    ext_torque,
    rw_jj,
    body_j,
    body_j_inv,
    pid_integral,
    pid_prev_err,
    cancel_flag,
    setpoints,
    kp,
    ki,
    kd,
    kt_over_j,
    b_over_j,
    inv_l,
    ke,
    r_motor,
    u_max,
    i_max,
    cancel_stride,
    b_eci,
    dipole_command,
    mt_enabled,
    detumble_enabled,
    ned_z_i,
    k_bdot,
    k_nadir,
    omega_threshold,
    blend_width,
    dipole_max,
):
    inv_dt = 1.0 / rw_dt
    rotvec = np.empty(3, dtype=np.float64)
    omega_ib_b_dot = np.empty(3, dtype=np.float64)
    ang_acc = np.empty(3, dtype=np.float64)
    pwm = np.empty(3, dtype=np.float64)
    dipole_step = np.empty(3, dtype=np.float64)

    for step_idx in range(n_steps):
        if step_idx % cancel_stride == 0 and cancel_flag[0] != 0:
            return (
                False,
                omega_ib_b,
                r_ib,
                rw_state,
                ext_torque,
                pid_integral,
                pid_prev_err,
                dipole_command,
            )

        if detumble_enabled != 0:
            dipole_step = _detumble_dipole_command_njit(
                omega_ib_b,
                r_ib,
                b_eci,
                ned_z_i,
                k_bdot,
                k_nadir,
                omega_threshold,
                blend_width,
                dipole_max,
            )
            for i in range(3):
                dipole_command[i] = dipole_step[i]
        elif mt_enabled == 0:
            for i in range(3):
                dipole_command[i] = 0.0

        blend = (np.tanh(2.0 * (t_orbit + step_idx * rw_dt - np.pi)) + 1.0) * 0.5

        h0 = body_j * omega_ib_b[0]
        h1 = body_j * omega_ib_b[1]
        h2 = body_j * omega_ib_b[2]
        tau0 = ext_torque[0]
        tau1 = ext_torque[1]
        tau2 = ext_torque[2]
        if detumble_enabled != 0:
            tau0 = 0.0
            tau1 = 0.0
            tau2 = 0.0
            mt = _magnetorquer_torque_njit(dipole_command, b_eci, r_ib)
            tau0 += mt[0]
            tau1 += mt[1]
            tau2 += mt[2]
        elif mt_enabled != 0:
            mt = _magnetorquer_torque_njit(dipole_command, b_eci, r_ib)
            tau0 += mt[0]
            tau1 += mt[1]
            tau2 += mt[2]
        omega_ib_b_dot[0] = (tau0 - (omega_ib_b[1] * h2 - omega_ib_b[2] * h1)) * body_j_inv
        omega_ib_b_dot[1] = (tau1 - (omega_ib_b[2] * h0 - omega_ib_b[0] * h2)) * body_j_inv
        omega_ib_b_dot[2] = (tau2 - (omega_ib_b[0] * h1 - omega_ib_b[1] * h0)) * body_j_inv
        omega_ib_b[0] += omega_ib_b_dot[0] * rw_dt
        omega_ib_b[1] += omega_ib_b_dot[1] * rw_dt
        omega_ib_b[2] += omega_ib_b_dot[2] * rw_dt

        rotvec[0] = omega_ib_b[0] * rw_dt
        rotvec[1] = omega_ib_b[1] * rw_dt
        rotvec[2] = omega_ib_b[2] * rw_dt
        r_ib = _advance_r_ib_njit(r_ib, rotvec)

        if detumble_enabled != 0:
            ext_torque[0] = 0.0
            ext_torque[1] = 0.0
            ext_torque[2] = 0.0
            continue

        for axis in range(3):
            err = setpoints[axis] * blend - rw_state[axis]
            pid_integral[axis] += err * rw_dt
            deriv = (err - pid_prev_err[axis]) * inv_dt
            pid_prev_err[axis] = err
            duty = kp * err + ki * pid_integral[axis] + kd * deriv
            if duty < 0.0:
                duty = 0.0
            elif duty > 1.0:
                duty = 1.0
            pwm[axis] = duty * u_max

        for axis in range(3):
            ang_speed = rw_state[axis]
            current = rw_state[3 + axis]
            ang_acc[axis] = kt_over_j * current - b_over_j * ang_speed
            rw_state[axis] += ang_acc[axis] * rw_dt
            rw_state[3 + axis] += (
                (pwm[axis] - ke * ang_speed - current * r_motor) * inv_l
            ) * rw_dt
            if rw_state[3 + axis] < -i_max:
                rw_state[3 + axis] = -i_max
            elif rw_state[3 + axis] > i_max:
                rw_state[3 + axis] = i_max

        torque = _wheel_torque_njit(
            rw_state[:3], ang_acc, omega_ib_b, omega_ib_b_dot, rw_jj
        )
        # Reaction torque on the spacecraft is opposite wheel momentum exchange.
        ext_torque[0] = -torque[0]
        ext_torque[1] = -torque[1]
        ext_torque[2] = -torque[2]

    return True, omega_ib_b, r_ib, rw_state, ext_torque, pid_integral, pid_prev_err, dipole_command


def integrate_reaction_wheels(
    t_orbit,
    n_steps,
    rw_dt,
    omega_ib_b,
    r_ib,
    rw_state,
    ext_torque,
    body_j,
    body_j_inv,
    pid_integral,
    pid_prev_err,
    cancel_flag,
    setpoints=None,
    motor_params=None,
    b_eci=None,
    dipole_command=None,
    mt_enabled=False,
    detumble_enabled=False,
    ned_z_i=None,
    mt_detumble=None,
):
    """Integrate RW + body attitude for one orbit timestep (Numba-accelerated)."""
    if motor_params is None:
        motor_params = _RW_MOTOR
    if setpoints is None:
        setpoints = RW_SETPOINT
    if b_eci is None:
        b_eci = np.zeros(3, dtype=_F64)
    if dipole_command is None:
        dipole_command = MT_DIPOLE_COMMAND.copy()
    if ned_z_i is None:
        ned_z_i = np.array([0.0, 0.0, -1.0], dtype=_F64)
    if mt_detumble is None:
        mt_detumble = DEFAULT_MT_DETUMBLE
    setpoints = np.ascontiguousarray(setpoints, dtype=_F64)
    b_eci = np.ascontiguousarray(b_eci, dtype=_F64)
    dipole_command = np.ascontiguousarray(dipole_command, dtype=_F64)
    ned_z_i = np.ascontiguousarray(ned_z_i, dtype=_F64)
    mt_flag = np.int8(1 if mt_enabled else 0)
    detumble_flag = np.int8(1 if detumble_enabled else 0)
    if cancel_flag[0] != 0:
        return (
            False,
            omega_ib_b,
            r_ib,
            rw_state,
            ext_torque,
            pid_integral,
            pid_prev_err,
            dipole_command,
        )

    return _integrate_reaction_wheels_njit(
        t_orbit,
        n_steps,
        rw_dt,
        np.ascontiguousarray(omega_ib_b, dtype=_F64),
        np.ascontiguousarray(r_ib, dtype=_F64),
        np.ascontiguousarray(rw_state, dtype=_F64),
        np.ascontiguousarray(ext_torque, dtype=_F64),
        motor_params.jj,
        body_j,
        body_j_inv,
        np.ascontiguousarray(pid_integral, dtype=_F64),
        np.ascontiguousarray(pid_prev_err, dtype=_F64),
        cancel_flag,
        setpoints,
        RW_PID_KP,
        RW_PID_KI,
        RW_PID_KD,
        motor_params.kt_over_j,
        motor_params.b_over_j,
        motor_params.inv_l,
        motor_params.ke,
        motor_params.r_motor,
        motor_params.u_max,
        motor_params.i_max,
        _RW_CANCEL_STRIDE,
        b_eci,
        dipole_command,
        mt_flag,
        detumble_flag,
        ned_z_i,
        float(mt_detumble.k_bdot),
        float(mt_detumble.k_nadir),
        float(mt_detumble.omega_threshold),
        float(mt_detumble.blend_width),
        float(mt_detumble.dipole_max),
    )


# ---- Simulation classes ----


class OrbitCache:
    """Frozen orbit ephemeris reused across attitude/RW replays."""

    def __init__(self, t, eci_coords, eci_rates):
        self.t = np.asarray(t, dtype=_F64)
        self.eci_coords = np.asarray(eci_coords, dtype=_F64)
        self.eci_rates = np.asarray(eci_rates, dtype=_F64)

    def __len__(self):
        return len(self.t)


class AttitudeSimulation:
    """Orbit + reaction-wheel closed loop; advances one orbit timestep per step()."""

    def __init__(self):
        self.body_rot_state = BodyInertialRotationState(m=1000.0, l=10.0)
        self.rw_model = ReactionWheelStates()
        self._rw_motor = RwNjitMotorParams(self.rw_model)
        self.mt_model = MagnetorquerState()
        self.mt_detumble = DEFAULT_MT_DETUMBLE
        self.orbit_dt = 60.0
        self.rw_dt = RW_DT
        self.n_rw_steps = max(1, int(round(self.orbit_dt / RW_DT)))
        self.pos_state = None
        self.t_final = 0.0
        self.orbit_cache = None
        self.orbit_step = 0
        self.orbit_loop = 0
        self.orbit_configured = False
        self.t = 0.0
        self.r_ib = None
        self.rw_state = self.rw_model.flat_state().copy()
        self._pid_integral = np.zeros(3, dtype=_F64)
        self._pid_prev_err = np.zeros(3, dtype=_F64)
        self._body_j = float(self.body_rot_state.J)
        self._body_j_inv = 1.0 / self.body_rot_state.J
        self._cancel_flag = np.zeros(1, dtype=np.int8)
        self.rw_setpoint = RW_SETPOINT.copy()
        self.mt_enabled = MT_ENABLED
        self.mt_dipole_command = MT_DIPOLE_COMMAND.copy()
        self.detumble_mode = DETUMBLE_MODE
        self._update_body_inertia()
        self.ext_torque = np.zeros(3, dtype=_F64)
        self._trajectory_km_cache = np.empty((0, 3), dtype=_F32)
        self._trajectory_dirty = True
        self.eci_coords_hist = []
        self.eci_rates_hist = []
        self.attitude_hist = []
        self.omega_ib_b_hist = []
        self.r_ib_hist = []
        self.rw_speeds_hist = []
        self.mt_dipole_hist = []
        self.mt_torque_hist = []
        self.t_hist = []
        self.wgs_pos_hist = []
        self.wgs_rate_hist = []
        self.attitude_rates_hist = []
        self.ground_track_lats_hist = []
        self.ground_track_lons_hist = []

    def configure_orbit(self, h_min_km, h_max_km, raan_deg, aop_deg, inc_deg):
        if h_max_km < h_min_km:
            raise ValueError("h_max must be greater than or equal to h_min")
        self.orbit_cache = None
        self.pos_state = BodyPositionState(
            h_min=h_min_km * kilo,
            h_max=h_max_km * kilo,
            RAAN=np.radians(raan_deg),
            AOP=np.radians(aop_deg),
            INC=np.radians(inc_deg),
        )
        self.t_final = np.pi * 2 * np.sqrt(self.pos_state.a**3 / MU)
        self.orbit_configured = True
        self.reset()

    @property
    def has_orbit_cache(self):
        return self.orbit_cache is not None

    @property
    def expected_frames(self):
        return int(self.t_final / self.orbit_dt) + 1

    @property
    def orbit_radius_km(self):
        if self.pos_state is None:
            return (R_EARTH + DEFAULT_H_MAX_KM * kilo) * ECI_METERS_TO_VISPY
        return (R_EARTH + self.pos_state.h_max) * ECI_METERS_TO_VISPY

    def _update_body_inertia(self):
        if self.detumble_mode:
            self._body_j = float(DETUMBLE_BODY_J)
        else:
            self._body_j = float(self.body_rot_state.J)
        self._body_j_inv = 1.0 / self._body_j

    def reset(self):
        if not self.orbit_configured:
            return
        if self.orbit_cache is None:
            self.pos_state.reset()
        self.body_rot_state.reset()
        if self.detumble_mode:
            self.body_rot_state.space = INITIAL_DETUMBLE_OMEGA.copy()
            self.body_rot_state.space0 = INITIAL_DETUMBLE_OMEGA.copy()
        self.rw_model.reset()
        self.mt_model.reset()
        self.t = 0.0
        self.orbit_step = 0
        self.orbit_loop = 0
        self.r_ib = None
        self.rw_state = self.rw_model.flat_state().copy()
        self._pid_integral = np.zeros(3, dtype=_F64)
        self._pid_prev_err = np.zeros(3, dtype=_F64)
        self._update_body_inertia()
        self._cancel_flag = np.zeros(1, dtype=np.int8)
        self.rw_setpoint = RW_SETPOINT.copy()
        self.mt_enabled = MT_ENABLED
        self.mt_dipole_command = MT_DIPOLE_COMMAND.copy()
        self.ext_torque = np.zeros(3, dtype=_F64)
        self._trajectory_km_cache = np.empty((0, 3), dtype=_F32)
        self._trajectory_dirty = True
        self.eci_coords_hist = []
        self.eci_rates_hist = []
        self.attitude_hist = []
        self.omega_ib_b_hist = []
        self.r_ib_hist = []
        self.rw_speeds_hist = []
        self.mt_dipole_hist = []
        self.mt_torque_hist = []
        self.t_hist = []
        self.wgs_pos_hist = []
        self.wgs_rate_hist = []
        self.attitude_rates_hist = []
        self.ground_track_lats_hist = []
        self.ground_track_lons_hist = []
        self._record_snapshot()

    def _freeze_orbit_cache(self):
        if self.orbit_cache is not None:
            return
        self.orbit_cache = OrbitCache(
            self.t_hist,
            self.eci_coords_hist,
            self.eci_rates_hist,
        )
        self._trajectory_km_cache = to_vispy_f32(
            self.orbit_cache.eci_coords * ECI_METERS_TO_VISPY
        )
        self._trajectory_dirty = True

    def consume_trajectory_update(self):
        """Return True once when the displayed orbit path needs refreshing."""
        if self._trajectory_dirty:
            self._trajectory_dirty = False
            return True
        return False

    def _orbit_ephemeris(self, index):
        if self.orbit_cache is not None:
            return (
                self.orbit_cache.eci_coords[index],
                self.orbit_cache.eci_rates[index],
                float(self.orbit_cache.t[index]),
            )
        return self.pos_state.r_I(), self.pos_state.v_I(), self.t

    def _record_snapshot(self):
        if self.orbit_cache is not None:
            eci_coords, eci_speed, _ = self._orbit_ephemeris(self.orbit_step)
        else:
            eci_coords, eci_speed, self.t = self._orbit_ephemeris(self.orbit_step)
        m_ei = M_EI(self.t)
        ecef_coords = m_ei @ eci_coords
        wgs_coords = to_WGS(ecef_coords)
        ecef_speed = m_ei @ (eci_speed - np.cross(omega_IE_I, eci_coords))
        wgs_rate = to_WGS_rates(ecef_coords, ecef_speed)
        if self.r_ib is None:
            m_oi = M_OE(wgs_coords) @ m_ei
            self.r_ib = M_BO(self.body_rot_state.attitude0) @ m_oi
        attitude = attitude_from_r_ib(self.r_ib, wgs_coords, self.t)
        omega_ib_b = self.body_rot_state.space.copy()
        self.t_hist.append(self.t)
        self.eci_coords_hist.append(eci_coords.copy())
        self.eci_rates_hist.append(eci_speed.copy())
        self.attitude_hist.append(attitude.copy())
        self.omega_ib_b_hist.append(omega_ib_b)
        self.r_ib_hist.append(self.r_ib.copy())
        self.rw_speeds_hist.append(self.rw_state[:3].copy())
        if self.detumble_mode or self.mt_enabled:
            dipole = self.mt_dipole_command.copy()
            self.mt_dipole_hist.append(dipole)
            self.mt_torque_hist.append(
                self.mt_model.torque_on_body(eci_coords, self.r_ib, dipole_command=dipole)
            )
        else:
            self.mt_dipole_hist.append(np.zeros(3, dtype=_F64))
            self.mt_torque_hist.append(np.zeros(3, dtype=_F64))
        self.wgs_pos_hist.append(wgs_coords.copy())
        self.wgs_rate_hist.append(wgs_rate.copy())
        self.attitude_rates_hist.append(
            attitude_rate([omega_ib_b, attitude, wgs_coords, wgs_rate], self.t).copy()
        )
        self.ground_track_lats_hist.append(np.degrees(wgs_coords[0]))
        self.ground_track_lons_hist.append(np.degrees(wgs_coords[1]))
        if self.orbit_cache is None:
            self._trajectory_km_cache = (
                np.vstack((self._trajectory_km_cache, eci_coords * ECI_METERS_TO_VISPY))
                if len(self._trajectory_km_cache)
                else (eci_coords * ECI_METERS_TO_VISPY).reshape(1, 3).astype(_F32)
            )
            self._trajectory_dirty = True

    def step(self, cancel_event=None):
        """Advance one orbit timestep and append a snapshot. Returns False on cancel/error."""
        if not self.orbit_configured:
            return False
        if cancel_event is not None and cancel_event.is_set():
            self._cancel_flag[0] = 1
        elif self.orbit_cache is None and self.t > self.t_final:
            return False

        eci_coords, _, t_orbit = self._orbit_ephemeris(self.orbit_step)
        t_sim = self.t if self.orbit_cache is not None else t_orbit
        m_ei = M_EI(t_sim)
        wgs_coords = to_WGS(m_ei @ eci_coords)
        m_oi = M_OE(wgs_coords) @ m_ei
        if self.r_ib is None:
            self.r_ib = M_BO(self.body_rot_state.attitude0) @ m_oi

        b_eci = magnetic_field_eci(eci_coords)
        ned_z_i = m_oi.T @ np.array([0.0, 0.0, 1.0], dtype=_F64)
        use_detumble = self.detumble_mode
        use_mt = self.mt_enabled and not use_detumble

        (
            completed,
            omega_ib_b,
            self.r_ib,
            self.rw_state,
            self.ext_torque,
            self._pid_integral,
            self._pid_prev_err,
            self.mt_dipole_command,
        ) = integrate_reaction_wheels(
            t_sim,
            self.n_rw_steps,
            self.rw_dt,
            self.body_rot_state.space,
            self.r_ib,
            self.rw_state,
            self.ext_torque,
            self._body_j,
            self._body_j_inv,
            self._pid_integral,
            self._pid_prev_err,
            self._cancel_flag,
            self.rw_setpoint,
            self._rw_motor,
            b_eci=b_eci,
            dipole_command=self.mt_dipole_command,
            mt_enabled=use_mt,
            detumble_enabled=use_detumble,
            ned_z_i=ned_z_i,
            mt_detumble=self.mt_detumble,
        )
        if not completed:
            self.body_rot_state.space = omega_ib_b
            return False

        self.body_rot_state.space = omega_ib_b
        self.rw_model.set_flat_state(self.rw_state)

        if self.orbit_cache is not None:
            self.orbit_step += 1
            if self.orbit_step >= len(self.orbit_cache):
                self.orbit_step = 0
                self.orbit_loop += 1
            self.t += self.orbit_dt
        else:
            self.pos_state.space += class_rk85_step(
                self.pos_state, self.t, dt=self.orbit_dt
            )
            self.t += self.orbit_dt

        self._record_snapshot()

        if self.orbit_cache is None and self.t > self.t_final:
            self._freeze_orbit_cache()

        return True

    def frame_count(self):
        return len(self.t_hist)

    def frame_data(self, index):
        if not self.t_hist:
            raise IndexError("no simulation frames recorded")
        return {
            "t": self.t_hist[index],
            "eci_coords": self.eci_coords_hist[index],
            "eci_rates": self.eci_rates_hist[index],
            "attitude": self.attitude_hist[index],
            "omega_ib_b": self.omega_ib_b_hist[index],
            "r_ib": self.r_ib_hist[index],
            "rw_speeds": self.rw_speeds_hist[index],
            "mt_dipole": self.mt_dipole_hist[index] if self.mt_dipole_hist else np.zeros(3, dtype=_F64),
            "mt_torque": self.mt_torque_hist[index] if self.mt_torque_hist else np.zeros(3, dtype=_F64),
            "wgs_pos": self.wgs_pos_hist[index],
            "wgs_rate": self.wgs_rate_hist[index],
            "attitude_rates": self.attitude_rates_hist[index],
        }

    def trajectory_km(self):
        if self.orbit_cache is not None:
            return to_vispy_f32(self.orbit_cache.eci_coords * ECI_METERS_TO_VISPY)
        return self._trajectory_km_cache

    def wheel_speed_history(self):
        n = min(len(self.t_hist), len(self.rw_speeds_hist))
        if n == 0:
            return np.empty(0, dtype=_F64), np.empty((0, 3), dtype=_F64)
        return (
            np.asarray(self.t_hist[:n], dtype=_F64),
            np.vstack(self.rw_speeds_hist[:n]),
        )


# ---- VisPy frame transforms ----


def ned_to_eci_matrix(wgs_coords, t):
    return (M_OE(wgs_coords) @ M_EI(t)).T


def body_to_eci_matrix(attitude, wgs_coords, t, r_ib=None):
    """Body basis vectors expressed in ECI (columns of R_BI)."""
    if r_ib is not None:
        return np.asarray(r_ib, dtype=_F64).T
    m_oi = M_OE(wgs_coords) @ M_EI(t)
    return (M_BO(attitude) @ m_oi).T


# ---- VisPy canvas ----


class AttitudeCanvas(scene.SceneCanvas):
    def __init__(self, simulation, parent=None):
        super().__init__(
            keys="interactive",
            parent=parent,
            size=(900, 800),
            bgcolor="#050510",
            show=False,
        )
        self.unfreeze()
        self.simulation = simulation
        self.chase_camera = False
        self.chase_distance_km = DEFAULT_CHASE_CAMERA_DISTANCE_KM
        self.chase_elevation_offset_deg = DEFAULT_CHASE_ELEVATION_OFFSET_DEG
        self.chase_azimuth_offset_deg = DEFAULT_CHASE_AZIMUTH_OFFSET_DEG
        self.show_body_cube = False
        self.show_body_frame = False

        self.view = self.central_widget.add_view(border_color="#333333")
        orbit_radius_km = 2.5 * simulation.orbit_radius_km
        self.view.camera = scene.cameras.TurntableCamera(
            fov=45,
            distance=orbit_radius_km,
            center=(0, 0, 0),
            elevation=30,
            azimuth=45,
        )
        self._default_camera = {
            "fov": 45,
            "distance": orbit_radius_km,
            "center": (0.0, 0.0, 0.0),
            "elevation": 30.0,
            "azimuth": 45.0,
        }

        self.earth = scene.visuals.Sphere(
            radius=float(EARTH_RADIUS_KM),
            cols=32,
            rows=16,
            color=(0.12, 0.32, 0.62, 1.0),
            shading="smooth",
            parent=self.view.scene,
        )

        self.trajectory = scene.visuals.Line(
            pos=simulation.trajectory_km(),
            color=(1.0, 0.85, 0.2, 0.35),
            width=2,
            parent=self.view.scene,
        )

        self.ned_axis = scene.visuals.XYZAxis(parent=self.view.scene, width=2)
        self.ned_axis.transform = MatrixTransform()
        self.ned_y_label = scene.visuals.Text(
            "O",
            color=AXIS_LABEL_COLOR,
            font_size=AXIS_LABEL_FONT_SIZE,
            bold=True,
            anchor_x="center",
            anchor_y="center",
            depth_test=False,
            parent=self.view.scene,
        )

        cube_vertices, cube_faces, _ = create_cube()
        self.body_cube = scene.visuals.Mesh(
            vertices=cube_vertices["position"],
            faces=cube_faces,
            color=(0.2, 0.7, 1.0, 0.85),
            shading="smooth",
            parent=self.view.scene,
        )
        self.body_cube.transform = MatrixTransform()
        self.body_cube.visible = False

        self.body_axis = scene.visuals.XYZAxis(parent=self.view.scene, width=2)
        self.body_axis.transform = MatrixTransform()
        self.body_axis.visible = False
        self.body_y_label = scene.visuals.Text(
            "B",
            color=AXIS_LABEL_COLOR,
            font_size=AXIS_LABEL_FONT_SIZE,
            bold=True,
            anchor_x="center",
            anchor_y="center",
            depth_test=False,
            parent=self.view.scene,
        )
        self.body_y_label.visible = False
        self.freeze()

    def set_orbit_view(self, orbit_radius_km):
        distance = 2.5 * orbit_radius_km
        self._default_camera["distance"] = distance
        if not self.chase_camera:
            self.view.camera.distance = distance
        self.update()

    def set_show_earth(self, enabled):
        self.earth.visible = enabled
        self.update()

    def _reset_default_camera(self):
        cam = self.view.camera
        defaults = self._default_camera
        cam.fov = defaults["fov"]
        cam.center = defaults["center"]
        cam.elevation = defaults["elevation"]
        cam.azimuth = defaults["azimuth"]
        cam.distance = defaults["distance"]

    def set_chase_camera(self, enabled):
        self.chase_camera = enabled
        if not enabled:
            self._reset_default_camera()
            self.update()

    def set_chase_params(
        self,
        distance_km=None,
        elevation_offset_deg=None,
        azimuth_offset_deg=None,
    ):
        if distance_km is not None:
            self.chase_distance_km = float(distance_km)
        if elevation_offset_deg is not None:
            self.chase_elevation_offset_deg = float(elevation_offset_deg)
        if azimuth_offset_deg is not None:
            self.chase_azimuth_offset_deg = float(azimuth_offset_deg)
        if self.chase_camera:
            self.update()

    def set_show_body_cube(self, enabled):
        self.show_body_cube = enabled
        self.ned_axis.visible = not enabled
        self.ned_y_label.visible = not enabled
        self.body_cube.visible = enabled
        self.update()

    def set_show_body_frame(self, enabled):
        self.show_body_frame = enabled
        self.body_axis.visible = enabled
        self.body_y_label.visible = enabled
        self.update()

    def _set_ned_axis_transform(self, matrix):
        self.ned_axis.transform.matrix = to_vispy_f32(matrix)

    def _set_body_cube_transform(self, matrix):
        self.body_cube.transform.matrix = to_vispy_f32(matrix)

    def _set_body_axis_transform(self, matrix):
        self.body_axis.transform.matrix = to_vispy_f32(matrix)

    def _set_axis_label_pos(self, label, frame_matrix):
        label.pos = y_axis_label_pos(frame_matrix)

    def set_trajectory(self, trajectory_km):
        self.trajectory.set_data(pos=trajectory_km)

    def update_frame(self, frame_data):
        eci_pos = frame_data["eci_coords"]
        eci_speed = frame_data["eci_rates"]
        attitude = frame_data["attitude"]
        t = frame_data["t"]
        r_ib = frame_data["r_ib"]

        wgs_coords = frame_data.get("wgs_pos")
        if wgs_coords is None:
            wgs_coords = wgs_kinematics_from_eci(t, eci_pos, eci_speed)[0]
        r_ni = ned_to_eci_matrix(wgs_coords, t)
        r_bi = body_to_eci_matrix(attitude, wgs_coords, t, r_ib=r_ib)
        ned_frame = frame_vispy_matrix(eci_pos, r_ni)
        body_frame = frame_vispy_matrix(eci_pos, r_bi)
        self._set_ned_axis_transform(ned_frame)
        self._set_axis_label_pos(self.ned_y_label, ned_frame)
        self._set_body_cube_transform(body_frame)
        self._set_body_axis_transform(body_frame)
        self._set_axis_label_pos(self.body_y_label, body_frame)

        pos_km = eci_pos * ECI_METERS_TO_VISPY
        if self.chase_camera:
            speed = np.linalg.norm(eci_speed)
            if speed > 0:
                v_hat = eci_speed / speed
                self.view.camera.center = tuple(pos_km)
                self.view.camera.elevation = float(
                    np.degrees(np.arcsin(np.clip(-v_hat[2], -1.0, 1.0)))
                ) + self.chase_elevation_offset_deg
                self.view.camera.azimuth = float(
                    np.degrees(np.arctan2(-v_hat[1], -v_hat[0]))
                ) + self.chase_azimuth_offset_deg
                self.view.camera.distance = self.chase_distance_km

        self.update()
        return eci_pos, eci_speed, attitude, t


# ---- Configuration / GUI widgets ----


class AttitudeConfigDialog(QDialog):
    """Modeless orbit and reaction-wheel setpoint configuration."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Configuration")
        self.setModal(False)
        self.setMinimumWidth(320)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        orbit_group = QGroupBox("Orbit parameters")
        orbit_form = QFormLayout(orbit_group)

        self.h_min_field = self._altitude_field(DEFAULT_H_MIN_KM)
        self.h_max_field = self._altitude_field(DEFAULT_H_MAX_KM)
        self.raan_field = self._angle_field(DEFAULT_RAAN_DEG)
        self.aop_field = self._angle_field(DEFAULT_AOP_DEG)
        self.inc_field = self._angle_field(DEFAULT_INC_DEG)

        orbit_form.addRow("h_min (km)", self.h_min_field)
        orbit_form.addRow("h_max (km)", self.h_max_field)
        orbit_form.addRow("RAAN (deg)", self.raan_field)
        orbit_form.addRow("AOP (deg)", self.aop_field)
        orbit_form.addRow("INC (deg)", self.inc_field)

        self.apply_orbit_button = QPushButton("Apply orbit")
        orbit_form.addRow(self.apply_orbit_button)
        layout.addWidget(orbit_group)

        wheels_group = QGroupBox("Reaction wheels / control")
        wheels_form = QFormLayout(wheels_group)

        self.rw_x_field = self._rw_setpoint_field(RW_SETPOINT[0])
        self.rw_y_field = self._rw_setpoint_field(RW_SETPOINT[1])
        self.rw_z_field = self._rw_setpoint_field(RW_SETPOINT[2])
        wheels_form.addRow("ωx setpoint (rad/s)", self.rw_x_field)
        wheels_form.addRow("ωy setpoint (rad/s)", self.rw_y_field)
        wheels_form.addRow("ωz setpoint (rad/s)", self.rw_z_field)

        self.apply_rw_button = QPushButton("Apply setpoints")
        wheels_form.addRow(self.apply_rw_button)
        layout.addWidget(wheels_group)

        mt_group = QGroupBox("Magnetorquers / detumble")
        mt_form = QFormLayout(mt_group)

        self.detumble_checkbox = QCheckBox(
            "Detumble mode (B-dot + align body +Z to NED Down)"
        )
        self.detumble_checkbox.setChecked(DETUMBLE_MODE)
        mt_form.addRow(self.detumble_checkbox)

        self.mt_enabled_checkbox = QCheckBox("Enable magnetorquer torque")
        mt_form.addRow(self.mt_enabled_checkbox)

        self.mt_x_field = self._mt_dipole_field(MT_DIPOLE_COMMAND[0])
        self.mt_y_field = self._mt_dipole_field(MT_DIPOLE_COMMAND[1])
        self.mt_z_field = self._mt_dipole_field(MT_DIPOLE_COMMAND[2])
        mt_form.addRow("mx dipole (A·m²)", self.mt_x_field)
        mt_form.addRow("my dipole (A·m²)", self.mt_y_field)
        mt_form.addRow("mz dipole (A·m²)", self.mt_z_field)

        self.apply_mt_button = QPushButton("Apply magnetorquers")
        mt_form.addRow(self.apply_mt_button)
        layout.addWidget(mt_group)

        camera_group = QGroupBox("Camera")
        camera_form = QFormLayout(camera_group)

        self.chase_checkbox = QCheckBox("Chase camera")
        camera_form.addRow(self.chase_checkbox)

        self.chase_distance_field = self._chase_distance_field(
            DEFAULT_CHASE_CAMERA_DISTANCE_KM
        )
        self.chase_elevation_field = self._chase_angle_offset_field(
            DEFAULT_CHASE_ELEVATION_OFFSET_DEG
        )
        self.chase_azimuth_field = self._chase_angle_offset_field(
            DEFAULT_CHASE_AZIMUTH_OFFSET_DEG
        )
        camera_form.addRow("Distance (km)", self.chase_distance_field)
        camera_form.addRow("Elevation offset (deg)", self.chase_elevation_field)
        camera_form.addRow("Azimuth offset (deg)", self.chase_azimuth_field)
        layout.addWidget(camera_group)

        display_group = QGroupBox("Display")
        display_layout = QVBoxLayout(display_group)
        self.ground_track_checkbox = QCheckBox("Show live ground track")
        self.wheel_plot_checkbox = QCheckBox("Show wheel speed graph")
        display_layout.addWidget(self.ground_track_checkbox)
        display_layout.addWidget(self.wheel_plot_checkbox)
        layout.addWidget(display_group)

        layout.addStretch()

    @staticmethod
    def _altitude_field(value):
        field = QDoubleSpinBox()
        field.setRange(1.0, 100000.0)
        field.setDecimals(1)
        field.setSingleStep(10.0)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _angle_field(value):
        field = QDoubleSpinBox()
        field.setRange(-180.0, 180.0)
        field.setDecimals(2)
        field.setSingleStep(1.0)
        field.setWrapping(True)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _rw_setpoint_field(value):
        field = QDoubleSpinBox()
        field.setRange(0.0, 50.0)
        field.setDecimals(2)
        field.setSingleStep(1.0)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _mt_dipole_field(value):
        field = QDoubleSpinBox()
        field.setRange(-50.0, 50.0)
        field.setDecimals(3)
        field.setSingleStep(0.5)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _chase_distance_field(value):
        field = QDoubleSpinBox()
        field.setRange(10.0, 50000.0)
        field.setDecimals(1)
        field.setSingleStep(100.0)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _chase_angle_offset_field(value):
        field = QDoubleSpinBox()
        field.setRange(-180.0, 180.0)
        field.setDecimals(1)
        field.setSingleStep(5.0)
        field.setWrapping(True)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    def chase_param_fields(self):
        return (
            self.chase_distance_field,
            self.chase_elevation_field,
            self.chase_azimuth_field,
        )

    def read_chase_params(self):
        return {
            "distance_km": self.chase_distance_field.value(),
            "elevation_offset_deg": self.chase_elevation_field.value(),
            "azimuth_offset_deg": self.chase_azimuth_field.value(),
        }

    def orbit_fields(self):
        return (
            self.h_min_field,
            self.h_max_field,
            self.raan_field,
            self.aop_field,
            self.inc_field,
        )

    def read_orbit_params(self):
        return {
            "h_min_km": self.h_min_field.value(),
            "h_max_km": self.h_max_field.value(),
            "raan_deg": self.raan_field.value(),
            "aop_deg": self.aop_field.value(),
            "inc_deg": self.inc_field.value(),
        }

    def rw_setpoint_fields(self):
        return self.rw_x_field, self.rw_y_field, self.rw_z_field

    def read_rw_setpoint(self):
        return np.array(
            [
                self.rw_x_field.value(),
                self.rw_y_field.value(),
                self.rw_z_field.value(),
            ],
            dtype=_F64,
        )

    def mt_dipole_fields(self):
        return self.mt_x_field, self.mt_y_field, self.mt_z_field

    def read_mt_config(self):
        return {
            "enabled": self.mt_enabled_checkbox.isChecked(),
            "dipole_command": np.array(
                [
                    self.mt_x_field.value(),
                    self.mt_y_field.value(),
                    self.mt_z_field.value(),
                ],
                dtype=_F64,
            ),
        }

    def read_detumble_enabled(self):
        return self.detumble_checkbox.isChecked()

    def set_detumble_enabled(self, enabled):
        self.detumble_checkbox.blockSignals(True)
        self.detumble_checkbox.setChecked(bool(enabled))
        self.detumble_checkbox.blockSignals(False)
        self._update_detumble_ui_state()

    def _update_detumble_ui_state(self):
        detumble = self.detumble_checkbox.isChecked()
        self.mt_enabled_checkbox.setEnabled(not detumble)
        dipole_enabled = not detumble
        for field in self.mt_dipole_fields():
            field.setEnabled(dipole_enabled)
        self.apply_rw_button.setEnabled(not detumble)
        for field in self.rw_setpoint_fields():
            field.setEnabled(not detumble)

    def set_detumble_controls_enabled(self, enabled):
        self.detumble_checkbox.setEnabled(enabled)
        if enabled:
            self._update_detumble_ui_state()
        else:
            self.mt_enabled_checkbox.setEnabled(False)
            for field in self.mt_dipole_fields():
                field.setEnabled(False)
            self.apply_rw_button.setEnabled(False)
            for field in self.rw_setpoint_fields():
                field.setEnabled(False)

    def set_mt_config_fields(self, enabled, dipole_command):
        self.mt_enabled_checkbox.blockSignals(True)
        self.mt_enabled_checkbox.setChecked(bool(enabled))
        self.mt_enabled_checkbox.blockSignals(False)
        dipole_command = np.asarray(dipole_command, dtype=_F64)
        for field, value in zip(self.mt_dipole_fields(), dipole_command):
            field.blockSignals(True)
            field.setValue(float(value))
            field.blockSignals(False)

    def set_mt_controls_enabled(self, enabled):
        self.apply_mt_button.setEnabled(enabled)
        if enabled:
            self._update_detumble_ui_state()
        else:
            self.detumble_checkbox.setEnabled(False)
            self.mt_enabled_checkbox.setEnabled(False)
            for field in self.mt_dipole_fields():
                field.setEnabled(False)

    def set_rw_setpoint_fields(self, setpoint):
        setpoint = np.asarray(setpoint, dtype=_F64)
        for field, value in zip(self.rw_setpoint_fields(), setpoint):
            field.blockSignals(True)
            field.setValue(float(value))
            field.blockSignals(False)

    def set_rw_controls_enabled(self, enabled):
        self.apply_rw_button.setEnabled(enabled and not self.detumble_checkbox.isChecked())
        for field in self.rw_setpoint_fields():
            field.setEnabled(enabled and not self.detumble_checkbox.isChecked())

    def set_orbit_controls_enabled(self, enabled):
        self.apply_orbit_button.setEnabled(enabled)
        for field in self.orbit_fields():
            field.setEnabled(enabled)


class ReactionWheelSpeedWindow(QDialog):
    """Modeless window with live ω(t) plot for all three wheels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reaction wheel speeds")
        self.setObjectName("ReactionWheelSpeedWindow")
        self.setModal(False)
        self.setMinimumSize(700, 280)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self._figure = Figure(figsize=(7, 2.8), layout="tight")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(111)
        layout.addWidget(self._canvas)
        self.clear()

    def clear(self):
        self._ax.clear()
        self._style_axes()
        self._ax.text(
            0.5,
            0.5,
            "Press Play to record wheel speeds",
            transform=self._ax.transAxes,
            ha="center",
            va="center",
            color="#888888",
        )
        self._canvas.draw_idle()

    def _style_axes(self):
        self._figure.patch.set_facecolor("#1a1a2e")
        self._ax.set_facecolor("#0f0f1a")
        self._ax.set_xlabel("Time (s)", color="#cccccc")
        self._ax.set_ylabel("ω (rad/s)", color="#cccccc")
        self._ax.tick_params(colors="#cccccc")
        for spine in self._ax.spines.values():
            spine.set_color("#444444")
        self._ax.grid(True, alpha=0.25, color="#666666")

    def update_plot(self, t_values, rw_speeds, current_t=None, setpoints=None):
        self._ax.clear()
        if len(t_values) == 0:
            self.clear()
            return

        if setpoints is None:
            setpoints = RW_SETPOINT
        setpoints = np.asarray(setpoints, dtype=_F64)

        t = np.asarray(t_values, dtype=_F64)
        speeds = np.asarray(rw_speeds, dtype=_F64)
        if speeds.ndim == 1:
            speeds = speeds.reshape(1, -1)
        elif speeds.shape[1] != 3 and speeds.shape[0] == 3:
            speeds = speeds.T
        n = min(len(t), speeds.shape[0])
        if n == 0:
            self.clear()
            return
        t = t[:n]
        speeds = speeds[:n]
        labels = ("ωx", "ωy", "ωz")
        colors = ("tab:blue", "tab:orange", "tab:green")

        for i, (label, color) in enumerate(zip(labels, colors)):
            self._ax.plot(t, speeds[:, i], label=label, color=color, linewidth=1.5)
            self._ax.hlines(
                setpoints[i],
                t[0],
                t[-1],
                colors=color,
                linestyles="dashed",
                alpha=0.45,
                linewidth=1.0,
            )

        if current_t is not None:
            self._ax.axvline(
                current_t, color="#ffffff", linestyle=":", alpha=0.6, linewidth=1.0
            )

        self._style_axes()
        self._ax.legend(
            loc="upper right", fontsize=8, facecolor="#1a1a2e", edgecolor="#444444"
        )
        self._canvas.draw_idle()

    def closeEvent(self, event):
        super().closeEvent(event)


class GroundTrackWindow(QDialog):
    """Modeless window with live sub-satellite ground track on a cartopy map."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ground track")
        self.setObjectName("GroundTrackWindow")
        self.setModal(False)
        self.setMinimumSize(700, 350)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self._has_cartopy = False
        self._ccrs = None
        self._trail_line = None
        self._position_marker = None
        self._map_ready = False
        self._message_label = QLabel(
            "Install cartopy to view the ground track:\n  pip install cartopy"
        )
        self._message_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._message_label.setWordWrap(True)
        self._message_label.hide()

        self._figure = Figure(figsize=(7, 3.5), layout="tight")
        self._canvas = FigureCanvasQTAgg(self._figure)
        layout.addWidget(self._message_label)
        layout.addWidget(self._canvas)
        self._init_cartopy()
        self.clear()

    def has_cartopy(self):
        return self._has_cartopy

    def _init_cartopy(self):
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
        except ImportError:
            self._has_cartopy = False
            self._canvas.hide()
            self._message_label.show()
            return

        self._has_cartopy = True
        self._ccrs = ccrs
        self._cfeature = cfeature
        self._longitude_formatter = LONGITUDE_FORMATTER
        self._latitude_formatter = LATITUDE_FORMATTER
        self._canvas.show()
        self._message_label.hide()

    def clear(self):
        self._trail_line = None
        self._position_marker = None
        self._map_ready = False
        self._figure.clear()
        if not self._has_cartopy:
            return
        self._ax = self._figure.add_subplot(111, projection=self._ccrs.PlateCarree())
        self._draw_basemap()
        self._ax.text(
            0.5,
            0.5,
            "Press Play to record ground track",
            transform=self._ax.transAxes,
            ha="center",
            va="center",
            color="#888888",
        )
        self._canvas.draw_idle()

    def _draw_basemap(self):
        ax = self._ax
        ax.set_global()
        ax.set_facecolor("#0f0f1a")
        self._figure.patch.set_facecolor("#1a1a2e")
        ax.coastlines(resolution="110m", linewidth=0.8, color="#888888")
        ax.add_feature(
            self._cfeature.BORDERS,
            linestyle=":",
            edgecolor="#666666",
            linewidth=0.5,
        )
        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.4,
            color="#555555",
            alpha=0.6,
            linestyle="--",
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"color": "#cccccc"}
        gl.ylabel_style = {"color": "#cccccc"}
        gl.xformatter = self._longitude_formatter
        gl.yformatter = self._latitude_formatter
        ax.set_xlabel("Longitude (°)", color="#cccccc")
        ax.set_ylabel("Latitude (°)", color="#cccccc")

    def update_plot(self, lats, lons):
        if not self._has_cartopy:
            return

        lats = np.asarray(lats, dtype=_F64)
        lons = np.asarray(lons, dtype=_F64)
        if len(lats) == 0:
            self.clear()
            return

        if not self._map_ready:
            self._figure.clear()
            self._ax = self._figure.add_subplot(111, projection=self._ccrs.PlateCarree())
            self._draw_basemap()
            self._map_ready = True

        transform = self._ccrs.PlateCarree()
        marker_lon = float(lons[-1])
        marker_lat = float(lats[-1])
        if len(lats) > 1:
            trail_lats, trail_lons = ground_track_trail_lat_lon(lats[:-1], lons[:-1])
            if self._trail_line is not None:
                self._trail_line.set_data(trail_lons, trail_lats)
                self._trail_line.set_visible(True)
            else:
                self._trail_line, = self._ax.plot(
                    trail_lons,
                    trail_lats,
                    color="#4da3ff",
                    linewidth=1.5,
                    alpha=0.85,
                    transform=transform,
                    zorder=3,
                )
        elif self._trail_line is not None:
            self._trail_line.set_visible(False)

        if self._position_marker is not None:
            self._position_marker.set_data([marker_lon], [marker_lat])
        else:
            self._position_marker, = self._ax.plot(
                [marker_lon],
                [marker_lat],
                marker="o",
                color="#ff6b6b",
                markersize=7,
                markeredgecolor="#ffffff",
                markeredgewidth=0.8,
                transform=transform,
                zorder=4,
                linestyle="None",
            )
        self._canvas.draw_idle()

    def closeEvent(self, event):
        super().closeEvent(event)


class AttitudeSidebar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(300)
        self._t_final = 0.0
        self._orbit_ready = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        self.config_button = QPushButton("Configuration…")
        layout.addWidget(self.config_button)

        playback_group = QGroupBox("Playback")
        playback_layout = QVBoxLayout(playback_group)

        button_row = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        self.play_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        button_row.addWidget(self.play_button)
        button_row.addWidget(self.pause_button)
        button_row.addWidget(self.stop_button)
        playback_layout.addLayout(button_row)

        self.time_label = QLabel("0 / 0 s")
        self.time_label.setMinimumWidth(105)
        playback_layout.addWidget(self.time_label)

        self.time_slider = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setValue(0)
        self.time_slider.setEnabled(False)
        playback_layout.addWidget(self.time_slider)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed"))
        self.speed_slider = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 200)
        self.speed_slider.setValue(10)
        self.speed_slider.setTickInterval(10)
        self.speed_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        speed_row.addWidget(self.speed_slider)
        self.speed_label = QLabel("1.0×")
        self.speed_label.setFixedWidth(40)
        speed_row.addWidget(self.speed_label)
        playback_layout.addLayout(speed_row)

        self.chase_checkbox = QCheckBox("Chase camera")
        playback_layout.addWidget(self.chase_checkbox)

        self.body_cube_checkbox = QCheckBox("Show body-fixed cube (instead of NED)")
        playback_layout.addWidget(self.body_cube_checkbox)

        self.body_frame_checkbox = QCheckBox("Show body-fixed frame")
        playback_layout.addWidget(self.body_frame_checkbox)

        self.earth_checkbox = QCheckBox("Show Earth")
        self.earth_checkbox.setChecked(True)
        playback_layout.addWidget(self.earth_checkbox)

        layout.addWidget(playback_group)

        mono_style = "font-family: Menlo;"

        state_group = QGroupBox("Simulation state")
        state_layout = QVBoxLayout(state_group)

        self.orbit_panel = QWidget()
        orbit_form = QFormLayout(self.orbit_panel)
        self.t_value = QLabel("—")
        self.radius_value = QLabel("—")
        self.speed_value = QLabel("—")
        for label in (self.t_value, self.radius_value, self.speed_value):
            label.setStyleSheet(mono_style)
        orbit_form.addRow("Time (s)", self.t_value)
        orbit_form.addRow("Radius (km)", self.radius_value)
        orbit_form.addRow("Speed (m/s)", self.speed_value)
        state_layout.addWidget(self.orbit_panel)

        attitude_group = QGroupBox("NED attitude")
        self.attitude_group = attitude_group
        attitude_form = QFormLayout(attitude_group)
        self.yaw_value = QLabel("—")
        self.pitch_value = QLabel("—")
        self.roll_value = QLabel("—")
        self.yaw_rate_value = QLabel("—")
        self.pitch_rate_value = QLabel("—")
        self.roll_rate_value = QLabel("—")
        for label in (
            self.yaw_value,
            self.pitch_value,
            self.roll_value,
            self.yaw_rate_value,
            self.pitch_rate_value,
            self.roll_rate_value,
        ):
            label.setStyleSheet(mono_style)
        attitude_form.addRow("Yaw (deg)", self.yaw_value)
        attitude_form.addRow("Pitch (deg)", self.pitch_value)
        attitude_form.addRow("Roll (deg)", self.roll_value)
        attitude_form.addRow("Yaw rate (deg/s)", self.yaw_rate_value)
        attitude_form.addRow("Pitch rate (deg/s)", self.pitch_rate_value)
        attitude_form.addRow("Roll rate (deg/s)", self.roll_rate_value)
        state_layout.addWidget(attitude_group)

        self.state_placeholder = QLabel(
            "Open Configuration to set orbit and wheel setpoints"
        )
        self.state_placeholder.setWordWrap(True)
        state_layout.addWidget(self.state_placeholder)

        layout.addWidget(state_group)

        wheels_group = QGroupBox("Reaction wheel speeds")
        wheels_form = QFormLayout(wheels_group)
        self.wx_value = QLabel("—")
        self.wy_value = QLabel("—")
        self.wz_value = QLabel("—")
        for label in (self.wx_value, self.wy_value, self.wz_value):
            label.setStyleSheet(mono_style)
        wheels_form.addRow("ωx (rad/s)", self.wx_value)
        wheels_form.addRow("ωy (rad/s)", self.wy_value)
        wheels_form.addRow("ωz (rad/s)", self.wz_value)
        layout.addWidget(wheels_group)

        layout.addStretch()

        self._set_state_readings_visible(False)

    def set_orbit_ready(self, ready):
        self._orbit_ready = ready
        self.play_button.setEnabled(ready)

    def set_t_final(self, t_final):
        self._t_final = t_final

    def speed_multiplier(self):
        return self.speed_slider.value() / 10.0

    def update_speed_label(self):
        self.speed_label.setText(f"{self.speed_multiplier():.1f}×")

    def set_timeline_frame(self, frame, t, n_frames):
        self.time_slider.blockSignals(True)
        max_frame = max(0, n_frames - 1)
        self.time_slider.setRange(0, max_frame)
        self.time_slider.setEnabled(n_frames > 1)
        self.time_slider.setValue(min(frame, max_frame))
        self.time_slider.blockSignals(False)
        if self._t_final > 0:
            t_orbit = t % self._t_final
            lap = int(t // self._t_final) + 1
            lap_suffix = f"  lap {lap}" if lap > 1 else ""
        else:
            t_orbit = t
            lap_suffix = ""
        self.time_label.setText(f"{t_orbit:.0f} / {self._t_final:.0f} s{lap_suffix}")

    def set_playback_state(self, playing, paused):
        self.play_button.setEnabled(self._orbit_ready and not playing)
        self.pause_button.setEnabled(playing)
        self.stop_button.setEnabled(playing or paused)

    def _set_state_readings_visible(self, visible):
        self.orbit_panel.setVisible(visible)
        self.attitude_group.setVisible(visible)
        self.state_placeholder.setVisible(not visible)

    def update_readings(self, t, radius, speed, attitude, attitude_rates):
        roll_deg, pitch_deg, yaw_deg = attitude_deg(attitude)
        roll_dot, pitch_dot, yaw_dot = np.degrees(attitude_rates)
        self._set_state_readings_visible(True)
        self.t_value.setText(f"{t:.0f}")
        self.radius_value.setText(f"{radius / 1e3:.1f}")
        self.speed_value.setText(f"{speed:.1f}")
        self.yaw_value.setText(f"{yaw_deg:.2f}")
        self.pitch_value.setText(f"{pitch_deg:.2f}")
        self.roll_value.setText(f"{roll_deg:.2f}")
        self.yaw_rate_value.setText(f"{yaw_dot:.4f}")
        self.pitch_rate_value.setText(f"{pitch_dot:.4f}")
        self.roll_rate_value.setText(f"{roll_dot:.4f}")

    def set_state_message(self, message):
        self._set_state_readings_visible(False)
        self.state_placeholder.setText(message)

    def update_wheel_readings(self, rw_speeds, setpoint=None):
        if setpoint is None:
            setpoint = RW_SETPOINT
        sp = np.asarray(setpoint, dtype=_F64)
        self.wx_value.setText(f"{rw_speeds[0]:.4f}  (sp {sp[0]:.2f})")
        self.wy_value.setText(f"{rw_speeds[1]:.4f}  (sp {sp[1]:.2f})")
        self.wz_value.setText(f"{rw_speeds[2]:.4f}  (sp {sp[2]:.2f})")


# ---- Main window / background worker ----


class SimulationWorker(QtCore.QObject):
    """Runs one orbit timestep (RW integration) on a background thread."""

    step_finished = QtCore.Signal(bool)
    step_failed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.simulation = None
        self._cancel = threading.Event()

    def bind(self, simulation):
        self.simulation = simulation

    @QtCore.Slot()
    def request_cancel(self):
        self._cancel.set()
        if self.simulation is not None:
            self.simulation._cancel_flag[0] = 1

    @QtCore.Slot()
    def run_step(self):
        self._cancel.clear()
        if self.simulation is not None:
            self.simulation._cancel_flag[0] = 0
        try:
            has_more = self.simulation.step(cancel_event=self._cancel)
        except Exception as exc:
            self.step_failed.emit(str(exc))
            return
        self.step_finished.emit(bool(has_more))


class AttitudeMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Attitude Visualization")
        self.simulation = AttitudeSimulation()
        self.frame = 0
        self.playing = False
        self.paused = False
        self._step_in_flight = False
        self._pending_stop = False

        self._pace_timer = QtCore.QTimer(self)
        self._pace_timer.setSingleShot(True)
        self._pace_timer.timeout.connect(self._dispatch_simulation_step)

        self._worker_thread = QtCore.QThread(self)
        self._worker = SimulationWorker()
        self._worker.bind(self.simulation)
        self._worker.moveToThread(self._worker_thread)
        self._worker.step_finished.connect(self._on_worker_step_finished)
        self._worker.step_failed.connect(self._on_worker_step_failed)
        self._worker_thread.start()

        self.config_dialog = AttitudeConfigDialog(self)

        settings_menu = self.menuBar().addMenu("Settings")
        self._config_action = QAction("Configuration…", self)
        self._config_action.setShortcut("Ctrl+,")
        settings_menu.addAction(self._config_action)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)

        self.sidebar = AttitudeSidebar()
        layout.addWidget(self.sidebar)

        self.canvas = AttitudeCanvas(self.simulation, parent=central)
        layout.addWidget(self.canvas.native, stretch=1)

        self.wheel_plot_window = ReactionWheelSpeedWindow(self)
        self.wheel_plot_window.hide()

        self.ground_track_window = GroundTrackWindow(self)
        self.ground_track_window.hide()

        self.sidebar.play_button.clicked.connect(self.play)
        self.sidebar.pause_button.clicked.connect(self.pause)
        self.sidebar.stop_button.clicked.connect(self.stop)
        self.sidebar.config_button.clicked.connect(self._show_config_dialog)
        self._config_action.triggered.connect(self._show_config_dialog)
        self.config_dialog.apply_orbit_button.clicked.connect(self._apply_orbit)
        self.config_dialog.apply_rw_button.clicked.connect(self._sync_rw_setpoint)
        self.config_dialog.apply_mt_button.clicked.connect(self._sync_mt_config)
        self.config_dialog.detumble_checkbox.toggled.connect(self._sync_detumble_config)
        for field in self.config_dialog.orbit_fields():
            field.valueChanged.connect(self._on_orbit_field_changed)
        self.sidebar.speed_slider.valueChanged.connect(self._on_speed_changed)
        self.sidebar.chase_checkbox.toggled.connect(self._on_chase_toggled)
        self.config_dialog.chase_checkbox.toggled.connect(self._on_config_chase_toggled)
        for field in self.config_dialog.chase_param_fields():
            field.valueChanged.connect(self._on_chase_params_changed)
        self.sidebar.body_cube_checkbox.toggled.connect(self._on_body_cube_toggled)
        self.sidebar.body_frame_checkbox.toggled.connect(self._on_body_frame_toggled)
        self.sidebar.earth_checkbox.toggled.connect(self._on_earth_toggled)
        self.sidebar.time_slider.valueChanged.connect(self._on_timeline_scrub)
        self.config_dialog.wheel_plot_checkbox.toggled.connect(
            self._on_wheel_plot_toggled
        )
        self.wheel_plot_window.finished.connect(
            self._on_wheel_plot_window_finished
        )
        self.config_dialog.ground_track_checkbox.toggled.connect(
            self._on_ground_track_toggled
        )
        self.ground_track_window.finished.connect(
            self._on_ground_track_window_finished
        )

        self._refresh_display()
        self.sidebar.update_speed_label()
        self.config_dialog._update_detumble_ui_state()

    def _show_config_dialog(self):
        self.config_dialog.show()
        self.config_dialog.raise_()
        self.config_dialog.activateWindow()

    def _on_orbit_field_changed(self, _value):
        self.sidebar.set_orbit_ready(False)

    def _sync_rw_setpoint(self):
        global RW_SETPOINT
        RW_SETPOINT = self.config_dialog.read_rw_setpoint()
        self.simulation.rw_setpoint = RW_SETPOINT.copy()
        if self.playing:
            if self.simulation.orbit_configured and self.simulation.frame_count() > 0:
                frame_data = self.simulation.frame_data(self.frame)
                self.sidebar.update_wheel_readings(
                    frame_data["rw_speeds"], self.simulation.rw_setpoint
                )
            if self.wheel_plot_window.isVisible():
                frame_data_t = None
                if self.simulation.frame_count() > 0:
                    frame_data_t = self.simulation.frame_data(self.frame)["t"]
                self._update_wheel_plot(frame_data_t=frame_data_t)
        else:
            self._refresh_display()

    def _sync_mt_config(self):
        global MT_ENABLED, MT_DIPOLE_COMMAND
        if self.config_dialog.read_detumble_enabled():
            return
        mt_config = self.config_dialog.read_mt_config()
        MT_ENABLED = mt_config["enabled"]
        MT_DIPOLE_COMMAND = mt_config["dipole_command"].copy()
        self.simulation.mt_enabled = MT_ENABLED
        self.simulation.mt_dipole_command = MT_DIPOLE_COMMAND.copy()
        self.simulation.mt_model.set_dipole_command(MT_DIPOLE_COMMAND)

    def _sync_detumble_config(self, _checked=False):
        global DETUMBLE_MODE, MT_ENABLED
        DETUMBLE_MODE = self.config_dialog.read_detumble_enabled()
        self.simulation.detumble_mode = DETUMBLE_MODE
        self.simulation._update_body_inertia()
        self.config_dialog._update_detumble_ui_state()
        if DETUMBLE_MODE:
            MT_ENABLED = False
            self.simulation.mt_enabled = False
            self.config_dialog.mt_enabled_checkbox.setChecked(False)
        else:
            self._sync_mt_config()

    def _apply_orbit(self):
        if self.playing:
            return
        params = self.config_dialog.read_orbit_params()
        try:
            self.simulation.configure_orbit(**params)
        except ValueError as exc:
            self.sidebar.set_state_message(f"Invalid orbit:\n{exc}")
            self.sidebar.set_orbit_ready(False)
            return

        self.frame = 0
        self.sidebar.set_t_final(self.simulation.t_final)
        self.sidebar.set_orbit_ready(True)
        self._worker.bind(self.simulation)
        self.canvas.set_orbit_view(self.simulation.orbit_radius_km)
        self.canvas.set_trajectory(self.simulation.trajectory_km())
        self.wheel_plot_window.clear()
        self.ground_track_window.clear()
        self._refresh_display()

    def _on_speed_changed(self, _value):
        self.sidebar.update_speed_label()
        if self.playing and not self._step_in_flight and self._pace_timer.isActive():
            self._pace_timer.start(self._timer_interval_ms())

    def closeEvent(self, event):
        self._worker.request_cancel()
        self._worker_thread.quit()
        self._worker_thread.wait(2000)
        super().closeEvent(event)

    def _dispatch_simulation_step(self):
        if self._step_in_flight:
            return
        self._step_in_flight = True
        invoked = QtCore.QMetaObject.invokeMethod(
            self._worker,
            "run_step",
            QtCore.Qt.QueuedConnection,
        )
        if not invoked:
            self._step_in_flight = False
            self._on_worker_step_failed(
                "Failed to queue simulation step on worker thread"
            )

    def _on_worker_step_finished(self, has_more):
        self._step_in_flight = False

        if self._pending_stop:
            self._pending_stop = False
            self._finish_stop()
            return

        if not self.playing:
            return

        self.frame = self.simulation.frame_count() - 1
        throttle_heavy = self.frame % 4 == 0
        update_plot = self.wheel_plot_window.isVisible() and throttle_heavy
        update_ground_track = self.ground_track_window.isVisible() and throttle_heavy
        self._refresh_display(
            update_plot=update_plot,
            update_ground_track=update_ground_track,
        )

        if not has_more:
            if self.playing:
                self.pause()
            return

        self._pace_timer.start(self._timer_interval_ms())

    def _on_worker_step_failed(self, message):
        self._step_in_flight = False
        self._pending_stop = False
        self.playing = False
        self.config_dialog.set_orbit_controls_enabled(True)
        self.config_dialog.set_rw_controls_enabled(True)
        self.config_dialog.set_mt_controls_enabled(True)
        self.sidebar.set_playback_state(playing=False, paused=False)
        self.sidebar.set_orbit_ready(self.simulation.orbit_configured)
        self.sidebar.set_state_message(f"Simulation error:\n{message}")

    def _sync_chase_checkbox(self, checked, source):
        if source != "sidebar":
            self.sidebar.chase_checkbox.blockSignals(True)
            self.sidebar.chase_checkbox.setChecked(checked)
            self.sidebar.chase_checkbox.blockSignals(False)
        if source != "config":
            self.config_dialog.chase_checkbox.blockSignals(True)
            self.config_dialog.chase_checkbox.setChecked(checked)
            self.config_dialog.chase_checkbox.blockSignals(False)

    def _on_chase_toggled(self, checked):
        self._sync_chase_checkbox(checked, source="sidebar")
        self.canvas.set_chase_camera(checked)
        self._refresh_display()

    def _on_config_chase_toggled(self, checked):
        self._sync_chase_checkbox(checked, source="config")
        self.canvas.set_chase_camera(checked)
        self._refresh_display()

    def _on_chase_params_changed(self, _value):
        self.canvas.set_chase_params(**self.config_dialog.read_chase_params())
        if self.canvas.chase_camera:
            self._refresh_display()

    def _on_body_cube_toggled(self, checked):
        self.canvas.set_show_body_cube(checked)
        self._refresh_display()

    def _on_body_frame_toggled(self, checked):
        self.canvas.set_show_body_frame(checked)
        self._refresh_display()

    def _on_earth_toggled(self, checked):
        self.canvas.set_show_earth(checked)

    def _on_wheel_plot_toggled(self, checked):
        if checked:
            self.wheel_plot_window.show()
            self.wheel_plot_window.raise_()
            self.wheel_plot_window.activateWindow()
            self._update_wheel_plot(frame_data_t=None)
        else:
            self.wheel_plot_window.hide()

    def _on_wheel_plot_window_finished(self, _result):
        self.config_dialog.wheel_plot_checkbox.blockSignals(True)
        self.config_dialog.wheel_plot_checkbox.setChecked(False)
        self.config_dialog.wheel_plot_checkbox.blockSignals(False)

    def _on_ground_track_toggled(self, checked):
        if checked and not self.ground_track_window.has_cartopy():
            QMessageBox.warning(
                self,
                "Cartopy required",
                "The ground track map requires cartopy.\n\n"
                "Install it with:\n  pip install cartopy",
            )
            self.config_dialog.ground_track_checkbox.blockSignals(True)
            self.config_dialog.ground_track_checkbox.setChecked(False)
            self.config_dialog.ground_track_checkbox.blockSignals(False)
            return
        if checked:
            self.ground_track_window.show()
            self.ground_track_window.raise_()
            self.ground_track_window.activateWindow()
            self._update_ground_track()
        else:
            self.ground_track_window.hide()

    def _on_ground_track_window_finished(self, _result):
        self.config_dialog.ground_track_checkbox.blockSignals(True)
        self.config_dialog.ground_track_checkbox.setChecked(False)
        self.config_dialog.ground_track_checkbox.blockSignals(False)

    def _update_ground_track(self):
        if not self.ground_track_window.isVisible():
            return
        if self.simulation.frame_count() == 0:
            self.ground_track_window.clear()
            return
        lats, lons = ground_track_lat_lon(self.simulation, end_frame=self.frame)
        self.ground_track_window.update_plot(lats, lons)

    def _update_wheel_plot(self, frame_data_t=None):
        if not self.wheel_plot_window.isVisible():
            return
        t_vals, speeds = self.simulation.wheel_speed_history()
        if frame_data_t is None and self.simulation.frame_count() > 0:
            frame_data_t = self.simulation.frame_data(self.frame)["t"]
        self.wheel_plot_window.update_plot(
            t_vals,
            speeds,
            current_t=frame_data_t,
            setpoints=self.simulation.rw_setpoint,
        )

    def _on_timeline_scrub(self, frame):
        if self.playing:
            return
        self.frame = frame
        self._refresh_display()

    def _timer_interval_ms(self):
        speed = max(self.sidebar.speed_multiplier(), 0.01)
        return max(1, int(round(BASE_FRAME_MS / speed)))

    def _refresh_display(self, update_plot=True, update_ground_track=True):
        if not self.simulation.orbit_configured:
            self.canvas.update()
            return

        frame_data = self.simulation.frame_data(self.frame)
        if self.simulation.consume_trajectory_update():
            self.canvas.set_trajectory(self.simulation.trajectory_km())
        eci_pos, eci_speed, attitude, t = self.canvas.update_frame(frame_data)
        speed = np.linalg.norm(eci_speed)
        radius = np.linalg.norm(eci_pos)
        self.sidebar.update_readings(
            t, radius, speed, attitude, frame_data["attitude_rates"]
        )
        self.sidebar.update_wheel_readings(
            frame_data["rw_speeds"], self.simulation.rw_setpoint
        )
        self.sidebar.set_timeline_frame(self.frame, t, self.simulation.frame_count())
        if update_plot and not self._step_in_flight:
            self._update_wheel_plot(frame_data_t=t)
        if update_ground_track and not self._step_in_flight:
            self._update_ground_track()

    def play(self):
        if self.playing or not self.simulation.orbit_configured or self._step_in_flight:
            return
        self.playing = True
        self.paused = False
        self._pending_stop = False
        self.sidebar.set_state_message("Computing…")
        self.config_dialog.set_orbit_controls_enabled(False)
        self.config_dialog.set_rw_controls_enabled(False)
        self.config_dialog.set_mt_controls_enabled(False)
        self.config_dialog.set_detumble_controls_enabled(False)
        self.sidebar.set_playback_state(playing=True, paused=False)
        self.sidebar.time_slider.setEnabled(False)
        self._dispatch_simulation_step()

    def pause(self):
        if not self.playing and not self._step_in_flight:
            return
        self._pace_timer.stop()
        self.playing = False
        self.paused = True
        self.config_dialog.set_orbit_controls_enabled(True)
        self.config_dialog.set_rw_controls_enabled(True)
        self.config_dialog.set_mt_controls_enabled(True)
        self.config_dialog.set_detumble_controls_enabled(True)
        self.sidebar.set_playback_state(playing=False, paused=True)
        self.sidebar.time_slider.setEnabled(self.simulation.frame_count() > 1)
        if self.simulation.frame_count() > 0:
            self._refresh_display(update_plot=True, update_ground_track=True)

    def stop(self):
        self._pace_timer.stop()
        self.playing = False
        self.paused = False
        self._worker.request_cancel()
        if self._step_in_flight:
            self._pending_stop = True
            return
        self._finish_stop()

    def _finish_stop(self):
        self.simulation.reset()
        self.frame = 0
        self.config_dialog.set_orbit_controls_enabled(True)
        self.config_dialog.set_rw_controls_enabled(True)
        self.config_dialog.set_mt_controls_enabled(True)
        self.config_dialog.set_detumble_controls_enabled(True)
        self.config_dialog.set_rw_setpoint_fields(self.simulation.rw_setpoint)
        self.config_dialog.set_mt_config_fields(
            self.simulation.mt_enabled, self.simulation.mt_dipole_command
        )
        self.config_dialog.set_detumble_enabled(self.simulation.detumble_mode)
        self.sidebar.set_orbit_ready(self.simulation.orbit_configured)
        self.sidebar.set_playback_state(playing=False, paused=False)
        self.wheel_plot_window.clear()
        self.ground_track_window.clear()
        self._refresh_display()


# ---- Entry point ----


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Orbit and attitude visualization")
    parser.add_argument(
        "--detumble",
        action="store_true",
        help="Enable magnetorquer detumble mode (B-dot + NED z alignment)",
    )
    args = parser.parse_args(argv)

    global DETUMBLE_MODE
    if args.detumble:
        DETUMBLE_MODE = True

    qt_app = QApplication(sys.argv)
    window = AttitudeMainWindow()
    if args.detumble:
        window.config_dialog.set_detumble_enabled(True)
        window._sync_detumble_config()
    window.resize(1200, 800)
    window.show()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
