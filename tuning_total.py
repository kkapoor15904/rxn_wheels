# %%
"""Simplified whole-attitude control tuning (inertial + body frames only).

Outer loops (independent PID triplets):
  - Angle: roll/pitch/yaw -> wheel-rate setpoints
  - Rate: Euler rates -> wheel-rate setpoints
Enable either loop or sum both. Inner PID: wheel rates -> PWM -> body torque.
"""

import matplotlib.pyplot as plt
import numpy as np

from core import (
    BodyInertialRotationState,
    ReactionWheelStates,
    omega_OB_B_from_euler_attitude_mat,
)
from utils import (
    PIDController,
    advance_r_ib,
    class_rk4_step,
    euler_zyx_from_matrix,
    rk4_step,
    smooth,
)

_F64 = np.float64

# ---- Body parameters (simplified tuner; not the 1000 kg / 10 m orbit sim) ----
BODY_M = 100.0  # kg
BODY_L = 2.0  # m characteristic length -> J = m*l^2/6 ≈ 67 kg·m²

# ---- Outer attitude PID: angle loop ----
ATT_ANGLE_PID_KP = 5.0
ATT_ANGLE_PID_KI = 0.0
ATT_ANGLE_PID_KD = 0.0

# ---- Outer attitude PID: rate loop ----
ATT_RATE_PID_KP = 5.0
ATT_RATE_PID_KI = 0.0
ATT_RATE_PID_KD = 0.0

ENABLE_ANGLE_LOOP = True
ENABLE_RATE_LOOP = False

# ---- Inner reaction-wheel PID (same as tuning.py / attitude_visuals) ----
RW_PID_KP = 0.005
RW_PID_KI = 0.01
RW_PID_KD = 0.0

# ---- Simulation defaults ----
DT = 1e-3
T_MAX = 40.0
T0 = 10.0

ANGLE_SETPOINT = np.array([0.5, 0.0, 0.0], dtype=_F64)
RATE_SETPOINT = np.zeros(3, dtype=_F64)

# Live GUI streaming
DEBOUNCE_MS = 250
STEPS_PER_TICK = 150
SIM_TICK_MS = 16
PLOT_DECIMATE = 4
MAX_PLOT_POINTS = 8000
PLOT_REDRAW_EVERY = 2


def attitude_from_r_ib(r_ib: np.ndarray) -> np.ndarray:
    """ZYX Euler ``[roll, pitch, yaw]`` from inertial->body rotation (O == I)."""
    return euler_zyx_from_matrix(r_ib)


def euler_rates_from_omega_ib_b(
    attitude: np.ndarray, omega_ib_b: np.ndarray
) -> np.ndarray:
    """NED-style Euler rates when the reference frame is inertial (omega_IO_B = 0)."""
    e_mat = omega_OB_B_from_euler_attitude_mat(attitude)
    return np.linalg.solve(e_mat, np.asarray(omega_ib_b, dtype=_F64))


def wrap_angle_error(error: np.ndarray) -> np.ndarray:
    return (error + np.pi) % (2 * np.pi) - np.pi


def attitude_deg(attitude: np.ndarray) -> np.ndarray:
    """ZYX Euler angles in degrees, wrapped to (-180, 180] for display."""
    att = np.asarray(attitude, dtype=_F64)
    return np.degrees((att + np.pi) % (2 * np.pi) - np.pi)


def _ylim_with_setpoints(data_min, data_max, setpoints, pad_frac=0.1):
    """Y limits that include both trace data and reference setpoint lines."""
    span = max(float(data_max - data_min), 1e-3)
    y_lo = float(data_min) - pad_frac * span - 0.05
    y_hi = float(data_max) + pad_frac * span + 0.05
    if setpoints is not None:
        sp = np.asarray(setpoints, dtype=_F64)
        sp_min = float(np.min(sp))
        sp_max = float(np.max(sp))
        sp_span = max(sp_max - sp_min, abs(sp_max), abs(sp_min), 1e-3)
        if span >= 0.1 * sp_span:
            y_lo = min(y_lo, sp_min)
            y_hi = max(y_hi, sp_max)
    return y_lo, y_hi


def attitude_to_wheel_rates(att_rates: np.ndarray) -> np.ndarray:
    """Map ``[roll, pitch, yaw]`` Euler rates to body wheel axes ``[wx, wy, wz]``."""
    return np.asarray(att_rates, dtype=_F64).copy()


class TotalAttitudeSimulation:
    """Closed-loop attitude + reaction-wheel simulation without orbital motion."""

    def __init__(
        self,
        angle_setpoint=ANGLE_SETPOINT,
        rate_setpoint=RATE_SETPOINT,
        enable_angle_loop=ENABLE_ANGLE_LOOP,
        enable_rate_loop=ENABLE_RATE_LOOP,
        t0=T0,
        t_max=T_MAX,
        dt=DT,
        att_angle_pid=(ATT_ANGLE_PID_KP, ATT_ANGLE_PID_KI, ATT_ANGLE_PID_KD),
        att_rate_pid=(ATT_RATE_PID_KP, ATT_RATE_PID_KI, ATT_RATE_PID_KD),
        rw_pid=(RW_PID_KP, RW_PID_KI, RW_PID_KD),
        body_m=BODY_M,
        body_l=BODY_L,
    ):
        self.angle_setpoint = np.asarray(angle_setpoint, dtype=_F64)
        self.rate_setpoint = np.asarray(rate_setpoint, dtype=_F64)
        self.enable_angle_loop = bool(enable_angle_loop)
        self.enable_rate_loop = bool(enable_rate_loop)
        self.t0 = float(t0)
        self.t_max = t_max
        self.dt = dt

        self.body_rot_state = BodyInertialRotationState(m=body_m, l=body_l)
        self.rw_model = ReactionWheelStates()
        self.u_max = float(self.rw_model.U_max)
        self.i_max = float(self.rw_model.i_max)

        self.att_angle_pid_params = att_angle_pid
        self.att_rate_pid_params = att_rate_pid
        self.rw_pid_params = rw_pid
        self.body_m = float(body_m)
        self.body_l = float(body_l)
        self._zeros3 = np.zeros(3, dtype=_F64)
        self._omega_sp = np.zeros(3, dtype=_F64)
        self._duty = np.zeros(3, dtype=_F64)
        self._pwm_voltage = np.zeros(3, dtype=_F64)
        self._rotvec = np.zeros(3, dtype=_F64)
        self._ensure_batch_capacity(256)
        self.reset()

    def _ensure_batch_capacity(self, size: int):
        if getattr(self, "_batch_cap", 0) >= size:
            return
        self._batch_cap = size
        self._batch_t = np.empty(size, dtype=_F64)
        self._batch_attitude = np.empty((size, 3), dtype=_F64)
        self._batch_euler_rates = np.empty((size, 3), dtype=_F64)
        self._batch_omega_ib_b = np.empty((size, 3), dtype=_F64)
        self._batch_omega_wheel_sp = np.empty((size, 3), dtype=_F64)
        self._batch_omega_bw_b = np.empty((size, 3), dtype=_F64)
        self._batch_pwm_voltage = np.empty((size, 3), dtype=_F64)
        self._batch_ext_torque = np.empty((size, 3), dtype=_F64)

    def reset(self):
        self.idx = 0
        self.t = 0.0
        self.body_rot_state.reset()
        self.rw_model.reset()
        self.r_ib = np.eye(3, dtype=_F64)
        self.ext_torque = np.zeros(3, dtype=_F64)
        self._prev_rw_state = self.rw_model.flat_state().copy()

        self.att_angle_controllers = [
            PIDController(
                Kp=self.att_angle_pid_params[0],
                Ki=self.att_angle_pid_params[1],
                Kd=self.att_angle_pid_params[2],
                dt=self.dt,
            )
            for _ in range(3)
        ]
        self.att_rate_controllers = [
            PIDController(
                Kp=self.att_rate_pid_params[0],
                Ki=self.att_rate_pid_params[1],
                Kd=self.att_rate_pid_params[2],
                dt=self.dt,
            )
            for _ in range(3)
        ]
        self.rw_controllers = [
            PIDController(
                Kp=self.rw_pid_params[0],
                Ki=self.rw_pid_params[1],
                Kd=self.rw_pid_params[2],
                dt=self.dt,
            )
            for _ in range(3)
        ]

    def update_params(self, **params) -> bool:
        """Hot-update parameters in place. Returns False if a full reset is required."""
        needs_reset = False
        for key in ("dt", "body_m", "body_l", "t0", "t_max"):
            if key in params and float(getattr(self, key, object())) != float(params[key]):
                needs_reset = True
                break
        if needs_reset:
            return False

        self.angle_setpoint = np.asarray(params["angle_setpoint"], dtype=_F64)
        self.rate_setpoint = np.asarray(params["rate_setpoint"], dtype=_F64)
        self.enable_angle_loop = bool(params["enable_angle_loop"])
        self.enable_rate_loop = bool(params["enable_rate_loop"])

        for i, controller in enumerate(self.att_angle_controllers):
            kp, ki, kd = params["att_angle_pid"]
            controller.set_gains(kp, ki, kd)
        for controller in self.att_rate_controllers:
            kp, ki, kd = params["att_rate_pid"]
            controller.set_gains(kp, ki, kd)
        for controller in self.rw_controllers:
            kp, ki, kd = params["rw_pid"]
            controller.set_gains(kp, ki, kd)
        return True

    def _blend_setpoint(self, target: np.ndarray, t: float) -> np.ndarray:
        if t < self.t0:
            return np.zeros(3, dtype=_F64)
        return smooth(np.zeros(3, dtype=_F64), target, 2.0, t - self.t0)

    def _outer_wheel_rate_setpoint(
        self, t: float, attitude: np.ndarray, omega_ib_b: np.ndarray
    ) -> np.ndarray:
        omega_sp = np.zeros(3, dtype=_F64)

        if self.enable_angle_loop:
            target = self._blend_setpoint(self.angle_setpoint, t)
            angle_error = wrap_angle_error(target - attitude)
            for controller, err in zip(self.att_angle_controllers, angle_error):
                controller.step(float(err))
            omega_sp += np.array(
                [c.output for c in self.att_angle_controllers], dtype=_F64
            )

        if self.enable_rate_loop:
            target = self._blend_setpoint(self.rate_setpoint, t)
            euler_dot = euler_rates_from_omega_ib_b(attitude, omega_ib_b)
            rate_error = target - euler_dot
            for controller, err in zip(self.att_rate_controllers, rate_error):
                controller.step(float(err))
            omega_sp += np.array(
                [c.output for c in self.att_rate_controllers], dtype=_F64
            )

        return attitude_to_wheel_rates(omega_sp)

    def _integrate_rw(self, pwm_voltage: np.ndarray):
        """RK4 step on ``ReactionWheelStates`` (motor dynamics from core)."""
        flat = self.rw_model.flat_state()
        saved = self.rw_model.space.copy()
        pwm_voltage = np.asarray(pwm_voltage, dtype=_F64)

        def deriv(x, tau, pwm_voltage=pwm_voltage):
            self.rw_model.set_flat_state(x)
            return self.rw_model.derivative(tau, pwm_voltage).reshape(6)

        try:
            flat += rk4_step(deriv, flat, t=0.0, dt=self.dt)
        finally:
            self.rw_model.space = saved
        flat[3:] = np.clip(flat[3:], -self.i_max, self.i_max)
        self.rw_model.set_flat_state(flat)

    def _advance_attitude(self, omega_ib_b: np.ndarray):
        self._rotvec[:] = omega_ib_b * self.dt
        self.r_ib = advance_r_ib(self.r_ib, self._rotvec)

    def _advance(self, record_index=None) -> bool:
        if self.t_max is not None and self.t > self.t_max + self.t0:
            return False

        t = self.idx * self.dt
        self.t = t
        attitude = euler_zyx_from_matrix(self.r_ib)

        self.body_rot_state.space += class_rk4_step(
            self.body_rot_state, 0.0, self.dt, self.ext_torque
        )
        omega_ib_b = self.body_rot_state.space.copy()
        omega_ib_b_dot = self.body_rot_state.derivative(0.0, self.ext_torque)
        self._advance_attitude(omega_ib_b)

        omega_bw_b = self.rw_model.space[0]
        if t < self.t0:
            omega_wheel_sp = self._zeros3
            pwm_voltage = self._zeros3
            self._integrate_rw(pwm_voltage)
            rw_deriv = self.rw_model.derivative(0.0, pwm_voltage).reshape(6)
        else:
            omega_wheel_sp = self._outer_wheel_rate_setpoint(t, attitude, omega_ib_b)
            rw_error = omega_wheel_sp - omega_bw_b

            for controller, err in zip(self.rw_controllers, rw_error):
                controller.step(float(err))
                controller.output = max(min(controller.output, 1.0), 0.0)

            self._duty[:] = [c.output for c in self.rw_controllers]
            self._pwm_voltage[:] = self._duty * self.u_max
            pwm_voltage = self._pwm_voltage
            self._integrate_rw(pwm_voltage)
            rw_deriv = self.rw_model.derivative(0.0, pwm_voltage).reshape(6)

        omega_bw_b_dot = rw_deriv[:3]
        # core flow step 9: omega_IB_B from body integration (step 4), before next wheel substep.
        self.ext_torque = self.rw_model.torque_on_body(
            omega_bw_b_dot, omega_ib_b, omega_ib_b_dot
        )

        attitude = euler_zyx_from_matrix(self.r_ib)
        euler_rates = euler_rates_from_omega_ib_b(attitude, omega_ib_b)
        omega_bw_b_now = self.rw_model.space[0]

        if record_index is not None:
            self._batch_t[record_index] = t
            self._batch_attitude[record_index] = attitude
            self._batch_euler_rates[record_index] = euler_rates
            self._batch_omega_ib_b[record_index] = omega_ib_b
            self._batch_omega_wheel_sp[record_index] = omega_wheel_sp
            self._batch_omega_bw_b[record_index] = omega_bw_b_now
            self._batch_pwm_voltage[record_index] = pwm_voltage
            self._batch_ext_torque[record_index] = self.ext_torque
        else:
            self._last_record = {
                "t": t,
                "attitude": attitude.copy(),
                "euler_rates": euler_rates.copy(),
                "omega_ib_b": omega_ib_b.copy(),
                "omega_wheel_sp": np.asarray(omega_wheel_sp, dtype=_F64).copy(),
                "omega_bw_b": omega_bw_b_now.copy(),
                "pwm_voltage": np.asarray(pwm_voltage, dtype=_F64).copy(),
                "ext_torque": self.ext_torque.copy(),
            }

        self._prev_rw_state = self.rw_model.flat_state().copy()
        self.idx += 1
        return True

    def step_batch(self, n_steps: int):
        """Run up to ``n_steps``; return ``(count, arrays)`` or ``(0, None)`` when done."""
        if n_steps <= 0:
            return 0, None
        self._ensure_batch_capacity(n_steps)
        count = 0
        for i in range(n_steps):
            if not self._advance(record_index=i):
                break
            count += 1
        if count == 0:
            return 0, None
        return count, {
            "t": self._batch_t[:count],
            "attitude": self._batch_attitude[:count],
            "euler_rates": self._batch_euler_rates[:count],
            "omega_ib_b": self._batch_omega_ib_b[:count],
            "omega_wheel_sp": self._batch_omega_wheel_sp[:count],
            "omega_bw_b": self._batch_omega_bw_b[:count],
            "pwm_voltage": self._batch_pwm_voltage[:count],
            "ext_torque": self._batch_ext_torque[:count],
        }

    def step(self):
        if not self._advance():
            return None
        return self._last_record


def run_simulation(
    angle_setpoint=ANGLE_SETPOINT,
    rate_setpoint=RATE_SETPOINT,
    enable_angle_loop=ENABLE_ANGLE_LOOP,
    enable_rate_loop=ENABLE_RATE_LOOP,
    on_compute=None,
    t0=T0,
    t_max=T_MAX,
    dt=DT,
    att_angle_pid=(ATT_ANGLE_PID_KP, ATT_ANGLE_PID_KI, ATT_ANGLE_PID_KD),
    att_rate_pid=(ATT_RATE_PID_KP, ATT_RATE_PID_KI, ATT_RATE_PID_KD),
    rw_pid=(RW_PID_KP, RW_PID_KI, RW_PID_KD),
    body_m=BODY_M,
    body_l=BODY_L,
    # Backward-compatible aliases (single-mode batch scripts)
    setpoint=None,
    setpoint_mode=None,
    att_pid=None,
):
    def _noop(*_args):
        return None

    if on_compute is None:
        on_compute = _noop

    if setpoint is not None:
        if setpoint_mode == "rate":
            rate_setpoint = np.asarray(setpoint, dtype=_F64)
            enable_angle_loop = False
            enable_rate_loop = True
        else:
            angle_setpoint = np.asarray(setpoint, dtype=_F64)
            enable_angle_loop = True
            enable_rate_loop = False

    if att_pid is not None:
        att_angle_pid = att_pid
        att_rate_pid = att_pid

    sim = TotalAttitudeSimulation(
        angle_setpoint=angle_setpoint,
        rate_setpoint=rate_setpoint,
        enable_angle_loop=enable_angle_loop,
        enable_rate_loop=enable_rate_loop,
        t0=t0,
        t_max=t_max,
        dt=dt,
        att_angle_pid=att_angle_pid,
        att_rate_pid=att_rate_pid,
        rw_pid=rw_pid,
        body_m=body_m,
        body_l=body_l,
    )

    history = []
    while True:
        count, batch = sim.step_batch(512)
        if count == 0:
            break
        for i in range(count):
            record = {"t": float(batch["t"][i])}
            for key in batch:
                if key == "t":
                    continue
                record[key] = batch[key][i].copy()
            history.append(record)
            on_compute(record)

    if not history:
        empty = np.empty((0, 3), dtype=_F64)
        return np.empty(0, dtype=_F64), {}, empty

    t_hist = np.array([r["t"] for r in history], dtype=_F64)
    stacked = {
        key: np.vstack([r[key] for r in history]) for key in history[0] if key != "t"
    }
    return t_hist, stacked, sim


def _outer_loop_title(enable_angle_loop, enable_rate_loop):
    if enable_angle_loop and enable_rate_loop:
        return "angle+rate"
    if enable_angle_loop:
        return "angle"
    if enable_rate_loop:
        return "rate"
    return "none"


def plot_simulation_results(
    t_hist,
    data,
    angle_setpoint=ANGLE_SETPOINT,
    rate_setpoint=RATE_SETPOINT,
    enable_angle_loop=ENABLE_ANGLE_LOOP,
    enable_rate_loop=ENABLE_RATE_LOOP,
    body_m=BODY_M,
    body_l=BODY_L,
    axes=None,
):
    """Draw the four-panel tuning plot; returns (fig, axes)."""
    labels = ["roll", "pitch", "yaw"]
    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    else:
        fig = axes[0].figure
        for ax in axes:
            ax.clear()

    att_deg = attitude_deg(data["attitude"])
    for i, label in enumerate(labels):
        axes[0].plot(t_hist, att_deg[:, i], label=label)
    if enable_angle_loop and len(t_hist):
        sp_deg = np.degrees(np.asarray(angle_setpoint, dtype=_F64))
        y_lo, y_hi = _ylim_with_setpoints(att_deg.min(), att_deg.max(), sp_deg)
        axes[0].set_ylim(y_lo, y_hi)
        for i, label in enumerate(labels):
            axes[0].axhline(sp_deg[i], linestyle="--", alpha=0.5, color=f"C{i}")
        sp_text = ", ".join(f"{label}={sp_deg[i]:.2f}°" for i, label in enumerate(labels))
        axes[0].text(
            0.02,
            0.98,
            f"angle setpoint: {sp_text}",
            transform=axes[0].transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    axes[0].set_ylabel("Attitude (deg)")
    axes[0].legend()
    axes[0].grid(True)
    j_body = body_m * body_l**2 / 6
    axes[0].set_title(
        f"Total attitude tuning (outer={_outer_loop_title(enable_angle_loop, enable_rate_loop)}, J≈{j_body:.1f} kg·m²)"
    )

    for i, label in enumerate(labels):
        axes[1].plot(
            t_hist, np.degrees(data["euler_rates"][:, i]), label=f"d{label}/dt"
        )
    if enable_rate_loop and len(t_hist):
        sp_rate_deg = np.degrees(np.asarray(rate_setpoint, dtype=_F64))
        rate_deg = np.degrees(data["euler_rates"])
        y_lo, y_hi = _ylim_with_setpoints(rate_deg.min(), rate_deg.max(), sp_rate_deg)
        axes[1].set_ylim(y_lo, y_hi)
        for i, label in enumerate(labels):
            axes[1].axhline(sp_rate_deg[i], linestyle="--", alpha=0.5, color=f"C{i}")
        sp_text = ", ".join(
            f"d{label}/dt={sp_rate_deg[i]:.2f}°/s" for i, label in enumerate(labels)
        )
        axes[1].text(
            0.02,
            0.98,
            f"rate setpoint: {sp_text}",
            transform=axes[1].transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    axes[1].set_ylabel("Euler rate (deg/s)")
    axes[1].legend()
    axes[1].grid(True)

    for i, label in enumerate(["wx", "wy", "wz"]):
        axes[2].plot(t_hist, data["omega_wheel_sp"][:, i], label=f"sp {label}")
        axes[2].plot(
            t_hist,
            data["omega_bw_b"][:, i],
            linestyle="--",
            alpha=0.6,
            label=f"rw {label}",
        )
    axes[2].set_ylabel("Wheel rate (rad/s)")
    axes[2].legend()
    axes[2].grid(True)

    axes[3].plot(t_hist, data["omega_ib_b"][:, 0], label=r"$\omega_{IB,x}$")
    axes[3].plot(t_hist, data["omega_ib_b"][:, 1], label=r"$\omega_{IB,y}$")
    axes[3].plot(t_hist, data["omega_ib_b"][:, 2], label=r"$\omega_{IB,z}$")
    axes[3].set_ylabel(r"$\omega_{IB}^B$ (rad/s)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend()
    axes[3].grid(True)

    if own_fig:
        fig.tight_layout()
    return fig, axes


# ---- PySide6 live tuning GUI ----

import sys

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class TuningSidebar(QWidget):
    """Parameter controls for live total-attitude tuning."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(320)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        outer_group = QGroupBox("Outer loops")
        outer_form = QFormLayout(outer_group)
        self.enable_angle_loop = QCheckBox("Angle loop (roll/pitch/yaw)")
        self.enable_angle_loop.setChecked(ENABLE_ANGLE_LOOP)
        self.enable_rate_loop = QCheckBox("Rate loop (Euler rates)")
        self.enable_rate_loop.setChecked(ENABLE_RATE_LOOP)
        outer_form.addRow(self.enable_angle_loop)
        outer_form.addRow(self.enable_rate_loop)
        layout.addWidget(outer_group)

        angle_sp_group = QGroupBox("Angle setpoints")
        angle_sp_form = QFormLayout(angle_sp_group)
        self.sp_roll = self._angle_field(np.degrees(ANGLE_SETPOINT[0]))
        self.sp_pitch = self._angle_field(np.degrees(ANGLE_SETPOINT[1]))
        self.sp_yaw = self._angle_field(np.degrees(ANGLE_SETPOINT[2]))
        angle_sp_form.addRow("Roll (deg)", self.sp_roll)
        angle_sp_form.addRow("Pitch (deg)", self.sp_pitch)
        angle_sp_form.addRow("Yaw (deg)", self.sp_yaw)
        layout.addWidget(angle_sp_group)

        rate_sp_group = QGroupBox("Rate setpoints")
        rate_sp_form = QFormLayout(rate_sp_group)
        self.sp_rate_roll = self._rate_field(np.degrees(RATE_SETPOINT[0]))
        self.sp_rate_pitch = self._rate_field(np.degrees(RATE_SETPOINT[1]))
        self.sp_rate_yaw = self._rate_field(np.degrees(RATE_SETPOINT[2]))
        rate_sp_form.addRow("Roll rate (deg/s)", self.sp_rate_roll)
        rate_sp_form.addRow("Pitch rate (deg/s)", self.sp_rate_pitch)
        rate_sp_form.addRow("Yaw rate (deg/s)", self.sp_rate_yaw)
        layout.addWidget(rate_sp_group)

        att_angle_group = QGroupBox("Outer PID — angle")
        att_angle_form = QFormLayout(att_angle_group)
        self.att_angle_kp = self._pid_field(ATT_ANGLE_PID_KP, 0.0, 50.0, 0.1)
        self.att_angle_ki = self._pid_field(ATT_ANGLE_PID_KI, 0.0, 10.0, 0.01)
        self.att_angle_kd = self._pid_field(ATT_ANGLE_PID_KD, 0.0, 10.0, 0.01)
        att_angle_form.addRow("Kp", self.att_angle_kp)
        att_angle_form.addRow("Ki", self.att_angle_ki)
        att_angle_form.addRow("Kd", self.att_angle_kd)
        layout.addWidget(att_angle_group)

        att_rate_group = QGroupBox("Outer PID — rate")
        att_rate_form = QFormLayout(att_rate_group)
        self.att_rate_kp = self._pid_field(ATT_RATE_PID_KP, 0.0, 50.0, 0.1)
        self.att_rate_ki = self._pid_field(ATT_RATE_PID_KI, 0.0, 10.0, 0.01)
        self.att_rate_kd = self._pid_field(ATT_RATE_PID_KD, 0.0, 10.0, 0.01)
        att_rate_form.addRow("Kp", self.att_rate_kp)
        att_rate_form.addRow("Ki", self.att_rate_ki)
        att_rate_form.addRow("Kd", self.att_rate_kd)
        layout.addWidget(att_rate_group)

        rw_group = QGroupBox("Inner reaction-wheel PID")
        rw_form = QFormLayout(rw_group)
        self.rw_kp = self._pid_field(RW_PID_KP, 0.0, 0.1, 0.001)
        self.rw_ki = self._pid_field(RW_PID_KI, 0.0, 0.1, 0.001)
        self.rw_kd = self._pid_field(RW_PID_KD, 0.0, 0.1, 0.001)
        rw_form.addRow("Kp", self.rw_kp)
        rw_form.addRow("Ki", self.rw_ki)
        rw_form.addRow("Kd", self.rw_kd)
        layout.addWidget(rw_group)

        body_group = QGroupBox("Body")
        body_form = QFormLayout(body_group)
        self.body_m = self._pid_field(BODY_M, 1.0, 10000.0, 10.0)
        self.body_l = self._pid_field(BODY_L, 0.1, 100.0, 0.1)
        body_form.addRow("Mass (kg)", self.body_m)
        body_form.addRow("Length (m)", self.body_l)
        layout.addWidget(body_group)

        time_group = QGroupBox("Simulation time")
        time_form = QFormLayout(time_group)
        self.t0_field = self._pid_field(T0, 0.0, 120.0, 1.0)
        self.t_max_field = self._pid_field(T_MAX, 1.0, 300.0, 5.0)
        self.dt_field = self._pid_field(DT, 1e-4, 0.01, 1e-4, decimals=4)
        time_form.addRow("t0 (s)", self.t0_field)
        time_form.addRow("t_max (s)", self.t_max_field)
        time_form.addRow("dt (s)", self.dt_field)
        layout.addWidget(time_group)

        layout.addStretch()
        scroll.setWidget(panel)
        outer.addWidget(scroll)

        self._angle_setpoint_fields = (self.sp_roll, self.sp_pitch, self.sp_yaw)
        self._rate_setpoint_fields = (
            self.sp_rate_roll,
            self.sp_rate_pitch,
            self.sp_rate_yaw,
        )
        self._all_fields = (
            self.sp_yaw,
            self.sp_pitch,
            self.sp_roll,
            self.sp_rate_yaw,
            self.sp_rate_pitch,
            self.sp_rate_roll,
            self.att_angle_kp,
            self.att_angle_ki,
            self.att_angle_kd,
            self.att_rate_kp,
            self.att_rate_ki,
            self.att_rate_kd,
            self.rw_kp,
            self.rw_ki,
            self.rw_kd,
            self.body_m,
            self.body_l,
            self.t0_field,
            self.t_max_field,
            self.dt_field,
        )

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
    def _rate_field(value):
        field = QDoubleSpinBox()
        field.setRange(-360.0, 360.0)
        field.setDecimals(2)
        field.setSingleStep(1.0)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    @staticmethod
    def _pid_field(value, lo, hi, step, decimals=4):
        field = QDoubleSpinBox()
        field.setRange(lo, hi)
        field.setDecimals(decimals)
        field.setSingleStep(step)
        field.setMinimumWidth(95)
        field.setValue(value)
        return field

    def read_angle_setpoint(self):
        values = np.array([f.value() for f in self._angle_setpoint_fields], dtype=_F64)
        return np.radians(values)

    def read_rate_setpoint(self):
        values = np.array([f.value() for f in self._rate_setpoint_fields], dtype=_F64)
        return np.radians(values)

    def read_params(self):
        return {
            "angle_setpoint": self.read_angle_setpoint(),
            "rate_setpoint": self.read_rate_setpoint(),
            "enable_angle_loop": self.enable_angle_loop.isChecked(),
            "enable_rate_loop": self.enable_rate_loop.isChecked(),
            "att_angle_pid": (
                self.att_angle_kp.value(),
                self.att_angle_ki.value(),
                self.att_angle_kd.value(),
            ),
            "att_rate_pid": (
                self.att_rate_kp.value(),
                self.att_rate_ki.value(),
                self.att_rate_kd.value(),
            ),
            "rw_pid": (self.rw_kp.value(), self.rw_ki.value(), self.rw_kd.value()),
            "body_m": self.body_m.value(),
            "body_l": self.body_l.value(),
            "t0": self.t0_field.value(),
            "t_max": self.t_max_field.value(),
            "dt": self.dt_field.value(),
        }

    def connect_changes(self, callback):
        self.enable_angle_loop.toggled.connect(callback)
        self.enable_rate_loop.toggled.connect(callback)
        for field in self._all_fields:
            field.valueChanged.connect(callback)


class TuningPlotPanel(QWidget):
    """Embedded four-panel matplotlib plot with incremental updates."""

    _ATT_LABELS = ("roll", "pitch", "yaw")
    _WHEEL_LABELS = ("wx", "wy", "wz")

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self._figure = Figure(figsize=(9, 11), layout="tight")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._axes = self._figure.subplots(4, 1, sharex=True)
        layout.addWidget(self._canvas)

        self._t_hist = np.empty(0, dtype=_F64)
        self._data = {}
        self._plot_config = None
        self._line_artists = {}
        self._plot_tick = 0
        self.reset_plot(self._default_plot_config())

    @staticmethod
    def _default_plot_config():
        return {
            "angle_setpoint": ANGLE_SETPOINT,
            "rate_setpoint": RATE_SETPOINT,
            "enable_angle_loop": ENABLE_ANGLE_LOOP,
            "enable_rate_loop": ENABLE_RATE_LOOP,
            "body_m": BODY_M,
            "body_l": BODY_L,
        }

    def reset_plot(self, plot_config):
        self._plot_config = dict(plot_config)
        self._t_hist = np.empty(0, dtype=_F64)
        self._data = {}
        self._plot_tick = 0
        for ax in self._axes:
            ax.clear()
        self._line_artists = {}
        self._setup_axes()
        self._canvas.draw_idle()

    def _setup_axes(self):
        cfg = self._plot_config
        labels = self._ATT_LABELS
        j_body = cfg["body_m"] * cfg["body_l"] ** 2 / 6
        outer = _outer_loop_title(cfg["enable_angle_loop"], cfg["enable_rate_loop"])

        for i, label in enumerate(labels):
            line, = self._axes[0].plot([], [], label=label)
            self._line_artists[f"att_{i}"] = line
        if cfg["enable_angle_loop"]:
            sp_deg = np.degrees(np.asarray(cfg["angle_setpoint"], dtype=_F64))
            sp_text = ", ".join(f"{label}={sp_deg[i]:.2f}°" for i, label in enumerate(labels))
            for i in range(3):
                self._axes[0].axhline(sp_deg[i], linestyle="--", alpha=0.5, color=f"C{i}")
            self._axes[0].text(
                0.02,
                0.98,
                f"angle setpoint: {sp_text}",
                transform=self._axes[0].transAxes,
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )
        self._axes[0].set_ylabel("Attitude (deg)")
        self._axes[0].set_title(
            f"Total attitude tuning (outer={outer}, J≈{j_body:.1f} kg·m²)"
        )
        self._axes[0].legend()
        self._axes[0].grid(True)

        for i, label in enumerate(labels):
            line, = self._axes[1].plot([], [], label=f"d{label}/dt")
            self._line_artists[f"rate_{i}"] = line
        if cfg["enable_rate_loop"]:
            sp_rate_deg = np.degrees(np.asarray(cfg["rate_setpoint"], dtype=_F64))
            sp_text = ", ".join(
                f"d{label}/dt={sp_rate_deg[i]:.2f}°/s" for i, label in enumerate(labels)
            )
            for i in range(3):
                self._axes[1].axhline(
                    sp_rate_deg[i], linestyle="--", alpha=0.5, color=f"C{i}"
                )
            self._axes[1].text(
                0.02,
                0.98,
                f"rate setpoint: {sp_text}",
                transform=self._axes[1].transAxes,
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )
        self._axes[1].set_ylabel("Euler rate (deg/s)")
        self._axes[1].legend()
        self._axes[1].grid(True)

        for i, label in enumerate(self._WHEEL_LABELS):
            sp_line, = self._axes[2].plot([], [], label=f"sp {label}")
            rw_line, = self._axes[2].plot([], [], linestyle="--", alpha=0.6, label=f"rw {label}")
            self._line_artists[f"wheel_sp_{i}"] = sp_line
            self._line_artists[f"wheel_rw_{i}"] = rw_line
        self._axes[2].set_ylabel("Wheel rate (rad/s)")
        self._axes[2].legend()
        self._axes[2].grid(True)

        omega_labels = (
            r"$\omega_{IB,x}$",
            r"$\omega_{IB,y}$",
            r"$\omega_{IB,z}$",
        )
        for i, label in enumerate(omega_labels):
            line, = self._axes[3].plot([], [], label=label)
            self._line_artists[f"omega_{i}"] = line
        self._axes[3].set_ylabel(r"$\omega_{IB}^B$ (rad/s)")
        self._axes[3].set_xlabel("Time (s)")
        self._axes[3].legend()
        self._axes[3].grid(True)

    def _decimate_indices(self, n_points: int):
        if n_points <= MAX_PLOT_POINTS:
            stride = PLOT_DECIMATE
        else:
            stride = max(PLOT_DECIMATE, int(np.ceil(n_points / MAX_PLOT_POINTS)))
        return slice(None, None, stride)

    def append_arrays(self, arrays: dict):
        """Append a batch of simulation arrays and refresh line artists."""
        if not arrays or len(arrays.get("t", ())) == 0:
            return

        t_chunk = np.asarray(arrays["t"], dtype=_F64)
        self._t_hist = np.concatenate([self._t_hist, t_chunk])

        for key, chunk in arrays.items():
            if key == "t":
                continue
            chunk = np.asarray(chunk, dtype=_F64)
            if key not in self._data:
                self._data[key] = chunk
            else:
                self._data[key] = np.vstack([self._data[key], chunk])

        self._plot_tick += 1
        if self._plot_tick % PLOT_REDRAW_EVERY != 0:
            return

        sl = self._decimate_indices(len(self._t_hist))
        t_plot = self._t_hist[sl]
        att_deg = attitude_deg(self._data["attitude"][sl])
        euler_rate_deg = np.degrees(self._data["euler_rates"][sl])

        for i in range(3):
            self._line_artists[f"att_{i}"].set_data(t_plot, att_deg[:, i])
            self._line_artists[f"rate_{i}"].set_data(t_plot, euler_rate_deg[:, i])
            self._line_artists[f"wheel_sp_{i}"].set_data(
                t_plot, self._data["omega_wheel_sp"][sl, i]
            )
            self._line_artists[f"wheel_rw_{i}"].set_data(
                t_plot, self._data["omega_bw_b"][sl, i]
            )
            self._line_artists[f"omega_{i}"].set_data(
                t_plot, self._data["omega_ib_b"][sl, i]
            )

        cfg = self._plot_config
        for ax in self._axes:
            ax.relim()
            ax.autoscale_view()
        if cfg["enable_angle_loop"] and len(att_deg):
            sp_deg = np.degrees(np.asarray(cfg["angle_setpoint"], dtype=_F64))
            y_lo, y_hi = _ylim_with_setpoints(att_deg.min(), att_deg.max(), sp_deg)
            self._axes[0].set_ylim(y_lo, y_hi)
        if cfg["enable_rate_loop"] and len(euler_rate_deg):
            sp_rate_deg = np.degrees(np.asarray(cfg["rate_setpoint"], dtype=_F64))
            y_lo, y_hi = _ylim_with_setpoints(
                euler_rate_deg.min(), euler_rate_deg.max(), sp_rate_deg
            )
            self._axes[1].set_ylim(y_lo, y_hi)
        self._canvas.draw_idle()

    def append_records(self, records):
        if not records:
            return
        arrays = {"t": np.array([r["t"] for r in records], dtype=_F64)}
        for key in records[0]:
            if key == "t":
                continue
            arrays[key] = np.vstack([r[key] for r in records])
        self.append_arrays(arrays)

    def update_plot(self, t_hist, data, plot_config):
        """Full redraw (batch mode / static fallback)."""
        self.reset_plot(plot_config)
        if len(t_hist) == 0:
            return
        records = [
            {"t": float(t), **{key: data[key][i] for key in data}}
            for i, t in enumerate(t_hist)
        ]
        self.append_records(records)


class TuningMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Total Attitude Tuning")

        central = QWidget()
        self.setCentralWidget(central)
        hlayout = QHBoxLayout(central)
        hlayout.setContentsMargins(0, 0, 0, 0)

        self.sidebar = TuningSidebar()
        hlayout.addWidget(self.sidebar)

        self.plot_panel = TuningPlotPanel()
        hlayout.addWidget(self.plot_panel, stretch=1)

        self._sim = None
        self._sim_running = False
        self._status_j_body = 0.0
        self._status_dt = DT

        self._debounce_timer = QtCore.QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(DEBOUNCE_MS)
        self._debounce_timer.timeout.connect(self._restart_streaming_sim)

        self._sim_timer = QtCore.QTimer(self)
        self._sim_timer.setInterval(SIM_TICK_MS)
        self._sim_timer.timeout.connect(self._sim_tick)

        self.sidebar.connect_changes(self._schedule_rerun)
        self._restart_streaming_sim()

    def _plot_config_from_params(self, params):
        return {
            "angle_setpoint": params["angle_setpoint"],
            "rate_setpoint": params["rate_setpoint"],
            "enable_angle_loop": params["enable_angle_loop"],
            "enable_rate_loop": params["enable_rate_loop"],
            "body_m": params["body_m"],
            "body_l": params["body_l"],
        }

    def _schedule_rerun(self, *_args):
        self.sidebar.status_label.setText("Updating…")
        self._sim_timer.stop()
        self._debounce_timer.start()

    def _restart_streaming_sim(self):
        self._sim_timer.stop()
        params = self.sidebar.read_params()

        if not params["enable_angle_loop"] and not params["enable_rate_loop"]:
            self.sidebar.status_label.setText(
                "Enable at least one outer loop (angle or rate)."
            )
            self.plot_panel.reset_plot(self._plot_config_from_params(params))
            self._sim = None
            self._sim_running = False
            return

        try:
            self._sim = TotalAttitudeSimulation(**params)
        except Exception as exc:
            self.sidebar.status_label.setText(f"Simulation error:\n{exc}")
            self._sim = None
            self._sim_running = False
            return

        self._status_j_body = params["body_m"] * params["body_l"] ** 2 / 6
        self._status_dt = params["dt"]
        self.plot_panel.reset_plot(self._plot_config_from_params(params))
        self._sim_running = True
        self._sim_timer.start()

    def _sim_tick(self):
        if self._sim is None or not self._sim_running:
            return

        try:
            count, batch = self._sim.step_batch(STEPS_PER_TICK)
        except Exception as exc:
            self._sim_timer.stop()
            self._sim_running = False
            self.sidebar.status_label.setText(f"Simulation error:\n{exc}")
            return
        if count == 0:
            self._sim_timer.stop()
            self._sim_running = False
            self.sidebar.status_label.setText(
                f"Done — {self._sim.idx} steps, t_end={float(self._sim.t):.1f} s\n"
                f"J≈{self._status_j_body:.1f} kg·m², dt={self._status_dt:.4f} s"
            )
            return

        self.plot_panel.append_arrays(batch)
        self.sidebar.status_label.setText(
            f"Running… t={float(batch['t'][-1]):.2f} s ({self._sim.idx} steps)\n"
            f"J≈{self._status_j_body:.1f} kg·m², dt={self._status_dt:.4f} s"
        )


def main_gui():
    qt_app = QApplication(sys.argv)
    window = TuningMainWindow()
    window.resize(1250, 900)
    window.show()
    sys.exit(qt_app.exec())


# %%
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Total attitude cascade tuning")
    parser.add_argument(
        "--matplotlib",
        action="store_true",
        help="Static matplotlib plots instead of the PySide6 GUI",
    )
    args = parser.parse_args()

    if args.matplotlib:
        t_hist, data, _sim = run_simulation()
        plot_simulation_results(t_hist, data)
        plt.show()
    else:
        try:
            main_gui()
        except Exception:
            import traceback

            traceback.print_exc()
            sys.exit(1)

# %%
