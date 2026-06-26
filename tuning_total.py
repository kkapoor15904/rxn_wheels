# %%
"""Simplified whole-attitude control tuning (inertial + body frames only).

Outer PID: yaw/pitch/roll or their rates -> wheel-rate setpoints (wx, wy, wz).
Inner PID: same gains as tuning.py -> reaction-wheel PWM -> body torque.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from core import (
    BodyInertialRotationState,
    ReactionWheelStates,
    omega_OB_B_from_euler_attitude_mat,
)
from utils import PIDController, rk4_step, smooth

_F64 = np.float64

# ---- Body parameters (simplified tuner; not the 1000 kg / 10 m orbit sim) ----
BODY_M = 100.0  # kg
BODY_L = 2.0  # m characteristic length -> J = m*l^2/6 ≈ 67 kg·m²

# ---- Outer attitude PID (user-tunable) ----
ATT_PID_KP = 5.0
ATT_PID_KI = 0.0
ATT_PID_KD = 0.0

# ---- Inner reaction-wheel PID (same as tuning.py / attitude_visuals) ----
RW_PID_KP = 0.005
RW_PID_KI = 0.01
RW_PID_KD = 0.0

# ---- Simulation defaults ----
DT = 1e-3
T_MAX = 40.0
T0 = 10.0

# Setpoint mode: "angle" for [yaw, pitch, roll] rad, "rate" for Euler rates rad/s
SETPOINT_MODE = "angle"
SETPOINT = np.array([0.5, 0.0, 0.0], dtype=_F64)


def attitude_from_r_ib(r_ib: np.ndarray) -> np.ndarray:
    """ZYX Euler [yaw, pitch, roll] from inertial->body rotation (O == I)."""
    return Rotation.from_matrix(np.asarray(r_ib, dtype=_F64)).as_euler("ZYX")


def euler_rates_from_omega_ib_b(
    attitude: np.ndarray, omega_ib_b: np.ndarray
) -> np.ndarray:
    """NED-style Euler rates when the reference frame is inertial (omega_IO_B = 0)."""
    e_mat = omega_OB_B_from_euler_attitude_mat(attitude)
    return np.linalg.solve(e_mat, np.asarray(omega_ib_b, dtype=_F64))


def wrap_angle_error(error: np.ndarray) -> np.ndarray:
    return (error + np.pi) % (2 * np.pi) - np.pi


class TotalAttitudeSimulation:
    """Closed-loop attitude + reaction-wheel simulation without orbital motion."""

    def __init__(
        self,
        setpoint,
        setpoint_mode="angle",
        t0=T0,
        t_max=T_MAX,
        dt=DT,
        att_pid=(ATT_PID_KP, ATT_PID_KI, ATT_PID_KD),
        rw_pid=(RW_PID_KP, RW_PID_KI, RW_PID_KD),
        body_m=BODY_M,
        body_l=BODY_L,
    ):
        self.setpoint = np.asarray(setpoint, dtype=_F64)
        self.setpoint_mode = setpoint_mode
        self.t0 = float(t0)
        self.t_max = t_max
        self.dt = dt

        self.body_rot_state = BodyInertialRotationState(m=body_m, l=body_l)
        self.rw_model = ReactionWheelStates()
        self.u_max = float(self.rw_model.U_max)
        self.i_max = float(self.rw_model.i_max)

        self.att_pid_params = att_pid
        self.rw_pid_params = rw_pid
        self.reset()

    def reset(self):
        self.idx = 0
        self.t = 0.0
        self.body_rot_state.reset()
        self.rw_model.reset()
        self.r_ib = np.eye(3, dtype=_F64)
        self.ext_torque = np.zeros(3, dtype=_F64)
        self._prev_rw_state = self.rw_model.flat_state().copy()

        self.att_controllers = [
            PIDController(
                Kp=self.att_pid_params[0],
                Ki=self.att_pid_params[1],
                Kd=self.att_pid_params[2],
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

    def _blend_setpoint(self, t: float) -> np.ndarray:
        if t < self.t0:
            return np.zeros(3, dtype=_F64)
        return smooth(np.zeros(3, dtype=_F64), self.setpoint, 2.0, t - self.t0)

    def _outer_wheel_rate_setpoint(
        self, t: float, attitude: np.ndarray, omega_ib_b: np.ndarray
    ) -> np.ndarray:
        target = self._blend_setpoint(t)
        if self.setpoint_mode == "angle":
            error = wrap_angle_error(target - attitude)
        elif self.setpoint_mode == "rate":
            euler_dot = euler_rates_from_omega_ib_b(attitude, omega_ib_b)
            error = target - euler_dot
        else:
            raise ValueError(f"Unknown setpoint_mode: {self.setpoint_mode!r}")

        for controller, err in zip(self.att_controllers, error):
            controller.step(float(err))

        return np.array([c.output for c in self.att_controllers], dtype=_F64)

    def _integrate_rw(self, pwm_voltage: np.ndarray):
        flat = self.rw_model.flat_state()

        def rw_deriv(x, _t):
            self.rw_model.set_flat_state(x)
            return self.rw_model.derivative(0.0, pwm_voltage).reshape(6)

        flat += rk4_step(rw_deriv, flat, t=0.0, dt=self.dt)
        flat[3:] = np.clip(flat[3:], -self.i_max, self.i_max)
        self.rw_model.set_flat_state(flat)

    def _advance_attitude(self, omega_ib_b: np.ndarray):
        rotvec = omega_ib_b * self.dt
        if np.linalg.norm(rotvec) > 0.0:
            delta = Rotation.from_rotvec(rotvec).as_matrix()
            self.r_ib = delta @ self.r_ib

    def step(self):
        if self.t_max is not None and self.t > self.t_max + self.t0:
            return None

        t = self.idx * self.dt
        self.t = t
        omega_ib_b_prev = self.body_rot_state.space.copy()
        attitude = attitude_from_r_ib(self.r_ib)

        omega_ib_b_dot = self.body_rot_state.derivative(0.0, self.ext_torque)
        self.body_rot_state.space += rk4_step(
            lambda x, _t: self.body_rot_state.derivative(0.0, self.ext_torque),
            self.body_rot_state.space,
            t=0.0,
            dt=self.dt,
        )
        omega_ib_b = self.body_rot_state.space.copy()
        self._advance_attitude(omega_ib_b)

        omega_bw_b = self.rw_model.space[0].copy()
        if t < self.t0:
            omega_wheel_sp = np.zeros(3, dtype=_F64)
            pwm_voltage = np.zeros(3, dtype=_F64)
            self._integrate_rw(pwm_voltage)
            rw_deriv = self.rw_model.derivative(0.0, pwm_voltage).reshape(6)
        else:
            omega_wheel_sp = self._outer_wheel_rate_setpoint(
                t, attitude, omega_ib_b_prev
            )
            rw_error = omega_wheel_sp - omega_bw_b

            for controller, err in zip(self.rw_controllers, rw_error):
                controller.step(float(err))
                controller.output = max(min(controller.output, 1.0), 0.0)

            duty = np.array([c.output for c in self.rw_controllers], dtype=_F64)
            pwm_voltage = duty * self.u_max
            self._integrate_rw(pwm_voltage)
            rw_deriv = self.rw_model.derivative(0.0, pwm_voltage).reshape(6)

        omega_bw_b_dot = rw_deriv[:3]
        self.ext_torque = self.rw_model.torque_on_body(
            omega_bw_b_dot, omega_ib_b_prev, omega_ib_b_dot
        )

        attitude = attitude_from_r_ib(self.r_ib)
        record = {
            "t": t,
            "attitude": attitude.copy(),
            "euler_rates": euler_rates_from_omega_ib_b(attitude, omega_ib_b),
            "omega_ib_b": omega_ib_b.copy(),
            "omega_wheel_sp": omega_wheel_sp.copy(),
            "omega_bw_b": self.rw_model.space[0].copy(),
            "pwm_voltage": pwm_voltage.copy(),
            "ext_torque": self.ext_torque.copy(),
        }

        self._prev_rw_state = self.rw_model.flat_state().copy()
        self.idx += 1
        return record


def run_simulation(
    setpoint,
    setpoint_mode=SETPOINT_MODE,
    on_compute=None,
    t0=T0,
    t_max=T_MAX,
    dt=DT,
    att_pid=(ATT_PID_KP, ATT_PID_KI, ATT_PID_KD),
    rw_pid=(RW_PID_KP, RW_PID_KI, RW_PID_KD),
):
    def _noop(*_args):
        return None

    if on_compute is None:
        on_compute = _noop

    sim = TotalAttitudeSimulation(
        setpoint,
        setpoint_mode=setpoint_mode,
        t0=t0,
        t_max=t_max,
        dt=dt,
        att_pid=att_pid,
        rw_pid=rw_pid,
    )

    history = []
    while True:
        record = sim.step()
        if record is None:
            break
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


# %%
if __name__ == "__main__":
    t_hist, data, _sim = run_simulation(SETPOINT, setpoint_mode=SETPOINT_MODE)

    fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)

    labels = ["yaw", "pitch", "roll"]
    att_deg = np.degrees(data["attitude"])
    for i, label in enumerate(labels):
        axes[0].plot(t_hist, att_deg[:, i], label=label)
    if SETPOINT_MODE == "angle":
        sp_deg = np.degrees(SETPOINT)
        att_span = max(float(np.ptp(att_deg)), 1e-3)
        y_lo = float(att_deg.min()) - 0.1 * att_span - 0.05
        y_hi = float(att_deg.max()) + 0.1 * att_span + 0.05
        axes[0].set_ylim(y_lo, y_hi)
        for i, label in enumerate(labels):
            if y_lo <= sp_deg[i] <= y_hi:
                axes[0].axhline(sp_deg[i], linestyle="--", alpha=0.5, color=f"C{i}")
        sp_text = ", ".join(f"{label}={sp_deg[i]:.2f}°" for i, label in enumerate(labels))
        axes[0].text(
            0.02,
            0.98,
            f"setpoint: {sp_text}",
            transform=axes[0].transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    axes[0].set_ylabel("Attitude (deg)")
    axes[0].legend()
    axes[0].grid(True)
    j_body = BODY_M * BODY_L**2 / 6
    axes[0].set_title(
        f"Total attitude tuning (mode={SETPOINT_MODE}, J≈{j_body:.1f} kg·m²)"
    )

    for i, label in enumerate(labels):
        axes[1].plot(
            t_hist, np.degrees(data["euler_rates"][:, i]), label=f"d{label}/dt"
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

    plt.tight_layout()
    plt.show()

# %%
