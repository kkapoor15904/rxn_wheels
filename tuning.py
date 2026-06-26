# %%
import matplotlib.pyplot as plt
import numpy as np

from utils import PIDController, rk4_step, rot, smooth

m = 100  # kg
i0 = 0.0  # A
P_max = 1000  # W
U_max = 50  # V
i_max = P_max / U_max
L = 2.0 * 1e-3  # H
R = 0.01  # Ohm
Kt = 0.64
Ke = Kt
b = 0.2
T = 0.1  # m
rho = 7850  # kg/m3
r = np.sqrt(m / (rho * np.pi * T))  # m
J_rot = 0.5 * m * r**2


rw_angular_vel0 = np.array([0.0, 0.0, 0.0])
rw_state_space = np.hstack([rw_angular_vel0, np.ones(3) * i0])


def rw_state_derivative(state: np.ndarray, voltage: np.ndarray):
    ang_speeds = state[:3]
    i = state[3:]

    ang_acs = (Kt * i - b * ang_speeds) / J_rot
    i_dot = (voltage - Ke * ang_speeds - i * R) / L

    return np.hstack([ang_acs, i_dot])


# %%
# PID Tuning
class ReactionWheelSimulation:
    def __init__(self, setpoint, t0=0.0, t_max=None, dt=1e-3):
        self.setpoint = np.asarray(setpoint, dtype=float)
        self.t0 = t0
        self.t_max = t_max
        self.dt = dt
        self.reset()

    def reset(self):
        self.idx = 0
        self.rw_state_space_live = rw_state_space.copy()
        self._prev_state = self.rw_state_space_live.copy()
        controller_params = 0.005, 0.01, 0, self.dt
        self.controllers = [PIDController(*controller_params) for _ in range(3)]

    def step(self):
        if self.t_max is not None and self.idx * self.dt > self.t_max + self.t0:
            return None

        t = self.idx * self.dt

        if t < self.t0:
            pwm_voltage = np.zeros(3)
            state_derivative = rw_state_derivative(
                self.rw_state_space_live, pwm_voltage
            )
            controller_output = pwm_voltage.copy()
        else:
            error = (
                smooth(0.0, self.setpoint, 2.0, t - self.t0)
                - self.rw_state_space_live[:3]
            )

            for controller, err in zip(self.controllers, error):
                controller.step(err)
                controller.output = max(min(controller.output, 1), 0)

            duty_cycle_controller_output = np.array(
                [controller.output for controller in self.controllers]
            )

            pwm_voltage = duty_cycle_controller_output * U_max
            controller_output = pwm_voltage.copy()
            state_derivative = rw_state_derivative(
                self.rw_state_space_live, pwm_voltage
            )

            self.rw_state_space_live += rk4_step(
                lambda x: rw_state_derivative(x, pwm_voltage),
                self.rw_state_space_live,
                t=0,
                dt=self.dt,
            )
            self.rw_state_space_live[3:] = np.clip(
                self.rw_state_space_live[3:], -i_max, i_max
            )

            if self.idx > 0:
                current_derivatives = (
                    self.rw_state_space_live[3:] - self._prev_state[3:]
                ) / self.dt
                state_derivative = np.hstack(
                    [state_derivative[:3], current_derivatives]
                )

        self._prev_state = self.rw_state_space_live.copy()
        state = self.rw_state_space_live.copy()
        self.idx += 1
        return t, state, state_derivative.copy(), controller_output.copy()


def run_simulation(setpoint, on_compute=None, t0=0.0, t_max=20.0, dt=1e-3):
    def _noop(*_args):
        return None

    if on_compute is None:
        on_compute = _noop

    sim = ReactionWheelSimulation(setpoint, t0=t0, t_max=t_max, dt=dt)
    state_hist = []
    state_derivative_hist = []
    controller_outputs = []

    while True:
        result = sim.step()
        if result is None:
            break

        t, state, state_derivative, controller_output = result
        state_hist.append(state)
        state_derivative_hist.append(state_derivative)
        controller_outputs.append(controller_output)
        on_compute(t, state, state_derivative, controller_output)

    idx = sim.idx
    return (
        np.arange(0, idx * dt, dt),
        np.vstack(state_hist),
        np.vstack(state_derivative_hist),
        np.vstack(controller_outputs),
    )


# %%
setpoint = np.array([0.1, 0.2, 0.3])
(
    timestamps,
    state_hist,
    state_derivative_hist,
    controller_outputs,
) = run_simulation(setpoint)

# %%

# Group all angular speeds and accelerations for x, y, z axes
ang_speeds = state_hist[:, :3]  # shape: (N, 3)
ang_accs = state_derivative_hist[:, :3]  # shape: (N, 3)
currents = state_hist[:, 3:]  # shape: (N, 3)
d_currents = state_derivative_hist[:, 3:]  # shape: (N, 3)

# Plot all angular speed components and their accelerations
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

ax1.plot(timestamps, ang_speeds[:, 0], label=r"$\omega_x$")
ax1.plot(timestamps, ang_speeds[:, 1], label=r"$\omega_y$")
ax1.plot(timestamps, ang_speeds[:, 2], label=r"$\omega_z$")
for i, s in enumerate(["x", "y", "z"]):
    ax1.hlines(
        y=setpoint[i],
        xmin=timestamps[0],
        xmax=timestamps[-1],
        linestyles="dashed",
        colors=["tab:blue", "tab:orange", "tab:green"][i],
        label=f"Setpoint {s}",
    )

ax1.grid(True)
ax1.set_ylabel(r"$\omega$ (rad/s)")
ax1.legend()
ax1.set_title("Angular Speeds (All Components)")

ax2.plot(timestamps, ang_accs[:, 0], label=r"$\dot{\omega}_x$")
ax2.plot(timestamps, ang_accs[:, 1], label=r"$\dot{\omega}_y$")
ax2.plot(timestamps, ang_accs[:, 2], label=r"$\dot{\omega}_z$")
ax2.grid(True)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel(r"$\dot{\omega}$ (rad/s$^2$)")
ax2.legend()
ax2.set_title("Angular Accelerations (All Components)")

plt.tight_layout()

# Plot all currents and current derivatives for x, y, z
fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

ax3.plot(timestamps, currents[:, 0], label=r"$i_x$")
ax3.plot(timestamps, currents[:, 1], label=r"$i_y$")
ax3.plot(timestamps, currents[:, 2], label=r"$i_z$")
ax3.grid(True)
ax3.set_ylabel("Current (A)")
ax3.set_title("Motor Currents")
ax3.legend()

ax4.plot(timestamps, d_currents[:, 0], label=r"$\dot{i}_x$")
ax4.plot(timestamps, d_currents[:, 1], label=r"$\dot{i}_y$")
ax4.plot(timestamps, d_currents[:, 2], label=r"$\dot{i}_z$")
ax4.grid(True)
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("di/dt (A/s)")
ax4.set_title("Motor Current Derivatives")
ax4.legend()

plt.tight_layout()

# Plot controller outputs for x, y, z
fig3, ax5 = plt.subplots(figsize=(8, 4))

ax5.plot(timestamps, controller_outputs[:, 0], label="Controller Output X")
ax5.plot(timestamps, controller_outputs[:, 1], label="Controller Output Y")
ax5.plot(timestamps, controller_outputs[:, 2], label="Controller Output Z")
ax5.grid(True)
ax5.set_xlabel("Time (s)")
ax5.set_ylabel("Controller Output (V)")
ax5.legend()
ax5.set_title("Controller Output (All Channels)")

plt.tight_layout()


# %%
class OrbitSimulation:
    def __init__(self, RAAN, AOP, INC, h_max, h_min) -> None:
        self.R_E = 0.0
        self.MU = 0.0

        r_a = self.R_E + h_max
        r_p = self.R_E + h_min
        a = (r_a + r_p) / 2
        e = (r_a - r_p) / (2 * a)
        b = a * np.sqrt(1 - e**2)
        c = a * e

        self.orbit_parameters = {
            "RAAN": RAAN,
            "AOP": AOP,
            "INC": INC,
            "r_a": r_a,
            "r_p": r_p,
            "a": a,
            "e": e,
            "b": b,
            "c": c,
        }

    def orient_orbit(self):
        """Returns the rotation matrix responsible for orienting orbit coordinates in the ECI frame (I).

        Returns:
            `np.ndarray`: Rotation matrix
        """
        RAAN, AOP, INC = (
            self.orbit_parameters["RAAN"],
            self.orbit_parameters["AOP"],
            self.orbit_parameters["INC"],
        )

        return rot(RAAN, [0, 0, 1]) @ rot(AOP, [1, 0, 0]) @ rot(INC, [0, 0, 1])

    def positional_state_derivative(self, state: np.ndarray):
        """Computes the state derivative for calculating the position of the NED frame (O) with respect to the ECI frame (I).

        Args:
            state (`np.ndarray`): `[radius (r), radial velocity (v_r), true anomaly (nu), true anomaly rate (v_nu)]`

        Returns:
            `np.ndarray`: `[radial velocity (v_r), radial acc. (a_r), true anomaly rate (v_nu), true anomaly acc. (a_nu)]`
        """
        r, v_r, _nu, v_nu = tuple(state)
        r = max(float(r), 1.0)

        a_r = r * v_nu**2 - self.MU / r**2
        a_nu = -2 * v_r * v_nu / r

        return np.array([v_r, a_r, v_nu, a_nu])

    def r_IO_I(self, radius: float, nu: float):
        return radius * self.orient_orbit() @ np.array([np.cos(nu), np.sin(nu), 0])
