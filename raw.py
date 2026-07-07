# %%
import matplotlib.pyplot as plt
import numpy as np

from utils import PIDController, advance_r_ib, euler_zyx_from_matrix, rk4_step, smooth

m_wheel = 20.0
r_wheel = 0.2
m_body = 1000.0
l_body = 10.0
DT = 1e-3

J_rot = 0.5 * m_wheel * r_wheel**2
J_off = J_rot / 2
J_diag_wheels = np.eye(3) * J_rot
J_diag_wheels[J_diag_wheels == 0] = J_off
JJ_wheels = np.asarray(
    [np.diag(J_diag_wheels[0]), np.diag(J_diag_wheels[1]), np.diag(J_diag_wheels[2])]
).reshape(3, 3, 3)

JJ_body = np.eye(3) * m_body * l_body**2 / 6

P_max = 400.0
U_max = 50.0
i_max = P_max / U_max
L = 2e-3
R = 0.01
Ke = Kt = 0.64
b = 0.2


def wheel_state_derivative(state, _t, duty_cycle):
    omega_Br_B_dot = (Kt * state[1] - b * state[0]) / J_rot
    I_dot = (U_max * duty_cycle - state[1] * R - Ke * state[0]) / L

    return np.array([omega_Br_B_dot, I_dot])


def body_state_derivative(omega_IB_B, _t, torque_B):
    return np.linalg.solve(
        JJ_body, torque_B - np.cross(omega_IB_B, JJ_body @ omega_IB_B)
    )


def torque_B(omega_Br_B, omega_Br_B_dot, omega_IB_B, omega_IB_B_dot):
    omega_Br_B_dot_vectors = np.diag(omega_Br_B_dot) + omega_IB_B_dot
    omega_Ir_B_vectors = np.diag(omega_Br_B) + omega_IB_B

    Hw_B = np.einsum("ijk,ik->j", JJ_wheels, omega_Ir_B_vectors)
    Hw_dot_B = np.einsum("ijk,ik->j", JJ_wheels, omega_Br_B_dot_vectors)

    return Hw_dot_B + np.cross(omega_IB_B, Hw_B)


def T_ar(attitude):
    """Map body ω to Euler rates for ``attitude = [roll, pitch, yaw]``."""
    phi, theta, _ = tuple(attitude)

    c_phi = np.cos(phi)
    s_phi = np.sin(phi)
    c_theta = np.cos(theta)
    t_theta = np.tan(theta)

    T = np.array(
        [
            [1, s_phi * t_theta, c_phi * t_theta],
            [0, c_phi, -s_phi],
            [0, s_phi / c_theta, c_phi / c_theta],
        ]
    )

    return T


# %%
wheel_space = np.zeros((2, 3))  # [omega_Br_B, I]
omega_IB_B = np.zeros(3)  # omega_IB_B
M_IB = np.eye(3)
ext_torque = np.zeros(3)

rate_controller = PIDController(Kp=2000.0, Ki=1500.0)
wheel_motor_controller_x = PIDController(Kp=0.005, Ki=0.01, dt=DT)
wheel_motor_controller_y = PIDController(Kp=0.005, Ki=0.01, dt=DT)
wheel_motor_controller_z = PIDController(Kp=0.005, Ki=0.01, dt=DT)

wheel_speed_controllers = [
    wheel_motor_controller_x,
    wheel_motor_controller_y,
    wheel_motor_controller_z,
]

attitude_rate_setpoint = np.array([np.pi / 180, 0, 0])

t_hist = []
wheel_hist = []
body_hist = []
attitude_hist = []
attitude_rate_hist = []

t = 0.0


while t < 500.0:
    if t % 50 == 0:
        print(f"t = {t}s")

    attitude = euler_zyx_from_matrix(M_IB)

    t_hist.append(t)
    wheel_hist.append(wheel_space.copy())
    body_hist.append(omega_IB_B.copy())
    attitude_hist.append(attitude.copy())

    attitude_rate = T_ar(attitude) @ omega_IB_B
    attitude_rate_hist.append(attitude_rate)

    # Calculate roll rate error
    attitude_rate_error = attitude_rate_setpoint - attitude_rate
    # Get reaction wheel rotational speed setpoint
    rate_controller.step(attitude_rate_error)
    wheel_omega_setpoint = smooth(np.zeros(3), rate_controller.output, 2.0, t)

    # Calculate reaction wheel speed errors and compute the new duty cycles using their controllers
    wheel_speed_errors = wheel_omega_setpoint - wheel_space[0]

    duty_cycles = []
    for error, controller in zip(wheel_speed_errors, wheel_speed_controllers):
        controller.step(error)  # scalar error → scalar duty
        duty_cycles.append(np.clip(controller.output, 0, 1))
    duty_cycles = np.array(duty_cycles)  # (3,)

    # Integrate body with reaction torque from the previous step
    omega_IB_B += rk4_step(
        body_state_derivative, omega_IB_B, t, dt=DT, torque_B=ext_torque
    )
    omega_IB_B_dot = body_state_derivative(omega_IB_B, t, ext_torque)

    # Advance attitude on SO(3)
    M_IB = advance_r_ib(M_IB, omega_IB_B * DT)

    # Integrate wheel state derivative
    wheel_space += rk4_step(
        wheel_state_derivative, wheel_space, t, dt=DT, duty_cycle=duty_cycles
    )
    wheel_space[1] = np.clip(wheel_space[1], -i_max, i_max)

    # Reaction torque for the next step
    omega_Br_B_dot = wheel_state_derivative(wheel_space, t, duty_cycles)[0]
    ext_torque = -torque_B(wheel_space[0], omega_Br_B_dot, omega_IB_B, omega_IB_B_dot)

    t += DT


t_hist = np.asarray(t_hist)
wheel_hist = np.asarray(wheel_hist)
body_hist = np.vstack(body_hist)
attitude_hist = np.vstack(attitude_hist)
attitude_rate_hist = np.vstack(attitude_rate_hist)

wheel_omega = wheel_hist[:, 0, :]
wheel_current = wheel_hist[:, 1, :]
axis_labels = ("x", "y", "z")
colors = ("C0", "C1", "C2")
euler_names = ("roll", "pitch", "yaw")

fig, axes = plt.subplots(5, 1, figsize=(12, 13), sharex=True)

ax = axes[0]
for i, (label, color) in enumerate(zip(axis_labels, colors)):
    ax.plot(t_hist, wheel_omega[:, i], color=color, label=f"ω_{label}")
ax.set_ylabel("Wheel speed [rad/s]")
ax.set_title("Reaction wheels")
ax.legend(loc="upper right", ncol=3)
ax.grid(True, alpha=0.3)

ax = axes[1]
for i, (label, color) in enumerate(zip(axis_labels, colors)):
    ax.plot(t_hist, wheel_current[:, i], color=color, label=f"I_{label}")
ax.set_ylabel("Current [A]")
ax.legend(loc="upper right", ncol=3)
ax.grid(True, alpha=0.3)

ax = axes[2]
for i, (label, color) in enumerate(zip(axis_labels, colors)):
    ax.plot(t_hist, body_hist[:, i], color=color, label=f"ω_{label}")
ax.set_ylabel("ω_IB,B [rad/s]")
ax.set_title("Body")
ax.legend(loc="upper right", ncol=3)
ax.grid(True, alpha=0.3)

ax = axes[3]
for i, (name, color) in enumerate(zip(euler_names, colors)):
    ax.plot(t_hist, np.degrees(attitude_hist[:, i]), color=color, label=name)
ax.set_ylabel("Attitude [deg]")
ax.legend(loc="upper right", ncol=3)
ax.grid(True, alpha=0.3)

ax = axes[4]
for i, (name, color) in enumerate(zip(euler_names, colors)):
    ax.plot(
        t_hist, np.degrees(attitude_rate_hist[:, i]), color=color, label=f"d{name}/dt"
    )
    ax.axhline(
        np.degrees(attitude_rate_setpoint[i]),
        color=color,
        ls="--",
        lw=1,
        alpha=0.5,
        label=f"{name} setpoint",
    )
ax.set_ylabel("Euler rate [deg/s]")
ax.set_xlabel("Time [s]")
ax.legend(loc="upper right", ncol=3)
ax.grid(True, alpha=0.3)

fig.suptitle("RW attitude control simulation", y=1.01)
plt.tight_layout()
plt.show()
# %%
