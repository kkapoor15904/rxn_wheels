import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import hour, kilo

R_EARTH = np.float64(6378 * kilo)  # m
MU = np.float64(398600 * (kilo**3))  # m^3/s^2
T_EARTH = np.float64(24 * hour)  # s
OMEGA_E = np.float64(2 * np.pi / T_EARTH)  # rad/s
eye = np.eye(3)


def to_skew(vct):
    x, y, z = vct[0], vct[1], vct[2]

    return np.array(
        [
            [0, -z, y],
            [z, 0, -x],
            [-y, x, 0],
        ],
        dtype=np.float64,
    )


def rot(angle: float, k: int):
    mat = to_skew(eye[k - 1])

    return (
        eye.astype(np.float64) - np.sin(angle) * mat + (1 - np.cos(angle)) * (mat @ mat)
    )


def rot_dot(angle: float, angular_rate: float, k: int):
    mat = to_skew(eye[k - 1])

    return (-np.cos(angle) * mat + np.sin(angle) * (mat @ mat)) * angular_rate


def rk4_step(
    f,
    x,
    t,
    dt=1e-3,
    *args,
    **kwargs,
):
    """
    Runge-Kutta 4th order integrator step.
    Args:
        f: function(x, t) representing the ODE system dy/dt = f(x, t)
        x: current state (numpy array)
        t: current time (float)
        dt: time step (float)
    Returns:
        y_next: state after time step dt
    """
    k1 = f(x, t, *args, **kwargs)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt, *args, **kwargs)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt, *args, **kwargs)
    k4 = f(x + dt * k3, t + dt, *args, **kwargs)
    return (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def class_rk4_step(c, t, dt=1e-3, *args, **kwargs):
    saved = c.space.copy()

    def f(x, tau):
        c.space = x
        return c.derivative(tau, *args, **kwargs)

    try:
        return rk4_step(f, c.space, t, dt=dt)
    finally:
        c.space = saved


class PIDController:
    def __init__(self, Kp=0.0, Ki=0.0, Kd=0.0, dt=1e-3) -> None:
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.dt = dt

        self.output = 0.0
        self._prev_error = 0.0
        self._integral = 0.0

    def step(self, error: ArrayLike):
        error = np.asarray(error)

        self._integral += error * self.dt
        deriv = (error - self._prev_error) / self.dt
        self._prev_error = error

        self.output = self.Kp * error + self.Ki * self._integral + self.Kd * deriv

    def set_gains(self, Kp, Ki, Kd, dt=None):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        if dt is not None:
            self.dt = dt


def smooth(start, stop, rate, t):
    return (stop - start) * (np.tanh(rate * (t - np.pi)) + 1) / 2 + start


def euler_zyx_from_matrix(r_ib: ArrayLike) -> np.ndarray:
    """ZYX Euler ``[roll, pitch, yaw]`` from ``R = Rx(roll) @ Ry(pitch) @ Rz(yaw)``.

    Matches ``M_BO`` / ``core.rot`` composition (transpose of scipy ``ZYX`` matrix).
    """
    from scipy.spatial.transform import Rotation

    r = np.asarray(r_ib, dtype=np.float64)
    yaw, pitch, roll = Rotation.from_matrix(r.T).as_euler("ZYX")
    return np.array([roll, pitch, yaw], dtype=np.float64)


# Backward-compatible alias (same function; name reflects ZYX rotation sequence).
euler_rpy_from_matrix = euler_zyx_from_matrix


def advance_r_ib(r_ib: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Apply incremental rotation ``exp([ω×]dt)`` to inertial->body matrix ``R_IB``."""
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


def derivative(fn):
    h = np.sqrt(np.finfo(np.float64).eps)

    def d(x):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        n = x.size
        f0 = fn(x)
        out_ndim = np.ndim(f0)

        jac = []
        for i in range(n):
            xp = x.copy()
            xm = x.copy()
            xp[i] += h
            xm[i] -= h
            jac.append((fn(xp) - fn(xm)) / (2 * h))

        if out_ndim <= 1:
            # (out_dim, in_dim) so jac @ dx gives the chain rule for vector outputs
            return np.stack(jac, axis=-1)

        # (in_dim, *out_shape) so sum_i jac[i] * dx[i] gives d(out)/dt
        return np.stack(jac, axis=0)

    return d


def from_skew(mat: ArrayLike):
    mat = np.asarray(mat, dtype=np.float64)

    return np.array([mat[2, 1], mat[0, 2], mat[1, 0]], dtype=np.float64)


def _adaptive_rk_solver():
    """Prefer DOP853 (8(5,3)); fall back to RK45 if unavailable."""
    try:
        from scipy.integrate import DOP853

        return DOP853
    except ImportError:
        from scipy.integrate import RK45

        return RK45


def _adaptive_rk_step(f, x, t, dt=1.0, rtol=1e-7, atol=1e-9):
    solver = _adaptive_rk_solver()

    x = np.asarray(x, dtype=np.float64)
    shape = x.shape
    x_flat = x.ravel()

    def f_scipy(tau, y):
        return np.asarray(f(y.reshape(shape), tau), dtype=np.float64).ravel()

    rk = solver(
        f_scipy, t0=t, y0=x_flat, t_bound=t + dt, max_step=dt, rtol=rtol, atol=atol
    )
    while rk.status == "running" and rk.t < t + dt:
        rk.step()
    return (rk.y - x_flat).reshape(shape)


def _class_adaptive_rk_step(obj, t, dt=1.0, rtol=1e-7, atol=1e-9):
    solver = _adaptive_rk_solver()

    y0 = np.asarray(obj.space, dtype=np.float64)
    shape = y0.shape
    y0_flat = y0.ravel()

    def deriv_scipy(tau, y):
        state_backup = obj.space.copy()
        obj.space = y.reshape(shape)
        try:
            try:
                dydt = np.asarray(obj.derivative(tau), dtype=np.float64)
            except TypeError:
                dydt = np.asarray(obj.derivative(tau, 0.0), dtype=np.float64)
        finally:
            obj.space = state_backup
        return dydt.ravel()

    rk = solver(
        deriv_scipy,
        t0=t,
        y0=y0_flat,
        t_bound=t + dt,
        max_step=dt,
        rtol=rtol,
        atol=atol,
    )
    while rk.status == "running" and rk.t < t + dt:
        rk.step()
    return (rk.y - y0_flat).reshape(shape)


def rk85_step(f, x, t, dt=1.0, rtol=1e-7, atol=1e-9):
    """Advance one step with DOP853 (RK8(5,3)) when available, else RK45."""
    return _adaptive_rk_step(f, x, t, dt=dt, rtol=rtol, atol=atol)


def class_rk85_step(obj, t, dt=1.0, rtol=1e-7, atol=1e-9):
    """Advance object state one step with DOP853 when available, else RK45."""
    return _class_adaptive_rk_step(obj, t, dt=dt, rtol=rtol, atol=atol)


def rk45_step(f, x, t, dt=1.0, rtol=1e-7, atol=1e-9):
    """Alias for :func:`rk85_step` (uses DOP853 when available)."""
    return rk85_step(f, x, t, dt=dt, rtol=rtol, atol=atol)


def class_rk45_step(obj, t, dt=1.0, rtol=1e-7, atol=1e-9):
    """Alias for :func:`class_rk85_step` (uses DOP853 when available)."""
    return class_rk85_step(obj, t, dt=dt, rtol=rtol, atol=atol)
