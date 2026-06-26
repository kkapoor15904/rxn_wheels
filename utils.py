import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import hour, kilo

R_EARTH = np.float64(6378 * kilo)  # m
MU = np.float64(398600 * (kilo**3))  # m^3/s^2
T_EARTH = np.float64(24 * hour)  # s
OMEGA_E = np.float64(2 * np.pi / T_EARTH)  # rad/s


def rot(angle: float, axis: ArrayLike):
    axis = np.asarray(axis, dtype=np.float64)
    x, y, z = tuple(axis)

    mat = np.array(
        [
            [0, -z, y],
            [z, 0, -x],
            [-y, x, 0],
        ],
        dtype=np.float64,
    )

    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle) * mat
        + (1 - np.cos(angle)) * (mat @ mat)
    ).T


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

    def step(self, error: float):
        self._integral += error * self.dt
        deriv = (error - self._prev_error) / self.dt
        self._prev_error = error

        self.output = self.Kp * error + self.Ki * self._integral + self.Kd * deriv


def smooth(start, stop, rate, t):
    return (stop - start) * (np.tanh(rate * (t - np.pi)) + 1) / 2 + start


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


def skew_to_vct(mat: ArrayLike):
    mat = np.asarray(mat, dtype=np.float64)

    return np.array([mat[2, 1], mat[0, 2], mat[0, 1]], dtype=np.float64)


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
