# ---- Imports ----

import numpy as np
from numpy.typing import ArrayLike

from utils import MU, OMEGA_E, R_EARTH, from_skew, rot, rot_dot

_F64 = np.float64

# ---- Transformation matrices ----

omega_IE_I = OMEGA_E * np.array([0, 0, 1], dtype=_F64)
omega_IE_E = omega_IE_I


def M_EI(t: float):
    """
    Transform from ECI to ECEF.
    """
    return rot(OMEGA_E * t, 3)


def M_OE(WGS_pos: ArrayLike):
    """
    Transform from ECEF to NED (v_ned = M_OE @ v_ecef).

    Expects WGS_pos = [lat, lon, r] with WGS84 geodetic lat/lon (radians).
    """
    WGS_pos = np.asarray(WGS_pos, dtype=_F64)

    lat, lon = tuple(WGS_pos[:-1])

    return rot(-(lat + np.pi / 2), 2) @ rot(lon, 3)


def dM_OE(WGS_pos: ArrayLike, WGS_rate: ArrayLike):
    """
    Time derivative of M_OE given WGS position and rates [lat_rate, lon_rate, r_rate].
    """
    WGS_pos = np.asarray(WGS_pos, dtype=_F64)
    WGS_rate = np.asarray(WGS_rate, dtype=_F64)
    lat, lon = WGS_pos[0], WGS_pos[1]
    lat_rate, lon_rate = WGS_rate[0], WGS_rate[1]
    R_lat = rot(-(lat + np.pi / 2), 2)
    R_lon = rot(lon, 3)
    return rot_dot(-(lat + np.pi / 2), -lat_rate, 2) @ R_lon + R_lat @ rot_dot(
        lon, lon_rate, 3
    )


def M_BO(attitude_vct: ArrayLike):
    """
    Transform from NED frame O to body frame B.

    ``attitude_vct = [roll, pitch, yaw]`` radians (ZYX intrinsic / Tait–Bryan):

    ``M_BO = rot(roll, X) @ rot(pitch, Y) @ rot(yaw, Z)``.
    """
    attitude_vct = np.asarray(attitude_vct, dtype=_F64)

    roll, pitch, yaw = tuple(attitude_vct)

    return rot(roll, 1) @ rot(pitch, 2) @ rot(yaw, 3)


def dM_BO(attitude_vct: ArrayLike, attitude_rate: ArrayLike):
    """
    Time derivative of ``M_BO`` given body attitude and Euler rates.

    ``attitude_vct = [roll, pitch, yaw]`` and
    ``attitude_rate = [roll_rate, pitch_rate, yaw_rate]`` (rad/s), matching
    ``M_BO = rot(roll, X) @ rot(pitch, Y) @ rot(yaw, Z)``.

    Parameters
    ----------
    attitude_vct : array-like
        [roll, pitch, yaw], ZYX Euler angles in radians.
    attitude_rate : array-like
        [roll_rate, pitch_rate, yaw_rate] in radians/sec.

    Returns
    -------
    dM_BO : ndarray
        Time derivative of the O → B rotation matrix.
    """
    attitude_vct = np.asarray(attitude_vct, dtype=_F64)
    attitude_rate = np.asarray(attitude_rate, dtype=_F64)

    roll, pitch, yaw = attitude_vct
    roll_rate, pitch_rate, yaw_rate = attitude_rate

    # Compute rotation derivatives using chain rule:
    # M_BO = R1(roll) @ R2(pitch) @ R3(yaw)
    #
    # dM_BO/dt = dR1/dt @ R2 @ R3 + R1 @ dR2/dt @ R3 + R1 @ R2 @ dR3/dt
    #
    # dR_axis/dt = rot_dot(angle, angle_rate, axis)

    R1 = rot(roll, 1)
    R2 = rot(pitch, 2)
    R3 = rot(yaw, 3)

    dR1 = rot_dot(roll, roll_rate, 1)
    dR2 = rot_dot(pitch, pitch_rate, 2)
    dR3 = rot_dot(yaw, yaw_rate, 3)

    dM = dR1 @ R2 @ R3 + R1 @ dR2 @ R3 + R1 @ R2 @ dR3
    return dM


def to_WGS(coords: ArrayLike):
    """
    Convert ECEF coordinates to WGS84 geodetic [lat, lon, r].

    lat = arctan2(z, sqrt(x^2 + y^2)), lon = arctan2(y, x), r = ||r||.
    Subtract R_EARTH from r to get altitude h.
    """

    coords = np.atleast_2d(np.asarray(coords, dtype=_F64))
    xy_norm = np.linalg.norm(coords[..., :2], axis=-1)

    lat = np.arctan2(coords[..., 2], xy_norm)
    lon = np.arctan2(coords[..., 1], coords[..., 0])
    r = np.linalg.norm(coords, axis=-1)

    return np.stack([lat, lon, r]).squeeze()


def dto_WGS(coords: ArrayLike, speeds: ArrayLike):
    """
    WGS rates [lat_rate, lon_rate, r_rate] from ECEF coordinates and speeds.
    """
    coords = np.asarray(coords, dtype=_F64)
    speeds = np.asarray(speeds, dtype=_F64)
    x, y, z = coords[0], coords[1], coords[2]
    vx, vy, vz = speeds[0], speeds[1], speeds[2]
    rho_sq = x * x + y * y
    rho = np.sqrt(rho_sq)
    rho_z_sq = rho_sq + z * z
    r = np.sqrt(rho_z_sq)
    inv_rho_rho_z = 1.0 / (rho * rho_z_sq)
    inv_rho_sq = 1.0 / rho_sq
    inv_r = 1.0 / r
    lat_rate = (-x * z * vx - y * z * vy + rho * vz) * inv_rho_rho_z
    lon_rate = (-y * vx + x * vy) * inv_rho_sq
    r_rate = (x * vx + y * vy + z * vz) * inv_r
    return np.array([lat_rate, lon_rate, r_rate], dtype=_F64)


def to_WGS_rates(coords: ArrayLike, speeds: ArrayLike):
    """
    Computes WGS rates using ECEF coordinates and ECEF speeds.
    """
    return dto_WGS(coords, speeds)


def omega_OB_B_from_euler_attitude_mat(attitude_vct: ArrayLike):
    """
    Euler-rate matrix ``E`` such that ``omega_OB_B = E @ euler_dot``.

    ``attitude_vct = [roll, pitch, yaw]`` and
    ``euler_dot = [roll_rate, pitch_rate, yaw_rate]`` for
    ``M_BO = rot(roll, X) @ rot(pitch, Y) @ rot(yaw, Z)``.

    Recover rates with ``euler_dot = solve(E, omega_OB_B)`` (see ``attitude_rate``).
    """

    attitude_vct = np.asarray(attitude_vct, dtype=_F64)
    roll, pitch, _yaw = tuple(attitude_vct)

    sr = np.sin(roll)
    cr = np.cos(roll)
    sp = np.sin(pitch)
    cp = np.cos(pitch)

    return np.array(
        [
            [1, 0, -sp],
            [0, cr, cp * sr],
            [0, -sr, cp * cr],
        ],
        dtype=_F64,
    )


# ---- Attitude kinematics ----


def attitude_rate(state, t: float):
    """
    NED Euler rates from body inertial rate and frame transport.

    ``current_attitude`` and the returned vector are ``[roll, pitch, yaw]`` and
    ``[roll_rate, pitch_rate, yaw_rate]`` (rad/s).

    Params:
        `state`: `[omega_IB_B, current_attitude, current_WGS_pos, current_WGS_rate]`
    """

    state = np.vstack([np.asarray(s, dtype=_F64) for s in state])

    omega_IB_B = state[0]
    current_attitude = state[1]
    current_WGS_pos = state[2]
    current_WGS_rate = state[3]

    m_ei = M_EI(t)
    m_oe = M_OE(current_WGS_pos)
    m_bo = M_BO(current_attitude)
    m_oe_dot = dM_OE(current_WGS_pos, current_WGS_rate)

    m_oi = m_oe @ m_ei

    omega_IE_O = m_oi @ omega_IE_I

    omega_EO_O = from_skew(m_oe_dot @ m_oe.T)

    omega_IO_O = omega_IE_O + omega_EO_O
    omega_IO_B = m_bo @ omega_IO_O
    omega_OB_B = omega_IB_B - omega_IO_B

    return np.linalg.solve(
        omega_OB_B_from_euler_attitude_mat(current_attitude), omega_OB_B
    )


# ---- State space / simulation classes ----


class BodyPositionState:
    def __init__(self, h_min, h_max, RAAN=0.0, AOP=0.0, INC=0.0) -> None:
        self.h_min = np.float64(h_min)
        self.h_max = np.float64(h_max)
        self.RAAN = np.float64(RAAN)
        self.AOP = np.float64(AOP)
        self.INC = np.float64(INC)

        self.ra = R_EARTH + h_max
        self.rp = R_EARTH + h_min
        self.a = (self.ra + self.rp) / 2
        self.e = (self.ra - self.rp) / (2 * self.a)
        self.b = self.a * np.sqrt(1 - self.e**2)
        self.c = self.e * self.a
        self.p = self.a * (1 - self.e**2)
        self.E_tot = -MU / (2 * self.a)

        self.M_IP = rot(self.RAAN, 3) @ rot(self.INC, 1) @ rot(self.AOP, 3)

        self.reset()

    def reset(self):
        self.space0 = np.array(
            [
                [self.rp, 0.0],
                [0.0, self.compute_speed(self.rp) / self.rp],
            ],
            dtype=_F64,
        )  # [r, r_dot; nu, nu_dot]
        self.space = self.space0.copy()

    def r_I(self):
        r = self.space[0, 0]
        nu = self.space[1, 0]
        r_P = r * np.array([np.cos(nu), np.sin(nu), 0], dtype=_F64)

        return self.M_IP @ r_P

    def v_I(self):
        """Inertial velocity in the ECI frame."""
        v_I_P = np.array(
            [
                self.space[0, 1],  # r_dot
                self.space[0, 0] * self.space[1, 1],  # r * nu_dot
                0,
            ],
            dtype=_F64,
        )
        return self.M_IP @ v_I_P

    def v_E_I(self):
        """
        Velocity relative to the ECEF frame, expressed in ECI coordinates.
        """
        return self.v_I() - np.cross(omega_IE_I, self.r_I())

    def derivative(self, _t=None):
        r, v_r = tuple(self.space[0])
        v_nu = self.space[1, 1]

        a_r = r * v_nu**2 - MU / r**2
        a_nu = -2 * v_r * v_nu / r

        return np.array(
            [
                [v_r, a_r],
                [v_nu, a_nu],
            ],
            dtype=_F64,
        )

    def compute_speed(self, r):
        return np.sqrt(MU * (2 / r - 1 / self.a))


class BodyInertialRotationState:
    def __init__(self, m, l) -> None:
        self.attitude0 = np.zeros(3, dtype=_F64)
        self.attitude_rate0 = np.zeros(3, dtype=_F64)

        self.reset()

        self.J = np.float64(m) * np.float64(l) ** 2 / 6
        self.J_tensor = np.eye(3, dtype=_F64) * self.J

    def reset(self):
        # [omega_IB_B]
        self.space0 = np.zeros(3, dtype=_F64)
        self.space = self.space0.copy()

    def derivative(self, _t=0.0, ext_torque: ArrayLike = 0.0):
        """
        Returns `omega_IB_B_dot`.
        """
        ext_torque = np.asarray(ext_torque, dtype=_F64)

        omega_IB_B = self.space

        H = self.J_tensor @ omega_IB_B
        return (ext_torque - np.cross(omega_IB_B, H)) / self.J


# ---- Reaction-wheel motor defaults & model ----

# Default reaction-wheel motor parameters (aligned with tuning.py).
DEFAULT_RW_M = 20.0
DEFAULT_RW_P_MAX = 400.0
DEFAULT_RW_U_MAX = 50.0
DEFAULT_RW_L = 2.0e-3
DEFAULT_RW_R = 0.01
DEFAULT_RW_KT = 0.64
DEFAULT_RW_B = 0.2
DEFAULT_RW_T = 0.1
DEFAULT_RW_RHO = 7850.0


class RwNjitMotorParams:
    """Precomputed motor tensors/scalars for Numba RW integration."""

    __slots__ = (
        "jj",
        "kt_over_j",
        "b_over_j",
        "inv_l",
        "ke",
        "r_motor",
        "u_max",
        "i_max",
    )

    def __init__(self, rw: "ReactionWheelStates"):
        self.jj = np.ascontiguousarray(rw.JJ, dtype=_F64)
        self.kt_over_j = float(rw.Kt / rw.J_rot)
        self.b_over_j = float(rw.b / rw.J_rot)
        self.inv_l = float(1.0 / rw.L)
        self.ke = float(rw.Ke)
        self.r_motor = float(rw.R)
        self.u_max = float(rw.U_max)
        self.i_max = float(rw.i_max)


class ReactionWheelStates:
    def __init__(
        self,
        m=DEFAULT_RW_M,
        P_max=DEFAULT_RW_P_MAX,
        U_max=DEFAULT_RW_U_MAX,
        L=DEFAULT_RW_L,
        R=DEFAULT_RW_R,
        Kt=DEFAULT_RW_KT,
        Ke=None,
        b=DEFAULT_RW_B,
        T=DEFAULT_RW_T,
        rho=DEFAULT_RW_RHO,
    ) -> None:
        if Ke is None:
            Ke = Kt
        self.i0 = 0.0  # A
        self.U_max = U_max
        self.i_max = P_max / U_max
        self.L = L
        self.R = R
        self.Ke = Ke
        self.Kt = Kt
        self.b = b
        r = np.sqrt(m / (rho * np.pi * T))  # m

        self.J_rot = 0.5 * m * r**2
        self.J_off = self.J_rot * 0.5

        _J = np.eye(3, dtype=_F64) * self.J_rot
        _J[_J == 0] = self.J_off

        self.J_rx = np.diag(_J[0])
        self.J_ry = np.diag(_J[1])
        self.J_rz = np.diag(_J[2])

        self.JJ = np.hstack([self.J_rx, self.J_ry, self.J_rz]).reshape(3, 3, 3)

        self.reset()

    def reset(self):
        self.space0 = np.zeros(shape=(2, 3), dtype=_F64)  # [omega_BW_B; I]
        self.space = self.space0.copy()

    def flat_state(self):
        """Packed state ``[omega_BW_B; motor current]`` for Numba integration."""
        return self.space.reshape(6)

    def set_flat_state(self, state):
        self.space = np.asarray(state, dtype=_F64).reshape(2, 3).copy()

    def derivative(self, _t, pwm_voltage: np.ndarray):
        omega_BW_B = self.space[0]  # angular velocities of wheel wrt. B-frame
        I = self.space[1]

        dOmega_dT = (self.Kt * I - self.b * omega_BW_B) / self.J_rot

        dI_dt = (pwm_voltage - self.Ke * omega_BW_B - I * self.R) / self.L

        return np.vstack([dOmega_dT, dI_dt])

    def torque_B(self, omega_BW_B_dot, omega_IB_B, omega_IB_B_dot):
        omega_BW_B = self.space[0]
        H_B = np.einsum("ijk,ik->j", self.JJ, np.diag(omega_BW_B) + omega_IB_B)
        H_dot_B = np.einsum(
            "ijk,ik->j", self.JJ, np.diag(omega_BW_B_dot) + omega_IB_B_dot
        )

        return H_dot_B + np.cross(omega_IB_B, H_B)

    def torque_on_body(self, omega_BW_B_dot, omega_IB_B, omega_IB_B_dot):
        """Reaction torque applied to the spacecraft (opposite wheel torque)."""
        torque = self.torque_B(omega_BW_B_dot, omega_IB_B, omega_IB_B_dot)
        return -torque


# ---- Magnetorquer defaults & model ----

# Earth dipole moment magnitude (A·m²) and axis in ECI (unit vector, ~11° tilt simplified).
MU0_OVER_4PI = np.float64(1e-7)  # H/m
DEFAULT_MU_EARTH_DIPOLE = np.float64(7.94e22)
DEFAULT_DIPOLE_AXIS_ECI = np.array([0.0, 0.16, 0.98], dtype=_F64)
DEFAULT_MT_DIPOLE_MAX = np.float64(10.0)


def magnetic_field_eci(
    r_eci: ArrayLike,
    mu_dipole: float = DEFAULT_MU_EARTH_DIPOLE,
    m_hat_eci: ArrayLike = DEFAULT_DIPOLE_AXIS_ECI,
) -> np.ndarray:
    """
    Geocentric dipole magnetic field in ECI at position ``r_eci`` (m from Earth center).

    ``B_I = (μ₀/4π) (3 (m·r̂) r̂ - m) / |r|³`` with ``m = mu_dipole * m_hat_eci``.
    """
    r_eci = np.asarray(r_eci, dtype=_F64)
    m_hat = np.asarray(m_hat_eci, dtype=_F64)
    m_hat = m_hat / np.linalg.norm(m_hat)
    m = mu_dipole * m_hat

    r_norm = np.linalg.norm(r_eci)
    if r_norm == 0.0:
        return np.zeros(3, dtype=_F64)

    r_hat = r_eci / r_norm
    return MU0_OVER_4PI * (3.0 * np.dot(m, r_hat) * r_hat - m) / r_norm**3


class MagnetorquerState:
    """
    Simple magnetorquer: commanded dipole ``m`` (A·m²) in body frame produces
    ``τ_B = m × B_B`` where ``B_B = R_IB @ B_I``.
    """

    def __init__(
        self,
        dipole_max: float = DEFAULT_MT_DIPOLE_MAX,
        mu_dipole: float = DEFAULT_MU_EARTH_DIPOLE,
        m_hat_eci: ArrayLike = DEFAULT_DIPOLE_AXIS_ECI,
    ) -> None:
        self.dipole_max = np.float64(dipole_max)
        self.mu_dipole = np.float64(mu_dipole)
        self.m_hat_eci = np.asarray(m_hat_eci, dtype=_F64)
        self.dipole_command = np.zeros(3, dtype=_F64)
        self.reset()

    def reset(self):
        self.dipole_command = np.zeros(3, dtype=_F64)

    def set_dipole_command(self, m_command: ArrayLike):
        """Set body-frame dipole command (A·m²), clipped to ``±dipole_max`` per axis."""
        m = np.asarray(m_command, dtype=_F64)
        self.dipole_command = np.clip(m, -self.dipole_max, self.dipole_max)

    def magnetic_field_eci(self, r_eci: ArrayLike) -> np.ndarray:
        return magnetic_field_eci(r_eci, self.mu_dipole, self.m_hat_eci)

    def magnetic_field_body(self, r_eci: ArrayLike, r_ib: ArrayLike) -> np.ndarray:
        """Geomagnetic field in body frame (``B_B = R_IB @ B_I``)."""
        r_ib = np.asarray(r_ib, dtype=_F64)
        return r_ib @ self.magnetic_field_eci(r_eci)

    def torque_on_body(
        self,
        r_eci: ArrayLike,
        r_ib: ArrayLike,
        dipole_command: ArrayLike | None = None,
    ) -> np.ndarray:
        """Magnetorquer torque on the spacecraft body (N·m)."""
        if dipole_command is None:
            m_b = self.dipole_command
        else:
            m_b = np.clip(
                np.asarray(dipole_command, dtype=_F64),
                -self.dipole_max,
                self.dipole_max,
            )
        b_b = self.magnetic_field_body(r_eci, r_ib)
        return np.cross(m_b, b_b)


# ---- Magnetorquer detumble / nadir control ----

# Body +Z is aligned toward Earth center (nadir) in detumble mode.
BODY_Z_NADIR = True


def clip_dipole_command(
    m_command: ArrayLike, dipole_max: float = DEFAULT_MT_DIPOLE_MAX
) -> np.ndarray:
    """Clip body-frame dipole command to per-axis limits (A·m²)."""
    return np.clip(np.asarray(m_command, dtype=_F64), -dipole_max, dipole_max)


def b_dot_dipole_command(
    omega_ib_b: ArrayLike,
    b_b: ArrayLike,
    gain: float = 2e6,
    dipole_max: float = DEFAULT_MT_DIPOLE_MAX,
) -> np.ndarray:
    """
    B-dot rate damping: ``m ∝ +k (ω × B)`` in body frame with ``τ = m × B``.

    Dissipates kinetic energy (sign matched to this repo's ``τ = m × B`` convention).
    """
    omega_ib_b = np.asarray(omega_ib_b, dtype=_F64)
    b_b = np.asarray(b_b, dtype=_F64)
    return clip_dipole_command(gain * np.cross(omega_ib_b, b_b), dipole_max)


def ned_z_direction_inertial(wgs_coords: ArrayLike, t: float) -> np.ndarray:
    """NED Down (+Z_O) unit vector in ECI coordinates."""
    m_oi = M_OE(wgs_coords) @ M_EI(t)
    return m_oi.T @ np.array([0.0, 0.0, 1.0], dtype=_F64)


def ned_z_direction_body(
    r_ib: ArrayLike,
    wgs_coords: ArrayLike | None = None,
    t: float | None = None,
    r_eci: ArrayLike | None = None,
) -> np.ndarray:
    """
    NED Down (+Z_O) expressed in body frame.

    Body +Z should align with this vector in detumble mode. Prefer ``(wgs_coords, t)``
    for the local NED frame; ``r_eci`` uses ``-r̂`` (equivalent at the sub-satellite point).
    """
    r_ib = np.asarray(r_ib, dtype=_F64)
    if wgs_coords is not None and t is not None:
        z_ned_i = ned_z_direction_inertial(wgs_coords, t)
    elif r_eci is not None:
        r_eci = np.asarray(r_eci, dtype=_F64)
        r_norm = np.linalg.norm(r_eci)
        if r_norm == 0.0:
            z_ned_i = np.array([0.0, 0.0, -1.0], dtype=_F64)
        else:
            z_ned_i = -r_eci / r_norm
    else:
        raise ValueError("Provide (wgs_coords, t) or r_eci for NED Down direction")

    z_desired = r_ib @ z_ned_i
    z_norm = np.linalg.norm(z_desired)
    if z_norm == 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=_F64)
    return z_desired / z_norm


def nadir_direction_body(r_eci: ArrayLike, r_ib: ArrayLike) -> np.ndarray:
    """Unit nadir vector in body frame (alias for ``ned_z_direction_body`` via ``r_eci``)."""
    return ned_z_direction_body(r_ib, r_eci=r_eci)


def nadir_pointing_dipole_command(
    r_ib: ArrayLike,
    b_b: ArrayLike,
    gain: float = 1e6,
    dipole_max: float = DEFAULT_MT_DIPOLE_MAX,
    r_eci: ArrayLike | None = None,
    wgs_coords: ArrayLike | None = None,
    t: float | None = None,
) -> np.ndarray:
    """
    NED-z alignment via cross-product steering: ``m ∝ (z_B × z_des) × B``.

    Aligns body +Z with NED Down (+Z_O, toward Earth center) when ``BODY_Z_NADIR`` is True.
    """
    b_b = np.asarray(b_b, dtype=_F64)
    z_body = np.array([0.0, 0.0, 1.0], dtype=_F64)
    z_desired = ned_z_direction_body(
        r_ib, wgs_coords=wgs_coords, t=t, r_eci=r_eci
    )
    error_axis = np.cross(z_body, z_desired)
    return clip_dipole_command(gain * np.cross(error_axis, b_b), dipole_max)


def detumble_blend_weight(
    omega_ib_b: ArrayLike,
    omega_threshold: float = 0.02,
    blend_width: float = 0.01,
) -> float:
    """
    Smooth blend from B-dot (weight 0) to nadir pointing (weight 1) as |ω| drops.
    """
    omega_norm = float(np.linalg.norm(np.asarray(omega_ib_b, dtype=_F64)))
    if blend_width <= 0.0:
        return 1.0 if omega_norm <= omega_threshold else 0.0
    t = (omega_threshold + blend_width - omega_norm) / (2.0 * blend_width)
    return float(np.clip(t, 0.0, 1.0))


class MagnetorquerDetumbleController:
    """
    Magnetorquer-only detumble + nadir hold.

    Blends B-dot damping at high rates with nadir alignment once rates are low.
    """

    def __init__(
        self,
        dipole_max: float = DEFAULT_MT_DIPOLE_MAX,
        k_bdot: float = 2e6,
        k_nadir: float = 5e5,
        omega_threshold: float = 0.02,
        blend_width: float = 0.01,
    ) -> None:
        self.dipole_max = np.float64(dipole_max)
        self.k_bdot = np.float64(k_bdot)
        self.k_nadir = np.float64(k_nadir)
        self.omega_threshold = np.float64(omega_threshold)
        self.blend_width = np.float64(blend_width)

    def dipole_command(
        self,
        omega_ib_b: ArrayLike,
        r_eci: ArrayLike,
        r_ib: ArrayLike,
        b_b: ArrayLike | None = None,
        b_eci: ArrayLike | None = None,
        wgs_coords: ArrayLike | None = None,
        t: float | None = None,
    ) -> np.ndarray:
        """
        Combined detumble dipole command in body frame (A·m²).

        Supply either ``b_b`` or ``(b_eci, r_ib)`` for the geomagnetic field.
        Optional ``(wgs_coords, t)`` use the local NED Down axis for z alignment.
        """
        omega_ib_b = np.asarray(omega_ib_b, dtype=_F64)
        r_eci = np.asarray(r_eci, dtype=_F64)
        r_ib = np.asarray(r_ib, dtype=_F64)
        if b_b is None:
            if b_eci is None:
                raise ValueError("Provide b_b or b_eci for magnetic field")
            b_b = r_ib @ np.asarray(b_eci, dtype=_F64)
        else:
            b_b = np.asarray(b_b, dtype=_F64)

        m_bdot = b_dot_dipole_command(
            omega_ib_b, b_b, gain=float(self.k_bdot), dipole_max=float(self.dipole_max)
        )
        w_nadir = detumble_blend_weight(
            omega_ib_b, float(self.omega_threshold), float(self.blend_width)
        )
        if w_nadir <= 0.0:
            return m_bdot
        m_nadir = nadir_pointing_dipole_command(
            r_ib,
            b_b,
            gain=float(self.k_nadir),
            dipole_max=float(self.dipole_max),
            r_eci=r_eci,
            wgs_coords=wgs_coords,
            t=t,
        )
        if w_nadir >= 1.0:
            return m_nadir
        return clip_dipole_command(
            (1.0 - w_nadir) * m_bdot + w_nadir * m_nadir, float(self.dipole_max)
        )

    def torque_command(
        self,
        omega_ib_b: ArrayLike,
        r_eci: ArrayLike,
        r_ib: ArrayLike,
        b_eci: ArrayLike,
    ) -> np.ndarray:
        """Magnetorquer torque on the body from the combined dipole law."""
        m_cmd = self.dipole_command(omega_ib_b, r_eci, r_ib, b_eci=b_eci)
        b_b = np.asarray(r_ib, dtype=_F64) @ np.asarray(b_eci, dtype=_F64)
        return np.cross(m_cmd, b_b)


# ---- Simulation flow (reference) ----

"""
Flow:

1. Compute body position in space. Convert from ECI to ECEF coordinates and then to WGS coordinates. 
2. Get WGS rates from ECEF rates.  

----

Assume body does not rotate at first with respect to inertial frame, with initial attitude `attitude0`

3. Pass `ext_torque` (if available) to `BodyInertialRotation.derivative()` and return `omega_IB_B_dot`.
4. Integrate `BodyInertialRotation.derivative()` to get `omega_IB_B`.
5. Pass [omega_IB_B, current_attitude, current_WGS_pos, current_WGS_rate] to `attitude_rate()` and integrate to get attitude.

----

6. Set attitude/attitude_rate target points (if needed).
7. Use PIDControllers to provide PWM duty cycle values.
8. PWM duty cycle * U_max = U -> pass into `ReactionWheelStates.derivative()` to compute `omega_BW_B_dot` and integrate to calculate `omega_BW_B`.
9. Use `omega_BW_B_dot` and previously-calculated `omega_IB_B` and `omega_IB_B_dot` to compute `ReactionWheelStates.torque_B()` = -ext_torque.
10. Start again from 1, and this time pass ext_torque in 3.
"""
