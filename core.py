# ---- Imports ----

import numpy as np
from numpy.typing import ArrayLike

from utils import MU, OMEGA_E, R_EARTH, derivative, rot, skew_to_vct

_F64 = np.float64

# ---- Transformation matrices ----

omega_IE_I = OMEGA_E * np.array([0, 0, 1], dtype=_F64)
omega_IE_E = omega_IE_I


def M_EI(t: float):
    """
    Transform from ECI to ECEF.
    """
    return rot(OMEGA_E * t, [0, 0, 1])


def M_OE(WGS_pos: ArrayLike):
    """
    Transform from ECEF to NED (v_ned = M_OE @ v_ecef).

    Expects WGS_pos = [lat, lon, r] with WGS84 geodetic lat/lon (radians).
    """
    WGS_pos = np.asarray(WGS_pos, dtype=_F64)

    lat, lon = tuple(WGS_pos[:-1])

    return rot(-(lat + np.pi / 2), [0, 1, 0]) @ rot(lon, [0, 0, 1])


# Jacobian matrix (3x3x3) for M_OE with respect to [lat, lon, r]
dM_OE = derivative(M_OE)


def M_BO(attitude_vct: ArrayLike):
    """
    Transform from ECEF to NED.
    """
    attitude_vct = np.asarray(attitude_vct, dtype=_F64)

    yaw, pitch, roll = tuple(attitude_vct)

    return rot(roll, [1, 0, 0]) @ rot(pitch, [0, 1, 0]) @ rot(yaw, [0, 0, 1])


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


dto_WGS = derivative(to_WGS)


def to_WGS_rates(coords: ArrayLike, speeds: ArrayLike):
    """
    Computes WGS rates using ECEF coordinates and ECEF speeds.
    """
    coords = np.asarray(coords, dtype=_F64)
    speeds = np.asarray(speeds, dtype=_F64)

    return dto_WGS(coords) @ speeds


def omega_OB_B_from_euler_attitude_mat(attitude_vct: ArrayLike):
    """
    Transformation matrix to convert the Euler attitude vector `[yaw, pitch, roll]` to `omega_OB_B`.
    """

    attitude_vct = np.asarray(attitude_vct, dtype=_F64)
    pitch, roll = tuple(attitude_vct[1:])

    sr = np.sin(roll)
    cr = np.cos(roll)
    sp = np.sin(pitch)
    cp = np.cos(pitch)

    return np.array(
        [
            [-sp, 0, 1],
            [cp * sr, cr, 0],
            [cp * cr, -sr, 0],
        ],
        dtype=_F64,
    )


# ---- Attitude kinematics ----


def attitude_rate(state, t: float):
    """
    Computes the attitude rate using the external torque applied on the body and the relative motion of the NED frame with respect to the ECI frame.

    Params:
        `state`: `ArrayLike` - `[omega_IB_B, current_attitude, current_WGS_pos, current_WGS_rate]`
    """

    state = np.vstack([np.asarray(s, dtype=_F64) for s in state])

    omega_IB_B = state[0]
    current_attitude = state[1]
    current_WGS_pos = state[2]
    current_WGS_rate = state[3]

    m_ei = M_EI(t)
    m_oe = M_OE(current_WGS_pos)
    m_bo = M_BO(current_attitude)
    m_eo_dot = np.einsum("ijk,i->kj", dM_OE(current_WGS_pos), current_WGS_rate)

    m_oi = m_oe @ m_ei

    omega_IE_O = m_oi @ omega_IE_I

    omega_EO_O = skew_to_vct(m_oe @ m_eo_dot)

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

        self.M_IP = (
            rot(self.RAAN, [0, 0, 1])
            @ rot(self.INC, [1, 0, 0])
            @ rot(self.AOP, [0, 0, 1])
        )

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
