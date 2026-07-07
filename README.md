# rxn_wheels

Simulation and visualization of satellite **orbital mechanics**, **attitude dynamics**, and **reaction-wheel control**.

The project models a spacecraft in Earth orbit (ECI / ECEF / NED frames), integrates rigid-body attitude on SO(3), and drives reaction wheels with PID motor control. Use the 3D orbit viewer to inspect pre-computed trajectories, or the tuning scripts to iterate on wheel and attitude controller gains in isolation.

## What’s in the repo

| File | Role |
|------|------|
| `attitude_visuals.py` | **Main orbit/attitude viewer** — pre-computed ECI orbit, NED/body axes, Earth sphere, PySide6 playback GUI |
| `visuals.py` | **Reaction-wheel tuning GUI** — live RW PID sim, spinning cube (separate from orbit viewer) |
| `tuning.py` | RW motor PID simulation + matplotlib tuning plots |
| `tuning_total.py` | Whole-attitude cascade tuner (separate outer angle/rate PIDs → wheel rates → inner RW PID); **PySide6 GUI streams plots live** |
| `core.py` | Orbital state, attitude kinematics, frame transforms, RW state classes |
| `utils.py` | Constants, `rot()`, integrators, PID, numerical Jacobians |

## Getting started (`.venv`)

Create and activate a virtual environment in the project root, then install dependencies:

```bash
cd rxn_wheels
python3 -m venv .venv
source .venv/bin/activate    # macOS / Linux
# .venv\Scripts\activate     # Windows (PowerShell / cmd)

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Requires **Python 3.10+** (developed with 3.14). The `.venv` directory is gitignored.

## Running

With the virtual environment activated:

```bash
# 3D orbit + attitude playback
python attitude_visuals.py

# Detumble mode (magnetorquer B-dot + body +Z aligned to NED Down)
python attitude_visuals.py --detumble

# Reaction-wheel PID GUI
python visuals.py

# RW motor gain tuning (matplotlib)
python tuning.py

# Whole-attitude cascade tuning (PySide6 GUI streams simulation; --matplotlib for batch plots)
python tuning_total.py
```

---

## Project reference

Living reference for agents and developers. Read this before re-deriving conventions from scratch.

### Physical constants (`utils.py`)

All simulation math uses **`np.float64`** in `core.py` (`_F64`). Cast to **`float32`** only at the VisPy/GPU boundary.

| Symbol | Value | Meaning |
|--------|-------|---------|
| `R_EARTH` | 6378 km | Earth radius |
| `MU` | 398600 km³/s² | Gravitational parameter |
| `OMEGA_E` | 2π / 86400 s | Earth spin rate (ECI z) |
| `T_EARTH` | 86400 s | Sidereal day scale |

---

### Coordinate frames

Naming used throughout `core.py` and the viewer:

| Frame | Code letter | Notes |
|-------|-------------|-------|
| **ECI** (inertial) | `I` | Fixed in space; Earth rotation handled by `M_EI(t)` |
| **ECEF** | `E` | Earth-fixed, rotates with planet |
| **NED** (local orbital) | `O` | North-East-Down at satellite; not true geodetic altitude model |
| **Body** | `B` | Spacecraft body axes |

#### Transform conventions (critical)

Vectors transform as **`v_dest = M @ v_src`** (column vectors).

| Function | Maps | Definition |
|----------|------|------------|
| `M_EI(t)` | I → E | `rot(OMEGA_E * t, [0,0,1])` |
| `M_OE(wgs)` | E → O (NED) | See WGS84 section |
| `M_BO(attitude)` | O → B | ZYX Euler: `rot(roll,X) @ rot(pitch,Y) @ rot(yaw,Z)` |
| `m_oi` | I → O | `M_OE(wgs) @ M_EI(t)` |
| `m_bo` | O → B | `M_BO(attitude)` |

**Body basis in ECI** (columns = body x,y,z expressed in ECI):

```text
R_BI = (m_bo @ m_oi).T
R_IB = m_bo @ m_oi          # maps inertial → body
```

Visualization uses `R_BI` (stored as `r_ib` in sim history; `body_to_eci_matrix` returns `r_ib.T`).

#### WGS84 geodetic (`to_WGS`)

Returns **`[lat, lon, r]`** in radians + meters:

```python
lat = arctan2(z, sqrt(x² + y²))   # geodetic latitude
lon = arctan2(y, x)               # geodetic longitude
r   = ||r||
```

Altitude: `h = r - R_EARTH`.

`M_OE` expects this ordering:

```python
rot(-(lat + π/2), Y) @ rot(lon, Z)
```

**Historical pitfall:** An older version swapped lat/lon names and used `norm²` in the second `arctan2` denominator. That broke NED alignment at non-zero inclination. Current code uses standard WGS84 names and `sqrt(x² + y²)` without squaring.

`dto_WGS` / `dM_OE` are autodiff Jacobians via `utils.derivative()` (central differences).

---

### Attitude kinematics (`attitude_rate`)

Euler attitude vector: **`[roll, pitch, yaw]`** radians, relative to **NED frame O**.

Input state: `[omega_IB_B, attitude, WGS_pos, WGS_rate]`.

```text
omega_IO_O = m_oi @ omega_IE_I + skew_to_vct(m_oe @ m_eo_dot)
omega_IO_B = m_bo @ omega_IO_O
omega_OB_B = omega_IB_B - omega_IO_B
euler_dot  = solve(E(attitude), omega_OB_B)   # [roll_rate, pitch_rate, yaw_rate]
```

`E` is `omega_OB_B_from_euler_attitude_mat` (3×3 Euler-rate matrix) with
`omega_OB_B = E @ euler_dot`.

**Initial attitude:** `attitude0 = [0, 0, 0]` → body frame aligned with NED at t = 0.

**Do not integrate attitude by adding Euler angles.** That caused ~180° spurious inertial roll mid-orbit. Correct approach (used in `run_simulation`):

1. Track **`R_IB`** (3×3, inertial → body).
2. Initialize: `R_IB = M_BO(attitude0) @ m_oi(t=0)`.
3. Each step, if `omega_IB_B ≠ 0`: `R_IB ← Rotation.from_rotvec(ω_IB_B * dt) @ R_IB`.
4. If `omega_IB_B = 0`: **`R_IB` stays constant** (body inertially fixed).
5. NED Euler for HUD: `R_BO = R_IB @ m_oi.T` → `euler_zyx_from_matrix(R_BO)` → `[roll, pitch, yaw]`.

`attitude_rate()` remains valid for future closed-loop sims with reaction wheels; use rotation-matrix/quaternion integration on SO(3), not `attitude += euler_dot * dt`.

---

### Orbital mechanics (`BodyPositionState`)

Orbital elements in perifocal frame `P`, mapped to ECI via `M_IP = rot(RAAN,Z) @ rot(INC,X) @ rot(AOP,Z)`.

State `space` is 2×2:

```text
space[0] = [r, r_dot]
space[1] = [nu, nu_dot]     # true anomaly and rate
```

- `r_I()` — position in ECI  
- `v_I()` — inertial velocity in ECI (use for HUD `|v|`, not `v_E_I`)  
- `v_E_I()` — velocity relative to ECEF, still expressed in ECI components  

**Current viewer defaults** (`run_simulation`):

```python
h_min = 500 km
h_max = 36000 km
INC   = 62.5°
dt    = 60 s
t_final = one orbital period (2π √(a³/μ))
```

Circular orbit when `h_min == h_max`; elliptical otherwise.

---

### Body rotation (`BodyInertialRotationState`)

- State: `omega_IB_B` (3-vector, rad/s in body frame).
- `attitude0 = [0,0,0]`.
- Default sim: `omega_IB_B = 0` throughout (no external torque).
- `derivative(ext_torque)` — Euler rigid-body with diagonal inertia `J`.

---

### Reaction wheels (`ReactionWheelStates`)

Planned closed-loop flow (see comment block at bottom of `core.py`):

1. Orbit → WGS → WGS rates  
2. Integrate `omega_IB_B` from external torque  
3. `attitude_rate` → attitude  
4. PID → PWM → `ReactionWheelStates` → `torque_B` → back to step 2  

`tuning.py` / `visuals.py` / `tuning_total.py` implement RW motor and attitude control sims (full closed loop in orbit viewer is in progress).

---

### Numerical integration (`utils.py`)

| Function | Use |
|----------|-----|
| `class_rk85_step` | **Preferred** — DOP853 (8(5,3)), falls back to RK45 |
| `class_rk45_step` / `rk45_step` | Aliases to rk85 path |
| `class_rk4_step` / `rk4_step` | Legacy; still used in `tuning.py` |

**RK85/RK45 requirement:** State is flattened to 1D for `scipy.integrate` and reshaped after (needed for 2×2 orbital `space`).

`rk4_step` k4 bug was fixed earlier: `f(x + dt*k3, t + dt)` not `t + dt*k3` as time.

---

### Orbit viewer architecture (`attitude_visuals.py`)

#### Pipeline

1. **`run_simulation()`** — pre-compute full history (no real-time physics).
2. Returns dict: `t`, `eci_coords`, `eci_rates`, `attitude`, `r_ib`.
3. **`AttitudeMainWindow`** — PySide6 sidebar + embedded VisPy canvas.
4. **`QTimer`** advances frame index; loops forever while playing.

#### VisPy rendering rules (avoid glitches)

- **Positions in km** (`ECI_METERS_TO_VISPY = 1/1000`) — float32 safe at ~10⁴ km scale.
- **Earth sphere** — static at ECI origin, radius 6378 km, never updated per frame.
- **Row-vector convention** for `MatrixTransform`:

```python
matrix[:3, :3] = (R_BI * axis_half).T   # rotation block
matrix[3, :3]  = pos_km                 # translation in ROW 3, not column 3
```

- `AXIS_VIS_SIZE = 400 km` total axis span.
- `to_vispy_f32()` at GPU boundary only.

#### Frame display

| Mode | Rotation matrix | Behavior |
|------|-----------------|----------|
| NED axes (default) | `ned_to_eci_matrix` = `(M_OE @ M_EI).T` | Tumbles with local horizon |
| Body axes (checkbox) | `r_ib.T` from history | Fixed in inertial space when ω_IB = 0 |

#### Camera

- Default: TurntableCamera, center origin, elev 30°, azim 45°, distance 2.5× max orbit radius.
- **Chase camera:** follows satellite, ~1500 km behind along `−v̂`.
- **Chase off:** resets to default camera (does not reset every frame — user can pan/zoom freely while playing).
- Controls: left-drag rotate, Shift+left pan, scroll zoom.

#### Sidebar controls

- Play / Pause / Stop (Stop → frame 0)
- Timeline scrub slider + `t / t_max` label
- Speed slider 0.1×–4.0× (`BASE_FRAME_MS / speed`)
- Chase camera, body-fixed axes toggle, show/hide Earth
- HUD: `t`, `|r|`, `|v|` (ECI), `[roll, pitch, yaw]` deg

**Detumble mode** (Configuration → Magnetorquers / detumble, or `--detumble`):

- Magnetorquer-only control (reaction wheels disabled).
- High |ω|: B-dot damping (`m ∝ −k ω×B`).
- Low |ω|: blend to nadir hold — body **+Z** aligned with **NED Down** (+Z_O, toward Earth center).
- Initial body rate `[0.1, 0.05, 0.15]` rad/s when detumble is enabled at reset.

---

### `rot()` convention (`utils.py`)

Rodrigues formula, returns **transpose** of naive right-hand rotation matrix:

```python
R = (I + sin(θ) K + (1-cos(θ)) K²).T
```

where `K` is the skew matrix of the axis unit vector. All frame chains use this consistently — do not swap without re-verifying NED alignment (`Down · (−r̂) = 1` around orbit).

---

### Verification checks

**NED alignment** (inclined orbit):

```python
down = M_OE(wgs).T @ [0, 0, 1]
assert abs(down @ (-r_ecef / |r|) - 1) < 1e-10
```

**Inertial body lock** (ω_IB = 0):

```python
# r_ib should be identical every frame
max(np.degrees(arccos((trace(r_ib[0].T @ r_ib[i]) - 1) / 2))) ≈ 0
```

**Circular orbit:** `|r|` and `|v_I|` constant.

---

### Known issues / TODOs

- `ReactionWheelStates.__init__` has `self.R = self.R` (likely bug; not yet fixed).
- Full closed loop (RW torque → attitude → orbit viewer) not fully wired yet.
- `attitude_rate` + Euler integration path in `core.py` comment flow should use SO(3) integration when connected to RW sim.

---

### Dependency stack

- `numpy`, `scipy` (integrate DOP853/RK45, `spatial.transform.Rotation`)
- `PySide6` — orbit viewer GUI
- `vispy` — OpenGL 3D
- `matplotlib` — tuning plots
- `numba` — accelerated attitude/RW integration in `attitude_visuals.py`
- `cartopy` — optional geospatial helpers

Install everything via `pip install -r requirements.txt` inside `.venv`.

---

### File change history (high level)

Issues encountered and fixed during development:

1. VisPy `Label` overlay / grid stretch crashes → pure PySide6 sidebar HUD.
2. Wrong velocity in HUD → use `v_I()` not `v_E_I()`.
3. Axis glitching at ~10⁷ m → render in km, correct matrix layout.
4. WGS lat/lon naming vs `M_OE` slot mismatch + `norm²` bug.
5. Euler attitude addition → spurious body roll; fixed with `R_IB` tracking.
6. Camera reset every frame → only update on chase mode; reset default when chase disabled.
7. RK45 failed on 2D orbital state → flatten/reshape in integrator.
8. Upgraded to DOP853 (rk85) when available.

---

*Last updated: README with `.venv` setup, `tuning_total.py`, and `attitude_visuals.py` naming.*
