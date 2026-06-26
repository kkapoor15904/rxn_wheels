"""Compare NED roll rate over one orbit for two RW setpoint scenarios."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from attitude_visuals import _F64, AttitudeSimulation, ned_attitude_rates_from_frame

H_MIN_KM = 500.0
H_MAX_KM = 1400.0
RAAN_DEG = 0.0
AOP_DEG = 0.0
INC_DEG = 0.0

SCENARIOS = {
    "all_zero": np.array([0.0, 0.0, 0.0], dtype=_F64),
    "wz_10": np.array([0.0, 0.0, 35.0], dtype=_F64),
}

OUTPUT_NPZ = Path(__file__).with_name("roll_rate_comparison.npz")
OUTPUT_PNG = Path(__file__).with_name("roll_rate_comparison.png")


def _ned_roll_rate(t, eci_coords, eci_speed, attitude, omega_ib_b):
    euler_dot = ned_attitude_rates_from_frame(
        t, eci_coords, eci_speed, attitude, omega_ib_b
    )
    return float(euler_dot[2])


def run_scenario(name, setpoint, orbit_cache=None):
    sim = AttitudeSimulation()
    sim.configure_orbit(H_MIN_KM, H_MAX_KM, RAAN_DEG, AOP_DEG, INC_DEG)
    if orbit_cache is not None:
        sim.orbit_cache = orbit_cache
        sim.reset()
    sim.rw_setpoint = np.asarray(setpoint, dtype=_F64)

    t_hist = []
    roll_hist = []
    roll_rate_hist = []
    omega_ib_hist = []

    while True:
        had_cache = sim.has_orbit_cache
        if not sim.step():
            break

        idx = sim.frame_count() - 1
        frame = sim.frame_data(idx)
        attitude = frame["attitude"]
        omega_ib_b = sim.body_rot_state.space.copy()
        roll_rate = _ned_roll_rate(
            frame["t"], frame["eci_coords"], frame["eci_rates"], attitude, omega_ib_b
        )

        t_hist.append(frame["t"])
        roll_hist.append(attitude[2])
        roll_rate_hist.append(roll_rate)
        omega_ib_hist.append(omega_ib_b)

        if orbit_cache is None and not had_cache and sim.has_orbit_cache:
            break

    return {
        "name": name,
        "setpoint": np.asarray(setpoint, dtype=_F64),
        "t": np.asarray(t_hist, dtype=_F64),
        "roll": np.asarray(roll_hist, dtype=_F64),
        "roll_rate": np.asarray(roll_rate_hist, dtype=_F64),
        "omega_ib_b": np.vstack(omega_ib_hist).astype(_F64),
        "orbit_cache": sim.orbit_cache,
    }


def save_results(results, path=OUTPUT_NPZ):
    payload = {
        "h_min_km": H_MIN_KM,
        "h_max_km": H_MAX_KM,
        "raan_deg": RAAN_DEG,
        "aop_deg": AOP_DEG,
        "inc_deg": INC_DEG,
    }
    for result in results:
        prefix = result["name"]
        payload[f"{prefix}__setpoint"] = result["setpoint"]
        payload[f"{prefix}__t"] = result["t"]
        payload[f"{prefix}__roll"] = result["roll"]
        payload[f"{prefix}__roll_rate"] = result["roll_rate"]
        payload[f"{prefix}__omega_ib_b"] = result["omega_ib_b"]
    np.savez_compressed(path, **payload)


def plot_results(results, path=OUTPUT_PNG):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for result in results:
        t = result["t"]
        label = result["name"]
        sp = result["setpoint"]
        axes[0].plot(t, np.degrees(result["roll"]), label=f"{label} (sp={sp})")
        axes[1].plot(t, np.degrees(result["roll_rate"]), label=label)

    axes[0].set_ylabel("Roll (deg)")
    axes[0].set_title(
        f"NED roll over one orbit (h={H_MIN_KM:.0f}–{H_MAX_KM:.0f} km, inc=RAAN=AOP=0°)"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_ylabel("Roll rate (deg/s)")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    print("Running scenario: all_zero", flush=True)
    zero = run_scenario("all_zero", SCENARIOS["all_zero"])
    print(f"  frames={len(zero['t'])}, t_final={zero['t'][-1]:.1f} s", flush=True)

    print("Running scenario: wz_10 (reusing orbit ephemeris)", flush=True)
    wz10 = run_scenario("wz_10", SCENARIOS["wz_10"], orbit_cache=zero["orbit_cache"])
    print(f"  frames={len(wz10['t'])}, t_final={wz10['t'][-1]:.1f} s", flush=True)

    results = [zero, wz10]
    save_results(results)
    plot_results(results)

    for result in results:
        rr = result["roll_rate"]
        print(
            f"{result['name']}: roll_rate std={np.degrees(np.std(rr)):.6f} deg/s, "
            f"range=[{np.degrees(rr.min()):.6f}, {np.degrees(rr.max()):.6f}] deg/s"
        )

    print(f"Saved data: {OUTPUT_NPZ}")
    print(f"Saved plot: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
