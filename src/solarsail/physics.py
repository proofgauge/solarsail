"""Photonic solar-sail orbital dynamics and relativistic laser-sail acceleration for solarsail."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

AU = 1.495978707e11  # m
MU_SUN = 1.32712440018e20  # m^3 / s^2
C_LIGHT = 299_792_458.0  # m/s
SOLAR_FLUX_1AU = 1361.0  # W / m^2
G0 = 9.80665  # m/s^2
DAY = 86_400.0
YEAR = 365.25 * DAY
LY = 9.4607304725808e15  # m
ALPHA_CEN_LY = 4.37
OPTIMAL_CONE_DEG = math.degrees(math.atan(1.0 / math.sqrt(2.0)))  # 35.264...
G_SUN_1AU = MU_SUN / AU**2  # m/s^2
EARTH_RATE = math.sqrt(MU_SUN / AU**3) * DAY  # rad/day on a circular 1 AU orbit

PLANETS = {  # name: (semi-major axis AU, display colour)
    "Mercury": (0.387, (180, 170, 160)),
    "Venus": (0.723, (235, 200, 140)),
    "Earth": (1.000, (90, 160, 255)),
    "Mars": (1.524, (235, 110, 80)),
    "Jupiter": (5.203, (220, 180, 140)),
}


def characteristic_acceleration(loading_g_m2: float, reflectivity: float = 0.9) -> float:
    """Characteristic acceleration a_c (m/s^2) at 1 AU, normal incidence.

    a_c = (1 + eta) * S0 / (c * sigma), sigma = sail loading (areal density).
    """
    sigma = loading_g_m2 / 1000.0
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sail loading must be finite and positive in SI units")
    return (1.0 + reflectivity) * SOLAR_FLUX_1AU / (C_LIGHT * sigma)


def lightness_number(loading_g_m2: float, reflectivity: float = 0.9) -> float:
    """Lightness number beta = a_c / g_sun(1 AU)."""
    return characteristic_acceleration(loading_g_m2, reflectivity) / G_SUN_1AU


def tangential_factor(cone_deg: float) -> float:
    """Tangential SRP factor cos^2(alpha) * sin(alpha); maximal at 35.26 deg."""
    a = math.radians(cone_deg)
    return math.cos(a) ** 2 * math.sin(a)


def srp_acceleration(pos: np.ndarray, vel: np.ndarray, beta: float, cone_deg: float) -> np.ndarray:
    """Solar-radiation-pressure acceleration (AU/day^2) for a flat ideal sail.

    The sail normal is tilted from the Sun-line by the cone angle alpha toward the
    prograde (cone_deg > 0) or retrograde (cone_deg < 0) direction, in the orbital plane.
    """
    r = float(np.linalg.norm(pos))
    r_hat = pos / r
    # orbital angular momentum sign defines prograde
    h = pos[0] * vel[1] - pos[1] * vel[0]
    sgn = 1.0 if h >= 0 else -1.0
    t_hat = sgn * np.array([-r_hat[1], r_hat[0]])
    a = math.radians(cone_deg)
    n_hat = math.cos(a) * r_hat + math.sin(a) * t_hat
    mu_au = MU_SUN / AU**3 * DAY**2  # AU^3 / day^2
    mag = beta * mu_au / r**2 * max(0.0, math.cos(a)) ** 2
    return mag * n_hat


def _deriv(state: np.ndarray, beta: float, cone_deg: float) -> np.ndarray:
    pos, vel = state[:2], state[2:]
    r = float(np.linalg.norm(pos))
    mu_au = MU_SUN / AU**3 * DAY**2
    srp = srp_acceleration(pos, vel, beta, cone_deg)
    acc = -mu_au * pos / r**3 + srp
    return np.concatenate([vel, acc, [np.linalg.norm(srp)]])


def elements(pos: np.ndarray, vel: np.ndarray, beta: float = 0.0) -> tuple[float, float]:
    """Osculating semi-major axis (AU) and eccentricity under the effective mu*(1-beta) (approx)."""
    r = float(np.linalg.norm(pos))
    v2 = float(np.dot(vel, vel))
    if not 0 <= beta < 1:
        raise ValueError("bound effective gravity requires 0 <= beta < 1")
    mu_au = MU_SUN / AU**3 * DAY**2 * (1 - beta)
    eps = v2 / 2 - mu_au / r
    a = -mu_au / (2 * eps) if eps < 0 else math.inf
    e_vec_term = (v2 - mu_au / r) * pos - np.dot(pos, vel) * vel
    e = float(np.linalg.norm(e_vec_term)) / mu_au
    return a, e


@dataclass
class SailTrajectory:
    t_days: np.ndarray
    pos: np.ndarray  # (N, 2) AU
    vel: np.ndarray  # (N, 2) AU / day
    radius_au: np.ndarray
    speed_km_s: np.ndarray
    cone_deg: np.ndarray
    normals: np.ndarray  # (N, 2) unit sail normals
    srp_impulse_km_s: float
    beta: float
    metrics: dict = field(default_factory=dict)


def _circular_station(
    beta: float, radius: float, angle: float, days: float, steps_per_day: float, samples: int,
) -> SailTrajectory:
    """Exact two-body solution for an always radial, constant-lightness sail."""
    mu = EARTH_RATE**2
    rate = math.sqrt(mu * (1 - beta) / radius**3)
    # Limit memory by the requested preview length, independent of orbit count.
    intervals = days * steps_per_day
    count = samples if intervals >= samples else max(2, math.ceil(intervals) + 1)
    times = np.linspace(0, days, count)
    phase = angle + rate * times
    radial = np.column_stack([np.cos(phase), np.sin(phase)])
    tangent = np.column_stack([-radial[:, 1], radial[:, 0]])
    scale = AU / 1000 / DAY
    speed = radius * rate
    impulse = beta * mu / radius**2 * days * scale
    return SailTrajectory(
        t_days=times, pos=radius * radial, vel=speed * tangent,
        radius_au=np.full(count, radius), speed_km_s=np.full(count, speed * scale),
        cone_deg=np.zeros(count), normals=radial, srp_impulse_km_s=impulse, beta=beta,
        metrics={
            "a_start_au": radius, "a_end_au": radius, "e_end": 0.0,
            "r_end_au": radius, "t_end_days": days,
            "min_radius_au": radius, "max_radius_au": radius,
            "peak_speed_km_s": speed * scale, "revolutions": rate * days / (2 * math.pi),
            "reached_target": True,
        },
    )


def integrate_sail(
    beta: float,
    cone_deg: float,
    *,
    r0_au: float = 1.0,
    target_au: float | None = None,
    max_days: float = 1000.0,
    steps_per_day: float = 4.0,
    samples: int = 900,
    station_keep: bool = False,
    start_angle_deg: float = 0.0,
) -> SailTrajectory:
    """RK4-integrate a heliocentric sail trajectory (2D ecliptic plane).

    Starts on a circular orbit at r0_au. Stops when the radius crosses target_au
    (direction inferred from start vs target) or max_days elapse. In station_keep
    mode the Sun-facing circular orbit has an exact solution for the supplied
    radius. It co-rotates with Earth only when r0_au**3 = 1 - beta.
    """
    mu_au = MU_SUN / AU**3 * DAY**2
    if not np.isfinite([beta, cone_deg, r0_au, max_days, steps_per_day, start_angle_deg]).all():
        raise ValueError("sail inputs must be finite")
    if min(r0_au, steps_per_day, max_days) <= 0 or samples < 2 or beta < 0:
        raise ValueError("need positive radius, duration and step rate, beta >= 0 and samples >= 2")
    if target_au is not None and (not math.isfinite(target_au) or target_au <= 0):
        raise ValueError("target radius must be positive and finite")
    if station_keep and (beta >= 1 or cone_deg != 0):
        raise ValueError("a circular station orbit requires beta < 1 and a Sun-facing sail")
    th0 = math.radians(start_angle_deg)
    if station_keep:
        try:
            with np.errstate(over="raise", invalid="raise"):
                trajectory = _circular_station(beta, r0_au, th0, max_days, steps_per_day, samples)
        except ArithmeticError as exc:
            raise ValueError("station parameters exceed numeric range") from exc
        if not math.isfinite(trajectory.srp_impulse_km_s):
            raise ValueError("station impulse exceeds numeric range")
        return trajectory
    v_circ = math.sqrt(mu_au / r0_au)
    state = np.array([r0_au * math.cos(th0), r0_au * math.sin(th0),
                      -v_circ * math.sin(th0), v_circ * math.cos(th0)])
    dt = 1.0 / steps_per_day
    n_steps = int(math.ceil(max_days / dt))
    outward = target_au is None or target_au >= r0_au
    ts, states = [0.0], [state.copy()]
    impulse = 0.0
    km_per_au_day = AU / 1000.0 / DAY

    def step(dt_days: float) -> tuple[np.ndarray, float]:
        # Integrate the scalar impulse at the same RK4 stages as the state.
        k1 = _deriv(state, beta, cone_deg)
        k2 = _deriv(state + 0.5 * dt_days * k1[:4], beta, cone_deg)
        k3 = _deriv(state + 0.5 * dt_days * k2[:4], beta, cone_deg)
        k4 = _deriv(state + dt_days * k3[:4], beta, cone_deg)
        delta = dt_days / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return state + delta[:4], float(delta[4]) * km_per_au_day

    reached = target_au == r0_au
    for i in range(n_steps):
        if reached:
            break
        end = min(max_days, (i + 1) * dt)
        h = end - ts[-1]
        if h <= 0:
            break
        new, dv = step(h)
        if target_au is not None:
            direction = 1 if outward else -1
            if direction * (np.linalg.norm(new[:2]) - target_au) >= 0:
                lo, hi = 0.0, h
                for _ in range(40):
                    mid = (lo + hi) / 2
                    trial, _ = step(mid)
                    if direction * (np.linalg.norm(trial[:2]) - target_au) >= 0:
                        hi = mid
                    else:
                        lo = mid
                new, dv = step(hi)
                end = ts[-1] + hi
                reached = True
        state = new
        impulse += dv
        ts.append(end)
        states.append(state)
    ts_a = np.array(ts)
    st = np.array(states)
    idx = np.unique(np.linspace(0, len(ts_a) - 1, min(samples, len(ts_a))).astype(int))
    pos, vel = st[idx, :2], st[idx, 2:]
    radius = np.linalg.norm(pos, axis=1)
    speed = np.linalg.norm(vel, axis=1) * km_per_au_day
    normals = np.zeros_like(pos)
    for j in range(len(pos)):
        r_hat = pos[j] / radius[j]
        h = pos[j, 0] * vel[j, 1] - pos[j, 1] * vel[j, 0]
        sgn = 1.0 if h >= 0 else -1.0
        t_hat = sgn * np.array([-r_hat[1], r_hat[0]])
        a = math.radians(cone_deg)
        normals[j] = math.cos(a) * r_hat + math.sin(a) * t_hat
    # full-resolution semi-major axis
    a0, _ = elements(st[0, :2], st[0, 2:])
    a1, e1 = elements(st[-1, :2], st[-1, 2:])
    radii = np.linalg.norm(st[:, :2], axis=1)
    angles = np.unwrap(np.arctan2(st[:, 1], st[:, 0]))
    traj = SailTrajectory(ts_a[idx], pos, vel, radius, speed, np.full(len(idx), cone_deg), normals, impulse, beta)
    traj.metrics = {"a_start_au": a0, "a_end_au": a1, "e_end": e1,
                    "r_end_au": float(np.linalg.norm(st[-1, :2])), "t_end_days": float(ts_a[-1]),
                    "min_radius_au": float(radii.min()), "max_radius_au": float(radii.max()),
                    "peak_speed_km_s": float(np.linalg.norm(st[:, 2:], axis=1).max()) * km_per_au_day,
                    "revolutions": float(abs(angles[-1] - angles[0]) / (2 * math.pi)),
                    "reached_target": bool(target_au is None or reached)}
    return traj


# --------------------------------------------------------------------------------------
# Relativistic laser sail (Breakthrough Starshot)
# --------------------------------------------------------------------------------------
@dataclass
class LaserSailResult:
    t_s: np.ndarray
    dist_m: np.ndarray
    beta_v: np.ndarray  # v / c
    gamma: np.ndarray
    accel_g: np.ndarray
    beam_fraction: np.ndarray
    metrics: dict = field(default_factory=dict)


def laser_sail_accel(beta_v: float, power_w: float, mass_kg: float, reflectivity: float,
                     fraction: float) -> float:
    """Coordinate acceleration dv/dt (m/s^2) of a laser-driven sail (McInnes / Marx)."""
    b = min(max(beta_v, 0.0), 0.999999)
    gamma = 1.0 / math.sqrt(1.0 - b * b)
    num = (1.0 - b) * (1.0 + reflectivity * (1.0 - b) / (1.0 + b))
    den = (1.0 + b) * (1.0 + reflectivity)
    return (1.0 + reflectivity) * power_w * fraction / (mass_kg * C_LIGHT) * num / den / gamma**3


def simulate_laser_sail(
    power_gw: float = 100.0,
    mass_g: float = 1.0,
    sail_side_m: float = 4.0,
    reflectivity: float = 0.999,
    wavelength_um: float = 1.06,
    array_diameter_km: float = 10.0,
    max_time_s: float = 3600.0,
    target_beta: float | None = 0.20,
    samples: int = 600,
) -> LaserSailResult:
    """Integrate the beamed acceleration; the array is switched off at target_beta (0.20c cruise)."""
    """Accelerate a Starshot nanocraft with a diffraction-limited phased-array laser beam."""
    power = power_gw * 1e9
    mass = mass_g / 1000.0
    lam = wavelength_um * 1e-6
    d_arr = array_diameter_km * 1000.0
    z_focus = sail_side_m * d_arr / (2.44 * lam)  # distance where the Airy spot equals the sail

    def frac(z: float) -> float:
        if z <= z_focus:
            return 1.0
        return (z_focus / z) ** 2

    def deriv(s: np.ndarray) -> np.ndarray:
        z, b = s
        f = frac(z)
        return np.array([b * C_LIGHT, laser_sail_accel(b, power, mass, reflectivity, f) / C_LIGHT])

    dt = 0.05
    s = np.array([1.0e7, 0.0])  # start 10,000 km from the array
    t = 0.0
    rec = [(0.0, s[0], s[1], frac(s[0]), laser_sail_accel(s[1], power, mass, reflectivity, frac(s[0])))]
    n = int(max_time_s / dt)
    for _ in range(n):
        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        f = frac(s[0])
        rec.append((t, s[0], s[1], f, laser_sail_accel(s[1], power, mass, reflectivity, f)))
        if f < 1e-4 and t > 60:
            break
        if target_beta is not None and s[1] >= target_beta:
            break
    arr = np.array(rec)
    idx = np.unique(np.linspace(0, len(arr) - 1, min(samples, len(arr))).astype(int))
    b = arr[idx, 2]
    gamma = 1.0 / np.sqrt(1.0 - b**2)
    res = LaserSailResult(arr[idx, 0], arr[idx, 1], b, gamma, arr[idx, 4] / G0, arr[idx, 3])
    b_final = float(arr[-1, 2])
    dist_ac = ALPHA_CEN_LY * LY
    # acceleration phase is negligible in distance; cruise at final speed
    transit_years = dist_ac / (b_final * C_LIGHT) / YEAR if b_final > 0 else math.inf
    res.metrics = {
        "final_beta": b_final,
        "final_speed_fraction_c": b_final,
        "final_gamma": 1.0 / math.sqrt(1 - b_final**2),
        "peak_g": float(np.max(arr[:, 4]) / G0),
        "accel_time_s": float(arr[-1, 0]),
        "accel_distance_au": float(arr[-1, 1] / AU),
        "transit_years": transit_years,
        "focus_range_au": z_focus / AU,
        "power_gw": power_gw,
        "mass_g": mass_g,
        "sail_side_m": sail_side_m,
        "sail_loading_g_m2": mass_g / sail_side_m**2,
        "propellant_kg": 0.0,
    }
    return res


__all__ = [
    "ALPHA_CEN_LY", "AU", "C_LIGHT", "DAY", "G0", "G_SUN_1AU", "LY", "MU_SUN", "OPTIMAL_CONE_DEG",
    "PLANETS", "SOLAR_FLUX_1AU", "YEAR", "LaserSailResult", "SailTrajectory", "characteristic_acceleration",
    "elements", "integrate_sail", "laser_sail_accel", "lightness_number", "simulate_laser_sail",
    "srp_acceleration", "tangential_factor",
]
