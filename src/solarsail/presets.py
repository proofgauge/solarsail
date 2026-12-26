"""Declarative photonic-spaceflight preset table and simulation entry points for solarsail."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .physics import (
    LaserSailResult,
    SailTrajectory,
    characteristic_acceleration,
    integrate_sail,
    lightness_number,
    simulate_laser_sail,
)


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    mode: str  # sail | station | laser
    loading_g_m2: float
    reflectivity: float
    cone_deg: float
    r0_au: float
    target_au: float | None
    max_days: float
    target_name: str
    duration_days: float | None = None  # optional studio/CLI override of flight duration
    laser_power_gw: float = 100.0
    craft_mass_g: float = 1.0
    sail_side_m: float = 4.0
    array_diameter_km: float = 10.0


PRESET_LIST: tuple[Preset, ...] = (
    Preset(
        "earth-to-mars-spiral", "Earth → Mars Photonic Spiral",
        "Outward heliocentric spiral 1.00 → 1.52 AU · optimal 35.26° sail pitch · zero propellant",
        "sail", 32.0, 0.90, 35.26, 1.0, 1.524, 3000.0, "Mars",
    ),
    Preset(
        "mercury-inward-spiral", "Mercury Inward Spiral",
        "Retrograde-pitched braking spiral 1.00 → 0.39 AU · solar flux 6.6× stronger at Mercury",
        "sail", 16.0, 0.90, -35.26, 1.0, 0.387, 3000.0, "Mercury",
    ),
    Preset(
        "venus-aerocapture-sail", "Venus Photonic Transfer",
        "Fast inward photonic transfer 1.00 → 0.72 AU · arrival set up for Venus aerocapture",
        "sail", 22.0, 0.90, -35.26, 1.0, 0.723, 2000.0, "Venus",
    ),
    Preset(
        "sun-l1-pole-sitter", "Sun–Earth Sub-L1 Pole-Sitter",
        "Artificial sub-L1 equilibrium at 0.970 AU · Sun-facing sail · early solar-storm warning",
        "station", 16.5, 0.90, 0.0, 0.970, None, 730.0, "Sub-L1",
    ),
    Preset(
        "jupiter-slingshot-sail", "Jupiter Gossamer Sail Cruise",
        "High-β gossamer sail spiralling outward 1.00 → 5.20 AU toward the Jovian system",
        "sail", 16.0, 0.92, 35.26, 1.0, 5.203, 12000.0, "Jupiter",
    ),
    Preset(
        "starshot-laser-sail", "Breakthrough Starshot Laser Sail",
        "100 GW phased-array laser · 1 g nanocraft on a 4 m sail → 0.20c toward Alpha Centauri",
        "laser", 0.0625, 0.999, 0.0, 1.0, None, 0.0, "Alpha Centauri",
    ),
)
PRESET_KEYS: tuple[str, ...] = tuple(p.key for p in PRESET_LIST)
_BY_KEY = {p.key: p for p in PRESET_LIST}


def get_preset(key: str) -> Preset:
    try:
        return _BY_KEY[key]
    except KeyError:
        raise KeyError(f"unknown preset {key!r}; choose from {', '.join(PRESET_KEYS)}") from None


def list_presets() -> list[Preset]:
    return list(PRESET_LIST)


@dataclass
class MissionResult:
    kind: str  # sail | laser
    sail: SailTrajectory | None = None
    laser: LaserSailResult | None = None
    metrics: dict | None = None


def simulate(
    key: str,
    *,
    loading_g_m2: float | None = None,
    cone_deg: float | None = None,
    reflectivity: float | None = None,
    duration_days: float | None = None,
) -> tuple[Preset, MissionResult]:
    p = get_preset(key)
    over: dict = {}
    if p.mode == "station":
        if loading_g_m2 is not None and (not math.isfinite(loading_g_m2) or loading_g_m2 <= 0):
            raise ValueError("station loading must be positive and finite")
        if reflectivity is not None and not 0 <= reflectivity <= 1:
            raise ValueError("station reflectivity must be in 0..1")
    if loading_g_m2 is not None and p.mode != "laser":
        over["loading_g_m2"] = float(loading_g_m2)
    if cone_deg is not None and p.mode == "sail":
        over["cone_deg"] = float(cone_deg)
    if reflectivity is not None:
        over["reflectivity"] = min(max(float(reflectivity), 0.0), 1.0)
    if duration_days is not None:
        over["duration_days"] = float(duration_days)
    p = replace(p, **over)

    if p.mode == "laser":
        power = p.laser_power_gw
        laser = simulate_laser_sail(power_gw=power, mass_g=p.craft_mass_g, sail_side_m=p.sail_side_m,
                                    reflectivity=p.reflectivity, array_diameter_km=p.array_diameter_km)
        lm = laser.metrics
        metrics = {
            "mode": "laser",
            "lightness_beta": None,
            "sail_loading_g_m2": lm["sail_loading_g_m2"],
            "reflectivity": p.reflectivity,
            "cone_angle_deg": 0.0,
            "characteristic_acceleration_mm_s2": lm["peak_g"] * 9.80665 * 1000.0,
            "flight_time_days": lm["transit_years"] * 365.25,
            "transit_years": lm["transit_years"],
            "peak_speed_fraction_c": lm["final_beta"],
            "peak_speed_km_s": lm["final_beta"] * 299_792.458,
            "lorentz_gamma": lm["final_gamma"],
            "peak_g_load": lm["peak_g"],
            "laser_power_gw": power,
            "accel_time_s": lm["accel_time_s"],
            "accel_distance_au": lm["accel_distance_au"],
            "final_radius_au": None,
            "equivalent_delta_v_km_s": lm["final_beta"] * 299_792.458,
            "propellant_kg": 0.0,
        }
        return p, MissionResult("laser", laser=laser, metrics=metrics)

    if p.duration_days is not None and (not math.isfinite(p.duration_days) or p.duration_days <= 0):
        raise ValueError("duration must be a positive number of days")
    beta = lightness_number(p.loading_g_m2, p.reflectivity)
    station = p.mode == "station"
    if station:
        if not 0 <= beta < 1:
            raise ValueError("solar co-rotation requires 0 <= beta < 1")
        # Match Earth's orbital angular speed under reduced solar gravity.
        radius = (1 - beta) ** (1 / 3)
        p = replace(p, r0_au=radius, title="Sun-facing co-rotating sail",
                    tagline=f"Earth angular speed · {radius:.6f} AU · two-body model")
    max_days = p.max_days
    target = p.target_au
    if p.duration_days is not None and p.duration_days > 0:
        max_days = p.duration_days
        target = None if not station else target
    traj = integrate_sail(beta, p.cone_deg, r0_au=p.r0_au, target_au=target, max_days=max_days,
                          station_keep=station)
    tm = traj.metrics
    t_days = tm["t_end_days"]
    metrics = {
        "mode": p.mode,
        "lightness_beta": beta,
        "sail_loading_g_m2": p.loading_g_m2,
        "reflectivity": p.reflectivity,
        "cone_angle_deg": p.cone_deg,
        "characteristic_acceleration_mm_s2": characteristic_acceleration(p.loading_g_m2, p.reflectivity) * 1000.0,
        "flight_time_days": t_days,
        "flight_time_years": t_days / 365.25,
        "peak_speed_km_s": tm["peak_speed_km_s"],
        "start_radius_au": p.r0_au,
        "final_radius_au": tm["r_end_au"],
        "min_radius_au": tm["min_radius_au"],
        "max_radius_au": tm["max_radius_au"],
        "semi_major_axis_start_au": tm["a_start_au"],
        "semi_major_axis_end_au": tm["a_end_au"] if math.isfinite(tm["a_end_au"]) else None,
        "eccentricity_end": tm["e_end"],
        "target_radius_au": p.target_au,
        "reached_target": tm["reached_target"] if p.duration_days is None else None,
        "equivalent_delta_v_km_s": traj.srp_impulse_km_s,
        "revolutions": tm["revolutions"],
        "propellant_kg": 0.0,
    }
    return p, MissionResult("sail", sail=traj, metrics=metrics)


def telemetry(p: Preset, res: MissionResult) -> dict:
    out = {"preset": p.key, "title": p.title}
    for k, v in (res.metrics or {}).items():
        out[k] = round(v, 6) if isinstance(v, float) else v
    return out


def analysis_json(p: Preset, res: MissionResult) -> dict:
    out = telemetry(p, res)
    if res.sail is not None:
        tr = res.sail
        indices = np.linspace(0, len(tr.t_days) - 1, min(len(tr.t_days), 200), dtype=int)
        out["trajectory"] = [
            {"t_days": round(float(tr.t_days[i]), 6), "x_au": round(float(tr.pos[i, 0]), 6),
             "y_au": round(float(tr.pos[i, 1]), 6), "radius_au": round(float(tr.radius_au[i]), 6),
             "speed_km_s": round(float(tr.speed_km_s[i]), 4)}
            for i in indices
        ]
    if res.laser is not None:
        ls = res.laser
        step = max(1, len(ls.t_s) // 200)
        out["acceleration_profile"] = [
            {"t_s": round(float(ls.t_s[i]), 3), "distance_km": round(float(ls.dist_m[i]) / 1000.0, 1),
             "beta_c": round(float(ls.beta_v[i]), 6), "gamma": round(float(ls.gamma[i]), 6),
             "accel_g": round(float(ls.accel_g[i]), 2)}
            for i in range(0, len(ls.t_s), step)
        ]
    return out


__all__ = [
    "PRESET_KEYS", "PRESET_LIST", "MissionResult", "Preset", "analysis_json", "get_preset", "list_presets",
    "simulate", "telemetry",
]
