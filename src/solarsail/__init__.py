"""solarsail: photonic solar-sail and relativistic laser-sail trajectory simulator."""

from .physics import (
    OPTIMAL_CONE_DEG,
    LaserSailResult,
    SailTrajectory,
    characteristic_acceleration,
    integrate_sail,
    lightness_number,
    simulate_laser_sail,
    tangential_factor,
)
from .presets import (
    PRESET_KEYS,
    PRESET_LIST,
    MissionResult,
    Preset,
    analysis_json,
    get_preset,
    list_presets,
    simulate,
)

__version__ = "1.0.0"
__all__ = [
    "OPTIMAL_CONE_DEG", "PRESET_KEYS", "PRESET_LIST", "LaserSailResult", "MissionResult", "Preset",
    "SailTrajectory", "analysis_json", "characteristic_acceleration", "get_preset", "integrate_sail",
    "lightness_number", "list_presets", "simulate", "simulate_laser_sail", "tangential_factor",
]
