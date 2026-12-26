"""Earth synchronization under sunlight pressure in the two-body model."""

import math

import numpy as np
import pytest

from solarsail.physics import AU, DAY, MU_SUN, integrate_sail
from solarsail.presets import simulate


@pytest.mark.parametrize("loading", [8, 16.5, 40, 100])
@pytest.mark.parametrize("reflectivity", [0.0, 0.9, 1.0])
def test_overrides_preserve_longitude_and_balance(loading, reflectivity):
    p, result = simulate("sun-l1-pole-sitter", loading_g_m2=loading, reflectivity=reflectivity)
    trajectory = result.sail
    assert trajectory is not None
    n = math.sqrt(MU_SUN / AU**3)
    # Test each radial direction against the independently propagated Earth.
    phase = trajectory.t_days * DAY * n
    earth = np.column_stack([np.cos(phase), np.sin(phase)])
    np.testing.assert_allclose(trajectory.pos / p.r0_au, earth, atol=1e-13, rtol=0)
    r = p.r0_au * AU
    srp = result.metrics["characteristic_acceleration_mm_s2"] / 1000 * (AU / r)**2
    assert MU_SUN / r**2 - srp == pytest.approx(n**2 * r, rel=1e-13)
    assert trajectory.srp_impulse_km_s == pytest.approx(srp * 730 * DAY / 1000, rel=1e-13)


def test_explicit_station_radius_has_its_own_rate_and_sparse_samples():
    result = integrate_sail(0.25, 0, r0_au=0.5, station_keep=True, max_days=36525,
                            steps_per_day=1000, start_angle_deg=90, samples=3)
    assert len(result.t_days) == 3
    np.testing.assert_allclose(result.pos[0], [0, 0.5], atol=1e-15)
    period_days = 2 * math.pi * math.sqrt((0.5 * AU)**3 / (0.75 * MU_SUN)) / DAY
    assert result.metrics["revolutions"] == pytest.approx(36525 / period_days)
    speed = 2 * math.pi * 0.5 / period_days
    np.testing.assert_allclose(result.vel[0], [-speed, 0], atol=1e-15)


@pytest.mark.parametrize("kw", [
    {"loading_g_m2": 1}, {"loading_g_m2": np.inf}, {"loading_g_m2": 5e-324},
    {"reflectivity": np.nan}, {"reflectivity": 1.01}, {"reflectivity": -0.1},
])
def test_unsupported_sun_facing_equilibrium(kw):
    with pytest.raises(ValueError):
        simulate("sun-l1-pole-sitter", **kw)
