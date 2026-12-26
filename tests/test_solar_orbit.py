"""Solar pressure checks against circular motion and independently sampled crossings."""

import math

import numpy as np
import pytest

from solarsail.physics import AU, DAY, MU_SUN, integrate_sail
from solarsail.presets import analysis_json, simulate


@pytest.mark.parametrize("days", [.01, .25, 20.01, 80.03])
def test_exact_duration_and_circular_station(days):
    radius = .97
    beta = 1 - radius**3
    result = integrate_sail(beta, 0., r0_au=radius, station_keep=True, max_days=days)
    assert result.t_days[-1] == days
    assert np.all(np.diff(result.t_days) > 0)
    angle = math.sqrt(MU_SUN / AU**3) * DAY * days
    expected = radius * np.array([math.cos(angle), math.sin(angle)])
    np.testing.assert_allclose(result.pos[-1], expected, atol=1e-10, rtol=0)
    assert result.metrics["e_end"] < 1e-10
    assert result.metrics["a_end_au"] == pytest.approx(radius, abs=1e-10)
    impulse = beta * MU_SUN / (radius*AU)**2 * days * DAY / 1000
    assert result.srp_impulse_km_s == pytest.approx(impulse, rel=1e-10)


@pytest.mark.parametrize("cone,target", [(35, 1.05), (-35, .95)])
def test_crossing_is_stable_to_step_refinement(cone, target):
    runs = [integrate_sail(.09, cone, target_au=target, steps_per_day=n) for n in (2, 8)]
    for run in runs:
        assert run.metrics["reached_target"]
        assert run.radius_au[-1] == pytest.approx(target, abs=1e-12)
    assert runs[0].t_days[-1] == pytest.approx(runs[1].t_days[-1], abs=1e-6)
    assert runs[0].srp_impulse_km_s == pytest.approx(runs[1].srp_impulse_km_s, abs=1e-7)


def test_initial_target_has_zero_time_and_impulse():
    result = integrate_sail(.1, 35, target_au=1.)
    assert result.metrics["reached_target"] and result.t_days.tolist() == [0.]
    assert result.srp_impulse_km_s == 0


def test_preview_resolution_does_not_change_metrics():
    low, high = [integrate_sail(.09, 35, max_days=400, samples=n) for n in (2, 1000)]
    assert low.metrics == high.metrics


def test_export_retains_target_sample():
    info = analysis_json(*simulate("earth-to-mars-spiral"))
    points = info["trajectory"]
    assert len(points) == 200 and points[0]["t_days"] == 0
    assert points[-1]["radius_au"] == info["final_radius_au"] == 1.524
    assert points[-1]["t_days"] == info["flight_time_days"]


@pytest.mark.parametrize("kwargs", [
    {"samples": 1}, {"max_days": math.nan}, {"target_au": -1},
    {"steps_per_day": 0}, {"station_keep": True},
])
def test_reject_invalid_solar_trajectory(kwargs):
    with pytest.raises(ValueError):
        integrate_sail(1., 0., **kwargs)
