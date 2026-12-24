"""Test suite for solarsail photonic propulsion simulator."""

from __future__ import annotations

import json
import math
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from solarsail import (
    OPTIMAL_CONE_DEG,
    PRESET_KEYS,
    characteristic_acceleration,
    integrate_sail,
    lightness_number,
    simulate,
    simulate_laser_sail,
    tangential_factor,
)
from solarsail.cli import main
from solarsail.physics import G_SUN_1AU
from solarsail.renderer import demo_frames, render_frame, render_proof_sheet
from solarsail.studio import create_server, parse_params, studio_html

EXPECTED = [
    "earth-to-mars-spiral",
    "mercury-inward-spiral",
    "venus-aerocapture-sail",
    "sun-l1-pole-sitter",
    "jupiter-slingshot-sail",
    "starshot-laser-sail",
]


def test_preset_keys():
    assert list(PRESET_KEYS) == EXPECTED


def test_lightness_scales_inversely_with_loading():
    assert lightness_number(10.0) == pytest.approx(2 * lightness_number(20.0))
    assert characteristic_acceleration(10.0) == pytest.approx(lightness_number(10.0) * G_SUN_1AU)
    # perfectly reflecting sail, ~1.53 g/m^2 -> beta ~ 1
    assert lightness_number(1.53, 1.0) == pytest.approx(1.0, abs=0.01)


def test_optimal_cone_angle_is_35_26_deg():
    assert pytest.approx(35.264, abs=1e-3) == OPTIMAL_CONE_DEG
    assert tangential_factor(OPTIMAL_CONE_DEG) == pytest.approx(2 / (3 * math.sqrt(3)), rel=1e-6)


def test_optimal_cone_beats_zero_and_eighty_for_tangential_thrust():
    opt = tangential_factor(OPTIMAL_CONE_DEG)
    assert opt > tangential_factor(0.0)
    assert opt > tangential_factor(80.0)
    assert tangential_factor(0.0) == 0.0


def test_optimal_pitch_climbs_faster_than_other_pitches():
    radii = {}
    for cone in (0.0, OPTIMAL_CONE_DEG, 80.0):
        tr = integrate_sail(0.06, cone, max_days=400.0)
        radii[cone] = tr.metrics["a_end_au"]
    assert radii[OPTIMAL_CONE_DEG] > radii[0.0]
    assert radii[OPTIMAL_CONE_DEG] > radii[80.0]


def test_zero_propellant_outward_spiral_increases_semi_major_axis():
    p, res = simulate("earth-to-mars-spiral")
    m = res.metrics
    assert m["semi_major_axis_end_au"] > m["semi_major_axis_start_au"]
    assert m["final_radius_au"] == pytest.approx(1.524, abs=0.01)
    assert m["propellant_kg"] == 0.0
    assert m["equivalent_delta_v_km_s"] > 0


def test_retrograde_pitch_decreases_radius_toward_mercury():
    p, res = simulate("mercury-inward-spiral")
    m = res.metrics
    assert m["cone_angle_deg"] < 0
    assert m["final_radius_au"] < 0.45
    assert m["final_radius_au"] == pytest.approx(0.387, abs=0.01)
    assert m["semi_major_axis_end_au"] < m["semi_major_axis_start_au"]
    assert res.sail.speed_km_s[-1] > res.sail.speed_km_s[0]


def test_venus_transfer_reaches_venus_orbit():
    _, res = simulate("venus-aerocapture-sail")
    assert res.metrics["final_radius_au"] == pytest.approx(0.723, abs=0.01)
    assert res.metrics["reached_target"]


def test_sub_l1_station_holds_radius_and_corotates():
    _, res = simulate("sun-l1-pole-sitter")
    tr = res.sail
    assert np.ptp(tr.radius_au) < 1e-4
    ang = np.unwrap(np.arctan2(tr.pos[:, 1], tr.pos[:, 0]))
    period = tr.t_days[-1] / ((ang[-1] - ang[0]) / (2 * math.pi))
    assert period == pytest.approx(365.25, rel=0.01)
    beta_eq = 1 - 0.97**3
    assert res.metrics["lightness_beta"] == pytest.approx(beta_eq, abs=0.003)


def test_jupiter_cruise_reaches_jovian_orbit():
    _, res = simulate("jupiter-slingshot-sail")
    assert res.metrics["final_radius_au"] == pytest.approx(5.203, abs=0.02)
    assert res.metrics["revolutions"] > 2


def test_starshot_reaches_relativistic_fraction_of_c():
    _, res = simulate("starshot-laser-sail")
    m = res.metrics
    assert m["peak_speed_fraction_c"] == pytest.approx(0.20, abs=1e-3)
    assert m["lorentz_gamma"] > 1.0
    assert m["transit_years"] == pytest.approx(21.85, abs=0.05)
    assert 10_000 < m["peak_g_load"] < 200_000
    assert m["propellant_kg"] == 0.0
    ls = res.laser
    assert np.all(np.diff(ls.beta_v) >= -1e-12)
    assert np.all(ls.gamma >= 1.0)


def test_laser_sail_without_cutoff_goes_faster():
    a = simulate_laser_sail(target_beta=0.2)
    b = simulate_laser_sail(target_beta=None)
    assert b.metrics["final_beta"] > a.metrics["final_beta"]


def test_lorentz_factor_matches_definition():
    ls = simulate_laser_sail()
    b = ls.metrics["final_beta"]
    assert ls.metrics["final_gamma"] == pytest.approx(1 / math.sqrt(1 - b * b))


@pytest.mark.parametrize("key", EXPECTED)
def test_all_presets_finite(key):
    p, res = simulate(key)
    for v in res.metrics.values():
        if isinstance(v, float):
            assert math.isfinite(v)
    if res.sail is not None:
        assert np.all(np.isfinite(res.sail.pos))
        assert np.all(res.sail.radius_au > 0)
    if res.laser is not None:
        assert np.all(np.isfinite(res.laser.beta_v))


def test_loading_override_changes_lightness():
    _, a = simulate("earth-to-mars-spiral")
    _, b = simulate("earth-to-mars-spiral", loading_g_m2=16.0)
    assert b.metrics["lightness_beta"] == pytest.approx(2 * a.metrics["lightness_beta"])


def test_duration_override_limits_flight():
    _, res = simulate("earth-to-mars-spiral", duration_days=200.0)
    assert res.metrics["flight_time_days"] == pytest.approx(200.0, abs=0.5)


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        simulate("warp-drive")


@pytest.mark.parametrize("key", EXPECTED)
def test_render_frame_size(key):
    p, res = simulate(key)
    img = render_frame(p, res, 960, 600)
    assert img.size == (960, 600)
    arr = np.asarray(img)
    assert arr.std() > 10


def test_partial_progress_render():
    p, res = simulate("earth-to-mars-spiral")
    a = np.asarray(render_frame(p, res, 480, 270, progress=0.2))
    b = np.asarray(render_frame(p, res, 480, 270, progress=1.0))
    assert np.abs(a.astype(int) - b.astype(int)).sum() > 0


def test_proof_sheet(tmp_path):
    out = render_proof_sheet(tmp_path / "sheet.png")
    im = Image.open(out)
    assert im.size[0] > 2800 and im.size[1] > 1200


def test_demo_frames_small():
    frames = demo_frames(12)
    assert len(frames) >= 12
    assert frames[0].size == (480, 270)


def test_cli_list_simulate_render(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for k in EXPECTED:
        assert k in out
    assert main(["simulate", "--preset", "starshot-laser-sail"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["peak_speed_fraction_c"] == pytest.approx(0.2, abs=1e-3)
    jpath = tmp_path / "a.json"
    assert main(["simulate", "--preset", "mercury-inward-spiral", "--trajectory", "-o", str(jpath)]) == 0
    assert "trajectory" in json.loads(jpath.read_text())
    png = tmp_path / "r.png"
    assert main(["render", "--preset", "venus-aerocapture-sail", "--cone", "-20", "-o", str(png),
                 "--width", "640", "--height", "400"]) == 0
    assert Image.open(png).size == (640, 400)


def test_studio_params_and_html():
    html = studio_html()
    for k in EXPECTED:
        assert k in html
    for ctl in ("loading", "cone", "refl", "dur"):
        assert f'id="{ctl}"' in html
    prm = parse_params({"preset": ["jupiter-slingshot-sail"], "loading": ["999"], "cone": ["-200"]})
    assert prm["loading_g_m2"] == 200.0
    assert prm["cone_deg"] == -85.0
    with pytest.raises(KeyError):
        parse_params({"preset": ["nope"]})


def test_studio_http_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"SOLARSAIL STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=sun-l1-pole-sitter&loading=20").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        js = json.loads(urllib.request.urlopen(base + "/api/analysis.json?preset=starshot-laser-sail").read())
        assert "acceleration_profile" in js
        tel = json.loads(urllib.request.urlopen(base + "/api/analyze?preset=earth-to-mars-spiral").read())
        assert tel["propellant_kg"] == 0.0
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/analyze?preset=bad")
    finally:
        server.shutdown()
        server.server_close()
