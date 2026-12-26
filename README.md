# solarsail

**Photonic solar-sail and relativistic laser-sail (Breakthrough Starshot) trajectory simulator.**

CPU-only, pure Python + NumPy + Pillow, MIT licensed.

![solarsail demo — Earth-to-Mars photonic spiral with live sail orientation, then Starshot relativistic laser acceleration](docs/demo.gif)

## What it simulates

- **Solar radiation pressure (SRP)** — a flat sail feels
  `a_SRP = β · μ☉ / r² · cos²(α) · n̂`, where the lightness number `β = a_c / g☉(1 AU)` follows from the sail loading `σ` (g/m²) and reflectivity `η`: `a_c = (1 + η) · S₀ / (c · σ)`. A sail loading of about 1.53 g/m² (perfect reflector) gives `β ≈ 1`.
- **Cone angle steering** — the sail normal is pitched by the cone angle `α` from the Sun-line toward the prograde (`α > 0`, spiral outward) or retrograde (`α < 0`, brake and spiral inward) direction. The tangential thrust factor `cos²α · sin α` peaks at **α ≈ 35.26°**.
- **RK4 heliocentric integrator** — two-dimensional ecliptic dynamics combining solar gravity `-μ☉ r / r³` with SRP, started from a circular orbit. The artificial sub-L1 equilibrium (`β = 1 − r³`, co-rotating with Earth) is held Sun-facing for station-keeping.
- **Relativistic laser sail** — a phased-array beam drives a gram-scale nanocraft; the coordinate acceleration follows the relativistic lightsail law with Doppler red-shift and diffraction-limited beam spreading, and the array switches off at the 0.20c cruise speed. Reports the Lorentz factor `γ`, peak g-load and the 4.37 ly Alpha Centauri transit time (≈ 21.85 yr).
- **Mission metrics** — transfer time (days / years), peak velocity (km/s or fraction of `c`), characteristic acceleration `a_c` (mm/s²), lightness `β`, final orbit radius (AU) and the equivalent Δv delivered by photon pressure — with **0 kg of propellant**.

## Mission presets

| Preset | Mission | Sail loading | Cone angle |
|---|---|---|---|
| `earth-to-mars-spiral` | Outward heliocentric spiral from 1.00 AU to Mars (1.52 AU) | 32.0 g/m² | +35.26° |
| `mercury-inward-spiral` | Retrograde-pitched braking spiral from 1.00 AU down to Mercury (0.39 AU) | 16.0 g/m² | −35.26° |
| `venus-aerocapture-sail` | Fast inward photonic transfer from Earth to Venus (0.72 AU) | 22.0 g/m² | −35.26° |
| `sun-l1-pole-sitter` | Artificial sub-L1 equilibrium at 0.970 AU for early solar-storm warning | 16.5 g/m² | 0° |
| `jupiter-slingshot-sail` | Gossamer sail spiralling outward toward the Jovian system (5.20 AU) | 16.0 g/m² | +35.26° |
| `starshot-laser-sail` | 100 GW laser array, 1 g nanocraft on a 4 m sail → 0.20c to Alpha Centauri | 0.0625 g/m² | — |

![All six photonic missions](docs/proof-sheet.png)

## Install

```bash
pip install .
```

## CLI

```bash
solarsail list
solarsail render --preset earth-to-mars-spiral -o mars.png
solarsail render --preset mercury-inward-spiral --loading 12 --cone -30 -o mercury.png
solarsail simulate --preset starshot-laser-sail --trajectory -o starshot.json
solarsail sheet -o docs/proof-sheet.png
solarsail demo -o docs/demo.gif
solarsail studio --port 8765
```

`render` and `simulate` accept `--loading` (g/m²), `--cone` (deg, negative = retrograde), `--reflectivity` (0–1) and `--duration` (days).

## Studio

`solarsail studio` serves a dark local web UI at `http://127.0.0.1:8765` with a preset selector and sliders for sail loading (g/m²), cone angle (deg), reflectivity and duration (days), plus one-click PNG and JSON export.

## Python API

```python
from solarsail import simulate, telemetry

p, res = simulate("earth-to-mars-spiral", loading_g_m2=20.0)
t = telemetry(p, res)
print(t["lightness_beta"], t["flight_time_days"], t["final_radius_au"])

_, star = simulate("starshot-laser-sail")
print(star.metrics["peak_speed_fraction_c"], star.metrics["lorentz_gamma"], star.metrics["transit_years"])
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Reproduce a sunlight-driven transfer

```bash
python -m solarsail simulate --preset earth-to-mars-spiral --trajectory -o build/mars.json
python -m solarsail simulate --preset earth-to-mars-spiral --duration 20.01
python -m pytest -q tests/test_solar_orbit.py
```

With preset parameters, the first outward crossing of 1.524 AU occurs near day 789.177344. The solver refines the crossing inside the RK4 step and integrates the magnitude of solar acceleration over the same interval. A requested duration replaces the stopping radius, including a fractional last step. The second run ends at day 20.01. The trajectory preview retains the initial and final points and includes at most 200 samples. Extrema and revolution count come from the integration grid.

As an independent check, a Sun-facing circular station orbit of radius r in AU has effective gravity μ(1−β). Set β = 1−r³ to match Earth's orbital angular speed in this two-body model. The station's reported eccentricity and semi-major axis use that effective gravity. Pitched transfers report osculating elements under solar gravity alone. An unbound final orbit has JSON `semi_major_axis_end_au: null`.

The model detects crossings bracketed by successive steps. It omits planetary gravity and orbital insertion. Crossing the orbital radius does not establish rendezvous.

## Check a Sun-facing station

```bash
solarsail simulate --preset sun-l1-pole-sitter --loading 8 --trajectory -o station.json
python -m pytest -W error tests/test_station.py
```

Changing the loading or reflectivity changes the lightness number β.
To keep the sail aligned with a circular Earth orbit, the preset solves
`r³ = 1 − β` in AU. The example gives 0.935297 AU at 8 g/m². The default
16.5 g/m² gives 0.969707 AU. A Sun-facing circular equilibrium requires
β below one. The planet markers use the same Keplerian clock as the sail.

The station uses the exact circular solution. Only the requested preview
samples are stored. The lower-level `integrate_sail(..., station_keep=True)`
respects an explicit radius, so its angular rate can differ from Earth's.
This ideal two-body demonstration omits Earth gravity, lunar perturbations
and station-control costs. The L1 cross is an approximate visual reference.
Pitched solar transfers continue to use RK4.

## License

MIT © 2026 proofgauge
