"""Dark-mode local photonic-sail web studio for solarsail (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_LIST, analysis_json, get_preset, simulate, telemetry
from .renderer import render_frame

_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>solarsail Studio — Photonic Propulsion Lab</title>
<style>
:root{--bg:#05060b;--panel:#0b0d15;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#ffc85a;--cyan:#50e1f5}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#141a28;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#b8862a;border-color:var(--accent);color:#120c02}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#080a11;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
</style></head><body>
<aside>
<div><h1>SOLARSAIL STUDIO</h1><div class="sub">Solar Radiation Pressure · Photonic Spirals · Sub-L1 · Starshot · MIT</div></div>
<label>Mission Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Sail Loading</span><span id="v_loading">preset</span></span><input id="loading" type="range" min="3" max="80" step="0.5" value="32"/></label>
<label><span class="row"><span>Cone Angle</span><span id="v_cone">preset</span></span><input id="cone" type="range" min="-80" max="80" step="0.5" value="35.26"/></label>
<label><span class="row"><span>Reflectivity</span><span id="v_refl">preset</span></span><input id="refl" type="range" min="0.5" max="1" step="0.005" value="0.9"/></label>
<label><span class="row"><span>Duration</span><span id="v_dur">preset</span></span><input id="dur" type="range" min="30" max="8000" step="10" value="800"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats">Loading telemetry...</div>
</aside>
<main><img id="preview" alt="Solar sail trajectory simulation"/></main>
<script>
const ids=["preset","loading","cone","refl","dur"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={loading:false,cone:false,refl:false,dur:false};
const units={loading:[" g/m²",1],cone:["°",2],refl:["",3],dur:[" d",0]};
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["loading","cone","refl","dur"]) if(touched[k]) p.set(k,el[k].value);
 return p.toString();}
function fmt(x,n){return (x===null||x===undefined)?"—":Number(x).toFixed(n);}
function refresh(){
 for(const k of ["loading","cone","refl","dur"]) document.getElementById("v_"+k).textContent=touched[k]?Number(el[k].value).toFixed(units[k][1])+units[k][0]:"preset";
 const s=q(); document.getElementById("preview").src="/api/render.png?"+s;
 document.getElementById("dlPng").href="/api/render.png?"+s+"&download=1";
 document.getElementById("dlJson").href="/api/analysis.json?"+s;
 fetch("/api/analyze?"+s).then(r=>r.json()).then(d=>{
  let t="MISSION: "+d.preset+"\nMODE: "+d.mode+"\nSAIL LOADING: "+fmt(d.sail_loading_g_m2,3)+" g/m²\nREFLECTIVITY: "+fmt(d.reflectivity,3);
  if(d.mode==="laser"){
   t+="\nLASER POWER: "+fmt(d.laser_power_gw,0)+" GW\nCRUISE SPEED: "+fmt(d.peak_speed_fraction_c,3)+" c\nLORENTZ γ: "+fmt(d.lorentz_gamma,4)+
      "\nPEAK G-LOAD: "+fmt(d.peak_g_load,0)+" g\nBEAM TIME: "+fmt(d.accel_time_s,1)+" s\nα CEN TRANSIT: "+fmt(d.transit_years,2)+" yr";
  }else{
   t+="\nLIGHTNESS β: "+fmt(d.lightness_beta,4)+"\na_c: "+fmt(d.characteristic_acceleration_mm_s2,3)+" mm/s²\nCONE ANGLE α: "+fmt(d.cone_angle_deg,2)+"°"+
      "\nFLIGHT TIME: "+fmt(d.flight_time_days,0)+" d ("+fmt(d.flight_time_years,2)+" yr)\nPEAK SPEED: "+fmt(d.peak_speed_km_s,2)+" km/s"+
      "\nFINAL RADIUS: "+fmt(d.final_radius_au,3)+" AU\nEQUIV. Δv: "+fmt(d.equivalent_delta_v_km_s,2)+" km/s";
  }
  document.getElementById("stats").textContent=t+"\nPROPELLANT: 0 kg";}).catch(()=>{});
}
for(const k of ids){el[k].addEventListener("input",()=>{if(k!=="preset")touched[k]=true; if(k==="preset"){for(const t in touched)touched[t]=false;} refresh();});}
document.getElementById("resetBtn").onclick=()=>{for(const t in touched)touched[t]=false;refresh();};
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["earth-to-mars-spiral"])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        return float(query[name][0])

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    return {
        "preset": preset,
        "loading_g_m2": clamp(f("loading"), 0.5, 200.0),
        "cone_deg": clamp(f("cone"), -85.0, 85.0),
        "reflectivity": clamp(f("refl"), 0.0, 1.0),
        "duration_days": clamp(f("dur"), 1.0, 20000.0),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm = parse_params(query)
            p, res = simulate(prm["preset"], loading_g_m2=prm["loading_g_m2"], cone_deg=prm["cone_deg"],
                              reflectivity=prm["reflectivity"], duration_days=prm["duration_days"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_frame(p, res, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(p, res), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(p, res)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"solarsail studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
