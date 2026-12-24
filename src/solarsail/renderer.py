"""Dark deep-space heliocentric renderer, proof sheet and demo GIF for solarsail."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .physics import PLANETS
from .presets import PRESET_LIST, MissionResult, Preset, simulate

BG = (5, 6, 11)
PANEL = (11, 13, 21)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
GOLD = (255, 200, 90)
CYAN = (80, 225, 245)
AMBER = (255, 170, 70)
GRID = (34, 40, 58)


def _font(size: float, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + name)
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _mono(size: float):
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + "DejaVuSansMono.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _starfield(w: int, h: int, seed: int = 7) -> Image.Image:
    img = Image.new("RGB", (w, h), BG)
    rng = np.random.default_rng(seed)
    d = ImageDraw.Draw(img)
    n = int(w * h / 1400)
    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h, n)
    br = rng.uniform(0.2, 1.0, n)
    tint = rng.uniform(0, 1, n)
    for x, y, b, t in zip(xs, ys, br, tint, strict=True):
        v = int(60 + 180 * b * b)
        col = (v, v, min(255, v + 20)) if t < 0.75 else (v, int(v * 0.9), int(v * 0.75))
        r = 1 if b > 0.93 else 0
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    return img


def _glow(img: Image.Image, draw_fn, blur: float) -> None:
    layer = Image.new("RGB", img.size, (0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img).astype(np.int16) + np.asarray(layer).astype(np.int16)
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


def _lerp(c0, c1, t: float):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1, strict=True))


TRAJ_CMAP = [(60, 220, 250), (120, 235, 220), (230, 230, 150), (255, 196, 80)]


def _traj_color(t: float):
    t = min(max(t, 0.0), 1.0) * (len(TRAJ_CMAP) - 1)
    i = min(int(t), len(TRAJ_CMAP) - 2)
    return _lerp(TRAJ_CMAP[i], TRAJ_CMAP[i + 1], t - i)


def _draw_sun(img: Image.Image, cx: float, cy: float, s: float) -> None:
    def g(d):
        r = 22 * s
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 170, 40))
    _glow(img, g, 14 * s)

    def g2(d):
        r = 9 * s
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 210, 90))
    _glow(img, g2, 4 * s)
    d = ImageDraw.Draw(img)
    r = 6.5 * s
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 244, 200))


def _sail_icon(d: ImageDraw.ImageDraw, x: float, y: float, normal: np.ndarray, s: float,
               color=(235, 240, 255), size: float = 9.0) -> None:
    """Draw a sail as a short bright segment perpendicular to its normal, plus the normal arrow."""
    nx, ny = float(normal[0]), float(normal[1])
    tx, ty = -ny, nx
    L = size * s
    d.line([(x - tx * L, y - ty * L), (x + tx * L, y + ty * L)], fill=color, width=max(2, int(2.4 * s)))
    ax, ay = x + nx * 2.4 * L, y + ny * 2.4 * L
    d.line([(x, y), (ax, ay)], fill=AMBER, width=max(1, int(1.6 * s)))
    hx, hy = -ny, nx
    ah = 4 * s
    d.polygon([(ax + nx * ah, ay + ny * ah), (ax - nx * ah * 0.4 + hx * ah * 0.6, ay - ny * ah * 0.4 + hy * ah * 0.6),
               (ax - nx * ah * 0.4 - hx * ah * 0.6, ay - ny * ah * 0.4 - hy * ah * 0.6)], fill=AMBER)


def _hud(d: ImageDraw.ImageDraw, items: list[tuple[str, str, tuple]], box, s: float) -> None:
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=6 * s, fill=(9, 11, 18), outline=(40, 48, 70), width=1)
    n = len(items)
    cols = 3
    rows = math.ceil(n / cols)
    cw = (x1 - x0) / cols
    rh = (y1 - y0) / rows
    for i, (k, v, col) in enumerate(items):
        r, c = divmod(i, cols)
        cx = x0 + c * cw + 10 * s
        cy = y0 + r * rh
        d.text((cx, cy + 5 * s), k, fill=MUTED, font=_font(9.5 * s, bold=True))
        d.text((cx, cy + 18 * s), v, fill=col, font=_mono(14 * s))
    for c in range(1, cols):
        d.line([(x0 + c * cw, y0 + 6 * s), (x0 + c * cw, y1 - 6 * s)], fill=(30, 36, 52))


def _strip(img: Image.Image, box, xs: np.ndarray, series: list[tuple[str, np.ndarray, tuple, str]],
           s: float, xlabel: str, vline: float | None = None) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=6 * s, fill=(9, 11, 18), outline=(40, 48, 70), width=1)
    px0, px1 = x0 + max(46 * s, 44.0), x1 - max(50 * s, 40.0)
    py0, py1 = y0 + max(20 * s, 15.0), y1 - max(18 * s, 15.0)
    xmin, xmax = float(xs[0]), float(xs[-1])
    if xmax <= xmin:
        xmax = xmin + 1e-9

    def X(v):
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    for gi in range(5):
        gx = px0 + gi / 4 * (px1 - px0)
        d.line([(gx, py0), (gx, py1)], fill=(22, 26, 38))
        d.text((gx, py1 + 3 * s), f"{xmin + gi / 4 * (xmax - xmin):.0f}", fill=MUTED, font=_mono(8 * s), anchor="ma")
    d.text(((px0 + px1) / 2 + 60 * s, y1 - 9 * s), xlabel, fill=MUTED, font=_font(8.5 * s), anchor="mm")
    for si, (label, ys, col, side) in enumerate(series):
        lo, hi = float(np.min(ys)), float(np.max(ys))
        min_span = max(abs(hi), abs(lo)) * 0.04 + 1e-9
        if hi - lo < min_span:
            mid = 0.5 * (hi + lo)
            lo, hi = mid - 0.5 * min_span, mid + 0.5 * min_span
        span = hi - lo
        lo, hi = lo - 0.08 * span, hi + 0.08 * span

        def Y(v, lo=lo, hi=hi):
            return py1 - (v - lo) / (hi - lo) * (py1 - py0)

        pts = [(X(float(x)), Y(float(y))) for x, y in zip(xs, ys, strict=True)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=max(1, int(1.8 * s)))
        if side == "left":
            d.text((px0 - 5 * s, py0), f"{hi - 0.08 * span:.2f}", fill=col, font=_mono(8 * s), anchor="rm")
            d.text((px0 - 5 * s, py1), f"{lo + 0.08 * span:.2f}", fill=col, font=_mono(8 * s), anchor="rm")
            d.text((x0 + 8 * s, y0 + 4 * s), label, fill=col, font=_font(9 * s, bold=True))
        else:
            d.text((px1 + 5 * s, py0), f"{hi - 0.08 * span:.1f}", fill=col, font=_mono(8 * s), anchor="lm")
            d.text((px1 + 5 * s, py1), f"{lo + 0.08 * span:.1f}", fill=col, font=_mono(8 * s), anchor="lm")
            lw = d.textlength(label, font=_font(9 * s, bold=True))
            d.text((x1 - 8 * s - lw, y0 + 4 * s), label, fill=col, font=_font(9 * s, bold=True))
        _ = si
    if vline is not None:
        vx = X(vline)
        d.line([(vx, py0), (vx, py1)], fill=(255, 255, 255), width=1)


def _header(d: ImageDraw.ImageDraw, p: Preset, width: int, s: float, banner: str | None) -> float:
    d.text((18 * s, 9 * s), p.title, fill=TEXT, font=_font(21 * s, bold=True))
    d.text((18 * s, 36 * s), p.tagline, fill=MUTED, font=_font(11.5 * s))
    brand = "proofgauge / solarsail"
    bf = _font(12.5 * s, bold=True)
    d.text((width - 18 * s - d.textlength(brand, font=bf), 12 * s), brand, fill=GOLD, font=bf)
    if banner:
        bff = _font(11 * s, bold=True)
        tw = d.textlength(banner, font=bff)
        d.rounded_rectangle([width - 22 * s - tw, 32 * s, width - 14 * s, 50 * s], radius=4 * s,
                            fill=(40, 28, 8), outline=AMBER)
        d.text((width - 18 * s - tw, 34 * s), banner, fill=AMBER, font=bff)
    return 58 * s


# ---------------------------------------------------------------------------------------
def _render_sail(p: Preset, res: MissionResult, width: int, height: int, progress: float,
                 banner: str | None) -> Image.Image:
    s = width / 960.0
    img = _starfield(width, height, seed=11 + len(p.key))
    d = ImageDraw.Draw(img)
    top = _header(d, p, width, s, banner)
    tr = res.sail
    m = res.metrics
    station = p.mode == "station"

    hud_h = 76 * s
    strip_h = 104 * s
    area_top = top + 2 * s
    area_bot = height - strip_h - hud_h - 22 * s
    area_left, area_right = 12 * s, width - 12 * s

    rmax = max(float(tr.radius_au.max()), p.r0_au, p.target_au or 0.0, 1.0)
    if station:
        rmax = 1.12
    view = rmax * 1.13
    cx = (area_left + area_right) / 2
    cy = (area_top + area_bot) / 2
    scale = min((area_right - area_left) / 2, (area_bot - area_top) / 2) / view
    # widen: use horizontal space by shifting? keep centred

    def P(x, y):
        return cx + x * scale, cy - y * scale

    # orbit rings
    for _name, (a, col) in PLANETS.items():
        if a > view:
            continue
        rr = a * scale
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=_lerp(col, BG, 0.55), width=1)
    # radius grid labels along +x axis
    _draw_sun(img, cx, cy, s * (1.0 if view < 3 else 0.8))
    d = ImageDraw.Draw(img)

    # planet markers (labels are placed later by _place_labels, after craft icons are known)
    n = len(tr.t_days)
    k_end = max(2, int(round((n - 1) * min(max(progress, 0.0), 1.0))) + 1)
    t_now = float(tr.t_days[k_end - 1])
    earth_ang0 = math.atan2(tr.pos[0, 1], tr.pos[0, 0]) if station else 0.0
    markers = []
    for name, (a, col) in PLANETS.items():
        if a > view:
            continue
        period = 365.25 * a ** 1.5
        if name == "Earth":
            ang = earth_ang0 + (2 * math.pi * t_now / period if station else 0.0)
        else:
            ang = {"Mercury": 2.3, "Venus": -1.1, "Mars": 1.25, "Jupiter": -2.4}[name] + \
                2 * math.pi * t_now / period
        px, py = P(a * math.cos(ang), a * math.sin(ang))
        pr = (5.0 if name != "Jupiter" else 7.5) * s
        d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=(255, 255, 255))
        markers.append((name, a, col, ang, px, py, pr))

    if station:
        # Sun-Earth L1 point (~0.99 AU) on the Earth line
        ang = earth_ang0 + 2 * math.pi * t_now / 365.25
        ex, ey = P(math.cos(ang), math.sin(ang))
        d.line([(cx, cy), (ex, ey)], fill=(60, 70, 100), width=1)
        l1 = 0.9900
        lx, ly = P(l1 * math.cos(ang), l1 * math.sin(ang))
        q = 4 * s
        d.line([(lx - q, ly - q), (lx + q, ly + q)], fill=(220, 220, 240), width=max(1, int(1.5 * s)))
        d.line([(lx - q, ly + q), (lx + q, ly - q)], fill=(220, 220, 240), width=max(1, int(1.5 * s)))
        d.text((lx - 2 * s, ly - 22 * s), "L1", fill=(220, 220, 240), font=_font(9.5 * s, bold=True), anchor="mb")

    # trajectory with glow
    pts = [P(x, y) for x, y in tr.pos[:k_end]]

    def tg(dd):
        if len(pts) > 1:
            dd.line(pts, fill=(30, 120, 150), width=max(2, int(5 * s)))
    _glow(img, tg, 4 * s)
    d = ImageDraw.Draw(img)
    for i in range(1, len(pts)):
        d.line([pts[i - 1], pts[i]], fill=_traj_color(i / max(1, n - 1)), width=max(1, int(2.2 * s)))

    # sail normal thrust vectors along the path
    n_vec = 7
    if len(pts) > 4:
        for j in np.linspace(0, len(pts) - 1, n_vec + 2)[1:-1].astype(int):
            x, y = pts[j]
            nrm = tr.normals[j]
            _sail_icon(d, x, y, np.array([nrm[0], -nrm[1]]), s, size=6.0)

    # start marker
    sx, sy = pts[0]
    q = 4.5 * s
    d.ellipse([sx - q, sy - q, sx + q, sy + q], outline=CYAN, width=max(1, int(1.6 * s)))
    # current craft
    ex, ey = pts[-1]
    nrm = tr.normals[k_end - 1]
    _sail_icon(d, ex, ey, np.array([nrm[0], -nrm[1]]), s * 1.25, size=8.0)
    d.ellipse([ex - 2.5 * s, ey - 2.5 * s, ex + 2.5 * s, ey + 2.5 * s], fill=(255, 255, 255))

    # planet labels: greedy placement avoiding trajectory, craft icons, markers and each other
    label_font = _font(10 * s, bold=True)
    obstacles: list[tuple[float, float, float, float]] = []
    traj_px = [P(x, y) for x, y in tr.pos]
    craft_px = []
    if len(pts) > 4:
        for j in np.linspace(0, len(pts) - 1, n_vec + 2)[1:-1].astype(int):
            craft_px.append(pts[j])
    craft_px += [pts[0], pts[-1]]
    for (_, _, _, _, mx, my, mr) in markers:
        obstacles.append((mx - mr - 2 * s, my - mr - 2 * s, mx + mr + 2 * s, my + mr + 2 * s))
    obstacles.append((cx - 30 * s, cy - 30 * s, cx + 30 * s, cy + 30 * s))
    legend_box = (16 * s, area_top + 2 * s, 175 * s, area_top + 40 * s)
    obstacles.append(legend_box)

    def _hits(bb, ob):
        return bb[0] < ob[2] and bb[2] > ob[0] and bb[1] < ob[3] and bb[3] > ob[1]

    placed: list[tuple[float, float, float, float]] = []
    inner_key = []
    for (name, a, col, ang, px, py, pr) in markers:
        if a * scale < 27 * s:
            inner_key.append((name, a, col))
            continue
        text = f"{name} {a:.2f} AU"
        tw = d.textlength(text, font=label_font)
        th_ = 13 * s
        best = None
        for kdir in range(24):
            la = ang + (kdir // 2) * math.pi / 12 * (1 if kdir % 2 == 0 else -1)
            for dist in (pr + 6 * s, pr + 16 * s, pr + 28 * s, pr + 42 * s):
                ax_, ay_ = px + dist * math.cos(la), py - dist * math.sin(la)
                ux, uy = math.cos(la), -math.sin(la)
                cx_ = ax_ + ux * (tw / 2 + 1 * s) * (1 if abs(ux) > 0.35 else 0)
                cy_ = ay_ + uy * (th_ / 2 + 1 * s) * (1 if abs(ux) <= 0.35 else 0)
                bb = (cx_ - tw / 2 - 2 * s, cy_ - th_ / 2 - 1 * s, cx_ + tw / 2 + 2 * s, cy_ + th_ / 2 + 1 * s)
                score = kdir * 0.3 + dist / (20 * s)
                if bb[0] < area_left or bb[2] > area_right or bb[1] < area_top or bb[3] > area_bot:
                    score += 1e5
                for ob in obstacles + placed:
                    if _hits(bb, ob):
                        score += 800
                for (qx, qy) in traj_px[::2]:
                    if bb[0] - 4 * s < qx < bb[2] + 4 * s and bb[1] - 4 * s < qy < bb[3] + 4 * s:
                        score += 30
                for (qx, qy) in craft_px:
                    if bb[0] - 20 * s < qx < bb[2] + 20 * s and bb[1] - 20 * s < qy < bb[3] + 20 * s:
                        score += 60
                if station and name == "Earth" and uy > -0.5:
                    score += 40  # prefer labels above the Sun-Earth line
                if best is None or score < best[0]:
                    best = (score, bb, cx_, cy_)
        _, bb, cx_, cy_ = best
        placed.append(bb)
        d.text((cx_, cy_), text, fill=_lerp(col, (255, 255, 255), 0.35), font=label_font, anchor="mm")
    if inner_key:
        kx, ky = area_right - 14 * s, area_top + 6 * s
        kf = _font(10 * s, bold=True)
        for (name, a, col) in reversed(inner_key):
            text = f"{name} {a:.2f} AU"
            tw = d.textlength(text, font=kf)
            d.text((kx, ky), text, fill=_lerp(col, (255, 255, 255), 0.35), font=kf, anchor="ra")
            d.ellipse([kx - tw - 16 * s, ky + 3 * s, kx - tw - 8 * s, ky + 11 * s], fill=col)
            ky += 16 * s

    # legend (top-left of plot area)
    lgx, lgy = 20 * s, area_top + 6 * s
    d.line([(lgx, lgy + 6 * s), (lgx + 26 * s, lgy + 6 * s)], fill=_traj_color(0.5), width=max(2, int(2.4 * s)))
    d.text((lgx + 32 * s, lgy), "photonic trajectory", fill=TEXT, font=_font(10 * s))
    _sail_icon(d, lgx + 10 * s, lgy + 24 * s, np.array([1.0, 0.0]), s, size=5.0)
    d.text((lgx + 32 * s, lgy + 18 * s), "sail & normal thrust", fill=TEXT, font=_font(10 * s))

    # HUD
    hy1 = height - strip_h - 14 * s
    hy0 = hy1 - hud_h
    if station:
        time_str = f"{m['flight_time_days']:.0f} d held"
        cone_str = "0.0° face-on"
    else:
        time_str = (f"{m['flight_time_days']:.0f} d" if m["flight_time_days"] < 730
                    else f"{m['flight_time_years']:.2f} yr")
        cone_str = f"{m['cone_angle_deg']:+.2f}°"
    items = [
        ("LIGHTNESS β", f"{m['lightness_beta']:.4f}", CYAN),
        ("SAIL LOADING", f"{m['sail_loading_g_m2']:.1f} g/m²", TEXT),
        ("CONE ANGLE α", cone_str, GOLD),
        ("FLIGHT TIME", time_str, TEXT),
        ("PEAK SPEED", f"{m['peak_speed_km_s']:.2f} km/s", TEXT),
        ("PROPELLANT", "0 kg", (140, 255, 170)),
    ]
    _hud(d, items, (12 * s, hy0, width - 12 * s, hy1), s)

    # strip
    ts = tr.t_days[:k_end]
    series = [("Radius (AU)", tr.radius_au[:k_end], CYAN, "left"),
              ("Speed (km/s)", tr.speed_km_s[:k_end], GOLD, "right")]
    _strip(img, (12 * s, height - strip_h - 6 * s, width - 12 * s, height - 6 * s), ts, series, s,
           "flight time (days)")
    d = ImageDraw.Draw(img)
    if banner is None:
        info = (f"a_c {m['characteristic_acceleration_mm_s2']:.3f} mm/s²   ·   "
                f"r = {tr.radius_au[k_end - 1]:.3f} AU   ·   equiv. Δv {m['equivalent_delta_v_km_s']:.2f} km/s")
        fi = _font(10.5 * s)
        d.text((width - 18 * s, 35 * s), info, fill=(170, 180, 200), font=fi, anchor="ra")
    return img


def _render_laser(p: Preset, res: MissionResult, width: int, height: int, progress: float,
                  banner: str | None) -> Image.Image:
    s = width / 960.0
    img = _starfield(width, height, seed=23)
    d = ImageDraw.Draw(img)
    top = _header(d, p, width, s, banner)
    ls = res.laser
    m = res.metrics
    hud_h = 76 * s
    strip_h = 104 * s
    area_top = top + 4 * s
    area_bot = height - strip_h - hud_h - 22 * s
    n = len(ls.t_s)
    k_end = max(2, int(round((n - 1) * min(max(progress, 0.0), 1.0))) + 1)
    frac = (k_end - 1) / (n - 1)

    # beam corridor panel
    x0, x1 = 12 * s, width - 12 * s
    cyb = area_top + (area_bot - area_top) * 0.40
    earth_x = x0 + 70 * s
    sail_x_final = x1 - 215 * s
    sail_x = earth_x + 40 * s + (sail_x_final - earth_x - 40 * s) * (0.15 + 0.85 * frac ** 0.6)

    # beam
    bw = 26 * s

    def beam(dd):
        dd.polygon([(earth_x, cyb - 3 * s), (sail_x, cyb - bw), (sail_x, cyb + bw), (earth_x, cyb + 3 * s)],
                   fill=(120, 30, 30))
    _glow(img, beam, 10 * s)
    d = ImageDraw.Draw(img)
    beam_on = frac < 0.999
    core = (255, 90, 80) if beam_on else (90, 50, 50)
    d.polygon([(earth_x, cyb - 2 * s), (sail_x, cyb - bw * 0.55), (sail_x, cyb + bw * 0.55), (earth_x, cyb + 2 * s)],
              fill=(150, 40, 40))
    d.line([(earth_x, cyb), (sail_x, cyb)], fill=core, width=max(1, int(2 * s)))
    # phased array on Earth
    er = 16 * s
    d.ellipse([earth_x - er, cyb - er, earth_x + er, cyb + er], fill=(50, 110, 220), outline=(160, 210, 255))
    d.arc([earth_x - er, cyb - er * 0.5, earth_x + er, cyb + er * 0.5], 0, 360, fill=(120, 200, 140))
    d.text((earth_x, cyb + er + 6 * s), "Earth · 100 GW", fill=TEXT, font=_font(10 * s, bold=True), anchor="ma")
    d.text((earth_x, cyb + er + 20 * s), "phased array", fill=MUTED, font=_font(9.5 * s), anchor="ma")
    # sail (nanocraft)
    L = 20 * s
    d.line([(sail_x, cyb - L), (sail_x, cyb + L)], fill=(240, 245, 255), width=max(2, int(3 * s)))
    d.rectangle([sail_x + 1 * s, cyb - 3 * s, sail_x + 6 * s, cyb + 3 * s], fill=GOLD)
    beta_now = float(ls.beta_v[k_end - 1])
    # motion streaks
    for j in range(4):
        yy = cyb - L * 0.7 + j * L * 0.47
        ln = (8 + 52 * beta_now / 0.2) * s
        d.line([(sail_x + 8 * s, yy), (sail_x + 8 * s + ln, yy)], fill=_lerp((80, 120, 160), CYAN, j % 2), width=1)
    d.text((sail_x - 6 * s, cyb - L - 8 * s), f"nanocraft  {beta_now:.3f} c", fill=CYAN,
           font=_font(11 * s, bold=True), anchor="rb")
    # alpha centauri marker at right
    acx = x1 - 50 * s
    d.ellipse([acx - 9 * s, cyb - 9 * s, acx + 9 * s, cyb + 9 * s], fill=(255, 220, 140))
    d.ellipse([acx + 8 * s, cyb + 4 * s, acx + 14 * s, cyb + 10 * s], fill=(255, 170, 90))
    d.text((acx, cyb + 18 * s), "α Centauri", fill=GOLD, font=_font(10.5 * s, bold=True), anchor="ma")
    d.text((acx, cyb + 32 * s), "4.37 ly", fill=MUTED, font=_font(9.5 * s), anchor="ma")
    d.line([(sail_x + 10 * s, cyb), (acx - 14 * s, cyb)], fill=(50, 58, 80), width=1)
    lab = "relativistic beam corridor  ·  acceleration phase (schematic spacing)"
    d.text((x0 + 10 * s, area_top + 2 * s), lab, fill=MUTED, font=_font(10 * s))

    # cruise timeline bar
    ty = area_top + (area_bot - area_top) * 0.86
    tx0, tx1 = x0 + 70 * s, x1 - 60 * s
    d.line([(tx0, ty), (tx1, ty)], fill=(50, 58, 80), width=max(2, int(3 * s)))
    cruise = frac >= 0.999
    d.line([(tx0, ty), (tx1, ty)], fill=(40, 90, 110), width=max(2, int(3 * s)))
    d.line([(tx0, ty), (tx0 + (tx1 - tx0) * (0.06 if cruise else 0.0), ty)], fill=CYAN,
           width=max(2, int(4 * s)))
    if cruise:
        mx_ = tx0 + (tx1 - tx0) * 0.06
        d.ellipse([mx_ - 5 * s, ty - 5 * s, mx_ + 5 * s, ty + 5 * s], fill=CYAN, outline=(255, 255, 255))
    d.ellipse([tx0 - 4 * s, ty - 4 * s, tx0 + 4 * s, ty + 4 * s], fill=(80, 150, 255))
    d.ellipse([tx1 - 4 * s, ty - 4 * s, tx1 + 4 * s, ty + 4 * s], fill=GOLD)
    d.text((tx0, ty + 8 * s), "launch", fill=MUTED, font=_font(9 * s), anchor="ma")
    d.text((tx1, ty + 8 * s), "arrival · 21.85 yr", fill=MUTED, font=_font(9 * s), anchor="ma")
    msg = (f"beam off · cruise at {m['peak_speed_fraction_c']:.2f}c · γ {m['lorentz_gamma']:.4f} · "
           f"{m['transit_years']:.2f} yr coast to α Centauri" if cruise
           else f"beaming · {ls.t_s[k_end - 1]:.0f} s elapsed")
    d.text(((tx0 + tx1) / 2, ty - 9 * s), msg, fill=TEXT, font=_font(10 * s, bold=True), anchor="mb")

    # HUD
    hy1 = height - strip_h - 14 * s
    hy0 = hy1 - hud_h
    items = [
        ("LASER POWER", f"{m['laser_power_gw']:.0f} GW", (255, 110, 100)),
        ("SAIL LOADING", f"{m['sail_loading_g_m2']:.4f} g/m²", TEXT),
        ("PEAK G-LOAD", f"{m['peak_g_load']:,.0f} g", GOLD),
        ("CRUISE SPEED", f"{m['peak_speed_fraction_c']:.3f} c", CYAN),
        ("LORENTZ γ", f"{m['lorentz_gamma']:.4f}", TEXT),
        ("α CEN TRANSIT", f"{m['transit_years']:.2f} yr · 0 kg", (140, 255, 170)),
    ]
    _hud(d, items, (12 * s, hy0, width - 12 * s, hy1), s)
    series = [("Speed (fraction of c)", ls.beta_v[:k_end], CYAN, "left"),
              ("Acceleration (g)", ls.accel_g[:k_end], GOLD, "right")]
    _strip(img, (12 * s, height - strip_h - 6 * s, width - 12 * s, height - 6 * s), ls.t_s[:k_end], series, s,
           "beam time (s)")
    return img


def render_frame(p: Preset, res: MissionResult, width: int = 960, height: int = 600, progress: float = 1.0,
                 banner: str | None = None) -> Image.Image:
    if res.kind == "laser":
        return _render_laser(p, res, width, height, progress, banner)
    return _render_sail(p, res, width, height, progress, banner)


def render_preset(key: str, width: int = 960, height: int = 600, **overrides) -> Image.Image:
    p, res = simulate(key, **overrides)
    return render_frame(p, res, width, height)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    tw, th, pad, header, cols = 960, 600, 16, 84, 3
    rows = 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, header + rows * th + (rows + 1) * pad), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 16), "solarsail · photonic solar-sail & relativistic laser-sail trajectory simulator",
           fill=TEXT, font=_font(28, bold=True))
    d.text((pad + 4, 54),
           "RK4 heliocentric dynamics + solar radiation pressure · lightness β · optimal 35.26° cone angle · "
           "Mars, Mercury, Venus, sub-L1 pole-sitter, Jupiter cruise, Breakthrough Starshot 0.2c · MIT",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(PRESET_LIST):
        pr, res = simulate(p.key)
        tile = render_frame(pr, res, tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def demo_frames(n: int = 70) -> list[Image.Image]:
    """Earth-to-Mars photonic spiral unfolding, then Starshot relativistic acceleration."""
    frames: list[Image.Image] = []
    p, res = simulate("earth-to-mars-spiral")
    n_mars = int(n * 0.58)
    for k in range(n_mars):
        t = k / max(1, n_mars - 1)
        prog = 0.04 + 0.96 * t
        frames.append(render_frame(p, res, 480, 270, progress=prog,
                                   banner=f"Earth → Mars spiral · day {res.sail.t_days[min(len(res.sail.t_days) - 1, int(prog * (len(res.sail.t_days) - 1)))]:.0f}"))
    frames += [frames[-1]] * 4
    p2, res2 = simulate("starshot-laser-sail")
    n_ls = n - n_mars
    for k in range(n_ls):
        t = k / max(1, n_ls - 1)
        prog = min(1.0, t * 1.25)
        frames.append(render_frame(p2, res2, 480, 270, progress=prog, banner="Starshot · 100 GW laser sail → 0.20c"))
    frames += [frames[-1]] * 6
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    imgs = demo_frames()
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet"]
