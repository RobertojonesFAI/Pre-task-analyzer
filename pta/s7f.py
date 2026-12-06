"""FAI Sporting Code S7F §7.2 optimized task distance and cylinder touchpoint solver.

Pure-Python / math port of the coordinate-descent geodesy optimizer in
`web/src/scripts/xctask.ts`, supporting both the WGS84 ellipsoid (Vincenty)
and the FAI sphere (R = 6,371,000 m) with sub-metre parity against XCTrack
and `pyxctsk`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

D2R = math.pi / 180.0
WA = 6378137.0
WF = 1.0 / 298.257223563
WB = WA * (1.0 - WF)
FAI_R = 6371000.0
GOLD = (math.sqrt(5.0) - 1.0) / 2.0

LL = tuple[float, float]


def sphere_dist(a: LL, b: LL) -> float:
    """Great-circle distance in metres on the FAI sphere."""
    p1, p2 = a[0] * D2R, b[0] * D2R
    dp, dl = p2 - p1, (b[1] - a[1]) * D2R
    h = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * FAI_R * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def sphere_az(a: LL, b: LL) -> float:
    """Initial azimuth in degrees clockwise from north on the sphere."""
    p1, p2 = a[0] * D2R, b[0] * D2R
    dl = (b[1] - a[1]) * D2R
    return math.atan2(
        math.sin(dl) * math.cos(p2),
        math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl),
    ) / D2R


def sphere_dest(c: LL, az_deg: float, d_m: float) -> LL:
    """Destination `(lat, lon)` at distance `d_m` (metres) and azimuth `az_deg` on the FAI sphere."""
    p1 = c[0] * D2R
    a = az_deg * D2R
    s = d_m / FAI_R
    sin_p2 = math.sin(p1) * math.cos(s) + math.cos(p1) * math.sin(s) * math.cos(a)
    p2 = math.asin(max(-1.0, min(1.0, sin_p2)))
    l2 = c[1] * D2R + math.atan2(
        math.sin(a) * math.sin(s) * math.cos(p1),
        math.cos(s) - math.sin(p1) * math.sin(p2),
    )
    return (p2 / D2R, ((l2 / D2R + 540.0) % 360.0) - 180.0)


def vincenty_inverse(a: LL, b: LL) -> float:
    """Geodesic distance in metres on the WGS84 ellipsoid."""
    la1, lo1 = a
    la2, lo2 = b
    if la1 == la2 and lo1 == lo2:
        return 0.0
    L = (lo2 - lo1) * D2R
    tan_u1 = (1.0 - WF) * math.tan(la1 * D2R)
    cos_u1 = 1.0 / math.sqrt(1.0 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1
    tan_u2 = (1.0 - WF) * math.tan(la2 * D2R)
    cos_u2 = 1.0 / math.sqrt(1.0 + tan_u2 * tan_u2)
    sin_u2 = tan_u2 * cos_u2

    lam = L
    sin_s = cos_s = sig = cos2_a = cos2_sm = 0.0
    for _ in range(200):
        sin_l = math.sin(lam)
        cos_l = math.cos(lam)
        sin_sq_s = (cos_u2 * sin_l) ** 2 + (cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_l) ** 2
        if sin_sq_s == 0.0:
            return 0.0
        sin_s = math.sqrt(sin_sq_s)
        cos_s = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_l
        sig = math.atan2(sin_s, cos_s)
        sin_a = (cos_u1 * cos_u2 * sin_l) / sin_s
        cos2_a = 1.0 - sin_a * sin_a
        cos2_sm = (cos_s - (2.0 * sin_u1 * sin_u2) / cos2_a) if cos2_a != 0.0 else 0.0
        C = (WF / 16.0) * cos2_a * (4.0 + WF * (4.0 - 3.0 * cos2_a))
        lam_p = lam
        lam = L + (1.0 - C) * WF * sin_a * (
            sig + C * sin_s * (cos2_sm + C * cos_s * (-1.0 + 2.0 * cos2_sm * cos2_sm))
        )
        if abs(lam - lam_p) <= 1e-12:
            break
    else:
        return sphere_dist(a, b)

    u_sq = (cos2_a * (WA * WA - WB * WB)) / (WB * WB)
    A = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)))
    B = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)))
    d_s = B * sin_s * (
        cos2_sm
        + (B / 4.0)
        * (
            cos_s * (-1.0 + 2.0 * cos2_sm * cos2_sm)
            - (B / 6.0) * cos2_sm * (-3.0 + 4.0 * sin_s * sin_s) * (-3.0 + 4.0 * cos2_sm * cos2_sm)
        )
    )
    return WB * A * (sig - d_s)


def vincenty_direct(c: LL, az_deg: float, d_m: float) -> LL:
    """Destination `(lat, lon)` at distance `d_m` (metres) and azimuth `az_deg` on WGS84."""
    la, lo = c
    if d_m == 0.0:
        return (la, lo)
    a1 = az_deg * D2R
    sin_a1, cos_a1 = math.sin(a1), math.cos(a1)
    tan_u1 = (1.0 - WF) * math.tan(la * D2R)
    cos_u1 = 1.0 / math.sqrt(1.0 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1
    s1 = math.atan2(tan_u1, cos_a1)
    sin_a = cos_u1 * sin_a1
    cos_sq_a = 1.0 - sin_a * sin_a
    u_sq = (cos_sq_a * (WA * WA - WB * WB)) / (WB * WB)
    A = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)))
    B = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)))

    sig = d_m / (WB * A)
    cos2_sm = sin_s = cos_s = 0.0
    for _ in range(100):
        cos2_sm = math.cos(2.0 * s1 + sig)
        sin_s = math.sin(sig)
        cos_s = math.cos(sig)
        d_s = B * sin_s * (
            cos2_sm
            + (B / 4.0)
            * (
                cos_s * (-1.0 + 2.0 * cos2_sm * cos2_sm)
                - (B / 6.0) * cos2_sm * (-3.0 + 4.0 * sin_s * sin_s) * (-3.0 + 4.0 * cos2_sm * cos2_sm)
            )
        )
        sig_p = sig
        sig = d_m / (WB * A) + d_s
        if abs(sig - sig_p) <= 1e-12:
            break

    cos2_sm = math.cos(2.0 * s1 + sig)
    sin_s = math.sin(sig)
    cos_s = math.cos(sig)
    x = sin_u1 * sin_s - cos_u1 * cos_s * cos_a1
    la2 = math.atan2(sin_u1 * cos_s + cos_u1 * sin_s * cos_a1, (1.0 - WF) * math.sqrt(sin_a * sin_a + x * x))
    lam = math.atan2(sin_s * sin_a1, cos_u1 * cos_s - sin_u1 * sin_s * cos_a1)
    C = (WF / 16.0) * cos_sq_a * (4.0 + WF * (4.0 - 3.0 * cos_sq_a))
    L = lam - (1.0 - C) * WF * sin_a * (
        sig + C * sin_s * (cos2_sm + C * cos_s * (-1.0 + 2.0 * cos2_sm * cos2_sm))
    )
    return (la2 / D2R, ((lo + L / D2R + 540.0) % 360.0) - 180.0)


_Geo = tuple[Callable[[LL, LL], float], Callable[[LL, float, float], LL]]
SPHERE: _Geo = (sphere_dist, sphere_dest)
WGS84: _Geo = (vincenty_inverse, vincenty_direct)


def distance_m(a: LL, b: LL, earth: str = "WGS84") -> float:
    return (WGS84 if earth == "WGS84" else SPHERE)[0](a, b)


def destination(c: LL, az_deg: float, d_m: float, earth: str = "WGS84") -> LL:
    return (WGS84 if earth == "WGS84" else SPHERE)[1](c, az_deg, d_m)


def _best_az(
    geo: _Geo,
    c: LL,
    r: float,
    a: LL,
    b: LL | None,
    az_from: float,
    az_to: float,
    step: float,
) -> float:
    dist_fn, dest_fn = geo

    def f(az: float) -> float:
        p = dest_fn(c, az, r)
        return dist_fn(a, p) + (dist_fn(p, b) if b is not None else 0.0)

    best = az_from
    fb = float("inf")
    az = az_from
    while az <= az_to + 1e-9:
        v = f(az)
        if v < fb:
            fb = v
            best = az
        az += step

    lo = best - step
    hi = best + step
    x1 = hi - GOLD * (hi - lo)
    x2 = lo + GOLD * (hi - lo)
    f1 = f(x1)
    f2 = f(x2)
    tol = max(1e-7, 0.002 / max(r, 1.0) / D2R)
    while hi - lo > tol:
        if f1 < f2:
            hi = x2
            x2 = x1
            f2 = f1
            x1 = hi - GOLD * (hi - lo)
            f1 = f(x1)
        else:
            lo = x1
            x1 = x2
            f1 = f2
            x2 = lo + GOLD * (hi - lo)
            f2 = f(x2)
    mid = 0.5 * (lo + hi)
    return mid if f(mid) <= fb else best


def _path_length(geo: _Geo, pts: list[LL]) -> float:
    dist_fn = geo[0]
    return sum(dist_fn(pts[i - 1], pts[i]) for i in range(1, len(pts)))


def _descend(
    geo: _Geo,
    zones: list[tuple[LL, float, bool]],
    az: list[float],
    window: float | None,
    max_pass: int,
) -> list[LL]:
    dest_fn = geo[1]
    pts: list[LL] = [c if fixed else dest_fn(c, az[i], r) for i, (c, r, fixed) in enumerate(zones)]
    prev = float("inf")
    n = len(zones)
    for p_idx in range(max_pass):
        for i in range(1, n):
            c, r, fixed = zones[i]
            if fixed:
                continue
            b = pts[i + 1] if i + 1 < n else None
            w = window if window is not None else (180.0 if p_idx == 0 else 20.0)
            step = 10.0 if w >= 180.0 else max(w / 6.0, 0.05)
            az[i] = _best_az(geo, c, r, pts[i - 1], b, az[i] - w, az[i] + w, step)
            pts[i] = dest_fn(c, az[i], r)
        length = _path_length(geo, pts)
        if prev - length < 0.001:
            break
        prev = length
    return pts


def _shortest(zones: list[tuple[LL, float, bool]], earth: str = "WGS84") -> list[LL]:
    n = len(zones)
    if n < 2:
        return [z[0] for z in zones]

    starts: list[list[float]] = [
        [
            sphere_az(zones[i][0], zones[i + 1][0])
            if i + 1 < n
            else (sphere_az(zones[i][0], zones[i - 1][0]) if i > 0 else 0.0)
            for i in range(n)
        ]
    ]

    # Forward chain: each touchpoint on its edge nearest the previous point.
    fwd = [0.0] * n
    p = zones[0][0]
    for i in range(1, n):
        fwd[i] = sphere_az(zones[i][0], p)
        p = zones[i][0] if zones[i][2] else sphere_dest(zones[i][0], fwd[i], zones[i][1])
    starts.append(fwd)

    # Backward chain from goal.
    bwd = [0.0] * n
    p = zones[n - 1][0]
    for i in range(n - 2, 0, -1):
        bwd[i] = sphere_az(zones[i][0], p)
        p = zones[i][0] if zones[i][2] else sphere_dest(zones[i][0], bwd[i], zones[i][1])
    bwd[n - 1] = sphere_az(zones[n - 1][0], p)
    starts.append(bwd)

    best_pts: list[LL] | None = None
    best_az: list[float] | None = None
    best_len = float("inf")
    for s in starts:
        az = list(s)
        pts = _descend(SPHERE, zones, az, None, 60)
        length = _path_length(SPHERE, pts)
        if length < best_len:
            best_len = length
            best_pts = pts
            best_az = az

    assert best_pts is not None and best_az is not None
    if earth == "FAI_SPHERE":
        return best_pts
    return _descend(WGS84, zones, best_az, 2.0, 6)


def _normalize_tp(tp: Any) -> tuple[float, float, float, str]:
    if isinstance(tp, dict):
        lat = float(tp["lat"])
        lon = float(tp["lon"])
        rad = float(tp.get("radius_m", tp.get("radius", 0.0)) or 0.0)
        ty = str(tp.get("type") or "").upper()
        return lat, lon, rad, ty
    lat = float(tp[0])
    lon = float(tp[1])
    rad = float(tp[2]) if len(tp) > 2 and tp[2] is not None else 0.0
    ty = str(tp[3] or "").upper() if len(tp) > 3 and tp[3] is not None else ""
    return lat, lon, rad, ty


def optimize_task_route(
    turnpoints: Sequence[Any],
    goal_type: str = "CYLINDER",
    earth: str = "WGS84",
) -> dict[str, Any]:
    """Compute exact FAI S7F §7.2 optimized task distance, speed-section distance, and touchpoints.

    Parameters
    ----------
    turnpoints:
        Sequence of turnpoint dicts (`lat`, `lon`, `radius_m`/`radius`, optional `type`)
        or sequences `[lat, lon, radius_m?, type?]`, ordered from takeoff to goal.
    goal_type:
        `"CYLINDER"` (default) or `"LINE"`.
    earth:
        `"WGS84"` (default) or `"FAI_SPHERE"`.
    """
    norm = [_normalize_tp(tp) for tp in turnpoints]
    n = len(norm)
    if n < 2:
        return {
            "task_km": None,
            "ss_km": None,
            "centres_km": None,
            "route": [[lat, lon] for lat, lon, _, _ in norm],
        }

    geo = WGS84 if earth == "WGS84" else SPHERE
    goal_is_line = str(goal_type).upper() == "LINE"

    def _zones_up_to(up_to: int) -> list[tuple[LL, float, bool]]:
        return [
            (
                (norm[i][0], norm[i][1]),
                norm[i][2],
                bool(i == 0 or norm[i][2] <= 0.0 or (i == n - 1 and i == up_to and goal_is_line)),
            )
            for i in range(up_to + 1)
        ]

    route = _shortest(_zones_up_to(n - 1), earth)
    task_km = _path_length(geo, route) / 1000.0
    centres_km = sum(
        geo[0]((norm[i - 1][0], norm[i - 1][1]), (norm[i][0], norm[i][1]))
        for i in range(1, n)
    ) / 1000.0

    sss = next((i for i, (_, _, _, ty) in enumerate(norm) if ty == "SSS"), -1)
    ess = next((i for i, (_, _, _, ty) in enumerate(norm) if ty == "ESS"), -1)
    if ess < 0:
        ess = n - 1

    ss_km: float | None = None
    start_idx = max(sss, 0)
    if ess > start_idx:
        to_ess = route if ess == n - 1 else _shortest(_zones_up_to(ess), earth)
        ss_km = _path_length(geo, to_ess[start_idx:]) / 1000.0

    return {
        "task_km": task_km,
        "ss_km": ss_km if ss_km is not None else task_km,
        "centres_km": centres_km,
        "route": [[round(la, 6), round(lo, 6)] for la, lo in route],
    }
