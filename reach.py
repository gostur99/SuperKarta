"""Расчёт дальности ухода (достижимой области) от одной точки.

Модуль намеренно не знает про FastAPI и кэш: на вход — массивы сетки
(высоты, коэффициенты покрова, маски OSM), на выход — поле времени прибытия
и метрики. Это позволяет позже подключать сценарные слои и POD без переделки
ядра.

Модель (см. README и movement.py):
  * локальная равнопромежуточная сетка n×n на квадрате 2R×2R, шаг d=2R/n;
  * 16 соседей: 8 обычных (орто/диагональ) + 8 ходов конём; диагональ и ход
    конём запрещены, если пересекаемая промежуточная клетка непроходима;
  * направленный уклон s=(z_j-z_i)/l -> скорость Тоблера;
  * скорость v = v_Тоблер / C_покров(день/ночь) * k_темпа;
  * активная стоимость ребра c = l / (1000 v) часов;
  * календарная Дейкстра: движение в разрешённые окна (световой день и
    суточный бюджет ходовых часов), вне окон — ожидание в клетке.
"""
from __future__ import annotations

import bisect
import calendar
import heapq
import math
from array import array
from datetime import datetime, timedelta, timezone

import numpy as np

import config
import movement

INF = float("inf")
DIRS_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
KNIGHT_DIRS = [
    (-1, -2), (-1, 2), (1, -2), (1, 2),
    (-2, -1), (-2, 1), (2, -1), (2, 1),
]
DIRS = DIRS_8 + KNIGHT_DIRS
DIR_NAMES_8 = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]
DIR_NAMES_16 = ["С", "ССВ", "СВ", "ВСВ", "В", "ВЮВ", "ЮВ", "ЮЮВ",
                "Ю", "ЮЮЗ", "ЮЗ", "ЗЮЗ", "З", "ЗСЗ", "СЗ", "ССЗ"]


# --------------------------------------------------------------------------
# Время суток: солнечная высота по NOAA (офлайн, без сети)
# --------------------------------------------------------------------------
def parse_start_datetime(value: str | None, tz_offset_h: float) -> datetime | None:
    """ISO-строка -> aware datetime (наивная трактуется в часовом поясе tz_offset_h)."""
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"неверная дата/время (ожидается ISO 8601): {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=float(tz_offset_h))))
    return dt


def _solar_elevation_deg(dt_utc: datetime, lat_deg: float, lon_deg: float) -> float:
    """Высота Солнца, градусы (приближение NOAA)."""
    doy = dt_utc.timetuple().tm_yday
    days = 366 if calendar.isleap(dt_utc.year) else 365
    hour = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    gamma = 2.0 * math.pi / days * (doy - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )
    true_solar_min = hour * 60.0 + eqtime + 4.0 * lon_deg
    hour_angle = math.radians(true_solar_min / 4.0 - 180.0)
    lat = math.radians(lat_deg)
    cos_z = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    cos_z = max(-1.0, min(1.0, cos_z))
    return 90.0 - math.degrees(math.acos(cos_z))


def daylight_intervals(
    lat: float, lon: float, start_local: datetime | None, horizon_h: float
) -> list[tuple[float, float]] | None:
    """Интервалы светового дня в часах от старта [0, horizon_h].

    None означает «дата/время не заданы» — освещённость не учитывается.
    Порог — стандартный восход/закат (высота центра Солнца > -0.833°).
    """
    if start_local is None:
        return None
    start_utc = start_local.astimezone(timezone.utc)
    threshold = -0.833
    step_h = 10.0 / 60.0
    times = [0.0]
    while times[-1] < horizon_h - 1e-9:
        times.append(min(horizon_h, times[-1] + step_h))

    def elevation(t_h: float) -> float:
        return _solar_elevation_deg(start_utc + timedelta(hours=t_h), lat, lon) - threshold

    vals = [elevation(t) for t in times]
    day = vals[0] > 0.0
    intervals: list[tuple[float, float]] = []
    start = 0.0 if day else None
    for k in range(1, len(times)):
        now_day = vals[k] > 0.0
        if now_day != day:
            lo, hi = times[k - 1], times[k]
            slo = vals[k - 1]
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                sm = elevation(mid)
                if (slo > 0.0) == (sm > 0.0):
                    lo, slo = mid, sm
                else:
                    hi = mid
            cross = 0.5 * (lo + hi)
            if day:
                if cross > start:
                    intervals.append((start, cross))
                start = None
            else:
                start = cross
            day = now_day
    if day and start is not None and horizon_h > start:
        intervals.append((start, horizon_h))
    return [(a, b) for a, b in intervals if b - a > 1e-7]


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for a, b in intervals[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            if b > pb:
                merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def build_allowed_intervals(
    horizon_h: float,
    mode: str,
    budgets: tuple[float, ...] | None,
    day_intervals: list[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    """Разрешённые окна движения (активные часы = календарные внутри окна).

    mode="day_only": окна = световой день, обрезанный суточным бюджетом;
    mode="round_the_clock": окна = сутки от старта, обрезанные бюджетом;
    budgets=None: без ограничения усталости (сценарий чувствительности).
    """
    if mode not in ("day_only", "round_the_clock"):
        raise ValueError(f"неизвестный режим суток: {mode!r}")
    if horizon_h <= 0:
        return []
    nblocks = int(math.ceil((horizon_h - 1e-9) / 24.0))
    if mode == "round_the_clock":
        if not budgets:
            return [(0.0, horizon_h)]
        out: list[tuple[float, float]] = []
        for d in range(nblocks):
            bs = 24.0 * d
            if bs >= horizon_h - 1e-9:
                break
            budget = float(budgets[min(d, len(budgets) - 1)])
            span = min(budget, horizon_h - bs)
            if span > 1e-9:
                out.append((bs, bs + span))
        return _merge_intervals(out)

    day = day_intervals if day_intervals is not None else [(0.0, horizon_h)]
    if not budgets:
        return _merge_intervals([(max(0.0, a), min(horizon_h, b)) for a, b in day if min(horizon_h, b) > max(0.0, a)])
    out = []
    for d in range(nblocks):
        bs = 24.0 * d
        if bs >= horizon_h - 1e-9:
            break
        be = min(bs + 24.0, horizon_h)
        rem = float(budgets[min(d, len(budgets) - 1)])
        if rem <= 0:
            continue
        for a, b in day:
            lo, hi = max(a, bs), min(b, be)
            if hi - lo <= 1e-9:
                continue
            take = min(hi - lo, rem)
            if take > 1e-9:
                out.append((lo, lo + take))
                rem -= take
            if rem <= 1e-12:
                break
    return _merge_intervals(out)


# --------------------------------------------------------------------------
# Растеризация OSM (дороги/тропы, реки/ручьи, мосты, броды)
# --------------------------------------------------------------------------
def _project(lat, lon, lat0, lon0):
    x = (np.asarray(lon, dtype=np.float64) - lon0) * config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))
    y = (np.asarray(lat, dtype=np.float64) - lat0) * config.M_PER_DEG_LAT
    return x, y


def cell_center_latlon(i, j, lat0, lon0, radius_m, step, n):
    """Широта/долгота центра клетки (i — строка с севера)."""
    x = -radius_m + (np.asarray(j, dtype=np.float64) + 0.5) * step
    y = radius_m - (np.asarray(i, dtype=np.float64) + 0.5) * step
    lat = lat0 + y / config.M_PER_DEG_LAT
    lon = lon0 + x / (config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0)))
    return lat, lon


def orient_code(east: float, north: float) -> int:
    """Ориентация линии без направления: 0 гориз., 1 верт., 2 СВ-ЮЗ, 3 СЗ-ЮВ."""
    e, nv = abs(east), abs(north)
    scores = (e, nv, abs(east + north) / math.sqrt(2.0), abs(east - north) / math.sqrt(2.0))
    return int(max(range(4), key=lambda k: scores[k]))


DIR_ORIENT = [orient_code(dj, -di) for di, dj in DIRS]


def rasterize_osm(elements: list[dict], lat0: float, lon0: float, radius_m: float, step: float, n: int) -> dict:
    """Линейные/точечные объекты Overpass -> маски клеток для расчёта.

    Возвращает road_dir (255 = нет дороги, иначе код ориентации 0..3),
    river, ford, bridge (bool-маски n×n).
    """
    nn = n * n
    road_idx, road_dx, road_dy = [], [], []
    river_idx, ford_idx, bridge_idx = [], [], []

    def flat_cells(xs, ys):
        ix = np.floor((xs + radius_m) / step).astype(np.int64)
        iy = np.floor((radius_m - ys) / step).astype(np.int64)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        return iy[ok] * n + ix[ok]

    for el in elements:
        tags = el.get("tags") or {}
        if el.get("type") == "node":
            if "ford" in tags and "lat" in el and "lon" in el:
                x, y = _project([el["lat"]], [el["lon"]], lat0, lon0)
                fc = flat_cells(x, y)
                if fc.size:
                    ford_idx.append(fc)
            continue
        geometry = el.get("geometry") or []
        if len(geometry) < 2:
            continue
        is_ford = (tags.get("ford") not in (None, "no")) or tags.get("highway") == "ford"
        is_water = "waterway" in tags
        is_bridge = tags.get("bridge") not in (None, "no")
        is_road = ("highway" in tags) and not is_ford
        if not (is_road or is_water or is_ford or is_bridge):
            continue
        lats = [p["lat"] for p in geometry if "lat" in p]
        lons = [p["lon"] for p in geometry if "lon" in p]
        if len(lats) < 2:
            continue
        xs, ys = _project(lats, lons, lat0, lon0)
        for k in range(len(xs) - 1):
            x0, y0, x1, y1 = xs[k], ys[k], xs[k + 1], ys[k + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 1e-6:
                continue
            n_s = max(1, int(math.ceil(seg_len / max(step * 0.5, 1e-6))))
            ts = (np.arange(n_s, dtype=np.float64) + 0.5) / n_s
            sx = x0 + (x1 - x0) * ts
            sy = y0 + (y1 - y0) * ts
            fc = flat_cells(sx, sy)
            if not fc.size:
                continue
            if is_road:
                w = seg_len / n_s
                road_idx.append(fc)
                road_dx.append(np.full(fc.size, (x1 - x0) / seg_len * w))
                road_dy.append(np.full(fc.size, (y1 - y0) / seg_len * w))
            if is_water:
                river_idx.append(fc)
            if is_ford:
                ford_idx.append(fc)
            if is_bridge:
                bridge_idx.append(fc)

    road_dir = np.full(nn, 255, dtype=np.uint8)
    if road_idx:
        idx = np.concatenate(road_idx)
        wdx = np.concatenate(road_dx)
        wdy = np.concatenate(road_dy)
        vx = np.bincount(idx, weights=wdx, minlength=nn)
        vy = np.bincount(idx, weights=wdy, minlength=nn)
        present = np.bincount(idx, minlength=nn) > 0
        scores = np.stack([
            np.abs(vx), np.abs(vy),
            np.abs(vx + vy) / math.sqrt(2.0), np.abs(vx - vy) / math.sqrt(2.0),
        ])
        ori = np.argmax(scores, axis=0).astype(np.uint8)
        road_dir = np.where(present, ori, 255).astype(np.uint8)

    def marks(parts):
        m = np.zeros(nn, dtype=bool)
        if parts:
            m[np.concatenate(parts)] = True
        return m.reshape(n, n)

    return {
        "road_dir": road_dir.reshape(n, n),
        "river": marks(river_idx),
        "ford": marks(ford_idx),
        "bridge": marks(bridge_idx),
        "road_cells": int((road_dir != 255).sum()),
        "river_cells": int(marks(river_idx).sum()),
        "ford_cells": int(marks(ford_idx).sum()),
        "bridge_cells": int(marks(bridge_idx).sum()),
    }


# --------------------------------------------------------------------------
# Ядро: рёбра и календарная Дейкстра
# --------------------------------------------------------------------------
def _cell_cover_coeffs(c_day, c_night, river, ford, bridge, narrow=None):
    """Клеточные C с учётом воды/рек/бродов/мостов (копии, float32)."""
    c_d = np.array(c_day, dtype=np.float32, copy=True)
    c_n = None if c_night is None else np.array(c_night, dtype=np.float32, copy=True)
    if narrow is not None:
        c_d[narrow] = np.maximum(c_d[narrow], movement.NARROW_WATER_C_DAY)
        if c_n is not None:
            c_n[narrow] = np.maximum(c_n[narrow], movement.NARROW_WATER_C_NIGHT)
    if river is not None:
        c_d[river] = np.maximum(c_d[river], movement.RIVER_C_DAY)
        if c_n is not None:
            c_n[river] = np.maximum(c_n[river], movement.RIVER_C_NIGHT)
    if ford is not None:
        c_d[ford] = np.minimum(c_d[ford], movement.FORD_C_DAY)
        if c_n is not None:
            c_n[ford] = np.minimum(c_n[ford], movement.FORD_C_NIGHT)
    if bridge is not None:
        c_d[bridge] = movement.BRIDGE_C_DAY
        if c_n is not None:
            c_n[bridge] = movement.BRIDGE_C_NIGHT
    return c_d, c_n


def _to_array_f32(a: np.ndarray) -> array:
    out = array("f")
    out.frombytes(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return out


def _to_array_i32(a: np.ndarray) -> array:
    out = array("i")
    out.frombytes(np.ascontiguousarray(a, dtype=np.int32).tobytes())
    return out


def build_edges(
    elevation: np.ndarray,
    c_day_cell: np.ndarray,
    c_night_cell: np.ndarray | None,
    road_dir: np.ndarray | None,
    *,
    radius_m: float,
    tempo: float,
    mode: str,
    calibration_min_kmh: float,
    steep_slope: float = 0.5,
    passable: np.ndarray | None = None,
) -> list[dict]:
    """Предрасчёт направленных рёбер 16-связного графа (8 соседей + ходы конём)."""
    z = np.asarray(elevation, dtype=np.float32)
    n = z.shape[0]
    nn = n * n
    step = 2.0 * radius_m / n
    zf = z.ravel()
    cd = c_day_cell.ravel().astype(np.float32)
    cn = c_night_cell.ravel().astype(np.float32) if (mode == "round_the_clock" and c_night_cell is not None) else None
    rd = None if road_dir is None else road_dir.ravel()
    pass_mask = np.ones(nn, dtype=bool) if passable is None else np.asarray(passable, dtype=bool).ravel()
    grid_idx = np.arange(nn, dtype=np.int32).reshape(n, n)

    edges: list[dict] = []
    for d, (di, dj) in enumerate(DIRS):
        adi, adj = abs(di), abs(dj)
        if adi and adj:
            l_factor = math.sqrt(5.0) if max(adi, adj) == 2 else math.sqrt(2.0)
        else:
            l_factor = 1.0
        l_m = step * l_factor
        r0, r1 = max(0, -di), min(n, n - di)
        c0, c1 = max(0, -dj), min(n, n - dj)
        if r1 <= r0 or c1 <= c0:
            continue
        u_mat = grid_idx[r0:r1, c0:c1]
        v_mat = grid_idx[r0 + di:r1 + di, c0 + dj:c1 + dj]
        u = u_mat.ravel()
        v = v_mat.ravel()
        keep = pass_mask[u] & pass_mask[v]
        if adi and adj:
            if max(adi, adj) == 2:
                # ход конём пересекает две промежуточные клетки
                if adj == 2:
                    sj = 1 if dj > 0 else -1
                    o1 = grid_idx[r0:r1, c0 + sj:c1 + sj].ravel()
                    o2 = grid_idx[r0 + di:r1 + di, c0 + sj:c1 + sj].ravel()
                else:
                    si = 1 if di > 0 else -1
                    o1 = grid_idx[r0 + si:r1 + si, c0:c1].ravel()
                    o2 = grid_idx[r0 + si:r1 + si, c0 + dj:c1 + dj].ravel()
                keep &= pass_mask[o1] & pass_mask[o2]
            else:
                # диагональ запрещена, если хотя бы одна смежная ортогональная клетка непроходима
                o1 = grid_idx[r0 + di:r1 + di, c0:c1].ravel()
                o2 = grid_idx[r0:r1, c0 + dj:c1 + dj].ravel()
                keep &= pass_mask[o1] & pass_mask[o2]
        u = u[keep]
        v = v[keep]

        nbr = np.full(nn, -1, dtype=np.int32)
        cost_d = np.full(nn, np.inf, dtype=np.float32)
        cost_n = np.full(nn, np.inf, dtype=np.float32) if cn is not None else None
        steep = np.zeros(nn, dtype=np.uint8)
        if u.size == 0:
            edges.append({
                "nbr": _to_array_i32(nbr), "day": _to_array_f32(cost_d),
                "night": _to_array_f32(cost_n) if cost_n is not None else None,
                "len_m": l_m, "limit_h": l_m / (1000.0 * calibration_min_kmh), "steep": bytearray(nn),
            })
            continue

        c_day_e = 0.5 * (cd[u] + cd[v])
        c_night_e = None if cn is None else 0.5 * (cn[u] + cn[v])
        if rd is not None and d < len(DIRS_8):
            ori = DIR_ORIENT[d]
            road_present = (rd[u] != 255) & (rd[v] != 255)
            aligned = road_present & ((rd[u] == ori) | (rd[v] == ori))
            c_day_e = np.where(aligned, movement.ROAD_C_DAY, c_day_e).astype(np.float32)
            if c_night_e is not None:
                c_night_e = np.where(aligned, movement.ROAD_C_NIGHT, c_night_e).astype(np.float32)

        dz = zf[v] - zf[u]
        dz = np.where(np.isfinite(dz), dz, 0.0)
        s = dz / l_m
        speed_t = movement.tobler_speed_kmh(s)
        speed_t = np.maximum(speed_t, 1e-6)
        denom = 1000.0 * speed_t * float(tempo)
        cost_day_e = (l_m * c_day_e / denom).astype(np.float32)
        nbr[u] = v
        cost_d[u] = cost_day_e
        if cost_n is not None:
            cost_n[u] = (l_m * c_night_e / denom).astype(np.float32)
        steep[u] = (np.abs(s) > steep_slope).astype(np.uint8)
        edges.append({
            "nbr": _to_array_i32(nbr),
            "day": _to_array_f32(cost_d),
            "night": _to_array_f32(cost_n) if cost_n is not None else None,
            "len_m": l_m,
            "limit_h": l_m / (1000.0 * calibration_min_kmh),
            "steep": bytearray(steep.tobytes()),
        })
    return edges


def _arrive(t: float, need: float, starts: list[float], ends: list[float]) -> float:
    """Самое раннее время прибытия: потратить need активных часов начиная с t."""
    if need <= 0.0:
        return t
    if not starts or need == INF or not math.isfinite(need):
        return INF
    i = bisect.bisect_right(ends, t)
    if i >= len(starts):
        return INF
    if t < starts[i]:
        t = starts[i]
    while True:
        avail = ends[i] - t
        if need <= avail + 1e-12:
            return t + need
        need -= avail
        i += 1
        if i >= len(starts):
            return INF
        t = starts[i]


def _is_day(t: float, d_starts: list[float] | None, d_ends: list[float] | None) -> bool:
    if d_starts is None:
        return True
    i = bisect.bisect_right(d_ends, t)
    return i < len(d_starts) and t >= d_starts[i]


def compute_reach(
    elevation: np.ndarray,
    c_day_cell: np.ndarray,
    c_night_cell: np.ndarray | None,
    road_dir: np.ndarray | None,
    river: np.ndarray | None,
    ford: np.ndarray | None,
    bridge: np.ndarray | None,
    *,
    lat0: float,
    lon0: float,
    radius_km: float,
    horizon_h: float,
    mode: str = "day_only",
    tempo: float = 1.0,
    budgets: tuple[float, ...] | None = movement.SCHEDULE_BUDGETS_H,
    start_datetime: datetime | None = None,
    steep_slope: float = 0.5,
    calibration_min_kmh: float = movement.CALIBRATION_MIN_KMH,
    passable: np.ndarray | None = None,
    water_wide: np.ndarray | None = None,
    water_narrow: np.ndarray | None = None,
    profile_step_h: float = 0.5,
) -> dict:
    """Календарная Дейкстра от центра клетки (n//2, n//2) на горизонте horizon_h.

    water_wide — клетки широкой воды (барьер, кроме моста/брода);
    water_narrow — узкая вода (проходима с высоким C).
    """
    if mode not in ("day_only", "round_the_clock"):
        raise ValueError(f"неизвестный режим суток: {mode!r}")
    if tempo <= 0:
        raise ValueError("темп должен быть > 0")
    if horizon_h <= 0:
        raise ValueError("горизонт должен быть > 0")
    z = np.asarray(elevation, dtype=np.float32)
    n = z.shape[0]
    nn = n * n
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    cell_area_km2 = (step / 1000.0) ** 2

    day_intervals = daylight_intervals(lat0, lon0, start_datetime, horizon_h)
    allowed = build_allowed_intervals(horizon_h, mode, budgets, day_intervals)
    a_starts = [a for a, _ in allowed]
    a_ends = [b for _, b in allowed]
    d_starts = None if day_intervals is None else [a for a, _ in day_intervals]
    d_ends = None if day_intervals is None else [b for _, b in day_intervals]

    narrow = None if water_narrow is None else np.asarray(water_narrow, dtype=bool)
    blocked = np.zeros((n, n), dtype=bool) if water_wide is None else np.array(water_wide, dtype=bool, copy=True)
    if ford is not None:
        blocked &= ~ford
    if bridge is not None:
        blocked &= ~bridge
    blocked[n // 2, n // 2] = False  # стартовая клетка всегда проходима
    pass_mask = ~blocked
    if passable is not None:
        pass_mask &= np.asarray(passable, dtype=bool)

    c_d, c_n = _cell_cover_coeffs(c_day_cell, c_night_cell, river, ford, bridge, narrow)
    edges = build_edges(
        z, c_d, c_n, road_dir, radius_m=radius_m, tempo=tempo, mode=mode,
        calibration_min_kmh=calibration_min_kmh, steep_slope=steep_slope, passable=pass_mask,
    )

    s_idx = (n // 2) * n + (n // 2)
    # Компактные массивы: на n=1024 Python-списки float/int заняли бы сотни МБ.
    dist = array("d", [INF]) * nn
    pred = array("i", [-1]) * nn
    plen = array("d", [0.0]) * nn
    flagged = bytearray(nn)
    steep_flag = bytearray(nn)
    dist[s_idx] = 0.0
    heap = [(0.0, s_idx)]
    heappop, heappush = heapq.heappop, heapq.heappush
    T = float(horizon_h)
    eps = 1e-9
    T_eps = T + eps
    arrive = _arrive
    is_day_fn = _is_day
    edge_data = [
        (e["nbr"], e["day"], e["night"], e["steep"], e["len_m"], e["limit_h"])
        for e in edges
    ]
    has_night = any(e[2] is not None for e in edge_data)
    del edges

    while heap:
        t, u = heappop(heap)
        if t > dist[u] + 1e-12:
            continue
        if t > T_eps:
            break
        base_len = plen[u]
        fu = flagged[u]
        su = steep_flag[u]
        day_now = True if not has_night else is_day_fn(t, d_starts, d_ends)
        for nbr, cost_day, cost_night, steep, len_m, limit_h in edge_data:
            v = nbr[u]
            if v < 0:
                continue
            cost = cost_night[u] if (cost_night is not None and not day_now) else cost_day[u]
            if cost == INF:
                continue
            arr = arrive(t, cost, a_starts, a_ends)
            if arr > T_eps or arr >= dist[v] - 1e-12:
                continue
            dist[v] = arr
            pred[v] = u
            plen[v] = base_len + len_m
            flagged[v] = 1 if (fu or cost > limit_h) else 0
            steep_flag[v] = 1 if (su or steep[u]) else 0
            heappush(heap, (arr, v))
    del edge_data

    dist_np = np.frombuffer(dist, dtype=np.float64).reshape(n, n)
    reach = np.isfinite(dist_np) & (dist_np <= T + 1e-7)
    plen_np = np.frombuffer(plen, dtype=np.float64).reshape(n, n)
    flagged_np = np.frombuffer(flagged, dtype=np.uint8).reshape(n, n).astype(bool)
    steep_np = np.frombuffer(steep_flag, dtype=np.uint8).reshape(n, n).astype(bool)

    # Координаты центров клеток относительно центра стартовой клетки:
    # внутриклеточное смещение точки старта не учитывается (ошибка ≤ полушага).
    s_i, s_j = divmod(s_idx, n)
    xs = ((np.arange(n, dtype=np.float64) - s_j) * step)[None, :]
    ys = (-(np.arange(n, dtype=np.float64) - s_i) * step)[:, None]
    r_grid = np.hypot(xs, ys)
    reach_mask = reach
    if not reach_mask[s_i, s_j]:
        reach_mask[s_i, s_j] = True
    rr = np.where(reach_mask, r_grid, -1.0)
    far_flat = int(np.argmax(rr))
    fi, fj = divmod(far_flat, n)
    r_max_km = float(r_grid[fi, fj] / 1000.0)

    area_km2 = float(reach_mask.sum() * cell_area_km2)
    r_eff_km = math.sqrt(area_km2 / math.pi)
    l_max_km = float(plen_np[reach_mask].max() / 1000.0) if reach_mask.any() else 0.0

    reach_idx = np.flatnonzero(reach_mask.ravel())
    r_flat = r_grid.ravel()
    bearing = np.degrees(np.arctan2(xs, ys)) % 360.0
    b_flat = np.broadcast_to(bearing, (n, n)).ravel()
    b_r = b_flat[reach_idx]
    r_r = r_flat[reach_idx] / 1000.0
    dirs_out: dict[str, list[dict]] = {}
    for sectors, names in ((8, DIR_NAMES_8), (16, DIR_NAMES_16)):
        width = 360.0 / sectors
        sec = np.floor(((b_r + width / 2.0) % 360.0) / width).astype(np.int64) % sectors
        res = np.zeros(sectors, dtype=np.float64)
        np.maximum.at(res, sec, r_r)
        dirs_out[str(sectors)] = [
            {"dir": names[k], "angle_deg": round(k * width, 1), "r_km": round(float(res[k]), 3)}
            for k in range(sectors)
        ]

    # R(T') и площадь для любого T' <= T из одного поля времён.
    d_flat = dist_np.ravel()[reach_idx]
    order = np.argsort(d_flat)
    sorted_t = d_flat[order]
    sorted_r = (r_flat[reach_idx][order]) / 1000.0
    prefix_r = np.maximum.accumulate(sorted_r) if sorted_r.size else sorted_r
    step_prof = profile_step_h if profile_step_h and profile_step_h > 0 else 0.5
    if horizon_h <= step_prof:
        tq = np.array([horizon_h])
    else:
        count = max(1, int(math.ceil(horizon_h / step_prof)))
        tq = np.linspace(horizon_h / count, horizon_h, count)
    by_time = []
    for t_val in tq:
        cnt = int(np.searchsorted(sorted_t, float(t_val) + 1e-7, side="right"))
        by_time.append({
            "t_h": round(float(t_val), 3),
            "r_max_km": round(float(prefix_r[cnt - 1]) if cnt else 0.0, 3),
            "area_km2": round(cnt * cell_area_km2, 3),
        })

    # Маршрут до наиболее удалённой достижимой клетки (по предшественникам).
    path_cells = []
    cur = far_flat
    guard = 0
    while cur >= 0 and guard <= nn:
        path_cells.append(cur)
        if cur == s_idx:
            break
        cur = pred[cur]
        guard += 1
    path_cells.reverse()
    path = [[round(float(lat0), 6), round(float(lon0), 6)]]
    for idx in path_cells:
        ci, cj = divmod(idx, n)
        la, lo = cell_center_latlon(ci, cj, lat0, lon0, radius_m, step, n)
        path.append([round(float(la), 6), round(float(lo), 6)])
    far_lat, far_lon = cell_center_latlon(fi, fj, lat0, lon0, radius_m, step, n)
    far_arrival = float(dist_np[fi, fj]) if np.isfinite(dist_np[fi, fj]) else 0.0

    metrics = {
        "R_max_km": round(r_max_km, 3),
        "L_max_km": round(l_max_km, 3),
        "area_km2": round(area_km2, 3),
        "R_eff_km": round(r_eff_km, 3),
        "reachable_cells": int(reach_mask.sum()),
        "far_point": {
            "lat": round(float(far_lat), 6), "lon": round(float(far_lon), 6),
            "distance_km": round(r_max_km, 3), "arrival_h": round(far_arrival, 3),
        },
        "path": path,
        "R_by_direction": dirs_out,
        "R_by_time": by_time,
    }
    flags = {
        "below_calibration_cells": int(flagged_np[reach_mask].sum()),
        "steep_slope_cells": int(steep_np[reach_mask].sum()),
        "far_point_below_calibration": bool(flagged_np[fi, fj]),
        "far_point_steep": bool(steep_np[fi, fj]),
        "calibration_min_kmh": calibration_min_kmh,
        "steep_slope_threshold": steep_slope,
    }
    return {
        "dist_h": dist_np,
        "plen_m": plen_np,
        "reach": reach_mask,
        "reach_at_T": reach,
        "flagged": flagged_np,
        "steep": steep_np,
        "metrics": metrics,
        "flags": flags,
        "allowed_intervals_h": [[round(a, 4), round(b, 4)] for a, b in allowed],
        "daylight_intervals_h": None if day_intervals is None else [[round(a, 3), round(b, 3)] for a, b in day_intervals],
        "grid": {"n": n, "step_m": step, "radius_km": radius_km},
    }


def edge_reached(reach_at_t: np.ndarray) -> bool:
    """Достигнута ли внешняя граница квадрата расчёта."""
    m = np.asarray(reach_at_t, dtype=bool)
    return bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())


def overlay_rgba(res: dict, horizon_h: float) -> np.ndarray:
    """RGBA-картинка достижимой области (n×n, север сверху) для Leaflet."""
    dist = res["dist_h"]
    reach = res["reach_at_T"]
    flagged = res["flagged"]
    n = dist.shape[0]
    frac = np.clip(dist / max(float(horizon_h), 1e-9), 0.0, 1.0)
    rgba = np.zeros((n, n, 4), dtype=np.uint8)
    # от зелёного (рано) к синему (у предела T)
    rgba[..., 0] = (34 + (37 - 34) * frac).astype(np.uint8)
    rgba[..., 1] = (197 + (99 - 197) * frac).astype(np.uint8)
    rgba[..., 2] = (94 + (235 - 94) * frac).astype(np.uint8)
    rgba[..., 3] = np.where(reach, (155 - 65 * frac).astype(np.uint8), 0)
    if flagged.any():
        fm = reach & flagged
        rgba[fm] = (249, 115, 22, 175)
    return rgba
