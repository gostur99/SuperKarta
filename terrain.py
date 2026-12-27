"""Растеризация OSM и подготовка клеточных полей для симуляции частиц.

Перенесено из старого reach.py (Дейкстра удалена): проекция, центры клеток,
ориентация линий, растеризация дорог/рек/мостов/бродов, поправки C водой.
"""
from __future__ import annotations

import math

import numpy as np

import config
import movement

# Склоны круче порога непроходимы (допущение; см. ASSUMPTIONS).
MAX_SLOPE_DEG = 45.0

ASSUMPTIONS = [
    "Склоны круче 45° (max_slope_deg) считаются непроходимыми (допущение; "
    "проверить атрибуцию порога, DEM грубый ~73 м/пиксель).",
    "Широкая вода WorldCover — жёсткий барьер; мост и брод меняют стоимость только "
    "на клетках с водой/мелкими ручьями и не открывают широкую воду и всю клетку.",
]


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


def dilate_mask(mask: np.ndarray, cells: int) -> np.ndarray:
    """Расширение булевой маски на cells клеток (4-соседство)."""
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for _ in range(max(0, int(cells))):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def _fill_polygon(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, radius_m: float, step: float, n: int) -> None:
    """Закрасить полигон (локальные метры от центра) в булеву маску клеток."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if xs.size < 3:
        return
    x1, y1 = xs, ys
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    ymin, ymax = float(ys.min()), float(ys.max())
    i0 = max(0, int(math.ceil((radius_m - ymax) / step - 0.5)))
    i1 = min(n - 1, int(math.floor((radius_m - ymin) / step - 0.5)))
    if i0 > i1:
        return
    for i in range(i0, i1 + 1):
        y = radius_m - (i + 0.5) * step
        cross = (y1 > y) != (y2 > y)
        if not cross.any():
            continue
        xint = x1[cross] + (y - y1[cross]) * (x2[cross] - x1[cross]) / (y2[cross] - y1[cross])
        xint.sort()
        for a in range(0, xint.size - 1, 2):
            xl, xr = float(xint[a]), float(xint[a + 1])
            j0 = max(0, int(math.ceil((xl + radius_m) / step - 0.5)))
            j1 = min(n - 1, int(math.floor((xr + radius_m) / step - 0.5)))
            if j0 <= j1:
                mask[i, j0:j1 + 1] = True


def rasterize_osm(elements: list[dict], lat0: float, lon0: float, radius_m: float, step: float, n: int) -> dict:
    """Линейные/точечные объекты и landuse-полигоны Overpass -> маски клеток."""
    nn = n * n
    road_idx, road_dx, road_dy = [], [], []
    river_idx, ford_idx, bridge_idx = [], [], []
    settlement = np.zeros((n, n), dtype=bool)
    landuse_vals = set(config.OSM_SETTLEMENT_LANDUSE)

    def fill_ring(ring):
        lats = [p["lat"] for p in ring if "lat" in p and "lon" in p]
        lons = [p["lon"] for p in ring if "lat" in p and "lon" in p]
        if len(lats) < 3:
            return None
        px, py = _project(lats, lons, lat0, lon0)
        _fill_polygon(settlement, px, py, radius_m, step, n)
        return True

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
        if str(tags.get("landuse", "")) in landuse_vals:
            if el.get("type") == "relation":
                for m in el.get("members") or []:
                    if m.get("role") == "inner":
                        continue
                    ring = m.get("geometry") or []
                    if len(ring) >= 3:
                        fill_ring(ring)
            else:
                ring = el.get("geometry") or []
                if len(ring) >= 3:
                    fill_ring(ring)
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
        "settlement": settlement,
        "road_cells": int((road_dir != 255).sum()),
        "river_cells": int(marks(river_idx).sum()),
        "ford_cells": int(marks(ford_idx).sum()),
        "bridge_cells": int(marks(bridge_idx).sum()),
        "settlement_cells": int(settlement.sum()),
    }


def cell_cover_coeffs(c_day, c_night, river, ford, bridge, narrow=None):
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
    water_like = np.zeros(c_d.shape, dtype=bool)
    if narrow is not None:
        water_like |= np.asarray(narrow, dtype=bool)
    if river is not None:
        water_like |= np.asarray(river, dtype=bool)
    if ford is not None:
        # Брод действует только в точке пересечения с водотоком (не на суше).
        m = np.asarray(ford, dtype=bool) & water_like
        c_d[m] = np.minimum(c_d[m], movement.FORD_C_DAY)
        if c_n is not None:
            c_n[m] = np.minimum(c_n[m], movement.FORD_C_NIGHT)
    if bridge is not None:
        # Настил моста меняет стоимость только на воде/ручье под ним, не на всей клетке.
        m = np.asarray(bridge, dtype=bool) & water_like
        c_d[m] = movement.BRIDGE_C_DAY
        if c_n is not None:
            c_n[m] = movement.BRIDGE_C_NIGHT
    return c_d, c_n


def box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Быстрое размытие 2D box-фильтром (окно 2r+1), края — зажимом."""
    if r <= 0:
        return np.asarray(a, dtype=np.float32).copy()
    arr = np.asarray(a, dtype=np.float64)
    w = 2 * r + 1
    # по оси 0
    p = np.pad(arr, ((r + 1, r), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0)
    out = (c[w:] - c[:-w]) / w
    # по оси 1
    p = np.pad(out, ((0, 0), (r + 1, r)), mode="edge")
    c = np.cumsum(p, axis=1)
    out = (c[:, w:] - c[:, :-w]) / w
    return out.astype(np.float32)


def prepare_terrain(
    elevation: np.ndarray,
    c_day: np.ndarray,
    c_night: np.ndarray | None,
    road_dir: np.ndarray | None,
    river: np.ndarray | None,
    ford: np.ndarray | None,
    bridge: np.ndarray | None,
    *,
    eta: np.ndarray,
    water_wide: np.ndarray | None,
    water_narrow: np.ndarray | None,
    radius_m: float,
    start_cell: tuple[int, int] | None = None,
    settlement: np.ndarray | None = None,
) -> dict:
    """Собирает поля клеток для симуляции частиц.

    settlement — маска застройки. Если старт вне застройки, все её клетки
    «поглощают» частицы (выход к жилью); если старт внутри — связная застройка
    вокруг старта разрешена (частицы могут выйти), остальная застройка поглощает.
    """
    z = np.asarray(elevation, dtype=np.float32)
    n = z.shape[0]
    step = 2.0 * radius_m / n
    zf = z.copy()
    bad = ~np.isfinite(zf)
    if bad.any():
        fill = float(np.nanmedian(zf)) if (~bad).any() else 0.0
        zf[bad] = fill
    # градиент высоты: x — на восток (столбцы), y — на север (строки вниз -> минус)
    dzdx = np.gradient(zf, step, axis=1).astype(np.float32)
    dzdy = (-np.gradient(zf, step, axis=0)).astype(np.float32)
    slope_ratio = np.hypot(dzdx, dzdy).astype(np.float32)
    max_slope_deg = float(MAX_SLOPE_DEG)
    if max_slope_deg >= 89.9:
        steep = np.zeros((n, n), dtype=bool)
    else:
        steep = slope_ratio > math.tan(math.radians(max_slope_deg))

    c_d, c_n = cell_cover_coeffs(c_day, c_night, river, ford, bridge, water_narrow)
    # для маршрута: размытая плотность дорог и её градиент (притяжение к дорогам)
    rd = np.full((n, n), 255, dtype=np.uint8) if road_dir is None else np.asarray(road_dir, dtype=np.uint8)
    road_mask = (rd != 255).astype(np.float32)
    road_blur = box_blur(road_mask, max(2, min(8, n // 64)))
    rdy, rdx = np.gradient(road_blur)
    rdx = (rdx * step).astype(np.float32)
    rdy = (-rdy * step).astype(np.float32)  # north
    rnorm = np.maximum(np.hypot(rdx, rdy), 1e-6)
    road_ax = (rdx / rnorm).astype(np.float32)
    road_ay = (rdy / rnorm).astype(np.float32)

    # для «обзора»: направление вверх по сглаженному рельефу
    zblur = box_blur(zf, max(2, min(6, n // 64)))
    zy, zx = np.gradient(zblur)
    zx = (zx * step).astype(np.float32)
    zy = (-zy * step).astype(np.float32)
    znorm = np.maximum(np.hypot(zx, zy), 1e-6)
    up_x = (zx / znorm).astype(np.float32)
    up_y = (zy / znorm).astype(np.float32)

    blocked = np.zeros((n, n), dtype=bool) if water_wide is None else np.array(water_wide, dtype=bool, copy=True)
    # Широкая вода — жёсткий барьер; мост/брод её не открывают (только ручьи).
    blocked |= steep
    passable = ~blocked
    start_blocked = bool(start_cell is not None and blocked[start_cell])

    settle = np.zeros((n, n), dtype=bool) if settlement is None else np.asarray(settlement, dtype=bool).copy()
    start_in_settlement = bool(start_cell is not None and settle[start_cell])
    if start_in_settlement:
        # Связная застройка вокруг старта: не поглощает, из неё можно выйти.
        comp = np.zeros((n, n), dtype=bool)
        comp[start_cell] = True
        stack = [tuple(start_cell)]
        while stack:
            i, j = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n and settle[ii, jj] and not comp[ii, jj]:
                    comp[ii, jj] = True
                    stack.append((ii, jj))
        absorb = settle & ~comp
    else:
        absorb = settle.copy()

    return {
        "n": n,
        "step": step,
        "radius_m": radius_m,
        "elevation": zf,
        "dzdx": dzdx,
        "dzdy": dzdy,
        "c_day": c_d,
        "c_night": c_n,
        "eta": np.asarray(eta, dtype=np.float32),
        "road_dir": rd,
        "road_ax": road_ax,
        "road_ay": road_ay,
        "road_attr": rnorm > 1e-4,
        "up_x": up_x,
        "up_y": up_y,
        "up_attr": znorm > 1e-4,
        "passable": passable,
        "settlement": settle,
        "absorb": absorb,
        "start_in_settlement": start_in_settlement,
        "start_blocked": start_blocked,
        "max_slope_deg": max_slope_deg,
        "slope_ratio": slope_ratio,
        "steep_cells": int(steep.sum()),
        "missing_elev": int(bad.sum()),
    }
