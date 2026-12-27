"""Растеризация: палитра WorldCover, склейка тайлов, агрегация в сетку расчёта.

Формат результата — numpy-массивы (numpy .npz на диске + PNG-слой для карты),
чтобы по ним можно было считать стоимость движения.
"""
from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
from PIL import Image

import config
import sources

# --- точная палитра WorldCover: цвет -> id класса (LUT на 2^24) ---
LUT = np.full(1 << 24, config.UNKNOWN_CLASS, dtype=np.uint8)
DISPLAY_LUT = np.zeros((256, 4), dtype=np.uint8)  # id класса -> RGBA (неизвестный = прозрачный)
for _cid, (_rgb, _name) in config.CLASSES.items():
    LUT[(_rgb[0] << 16) | (_rgb[1] << 8) | _rgb[2]] = _cid
    DISPLAY_LUT[_cid] = (*config.DISPLAY_RGB[_cid], 255)
KNOWN_LUT = np.zeros(256, dtype=bool)
KNOWN_LUT[list(config.CLASSES)] = True
del _cid, _rgb, _name


def classify(rgba: Image.Image) -> np.ndarray:
    """PNG -> массив id классов (точное совпадение цвета, без «ближайшего»)."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.uint32)
    packed = (arr[..., 0] << 16) | (arr[..., 1] << 8) | arr[..., 2]
    cls = LUT[packed]  # индексация LUT уже создаёт новый массив
    cls[arr[..., 3] == 0] = config.NODATA_CLASS
    return cls


def decode_terrarium(img: Image.Image) -> np.ndarray:
    """Terrarium PNG -> высоты в метрах."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return arr[..., 0] * 256.0 + arr[..., 1] + arr[..., 2] / 256.0 - 32768.0


async def _decode_cached(path: Path, decode, refetch):
    """Открыть PNG из кэша; битый файл удалить и скачать заново."""
    try:
        with Image.open(path) as img:
            return decode(img)
    except OSError:
        path.unlink(missing_ok=True)
        fresh = await refetch()
        with Image.open(fresh) as img:
            return decode(img)


# --------------------------------------------------------------------------
# Склейка тайлов
# --------------------------------------------------------------------------
async def load_landcover(bbox: tuple[float, float, float, float]):
    """bbox (lat_min, lon_min, lat_max, lon_max) -> (classes, lat_rows, lon_cols)."""
    lat_min, lon_min, lat_max, lon_max = bbox
    deg, px = config.WORLDCOVER_TILE_DEG, config.WORLDCOVER_TILE_PX
    i0, i1 = math.floor(lat_min / deg), math.floor(lat_max / deg)
    j0, j1 = math.floor(lon_min / deg), math.floor(lon_max / deg)
    keys = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    paths = await asyncio.gather(*(sources.worldcover_tile(i, j) for i, j in keys))

    mosaic = np.full(((i1 - i0 + 1) * px, (j1 - j0 + 1) * px), config.NODATA_CLASS, np.uint8)
    for (i, j), path in zip(keys, paths):
        tile = await _decode_cached(path, classify, lambda i=i, j=j: sources.worldcover_tile(i, j))
        r, c = (i1 - i) * px, (j - j0) * px
        mosaic[r:r + px, c:c + px] = tile

    step_deg = deg / px
    lat_top = (i1 + 1) * deg
    lat_rows = lat_top - (np.arange(mosaic.shape[0]) + 0.5) * step_deg
    lon_cols = j0 * deg + (np.arange(mosaic.shape[1]) + 0.5) * step_deg
    return mosaic, lat_rows, lon_cols


async def load_terrain(bbox: tuple[float, float, float, float]):
    """bbox -> (elevation, lat_rows, lon_cols, zoom). Один зум на весь расчёт."""
    lat_min, lon_min, lat_max, lon_max = bbox
    z = config.DEM_ZOOM
    x0f, y0f = sources.deg2tile(lat_max, lon_min, z)   # левый верхний
    x1f, y1f = sources.deg2tile(lat_min, lon_max, z)   # правый нижний
    x0, x1 = math.floor(x0f), math.floor(x1f)
    y0, y1 = math.floor(y0f), math.floor(y1f)
    keys = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    paths = await asyncio.gather(*(sources.terrarium_tile(z, x, y) for x, y in keys))

    mosaic = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.nan, np.float32)
    for (x, y), path in zip(keys, paths):
        tile = await _decode_cached(path, decode_terrarium, lambda x=x, y=y, z=z: sources.terrarium_tile(z, x, y))
        r, c = (y - y0) * 256, (x - x0) * 256
        mosaic[r:r + 256, c:c + 256] = tile

    rows = np.arange(mosaic.shape[0]) + 0.5
    cols = np.arange(mosaic.shape[1]) + 0.5
    lat_rows = np.array([sources.tile2lat(y0 + r / 256.0, z) for r in rows], dtype=np.float64)
    lon_cols = np.array([sources.tile2lon(x0 + c / 256.0, z) for c in cols], dtype=np.float64)
    return mosaic, lat_rows, lon_cols, z


def slope_ratio(elev: np.ndarray, lat_rows: np.ndarray, lon_cols: np.ndarray) -> np.ndarray:
    """Уклон (м/м) на нативных пикселях DEM, до усреднения в сетку.

    Считается по строкам: на R=60 км мозаика DEM — ~47 млн пикселей, и
    np.gradient целиком держал бы в памяти несколько таких копий.
    """
    h, w = elev.shape
    dy = np.float32(config.M_PER_DEG_LAT * abs(lat_rows[1] - lat_rows[0]))
    dx = (config.M_PER_DEG_LON_EQ * np.cos(np.radians(lat_rows)) * abs(lon_cols[1] - lon_cols[0])).astype(np.float32)
    out = np.empty((h, w), np.float32)
    for r in range(h):
        row = elev[r]
        gx = np.empty(w, np.float32)
        gx[0] = (row[1] - row[0]) / dx[r]
        gx[-1] = (row[-1] - row[-2]) / dx[r]
        gx[1:-1] = (row[2:] - row[:-2]) / (2.0 * dx[r])
        if r == 0:
            gy = (elev[1] - row) / dy
        elif r == h - 1:
            gy = (row - elev[r - 1]) / dy
        else:
            gy = (elev[r + 1] - elev[r - 1]) / (2.0 * dy)
        np.hypot(gx, gy, out=out[r])
    return out


# --------------------------------------------------------------------------
# Сетка расчёта (метры от центра)
# --------------------------------------------------------------------------
def bbox_from_center(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    r = radius_km * 1000.0
    dlat = r / config.M_PER_DEG_LAT
    dlon = r / (config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def _grid_rows(lat, lat0, radius_m, step, n):
    y = (np.asarray(lat, dtype=np.float64) - lat0) * config.M_PER_DEG_LAT
    i = np.floor((radius_m - y) / step).astype(np.int32)
    return i, (i >= 0) & (i < n)


def _grid_cols(lon, lon0, lat0, radius_m, step, n):
    x = (np.asarray(lon, dtype=np.float64) - lon0) * config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))
    j = np.floor((x + radius_m) / step).astype(np.int32)
    return j, (j >= 0) & (j < n)


def cell_index(lat, lon, lat0, lon0, radius_m, step, n):
    """Индексы клеток сетки для точек (i — строка с севера, j — столбец с запада)."""
    i, vi = _grid_rows(lat, lat0, radius_m, step, n)
    j, vj = _grid_cols(lon, lon0, lat0, radius_m, step, n)
    return i, j, vi & vj


# Мозаика R=60 км — ~47 млн пикселей, поэтому агрегация идёт полосами по строкам
# (целиком 2D-индексы в float64 заняли бы больше гигабайта).
_BLOCK_ELEMS = 2_000_000


def aggregate_classes(classes, lat_rows, lon_cols, lat0, lon0, radius_m, step, n):
    """Доли классов по клеткам (area-weighted, с весом cos(широты))."""
    rows_i, rows_ok = _grid_rows(lat_rows, lat0, radius_m, step, n)
    cols_j, cols_ok = _grid_cols(lon_cols, lon0, lat0, radius_m, step, n)
    j_idx = np.nonzero(cols_ok)[0]
    j_cell = cols_j[j_idx]
    ids = list(config.CLASSES)
    nn = n * n
    cos_lat = np.cos(np.radians(lat_rows)).astype(np.float32)
    total = np.zeros(nn, dtype=np.float64)
    unknown = np.zeros(nn, dtype=np.float64)
    counts = np.zeros((len(ids), nn), dtype=np.float64)

    step_rows = max(1, _BLOCK_ELEMS // max(1, j_idx.size))
    for r0 in range(0, classes.shape[0], step_rows):
        ok_rows = np.nonzero(rows_ok[r0:r0 + step_rows])[0] + r0
        if not ok_rows.size or not j_idx.size:
            continue
        flat = classes[ok_rows][:, j_idx].ravel()
        cell = (rows_i[ok_rows][:, None] * n + j_cell[None, :]).ravel()
        w = np.repeat(cos_lat[ok_rows], j_cell.size).astype(np.float64)
        known = (flat != config.UNKNOWN_CLASS) & (flat != config.NODATA_CLASS)
        total += np.bincount(cell[known], weights=w[known], minlength=nn)
        unknown += np.bincount(cell[~known], weights=w[~known], minlength=nn)
        for k, cid in enumerate(ids):
            m = known & (flat == cid)
            if m.any():
                counts[k] += np.bincount(cell[m], weights=w[m], minlength=nn)

    frac = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0).astype(np.float32)
    covered = total > 0
    unknown_share = float(unknown.sum() / max(total.sum() + unknown.sum(), 1e-9))
    return {
        "ids": ids,
        "frac": frac.reshape(len(ids), n, n),
        "covered": covered.reshape(n, n),
        "unknown_share": unknown_share,
    }


# --------------------------------------------------------------------------
# Ширина воды: узкие ручьи vs широкие русла (эрозия/дилатация пикселей)
# --------------------------------------------------------------------------
def _shift_bool(a: np.ndarray, di: int, dj: int) -> np.ndarray:
    """Сдвиг маски с заполнением False: out[i, j] = a[i + di, j + dj]."""
    h, w = a.shape
    out = np.zeros_like(a)
    i0, i1 = max(0, -di), min(h, h - di)
    j0, j1 = max(0, -dj), min(w, w - dj)
    if i1 > i0 and j1 > j0:
        out[i0:i1, j0:j1] = a[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return out


def _water_wide_narrow(water: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Маска воды -> (широкая, узкая) на пикселях.

    Эрозия 4-соседством (WATER_ERODE_PX) убирает ручьи шириной 1–2 px;
    выжившее ядро — русло шире порога; дилатация возвращает берега.
    """
    core = water
    for _ in range(int(config.WATER_ERODE_PX)):
        core = (core & _shift_bool(core, 1, 0) & _shift_bool(core, -1, 0)
                & _shift_bool(core, 0, 1) & _shift_bool(core, 0, -1))
    wide = core
    for _ in range(int(config.WATER_DILATE_PX)):
        wide = (wide | _shift_bool(wide, 1, 0) | _shift_bool(wide, -1, 0)
                | _shift_bool(wide, 0, 1) | _shift_bool(wide, 0, -1))
    wide = wide & water
    return wide, water & ~wide


def aggregate_water(classes, lat_rows, lon_cols, lat0, lon0, radius_m, step, n):
    """Доли широкой и узкой воды по клеткам (эрозия/дилатация полосами по строкам)."""
    rows_i, rows_ok = _grid_rows(lat_rows, lat0, radius_m, step, n)
    cols_j, cols_ok = _grid_cols(lon_cols, lon0, lat0, radius_m, step, n)
    j_idx = np.nonzero(cols_ok)[0]
    nn = n * n
    wide_sum = np.zeros(nn, dtype=np.float64)
    narrow_sum = np.zeros(nn, dtype=np.float64)
    total = np.zeros(nn, dtype=np.float64)
    if j_idx.size:
        j_lo, j_hi = int(j_idx[0]), int(j_idx[-1]) + 1
        j_cell = cols_j[j_lo:j_hi]
        pad = int(config.WATER_ERODE_PX) + int(config.WATER_DILATE_PX)
        cos_lat = np.cos(np.radians(lat_rows)).astype(np.float64)
        step_rows = max(1, _BLOCK_ELEMS // max(1, j_hi - j_lo))
        h, w = classes.shape
        for r0 in range(0, h, step_rows):
            r1 = min(h, r0 + step_rows)
            ur = np.nonzero(rows_ok[r0:r1])[0] + r0
            if not ur.size:
                continue
            a0 = max(0, int(ur[0]) - pad)
            a1 = min(h, int(ur[-1]) + 1 + pad)
            c0 = max(0, j_lo - pad)
            c1 = min(w, j_hi + pad)
            water = classes[a0:a1, c0:c1] == 80
            blk_wide, blk_narrow = _water_wide_narrow(water)
            rs = slice(int(ur[0]) - a0, int(ur[-1]) + 1 - a0)
            cs = slice(j_lo - c0, j_hi - c0)
            cell = (rows_i[ur][:, None] * n + j_cell[None, :]).ravel()
            wgt = np.repeat(cos_lat[ur], j_cell.size)
            total += np.bincount(cell, weights=wgt, minlength=nn)
            for mask, acc in ((blk_wide[rs, cs], wide_sum), (blk_narrow[rs, cs], narrow_sum)):
                m = mask.ravel()
                if m.any():
                    acc += np.bincount(cell[m], weights=wgt[m], minlength=nn)
    wide = np.divide(wide_sum, total, out=np.zeros(nn), where=total > 0).reshape(n, n).astype(np.float32)
    narrow = np.divide(narrow_sum, total, out=np.zeros(nn), where=total > 0).reshape(n, n).astype(np.float32)
    return wide, narrow


def _pixel_edges(centers: np.ndarray) -> np.ndarray:
    """Границы пикселей по их центрам (ось монотонна и равномерна в пределах процентов)."""
    c = np.asarray(centers, dtype=np.float64)
    mid = (c[:-1] + c[1:]) / 2.0
    return np.concatenate(([c[0] - (c[1] - c[0]) / 2.0], mid,
                           [c[-1] + (c[-1] - c[-2]) / 2.0]))


def _resample_axis(values, valid, src_edges, dst_edges, axis):
    """Площадное усреднение вдоль оси: интеграл кусочно-постоянной функции.

    Возвращает (сумма, вес покрытия) для каждой клетки назначения. Работает и
    при укрупнении, и при измельчении: пиксель источника, накрывающий несколько
    клеток, делится между ними пропорционально перекрытию, поэтому пропусков
    из-за шага сетки мельче пикселя не возникает.
    """
    s = np.asarray(src_edges, dtype=np.float64)
    d = np.asarray(dst_edges, dtype=np.float64)
    w = np.diff(s)
    q = np.clip(d, s[0], s[-1])
    idx = np.clip(np.searchsorted(s, q, side="right") - 1, 0, w.size - 1)
    frac = (q - s[idx]) / w[idx]
    dw = np.diff(d)
    out = []
    for arr in (values, valid):
        a = np.asarray(arr, dtype=np.float64)
        weighted = a * (w[:, None] if axis == 0 else w[None, :])
        cum = np.cumsum(weighted, axis=axis)
        zero_shape = list(cum.shape)
        zero_shape[axis] = 1
        cum = np.concatenate([np.zeros(zero_shape), cum], axis=axis)
        if axis == 0:
            fq = cum[idx, :] * (1.0 - frac)[:, None] + cum[idx + 1, :] * frac[:, None]
            out.append(np.diff(fq, axis=0) / dw[:, None])
        else:
            fq = cum[:, idx] * (1.0 - frac)[None, :] + cum[:, idx + 1] * frac[None, :]
            out.append(np.diff(fq, axis=1) / dw[None, :])
    return out[0], out[1]


def aggregate_scalar(values: np.ndarray, lat_rows, lon_cols, lat0, lon0, radius_m, step, n):
    """Среднее по клетке (высоты, уклон): площадное, без пропусков при крупном источнике."""
    v = np.asarray(values, dtype=np.float64)
    lat_c = np.asarray(lat_rows, dtype=np.float64)
    lon_c = np.asarray(lon_cols, dtype=np.float64)
    if lat_c[0] < lat_c[-1]:          # привести к порядку «север -> юг»
        lat_c = lat_c[::-1]
        v = v[::-1]
    valid = np.isfinite(v)
    v = np.where(valid, v, 0.0)
    # Ось Y — широта со знаком минус: возрастает вместе с номером строки.
    y_src = _pixel_edges(-lat_c)
    x_src = _pixel_edges(lon_c)
    dlat = radius_m / config.M_PER_DEG_LAT
    dlon = radius_m / (config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0)))
    y_dst = np.linspace(-(lat0 + dlat), -(lat0 - dlat), n + 1)
    x_dst = np.linspace(lon0 - dlon, lon0 + dlon, n + 1)
    num_x, den_x = _resample_axis(v, valid.astype(np.float64), x_src, x_dst, axis=1)
    num, den = _resample_axis(num_x, den_x, y_src, y_dst, axis=0)
    mean = np.divide(num, den, out=np.full((n, n), np.nan, dtype=np.float64), where=den > 1e-9)
    return mean.astype(np.float32)


# --------------------------------------------------------------------------
# Слой для карты
# --------------------------------------------------------------------------
def class_overlay(display: np.ndarray) -> Image.Image:
    """Классы -> RGBA PNG для наложения на карту (контрастная палитра, непрозрачно)."""
    return Image.fromarray(DISPLAY_LUT[display], mode="RGBA")


def overlay_px_for(radius_km: float) -> int:
    """Размер стороны PNG-оверлея: ~15 м/пиксель, в пределах 512..2048."""
    need = 2.0 * radius_km * 1000.0 / config.OVERLAY_TARGET_M
    px = config.OVERLAY_MIN_PX
    while px < need and px < config.OVERLAY_MAX_PX:
        px *= 2
    return min(px, config.OVERLAY_MAX_PX)


def recolor(rgba: Image.Image) -> tuple[Image.Image, float]:
    """PNG WorldCover (нативный bbox-запрос) -> RGBA в палитре отображения.

    Возвращает картинку и долю непалитровых пикселей.
    """
    cls = classify(rgba)
    out = Image.fromarray(DISPLAY_LUT[cls], mode="RGBA")
    unknown_share = float(1.0 - KNOWN_LUT[cls].mean()) if cls.size else 1.0
    return out, unknown_share


def save_npz(path: Path, **arrays) -> None:
    """Атомарное сохранение .npz (через временный файл)."""
    tmp = path.with_name(f"{path.stem}.tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
