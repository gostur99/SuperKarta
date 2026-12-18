"""СуперКарта — прототип загрузки геоданных и карты.

Запуск:  python run.py  (или start.bat в Windows / ./run.sh в Linux и macOS)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import math
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

import config
import grid
import movement
import reach
import sources

KEY_RE = re.compile(r"^[0-9a-f]{16}$")
_calc_lock = asyncio.Lock()  # один тяжёлый расчёт за раз: не копим память и CPU


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(prune_cache)  # подчистить старый кэш при старте
    yield
    await sources.close_client()


app = FastAPI(title="СуперКарта", version="0.1", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    radius_km: float = Field(default=config.DEFAULT_RADIUS_KM, ge=config.MIN_RADIUS_KM, le=config.MAX_RADIUS_KM)
    n: int = Field(default=config.DEFAULT_GRID, ge=64, le=512)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/api/legend")
def legend() -> dict:
    return {
        "classes": [
            {"id": cid, "name": name, "rgb": list(config.DISPLAY_RGB[cid])}
            for cid, (_rgb, name) in config.CLASSES.items()
        ],
        "attribution": config.ATTRIBUTION,
    }


@app.get("/api/health")
def health() -> dict:
    def count(sub: str) -> int:
        return sum(1 for p in (config.CACHE_DIR / sub).rglob("*") if p.is_file())

    return {
        "status": "ok",
        "providers": {
            "landcover": "ESA WorldCover 10m 2021 via WMS Terrascope",
            "dem": f"Terrarium (Mapzen/AWS), zoom {config.DEM_ZOOM}",
            "osm": "Overpass API (kumi.systems / private.coffee / maps.mail.ru)",
        },
        "cache": {sub: count(sub) for sub in ("landcover", "dem", "osm", "overlays", "grids")},
    }


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:  # файл уже удалён параллельной чисткой
        return 0.0


def prune_cache(keep_results: int | None = None, max_mb: int | None = None) -> None:
    """Чистка кэша: последние расчёты + общий предел размера папки cache/."""
    keep = keep_results or config.CACHE_KEEP_RESULTS
    max_bytes = (max_mb or config.CACHE_MAX_MB) * 1024 * 1024
    grids_dir = config.CACHE_DIR / "grids"
    overlays_dir = config.CACHE_DIR / "overlays"
    lc_dir = config.CACHE_DIR / "landcover"

    # 1. Старые результаты расчётов (сетка, оверлей, bbox-кэш оверлея)
    grids = sorted(grids_dir.glob("*.npz"), key=_mtime, reverse=True)
    kept: set[Path] = set()
    for p in grids[:keep]:
        kept.add(p)
        kept.add(overlays_dir / f"{p.stem}.png")
        kept.update(lc_dir.glob(f"bbox_{p.stem}_*.png"))
    for p in grids[keep:]:
        for f in (p, overlays_dir / f"{p.stem}.png", *lc_dir.glob(f"bbox_{p.stem}_*.png")):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass

    # 2. Общий размер: удаляем самые старые файлы, кроме последних расчётов и свежих (< 60 с).
    #    Временные файлы (.part, .tmp.*) не трогаем — их пишут активные загрузки.
    files = [p for p in config.CACHE_DIR.rglob("*") if p.is_file()]
    total = 0
    for p in files:
        try:
            total += p.stat().st_size
        except OSError:
            pass
    if total <= max_bytes:
        return
    cutoff = time.time() - 60
    for p in sorted(files, key=_mtime):
        if total <= max_bytes:
            break
        if p in kept or p.name.endswith(".part") or ".tmp." in p.name:
            continue
        try:
            st = p.stat()
            if st.st_mtime > cutoff:
                continue
            p.unlink()
            total -= st.st_size
        except OSError:
            pass  # файл занят другим потоком — удалим при следующей чистке


async def _timed(coro, timeout: float):
    t = time.perf_counter()
    try:
        return await asyncio.wait_for(coro, timeout), time.perf_counter() - t, None
    except asyncio.TimeoutError:
        return None, time.perf_counter() - t, f"таймаут загрузки ({timeout:.0f} с)"
    except Exception as exc:  # источник недоступен — не роняем весь расчёт
        return None, time.perf_counter() - t, f"{type(exc).__name__}: {exc}"


async def _osm_raw_elements(bbox):
    """Сырые элементы Overpass по тайлам bbox (с кэшем на диске)."""
    lat_min, lon_min, lat_max, lon_max = bbox
    deg = config.OSM_TILE_DEG
    i0, i1 = math.floor(lat_min / deg), math.floor(lat_max / deg)
    j0, j1 = math.floor(lon_min / deg), math.floor(lon_max / deg)
    keys = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    tasks = [asyncio.create_task(sources.osm_tile(i, j)) for i, j in keys]
    try:
        _, pending = await asyncio.wait(tasks, timeout=config.OSM_TIMEOUT)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    finally:
        # отмена запроса клиентом тоже не должна оставлять задачи висеть в фоне
        for t in tasks:
            t.cancel()

    datas: list[dict] = []
    first_err: BaseException | None = None
    for t in tasks:
        if t.cancelled():
            continue
        exc = t.exception()
        if exc is not None:
            first_err = first_err or exc
        else:
            datas.append(t.result())
    failed = len(tasks) - len(datas)
    if not datas:
        raise RuntimeError(f"все тайлы Overpass недоступны: {first_err or 'таймаут'}")

    elements = [el for data in datas for el in data.get("elements", [])]
    return elements, len(keys), failed


async def _load_osm(bbox):
    elements, tiles, failed = await _osm_raw_elements(bbox)
    geojson, counts = sources.osm_to_geojson(elements, config.OSM_MAX_FEATURES, bbox=bbox)
    return geojson, counts, tiles, failed


def _round(v: float | None, digits: int = 4) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), digits)


def _save_png(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f"{path.stem}.tmp.png")
    try:
        img.save(tmp, format="PNG")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest) -> dict:
    started = time.perf_counter()
    radius_m = req.radius_km * 1000.0
    n = req.n
    step_m = 2.0 * radius_m / n
    bbox = grid.bbox_from_center(req.lat, req.lon, req.radius_km)
    key = hashlib.md5(f"v{config.CACHE_VERSION}_{req.lat:.5f}_{req.lon:.5f}_{req.radius_km}_{n}".encode()).hexdigest()[:16]

    overlay_path = config.CACHE_DIR / "overlays" / f"{key}.png"
    display_px = grid.overlay_px_for(req.radius_km)
    raw_path = config.CACHE_DIR / "landcover" / f"bbox_{key}_{display_px}.png"

    async def _overlay_raw() -> bytes:
        try:
            return raw_path.read_bytes()
        except FileNotFoundError:
            pass  # ещё не скачан или удалён чисткой
        png = await sources.worldcover_bbox(*bbox, display_px)
        sources.atomic_write_bytes(raw_path, png)
        return png

    (lc_res, lc_s, lc_err), (dem_res, dem_s, dem_err), (raw_png, _ov_s, ov_err) = await asyncio.gather(
        _timed(grid.load_landcover(bbox), config.LAYER_TIMEOUT),
        _timed(grid.load_terrain(bbox), config.LAYER_TIMEOUT),
        _timed(_overlay_raw(), config.OVERLAY_TIMEOUT),
    )

    warnings: list[str] = []
    layers: dict = {}
    overlay_info = {
        "px": display_px,
        "m_per_px": round(2.0 * radius_m / display_px, 1),
        "source": "wms",
        "seconds": 0.0,
    }

    async with _calc_lock:
        # ---- 1. Покрытие (WorldCover) ----
        frac = np.zeros((len(config.CLASSES), n, n), dtype=np.float32)
        display = np.full((n, n), config.UNKNOWN_CLASS, dtype=np.uint8)
        covered = np.zeros((n, n), dtype=bool)
        unknown_share = None

        lc_failed = lc_err is not None
        if not lc_failed:
            classes, lat_rows, lon_cols = lc_res
            agg = await asyncio.to_thread(
                grid.aggregate_classes, classes, lat_rows, lon_cols, req.lat, req.lon, radius_m, step_m, n
            )
            del classes, lat_rows, lon_cols, lc_res  # мозаика больше не нужна
            unknown_share = agg["unknown_share"]
            if unknown_share > config.WORLDCOVER_UNKNOWN_LIMIT:
                lc_failed = True
                lc_err = f"доля неизвестных пикселей {unknown_share:.1%} > порога {config.WORLDCOVER_UNKNOWN_LIMIT:.0%}"
            else:
                frac, covered = agg["frac"], agg["covered"]
                ids = agg["ids"]
                display = np.array(ids, dtype=np.uint8)[np.argmax(frac, axis=0)]
                display[~covered] = config.UNKNOWN_CLASS
        if lc_failed:
            warnings.append("Покрытие WorldCover недоступно: классы поверхностей не определены.")
            layers["landcover"] = {"status": "unavailable", "error": lc_err, "seconds": round(lc_s, 2)}
        else:
            layers["landcover"] = {
                "status": "ok",
                "seconds": round(lc_s, 2),
                "unknown_share": round(unknown_share, 4),
                "source": "ESA WorldCover 10m 2021 (WMS Terrascope)",
            }
            if unknown_share > 0.005:
                warnings.append(f"Покрытие: доля неизвестных пикселей {unknown_share:.1%}.")

        # ---- 2. Рельеф (Terrarium) ----
        elevation = slope = None
        if dem_err is not None:
            warnings.append("Рельеф (Terrarium) недоступен: уклон не рассчитан.")
            layers["dem"] = {"status": "unavailable", "error": dem_err, "seconds": round(dem_s, 2)}
        else:
            elev, lat_rows_t, lon_cols_t, zoom = dem_res
            slope_native = await asyncio.to_thread(grid.slope_ratio, elev, lat_rows_t, lon_cols_t)
            elevation = await asyncio.to_thread(
                grid.aggregate_scalar, elev, lat_rows_t, lon_cols_t, req.lat, req.lon, radius_m, step_m, n
            )
            slope = await asyncio.to_thread(
                grid.aggregate_scalar, slope_native, lat_rows_t, lon_cols_t, req.lat, req.lon, radius_m, step_m, n
            )
            del elev, lat_rows_t, lon_cols_t, slope_native, dem_res  # мозаика больше не нужна
            fin = elevation[np.isfinite(elevation)]
            deep = slope[np.isfinite(slope)]
            layers["dem"] = {
                "status": "ok",
                "seconds": round(dem_s, 2),
                "zoom": zoom,
                "source": "Terrarium (Mapzen / AWS)",
                "elevation_m": {
                    "min": _round(fin.min(), 1) if fin.size else None,
                    "max": _round(fin.max(), 1) if fin.size else None,
                    "mean": _round(fin.mean(), 1) if fin.size else None,
                },
                "slope_p95": _round(np.percentile(deep, 95) if deep.size else None),
                "steep_share": _round(float((deep > 0.7).mean()) if deep.size else None),
            }

        # ---- 3. Слой для карты и numpy-файл для анализа ----
        t_overlay = time.perf_counter()
        try:
            if raw_png is None:
                raise RuntimeError(ov_err or "оверлей WMS не получен")
            with Image.open(io.BytesIO(raw_png)) as raw:
                raw.load()
                recolored, bad = await asyncio.to_thread(grid.recolor, raw)
            if bad > config.WORLDCOVER_UNKNOWN_LIMIT:
                raise RuntimeError(f"непалитровых пикселей {bad:.1%}")
            await asyncio.to_thread(_save_png, recolored, overlay_path)
        except Exception as exc:
            overlay_info["source"] = "grid"
            overlay_info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            if raw_png is not None:
                raw_path.unlink(missing_ok=True)  # не держим битый кэш оверлея
            img = await asyncio.to_thread(grid.class_overlay, display)
            await asyncio.to_thread(_save_png, img, overlay_path)
        overlay_info["seconds"] = round(time.perf_counter() - t_overlay, 2)
        overlay_info["fetch_seconds"] = round(_ov_s, 2)

        extent = [[bbox[0], bbox[1]], [bbox[2], bbox[3]]]
        arrays = dict(
            classes=display,
            covered=covered,
            extent=np.array(extent, dtype=np.float64),
            step_m=np.float64(step_m),
            center=np.array([req.lat, req.lon], dtype=np.float64),
        )
        # доли классов — float16, чтобы файл не разрастался
        if not lc_failed:
            arrays["fractions"] = agg["frac"].astype(np.float16)
            arrays["class_ids"] = np.array(agg["ids"], dtype=np.uint16)
        if elevation is not None:
            arrays["elevation"] = elevation.astype(np.float32)
            arrays["slope"] = slope.astype(np.float32)
        await asyncio.to_thread(grid.save_npz, config.CACHE_DIR / "grids" / f"{key}.npz", **arrays)

    await asyncio.to_thread(prune_cache)

    # ---- Легенда с долями площади (цвет = цвет на карте) ----
    legend_rows = []
    if not lc_failed:
        for k, cid in enumerate(agg["ids"]):
            _rgb, name = config.CLASSES[cid]
            share = float(frac[k][covered].mean()) if covered.any() else 0.0
            legend_rows.append({"id": cid, "name": name, "rgb": list(config.DISPLAY_RGB[cid]), "share": round(share, 4)})
        legend_rows.sort(key=lambda r: -r["share"])
    else:
        for cid, (_rgb, name) in config.CLASSES.items():
            legend_rows.append({"id": cid, "name": name, "rgb": list(config.DISPLAY_RGB[cid]), "share": None})

    return {
        "key": key,
        "center": {"lat": req.lat, "lon": req.lon},
        "radius_km": req.radius_km,
        "step_m": round(step_m, 2),
        "grid": n,
        "extent": extent,
        "overlay_url": f"/api/overlay/{key}.png",
        "overlay": overlay_info,
        "grid_file": f"cache/grids/{key}.npz",
        "legend": legend_rows,
        "layers": layers,
        "warnings": warnings,
        "seconds": round(time.perf_counter() - started, 2),
        "attribution": config.ATTRIBUTION,
    }


@app.post("/api/osm")
async def osm_layer(req: AnalyzeRequest) -> dict:
    """Линейные объекты OSM отдельным запросом: карта показывается, не дожидаясь Overpass."""
    started = time.perf_counter()
    bbox = grid.bbox_from_center(req.lat, req.lon, req.radius_km)
    try:
        geojson, counts, tiles, failed = await _load_osm(bbox)
    except Exception as exc:
        return {
            "status": "unavailable",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.perf_counter() - started, 2),
            "geojson": {"type": "FeatureCollection", "features": []},
        }

    warnings = []
    if failed:
        warnings.append(f"OSM: {failed} из {tiles} тайлов не загрузились — слой дорог неполный.")
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 2),
        "tiles": tiles,
        "failed_tiles": failed,
        "features": len(geojson["features"]),
        "counts": counts,
        "geojson": geojson,
        "warnings": warnings,
        "source": "OpenStreetMap via Overpass API",
    }


class ReachRequest(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    t_hours: float = Field(default=config.DEFAULT_HOURS, ge=config.MIN_HOURS, le=config.MAX_HOURS)
    radius_km: float = Field(default=config.DEFAULT_RADIUS_KM, ge=config.MIN_RADIUS_KM, le=config.MAX_RADIUS_KM)
    n: int = Field(default=config.DEFAULT_GRID, ge=64, le=config.MAX_REACH_GRID)
    mode: Literal["day_only", "round_the_clock"] = "day_only"
    start_datetime: str | None = None
    tz_offset_h: float = Field(default=config.DEFAULT_TZ_OFFSET_H, ge=-14, le=14)
    tempo: float = Field(default=1.0, ge=0.25, le=3.0)
    schedule: Literal["default", "none"] = "default"
    daily_budget_h: list[float] | None = None
    calibration_min_kmh: float = Field(default=movement.CALIBRATION_MIN_KMH, gt=0.05, le=20.0)
    auto_expand: bool = True
    profile_step_h: float = Field(default=0.5, gt=0.0, le=12.0)
    steep_slope_threshold: float = Field(default=0.5, gt=0.0, le=5.0)


async def _reach_grid(lat: float, lon: float, radius_km: float, n: int) -> dict:
    """Слои для расчёта дальности: из кэша grids/ или загрузка WorldCover + DEM."""
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    bbox = grid.bbox_from_center(lat, lon, radius_km)
    key = hashlib.md5(f"v{config.CACHE_VERSION}_{lat:.5f}_{lon:.5f}_{radius_km}_{n}".encode()).hexdigest()[:16]
    path = config.CACHE_DIR / "grids" / f"{key}.npz"

    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as d:
                keys = set(d.files)
                if "covered" in keys and "classes" in keys:
                    out = {
                        "key": key, "step_m": step, "bbox": bbox,
                        "covered": np.array(d["covered"], dtype=bool),
                        "fractions": np.array(d["fractions"]) if "fractions" in keys else None,
                        "class_ids": np.array(d["class_ids"]) if "class_ids" in keys else None,
                        "elevation": np.array(d["elevation"], dtype=np.float32) if "elevation" in keys else None,
                        "seconds": 0.0,
                        "layers": {
                            "landcover": {"status": "ok" if "fractions" in keys else "unavailable",
                                          "error": None if "fractions" in keys else "нет данных в кэше",
                                          "source": "кэш сетки", "seconds": 0.0},
                            "dem": {"status": "ok" if "elevation" in keys else "unavailable",
                                    "error": None if "elevation" in keys else "нет данных в кэше",
                                    "source": "кэш сетки", "seconds": 0.0},
                        },
                    }
                    return out
        except Exception:
            pass  # битый кэш — пересчитаем

    t0 = time.perf_counter()
    (lc_res, lc_s, lc_err), (dem_res, dem_s, dem_err) = await asyncio.gather(
        _timed(grid.load_landcover(bbox), config.LAYER_TIMEOUT),
        _timed(grid.load_terrain(bbox), config.LAYER_TIMEOUT),
    )
    warnings: list[str] = []
    layers: dict = {}
    frac = None
    ids = None
    covered = np.zeros((n, n), dtype=bool)
    display = np.full((n, n), config.UNKNOWN_CLASS, dtype=np.uint8)
    unknown_share = None

    lc_failed = lc_err is not None
    if not lc_failed:
        classes, lat_rows, lon_cols = lc_res
        agg = await asyncio.to_thread(
            grid.aggregate_classes, classes, lat_rows, lon_cols, lat, lon, radius_m, step, n
        )
        del classes, lat_rows, lon_cols, lc_res
        unknown_share = agg["unknown_share"]
        if unknown_share > config.WORLDCOVER_UNKNOWN_LIMIT:
            lc_failed = True
            lc_err = f"доля неизвестных пикселей {unknown_share:.1%} > порога {config.WORLDCOVER_UNKNOWN_LIMIT:.0%}"
        else:
            frac, covered, ids = agg["frac"], agg["covered"], agg["ids"]
            display = np.array(ids, dtype=np.uint8)[np.argmax(frac, axis=0)]
            display[~covered] = config.UNKNOWN_CLASS
    if lc_failed:
        layers["landcover"] = {"status": "unavailable", "error": lc_err, "seconds": round(lc_s, 2)}
    else:
        layers["landcover"] = {
            "status": "ok", "seconds": round(lc_s, 2), "unknown_share": round(unknown_share, 4),
            "source": "ESA WorldCover 10m 2021 (WMS Terrascope)",
        }

    elevation = None
    if dem_err is not None:
        layers["dem"] = {"status": "unavailable", "error": dem_err, "seconds": round(dem_s, 2)}
    else:
        elev, lat_rows_t, lon_cols_t, zoom = dem_res
        elevation = await asyncio.to_thread(
            grid.aggregate_scalar, elev, lat_rows_t, lon_cols_t, lat, lon, radius_m, step, n
        )
        del elev, lat_rows_t, lon_cols_t, dem_res
        elevation = np.asarray(elevation, dtype=np.float32)
        layers["dem"] = {"status": "ok", "seconds": round(dem_s, 2), "zoom": zoom, "source": "Terrarium (Mapzen / AWS)"}

    arrays = dict(
        classes=display, covered=covered,
        extent=np.array([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], dtype=np.float64),
        step_m=np.float64(step), center=np.array([lat, lon], dtype=np.float64),
    )
    if frac is not None:
        arrays["fractions"] = frac.astype(np.float16)
        arrays["class_ids"] = np.array(ids, dtype=np.uint16)
    if elevation is not None:
        arrays["elevation"] = elevation.astype(np.float32)
    try:
        await asyncio.to_thread(grid.save_npz, path, **arrays)
    except Exception:
        pass  # кэш не критичен для расчёта
    return {
        "key": key, "step_m": step, "bbox": bbox, "covered": covered,
        "fractions": frac, "class_ids": ids, "elevation": elevation,
        "seconds": round(time.perf_counter() - t0, 2), "layers": layers,
    }


def _reach_png_data_url(res: dict, horizon_h: float) -> str:
    rgba = reach.overlay_rgba(res, horizon_h)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.post("/api/reach")
async def reach_api(req: ReachRequest) -> dict:
    """Расчёт дальности ухода от одной точки на календарном горизонте T."""
    started = time.perf_counter()
    try:
        start_dt = reach.parse_start_datetime(req.start_datetime, req.tz_offset_h)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if req.daily_budget_h is not None and req.schedule != "none":
        if not req.daily_budget_h or any((b < 0 or b > 24) for b in req.daily_budget_h):
            raise HTTPException(status_code=422, detail="daily_budget_h: нужны часы в диапазоне 0…24")

    budgets = None if req.schedule == "none" else (
        tuple(float(x) for x in req.daily_budget_h) if req.daily_budget_h else movement.SCHEDULE_BUDGETS_H
    )
    radius = float(req.radius_km)
    n = int(req.n)
    critical: list[str] = []
    runs: list[dict] = []
    final: dict | None = None
    final_res = None
    final_osm = None
    final_expert = None
    final_osm_info = {"elements": 0, "tiles": 0, "failed": 0}
    expanded_from = None

    async with _calc_lock:
        for _attempt in range(12):
            g = await _reach_grid(req.lat, req.lon, radius, n)
            radius_m = radius * 1000.0
            bbox = g["bbox"]
            local_crit: list[str] = []

            if g["fractions"] is not None and g["class_ids"] is not None:
                c_day, _known, expert_day = await asyncio.to_thread(
                    movement.cover_costs, g["fractions"], g["class_ids"], False
                )
                c_night = None
                if req.mode == "round_the_clock":
                    c_night, _kn2, _ex2 = await asyncio.to_thread(
                        movement.cover_costs, g["fractions"], g["class_ids"], True
                    )
            else:
                c_day = np.full((n, n), movement.UNKNOWN_COVER_C_DAY, dtype=np.float32)
                c_night = np.full((n, n), movement.UNKNOWN_COVER_C_NIGHT, dtype=np.float32) if req.mode == "round_the_clock" else None
                expert_day = np.ones((n, n), dtype=np.float32)
                local_crit.append("Покров WorldCover недоступен: скорость принята по неизвестному покрову (экспертное допущение).")

            elevation = g["elevation"]
            if elevation is None:
                elevation = np.zeros((n, n), dtype=np.float32)
                local_crit.append("Рельеф (DEM) недоступен: уклон не учтён, расчёт неполный.")
            else:
                missing = int((~np.isfinite(elevation)).sum())
                if missing:
                    local_crit.append(f"Рельеф: {missing} клеток без высот — уклон для них не учтён.")

            try:
                elements, tiles, failed = await _osm_raw_elements(bbox)
            except Exception as exc:
                elements, tiles, failed = [], 0, 0
                local_crit.append(f"OSM недоступен ({exc}): дороги, водотоки, мосты и броды не учтены.")
            if failed:
                local_crit.append(f"OSM: {failed} из {tiles} тайлов не загрузились — объекты неполные.")
            osm = await asyncio.to_thread(
                reach.rasterize_osm, elements, req.lat, req.lon, radius_m, g["step_m"], n
            )

            res = await asyncio.to_thread(
                reach.compute_reach,
                elevation, c_day, c_night,
                osm["road_dir"], osm["river"], osm["ford"], osm["bridge"],
                lat0=req.lat, lon0=req.lon, radius_km=radius, horizon_h=req.t_hours,
                mode=req.mode, tempo=req.tempo, budgets=budgets,
                start_datetime=start_dt, steep_slope=req.steep_slope_threshold,
                calibration_min_kmh=req.calibration_min_kmh,
                profile_step_h=req.profile_step_h,
            )
            touched = reach.edge_reached(res["reach_at_T"])
            runs.append({
                "radius_km": radius, "edge_reached": touched,
                "R_max_km": res["metrics"]["R_max_km"],
                "seconds": round(time.perf_counter() - started, 2),
            })
            final, final_res = g, res
            final_osm = osm
            final_expert = expert_day
            final_osm_info = {"elements": len(elements), "tiles": tiles, "failed": failed}
            if touched and req.auto_expand and radius < config.MAX_RADIUS_KM - 1e-6:
                if expanded_from is None:
                    expanded_from = radius
                critical = local_crit
                radius = min(radius * 2.0, config.MAX_RADIUS_KM)
                continue
            critical = local_crit
            break

    assert final is not None and final_res is not None
    bbox = final["bbox"]
    elements = final_osm_info["elements"]
    tiles = final_osm_info["tiles"]
    failed = final_osm_info["failed"]
    osm = final_osm
    expert_day = final_expert
    metrics = dict(final_res["metrics"])
    flags = dict(final_res["flags"])
    flags["below_calibration_share"] = (
        round(flags["below_calibration_cells"] / max(metrics["reachable_cells"], 1), 4)
    )
    reach_mask = final_res["reach_at_T"]
    flags["expert_cover_share_reached"] = round(float(expert_day[reach_mask].mean()), 3) if reach_mask.any() else None
    flags["steep_slope_threshold"] = req.steep_slope_threshold
    if final_res["reach_at_T"].sum() == 1:
        critical.append("Достижима только стартовая клетка: движение невозможно при заданных параметрах.")

    assumptions: list[str] = []
    if expanded_from is not None:
        assumptions.append(
            f"Область автоматически расширена с {expanded_from:g} до {radius:g} км: край квадрата достижим при T={req.t_hours:g} ч."
        )
    if start_dt is None:
        assumptions.append("Дата/время старта не заданы — освещённость и ночь не учитываются (условный сценарий).")
    elif req.mode == "day_only":
        assumptions.append("Режим «только днём»: ночью движения нет, ожидание рассвета в текущей клетке (допущение).")
    if req.mode == "round_the_clock":
        assumptions.append("Режим «круглосуточно»: ночные коэффициенты C — экспертные допущения, отдельный ночной множитель не применяется.")
    if budgets is None:
        assumptions.append("Расписание усталости отключено (schedule=none) — сценарий чувствительности, не основной режим.")
    else:
        assumptions.append(
            "Ходовые часы по суткам с момента пропажи: " + ", ".join(f"{b:g}" for b in budgets)
            + " ч; последнее значение повторяется (экспертное допущение, не данные ПСР)."
        )
    assumptions.extend([
        f"Темп k={req.tempo:g} — ручная оценка оператора (автоматических возрастных коэффициентов нет).",
        "Скорость: Тоблер (1993) по уклону; покров: de Gruchy et al. (2017) приближённо перенесён на WorldCover; "
        "классы без измерений (лес/тайга, снег, вода, пашня, мхи) — экспертные допущения.",
        "Вода не барьер: переход очень дорогой; дорога/тропа даёт pavement только на ребре вдоль линии OSM; "
        "мост — настил, брод дешевле воды (допущения).",
        "Погода и сезон не учтены (снег/лёд — только классом покрова WorldCover).",
        "Коэффициенты не откалиброваны на случаях Коми/России; публичной пообъектной базы нет.",
        f"Скорость ниже {req.calibration_min_kmh:g} км/ч только помечается флагом; глобального минимума скорости нет.",
        "Область — модельная достижимость, не вероятность; форма на 8-связной сетке слегка восьмиугольная.",
    ])

    if reach.edge_reached(final_res["reach_at_T"]):
        critical.append(
            f"Край области (R={radius:g} км) достигнут при T={req.t_hours:g} ч — за границей квадрата тоже могли двигаться; "
            "увеличьте радиус (лимит 60 км) или уменьшите T."
        )

    extent = [[bbox[0], bbox[1]], [bbox[2], bbox[3]]]
    overlay_url = _reach_png_data_url(final_res, req.t_hours)
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 2),
        "params": {
            "lat": req.lat, "lon": req.lon, "t_hours": req.t_hours,
            "radius_km": radius, "requested_radius_km": req.radius_km, "grid": n,
            "step_m": round(2.0 * radius * 1000.0 / n, 2),
            "mode": req.mode, "tempo": req.tempo, "schedule": req.schedule,
            "budgets_h": None if budgets is None else list(budgets),
            "start_datetime": None if start_dt is None else start_dt.isoformat(),
            "calibration_min_kmh": req.calibration_min_kmh,
            "steep_slope_threshold": req.steep_slope_threshold,
            "profile_step_h": req.profile_step_h,
        },
        "runs": runs,
        "expanded": expanded_from is not None,
        "metrics": metrics,
        "flags": flags,
        "warnings": {"critical": critical, "assumptions": assumptions},
        "layers": final["layers"],
        "osm": {
            "elements": elements, "tiles": tiles, "failed_tiles": failed,
            "road_cells": osm["road_cells"], "river_cells": osm["river_cells"],
            "ford_cells": osm["ford_cells"], "bridge_cells": osm["bridge_cells"],
        },
        "grid": {
            "key": final["key"], "extent": extent,
            "allowed_intervals_h": final_res["allowed_intervals_h"],
            "daylight_intervals_h": final_res["daylight_intervals_h"],
        },
        "overlay": {"data_url": overlay_url, "extent": extent},
        "model": {
            "cover_table": movement.table_summary(),
            "info": movement.MODEL_INFO,
            "schedule_default_h": list(movement.SCHEDULE_BUDGETS_H),
        },
        "attribution": config.ATTRIBUTION,
    }


@app.get("/api/overlay/{name}")
def overlay(name: str) -> FileResponse:
    if not name.endswith(".png") or not KEY_RE.match(name[:-4]):
        raise HTTPException(status_code=404)
    path = config.CACHE_DIR / "overlays" / name
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
