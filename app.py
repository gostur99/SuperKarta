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
from datetime import timezone
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, field_validator

import config
import fatigue
import grid
import model_params
import movement
import profile as profile_mod
import simulate
import sources
import storage
import sun
import terrain
import weather as weather_mod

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


class LandcoverOverlayRequest(BaseModel):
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
            "osm": "Overpass API (" + ", ".join(config.OVERPASS_MIRRORS) + ")",
            "weather": "Open-Meteo forecast/archive (free, non-commercial)",
        },
        "cache": {sub: count(sub) for sub in ("landcover", "dem", "osm", "overlays", "grids", "weather")},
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


async def _landcover_grid(lc_res, lc_err, lat, lon, radius_m, step_m, n):
    """WorldCover -> (frac, ids, covered, display, unknown_share, error)."""
    covered = np.zeros((n, n), dtype=bool)
    display = np.full((n, n), config.UNKNOWN_CLASS, dtype=np.uint8)
    if lc_err is not None:
        return None, None, covered, display, None, lc_err
    classes, lat_rows, lon_cols = lc_res
    agg = await asyncio.to_thread(
        grid.aggregate_classes, classes, lat_rows, lon_cols, lat, lon, radius_m, step_m, n
    )
    unknown_share = agg["unknown_share"]
    if unknown_share > config.WORLDCOVER_UNKNOWN_LIMIT:
        err = f"доля неизвестных пикселей {unknown_share:.1%} > порога {config.WORLDCOVER_UNKNOWN_LIMIT:.0%}"
        return None, None, covered, display, unknown_share, err
    frac, covered, ids = agg["frac"], agg["covered"], agg["ids"]
    display = np.array(ids, dtype=np.uint8)[np.argmax(frac, axis=0)]
    display[~covered] = config.UNKNOWN_CLASS
    return frac, ids, covered, display, unknown_share, None


async def _osm_raw_elements(bbox):
    """Сырые элементы Overpass по тайлам bbox (с кэшем на диске).

    Возвращает (elements, tiles, failed, truncated, timed_out). Общий дедлайн
    не отменяет уже полученные тайлы: частичный результат сохраняется.
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    deg = config.OSM_TILE_DEG
    i0, i1 = math.floor(lat_min / deg), math.floor(lat_max / deg)
    j0, j1 = math.floor(lon_min / deg), math.floor(lon_max / deg)
    keys = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    tasks = [asyncio.create_task(sources.osm_tile(i, j)) for i, j in keys]
    pending = []
    try:
        _, pending = await asyncio.wait(tasks, timeout=config.OSM_TIMEOUT)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    finally:
        # Отменяем только незавершённые; готовые результаты уже в tasks.
        for t in tasks:
            if not t.done():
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
        reason = "таймаут" if pending else (first_err or "нет данных")
        raise RuntimeError(f"все тайлы Overpass недоступны: {reason}")

    elements = [el for data in datas for el in data.get("elements", [])]
    truncated = sum(1 for data in datas if data.get("_truncated"))
    return elements, len(keys), failed, truncated, bool(pending)


async def _load_osm(bbox):
    elements, tiles, failed, truncated, timed_out = await _osm_raw_elements(bbox)
    geojson, counts = sources.osm_to_geojson(elements, config.OSM_MAX_FEATURES, bbox=bbox)
    return geojson, counts, tiles, failed, truncated, timed_out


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


def _landcover_overlay_key(lat: float, lon: float, radius_km: float, n: int) -> str:
    return hashlib.md5(f"v{config.CACHE_VERSION}_{lat:.5f}_{lon:.5f}_{radius_km}_{n}".encode()).hexdigest()[:16]


def _overlay_paths(key: str, radius_km: float) -> tuple[int, Path, Path]:
    display_px = grid.overlay_px_for(radius_km)
    overlay_path = config.CACHE_DIR / "overlays" / f"{key}.png"
    raw_path = config.CACHE_DIR / "landcover" / f"bbox_{key}_{display_px}.png"
    return display_px, overlay_path, raw_path


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest) -> dict:
    started = time.perf_counter()
    radius_m = req.radius_km * 1000.0
    n = req.n
    step_m = 2.0 * radius_m / n
    bbox = grid.bbox_from_center(req.lat, req.lon, req.radius_km)
    key = _landcover_overlay_key(req.lat, req.lon, req.radius_km, n)
    display_px, overlay_path, raw_path = _overlay_paths(key, req.radius_km)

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
        frac, ids, covered, display, unknown_share, lc_err = await _landcover_grid(
            lc_res, lc_err, req.lat, req.lon, radius_m, step_m, n
        )
        lc_res = None  # мозаика больше не нужна
        lc_failed = lc_err is not None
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
            arrays["fractions"] = frac.astype(np.float16)
            arrays["class_ids"] = np.array(ids, dtype=np.uint16)
        if elevation is not None:
            arrays["elevation"] = elevation.astype(np.float32)
            arrays["slope"] = slope.astype(np.float32)
        await asyncio.to_thread(grid.save_npz, config.CACHE_DIR / "grids" / f"{key}.npz", **arrays)

    await asyncio.to_thread(prune_cache)

    # ---- Легенда с долями площади (цвет = цвет на карте) ----
    legend_rows = []
    if not lc_failed:
        for k, cid in enumerate(ids):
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


async def _ensure_landcover_overlay(lat: float, lon: float, radius_km: float, n: int) -> dict:
    """Гарантирует PNG-оверлей WorldCover на заданный радиус (кэш -> WMS)."""
    started = time.perf_counter()
    bbox = grid.bbox_from_center(lat, lon, radius_km)
    key = _landcover_overlay_key(lat, lon, radius_km, n)
    display_px, overlay_path, raw_path = _overlay_paths(key, radius_km)
    extent = [[bbox[0], bbox[1]], [bbox[2], bbox[3]]]
    info = {
        "px": display_px,
        "m_per_px": round(2.0 * radius_km * 1000.0 / display_px, 1),
        "source": "cache",
        "seconds": 0.0,
    }
    if not (overlay_path.exists() and overlay_path.stat().st_size > 0):
        raw_png = None
        try:
            raw_png = await asyncio.to_thread(raw_path.read_bytes)
        except FileNotFoundError:
            pass
        ov_s = 0.0
        if raw_png is None:
            raw_png, ov_s, ov_err = await _timed(
                sources.worldcover_bbox(*bbox, display_px), config.OVERLAY_TIMEOUT
            )
            if raw_png is not None:
                await asyncio.to_thread(sources.atomic_write_bytes, raw_path, raw_png)
            else:
                raise RuntimeError(ov_err or "оверлей WMS не получен")
        t0 = time.perf_counter()
        try:
            with Image.open(io.BytesIO(raw_png)) as raw:
                raw.load()
                recolored, bad = await asyncio.to_thread(grid.recolor, raw)
            if bad > config.WORLDCOVER_UNKNOWN_LIMIT:
                raise RuntimeError(f"непалитровых пикселей {bad:.1%}")
            await asyncio.to_thread(_save_png, recolored, overlay_path)
            info["source"] = "wms"
            info["fetch_seconds"] = round(ov_s, 2)
        except Exception as exc:
            raw_path.unlink(missing_ok=True)  # не держим битый кэш оверлея
            raise RuntimeError(str(exc)) from exc
        info["seconds"] = round(time.perf_counter() - t0, 2)
        await asyncio.to_thread(prune_cache)
    return {
        "key": key,
        "radius_km": radius_km,
        "extent": extent,
        "overlay_url": f"/api/overlay/{key}.png",
        "overlay": info,
        "seconds": round(time.perf_counter() - started, 2),
    }


@app.post("/api/landcover")
async def landcover_overlay(req: LandcoverOverlayRequest) -> dict:
    """Оверлей WorldCover на произвольный радиус (синхронизация карты с /api/simulate)."""
    try:
        res = await _ensure_landcover_overlay(req.lat, req.lon, req.radius_km, req.n)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Оверлей WorldCover недоступен: {exc}"
        ) from exc
    return {"status": "ok", **res}


@app.post("/api/osm")
async def osm_layer(req: AnalyzeRequest) -> dict:
    """Линейные объекты OSM отдельным запросом: карта показывается, не дожидаясь Overpass."""
    started = time.perf_counter()
    bbox = grid.bbox_from_center(req.lat, req.lon, req.radius_km)
    try:
        geojson, counts, tiles, failed, truncated, timed_out = await _load_osm(bbox)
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
    if timed_out:
        warnings.append(f"OSM: общий дедлайн {config.OSM_TIMEOUT:.0f} с истёк, часть тайлов не дождалась.")
    if truncated:
        warnings.append(f"OSM: {truncated} тайлов обрезаны лимитом {config.OSM_TILE_LIMIT} объектов — возможны пропуски.")
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 2),
        "tiles": tiles,
        "failed_tiles": failed,
        "truncated_tiles": truncated,
        "timed_out": timed_out,
        "features": len(geojson["features"]),
        "counts": counts,
        "geojson": geojson,
        "warnings": warnings,
        "source": "OpenStreetMap via Overpass API",
    }


class ProfileRequest(BaseModel):
    age: float = Field(
        default=40.0,
        json_schema_extra={
            "minimum": profile_mod.JACKSON_AGE_MIN,
            "maximum": profile_mod.JACKSON_AGE_MAX,
        },
    )
    sex: Literal["m", "f"] = "m"
    mass_kg: float = Field(default=75.0, ge=25, le=250)
    height_m: float = Field(default=1.75, ge=1.0, le=2.5)
    activity_rating: float = Field(default=5.0, ge=0, le=10)
    pack_kg: float = Field(default=5.0, ge=0, le=80)
    health: Literal["none", "heart", "lungs", "chronic", "frailty", "mobility"] = "none"
    weather_protection: bool = False

    @field_validator("age")
    @classmethod
    def _age_jackson_range(cls, value: float) -> float:
        if not (profile_mod.JACKSON_AGE_MIN <= value <= profile_mod.JACKSON_AGE_MAX):
            raise ValueError(
                f"age: {profile_mod.JACKSON_AGE_MIN:g}…{profile_mod.JACKSON_AGE_MAX:g} лет — "
                "диапазон применимости формулы Jackson et al. (1990); вне диапазона не экстраполируется"
            )
        return value


class ManualWeatherRequest(BaseModel):
    temp_c: float = Field(default=10.0, ge=-60, le=50)
    wind_kmh: float = Field(default=0.0, ge=0, le=200)
    precip_mm_h: float = Field(default=0.0, ge=0, le=200)
    snowfall_cm_h: float = Field(default=0.0, ge=0, le=100)
    snow_depth_m: float = Field(default=0.0, ge=0, le=5)
    humidity_pct: float = Field(default=60.0, ge=0, le=100)
    cloud_pct: float = Field(default=50.0, ge=0, le=100)
    apparent_c: float | None = None


class HypothesisRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    weight: float = Field(gt=0.0, le=1_000_000.0)
    behavior_weights: list[float]


class SimulateRequest(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    t_hours: float = Field(default=config.DEFAULT_HOURS, ge=config.MIN_HOURS, le=config.MAX_HOURS)
    radius_km: float = Field(default=config.DEFAULT_RADIUS_KM, ge=config.MIN_RADIUS_KM, le=config.MAX_RADIUS_KM)
    n: int = Field(default=config.DEFAULT_GRID, ge=64, le=config.MAX_REACH_GRID)
    auto_expand: bool = True
    mode: Literal["day_only", "round_the_clock"] = "day_only"
    start_datetime: str | None = None
    tz_offset_h: float = Field(default=config.DEFAULT_TZ_OFFSET_H, ge=-14, le=14)
    n_particles: int = Field(default=config.DEFAULT_PARTICLES, ge=config.MIN_PARTICLES, le=config.MAX_PARTICLES)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    dt_h: float | None = Field(default=None, ge=1.0 / 60.0, le=1.0)
    weather_mode: Literal["auto", "manual", "neutral"] = "auto"
    weather: ManualWeatherRequest | None = None
    profile: ProfileRequest = Field(default_factory=ProfileRequest)
    behavior_weights: list[float] | None = None
    hypotheses: list[HypothesisRequest] | None = None
    decision_interval_h: float | None = Field(default=None, ge=0.0, le=48.0)
    model_params: dict[str, float] | None = None
    sigma_cells: float = Field(default=simulate.DEFAULT_SIGMA_CELLS, ge=0.0, le=5.0)
    snapshot_hours: list[float] | None = None
    run_title: str | None = Field(default=None, max_length=200)
    source_run_id: str | None = Field(default=None, max_length=64)


class AuthRequest(BaseModel):
    username: str
    password: str


class PasswordRequest(BaseModel):
    old_password: str
    new_password: str


class SettingsRequest(BaseModel):
    settings: dict


class CalibrationRequest(BaseModel):
    overrides: dict[str, float] = Field(default_factory=dict)


class PresetRequest(BaseModel):
    name: str
    overrides: dict[str, float] = Field(default_factory=dict)


class RunUpdateRequest(BaseModel):
    title: str | None = None
    notes: str | None = None
    tags: list[str] | None = None


# --------------------------------------------------------------------------
# Личный кабинет: сессии и калибровка
# --------------------------------------------------------------------------
def _session_token(request: Request) -> str | None:
    return request.cookies.get(storage.SESSION_COOKIE)


def _current_user(request: Request) -> dict | None:
    token = _session_token(request)
    if not token:
        return None
    return storage.user_by_session(token)


def _require_user(request: Request) -> dict:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Требуется вход в личный кабинет")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        storage.SESSION_COOKIE, token,
        max_age=storage.SESSION_DAYS * 24 * 3600,
        httponly=True, samesite="lax", secure=False, path="/",
    )


def _calibration_payload(overrides: dict[str, float]) -> dict:
    ov = model_params.validate_overrides(overrides)
    return {
        "overrides": ov,
        "effective_params": model_params.effective_values(ov),
        "params_hash": model_params.params_hash(ov),
        "algorithm_version": model_params.ALGORITHM_VERSION,
    }


def _account_payload(user: dict) -> dict:
    st = storage.get_settings(user["id"])
    ov = model_params.validate_overrides(st["active_params"])
    return {
        "user": user,
        "settings": st["settings"],
        "active_params": ov,
        "effective_params": model_params.effective_values(ov),
        "params_hash": model_params.params_hash(ov),
        "algorithm_version": model_params.ALGORITHM_VERSION,
        "presets": storage.list_presets(user["id"]),
    }


@app.get("/api/params/schema")
def params_schema() -> dict:
    return model_params.schema()


@app.post("/api/auth/register")
def auth_register(req: AuthRequest, request: Request, response: Response) -> dict:
    try:
        user = storage.create_user(req.username, req.password)
    except storage.StorageError as exc:
        status = 409 if "существует" in str(exc) else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    token = storage.create_session(user["id"])
    _set_session_cookie(response, token)
    return _account_payload(user)


@app.post("/api/auth/login")
def auth_login(req: AuthRequest, response: Response) -> dict:
    user = storage.authenticate(req.username, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")
    token = storage.create_session(user["id"])
    _set_session_cookie(response, token)
    return _account_payload(user)


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response) -> dict:
    storage.delete_session(_session_token(request))
    response.delete_cookie(storage.SESSION_COOKIE, path="/")
    return {"status": "ok"}


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict:
    user = _current_user(request)
    if user is None:
        payload: dict = {"user": None}
        if getattr(config, "DEMO_SHOW_HINT", True) and config.DEMO_USERNAME:
            payload["demo"] = {
                "username": config.DEMO_USERNAME,
                "password": config.DEMO_PASSWORD,
            }
        return payload
    return _account_payload(user)


@app.post("/api/auth/password")
def auth_password(req: PasswordRequest, request: Request, response: Response) -> dict:
    user = _require_user(request)
    try:
        storage.change_password(user["id"], req.old_password, req.new_password)
    except storage.StorageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = storage.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"status": "ok"}


@app.put("/api/account/settings")
def account_settings(req: SettingsRequest, request: Request) -> dict:
    user = _require_user(request)
    try:
        st = storage.set_settings(user["id"], req.settings)
    except storage.StorageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"settings": st["settings"]}


@app.put("/api/account/calibration")
def account_calibration(req: CalibrationRequest, request: Request) -> dict:
    user = _require_user(request)
    try:
        payload = _calibration_payload(req.overrides)
    except model_params.ParamError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    storage.set_active_params(user["id"], payload["overrides"])
    return payload


@app.get("/api/calibration/presets")
def calibration_presets(request: Request) -> dict:
    user = _require_user(request)
    return {"presets": storage.list_presets(user["id"])}


@app.post("/api/calibration/presets")
def calibration_preset_create(req: PresetRequest, request: Request) -> dict:
    user = _require_user(request)
    try:
        ov = model_params.validate_overrides(req.overrides)
        preset = storage.create_preset(user["id"], req.name, ov)
    except (model_params.ParamError, storage.StorageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"preset": preset}


@app.put("/api/calibration/presets/{preset_id}")
def calibration_preset_update(preset_id: int, req: PresetRequest, request: Request) -> dict:
    user = _require_user(request)
    try:
        ov = model_params.validate_overrides(req.overrides)
        preset = storage.update_preset(user["id"], preset_id, name=req.name, overrides=ov)
    except (model_params.ParamError, storage.StorageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if preset is None:
        raise HTTPException(status_code=404, detail="Пресет не найден")
    return {"preset": preset}


@app.delete("/api/calibration/presets/{preset_id}")
def calibration_preset_delete(preset_id: int, request: Request) -> dict:
    user = _require_user(request)
    if not storage.delete_preset(user["id"], preset_id):
        raise HTTPException(status_code=404, detail="Пресет не найден")
    return {"deleted": True}


@app.post("/api/calibration/presets/{preset_id}/activate")
def calibration_preset_activate(preset_id: int, request: Request) -> dict:
    user = _require_user(request)
    presets = storage.list_presets(user["id"])
    preset = next((p for p in presets if p["id"] == preset_id), None)
    if preset is None:
        raise HTTPException(status_code=404, detail="Пресет не найден")
    payload = _calibration_payload(preset["overrides"])
    storage.set_active_params(user["id"], payload["overrides"])
    return payload


@app.get("/api/runs")
def runs_list(request: Request, search: str = "", limit: int = 100, offset: int = 0) -> dict:
    user = _require_user(request)
    return {"runs": storage.list_runs(user["id"], search=search, limit=limit, offset=offset)}


@app.get("/api/runs/{run_id}")
def run_get(run_id: str, request: Request) -> dict:
    user = _require_user(request)
    run = storage.get_run(user["id"], run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Расчёт не найден")
    return run


@app.patch("/api/runs/{run_id}")
def run_update(run_id: str, req: RunUpdateRequest, request: Request) -> dict:
    user = _require_user(request)
    try:
        summary = storage.update_run(
            user["id"], run_id, title=req.title, notes=req.notes, tags=req.tags
        )
    except storage.StorageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if summary is None:
        raise HTTPException(status_code=404, detail="Расчёт не найден")
    return {"run": summary}


@app.delete("/api/runs/{run_id}")
def run_delete(run_id: str, request: Request) -> dict:
    user = _require_user(request)
    if not storage.delete_run(user["id"], run_id):
        raise HTTPException(status_code=404, detail="Расчёт не найден")
    return {"deleted": True}


@app.get("/api/runs/{run_id}/artifact/{name}")
def run_artifact(run_id: str, name: str, request: Request) -> FileResponse:
    user = _require_user(request)
    path = storage.artifact_path(user["id"], run_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="Артефакт не найден")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


async def _sim_grid(lat: float, lon: float, radius_km: float, n: int) -> dict:
    """Слои для симуляции: из кэша grids/ или загрузка WorldCover + DEM."""
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    bbox = grid.bbox_from_center(lat, lon, radius_km)
    key = hashlib.md5(f"v{config.GRID_CACHE_VERSION}_{lat:.5f}_{lon:.5f}_{radius_km}_{n}".encode()).hexdigest()[:16]
    path = config.CACHE_DIR / "grids" / f"{key}.npz"

    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as d:
                keys = set(d.files)
                if "covered" in keys and "classes" in keys:
                    return {
                        "key": key, "step_m": step, "bbox": bbox,
                        "fractions": np.array(d["fractions"]) if "fractions" in keys else None,
                        "class_ids": np.array(d["class_ids"]) if "class_ids" in keys else None,
                        "classes": np.array(d["classes"], dtype=np.uint8) if "classes" in keys else None,
                        "water_wide": np.array(d["water_wide"], dtype=np.float32) if "water_wide" in keys else None,
                        "water_narrow": np.array(d["water_narrow"], dtype=np.float32) if "water_narrow" in keys else None,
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
        except Exception:
            pass  # битый кэш — пересчитаем

    t0 = time.perf_counter()
    (lc_res, lc_s, lc_err), (dem_res, dem_s, dem_err) = await asyncio.gather(
        _timed(grid.load_landcover(bbox), config.LAYER_TIMEOUT),
        _timed(grid.load_terrain(bbox), config.LAYER_TIMEOUT),
    )
    layers: dict = {}
    frac, ids, covered, display, unknown_share, lc_err = await _landcover_grid(
        lc_res, lc_err, lat, lon, radius_m, step, n
    )
    water_wide = water_narrow = None
    if lc_err is None and lc_res is not None:
        classes_px, lat_rows_px, lon_cols_px = lc_res
        water_wide, water_narrow = await asyncio.to_thread(
            grid.aggregate_water, classes_px, lat_rows_px, lon_cols_px, lat, lon, radius_m, step, n
        )
    lc_res = None  # мозаика больше не нужна
    if lc_err is not None:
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
    if water_wide is not None:
        arrays["water_wide"] = water_wide.astype(np.float16)
        arrays["water_narrow"] = water_narrow.astype(np.float16)
    if elevation is not None:
        arrays["elevation"] = elevation.astype(np.float32)
    try:
        await asyncio.to_thread(grid.save_npz, path, **arrays)
    except Exception:
        pass  # кэш не критичен для расчёта
    return {
        "key": key, "step_m": step, "bbox": bbox,
        "fractions": frac, "class_ids": ids, "classes": display,
        "water_wide": water_wide, "water_narrow": water_narrow,
        "elevation": elevation,
        "seconds": round(time.perf_counter() - t0, 2), "layers": layers,
    }


def _poc_png_data_url(poc: np.ndarray, *, fill: bool = True) -> str:
    rgba = simulate.overlay_rgba(poc, fill=fill)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _settlement_mask(g: dict, n: int, osm_settlement: np.ndarray | None) -> np.ndarray:
    """Маска жилых зон: OSM landuse=residential/... + класс 50 WorldCover (с расширением)."""
    mask = (
        np.zeros((n, n), dtype=bool)
        if osm_settlement is None
        else np.asarray(osm_settlement, dtype=bool).copy()
    )
    frac, ids = g.get("fractions"), g.get("class_ids")
    if frac is not None and ids is not None:
        id_list = [int(x) for x in ids]
        if 50 in id_list:
            k = id_list.index(50)
            mask |= np.asarray(frac[k], dtype=np.float32) >= config.SETTLEMENT_WC_FRAC
    return terrain.dilate_mask(mask, config.SETTLEMENT_DILATE_CELLS)


@app.post("/api/simulate")
async def simulate_api(req: SimulateRequest, request: Request) -> dict:
    """Вероятностная карта местонахождения (POC) — симуляция частиц на горизонте T."""
    started = time.perf_counter()
    user = _current_user(request)
    raw_overrides = req.model_params
    if raw_overrides is None and user is not None:
        raw_overrides = storage.get_settings(user["id"]).get("active_params") or {}
    try:
        overrides = model_params.validate_overrides(raw_overrides)
    except model_params.ParamError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        start_dt = sun.parse_start_datetime(req.start_datetime, req.tz_offset_h)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        prof = profile_mod.Profile(
            age=req.profile.age, sex=req.profile.sex, mass_kg=req.profile.mass_kg,
            height_m=req.profile.height_m, activity_rating=req.profile.activity_rating,
            pack_kg=req.profile.pack_kg, health=req.profile.health,
            weather_protection=req.profile.weather_protection,
        ).validate()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    behavior_weights = None
    if req.behavior_weights is not None:
        bw = [float(x) for x in req.behavior_weights]
        if (
            len(bw) != len(simulate.BEHAVIOR_NAMES)
            or any(x < 0 or not math.isfinite(x) for x in bw)
            or sum(bw) <= 0
        ):
            raise HTTPException(
                status_code=422,
                detail=f"behavior_weights: нужно {len(simulate.BEHAVIOR_NAMES)} неотрицательных чисел с суммой > 0",
            )
        behavior_weights = bw
    hypotheses = None
    if req.hypotheses is not None:
        if behavior_weights is not None:
            raise HTTPException(
                status_code=422,
                detail="behavior_weights и hypotheses взаимоисключающие: задайте что-то одно",
            )
        if not req.hypotheses:
            raise HTTPException(status_code=422, detail="hypotheses: нужна хотя бы одна гипотеза")
        if len(req.hypotheses) > 8:
            raise HTTPException(status_code=422, detail="hypotheses: не более 8 гипотез")
        hypotheses = []
        for i, h in enumerate(req.hypotheses):
            name = h.name.strip()
            if not name:
                raise HTTPException(status_code=422, detail=f"hypotheses[{i}].name: пустое имя")
            bw = [float(x) for x in h.behavior_weights]
            if (
                len(bw) != len(simulate.BEHAVIOR_NAMES)
                or any(x < 0 or not math.isfinite(x) for x in bw)
                or sum(bw) <= 0
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"hypotheses[{i}].behavior_weights: нужно "
                        f"{len(simulate.BEHAVIOR_NAMES)} неотрицательных чисел с суммой > 0"
                    ),
                )
            hypotheses.append({
                "name": name, "weight": float(h.weight), "behavior_weights": bw,
            })
    if req.snapshot_hours is not None:
        if any((not math.isfinite(x)) or x < 0 or x > req.t_hours for x in req.snapshot_hours):
            raise HTTPException(status_code=422, detail="snapshot_hours: значения должны быть в диапазоне 0…t_hours")

    manual = None
    if req.weather_mode == "manual":
        manual = weather_mod.manual_from_dict(req.weather.model_dump() if req.weather is not None else {})
    weather = await weather_mod.load_weather(
        req.lat, req.lon, start_dt, req.t_hours,
        mode=req.weather_mode, manual=manual,
    )

    radius = float(req.radius_km)
    n = int(req.n)
    async with _calc_lock:
        with model_params.apply_overrides(overrides):
            return await _simulate_with_lock(
                req, user, started, start_dt, prof, weather, behavior_weights,
                hypotheses, radius, n, overrides,
            )


async def _simulate_with_lock(
    req: SimulateRequest, user: dict | None, started: float,
    start_dt, prof, weather, behavior_weights, hypotheses, radius: float, n: int,
    overrides: dict[str, float],
) -> dict:
    critical: list[str] = []
    runs: list[dict] = []
    final: dict | None = None
    final_res = None
    final_osm = None
    final_osm_info = {"elements": 0, "tiles": 0, "failed": 0, "truncated": 0, "timed_out": False}
    expanded_from = None
    start_in_settlement = False
    day_only = req.mode == "day_only"

    # Радиус — запрошенный R; если частицы дошли до края, удваиваем его и повторяем
    # расчёт (auto_expand), пока край не перестанет достигаться или не упрёмся в лимит.
    for _attempt in range(12):
        # С R≥60 км шаг не грубее ~234 м: принудительно n=1024.
        n = max(n, config.LARGE_RADIUS_GRID) if radius >= config.LARGE_RADIUS_KM else n
        g = await _sim_grid(req.lat, req.lon, radius, n)
        radius_m = radius * 1000.0
        bbox = g["bbox"]
        local_crit: list[str] = []

        if g["fractions"] is not None and g["class_ids"] is not None:
            c_day, _known, _expert = await asyncio.to_thread(
                movement.cover_costs, g["fractions"], g["class_ids"], False
            )
            c_night = None
            if req.mode == "round_the_clock":
                c_night, _kn2, _ex2 = await asyncio.to_thread(
                    movement.cover_costs, g["fractions"], g["class_ids"], True
                )
            eta = await asyncio.to_thread(movement.cover_eta, g["fractions"], g["class_ids"])
        else:
            c_day = np.full((n, n), movement.UNKNOWN_COVER_C_DAY, dtype=np.float32)
            c_night = (
                np.full((n, n), movement.UNKNOWN_COVER_C_NIGHT, dtype=np.float32)
                if req.mode == "round_the_clock" else None
            )
            eta = np.full((n, n), movement.UNKNOWN_COVER_ETA, dtype=np.float32)
            local_crit.append(
                "Покров WorldCover недоступен: скорость и энергозатраты приняты по неизвестному покрову (допущение)."
            )

        elevation = g["elevation"]
        if elevation is None:
            elevation = np.zeros((n, n), dtype=np.float32)
            local_crit.append("Рельеф (DEM) недоступен: уклон не учтён, расчёт неполный.")
        else:
            missing = int((~np.isfinite(elevation)).sum())
            if missing:
                local_crit.append(f"Рельеф: {missing} клеток без высот — уклон для них не учтён.")

        try:
            elements, tiles, failed, truncated, timed_out = await _osm_raw_elements(bbox)
        except Exception as exc:
            elements, tiles, failed, truncated, timed_out = [], 0, 0, 0, False
            local_crit.append(
                f"OSM недоступен ({exc}): дороги, водотоки, мосты и броды не учтены; "
                "широкая вода считается непроходимой."
            )
        if failed:
            local_crit.append(
                f"OSM: {failed} из {tiles} тайлов не загрузились — объекты неполные"
                " (мосты на них могут отсутствовать, широкая вода тогда непроходима)."
            )
        if timed_out:
            local_crit.append(f"OSM: общий дедлайн {config.OSM_TIMEOUT:.0f} с истёк, часть тайлов не дождалась.")
        if truncated:
            local_crit.append(
                f"OSM: {truncated} тайлов обрезаны лимитом {config.OSM_TILE_LIMIT} объектов — возможны пропуски."
            )
        osm = await asyncio.to_thread(
            terrain.rasterize_osm, elements, req.lat, req.lon, radius_m, g["step_m"], n
        )
        ww, wn = g.get("water_wide"), g.get("water_narrow")
        water_wide = None if ww is None else (ww >= config.WATER_WIDE_FRAC)
        water_narrow = None if wn is None else (wn >= config.WATER_NARROW_FRAC)
        settlement = _settlement_mask(g, n, osm.get("settlement"))
        ter = await asyncio.to_thread(
            terrain.prepare_terrain,
            elevation, c_day, c_night,
            osm["road_dir"], osm["river"], osm["ford"], osm["bridge"],
            eta=eta, water_wide=water_wide, water_narrow=water_narrow,
            radius_m=radius_m, start_cell=(n // 2, n // 2),
            settlement=settlement,
        )
        if ter.get("start_blocked"):
            local_crit.append(
                "Точка старта на непроходимой клетке (широкая вода или склон круче "
                f"{ter.get('max_slope_deg', terrain.MAX_SLOPE_DEG):g}°) — частицы не могут двигаться."
            )
        res = await asyncio.to_thread(
            simulate.simulate_poc,
            ter, lat0=req.lat, lon0=req.lon, radius_km=radius, horizon_h=req.t_hours,
            profile=prof, weather=weather, start_dt=start_dt, day_only=day_only,
            n_particles=req.n_particles, seed=req.seed, dt_h=req.dt_h,
            behavior_weights=behavior_weights, hypotheses=hypotheses,
            snapshot_hours=req.snapshot_hours,
            sigma_cells=req.sigma_cells, decision_interval_h=req.decision_interval_h,
        )
        edge_mass = float(res["metrics"]["edge_mass"])
        touched = edge_mass > config.EDGE_MASS_EXPAND
        runs.append({
            "radius_km": radius, "edge_reached": touched,
            "edge_mass": round(edge_mass, 5),
            "r90_km": res["metrics"]["r90_km"], "grid": n,
            "seconds": round(time.perf_counter() - started, 2),
        })
        final, final_res = g, res
        final_osm = osm
        start_in_settlement = bool(ter.get("start_in_settlement"))
        final_osm_info = {
            "elements": len(elements), "tiles": tiles, "failed": failed,
            "truncated": truncated, "timed_out": timed_out,
        }
        if touched and req.auto_expand and radius < config.MAX_RADIUS_KM - 1e-6:
            if expanded_from is None:
                expanded_from = radius
            critical = local_crit
            radius = min(radius * 2.0, config.MAX_RADIUS_KM)
            continue
        critical = local_crit
        break

    assert final is not None and final_res is not None
    surface_n = min(n, 512)
    surface = None
    try:
        surface = await _ensure_landcover_overlay(req.lat, req.lon, radius, surface_n)
    except Exception:
        classes = final.get("classes")
        if classes is not None:
            key = _landcover_overlay_key(req.lat, req.lon, radius, surface_n)
            bbox_s = final["bbox"]
            _, overlay_path, _ = _overlay_paths(key, radius)
            try:
                img = await asyncio.to_thread(grid.class_overlay, classes)
                await asyncio.to_thread(_save_png, img, overlay_path)
                surface = {
                    "key": key,
                    "radius_km": radius,
                    "extent": [[bbox_s[0], bbox_s[1]], [bbox_s[2], bbox_s[3]]],
                    "overlay_url": f"/api/overlay/{key}.png",
                    "overlay": {"px": int(classes.shape[1]), "source": "grid", "seconds": 0.0},
                }
            except Exception:
                surface = None
    bbox = final["bbox"]
    osm = final_osm
    metrics = dict(final_res["metrics"])

    if runs[-1]["edge_reached"]:
        critical.append(
            f"Край области (R={radius:g} км) достигнут частицами при T={req.t_hours:g} ч — за границей квадрата тоже могли двигаться; "
            f"увеличьте радиус (лимит {config.MAX_RADIUS_KM:g} км) или уменьшите T."
        )
    if metrics["r99_km"] < 1e-6:
        excluded_total = metrics.get("settlement_mass", 0.0) + metrics.get("start_settlement_mass", 0.0)
        if excluded_total > 0.999:
            if metrics.get("start_settlement_mass", 0.0) > 0.001:
                critical.append(
                    "Все частицы остались в стартовой застройке или вошли в жилые зоны и исключены из POC — "
                    "увеличьте T или проверьте маску застройки."
                )
            else:
                critical.append(
                    "Все частицы вошли в жилые зоны и исключены из POC — уменьшите T или проверьте маску застройки."
                )
        else:
            critical.append("Частицы не удалились от точки старта при заданных параметрах.")

    assumptions: list[str] = []
    assumptions.append(model_params.calibration_note())
    if expanded_from is not None:
        assumptions.append(
            f"Область автоматически расширена с {expanded_from:g} до {radius:g} км: доля частиц на краю квадрата "
            f"превысила {config.EDGE_MASS_EXPAND:.1%} при T={req.t_hours:g} ч."
        )
    if start_dt is None:
        assumptions.append("Дата/время старта не заданы — освещённость и ночь не учитываются (условный сценарий).")
    elif req.mode == "day_only":
        assumptions.append("Режим «только днём»: ночью движения нет, отдых/сон на месте (R восстанавливается, G тратится).")
    else:
        assumptions.append("Режим «круглосуточно»: ночью используются ночные коэффициенты C (экспертные допущения).")
    if start_dt is not None:
        off_h = start_dt.utcoffset().total_seconds() / 3600.0
        assumptions.append(
            f"Время старта: {start_dt.isoformat()} (UTC{off_h:+g} ч); "
            f"всемирное время {start_dt.astimezone(timezone.utc).isoformat()}."
        )
        if abs(off_h - float(req.tz_offset_h)) > 1e-6:
            assumptions.append(
                f"В ISO-дате указан собственный часовой пояс (UTC{off_h:+g} ч, приоритет над "
                f"tz_offset_h={req.tz_offset_h:g} ч)."
            )
    assumptions.append(f"Погода: {weather.note or weather.source}.")
    if getattr(weather, "missing_note", ""):
        critical.append(f"Погода неполная: {weather.missing_note}.")
    if req.weather_mode == "auto" and start_dt is not None and weather.source == "neutral":
        critical.append(
            "Погода Open-Meteo недоступна — использована нейтральная погода (допущение): "
            "холод, ветер, осадки и снег не учтены."
        )
    if overrides:
        assumptions.append(
            "Изменены параметры модели вручную (калибровка): "
            + "; ".join(model_params.describe_overrides(overrides))
            + "."
        )
    if hypotheses:
        assumptions.append(
            f"Режим гипотез: пользовательская смесь PMF поведения ({len(hypotheses)} шт.; веса гипотез "
            "и стратегий заданы вручную и нормируются, это не калибровка по данным): "
            + "; ".join(f"«{h['name']}» вес {h['weight']:g}" for h in hypotheses)
            + "."
        )
    dem_layer = (final.get("layers") or {}).get("dem") or {}
    dem_zoom = dem_layer.get("zoom")
    if dem_layer.get("status") == "ok" and dem_zoom is not None and int(dem_zoom) <= 10:
        assumptions.append(
            f"Рельеф: DEM z{int(dem_zoom)} (~73 м/пиксель) грубый — уклон, скорость и барьер "
            f">{terrain.MAX_SLOPE_DEG:g}° на скалах/обрывах приблизительны."
        )
    if start_in_settlement:
        assumptions.append(
            "Точка старта в застройке: связная застройка вокруг старта разрешена для выхода, но её клетки "
            "исключены из POC (доля — start_settlement_mass); другие жилые зоны поглощают частицы."
        )
    assumptions.extend(profile_mod.ASSUMPTIONS)
    assumptions.extend(fatigue.ASSUMPTIONS)
    assumptions.extend(movement.ASSUMPTIONS)
    assumptions.extend(terrain.ASSUMPTIONS)
    assumptions.extend(weather_mod.ASSUMPTIONS)
    assumptions.extend(simulate.ASSUMPTIONS)

    extent = [[bbox[0], bbox[1]], [bbox[2], bbox[3]]]
    overlay_payload = {
        "data_url": _poc_png_data_url(final_res["poc"]),
        "contour_data_url": _poc_png_data_url(final_res["poc"], fill=False),
        "extent": extent,
    }
    if surface is not None:
        overlay_payload["surface_url"] = surface["overlay_url"]
        overlay_payload["surface_extent"] = surface["extent"]
        overlay_payload["surface"] = surface.get("overlay")
    snapshots = [
        {
            "t_h": item["t_h"],
            "data_url": _poc_png_data_url(poc),
            "contour_data_url": _poc_png_data_url(poc, fill=False),
        }
        for item, poc in zip(final_res["by_time"], final_res["snapshot_pocs"])
    ]
    prof_info = prof.to_dict()
    prof_info["vo2max_ml_kg_min"] = round(profile_mod.vo2max_ml_kg_min(prof), 2)
    prof_info["p_lim_base_w"] = round(profile_mod.sustainable_power_w(prof), 1)
    mp_snapshot = {
        "algorithm_version": model_params.ALGORITHM_VERSION,
        "params_hash": model_params.params_hash(overrides),
        "overrides": overrides,
        "effective": model_params.effective_values(overrides),
        "modified": bool(overrides),
    }
    payload = {
        "status": "ok",
        "seconds": round(time.perf_counter() - started, 2),
        "params": {
            "lat": req.lat, "lon": req.lon, "t_hours": req.t_hours,
            "radius_km": radius, "requested_radius_km": req.radius_km,
            "grid": n,
            "step_m": round(2.0 * radius * 1000.0 / n, 2),
            "mode": req.mode, "start_datetime": None if start_dt is None else start_dt.isoformat(),
            "start_utc": None if start_dt is None else start_dt.astimezone(timezone.utc).isoformat(),
            "tz_offset_h": req.tz_offset_h,
            "tz_offset_effective_h": None if start_dt is None else round(start_dt.utcoffset().total_seconds() / 3600.0, 3),
            "n_particles": req.n_particles, "seed": req.seed,
            "dt_h": round(final_res["dt_h"], 5), "steps": final_res["steps"],
            "sigma_cells": req.sigma_cells,
            "decision_interval_h": final_res["decision_interval_h"],
            "weather_mode": req.weather_mode, "weather_source": weather.source,
            "model_params": mp_snapshot,
        },
        "runs": runs,
        "expanded": expanded_from is not None,
        "metrics": metrics,
        "by_time": final_res["by_time"],
        "hypotheses": final_res["hypotheses"],
        "weather": weather.summary(),
        "profile": prof_info,
        "warnings": {
            "critical": critical,
            "assumptions": assumptions,
            "start_in_settlement": start_in_settlement,
        },
        "layers": final["layers"],
        "osm": {
            "elements": final_osm_info["elements"], "tiles": final_osm_info["tiles"],
            "failed_tiles": final_osm_info["failed"], "truncated_tiles": final_osm_info["truncated"],
            "timed_out": final_osm_info["timed_out"],
            "road_cells": osm["road_cells"], "river_cells": osm["river_cells"],
            "ford_cells": osm["ford_cells"], "bridge_cells": osm["bridge_cells"],
            "settlement_cells": osm["settlement_cells"],
        },
        "grid": {
            "key": final["key"], "extent": extent,
            "daylight_intervals_h": final_res["daylight_intervals_h"],
        },
        "overlay": overlay_payload,
        "snapshots": snapshots,
        "model": {
            "cover_table": movement.table_summary(),
            "info": movement.MODEL_INFO,
            "behavior_names": list(simulate.BEHAVIOR_NAMES),
            "behavior_labels": simulate.BEHAVIOR_LABELS,
            "behavior_weights": final_res["behavior_weights"],
            "behavior_model": (
                "режим гипотез: пользовательская смесь PMF поведения (7 стратегий; веса заданы вручную)"
                if hypotheses else
                "взрослый хайкер (Hashimoto 2022/2026); другие LPT не калиброваны"
            ),
            "radius_algorithm": simulate.RADIUS_ALGORITHM_NOTE,
            "model_params": mp_snapshot,
        },
        "attribution": config.ATTRIBUTION,
    }
    if user is not None:
        try:
            saved = await asyncio.to_thread(
                storage.save_run, user["id"], req.model_dump(), payload
            )
            payload["saved_run"] = saved
        except Exception as exc:  # расчёт не должен пропадать из-за сбоя сохранения
            payload["warnings"]["critical"].append(
                f"Не удалось сохранить расчёт в личный кабинет: {type(exc).__name__}: {exc}"
            )
    return payload


@app.get("/api/overlay/{name}")
def overlay(name: str) -> FileResponse:
    if not name.endswith(".png") or not KEY_RE.match(name[:-4]):
        raise HTTPException(status_code=404)
    path = config.CACHE_DIR / "overlays" / name
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
