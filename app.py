"""СуперКарта — прототип загрузки геоданных и карты.

Запуск:  python run.py  (или start.bat в Windows / ./run.sh в Linux и macOS)
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import math
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

import config
import grid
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


async def _load_osm(bbox):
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
    geojson, counts = sources.osm_to_geojson(elements, config.OSM_MAX_FEATURES, bbox=bbox)
    return geojson, counts, len(keys), failed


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


@app.get("/api/overlay/{name}")
def overlay(name: str) -> FileResponse:
    if not name.endswith(".png") or not KEY_RE.match(name[:-4]):
        raise HTTPException(status_code=404)
    path = config.CACHE_DIR / "overlays" / name
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
