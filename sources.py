"""Загрузка тайлов из открытых источников с кэшем на диске.

Источники:
  * ESA WorldCover 10 м — WMS Terrascope (PNG по bbox 0.25°);
  * Terrarium — PNG-тайлы высот (AWS, Mapzen);
  * Overpass API — линейные объекты OSM (дороги, реки, мосты).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from pathlib import Path

import httpx

import config

_client: httpx.AsyncClient | None = None
_sem_tiles = asyncio.Semaphore(config.TILE_CONCURRENCY)
_sem_osm = asyncio.Semaphore(config.OSM_CONCURRENCY)
_inflight: dict[str, asyncio.Task] = {}
# Зеркало -> момент (time.monotonic), до которого его не трогаем после серии отказов.
_mirror_down_until: dict[str, float] = {}
# Зеркало -> число ошибок подряд (баним только после OSM_MIRROR_FAILS).
_mirror_failures: dict[str, int] = {}
# Живые зеркала в порядке последнего успеха (свежий успех — первым).
_good_mirrors: list[str] = []


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.REQUEST_TIMEOUT, connect=5.0),
            headers={"User-Agent": config.USER_AGENT},
            follow_redirects=True,
        )
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Запись через временный файл: недописанный файл не попадёт в кэш."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def _get(url: str, params: dict | None = None, retries: int = 1, sem=None, timeout=None) -> httpx.Response:
    """GET с ограничением параллельности, таймаутом и повторами."""
    last: Exception | None = None
    gate = sem or _sem_tiles
    # Таймаут чтения отдельно от connect: зависший connect не должен съедать весь лимит.
    tmo = None if timeout is None else httpx.Timeout(timeout, connect=min(5.0, float(timeout)))
    for attempt in range(retries + 1):
        try:
            async with gate:
                resp = await _get_client().get(url, params=params, timeout=tmo)
            if resp.status_code == 200:
                return resp
            last = RuntimeError(f"HTTP {resp.status_code} от {url.split('?')[0]}")
            if resp.status_code in (400, 401, 403, 404):
                break
        except Exception as exc:  # сеть, таймаут, TLS
            last = exc
        if attempt < retries:
            await asyncio.sleep(0.5 * (attempt + 1))
    raise RuntimeError(str(last) if last else "неизвестная ошибка сети")


PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _cached(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except FileNotFoundError:
        return False


async def _fetch_tile(url: str, params: dict | None, path: Path) -> Path:
    resp = await _get(url, params)
    if not resp.content.startswith(PNG_SIG):
        raise RuntimeError("источник вернул не PNG")
    atomic_write_bytes(path, resp.content)
    return path


async def _download_to_cache(url: str, params: dict | None, path: Path) -> Path:
    """Скачать тайл в кэш; одинаковые одновременные загрузки склеиваются в одну."""
    if _cached(path):
        return path
    key = str(path)
    task = _inflight.get(key)
    if task is None:
        task = asyncio.create_task(_fetch_tile(url, params, path))
        _inflight[key] = task

        def _done(t: asyncio.Task) -> None:
            _inflight.pop(key, None)
            if not t.cancelled():
                t.exception()  # чтобы не было предупреждения о необработанном исключении

        task.add_done_callback(_done)
    return await asyncio.shield(task)


# --------------------------------------------------------------------------
# WorldCover (WMS Terrascope)
# --------------------------------------------------------------------------
def _fmt(v: float) -> str:
    return f"{v:.4f}"


def _wms_params(bbox: str, px: int) -> dict:
    return {
        "service": "WMS",
        "version": "1.3.0",
        "request": "GetMap",
        "layers": config.WORLDCOVER_LAYER,
        "styles": "",
        "crs": "EPSG:4326",
        "bbox": bbox,  # в WMS 1.3.0 для EPSG:4326 порядок осей: lat,lon
        "width": str(px),
        "height": str(px),
        "format": "image/png",
        "time": config.WORLDCOVER_TIME,
    }


async def worldcover_tile(lat_i: int, lon_i: int) -> Path:
    """PNG-тайл 0.25°x0.25° с классами WorldCover (кэш на диске)."""
    deg = config.WORLDCOVER_TILE_DEG
    lat0, lon0 = lat_i * deg, lon_i * deg
    bbox = f"{_fmt(lat0)},{_fmt(lon0)},{_fmt(lat0 + deg)},{_fmt(lon0 + deg)}"
    path = config.CACHE_DIR / "landcover" / f"v{config.CACHE_VERSION}_{lat_i}_{lon_i}_{config.WORLDCOVER_TILE_PX}.png"
    return await _download_to_cache(config.WORLDCOVER_WMS, _wms_params(bbox, config.WORLDCOVER_TILE_PX), path)


async def worldcover_bbox(lat_min: float, lon_min: float, lat_max: float, lon_max: float, px: int) -> bytes:
    """PNG WorldCover на произвольный bbox (оверлей на карте, почти нативное разрешение)."""
    bbox = f"{_fmt(lat_min)},{_fmt(lon_min)},{_fmt(lat_max)},{_fmt(lon_max)}"
    resp = await _get(config.WORLDCOVER_WMS, _wms_params(bbox, px), retries=0, timeout=config.OVERLAY_TIMEOUT)
    if not resp.content.startswith(PNG_SIG):
        raise RuntimeError("WMS вернул не PNG")
    return resp.content


# --------------------------------------------------------------------------
# Terrarium (высоты)
# --------------------------------------------------------------------------
def deg2tile(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(max(-85.05112878, min(85.05112878, lat)))
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def tile2lat(y: float, z: int) -> float:
    n = 2 ** z
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))


def tile2lon(x: float, z: int) -> float:
    return x / (2 ** z) * 360.0 - 180.0


async def terrarium_tile(z: int, x: int, y: int) -> Path:
    path = config.CACHE_DIR / "dem" / f"v{config.CACHE_VERSION}" / str(z) / str(x) / f"{y}.png"
    url = config.TERRARIUM_URL.format(z=z, x=x, y=y)
    return await _download_to_cache(url, None, path)


# --------------------------------------------------------------------------
# Overpass (линейные объекты OSM)
# --------------------------------------------------------------------------
def _osm_cache_path(i: int, j: int, depth: int = 0) -> Path:
    return config.CACHE_DIR / "osm" / f"v{config.OSM_CACHE_VERSION}_d{depth}_{i}_{j}.json"


def _overpass_query(lat0: float, lon0: float, lat1: float, lon1: float) -> str:
    bbox = f"{lat0:.4f},{lon0:.4f},{lat1:.4f},{lon1:.4f}"
    landuse = "|".join(config.OSM_SETTLEMENT_LANDUSE)
    return (
        f"[out:json][timeout:{config.OSM_QUERY_TIMEOUT_S}];"
        "("
        f'way["highway"]({bbox});'
        f'way["waterway"]({bbox});'
        f'way["landuse"~"^{landuse}$"]({bbox});'
        f'node["ford"]({bbox});'
        ");"
        f"out geom {config.OSM_TILE_LIMIT};"
    )


def _mirror_available(mirror: str) -> bool:
    return _mirror_down_until.get(mirror, 0.0) <= time.monotonic()


def _mark_mirror_failed(mirror: str) -> None:
    if mirror in _good_mirrors:
        _good_mirrors.remove(mirror)
    fails = _mirror_failures.get(mirror, 0) + 1
    if fails >= config.OSM_MIRROR_FAILS:
        _mirror_down_until[mirror] = time.monotonic() + config.OSM_MIRROR_COOLDOWN_S
        fails = 0
    _mirror_failures[mirror] = fails


def _mark_mirror_ok(mirror: str) -> None:
    _mirror_down_until.pop(mirror, None)
    _mirror_failures.pop(mirror, None)
    if mirror in _good_mirrors:
        _good_mirrors.remove(mirror)
    _good_mirrors.insert(0, mirror)


def _validate_overpass(resp: httpx.Response) -> dict:
    """JSON-ответ Overpass; HTML/ошибка с кодом 200 не считается успехом."""
    ctype = (resp.headers.get("content-type") or "").lower()
    if "html" in ctype:
        raise RuntimeError("Overpass вернул HTML вместо JSON")
    try:
        data = resp.json()
    except Exception as exc:
        snippet = resp.content[:120].decode("utf-8", "replace").replace("\n", " ")
        raise RuntimeError(f"Overpass вернул не JSON: {snippet!r}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
        raise RuntimeError("в ответе Overpass нет списка elements")
    if data.get("remark") and not data["elements"]:
        raise RuntimeError(f"Overpass: {data['remark']}")
    return data


def _read_osm_cache(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        path.unlink(missing_ok=True)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
        path.unlink(missing_ok=True)
        return None
    # У разбитого тайла элементов может быть больше лимита — доверяем сохранённому флагу.
    data["_truncated"] = bool(data.get("_truncated"))
    return data


async def _query_mirrors(query: str) -> dict:
    """Запрос Overpass по очереди зеркал; упавшее зеркало — пауза после серии ошибок."""
    # Сначала зеркала с недавним успехом, затем остальные доступные.
    preferred = [m for m in _good_mirrors if m in config.OVERPASS_MIRRORS and _mirror_available(m)]
    rest = [m for m in config.OVERPASS_MIRRORS if m not in preferred and _mirror_available(m)]
    mirrors = preferred + rest
    if not mirrors:
        raise RuntimeError("все зеркала Overpass временно на паузе после ошибок")
    last: Exception | None = None
    attempts = max(1, int(config.OSM_QUERY_ATTEMPTS))
    for mirror in mirrors:
        for attempt in range(attempts):
            # maps.mail.ru кэширует 504 на точный текст запроса: повтор с
            # добавленным переводом строки меняет ключ и попадает на бэкенд.
            q = query if attempt == 0 else query + "\n" * attempt
            try:
                resp = await _get(
                    mirror, {"data": q}, retries=0, sem=_sem_osm, timeout=config.OSM_MIRROR_TIMEOUT
                )
                data = _validate_overpass(resp)
            except httpx.RequestError as exc:  # сеть/таймаут — сразу к другому зеркалу
                last = exc
                break
            except Exception as exc:
                last = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                break
            _mark_mirror_ok(mirror)
            return data
        _mark_mirror_failed(mirror)
    raise RuntimeError(f"Overpass недоступен: {last}")


async def osm_tile(lat_i: int, lon_i: int) -> dict:
    """JSON Overpass по тайлу 0.25° (кэш на диске).

    Если ответ упёрся в лимит OSM_TILE_LIMIT, тайл делится на 4 подтайла
    (до OSM_TILE_MIN_DEG) — иначе в городах теряется часть объектов.
    """
    return await _osm_tile(lat_i, lon_i, 0)


async def _osm_tile(i: int, j: int, depth: int) -> dict:
    path = _osm_cache_path(i, j, depth)
    if _cached(path):
        cached = _read_osm_cache(path)
        if cached is not None:
            return cached

    deg = config.OSM_TILE_DEG / (2 ** depth)
    can_split = deg > config.OSM_TILE_MIN_DEG + 1e-12
    if can_split:
        # Тайл уже был разбит ранее: подтайлы в кэше — склеиваем без запроса.
        kids: list[dict] = []
        for di in (0, 1):
            for dj in (0, 1):
                cp = _osm_cache_path(2 * i + di, 2 * j + dj, depth + 1)
                cd = _read_osm_cache(cp) if _cached(cp) else None
                if cd is None:
                    kids = []
                    break
                kids.append(cd)
            if not kids:
                break
        if kids:
            return {
                "elements": [el for k in kids for el in k["elements"]],
                "_truncated": any(k.get("_truncated") for k in kids),
            }

    query = _overpass_query(i * deg, j * deg, (i + 1) * deg, (j + 1) * deg)
    data = await _query_mirrors(query)
    truncated = len(data["elements"]) >= config.OSM_TILE_LIMIT
    if truncated and can_split:
        parts = await asyncio.gather(*(
            _osm_tile(2 * i + di, 2 * j + dj, depth + 1) for di in (0, 1) for dj in (0, 1)
        ))
        # Склеенный результат тоже кэшируем: следующий вызов не пойдёт в сеть
        # и не будет заново собирать разбитое дерево по подтайлам.
        data = {
            "elements": [el for p in parts for el in p["elements"]],
            "_truncated": any(p.get("_truncated") for p in parts),
        }
    else:
        data["_truncated"] = truncated
    atomic_write_bytes(path, json.dumps(data).encode("utf-8"))
    return data


def osm_to_geojson(elements: list[dict], limit: int, bbox=None) -> tuple[dict, dict]:
    """Превращает ответ Overpass (out geom) в GeoJSON + счётчики по типам.

    bbox (lat_min, lon_min, lat_max, lon_max) — отбросить объекты за пределами района.
    """
    features: list[dict] = []
    counts: dict[str, int] = {}

    def inside(lat: float, lon: float) -> bool:
        if bbox is None:
            return True
        return bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]

    for el in elements:
        tags = el.get("tags") or {}
        # landuse-полигоны (жилые зоны) в слой линий не рисуем
        if str(tags.get("landuse", "")) in config.OSM_SETTLEMENT_LANDUSE:
            continue
        if el.get("type") == "node":
            kind = "брод"
            lat, lon = el.get("lat"), el.get("lon")
            if lat is None or lon is None or not inside(lat, lon):
                continue
            geom = [round(lon, 5), round(lat, 5)]
        else:
            geometry = el.get("geometry") or []
            if len(geometry) < 2:
                continue
            geom = [
                [round(p["lon"], 5), round(p["lat"], 5)]
                for p in geometry if "lon" in p and "lat" in p
            ]
            if bbox is not None:
                # обрезаем линию по району расчёта, чтобы не рисовать дороги за его краем
                geom = [p for p in geom if inside(p[1], p[0])]
            if len(geom) < 2:
                continue
            if "waterway" in tags:
                kind = "река" if tags["waterway"] == "river" else "ручей"
            elif tags.get("bridge") not in (None, "no"):
                kind = "мост"
            else:
                kind = "дорога"
        counts[kind] = counts.get(kind, 0) + 1
        if len(features) < limit:
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": geom}
                if el.get("type") == "node"
                else {"type": "LineString", "coordinates": geom},
                "properties": {"kind": kind, "name": tags.get("name", "")},
            })

    return {"type": "FeatureCollection", "features": features}, counts
