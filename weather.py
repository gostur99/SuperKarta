"""Погода: Open-Meteo (архив/прогноз) с кэшем, ручной и нейтральный режимы.

Одна погода на весь радиус расчёта — допущение (пространственная
неоднородность не моделируется). Ветер входит только через apparent
temperature (wind chill) и через холодный расход энергии; вода не моделируется.

Источник: Open-Meteo (free, некоммерческое использование), 9 переменных
<= 10 -> один запрос на расчёт (до 14 суток).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import config

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "snowfall",
    "snow_depth",
    "wind_speed_10m",
    "cloud_cover",
    "relative_humidity_2m",
    "weather_code",
]
WEATHER_CACHE_VERSION = 2      # v0.9: ключ включает версию, набор переменных и API
WEATHER_CACHE_TTL_H = 24.0     # v0.9: кэш погоды старше TTL перезапрашивается (допущение)


@dataclass(frozen=True)
class WeatherSample:
    temp_c: float = 10.0
    apparent_c: float = 10.0
    precip_mm_h: float = 0.0
    snowfall_cm_h: float = 0.0
    snow_depth_m: float = 0.0
    wind_kmh: float = 0.0
    cloud_pct: float = 50.0
    humidity_pct: float = 60.0
    code: int = 0


NEUTRAL_SAMPLE = WeatherSample()

ASSUMPTIONS = [
    "Погода: Open-Meteo (архив/прогноз), одна точка на весь радиус — допущение.",
    "Нейтральный режим: +10 °C, без осадков и ветра, без снега.",
    "Ветер учитывается только через wind chill (кажущуюся температуру) и холодный расход энергии; влага/вода не моделируются.",
    "Кэш погоды: ключ включает версию, набор переменных, API, координаты (0.01°) и даты; TTL 24 ч (допущение), устаревший кэш используется только при сбое сети.",
]


def apparent_temperature_c(temp_c: float, wind_kmh: float, humidity_pct: float = 60.0) -> float:
    """Кажущаяся температура: wind chill при T<=10 °C и ветре >4.8 км/ч, иначе T."""
    if temp_c <= 10.0 and wind_kmh > 4.8:
        v16 = wind_kmh ** 0.16
        return float(13.12 + 0.6215 * temp_c - 11.37 * v16 + 0.3965 * temp_c * v16)
    return float(temp_c)


@dataclass
class WeatherSeries:
    times_h: np.ndarray
    temp_c: np.ndarray
    apparent_c: np.ndarray
    precip_mm_h: np.ndarray
    snowfall_cm_h: np.ndarray
    snow_depth_m: np.ndarray
    wind_kmh: np.ndarray
    cloud_pct: np.ndarray
    humidity_pct: np.ndarray
    code: np.ndarray
    source: str = "neutral"
    cached: bool = False
    note: str = ""
    missing_note: str = ""

    def at(self, t_h: float) -> WeatherSample:
        t = float(np.clip(t_h, self.times_h[0], self.times_h[-1]))
        idx = int(np.searchsorted(self.times_h, t, side="right"))
        if idx <= 0:
            f = np.zeros((), dtype=np.float64)
            i0 = i1 = 0
        elif idx >= self.times_h.size:
            i0 = i1 = self.times_h.size - 1
            f = np.zeros((), dtype=np.float64)
        else:
            i0, i1 = idx - 1, idx
            span = float(self.times_h[i1] - self.times_h[i0])
            f = (t - float(self.times_h[i0])) / span if span > 0 else 0.0

        def lerp(arr):
            return float(arr[i0] + (arr[i1] - arr[i0]) * f)

        return WeatherSample(
            temp_c=lerp(self.temp_c),
            apparent_c=lerp(self.apparent_c),
            precip_mm_h=max(0.0, lerp(self.precip_mm_h)),
            snowfall_cm_h=max(0.0, lerp(self.snowfall_cm_h)),
            snow_depth_m=max(0.0, lerp(self.snow_depth_m)),
            wind_kmh=max(0.0, lerp(self.wind_kmh)),
            cloud_pct=float(np.clip(lerp(self.cloud_pct), 0.0, 100.0)),
            humidity_pct=float(np.clip(lerp(self.humidity_pct), 0.0, 100.0)),
            code=int(round(lerp(self.code))),
        )

    def summary(self) -> dict:
        return {
            "source": self.source,
            "cached": self.cached,
            "note": self.note,
            "hours": int(self.times_h.size),
            "temp_c": [round(float(self.temp_c.min()), 1), round(float(self.temp_c.max()), 1)],
            "wind_max_kmh": round(float(self.wind_kmh.max()), 1),
            "precip_max_mm_h": round(float(self.precip_mm_h.max()), 2),
            "snow_depth_max_m": round(float(self.snow_depth_m.max()), 2),
            "missing_note": self.missing_note,
        }


def _const_series(sample: WeatherSample, horizon_h: float, source: str, note: str = "") -> WeatherSeries:
    times = np.array([0.0, max(float(horizon_h), 0.5)], dtype=np.float64)
    n = times.size
    return WeatherSeries(
        times_h=times,
        temp_c=np.full(n, sample.temp_c, dtype=np.float64),
        apparent_c=np.full(n, sample.apparent_c, dtype=np.float64),
        precip_mm_h=np.full(n, sample.precip_mm_h, dtype=np.float64),
        snowfall_cm_h=np.full(n, sample.snowfall_cm_h, dtype=np.float64),
        snow_depth_m=np.full(n, sample.snow_depth_m, dtype=np.float64),
        wind_kmh=np.full(n, sample.wind_kmh, dtype=np.float64),
        cloud_pct=np.full(n, sample.cloud_pct, dtype=np.float64),
        humidity_pct=np.full(n, sample.humidity_pct, dtype=np.float64),
        code=np.full(n, sample.code, dtype=np.int32),
        source=source,
        cached=False,
        note=note,
    )


def neutral_series(horizon_h: float) -> WeatherSeries:
    return _const_series(NEUTRAL_SAMPLE, horizon_h, "neutral", "нейтральная погода (допущение)")


def manual_series(sample: WeatherSample, horizon_h: float) -> WeatherSeries:
    if sample.apparent_c is None:
        sample = replace(sample, apparent_c=apparent_temperature_c(sample.temp_c, sample.wind_kmh, sample.humidity_pct))
    return _const_series(sample, horizon_h, "manual", "ручной ввод погоды")


def manual_from_dict(data: dict) -> WeatherSample:
    temp_c = float(data.get("temp_c", 10.0))
    wind = float(data.get("wind_kmh", 0.0))
    hum = float(data.get("humidity_pct", 60.0))
    app = data.get("apparent_c")
    return WeatherSample(
        temp_c=temp_c,
        apparent_c=float(app) if app is not None else apparent_temperature_c(temp_c, wind, hum),
        precip_mm_h=max(0.0, float(data.get("precip_mm_h", 0.0))),
        snowfall_cm_h=max(0.0, float(data.get("snowfall_cm_h", 0.0))),
        snow_depth_m=max(0.0, float(data.get("snow_depth_m", 0.0))),
        wind_kmh=max(0.0, wind),
        cloud_pct=float(data.get("cloud_pct", 50.0)),
        humidity_pct=hum,
        code=int(data.get("code", 0)),
    )


def series_from_openmeteo(
    payload: dict, start_utc: datetime, horizon_h: float, *, cached: bool = False
) -> WeatherSeries:
    """Ответ Open-Meteo (UTC hourly) -> WeatherSeries от момента старта."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise ValueError("Open-Meteo: пустой hourly.time")

    missing: dict[str, int] = {}

    def arr(name: str, default: float = 0.0) -> np.ndarray:
        vals = hourly.get(name)
        if not vals:
            missing[name] = len(times)
            return np.full(len(times), default, dtype=np.float64)
        out = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
        # дыры заполняем ближайшим известным значением, но отмечаем их для предупреждения.
        nan_mask = ~np.isfinite(out)
        if nan_mask.any():
            missing[name] = int(nan_mask.sum())
            out[nan_mask] = np.nan
            good = np.flatnonzero(~np.isnan(out))
            if good.size == 0:
                out[:] = default
            else:
                idx = np.searchsorted(good, np.arange(out.size))
                left = good[np.clip(idx - 1, 0, good.size - 1)]
                right = good[np.clip(idx, 0, good.size - 1)]
                pick = np.where(np.abs(np.arange(out.size) - left) <= np.abs(right - np.arange(out.size)), left, right)
                out = out[pick]
        return out

    times_h = np.array(
        [
            (datetime.fromisoformat(str(t)).replace(tzinfo=timezone.utc) - start_utc).total_seconds() / 3600.0
            for t in times
        ],
        dtype=np.float64,
    )
    fields = {
        "temp_c": arr("temperature_2m", 10.0),
        "apparent_c": arr("apparent_temperature", 10.0),
        "precip_mm_h": arr("precipitation", 0.0),
        "snowfall_cm_h": arr("snowfall", 0.0),
        "snow_depth_m": arr("snow_depth", 0.0),
        "wind_kmh": arr("wind_speed_10m", 0.0),
        "cloud_pct": arr("cloud_cover", 50.0),
        "humidity_pct": arr("relative_humidity_2m", 60.0),
        "code": arr("weather_code", 0.0),
    }
    missing_note = ""
    if missing:
        parts = ", ".join(f"{name}×{cnt}" for name, cnt in missing.items())
        missing_note = f"Open-Meteo: пропущено значений ({parts}); заполнено ближайшими/по умолчанию"
    return WeatherSeries(
        times_h=times_h, source="open-meteo", cached=cached, missing_note=missing_note, **fields
    )


def _cache_fresh(path: Path, ttl_h: float | None = None) -> bool:
    """Свежесть файла кэша по mtime; ttl_h <= 0 отключает устаревание."""
    ttl = float(WEATHER_CACHE_TTL_H if ttl_h is None else ttl_h)
    if ttl <= 0.0:
        return True
    try:
        age_h = (time.time() - path.stat().st_mtime) / 3600.0
    except OSError:
        return False
    return age_h <= ttl


def _weather_cache_key(lat: float, lon: float, start_date: str, end_date: str, api: str) -> str:
    """Ключ кэша: версия, хэш набора переменных, API, координаты и даты."""
    varsig = hashlib.sha1(",".join(HOURLY_VARS).encode("utf-8")).hexdigest()[:8]
    s = f"w{WEATHER_CACHE_VERSION}_{varsig}_{api}_{lat:.2f}_{lon:.2f}_{start_date}_{end_date}"
    return hashlib.md5(s.encode()).hexdigest()[:16]


async def _fetch_openmeteo(
    lat: float, lon: float, start_date: str, end_date: str, api: str
) -> tuple[dict, str]:
    import httpx

    url = FORECAST_URL if api == "forecast" else ARCHIVE_URL
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
    }
    headers = {"User-Agent": config.USER_AGENT}
    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT, headers=headers) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    if data.get("error"):
        raise RuntimeError(data.get("reason") or "Open-Meteo error")
    return data, api


def clear_weather_cache(cache_dir: Path | None = None) -> int:
    d = (cache_dir or (config.CACHE_DIR / "weather"))
    n = 0
    if d.exists():
        for p in d.glob("*.json"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


async def load_weather(
    lat: float,
    lon: float,
    start_dt: datetime | None,
    horizon_h: float,
    *,
    mode: str = "auto",
    manual: WeatherSample | None = None,
    cache_dir: Path | None = None,
    cache_ttl_h: float | None = None,
) -> WeatherSeries:
    """Загрузить погоду (auto/manual/neutral). При сбое сети — нейтральная с пометкой."""
    if mode == "neutral":
        return _const_series(NEUTRAL_SAMPLE, horizon_h, "neutral", "нейтральная погода (режим neutral)")
    if mode == "manual":
        return manual_series(manual or NEUTRAL_SAMPLE, horizon_h)
    if mode != "auto":
        raise ValueError(f"неизвестный режим погоды: {mode!r}")
    if start_dt is None:
        return _const_series(NEUTRAL_SAMPLE, horizon_h, "neutral", "дата старта не задана — нейтральная погода")

    start_utc = start_dt.astimezone(timezone.utc)
    start_date = start_utc.date()
    days = max(1, int(math.ceil(float(horizon_h) / 24.0)) + 1)
    end_date = start_date + timedelta(days=min(days, 13))
    today = datetime.now(timezone.utc).date()

    # выбор API: свежие даты — forecast (умеет прошлое до ~90 суток), старые — archive
    if start_date >= today - timedelta(days=85) and end_date <= today + timedelta(days=14):
        apis = ["forecast", "archive"]
    else:
        apis = ["archive", "forecast"]

    cache_root = cache_dir or (config.CACHE_DIR / "weather")
    cache_root.mkdir(parents=True, exist_ok=True)
    last_err = None
    for api in apis:
        key = _weather_cache_key(lat, lon, start_date.isoformat(), end_date.isoformat(), api)
        path = cache_root / f"{key}.json"
        payload = None
        cached = False
        stale_used = False
        stale_payload = None
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                cached = True
            except Exception:
                payload = None
        if payload is not None and not _cache_fresh(path, cache_ttl_h):
            # Прогноз/архив устарел: пробуем перезапросить; старый кэш держим как запасной.
            stale_payload = payload
            payload = None
            cached = False
        if payload is None:
            try:
                payload, _ = await asyncio.wait_for(
                    _fetch_openmeteo(lat, lon, start_date.isoformat(), end_date.isoformat(), api),
                    timeout=config.REQUEST_TIMEOUT + 2.0,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(path)
            except Exception as exc:  # пробуем следующий API, потом нейтральную
                last_err = f"{type(exc).__name__}: {exc}"
                if stale_payload is not None:
                    payload = stale_payload
                    cached = True
                    stale_used = True
                else:
                    continue
        try:
            series = series_from_openmeteo(payload, start_utc, horizon_h, cached=cached)
            series.note = (
                f"Open-Meteo ({api})"
                + (" из кэша" if cached else "")
                + (" (устаревший кэш)" if stale_used else "")
            )
            return series
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue

    series = neutral_series(horizon_h)
    series.note = f"Open-Meteo недоступен ({last_err or 'нет данных'}) — нейтральная погода"
    return series
