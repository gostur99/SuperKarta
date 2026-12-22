"""Солнечная высота и световой день (NOAA, офлайн, без сети).

Перенесено из старого reach.py: функции не зависят от модели движения.
"""
from __future__ import annotations

import calendar
import math
from datetime import datetime, timedelta, timezone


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


def solar_elevation_deg(dt_utc: datetime, lat_deg: float, lon_deg: float) -> float:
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
        return solar_elevation_deg(start_utc + timedelta(hours=t_h), lat, lon) - threshold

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


def is_daytime(t_h: float, day_intervals: list[tuple[float, float]] | None) -> bool:
    """Светло ли в момент t_h; без даты (None) считаем, что да."""
    if day_intervals is None:
        return True
    for a, b in day_intervals:
        if a <= t_h < b:
            return True
    return False
