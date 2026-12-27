"""Инварианты физики: профиль, погода, усталость R/G (без сети)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import fatigue
import profile
import sun
import weather
from weather import WeatherSample

TZ3 = timezone(timedelta(hours=3))

NEUTRAL = WeatherSample()


def _step(**kw):
    base = dict(
        R=np.array([1.0]),
        G=np.array([1.0]),
        awake_h=np.array([0.0]),
        moving=np.array([True]),
        v_terrain_ms=np.array([1.0]),
        slope=np.array([0.0]),
        eta_cover=np.array([1.0]),
        sample=NEUTRAL,
        dt_h=1.0,
        p_lim_base=500.0,
        mass_kg=75.0,
        load_kg=5.0,
        w_prime_j=profile.DEFAULT_W_PRIME_J,
        e_glycogen_j=profile.DEFAULT_GLYCOGEN_J,
    )
    base.update(kw)
    return fatigue.advance(**base)


# --------------------------------------------------------------------------
# Профиль
# --------------------------------------------------------------------------
def test_profile_vo2max_jackson_equation_and_validation():
    p = profile.Profile(age=40, sex="m", mass_kg=75, height_m=1.75, activity_rating=5, pack_kg=5)
    bmi = 75 / 1.75 ** 2
    want = 56.363 + 1.921 * 5 - 0.381 * 40 - 0.754 * bmi + 10.987
    assert profile.vo2max_ml_kg_min(p) == pytest.approx(want, rel=1e-6)
    pf = profile.Profile(age=40, sex="f", mass_kg=75, height_m=1.75, activity_rating=5)
    assert profile.vo2max_ml_kg_min(pf) == pytest.approx(want - 10.987, rel=1e-6)
    # ограничения по здоровью снижают предел и/или скорость
    assert profile.sustainable_power_w(profile.Profile(health="heart")) < profile.sustainable_power_w(p)
    assert profile.speed_factor(profile.Profile(health="mobility")) < 1.0
    with pytest.raises(ValueError):
        profile.Profile(sex="x").validate()
    # Jackson et al. (1990): вне 20…79 лет формула не экстраполируется
    assert profile.Profile(age=profile.JACKSON_AGE_MIN).validate().age == 20
    assert profile.Profile(age=profile.JACKSON_AGE_MAX).validate().age == 79
    for bad_age in (19.0, 19.9, 79.1, 80.0, 5.0):
        with pytest.raises(ValueError, match="20…79"):
            profile.Profile(age=bad_age).validate()
        with pytest.raises(ValueError, match="20…79"):
            profile.vo2max_ml_kg_min(profile.Profile(age=bad_age))


def test_vo2max_ordered_by_activity_and_age():
    young = profile.vo2max_ml_kg_min(profile.Profile(age=25, activity_rating=8))
    old = profile.vo2max_ml_kg_min(profile.Profile(age=70, activity_rating=8))
    lazy = profile.vo2max_ml_kg_min(profile.Profile(age=25, activity_rating=1))
    assert young > lazy and young > old


# --------------------------------------------------------------------------
# Pandolf
# --------------------------------------------------------------------------
def test_pandolf_basal_and_roundtrip():
    basal = fatigue.p_basal_w(75.0, 5.0)
    assert basal == pytest.approx(1.5 * 75 + 2.0 * 80 * (5 / 75) ** 2)
    assert fatigue.pandolf_w(0.0, 0.0, 75.0, 5.0, 1.0) == pytest.approx(basal)
    # мощность растёт со скоростью и уклоном
    assert fatigue.pandolf_w(1.2, 0.0, 75.0, 5.0) > fatigue.pandolf_w(0.8, 0.0, 75.0, 5.0)
    assert fatigue.pandolf_w(1.0, 0.1, 75.0, 5.0) > fatigue.pandolf_w(1.0, 0.0, 75.0, 5.0)
    assert fatigue.pandolf_w(1.0, 0.0, 75.0, 15.0) > fatigue.pandolf_w(1.0, 0.0, 75.0, 5.0)
    # обратная функция
    for slope in (-0.1, 0.0, 0.1, 0.25):
        target = 550.0
        v = float(fatigue.v_from_power_ms(target, slope, 75.0, 5.0, 1.2))
        assert v > 0
        assert float(fatigue.pandolf_w(v, slope, 75.0, 5.0, 1.2)) == pytest.approx(target, rel=1e-6)
    assert float(fatigue.v_from_power_ms(50.0, 0.0, 75.0, 5.0)) == 0.0


def test_terrain_speed_cover_and_grip():
    flat = float(fatigue.terrain_speed_kmh(0.0, 1.0))
    assert flat == pytest.approx(6.0 * np.exp(-3.5 * 0.05))
    assert float(fatigue.terrain_speed_kmh(0.0, 2.0)) == pytest.approx(flat / 2.0)
    assert float(fatigue.terrain_speed_kmh(0.0, 1.0, 0.9)) == pytest.approx(flat * 0.9)


# --------------------------------------------------------------------------
# R, G: ограничения и восстановление
# --------------------------------------------------------------------------
def test_r_zero_does_not_block_movement_but_slows():
    """R=0: нельзя превышать P_lim, скорость падает, но движение продолжается."""
    kw = dict(mass_kg=100.0, load_kg=20.0, p_lim_base=200.0, dt_h=0.5)
    out0 = _step(R=np.array([0.0]), v_terrain_ms=np.array([1.0]), **kw)
    out_lim = _step(R=np.array([1.0]), G=np.array([0.0]), v_terrain_ms=np.array([1.0]), **kw)
    assert 0.0 < float(out0["v_ms"][0]) < 1.0
    assert float(out0["dist_m"][0]) > 0.0
    assert float(out0["power_w"][0]) <= 200.0 * 1.001
    assert float(out0["R"][0]) == pytest.approx(0.0)
    # при G=0 предел ненулевой, но меньше, чем при G=1
    lim_full = float(fatigue.p_lim_eff(500.0, 1.0, NEUTRAL, 0.0, 75.0, 5.0))
    lim_zero = float(fatigue.p_lim_eff(500.0, 0.0, NEUTRAL, 0.0, 75.0, 5.0))
    assert 0.0 < lim_zero < lim_full
    assert lim_zero >= float(fatigue.p_basal_w(75.0, 5.0))


def test_r_drains_when_over_limit_then_respects_floor():
    """Выше P_lim: R тает за W'; после R=0 скорость ограничена мощностью."""
    kw = dict(mass_kg=100.0, load_kg=20.0, p_lim_base=200.0)
    # за 1 ч при P_req >> P_lim и W'=20 кДж: R обнулится; скорость на остатке ниже terrain
    out = _step(R=np.array([0.2]), v_terrain_ms=np.array([1.0]), dt_h=1.0, **kw)
    assert float(out["R"][0]) == pytest.approx(0.0)
    assert 0.0 < float(out["v_ms"][0]) < 1.0
    assert float(out["limited_share"][0]) > 0.0
    # больше R — больший путь за то же время (часть шага пройдена быстрее)
    out_more = _step(R=np.array([0.6]), v_terrain_ms=np.array([1.0]), dt_h=1.0, **kw)
    assert float(out_more["dist_m"][0]) >= float(out["dist_m"][0]) - 1e-9


def test_recovery_on_easy_segment():
    """Лёгкий участок (P < P_lim): R растёт, G снижается."""
    out = _step(R=np.array([0.2]), G=np.array([1.0]), v_terrain_ms=np.array([0.8]), dt_h=1.0)
    assert float(out["R"][0]) > 0.2
    assert float(out["G"][0]) < 1.0
    # восстановление насыщается к 1 и g→0 у предела
    r = 0.2
    for _ in range(200):
        o = _step(R=np.array([r]), v_terrain_ms=np.array([0.8]), dt_h=0.5)
        r = float(o["R"][0])
    assert 0.9 < r <= 1.0
    assert float(out["power_w"][0]) >= float(fatigue.p_basal_w(75.0, 5.0))


def test_rest_recovers_r_and_spends_g_cold_without_shelter():
    out = _step(R=np.array([0.3]), G=np.array([1.0]), moving=np.array([False]), dt_h=2.0)
    assert float(out["R"][0]) > 0.3
    assert float(out["G"][0]) < 1.0
    assert float(out["dist_m"][0]) == 0.0
    assert float(out["power_w"][0]) == pytest.approx(float(fatigue.p_basal_w(75.0, 5.0)))

    cold = WeatherSample(temp_c=-15, apparent_c=-20)
    cold_open = _step(R=np.array([0.5]), G=np.array([1.0]), moving=np.array([False]), sample=cold, dt_h=2.0)
    cold_prot = _step(
        R=np.array([0.5]), G=np.array([1.0]), moving=np.array([False]), sample=cold, dt_h=2.0, protected=True
    )
    assert float(cold_open["G"][0]) < float(cold_prot["G"][0]) < 1.0
    # ночью во сне бодрствование уменьшается, днём растёт
    night = _step(R=np.array([0.5]), moving=np.array([False]), awake_h=np.array([10.0]), is_night=True, dt_h=2.0)
    day = _step(R=np.array([0.5]), moving=np.array([False]), awake_h=np.array([10.0]), is_night=False, dt_h=2.0)
    assert float(night["awake_h"][0]) == pytest.approx(8.0)
    assert float(day["awake_h"][0]) == pytest.approx(12.0)


def test_g_zero_lower_limit_not_zero_and_keeps_moving():
    """При G=0 предел падает до пола, но остаётся положительным: идти можно."""
    out = _step(G=np.array([0.0]), v_terrain_ms=np.array([1.0]), p_lim_base=500.0, dt_h=0.5)
    assert float(out["p_lim_w"][0]) > 0.0
    assert float(out["v_ms"][0]) > 0.0
    assert float(out["dist_m"][0]) > 0.0
    lim_full = float(fatigue.p_lim_eff(500.0, 1.0, NEUTRAL, 0.0, 75.0, 5.0))
    lim_zero = float(fatigue.p_lim_eff(500.0, 0.0, NEUTRAL, 0.0, 75.0, 5.0))
    assert lim_zero == pytest.approx(lim_full * fatigue.G_FLOOR)


def test_weather_no_double_penalty_and_factors():
    # холод: выше расход P, P_lim не снижается; жара: ниже P_lim, P не растёт
    assert float(fatigue.cold_p_factor(-10.0)) == pytest.approx(1.18, rel=1e-3)
    assert float(fatigue.cold_p_factor(5.0)) == pytest.approx(1.0)
    assert float(fatigue.cold_p_factor(-40.0)) == pytest.approx(1.36, rel=1e-3)
    assert float(fatigue.heat_p_lim_factor(31.0)) == pytest.approx(0.89, rel=1e-3)
    assert float(fatigue.heat_p_lim_factor(10.0)) == pytest.approx(1.0)
    assert float(fatigue.heat_p_lim_factor(60.0)) == pytest.approx(fatigue.HEAT_FLOOR)
    # снег влияет через η, а не вторым множителем скорости
    assert float(fatigue.snow_eta_add(0.1)) == pytest.approx(0.8, rel=1e-6)
    assert float(fatigue.snow_eta_add(5.0)) == pytest.approx(fatigue.SNOW_ETA_MAX)
    assert float(fatigue.grip_factor(1.0, 0.0)) == pytest.approx(0.95)
    assert float(fatigue.grip_factor(0.0, 1.0)) == pytest.approx(0.90)
    assert float(fatigue.grip_factor(0.0, 0.0)) == pytest.approx(1.0)
    # v0.9: непрерывная рампа осадков (без ступеньки >0.5) и плато выше порога
    assert float(fatigue.grip_factor(0.25, 0.0)) == pytest.approx(0.975)
    assert float(fatigue.grip_factor(0.4, 0.0)) < float(fatigue.grip_factor(0.2, 0.0)) < 1.0
    near = float(fatigue.grip_factor(fatigue.PRECIP_RAMP_MM_H - 1e-6, 0.0))
    at = float(fatigue.grip_factor(fatigue.PRECIP_RAMP_MM_H, 0.0))
    assert near == pytest.approx(at, abs=1e-5)
    assert float(fatigue.grip_factor(5.0, 0.0)) == pytest.approx(float(fatigue.grip_factor(0.5, 0.0)))
    # покой: рампа даёт половину штрафа при половине порога и без разрыва на пороге
    assert fatigue.rest_energy_factor(WeatherSample(precip_mm_h=0.25)) == pytest.approx(1.1)
    r_near = fatigue.rest_energy_factor(WeatherSample(precip_mm_h=fatigue.PRECIP_RAMP_MM_H - 1e-6))
    r_at = fatigue.rest_energy_factor(WeatherSample(precip_mm_h=fatigue.PRECIP_RAMP_MM_H))
    assert r_near == pytest.approx(r_at, abs=1e-5)
    assert r_at == pytest.approx(fatigue.REST_WET_FACTOR)

    # холод повышает P шага, но не меняет доступную скорость местности при P<P_lim
    cold = WeatherSample(temp_c=-10, apparent_c=-10)
    warm = _step(v_terrain_ms=np.array([0.8]), sample=NEUTRAL, dt_h=0.5)
    chill = _step(v_terrain_ms=np.array([0.8]), sample=cold, dt_h=0.5)
    assert float(chill["power_w"][0]) > float(warm["power_w"][0])
    assert float(chill["v_ms"][0]) == pytest.approx(float(warm["v_ms"][0]))

    # жара снижает P_lim
    hot = WeatherSample(temp_c=35, apparent_c=35)
    h = _step(v_terrain_ms=np.array([0.8]), sample=hot, dt_h=0.5)
    assert float(h["p_lim_w"][0]) < float(fatigue.p_lim_eff(500.0, 1.0, NEUTRAL, 0.0, 75.0, 5.0))


def test_weather_protection_cancels_cold_in_movement_and_rest_but_keeps_snow():
    cold = WeatherSample(temp_c=-20, apparent_c=-25)
    # покой: без защиты холод/осадки ускоряют расход G, с защитой — базовый расход
    rest_open = _step(R=np.array([0.5]), G=np.array([1.0]), moving=np.array([False]),
                      sample=cold, dt_h=2.0)
    rest_prot = _step(R=np.array([0.5]), G=np.array([1.0]), moving=np.array([False]),
                      sample=cold, dt_h=2.0, protected=True)
    assert float(fatigue.rest_energy_factor(cold, protected=False)) > 1.0
    assert float(fatigue.rest_energy_factor(cold, protected=True)) == pytest.approx(1.0)
    assert float(rest_prot["G"][0]) > float(rest_open["G"][0])

    # движение выше P_lim: без защиты холод режет допустимую скорость, с защитой — нет
    kw = dict(mass_kg=100.0, load_kg=20.0, p_lim_base=300.0,
              v_terrain_ms=np.array([1.4]), dt_h=0.5)
    move_open = _step(R=np.array([0.0]), sample=cold, **kw)
    move_prot = _step(R=np.array([0.0]), sample=cold, protected=True, **kw)
    assert float(move_prot["dist_m"][0]) > float(move_open["dist_m"][0]) > 0.0

    # защита не отменяет снег на местности (η) и сцепление
    snowy = WeatherSample(temp_c=-5, apparent_c=-5, snowfall_cm_h=1.0, snow_depth_m=0.2)
    dry = WeatherSample(temp_c=-5, apparent_c=-5)
    snowy_step = _step(R=np.array([1.0]), sample=snowy, protected=True, dt_h=0.5)
    dry_step = _step(R=np.array([1.0]), sample=dry, protected=True, dt_h=0.5)
    assert float(fatigue.grip_factor(0.0, 1.0)) == pytest.approx(fatigue.GRIP_SNOW)
    assert float(snowy_step["dist_m"][0]) < float(dry_step["dist_m"][0])
    # жара по-прежнему снижает P_lim при защите
    hot = WeatherSample(temp_c=35, apparent_c=35)
    p_hot = _step(R=np.array([1.0]), sample=hot, protected=True, dt_h=0.5)
    assert float(p_hot["p_lim_w"][0]) < float(fatigue.p_lim_eff(500.0, 1.0, NEUTRAL, 0.0, 75.0, 5.0))


def test_alertness_reduces_limit_with_sleeplessness():
    f24 = float(fatigue.alertness_factor(24.0))
    f40 = float(fatigue.alertness_factor(40.0))
    f60 = float(fatigue.alertness_factor(60.0))
    assert float(fatigue.alertness_factor(10.0)) == 1.0
    assert 1.0 > f24 > f40 > f60 == pytest.approx(fatigue.AWAKE_FLOOR)


def test_48h_without_food_reduces_distance_not_zero():
    """48 ч без еды: G→0, скорость падает, но путь не нулевой (пол предела > 0)."""
    R, G, A = np.array([1.0]), np.array([1.0]), np.array([0.0])
    dist = 0.0
    for _ in range(48):
        o = _step(
            R=R, G=G, awake_h=A, v_terrain_ms=np.array([0.8]), dt_h=1.0,
            p_lim_base=500.0, mass_kg=75.0, load_kg=5.0,
        )
        R, G, A = o["R"], o["G"], o["awake_h"]
        dist += float(o["dist_m"][0])
    assert float(G[0]) == pytest.approx(0.0)
    assert dist > 0.0
    # с едой (не тратим G) путь больше
    out_full = _step(R=np.array([1.0]), G=np.array([1.0]), v_terrain_ms=np.array([0.8]), dt_h=48.0)
    assert dist < float(out_full["dist_m"][0])


# --------------------------------------------------------------------------
# Погода: парсинг, интерполяция, кэш
# --------------------------------------------------------------------------
def test_weather_series_interpolation_and_modes():
    payload = {
        "hourly": {
            "time": ["2026-12-21T00:00", "2026-12-21T01:00", "2026-12-21T02:00"],
            "temperature_2m": [-10.0, -8.0, None],
            "apparent_temperature": [-15.0, -12.0, None],
            "precipitation": [0.0, 1.0, 0.0],
            "snowfall": [0.0, 0.0, 0.0],
            "snow_depth": [0.1, 0.1, 0.1],
            "wind_speed_10m": [5.0, 10.0, 5.0],
            "cloud_cover": [0, 50, 100],
            "relative_humidity_2m": [80, 85, 90],
            "weather_code": [1, 3, 71],
        }
    }
    start = datetime(2026, 12, 21, 0, 30, tzinfo=timezone.utc)
    s = weather.series_from_openmeteo(payload, start, 2.0)
    assert s.source == "open-meteo"
    assert s.times_h[0] == pytest.approx(-0.5)
    assert "temperature_2m" in s.missing_note and "apparent_temperature" in s.missing_note
    a = s.at(0.0)  # 00:30 UTC -> середина между -10 и -8
    assert a.temp_c == pytest.approx(-9.0)
    assert a.precip_mm_h == pytest.approx(0.5)
    assert s.at(100.0).temp_c == pytest.approx(s.temp_c[-1])

    man = weather.manual_series(weather.manual_from_dict({"temp_c": -5, "wind_kmh": 20}), 24.0)
    assert man.source == "manual"
    assert man.at(5.0).apparent_c < -5
    neu = weather.neutral_series(24.0)
    assert neu.source == "neutral" and neu.at(10.0).temp_c == 10.0


def test_weather_cache_and_fallback(monkeypatch, tmp_path):
    calls = []

    async def fake_fetch(lat, lon, sd, ed, api):
        calls.append((api, sd, ed))
        return {
            "hourly": {
                "time": ["2026-01-10T00:00", "2026-01-10T01:00"],
                "temperature_2m": [-5, -4],
                "apparent_temperature": [-10, -9],
                "precipitation": [0, 0],
                "snowfall": [0, 0],
                "snow_depth": [0.2, 0.2],
                "wind_speed_10m": [5, 5],
                "cloud_cover": [100, 100],
                "relative_humidity_2m": [80, 80],
                "weather_code": [71, 71],
            }
        }, api

    monkeypatch.setattr(weather, "_fetch_openmeteo", fake_fetch)
    start = datetime(2026, 1, 10, 0, 0, tzinfo=timezone.utc)
    s1 = asyncio.run(weather.load_weather(61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path))
    assert s1.source == "open-meteo" and not s1.cached
    assert len(calls) == 1
    s2 = asyncio.run(weather.load_weather(61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path))
    assert s2.cached is True
    assert len(calls) == 1
    assert s2.at(0.0).temp_c == pytest.approx(-5.0)

    async def broken_fetch(*_args):
        raise RuntimeError("no net")

    monkeypatch.setattr(weather, "_fetch_openmeteo", broken_fetch)
    s3 = asyncio.run(weather.load_weather(10.0, 20.0, start, 12.0, mode="auto", cache_dir=tmp_path))
    assert s3.source == "neutral"
    # neutral и без даты
    s4 = asyncio.run(weather.load_weather(10.0, 20.0, None, 12.0, mode="auto", cache_dir=tmp_path))
    assert s4.source == "neutral"


def test_weather_cache_version_ttl_and_stale_fallback(monkeypatch, tmp_path):
    """v0.9: ключ кэша версионирован, TTL форсирует обновление, устаревший кэш — только запасной."""
    import os
    import time

    calls = []
    temps = [-5.0, -7.0]

    def payload(t):
        return {"hourly": {
            "time": ["2026-01-10T00:00", "2026-01-10T01:00"],
            "temperature_2m": [t, t], "apparent_temperature": [t, t],
            "precipitation": [0, 0], "snowfall": [0, 0], "snow_depth": [0.2, 0.2],
            "wind_speed_10m": [5, 5], "cloud_cover": [100, 100],
            "relative_humidity_2m": [80, 80], "weather_code": [71, 71],
        }}

    async def fake_fetch(lat, lon, sd, ed, api):
        calls.append(api)
        return payload(temps[min(len(calls) - 1, len(temps) - 1)]), api

    monkeypatch.setattr(weather, "_fetch_openmeteo", fake_fetch)
    start = datetime(2026, 1, 10, 0, 0, tzinfo=timezone.utc)
    s1 = asyncio.run(weather.load_weather(
        61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path, cache_ttl_h=1.0))
    assert not s1.cached and s1.at(0.0).temp_c == pytest.approx(-5.0)
    assert len(calls) == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    # Ключ включает версию, набор переменных, API, координаты и даты.
    key_now = weather._weather_cache_key(61.67, 50.82, "2026-01-10", "2026-01-12", "archive")
    assert files[0].stem == key_now
    assert key_now != weather._weather_cache_key(61.67, 50.82, "2026-01-10", "2026-01-12", "forecast")
    orig_ver = weather.WEATHER_CACHE_VERSION
    monkeypatch.setattr(weather, "WEATHER_CACHE_VERSION", orig_ver + 1)
    assert weather._weather_cache_key(61.67, 50.82, "2026-01-10", "2026-01-12", "archive") != key_now
    monkeypatch.setattr(weather, "WEATHER_CACHE_VERSION", orig_ver)
    orig_vars = weather.HOURLY_VARS
    monkeypatch.setattr(weather, "HOURLY_VARS", orig_vars + ["extra_var"])
    assert weather._weather_cache_key(61.67, 50.82, "2026-01-10", "2026-01-12", "archive") != key_now
    monkeypatch.setattr(weather, "HOURLY_VARS", orig_vars)

    # Свежий кэш не запрашивает сеть.
    s_fresh = asyncio.run(weather.load_weather(
        61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path, cache_ttl_h=1.0))
    assert s_fresh.cached is True and len(calls) == 1

    # Состарили файл сильнее TTL -> сеть вызывается снова, температура обновилась.
    old = time.time() - 2.0 * 3600.0
    os.utime(files[0], (old, old))
    s2 = asyncio.run(weather.load_weather(
        61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path, cache_ttl_h=1.0))
    assert len(calls) == 2 and s2.cached is False
    assert s2.at(0.0).temp_c == pytest.approx(-7.0)

    # Снова устарел, сеть сломана -> берём устаревший кэш с пометкой, не neutral.
    os.utime(files[0], (old, old))
    async def broken(*_args):
        raise RuntimeError("no net")
    monkeypatch.setattr(weather, "_fetch_openmeteo", broken)
    s3 = asyncio.run(weather.load_weather(
        61.67, 50.82, start, 12.0, mode="auto", cache_dir=tmp_path, cache_ttl_h=1.0))
    assert s3.source == "open-meteo" and s3.cached is True
    assert "устаревший кэш" in s3.note
    assert s3.at(0.0).temp_c == pytest.approx(-7.0)


# --------------------------------------------------------------------------
# Световой день (перенесено из старых тестов reach.py)
# --------------------------------------------------------------------------
def test_sun_daylight_komi_seasons_and_polar():
    summer = sun.daylight_intervals(61.67, 50.82, datetime(2026, 6, 21, tzinfo=TZ3), 24.0)
    winter = sun.daylight_intervals(61.67, 50.82, datetime(2026, 12, 21, tzinfo=TZ3), 24.0)
    ls = sum(b - a for a, b in summer)
    lw = sum(b - a for a, b in winter)
    assert 19.0 < ls < 20.5
    assert 4.5 < lw < 6.0
    assert sun.daylight_intervals(61.67, 50.82, None, 24.0) is None
    polar = sun.daylight_intervals(78.0, 15.0, datetime(2026, 6, 21, tzinfo=timezone.utc), 24.0)
    assert polar == [(0.0, 24.0)]
    # ночь с 22:00: рассвет наступает только через ~10.9 ч
    night = sun.daylight_intervals(61.67, 50.82, datetime(2026, 12, 21, 22, tzinfo=TZ3), 24.0)
    assert night[0][0] == pytest.approx(10.9, abs=0.3)


def test_parse_start_datetime():
    a = sun.parse_start_datetime("2026-12-18T14:30", 3.0)
    assert a.utcoffset() == timedelta(hours=3)
    b = sun.parse_start_datetime("2026-12-18T14:30:00Z", 3.0)
    assert b.utcoffset() == timedelta(0)
    assert sun.parse_start_datetime(None, 3.0) is None
    with pytest.raises(ValueError):
        sun.parse_start_datetime("не дата", 3.0)
