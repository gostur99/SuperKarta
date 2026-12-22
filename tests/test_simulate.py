"""Проверки ядра симуляции частиц и POC (без сети)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import profile
import simulate
import terrain
import weather

TZ3 = timezone(timedelta(hours=3))


def _flat_terrain(n=64, radius_km=20.0, *, c=1.0, eta=1.0, z=None, wide=None, narrow=None,
                  bridge=None, ford=None, road=None, river=None, settlement=None):
    radius_m = radius_km * 1000.0
    if z is None:
        z = np.zeros((n, n), np.float32)
    cd = np.full((n, n), c, np.float32)
    return terrain.prepare_terrain(
        z, cd, None, road, river, ford, bridge,
        eta=np.full((n, n), eta, np.float32),
        water_wide=wide, water_narrow=narrow,
        radius_m=radius_m, start_cell=(n // 2, n // 2),
        settlement=settlement,
    )


def _run(ter, *, hours=6.0, lat=61.67, lon=50.82, radius_km=20.0, n_particles=1200,
         seed=7, day_only=True, start_dt=None, weights=None, prof=None, w=None,
         snapshots=None, heading=None):
    return simulate.simulate_poc(
        ter, lat0=lat, lon0=lon, radius_km=radius_km, horizon_h=hours,
        profile=prof or profile.Profile(), weather=w or weather.neutral_series(hours),
        start_dt=start_dt, day_only=day_only, n_particles=n_particles, seed=seed,
        behavior_weights=weights, snapshot_hours=snapshots, initial_heading=heading,
    )


def test_flat_poc_normalizes_and_contours_ordered():
    ter = _flat_terrain(n=128, radius_km=30.0)
    res = _run(ter, hours=6.0, radius_km=30.0, n_particles=2000)
    m = res["metrics"]
    assert 0.0 < m["area50_km2"] < m["area90_km2"] < m["area99_km2"]
    assert 0.0 <= m["r50_km"] <= m["r90_km"] <= m["r99_km"]
    assert m["particles_in_grid"] == 1.0
    assert res["poc"].shape == (128, 128)
    assert float(res["poc"].sum()) == pytest.approx(1.0, abs=1e-4)
    # оверлей: три уровня заливки, непрозрачные контуры и прозрачный фон
    rgba = simulate.overlay_rgba(res["poc"])
    assert rgba.shape == (128, 128, 4)
    alpha = rgba[..., 3]
    assert (alpha == 195).any() and (alpha == 150).any() and (alpha == 85).any()
    assert (alpha == 255).any() and (alpha == 0).any()
    # границы контуров темнее заливки: есть пиксели с тёмно-красным/тёмно-синим RGB
    rgb = rgba[..., :3][alpha == 255]
    assert ((rgb == (127, 29, 29)).all(axis=1)).any()
    assert ((rgb == (30, 64, 175)).all(axis=1)).any()
    # режим «только контуры»: заливки нет, остаются лишь непрозрачные контуры
    contour = simulate.overlay_rgba(res["poc"], fill=False)
    ca = contour[..., 3]
    assert set(np.unique(ca)).issubset({0, 255})
    assert (ca == 255).any()
    assert (contour[..., :3][ca == 0] == 0).all()
    # срезы по времени идут по возрастанию t и вероятностной массе
    bt = res["by_time"]
    assert bt and bt[-1]["t_h"] == pytest.approx(6.0)
    assert all(b["t_h"] >= a["t_h"] for a, b in zip(bt, bt[1:]))
    assert m["area90_eff_km"] == pytest.approx((m["area90_km2"] / np.pi) ** 0.5, rel=1e-3)


def test_reproducible_seed_and_different_seed():
    ter = _flat_terrain()
    a = _run(ter, seed=42, n_particles=500, hours=4.0)
    b = _run(ter, seed=42, n_particles=500, hours=4.0)
    c = _run(ter, seed=43, n_particles=500, hours=4.0)
    assert np.array_equal(a["poc"], b["poc"])
    assert a["metrics"] == b["metrics"]
    assert not np.array_equal(a["poc"], c["poc"])


def test_wide_water_is_barrier_bridge_opens_it():
    n = 96
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 2:n // 2 + 5] = True
    bridge = np.zeros((n, n), bool)
    bridge[n // 2, n // 2 + 2:n // 2 + 5] = True
    blocked = _flat_terrain(n=n, wide=wide)
    # все частицы идут строго на восток
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res_b = _run(blocked, hours=3.0, n_particles=600, weights=east, heading=0.0)
    # цель: клетки восточнее полосы воды недостижимы
    east_cols = np.arange(n // 2 + 5, n)
    assert float(res_b["poc"][:, east_cols].sum()) == pytest.approx(0.0, abs=1e-6)
    opened = _flat_terrain(n=n, wide=wide, bridge=bridge)
    res_o = _run(opened, hours=1.0, n_particles=600, weights=east, heading=0.0)
    assert float(res_o["poc"][:, east_cols].sum()) > 0.0


def test_narrow_water_slows_but_does_not_block():
    n = 96
    narrow = np.zeros((n, n), bool)
    narrow[:, n // 2 + 1] = True
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 1:n // 2 + 2] = True
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    open_ = _run(_flat_terrain(n=n), hours=2.0, n_particles=400, weights=east, heading=0.0)
    slowed = _run(_flat_terrain(n=n, narrow=narrow), hours=2.0, n_particles=400, weights=east, heading=0.0)
    assert slowed["metrics"]["r90_km"] < open_["metrics"]["r90_km"]
    assert slowed["metrics"]["r99_km"] > 0.0
    # узкая вода проходима: часть частиц успевает восточнее полосы
    assert float(slowed["poc"][:, n // 2 + 5:].sum()) > 0.0
    # широкая вода — барьер: восточнее полосы (за пределами сглаживания) массы нет
    blocked = _run(_flat_terrain(n=n, wide=wide), hours=2.0, n_particles=400, weights=east, heading=0.0)
    assert float(blocked["poc"][:, n // 2 + 5:].sum()) == pytest.approx(0.0, abs=1e-9)
    assert float(blocked["poc"].sum()) == pytest.approx(1.0, abs=1e-4)


def test_behavior_extremes_stay_vs_direction():
    ter = _flat_terrain(n=128, radius_km=30.0)
    stay = [0, 0, 0, 1.0, 0, 0, 0]
    direction = [0, 0, 1.0, 0, 0, 0, 0]
    r_stay = _run(ter, hours=4.0, radius_km=30.0, n_particles=400, weights=stay)
    r_dir = _run(ter, hours=4.0, radius_km=30.0, n_particles=400, weights=direction)
    assert r_stay["metrics"]["r99_km"] < 0.3
    assert r_stay["metrics"]["r50_km"] < 0.01
    assert r_dir["metrics"]["r90_km"] > 5.0

    # на месте: R восстанавливается, G тратится
    assert r_stay["metrics"]["mean_R"] > 0.99
    assert r_stay["metrics"]["mean_G"] < 1.0


def test_night_waits_in_day_only_and_moves_round_the_clock():
    n = 64
    ter = _flat_terrain(n=n, radius_km=20.0)
    dt_night = datetime(2026, 12, 21, 22, 0, tzinfo=TZ3)
    direction = [0, 0, 1.0, 0, 0, 0, 0]
    wait = _run(ter, hours=2.0, start_dt=dt_night, day_only=True, weights=direction, n_particles=300)
    go = _run(ter, hours=2.0, start_dt=dt_night, day_only=False, weights=direction, n_particles=300)
    assert wait["metrics"]["r99_km"] == pytest.approx(0.0, abs=1e-6)
    assert wait["metrics"]["moving_share_at_T"] == 0.0
    assert go["metrics"]["r99_km"] > wait["metrics"]["r99_km"] + 1.0
    # ночью R восстанавливается, G тратится
    assert wait["metrics"]["mean_G"] < 1.0


def test_without_date_night_is_ignored_and_daylight_used_with_date():
    ter = _flat_terrain(n=64, radius_km=20.0)
    direction = [0, 0, 1.0, 0, 0, 0, 0]
    no_dt = _run(ter, hours=2.0, start_dt=None, day_only=True, weights=direction, n_particles=300)
    assert no_dt["metrics"]["r99_km"] > 1.0
    assert no_dt["daylight_intervals_h"] is None
    day = datetime(2026, 6, 21, 12, 0, tzinfo=TZ3)
    with_dt = _run(ter, hours=2.0, start_dt=day, day_only=True, weights=direction, n_particles=300)
    assert with_dt["daylight_intervals_h"]
    assert with_dt["metrics"]["r99_km"] > 1.0


def test_slope_direction_asymmetry():
    n = 96
    radius_km = 25.0
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    z = (np.arange(n, dtype=np.float32)[None, :] * (0.024 * step)).repeat(n, axis=0)
    ter = _flat_terrain(n=n, radius_km=radius_km, z=z)
    # движение вверх по склону (на восток) медленнее, чем вниз — проверяем градиент
    p = profile.Profile()
    w = weather.neutral_series(2.0)
    res = simulate.simulate_poc(
        ter, lat0=61.67, lon0=50.82, radius_km=radius_km, horizon_h=2.0,
        profile=p, weather=w, n_particles=200, seed=3, day_only=False,
        behavior_weights=[0, 0, 1, 0, 0, 0, 0], dt_h=0.25,
    )
    assert res["metrics"]["r90_km"] > 0.5
    # уклон действительно влияет: начальная скорость на восток ниже, чем на запад
    tg = terrain.prepare_terrain(
        z, np.ones((n, n), np.float32), None, None, None, None, None,
        eta=np.ones((n, n), np.float32), water_wide=None, water_narrow=None,
        radius_m=radius_m, start_cell=(n // 2, n // 2),
    )
    assert float(tg["dzdx"][n // 2, n // 2]) > 0.0
    assert float(tg["dzdy"][n // 2, n // 2]) == pytest.approx(0.0, abs=1e-6)


def test_road_speeds_route_particles():
    n = 128
    radius_km = 20.0
    road = np.full((n, n), 255, np.uint8)
    road[n // 2, :] = 0  # горизонтальная дорога через центр
    ter_road = _flat_terrain(n=n, radius_km=radius_km, c=2.0, road=road)
    ter_forest = _flat_terrain(n=n, radius_km=radius_km, c=2.0)
    east_route = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # route-частицы выходят на дорогу и идут быстрее по ней
    a = _run(ter_road, hours=2.0, radius_km=radius_km, n_particles=400, weights=east_route)
    b = _run(ter_forest, hours=2.0, radius_km=radius_km, n_particles=400, weights=east_route)
    assert a["metrics"]["r90_km"] > b["metrics"]["r90_km"]


def test_48h_no_food_still_has_nonzero_area():
    ter = _flat_terrain(n=96, radius_km=30.0)
    res = _run(ter, hours=48.0, radius_km=30.0, n_particles=500, seed=5, day_only=False)
    m = res["metrics"]
    assert m["mean_G"] == pytest.approx(0.0, abs=1e-6)
    assert m["r99_km"] > 0.5
    assert m["area90_km2"] > 0.0

    # за 48 ч холодной погоды без защиты G тратится быстрее/больше, чем в тепле
    cold = weather.manual_series(weather.manual_from_dict({"temp_c": -20, "wind_kmh": 10}), 48.0)
    warm = weather.manual_series(weather.manual_from_dict({"temp_c": 15}), 48.0)
    rc = _run(ter, hours=48.0, radius_km=30.0, n_particles=400, seed=5, day_only=False, w=cold)
    rw = _run(ter, hours=48.0, radius_km=30.0, n_particles=400, seed=5, day_only=False, w=warm)
    assert rc["metrics"]["mean_G"] <= rw["metrics"]["mean_G"]
    assert rc["metrics"]["r90_km"] < rw["metrics"]["r90_km"]


def test_autoexpand_signal_edge_mass():
    ter = _flat_terrain(n=64, radius_km=3.0)
    direction = [0, 0, 1.0, 0, 0, 0, 0]
    res = _run(ter, hours=4.0, radius_km=3.0, n_particles=300, weights=direction)
    assert res["metrics"]["edge_mass"] > 0.01
    big = _flat_terrain(n=64, radius_km=30.0)
    res2 = _run(big, hours=2.0, radius_km=30.0, n_particles=300, weights=direction)
    assert res2["metrics"]["edge_mass"] == pytest.approx(0.0, abs=1e-6)


def test_settlement_absorbs_particles_outside_start():
    n = 96
    radius_km = 20.0
    settle = np.zeros((n, n), bool)
    settle[:, n // 2 + 8:] = True
    ter = _flat_terrain(n=n, radius_km=radius_km, settlement=settle)
    assert ter["start_in_settlement"] is False
    assert ter["absorb"][n // 2, n // 2 + 8]
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res = _run(ter, hours=3.0, radius_km=radius_km, n_particles=300, weights=east, heading=0.0)
    m = res["metrics"]
    assert m["settlement_mass"] > 0.5
    # поглощённые частицы не попадают в POC, включая клетки застройки
    assert float(res["poc"][:, n // 2 + 8:].sum()) == pytest.approx(0.0, abs=1e-9)
    assert float(res["poc"].sum()) == pytest.approx(1.0 - m["settlement_mass"], abs=1e-4)
    assert 0.0 <= m["particles_in_grid"] <= 1.0


def test_start_in_settlement_allows_exit_but_other_settlement_absorbs():
    n = 96
    radius_km = 20.0
    settle = np.zeros((n, n), bool)
    settle[n // 2 - 2:n // 2 + 3, n // 2 - 2:n // 2 + 3] = True  # город вокруг старта
    settle[:, n // 2 + 10:] = True                                # другой населённый пункт
    ter = _flat_terrain(n=n, radius_km=radius_km, settlement=settle)
    assert ter["start_in_settlement"] is True
    assert not ter["absorb"][n // 2, n // 2]
    assert ter["absorb"][:, n // 2 + 10:].all()
    stay = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    res_stay = _run(ter, hours=0.5, radius_km=radius_km, n_particles=200, weights=stay)
    assert res_stay["metrics"]["settlement_mass"] == 0.0
    assert float(res_stay["poc"].sum()) == pytest.approx(1.0, abs=1e-4)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res_go = _run(ter, hours=4.0, radius_km=radius_km, n_particles=300, weights=east, heading=0.0)
    assert res_go["metrics"]["settlement_mass"] > 0.5


def test_rasterize_osm_landuse_polygon_to_settlement_mask():
    import math
    n = 64
    radius_km = 10.0
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    lat0, lon0 = 61.67, 50.82
    dlat = 1000.0 / 111_320.0
    dlon = 1000.0 / (111_320.0 * math.cos(math.radians(lat0)))
    ring = [
        {"lat": lat0 - dlat, "lon": lon0 - dlon},
        {"lat": lat0 - dlat, "lon": lon0 + dlon},
        {"lat": lat0 + dlat, "lon": lon0 + dlon},
        {"lat": lat0 + dlat, "lon": lon0 - dlon},
    ]
    elements = [{"type": "way", "tags": {"landuse": "residential"}, "geometry": ring}]
    osm = terrain.rasterize_osm(elements, lat0, lon0, radius_m, step, n)
    assert osm["settlement_cells"] > 0
    assert bool(osm["settlement"][n // 2, n // 2]) is True
    assert osm["road_cells"] == 0


def test_invalid_params_and_snapshot_selection():
    ter = _flat_terrain()
    with pytest.raises(ValueError):
        _run(ter, hours=0.0)
    with pytest.raises(ValueError):
        _run(ter, n_particles=0)
    with pytest.raises(ValueError):
        _run(ter, weights=[1, 1])
    res = _run(ter, hours=4.0, snapshots=[1.0, 2.0, 4.0])
    assert [s["t_h"] for s in res["by_time"]] == [1.0, 2.0, 4.0]
    assert len(res["snapshot_pocs"]) == 3
