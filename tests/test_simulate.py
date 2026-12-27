"""Проверки ядра симуляции частиц и POC (без сети)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import config
import model_params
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
         snapshots=None, heading=None, sigma=None, decision_h=None, dt_h=None):
    kwargs = {}
    if sigma is not None:
        kwargs["sigma_cells"] = sigma
    if decision_h is not None:
        kwargs["decision_interval_h"] = decision_h
    if dt_h is not None:
        kwargs["dt_h"] = dt_h
    return simulate.simulate_poc(
        ter, lat0=lat, lon0=lon, radius_km=radius_km, horizon_h=hours,
        profile=prof or profile.Profile(), weather=w or weather.neutral_series(hours),
        start_dt=start_dt, day_only=day_only, n_particles=n_particles, seed=seed,
        behavior_weights=weights, snapshot_hours=snapshots, initial_heading=heading,
        **kwargs,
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


def test_larger_sigma_widens_poc():
    ter = _flat_terrain(n=96, radius_km=20.0)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    sharp = _run(ter, hours=2.0, n_particles=800, weights=east, heading=0.0, sigma=0.5)
    smooth = _run(ter, hours=2.0, n_particles=800, weights=east, heading=0.0, sigma=3.0)
    assert smooth["metrics"]["area90_km2"] > sharp["metrics"]["area90_km2"]
    assert smooth["metrics"]["area99_km2"] > sharp["metrics"]["area99_km2"]
    assert float(smooth["poc"].sum()) == pytest.approx(1.0, abs=1e-4)


def test_reproducible_seed_and_different_seed():
    ter = _flat_terrain()
    a = _run(ter, seed=42, n_particles=500, hours=4.0)
    b = _run(ter, seed=42, n_particles=500, hours=4.0)
    c = _run(ter, seed=43, n_particles=500, hours=4.0)
    assert np.array_equal(a["poc"], b["poc"])
    assert a["metrics"] == b["metrics"]
    assert not np.array_equal(a["poc"], c["poc"])


def test_same_params_hash_gives_identical_simulation():
    import model_params

    ter = _flat_terrain()
    defaults = model_params.effective_values({})
    seed_params = {"simulate.direction_turn_sigma": 0.25, "movement.cover_c_30_day": 1.4}
    with model_params.apply_overrides(seed_params):
        a = _run(ter, seed=11, n_particles=500, hours=3.0)
    # Те же эффективные значения, но другой способ задания: часть — как
    # значение по умолчанию, остальное — те же overrides.
    equivalent = {"simulate.direction_turn_sigma": 0.25, "movement.cover_c_30_day": 1.4,
                  "fatigue.g_floor": defaults["fatigue.g_floor"]}
    assert model_params.params_hash(seed_params) == model_params.params_hash(equivalent)
    with model_params.apply_overrides(equivalent):
        b = _run(ter, seed=11, n_particles=500, hours=3.0)
    with model_params.apply_overrides({}):
        c = _run(ter, seed=11, n_particles=500, hours=3.0)
    assert model_params.params_hash(equivalent) != model_params.params_hash({})
    assert np.array_equal(a["poc"], b["poc"])
    assert a["metrics"] == b["metrics"]
    assert not np.array_equal(a["poc"], c["poc"])


def test_wide_water_barrier_not_opened_by_bridge_or_ford():
    n = 96
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 2:n // 2 + 5] = True
    bridge = np.zeros((n, n), bool)
    bridge[n // 2, n // 2 + 2:n // 2 + 5] = True
    ford = np.zeros((n, n), bool)
    ford[n // 2 + 1, n // 2 + 2:n // 2 + 5] = True
    blocked = _flat_terrain(n=n, wide=wide, bridge=bridge, ford=ford)
    assert not blocked["passable"][wide].any()
    # все частицы идут строго на восток; широкая вода остаётся барьером
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res_b = _run(blocked, hours=3.0, n_particles=600, weights=east, heading=0.0, sigma=0.0)
    east_cols = np.arange(n // 2 + 5, n)
    assert float(res_b["poc"][:, east_cols].sum()) == pytest.approx(0.0, abs=1e-6)
    assert res_b["metrics"]["poc_mass"] == pytest.approx(1.0, abs=1e-4)


def test_bridge_and_ford_change_cost_only_on_water_cells():
    import movement
    n = 8
    cday = np.full((n, n), 1.5, np.float32)
    river = np.zeros((n, n), bool)
    river[:, 3] = True
    narrow = np.zeros((n, n), bool)
    narrow[5, 2] = True
    bridge = np.zeros((n, n), bool)
    bridge[2, 2:5] = True          # мост пересекает реку в col 3, суша в col 2/4
    bridge[5, 2] = True            # мост через узкий ручей
    ford = np.zeros((n, n), bool)
    ford[6, 3] = True
    cd, _ = terrain.cell_cover_coeffs(cday, None, river, ford, bridge, narrow)
    # на воде/ручье мост и брод снижают стоимость
    assert float(cd[2, 3]) == pytest.approx(movement.BRIDGE_C_DAY)
    assert float(cd[5, 2]) == pytest.approx(movement.BRIDGE_C_DAY)
    assert float(cd[6, 3]) == pytest.approx(movement.FORD_C_DAY)
    # на суше под мостом клетка не «открывается» и не меняет покров
    assert float(cd[2, 2]) == pytest.approx(1.5)
    assert float(cd[2, 4]) == pytest.approx(1.5)
    # обычная клетка с линией реки без моста/брода — штраф реки
    assert float(cd[0, 3]) == pytest.approx(movement.RIVER_C_DAY)


@pytest.mark.parametrize("deg,expect_passable", [(40.0, True), (50.0, False)])
def test_slope_barrier_40_vs_50_degrees(monkeypatch, deg, expect_passable):
    monkeypatch.setattr(simulate, "DIRECTION_TURN_SIGMA", 0.0)
    n = 96
    radius_km = 20.0
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    xc = ((np.arange(n, dtype=np.float64) + 0.5) * step - radius_m)[None, :]
    slope = np.tan(np.deg2rad(deg))
    z = (slope * xc * np.ones((n, 1))).astype(np.float32)
    ter = _flat_terrain(n=n, radius_km=radius_km, z=z)
    assert float(ter["slope_ratio"][0, 0]) == pytest.approx(slope, rel=1e-4)
    assert bool(ter["passable"][n // 2, n // 2]) is expect_passable
    assert ter["start_blocked"] is (not expect_passable)
    if expect_passable:
        assert ter["steep_cells"] == 0
    else:
        assert ter["steep_cells"] == n * n
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res = _run(ter, hours=2.0, radius_km=radius_km, n_particles=100, weights=east,
               heading=0.0, sigma=0.0, decision_h=0.0)
    if expect_passable:
        assert res["metrics"]["r90_km"] > 0.05
    else:
        assert res["metrics"]["r99_km"] == pytest.approx(0.0, abs=1e-6)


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
    blocked = _run(_flat_terrain(n=n, wide=wide), hours=2.0, n_particles=400, weights=east, heading=0.0, sigma=0.0)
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


def test_edge_mass_signal():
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
    # единый учёт массы: POC + застройка + стартовая застройка + вне сетки = 1
    total = (
        m["poc_mass"] + m["settlement_mass"]
        + m["start_settlement_mass"] + m["outside_grid_mass"]
    )
    assert total == pytest.approx(1.0, abs=1e-4)
    assert m["poc_mass"] == pytest.approx(float(res["poc_raw"].sum()), abs=1e-5)
    # после маски застройки карта не перенормируется
    assert m["poc_map_mass"] <= m["poc_mass"] + 1e-6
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
    ms = res_stay["metrics"]
    assert ms["settlement_mass"] == 0.0
    # стартовая застройка разрешена для выхода, но её клетки исключены из POC
    assert ms["start_settlement_mass"] == pytest.approx(1.0, abs=1e-4)
    assert float(res_stay["poc"].sum()) == pytest.approx(0.0, abs=1e-9)
    assert all(float(p.sum()) == pytest.approx(0.0, abs=1e-9) for p in res_stay["snapshot_pocs"])
    # из связной застройки вокруг старта частицы успевают выйти, POC остаётся вне застройки
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res_go = _run(ter, hours=0.5, radius_km=radius_km, n_particles=300, weights=east, heading=0.0)
    mg = res_go["metrics"]
    assert mg["settlement_mass"] == 0.0
    assert mg["start_settlement_mass"] < 0.2
    assert float(res_go["poc"][settle].sum()) == pytest.approx(0.0, abs=1e-9)
    assert float(res_go["poc"].sum()) > 0.5
    total = (
        mg["poc_mass"] + mg["settlement_mass"]
        + mg["start_settlement_mass"] + mg["outside_grid_mass"]
    )
    assert total == pytest.approx(1.0, abs=1e-4)
    assert mg["poc_mass"] == pytest.approx(float(res_go["poc_raw"].sum()), abs=1e-5)
    assert float(res_go["poc"].sum()) <= mg["poc_mass"] + 1e-6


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


def test_hiker_default_prior_and_decision_interval():
    ter = _flat_terrain()
    res = _run(ter, hours=1.0, n_particles=300)
    assert res["behavior_weights"] == pytest.approx([0.055, 0.377, 0.559, 0.003, 0.006, 0.0, 0.0])
    assert res["decision_interval_h"] == pytest.approx(3.0)
    # срезы и финал используют одни и те же бакеты массы
    for row in res["by_time"]:
        total = row["poc_mass"] + row["settlement_mass"] + row["start_settlement_mass"] + row["outside_grid_mass"]
        assert total == pytest.approx(1.0, abs=1e-4)
        assert "edge_mass" in row and "R_zero_share" in row and "mean_awake_h" in row
        assert row["behaviors"] and set(row["behaviors"]).issubset(simulate.BEHAVIOR_NAMES)
        assert sum(row["behaviors"].values()) == pytest.approx(1.0, abs=2e-3)
    m = res["metrics"]
    total = m["poc_mass"] + m["settlement_mass"] + m["start_settlement_mass"] + m["outside_grid_mass"]
    assert total == pytest.approx(1.0, abs=1e-4)


def test_contour_flat_moves_and_steep_slope_stays():
    n = 64
    flat = _flat_terrain(n=n, radius_km=20.0)
    ct = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    moved = _run(flat, hours=1.0, n_particles=300, weights=ct, heading=0.0, sigma=0.0)
    assert moved["metrics"]["r90_km"] > 0.5
    # крутой склон под 22.5° к курсу: все три передние клетки дают |Δвысота| > порога
    radius_m = 20.0 * 1000.0
    step = 2.0 * radius_m / n
    rows = np.arange(n, dtype=np.float32)[:, None]
    cols = np.arange(n, dtype=np.float32)[None, :]
    xc = (cols + 0.5) * step - radius_m
    yc = radius_m - (rows + 0.5) * step
    ang = np.deg2rad(22.5)
    z = ((40.0 / step) * (np.cos(ang) * xc + np.sin(ang) * yc)).astype(np.float32)
    steep = _flat_terrain(n=n, radius_km=20.0, z=z)
    stayed = _run(steep, hours=1.0, n_particles=300, weights=ct, heading=0.0, sigma=0.0)
    assert stayed["metrics"]["r99_km"] == pytest.approx(0.0, abs=1e-6)


def test_backtrack_without_history_stays():
    ter = _flat_terrain(n=64, radius_km=20.0)
    bt = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    res = _run(ter, hours=1.0, n_particles=300, weights=bt, heading=0.0, sigma=0.0)
    assert res["metrics"]["r99_km"] == pytest.approx(0.0, abs=1e-6)


def test_mass_buckets_with_snapshots_and_settlement():
    n = 96
    settle = np.zeros((n, n), bool)
    settle[:, n // 2 + 8:] = True
    ter = _flat_terrain(n=n, radius_km=20.0, settlement=settle)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res = _run(ter, hours=3.0, n_particles=300, weights=east, heading=0.0, snapshots=[1.0, 2.0, 3.0])
    for row in res["by_time"]:
        total = row["poc_mass"] + row["settlement_mass"] + row["start_settlement_mass"] + row["outside_grid_mass"]
        assert total == pytest.approx(1.0, abs=1e-4)
        assert 0.0 <= row["mean_R"] <= 1.0 and 0.0 <= row["mean_G"] <= 1.0
    assert all(float(p[settle].sum()) == pytest.approx(0.0, abs=1e-9) for p in res["snapshot_pocs"])


def test_default_dt_h_used_when_dt_none():
    ter = _flat_terrain()
    res = _run(ter, hours=1.0, n_particles=200, dt_h=None)
    assert res["dt_h"] == pytest.approx(simulate.DEFAULT_DT_H)
    assert res["steps"] == 12
    # ??? ?????????????? ? ??????????? ?????????, ?? ???????? ??????????? ??????.
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"simulate.default_dt_h": 1.0 / 60.0})
    with pytest.raises(ValueError, match="dt_h"):
        simulate.simulate_poc(
            ter, lat0=61.67, lon0=50.82, radius_km=20.0, horizon_h=1.0,
            profile=profile.Profile(), weather=weather.neutral_series(1.0),
            n_particles=50, dt_h=0.0,
        )


def test_decision_interval_resamples_behavior(monkeypatch):
    ter = _flat_terrain(n=64, radius_km=20.0)
    mix = [0.2, 0.2, 0.4, 0.1, 0.05, 0.05, 0.0]
    no_resample = _run(ter, hours=4.0, n_particles=400, weights=mix, decision_h=0.0)
    far_resample = _run(ter, hours=4.0, n_particles=400, weights=mix, decision_h=100.0)
    assert np.array_equal(no_resample["poc"], far_resample["poc"])
    every_hour = _run(ter, hours=4.0, n_particles=400, weights=mix, decision_h=1.0)
    assert not np.array_equal(no_resample["poc"], every_hour["poc"])
    assert every_hour["decision_interval_h"] == pytest.approx(1.0)
    assert set(every_hour["metrics"]["behaviors"]).issubset(simulate.BEHAVIOR_NAMES)

    # после перевыбора доли поведения соответствуют PMF, а не стартовому срезу
    calls = {"n": 0}

    def fake_sample(rng, n, weights):
        calls["n"] += 1
        first = simulate.DIRECTION if calls["n"] == 1 else simulate.STAY
        return np.full(n, first, dtype=np.int8)

    monkeypatch.setattr(simulate, "_sample_behaviors", fake_sample)
    switched = _run(ter, hours=3.0, n_particles=300, weights=[1, 0, 0, 0, 0, 0, 0],
                    heading=0.0, decision_h=1.0)
    assert calls["n"] >= 2
    assert switched["metrics"]["behaviors"] == {"stay": 1.0}


def test_backtrack_follows_own_trail(monkeypatch):
    ter = _flat_terrain(n=64, radius_km=20.0)
    calls = {"n": 0}

    def fake_sample(rng, n, weights):
        calls["n"] += 1
        first = simulate.DIRECTION if calls["n"] == 1 else simulate.BACKTRACK
        return np.full(n, first, dtype=np.int8)

    monkeypatch.setattr(simulate, "_sample_behaviors", fake_sample)
    res = _run(ter, hours=3.0, n_particles=200, weights=[0, 0.5, 0, 0, 0, 0.5, 0],
               heading=0.0, sigma=0.0, decision_h=0.5)
    assert calls["n"] >= 2
    # 0.5 ч шли на восток, затем возвращались по своему следу, а не к центру
    assert res["metrics"]["r99_km"] < 0.25
    assert res["metrics"]["behaviors"] == {"backtrack": 1.0}


def test_blocked_particle_resamples_instead_of_random_turn(monkeypatch):
    n = 96
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 2:n // 2 + 5] = True
    ter = _flat_terrain(n=n, radius_km=20.0, wide=wide)
    calls = {"n": 0}

    def fake_sample(rng, n_particles, weights):
        calls["n"] += 1
        first = simulate.DIRECTION if calls["n"] == 1 else simulate.STAY
        return np.full(n_particles, first, dtype=np.int8)

    monkeypatch.setattr(simulate, "_sample_behaviors", fake_sample)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res = _run(ter, hours=3.0, n_particles=200, weights=east, heading=0.0,
               sigma=0.0, decision_h=0.0)
    assert calls["n"] >= 2
    # после столкновения с барьером частицы остановились у воды, а не развернулись назад
    assert res["metrics"]["behaviors"] == {"stay": 1.0}
    assert 0.5 < res["metrics"]["r50_km"] <= res["metrics"]["r99_km"] < 3.0
    assert float(res["poc"][:, n // 2 + 5:].sum()) == pytest.approx(0.0, abs=1e-6)
    assert res["metrics"]["poc_mass"] == pytest.approx(1.0, abs=1e-4)


def test_hypotheses_mixture_pmf_and_mass():
    ter = _flat_terrain(n=64, radius_km=20.0)
    hyps = [
        {"name": "на восток", "weight": 1.0, "behavior_weights": [0, 0, 1, 0, 0, 0, 0]},
        {"name": "стоять", "weight": 3.0, "behavior_weights": [0, 0, 0, 1, 0, 0, 0]},
    ]
    res = simulate.simulate_poc(
        ter, lat0=61.67, lon0=50.82, radius_km=20.0, horizon_h=2.0,
        profile=profile.Profile(), weather=weather.neutral_series(2.0),
        n_particles=400, seed=7, hypotheses=hyps, initial_heading=0.0,
        sigma_cells=0.0, decision_interval_h=0.0,
    )
    # частицы делятся между гипотезами пропорционально весам (метод наибольших остатков)
    assert [h["n_particles"] for h in res["hypotheses"]] == [100, 300]
    assert [h["weight"] for h in res["hypotheses"]] == [0.25, 0.75]
    assert res["hypotheses"][0]["name"] == "на восток"
    assert res["hypotheses"][0]["behavior_weights"] == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    # общая смесь PMF — взвешенная сумма гипотез
    assert res["behavior_weights"] == pytest.approx([0.0, 0.0, 0.25, 0.75, 0.0, 0.0, 0.0])
    m = res["metrics"]
    assert m["behaviors"]["direction"] == pytest.approx(0.25, abs=2e-3)
    assert m["behaviors"]["stay"] == pytest.approx(0.75, abs=2e-3)
    assert m["poc_mass"] + m["settlement_mass"] + m["start_settlement_mass"] + m["outside_grid_mass"] == pytest.approx(1.0, abs=1e-4)
    # смесь POC: часть «на восток» ушла от центра, «стоять» осталась в стартовой клетке
    assert m["r50_km"] == pytest.approx(0.0, abs=0.2)
    assert m["r90_km"] > 0.5
    assert res["poc"].shape == (64, 64) and float(res["poc"].sum()) == pytest.approx(1.0, abs=1e-4)


def test_hypotheses_validation_and_conflict():
    ter = _flat_terrain(n=64, radius_km=20.0)
    common = dict(
        lat0=61.67, lon0=50.82, radius_km=20.0, horizon_h=1.0,
        profile=profile.Profile(), weather=weather.neutral_series(1.0),
        n_particles=50, seed=1,
    )
    with pytest.raises(ValueError):
        simulate.simulate_poc(ter, hypotheses=[], **common)
    with pytest.raises(ValueError):
        simulate.simulate_poc(ter, hypotheses=[{"name": "x", "weight": 1, "behavior_weights": [1, 1]}], **common)
    with pytest.raises(ValueError):
        simulate.simulate_poc(
            ter, hypotheses=[{"name": "x", "weight": 1, "behavior_weights": [1, 0, 0, 0, 0, 0, 0]}],
            behavior_weights=[1, 0, 0, 0, 0, 0, 0], **common,
        )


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


def test_substeps_converge_when_dt_halved(monkeypatch):
    """Сходимость dt → dt/2 при нулевом шуме поведения и без перевыборов."""
    monkeypatch.setattr(simulate, "DIRECTION_TURN_SIGMA", 0.0)
    ter = _flat_terrain(n=96, radius_km=20.0)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    kw = dict(hours=3.0, radius_km=20.0, n_particles=400, weights=east,
              heading=0.0, sigma=0.0, decision_h=0.0)
    coarse = _run(ter, dt_h=1.0 / 12.0, **kw)
    fine = _run(ter, dt_h=1.0 / 24.0, **kw)
    assert coarse["steps"] == 36 and fine["steps"] == 72
    for key in ("r50_km", "r90_km", "r99_km", "mean_r_km"):
        assert coarse["metrics"][key] == pytest.approx(fine["metrics"][key], abs=0.02)
    assert np.max(np.abs(coarse["poc"] - fine["poc"])) < 0.05


def test_large_dt_does_not_jump_one_cell_water_barrier(monkeypatch):
    """Подшаги <= 0.5 клетки не дают перепрыгнуть клетчатую полосу воды."""
    monkeypatch.setattr(simulate, "DIRECTION_TURN_SIGMA", 0.0)
    n = 96
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 1] = True
    ter = _flat_terrain(n=n, radius_km=20.0, wide=wide)
    east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    res = _run(ter, hours=2.0, radius_km=20.0, n_particles=200, weights=east,
               heading=0.0, sigma=0.0, decision_h=0.0, dt_h=1.0)
    # стартовая колонка n//2, полоса воды n//2+1: восточнее неё массы нет
    assert float(res["poc"][:, n // 2 + 2:].sum()) == pytest.approx(0.0, abs=1e-9)
    assert res["metrics"]["poc_mass"] == pytest.approx(1.0, abs=1e-4)


def test_blocked_particle_uses_remainder_of_step(monkeypatch):
    """После блокировки остаток шага не теряется: частица уходит вдоль барьера."""
    monkeypatch.setattr(simulate, "DIRECTION_TURN_SIGMA", 0.0)
    monkeypatch.setattr(simulate, "VIEW_SIGMA", 0.0)
    n = 96
    radius_km = 20.0
    radius_m = radius_km * 1000.0
    step = 2.0 * radius_m / n
    z = -(np.arange(n, dtype=np.float32)[:, None] * (0.02 * step) * np.ones((1, n), np.float32))
    wide = np.zeros((n, n), bool)
    wide[:, n // 2 + 1] = True
    ter = _flat_terrain(n=n, radius_km=radius_km, z=z, wide=wide)
    calls = {"n": 0}

    def run_case(second):
        calls["n"] = 0

        def fake_sample(rng, n_particles, weights):
            calls["n"] += 1
            b = simulate.DIRECTION if calls["n"] == 1 else second
            return np.full(n_particles, b, dtype=np.int8)

        monkeypatch.setattr(simulate, "_sample_behaviors", fake_sample)
        east = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        out = _run(ter, hours=1.0, radius_km=radius_km, n_particles=100, weights=east,
                   heading=0.0, sigma=0.0, decision_h=0.0, dt_h=1.0)
        return out, calls["n"]

    stopped, stop_calls = run_case(simulate.STAY)
    continued, go_calls = run_case(simulate.VIEW)
    assert stop_calls >= 2 and go_calls >= 2
    # если бы шаг обрывался, частица осталась бы на ~0.5 клетки (0.2 км) от старта;
    # после блокировки остаток шага даёт заметное движение вдоль барьера
    assert stopped["metrics"]["r90_km"] < 0.3
    assert continued["metrics"]["r90_km"] > stopped["metrics"]["r90_km"] + 0.3
    assert float(continued["poc"][:, n // 2 + 1:].sum()) == pytest.approx(0.0, abs=1e-9)
