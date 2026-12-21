"""Проверки ядра расчёта дальности ухода (без сети)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import movement
import reach

TZ3 = timezone(timedelta(hours=3))


def _run(
    z,
    c_day,
    c_night=None,
    road_dir=None,
    river=None,
    ford=None,
    bridge=None,
    *,
    lat=61.67,
    lon=50.82,
    radius_km=40.0,
    horizon=8.0,
    mode="day_only",
    tempo=1.0,
    budgets=movement.SCHEDULE_BUDGETS_H,
    start_dt=None,
    passable=None,
    water_wide=None,
    water_narrow=None,
    profile_step=1.0,
    calibration_min_kmh=movement.CALIBRATION_MIN_KMH,
):
    return reach.compute_reach(
        z, c_day, c_night, road_dir, river, ford, bridge,
        lat0=lat, lon0=lon, radius_km=radius_km, horizon_h=horizon,
        mode=mode, tempo=tempo, budgets=budgets, start_datetime=start_dt,
        passable=passable, water_wide=water_wide, water_narrow=water_narrow,
        profile_step_h=profile_step, calibration_min_kmh=calibration_min_kmh,
    )


def _flat(n, c=1.0, z=0.0):
    return np.full((n, n), z, np.float32), np.full((n, n), c, np.float32)


# --------------------------------------------------------------------------
# Базовая метрика, направления, профиль по времени
# --------------------------------------------------------------------------
def test_flat_16_neighbor_metric_and_metrics():
    n = 128
    z, c = _flat(n, 1.0)
    res = _run(z, c, radius_km=40.0, horizon=8.0, budgets=movement.SCHEDULE_BUDGETS_H)
    m = res["metrics"]
    expected = 6.0 * math.exp(-3.5 * 0.05) * 8.0  # ≈40.34 км
    assert m["R_max_km"] == pytest.approx(expected, rel=0.03)
    assert m["R_max_km"] <= expected + 0.05
    assert m["L_max_km"] >= m["R_max_km"] - 1e-6
    assert m["L_max_km"] <= expected * 1.03
    assert m["area_km2"] > 0
    assert m["R_eff_km"] == pytest.approx(math.sqrt(m["area_km2"] / math.pi), rel=1e-3)
    assert len(m["R_by_direction"]["8"]) == 8
    assert len(m["R_by_direction"]["16"]) == 16
    r8 = [d["r_km"] for d in m["R_by_direction"]["8"]]
    assert min(r8) / max(r8) > 0.94
    rt = m["R_by_time"]
    assert rt[-1]["t_h"] == pytest.approx(8.0)
    assert rt[-1]["r_max_km"] == pytest.approx(m["R_max_km"], abs=0.01)
    rs = [p["r_max_km"] for p in rt]
    areas = [p["area_km2"] for p in rt]
    assert all(b >= a - 1e-9 for a, b in zip(rs, rs[1:]))
    assert all(b >= a - 1e-9 for a, b in zip(areas, areas[1:]))
    assert m["path"][0] == [pytest.approx(61.67), pytest.approx(50.82)]
    assert len(m["path"]) > 2
    assert res["flags"]["below_calibration_cells"] == 0
    assert res["flags"]["steep_slope_cells"] == 0


def test_r_by_time_any_t_from_single_run():
    """При бюджете 8 ч после 8 ч календарного времени рост прекращается до новых суток."""
    n = 128
    z, c = _flat(n, 1.0)
    res = _run(z, c, radius_km=40.0, horizon=12.0, budgets=(8.0, 5.0), profile_step=1.0)
    by_t = {p["t_h"]: p for p in res["metrics"]["R_by_time"]}
    assert by_t[8.0]["r_max_km"] == pytest.approx(by_t[9.0]["r_max_km"], abs=1e-6)
    assert by_t[8.0]["r_max_km"] == pytest.approx(by_t[12.0]["r_max_km"], abs=1e-6)
    assert by_t[12.0]["area_km2"] == pytest.approx(by_t[8.0]["area_km2"], abs=1e-6)


def test_tobler_speed_function_matches_formula():
    s = np.array([0.0, 0.2, -0.2], dtype=np.float32)
    speed = movement.tobler_speed_kmh(s)
    assert speed.dtype == np.float32
    assert np.allclose(speed, 6.0 * np.exp(-3.5 * np.abs(s.astype(np.float64) + 0.05)))
    assert movement.tobler_speed_kmh(0.0) == pytest.approx(6.0 * math.exp(-0.175))


def test_tempo_scales_distance():
    n = 96
    z, c = _flat(n, 1.0)
    base = _run(z, c, radius_km=40.0, horizon=4.0)
    fast = _run(z, c, radius_km=40.0, horizon=4.0, tempo=1.2)
    slow = _run(z, c, radius_km=40.0, horizon=4.0, tempo=0.8)
    assert fast["metrics"]["R_max_km"] > base["metrics"]["R_max_km"] * 1.12
    assert slow["metrics"]["R_max_km"] < base["metrics"]["R_max_km"] * 0.9


# --------------------------------------------------------------------------
# Уклон, покров, дороги
# --------------------------------------------------------------------------
def test_slope_directional_asymmetry():
    n = 96
    z, _ = _flat(n, 1.0)
    step = 2.0 * 25000.0 / n
    # высота растёт к востоку (вверх по склону), к западу — спуск
    z = (np.arange(n, dtype=np.float32)[None, :] * (0.024 * step)).repeat(n, axis=0)
    c = np.ones((n, n), np.float32)
    res = _run(z, c, radius_km=25.0, horizon=4.0)
    dirs = {d["dir"]: d["r_km"] for d in res["metrics"]["R_by_direction"]["8"]}
    assert dirs["З"] > dirs["В"] * 1.1
    assert res["flags"]["steep_slope_cells"] == 0


def test_cover_slows_forest_vs_pavement():
    n = 96
    z, _ = _flat(n, 1.0)
    pave = _run(z, np.full((n, n), 1.0, np.float32), radius_km=40.0, horizon=4.0)
    forest = _run(z, np.full((n, n), movement.COVER_TABLE[10]["c"], np.float32), radius_km=40.0, horizon=4.0)
    assert forest["metrics"]["R_max_km"] == pytest.approx(pave["metrics"]["R_max_km"] / 2.0, rel=0.04)
    assert forest["metrics"]["area_km2"] == pytest.approx(pave["metrics"]["area_km2"] / 4.0, rel=0.1)


def test_road_only_on_aligned_edges():
    n = 128
    z, _ = _flat(n, 1.0)
    c = np.full((n, n), 2.0, np.float32)  # лес
    no_road = _run(z, c, radius_km=30.0, horizon=4.0)
    road = np.full((n, n), 255, np.uint8)
    road[n // 2, :] = 0  # горизонтальная дорога-тропа через центр
    with_road = _run(z, c, road_dir=road, radius_km=30.0, horizon=4.0)
    d = {x["dir"]: x["r_km"] for x in with_road["metrics"]["R_by_direction"]["8"]}
    assert d["В"] > 1.7 * d["С"]
    assert d["З"] > 1.7 * d["Ю"]
    assert with_road["metrics"]["R_max_km"] > no_road["metrics"]["R_max_km"] * 1.6


def test_water_passable_bridge_and_ford_cheaper():
    n = 32
    z, c = _flat(n, 1.0)
    si = sj = n // 2
    cols = [sj + 1, sj + 2, sj + 3, sj + 4]
    c[:, cols] = 6.0  # вода (класс 80)
    water = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,))
    base_cols = np.flatnonzero(water["reach_at_T"][si])
    assert base_cols.max() == sj + 1  # входит в воду, но дальше не успевает

    ford = np.zeros((n, n), bool)
    ford[si, cols] = True
    res_ford = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), ford=ford)
    max_ford = np.flatnonzero(res_ford["reach_at_T"][si]).max()

    bridge = np.zeros((n, n), bool)
    bridge[si, cols] = True
    res_bridge = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), bridge=bridge)
    max_bridge = np.flatnonzero(res_bridge["reach_at_T"][si]).max()
    assert sj + 1 < max_ford < max_bridge
    assert max_bridge > sj + 4
    assert res_bridge["metrics"]["area_km2"] > res_ford["metrics"]["area_km2"] > water["metrics"]["area_km2"]


def test_wide_water_barrier_bridge_and_narrow():
    n = 32
    z, c = _flat(n, 1.0)
    si = sj = n // 2
    wide = np.zeros((n, n), bool)
    wide[:, sj + 1:sj + 3] = True  # полоса широкой воды через всю сетку

    res_open = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,))
    blocked = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), water_wide=wide)
    assert np.flatnonzero(blocked["reach_at_T"][si]).max() == sj
    assert blocked["metrics"]["area_km2"] < res_open["metrics"]["area_km2"]

    # Мост открывает проход через широкую воду.
    bridge = np.zeros((n, n), bool)
    bridge[si, sj + 1:sj + 3] = True
    with_bridge = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), water_wide=wide, bridge=bridge)
    assert np.flatnonzero(with_bridge["reach_at_T"][si]).max() > sj + 3

    # Брод тоже открывает клетку, но дороже воды.
    ford = np.zeros((n, n), bool)
    ford[si, sj + 1:sj + 3] = True
    with_ford = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), water_wide=wide, ford=ford)
    assert np.flatnonzero(with_ford["reach_at_T"][si]).max() > sj + 1
    assert with_ford["metrics"]["area_km2"] <= with_bridge["metrics"]["area_km2"]

    # Стартовая клетка всегда проходима, даже если это широкая вода.
    wide_start = wide.copy()
    wide_start[si, sj] = True
    res_start = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), water_wide=wide_start)
    assert res_start["reach_at_T"][si, sj]

    # Узкая вода не блокирует, а замедляет (C >= 6).
    narrow = np.zeros((n, n), bool)
    narrow[:, sj + 1] = True
    with_narrow = _run(z, c, radius_km=20.0, horizon=2.0, budgets=(2.0,), water_narrow=narrow)
    east_open = res_open["metrics"]["R_by_direction"]["8"][2]["r_km"]
    east_narrow = with_narrow["metrics"]["R_by_direction"]["8"][2]["r_km"]
    assert east_narrow < east_open
    assert np.flatnonzero(with_narrow["reach_at_T"][si]).max() > sj + 1


def test_river_and_unknown_cover_table():
    n = 48
    z, c = _flat(n, 1.0)
    c[:, n // 2 + 1] = 6.0
    river = np.zeros((n, n), bool)
    river[:, n // 2 + 1] = True
    no_river = _run(z, np.ones((n, n), np.float32), radius_km=20.0, horizon=2.0)
    # линия реки в клетке без класса воды делает пересечение дороже (C >= 3.5)
    res = _run(z, np.ones((n, n), np.float32), radius_km=20.0, horizon=2.0, river=river)
    assert res["metrics"]["area_km2"] < no_river["metrics"]["area_km2"]
    east = lambda r: r["metrics"]["R_by_direction"]["8"][2]["r_km"]
    assert east(res) < east(no_river)

    rows = {r["class_id"]: r for r in movement.table_summary()}
    assert rows[30]["c_day"] == pytest.approx(1.03)
    assert rows[60]["c_day"] == pytest.approx(1.24)
    assert rows[90]["c_day"] == pytest.approx(1.79)
    assert all(r["c_night"] > r["c_day"] for r in rows.values())
    assert rows[None]["status_day"] == "expert"


def test_cover_costs_weighted_and_unknown():
    n = 4
    frac = np.zeros((2, n, n), np.float32)
    frac[0, 0, 0] = 0.5  # лес (10), C=2
    frac[1, 0, 0] = 0.5  # застройка (50), C=1
    frac[0, 1, 1] = 1.0  # только известный лес
    c, known, expert = movement.cover_costs(frac, np.array([10, 50]))
    assert c[0, 0] == pytest.approx(1.5)
    assert known[0, 0] and known[1, 1]
    assert c[1, 1] == pytest.approx(2.0)
    assert not known[2, 2]
    assert c[2, 2] == pytest.approx(movement.UNKNOWN_COVER_C_DAY)
    assert expert[0, 0] == pytest.approx(0.5)
    cn, _, _ = movement.cover_costs(frac, np.array([10, 50]), night=True)
    assert cn[0, 0] == pytest.approx((6.67 + 1.67) / 2.0, rel=1e-3)
    assert cn[2, 2] == pytest.approx(movement.UNKNOWN_COVER_C_NIGHT)


# --------------------------------------------------------------------------
# Диагональ и барьеры (правило проходимости)
# --------------------------------------------------------------------------
def test_knight_edge_and_intermediate_blocking():
    """Ход конём существует, но запрещён, если пересекаемая клетка непроходима."""
    n = 5
    z, c = _flat(n, 1.0)
    start = 2 * n + 2
    target = 1 * n + 4
    mask = np.zeros((n, n), bool)
    mask[2, 2] = mask[1, 4] = True
    d = reach.DIRS.index((-1, 2))
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    assert edges[d]["nbr"][start] == -1
    mask[2, 3] = mask[1, 3] = True
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    assert edges[d]["nbr"][start] == target
    mask[1, 3] = False
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    assert edges[d]["nbr"][start] == -1


def test_road_discount_not_applied_to_knight_edges():
    """Скидка дороги только на 8 обычных направлениях, не на ходах конём."""
    n = 5
    z, c = _flat(n, 2.0)  # лес C=2
    start = 2 * n + 2
    d_k = reach.DIRS.index((-1, 2))
    target_knight = 1 * n + 4
    d_e = reach.DIRS.index((0, 1))
    target_east = 2 * n + 3
    kwargs = dict(radius_m=1000.0, tempo=1.0, mode="day_only", calibration_min_kmh=0.8)
    base = reach.build_edges(z, c, None, None, **kwargs)

    road_knight = np.full((n, n), 255, np.uint8)
    ori_k = reach.DIR_ORIENT[d_k]
    road_knight[2, 2] = ori_k
    road_knight[1, 4] = ori_k
    with_knight_road = reach.build_edges(z, c, None, road_knight, **kwargs)
    assert base[d_k]["nbr"][start] == target_knight
    assert with_knight_road[d_k]["day"][start] == pytest.approx(base[d_k]["day"][start])

    road_east = np.full((n, n), 255, np.uint8)
    ori_e = reach.DIR_ORIENT[d_e]
    road_east[2, 2] = ori_e
    road_east[2, 3] = ori_e
    with_road = reach.build_edges(z, c, None, road_east, **kwargs)
    assert with_road[d_e]["nbr"][start] == target_east
    assert with_road[d_e]["day"][start] == pytest.approx(base[d_e]["day"][start] * 0.5, rel=1e-4)


def test_flat_area_closer_to_circle_with_16_neighbors():
    """16 направлений уменьшают октильное занижение площади (было ~90%, стало >95%)."""
    n = 256
    z, c = _flat(n, 1.0)
    res = _run(z, c, radius_km=40.0, horizon=8.0, budgets=(8.0,))
    r = 6.0 * math.exp(-3.5 * 0.05) * 8.0
    ratio = res["metrics"]["area_km2"] / (math.pi * r * r)
    assert ratio > 0.95
    assert ratio < 1.03


def test_diagonal_forbidden_if_orthogonal_blocked():
    n = 5
    z, c = _flat(n, 1.0)
    mask = np.zeros((n, n), bool)
    mask[2, 2] = True  # старт
    mask[1, 1] = True  # цель по диагонали
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    d_nw = reach.DIRS.index((-1, -1))
    start = 2 * n + 2
    target = 1 * n + 1
    assert edges[d_nw]["nbr"][start] == -1  # обе ортогональные закрыты
    mask[1, 2] = True  # одна открыта — диагональ всё ещё запрещена
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    assert edges[d_nw]["nbr"][start] == -1
    mask[2, 1] = True
    edges = reach.build_edges(
        z, c, None, None, radius_m=1000.0, tempo=1.0, mode="day_only",
        calibration_min_kmh=0.8, passable=mask,
    )
    assert edges[d_nw]["nbr"][start] == target
    res = _run(z, c, radius_km=1.0, horizon=10.0, budgets=None, passable=mask)
    assert res["reach_at_T"][1, 1]


# --------------------------------------------------------------------------
# Световой день, ночь, расписание
# --------------------------------------------------------------------------
def test_solar_daylight_komi_seasons_and_polar():
    summer = reach.daylight_intervals(61.67, 50.82, datetime(2026, 6, 21, tzinfo=TZ3), 24.0)
    winter = reach.daylight_intervals(61.67, 50.82, datetime(2026, 12, 21, tzinfo=TZ3), 24.0)
    ls = sum(b - a for a, b in summer)
    lw = sum(b - a for a, b in winter)
    assert 19.0 < ls < 20.5
    assert 4.5 < lw < 6.0
    assert reach.daylight_intervals(61.67, 50.82, None, 24.0) is None
    polar = reach.daylight_intervals(78.0, 15.0, datetime(2026, 6, 21, tzinfo=timezone.utc), 24.0)
    assert polar == [(0.0, 24.0)]
    # ночь с 22:00: рассвет наступает только через ~10.9 ч
    night = reach.daylight_intervals(61.67, 50.82, datetime(2026, 12, 21, 22, tzinfo=TZ3), 24.0)
    assert night[0][0] == pytest.approx(10.9, abs=0.3)


def test_daylight_only_waits_for_dawn():
    n = 64
    z, c = _flat(n, 1.0)
    c_night = np.full((n, n), 3.0, np.float32)
    dt_night = datetime(2026, 12, 21, 22, 0, tzinfo=TZ3)
    day_only = _run(z, c, c_night, radius_km=20.0, horizon=2.0, mode="day_only", budgets=None, start_dt=dt_night)
    assert day_only["metrics"]["reachable_cells"] == 1
    assert day_only["metrics"]["R_max_km"] == 0.0
    assert day_only["allowed_intervals_h"] == []
    around = _run(z, c, c_night, radius_km=20.0, horizon=2.0, mode="round_the_clock", budgets=None, start_dt=dt_night)
    r = around["metrics"]["R_max_km"]
    assert 2.4 < r < 4.5  # ночью скорость делится на C_night=3


def test_daylight_movement_matches_daylight_hours():
    n = 128
    z, c = _flat(n, 1.0)
    dt = datetime(2026, 6, 21, 12, 0, tzinfo=TZ3)
    res = _run(z, c, radius_km=110.0, horizon=12.0, mode="day_only", budgets=None, start_dt=dt)
    day_iv = reach.daylight_intervals(61.67, 50.82, dt, 12.0)
    active = sum(b - a for a, b in day_iv)
    expected = 6.0 * math.exp(-3.5 * 0.05) * active
    assert res["metrics"]["R_max_km"] == pytest.approx(expected, rel=0.03)
    got_iv = res["allowed_intervals_h"]
    want_iv = [[round(a, 4), round(b, 4)] for a, b in day_iv]
    assert len(got_iv) == len(want_iv)
    for g, w in zip(got_iv, want_iv):
        assert g == pytest.approx(w, abs=1e-4)
    # круглосуточно за те же 12 ч проходит весь квадрат R=110 км (ограничение области)
    around = _run(z, c, c, radius_km=110.0, horizon=12.0, mode="round_the_clock", budgets=None, start_dt=dt)
    assert around["metrics"]["R_max_km"] > res["metrics"]["R_max_km"] + 10.0


def test_allowed_intervals_day_budget_split_by_night():
    day = [(0.0, 4.0), (8.0, 12.0)]
    assert reach.build_allowed_intervals(12.0, "day_only", (5.0,), day) == [(0.0, 4.0), (8.0, 9.0)]
    assert reach.build_allowed_intervals(12.0, "day_only", None, day) == [(0.0, 4.0), (8.0, 12.0)]
    assert reach.build_allowed_intervals(12.0, "round_the_clock", (5.0,), day) == [(0.0, 5.0)]
    assert reach.build_allowed_intervals(30.0, "round_the_clock", (8.0, 5.0), day) == [(0.0, 8.0), (24.0, 29.0)]
    # без даты/времени и без бюджета день считается непрерывным
    assert reach.build_allowed_intervals(5.0, "day_only", None, None) == [(0.0, 5.0)]
    # бюджет первого блока не переносится на следующие сутки
    iv = reach.build_allowed_intervals(30.0, "day_only", (3.0,), None)
    assert iv == [(0.0, 3.0), (24.0, 27.0)]


def test_fatigue_schedule_and_sensitivity_none():
    n = 64
    z, c = _flat(n, 1.0)
    speed = 6.0 * math.exp(-3.5 * 0.05)
    bud = _run(z, c, radius_km=60.0, horizon=12.0, budgets=(1.0, 2.0), profile_step=1.0)
    assert 0 < bud["metrics"]["R_max_km"] < 5.2
    by_t = {p["t_h"]: p["r_max_km"] for p in bud["metrics"]["R_by_time"]}
    assert by_t[3.0] == pytest.approx(by_t[12.0], abs=1e-6)  # ждёт новые сутки
    later = _run(z, c, radius_km=60.0, horizon=30.0, budgets=(1.0, 2.0), profile_step=1.0)
    assert later["metrics"]["R_max_km"] > bud["metrics"]["R_max_km"] * 2.5
    assert later["metrics"]["R_max_km"] < speed * 3.0 * 1.03
    none = _run(z, c, radius_km=60.0, horizon=4.0, budgets=None)
    assert none["metrics"]["R_max_km"] == pytest.approx(speed * 4.0, rel=0.07)


def test_speed_below_calibration_flagged_not_blocked():
    n = 48
    z, c = _flat(n, 1.0)
    c[:] = 10.0  # медленно: 5.04/10 = 0.504 км/ч < 0.8
    res = _run(z, c, radius_km=10.0, horizon=2.0, budgets=(2.0,))
    assert res["metrics"]["reachable_cells"] > 1  # движение не запрещено
    assert res["flags"]["below_calibration_cells"] > 0
    assert res["flags"]["far_point_below_calibration"] is True
    high = _run(z, np.ones((n, n), np.float32), radius_km=10.0, horizon=2.0, calibration_min_kmh=10.0)
    assert high["flags"]["below_calibration_cells"] > 0


def test_date_parsing_and_edge_reached():
    a = reach.parse_start_datetime("2026-12-18T14:30", 3.0)
    assert a.utcoffset() == timedelta(hours=3)
    b = reach.parse_start_datetime("2026-12-18T14:30:00Z", 3.0)
    assert b.utcoffset() == timedelta(0)
    assert reach.parse_start_datetime(None, 3.0) is None
    with pytest.raises(ValueError):
        reach.parse_start_datetime("не дата", 3.0)
    n = 64
    z, c = _flat(n, 1.0)
    small = _run(z, c, radius_km=5.0, horizon=2.0)
    assert reach.edge_reached(small["reach_at_T"])
    big = _run(z, c, radius_km=20.0, horizon=2.0)
    assert not reach.edge_reached(big["reach_at_T"])


def test_api_reach_autoexpand_and_contract(monkeypatch, tmp_path):
    """Сквозной контракт /api/reach с подменёнными слоями (без сети)."""
    import app
    from fastapi.testclient import TestClient

    for sub in ("grids", "overlays", "landcover", "osm", "dem"):
        (tmp_path / sub).mkdir()
    monkeypatch.setattr(app.config, "CACHE_DIR", tmp_path)
    grid_calls = []

    async def fake_grid(lat, lon, radius_km, n):
        grid_calls.append((radius_km, n))
        frac = np.zeros((1, n, n), np.float16)
        frac[0] = 1.0
        return {
            "key": "test", "step_m": 2.0 * radius_km * 1000.0 / n,
            "bbox": app.grid.bbox_from_center(lat, lon, radius_km),
            "fractions": frac,
            "class_ids": np.array([50], np.uint16),
            "classes": np.full((n, n), 10, dtype=np.uint8),
            "elevation": np.zeros((n, n), np.float32), "seconds": 0.0,
            "layers": {
                "landcover": {"status": "ok", "seconds": 0.0},
                "dem": {"status": "ok", "seconds": 0.0},
            },
        }

    async def fake_osm(bbox):
        return [], 1, 0, 0, False

    async def fake_surface(lat, lon, radius_km, n):
        bbox = app.grid.bbox_from_center(lat, lon, radius_km)
        return {
            "key": "surface-test",
            "radius_km": radius_km,
            "extent": [[bbox[0], bbox[1]], [bbox[2], bbox[3]]],
            "overlay_url": "/api/overlay/surface-test.png",
            "overlay": {"px": 512, "source": "cache", "seconds": 0.0},
            "seconds": 0.0,
        }

    monkeypatch.setattr(app, "_reach_grid", fake_grid)
    monkeypatch.setattr(app, "_osm_raw_elements", fake_osm)
    monkeypatch.setattr(app, "_ensure_landcover_overlay", fake_surface)

    with TestClient(app.app) as client:
        r = client.post("/api/reach", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 1.0, "radius_km": 1.0, "n": 64,
        })
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["status"] == "ok"
        assert d["expanded"] is True
        assert d["params"]["radius_km"] == pytest.approx(8.0)
        assert [run["radius_km"] for run in d["runs"]] == [1.0, 2.0, 4.0, 8.0]
        assert d["runs"][-1]["edge_reached"] is False
        assert d["metrics"]["R_max_km"] == pytest.approx(5.04, abs=0.2)
        assert d["warnings"]["critical"] == []
        assert d["warnings"]["assumptions"]
        assert d["overlay"]["extent"] == d["grid"]["extent"]
        assert d["overlay"]["surface_extent"] == d["grid"]["extent"]
        assert d["overlay"]["surface_url"] == "/api/overlay/surface-test.png"
        bbox = app.grid.bbox_from_center(61.67, 50.82, d["params"]["radius_km"])
        assert np.allclose(d["overlay"]["extent"], [[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
        assert np.allclose(d["overlay"]["surface_extent"], [[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
        assert d["overlay"]["data_url"].startswith("data:image/png;base64,")
        assert len(d["metrics"]["R_by_direction"]["8"]) == 8
        assert d["model"]["cover_table"]

        bad = client.post("/api/reach", json={"lat": 61.67, "lon": 50.82, "t_hours": 1.0, "n": 32})
        assert bad.status_code == 422
        bad_dt = client.post("/api/reach", json={"lat": 61.67, "lon": 50.82, "start_datetime": "кривая дата"})
        assert bad_dt.status_code == 422
        bad_t = client.post("/api/reach", json={"lat": 61.67, "lon": 50.82, "t_hours": 49.0})
        assert bad_t.status_code == 422
        bad_tempo = client.post("/api/reach", json={"lat": 61.67, "lon": 50.82, "tempo": 1.6})
        assert bad_tempo.status_code == 422

        unlimited = client.post("/api/reach", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 48.0, "radius_km": 1.0,
            "n": 64, "tempo": 1.5, "schedule": "none", "auto_expand": False,
        })
        assert unlimited.status_code == 200, unlimited.text
        crit = " ".join(unlimited.json()["warnings"]["critical"])
        assert "нижней оценкой" in crit

        # R ≥ 60 км принудительно поднимает сетку до 1024; R > 120 отклоняется.
        large = client.post("/api/reach", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 120.0,
            "n": 64, "tempo": 1.5, "auto_expand": False,
        })
        assert large.status_code == 200, large.text
        d = large.json()
        assert d["params"]["grid"] == 1024
        assert d["params"]["radius_km"] == 120.0
        assert d["params"]["step_m"] == pytest.approx(234.375, abs=0.01)
        assert grid_calls[-1] == (120.0, 1024)
        too_far = client.post("/api/reach", json={"lat": 61.67, "lon": 50.82, "radius_km": 121.0})
        assert too_far.status_code == 422

        # WMS недоступен — оверлей поверхностей строится из сетки классов
        async def broken_surface(*_args):
            raise RuntimeError("wms down")

        monkeypatch.setattr(app, "_ensure_landcover_overlay", broken_surface)
        fb = client.post("/api/reach", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 10.0,
            "n": 64, "auto_expand": False,
        })
        assert fb.status_code == 200, fb.text
        fbd = fb.json()
        fb_url = fbd["overlay"]["surface_url"]
        fb_key = fb_url.rsplit("/", 1)[-1].removesuffix(".png")
        assert fbd["overlay"]["surface"]["source"] == "grid"
        assert np.allclose(
            fbd["overlay"]["surface_extent"],
            [[fbd["overlay"]["extent"][0][0], fbd["overlay"]["extent"][0][1]],
             [fbd["overlay"]["extent"][1][0], fbd["overlay"]["extent"][1][1]]],
        )
        assert (tmp_path / "overlays" / f"{fb_key}.png").exists()


def test_api_osm_partial_warnings(monkeypatch):
    import app
    from fastapi.testclient import TestClient

    async def partial(_bbox):
        return {"type": "FeatureCollection", "features": []}, {}, 3, 1, 1, True

    monkeypatch.setattr(app, "_load_osm", partial)
    with TestClient(app.app) as client:
        r = client.post("/api/osm", json={"lat": 61.67, "lon": 50.82, "radius_km": 15.0})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["status"] == "ok"
    assert (d["tiles"], d["failed_tiles"], d["truncated_tiles"], d["timed_out"]) == (3, 1, 1, True)
    warning = " ".join(d["warnings"])
    assert "1 из 3" in warning and "обрезаны" in warning and "дедлайн" in warning


def test_api_landcover_overlay_extent_cache_and_error(monkeypatch, tmp_path):
    """POST /api/landcover: extent по радиусу, кэш оверлея и WMS, ошибка -> 502."""
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    import app
    import config
    import grid
    import sources

    for sub in ("grids", "overlays", "landcover", "osm", "dem"):
        (tmp_path / sub).mkdir()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)

    calls = []
    rgb = config.CLASSES[10][0]
    arr = np.zeros((8, 8, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = rgb
    arr[..., 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    png = buf.getvalue()

    async def fake_wms(*args):
        calls.append(args)
        return png

    monkeypatch.setattr(sources, "worldcover_bbox", fake_wms)
    body = {"lat": 61.67, "lon": 50.82, "radius_km": 15.0, "n": 512}
    with TestClient(app.app) as client:
        r1 = client.post("/api/landcover", json=body)
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        bbox = grid.bbox_from_center(61.67, 50.82, 15.0)
        assert np.allclose(d1["extent"], [[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
        assert d1["radius_km"] == 15.0
        assert d1["overlay"]["source"] == "wms"
        assert len(calls) == 1
        img = client.get(d1["overlay_url"])
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"

        # повторный запрос — из кэша, WMS не дёргается
        d2 = client.post("/api/landcover", json=body).json()
        assert d2["key"] == d1["key"]
        assert d2["overlay"]["source"] == "cache"
        assert len(calls) == 1

        # удалили только готовый оверлей — сырой WMS-кэш переиспользуется
        key = d1["key"]
        (tmp_path / "overlays" / f"{key}.png").unlink()
        d3 = client.post("/api/landcover", json=body).json()
        assert d3["overlay"]["source"] == "wms"
        assert len(calls) == 1
        assert (tmp_path / "overlays" / f"{key}.png").exists()

        # другой радиус (например, после авто-расширения /api/reach) — новый ключ и extent
        r4 = client.post("/api/landcover", json={**body, "radius_km": 30.0})
        assert r4.status_code == 200, r4.text
        d4 = r4.json()
        bbox30 = grid.bbox_from_center(61.67, 50.82, 30.0)
        assert np.allclose(d4["extent"], [[bbox30[0], bbox30[1]], [bbox30[2], bbox30[3]]])
        assert d4["key"] != d1["key"]
        assert len(calls) == 2

        async def broken_wms(*_args):
            raise RuntimeError("wms down")

        monkeypatch.setattr(sources, "worldcover_bbox", broken_wms)
        bad = client.post("/api/landcover", json={**body, "radius_km": 40.0})
        assert bad.status_code == 502
        assert "недоступен" in bad.text
        bad_key = app._landcover_overlay_key(61.67, 50.82, 40.0, 512)
        assert not (tmp_path / "overlays" / f"{bad_key}.png").exists()
        assert not list((tmp_path / "landcover").glob(f"bbox_{bad_key}_*"))
