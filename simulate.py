"""Вероятностная карта местонахождения (POC) — particle filter на numpy.

Частица: позиция (м от центра), направление, одна из 6 стратегий поведения
(Hashimoto et al. 2022), ресурсы R/G, время бодрствования. Шаг dt — календарное
время; местность/покров/дороги/вода, погода и усталость меняют скорость и
доступность клеток. Ночь в режиме «только днём» — отдых/сон до рассвета.

Поведения (индексы 0..5, как в Hashimoto 2022): random, route, direction,
stay, view, backtrack; дополнительно контуринг (сохранение высоты) вынесен
внутрь random/route? Нет: контуринг — отдельная стратегия `contour` (индекс 6),
т.к. требуется постановкой; приор по 6 стратегиям равномерный (beh_dist_6.csv
в репозитории Hashimoto — равномерная сетка сочетаний 6 поведений), контуринг
добавлен с весом 0 (не входит в базовый приор) или заменяет часть? В MVP
используются 6 стратегий Hashimoto + контуринг как седьмая с нулевым приором
по умолчанию (включается параметром contour_weight).

Все эвристики поворотов/притяжения — явные допущения (ASSUMPTIONS).
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

import fatigue
import movement
import profile as profile_mod
import sun
from terrain import cell_center_latlon

# --- Стратегии поведения ---
RANDOM, ROUTE, DIRECTION, STAY, VIEW, BACKTRACK, CONTOUR = range(7)
BEHAVIOR_NAMES = ("random", "route", "direction", "stay", "view", "backtrack", "contour")
BEHAVIOR_LABELS = {
    "random": "случайное блуждание",
    "route": "выход на тропу/дорогу",
    "direction": "движение по направлению",
    "stay": "остановка на месте",
    "view": "выход на обзорную точку",
    "backtrack": "возврат к старту",
    "contour": "движение по горизонтали (контуринг)",
}
# Равномерный приор по 6 стратегиям Hashimoto (beh_dist_6.csv — равномерная сетка).
BASE_WEIGHTS = np.array([1/6, 1/6, 1/6, 1/6, 1/6, 1/6], dtype=np.float64)

# --- Допущения поведения/шага (не измерения) ---
RANDOM_TURN_SIGMA = 0.35      # рад за шаг (5 мин)
DIRECTION_TURN_SIGMA = 0.03
ROUTE_STEER = 0.25
ROUTE_SIGMA = 0.08
VIEW_STEER = 0.30
VIEW_SIGMA = 0.10
VIEW_MAX_H = 3.0              # ч идти к обзорной точке, затем остановка
BACKTRACK_STEER = 0.25
BACKTRACK_SIGMA = 0.10
CONTOUR_TURN = 0.35           # рад за шаг при уклоне вдоль движения
CONTOUR_SIGMA = 0.05
CONTOUR_SLOPE_EPS = 0.005
DEFAULT_DT_H = 1.0 / 12.0     # 5 минут
DEFAULT_PARTICLES = 6000
DEFAULT_SIGMA_CELLS = 1.0

ASSUMPTIONS = [
    "Приор 6 стратегий Hashimoto (2022) равномерный: файл beh_dist_6.csv — равномерная сетка сочетаний 6 поведений; контуринг по умолчанию выключен (вес 0).",
    "Шаг симуляции 5 мин; повороты/притяжение к дорогам/высоте — экспертные допущения (константы в simulate.py).",
    "Одна стартовая точка без начального разброса; частицы стартуют в центре с R=1, G=1.",
    "Погода и освещённость одни на весь радиус (одна точка старта).",
    "При старте без даты ночь не учитывается; с датой — по солнечной высоте (sun.py).",
    "Движение по непрерывной позиции с подшагами <= 0.6 клетки; широкая вода — барьер (кроме моста/брода).",
    "Жилые зоны (WorldCover класс 50 и OSM landuse=residential/commercial/industrial/construction/retail): "
    "частица, вошедшая в застройку, считается вышедшей к жилью и исключается из POC (доля — settlement_mass).",
    "Если точка старта в застройке, связная застройка вокруг старта разрешена — частицы могут выйти из неё; "
    "остальные жилые зоны по-прежнему поглощают частицы.",
]


def _cell_lookup(x, y, radius_m, step, n):
    col = np.floor((x + radius_m) / step).astype(np.int32)
    row = np.floor((radius_m - y) / step).astype(np.int32)
    inside = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    cc = np.clip(col, 0, n - 1)
    rr = np.clip(row, 0, n - 1)
    return rr, cc, rr * n + cc, inside


def _heading_orient(heading):
    e = np.cos(heading)
    nn = np.sin(heading)
    scores = np.stack([
        np.abs(e), np.abs(nn),
        np.abs(e + nn) / math.sqrt(2.0),
        np.abs(e - nn) / math.sqrt(2.0),
    ])
    return np.argmax(scores, axis=0).astype(np.uint8)


def _turn_to(heading, target, strength, noise):
    diff = (target - heading + math.pi) % (2.0 * math.pi) - math.pi
    return heading + strength * diff + noise


def smooth_poc(poc: np.ndarray, sigma_cells: float = DEFAULT_SIGMA_CELLS) -> np.ndarray:
    """Гауссово сглаживание POC (сепарабельное, без scipy); сумма сохраняется."""
    p = np.asarray(poc, dtype=np.float64)
    if sigma_cells <= 0:
        return p.astype(np.float32)
    r = max(1, int(math.ceil(3.0 * sigma_cells)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_cells) ** 2)
    k /= k.sum()
    pad = np.pad(p, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(p)
    for t, w in enumerate(k):
        out += w * pad[t:t + p.shape[0], :]
    pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
    out2 = np.zeros_like(p)
    for t, w in enumerate(k):
        out2 += w * pad[:, t:t + p.shape[1]]
    s = out2.sum()
    if s > 0:
        out2 /= s
    return out2.astype(np.float32)


def poc_thresholds(poc: np.ndarray, qs=(0.5, 0.9, 0.99)) -> dict[float, float]:
    """Порог плотности для минимальной области, содержащей долю q вероятности."""
    flat = np.asarray(poc, dtype=np.float64).ravel()
    order = np.argsort(flat)[::-1]
    vals = flat[order]
    cum = np.cumsum(vals)
    total = float(cum[-1]) if cum.size else 0.0
    out: dict[float, float] = {}
    for q in qs:
        if total <= 0:
            out[q] = float("inf")
            continue
        k = int(np.searchsorted(cum, q * total - 1e-12)) + 1
        k = min(max(k, 1), vals.size)
        out[q] = float(vals[k - 1])
    return out


def region_areas(poc: np.ndarray, cell_area_km2: float, qs=(0.5, 0.9, 0.99)) -> dict[float, float]:
    th = poc_thresholds(poc, qs)
    p = np.asarray(poc)
    return {q: float((p >= th[q]).sum() * cell_area_km2) if np.isfinite(th[q]) else 0.0 for q in qs}


def overlay_rgba(
    poc: np.ndarray,
    thresholds: dict[float, float] | None = None,
    *,
    fill: bool = True,
) -> np.ndarray:
    """RGBA-картинка POC: 99% — голубой, 90% — оранжевый, 50% — красный.

    Заливка полупрозрачная, границы контуров — непрозрачный тёмный штрих 1 px,
    чтобы области POC не сливались с подложкой и картой. При fill=False
    рисуются только контуры (подложка и OSM остаются полностью видны).
    """
    p = np.asarray(poc, dtype=np.float64)
    th = thresholds or poc_thresholds(p)
    n = p.shape[0]
    rgba = np.zeros((n, n, 4), dtype=np.uint8)
    layers = [
        (0.99, (96, 165, 250), 85, (30, 64, 175)),
        (0.90, (251, 191, 36), 150, (146, 64, 14)),
        (0.50, (239, 68, 68), 195, (127, 29, 29)),
    ]
    masks: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    for q, (r, g, b), alpha, edge in layers:
        if np.isfinite(th[q]):
            m = p >= th[q]
            if fill:
                rgba[m] = (r, g, b, alpha)
            masks.append((m, edge))
    # Контуры: клетка маски, у которой нет хотя бы одного соседа внутри маски.
    for m, edge in masks:
        if not m.any():
            continue
        up = np.zeros_like(m)
        down = np.zeros_like(m)
        left = np.zeros_like(m)
        right = np.zeros_like(m)
        up[1:] = m[:-1]
        down[:-1] = m[1:]
        left[:, 1:] = m[:, :-1]
        right[:, :-1] = m[:, 1:]
        boundary = m & ~(up & down & left & right)
        rgba[boundary] = (edge[0], edge[1], edge[2], 255)
    return rgba


def _sample_behaviors(rng, n, weights):
    w = np.asarray(weights, dtype=np.float64)
    if w.size != len(BEHAVIOR_NAMES):
        raise ValueError("behavior_weights: нужно 7 значений (6 Hashimoto + contour)")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("behavior_weights: неотрицательные, сумма > 0")
    w = w / w.sum()
    return rng.choice(len(BEHAVIOR_NAMES), size=n, p=w).astype(np.int8)


def simulate_poc(
    terrain: dict,
    *,
    lat0: float,
    lon0: float,
    radius_km: float,
    horizon_h: float,
    profile: profile_mod.Profile,
    weather,
    start_dt: datetime | None = None,
    day_only: bool = True,
    n_particles: int = DEFAULT_PARTICLES,
    seed: int = 42,
    dt_h: float | None = None,
    behavior_weights: np.ndarray | list[float] | None = None,
    snapshot_hours: list[float] | None = None,
    sigma_cells: float = DEFAULT_SIGMA_CELLS,
    initial_heading: float | None = None,
) -> dict:
    """Симуляция частиц до horizon_h; возвращает POC, метрики и срезы по времени."""
    if horizon_h <= 0:
        raise ValueError("horizon_h должен быть > 0")
    if n_particles <= 0:
        raise ValueError("n_particles должен быть > 0")
    n = int(terrain["n"])
    step = float(terrain["step"])
    radius_m = float(radius_km) * 1000.0
    cell_area_km2 = (step / 1000.0) ** 2
    rng = np.random.default_rng(int(seed))

    dt = float(dt_h) if dt_h else DEFAULT_DT_H
    n_steps = max(1, int(math.ceil(float(horizon_h) / dt - 1e-9)))
    dt = float(horizon_h) / n_steps

    if behavior_weights is None:
        weights = np.concatenate([BASE_WEIGHTS, [0.0]])
    else:
        weights = np.asarray(behavior_weights, dtype=np.float64)
        if weights.size != len(BEHAVIOR_NAMES) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("behavior_weights: 7 неотрицательных значений с суммой > 0")
        weights = weights / weights.sum()

    beh = _sample_behaviors(rng, n_particles, weights)
    x = np.zeros(n_particles, dtype=np.float64)
    y = np.zeros(n_particles, dtype=np.float64)
    if initial_heading is None:
        heading = rng.uniform(0.0, 2.0 * math.pi, size=n_particles)
    else:
        heading = np.full(n_particles, float(initial_heading), dtype=np.float64)
    side = rng.choice(np.array([-1.0, 1.0]), size=n_particles)
    alive = np.ones(n_particles, dtype=bool)
    view_walk = np.zeros(n_particles, dtype=np.float64)
    R = np.ones(n_particles, dtype=np.float64)
    G = np.ones(n_particles, dtype=np.float64)
    awake = np.zeros(n_particles, dtype=np.float64)

    prof = profile.validate()
    p_lim_base = profile_mod.sustainable_power_w(prof)
    speed_k = profile_mod.speed_factor(prof)
    mass = float(prof.mass_kg)
    load = float(prof.pack_kg)
    w_prime = profile_mod.DEFAULT_W_PRIME_J
    e_glyc = profile_mod.DEFAULT_GLYCOGEN_J

    dzdx = terrain["dzdx"].ravel()
    dzdy = terrain["dzdy"].ravel()
    c_day = terrain["c_day"].ravel()
    c_night = terrain["c_night"].ravel() if terrain.get("c_night") is not None else None
    eta_arr = terrain["eta"].ravel()
    rd_arr = terrain["road_dir"].ravel()
    passable = terrain["passable"].ravel()
    absorb = (
        np.zeros(n * n, dtype=bool)
        if terrain.get("absorb") is None
        else terrain["absorb"].ravel()
    )
    road_ax = terrain["road_ax"].ravel()
    road_ay = terrain["road_ay"].ravel()
    road_attr = terrain["road_attr"].ravel()
    up_x = terrain["up_x"].ravel()
    up_y = terrain["up_y"].ravel()
    up_attr = terrain["up_attr"].ravel()

    daylight = sun.daylight_intervals(lat0, lon0, start_dt, horizon_h) if start_dt is not None else None

    if snapshot_hours is None:
        snapshot_hours = list(np.linspace(horizon_h / 6.0, horizon_h, 6))
    snap_times = sorted({round(float(min(max(t, dt), horizon_h)), 6) for t in snapshot_hours})
    # несколько времён могут попасть в один шаг — храним список времён для шага
    step_to_times: dict[int, list[float]] = {}
    for t in snap_times:
        k = max(1, min(n_steps, int(round(t / dt))))
        step_to_times.setdefault(k, []).append(t)
    recorded: list[dict] = []
    recorded_pocs: list[np.ndarray] = []

    def hist_poc():
        rr, cc, flat, inside = _cell_lookup(x, y, radius_m, step, n)
        inside = inside & alive
        cnt = np.bincount(flat[inside], minlength=n * n).astype(np.float64)
        return (cnt / n_particles).reshape(n, n).astype(np.float32)

    t = 0.0
    for k in range(1, n_steps + 1):
        mid = t + 0.5 * dt
        night_now = False if daylight is None else (not sun.is_daytime(mid, daylight))
        allowed = (not day_only) or (not night_now)
        ws = weather.at(mid)

        rr, cc, flat, inside = _cell_lookup(x, y, radius_m, step, n)

        # --- 1. Поведение: выбор направления ---
        view_done = (beh == VIEW) & (view_walk >= VIEW_MAX_H)
        active = alive & allowed & (beh != STAY) & (~view_done)

        # random
        idx = np.flatnonzero(active & (beh == RANDOM))
        if idx.size:
            heading[idx] += rng.normal(0.0, RANDOM_TURN_SIGMA, idx.size)
        # direction
        idx = np.flatnonzero(active & (beh == DIRECTION))
        if idx.size:
            heading[idx] += rng.normal(0.0, DIRECTION_TURN_SIGMA, idx.size)
        # route: на дороге — вдоль неё, вне — к размытой плотности дорог
        idx = np.flatnonzero(active & (beh == ROUTE))
        if idx.size:
            f = flat[idx]
            rd_cell = rd_arr[f]
            on_road = rd_cell != 255
            h = heading[idx]
            noise = rng.normal(0.0, ROUTE_SIGMA, idx.size)
            if np.any(on_road):
                axis_table = np.array([0.0, math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0])
                axis = axis_table[rd_cell[on_road].astype(np.int64)]
                hh = h[on_road]
                target = np.where(np.cos(hh - axis) >= 0.0, axis, axis + math.pi)
                h[on_road] = _turn_to(hh, target, ROUTE_STEER, noise[on_road])
            off = ~on_road
            if np.any(off):
                attr = road_attr[f[off]]
                ho = h[off]
                if np.any(attr):
                    fo = f[off][attr]
                    target = np.arctan2(road_ay[fo], road_ax[fo])
                    ho[attr] = _turn_to(ho[attr], target, ROUTE_STEER, noise[off][attr])
                if np.any(~attr):
                    ho[~attr] += rng.normal(0.0, RANDOM_TURN_SIGMA, int((~attr).sum()))
                h[off] = ho
            heading[idx] = h
        # view: вверх по сглаженному рельефу
        idx = np.flatnonzero(active & (beh == VIEW))
        if idx.size:
            f = flat[idx]
            attr = up_attr[f]
            h = heading[idx]
            noise = rng.normal(0.0, VIEW_SIGMA, idx.size)
            if np.any(attr):
                target = np.arctan2(up_y[f[attr]], up_x[f[attr]])
                h[attr] = _turn_to(h[attr], target, VIEW_STEER, noise[attr])
            if np.any(~attr):
                h[~attr] += rng.normal(0.0, RANDOM_TURN_SIGMA, int((~attr).sum()))
            heading[idx] = h
        # backtrack: к центру
        idx = np.flatnonzero(active & (beh == BACKTRACK))
        if idx.size:
            d = np.hypot(x[idx], y[idx])
            target = np.arctan2(-y[idx], -x[idx])
            noise = rng.normal(0.0, BACKTRACK_SIGMA, idx.size)
            h = heading[idx]
            far = d > 0.5 * step
            if np.any(far):
                h[far] = _turn_to(h[far], target[far], BACKTRACK_STEER, noise[far])
            if np.any(~far):
                h[~far] += rng.normal(0.0, RANDOM_TURN_SIGMA, int((~far).sum()))
            heading[idx] = h
        # contour: держать высоту
        idx = np.flatnonzero(active & (beh == CONTOUR))
        if idx.size:
            f = flat[idx]
            h = heading[idx]
            slope_h = dzdx[f] * np.cos(h) + dzdy[f] * np.sin(h)
            turn = np.where(slope_h > CONTOUR_SLOPE_EPS, -side[idx] * CONTOUR_TURN,
                            np.where(slope_h < -CONTOUR_SLOPE_EPS, side[idx] * CONTOUR_TURN, 0.0))
            heading[idx] = h + turn + rng.normal(0.0, CONTOUR_SIGMA, idx.size)

        # нормализуем угол
        heading = (heading + math.pi) % (2.0 * math.pi) - math.pi

        # --- 2. Скорость по местности ---
        moving = alive & allowed & (beh != STAY) & (~((beh == VIEW) & (view_walk >= VIEW_MAX_H)))
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        slope = np.clip(dzdx[flat] * cos_h + dzdy[flat] * sin_h, -1.0, 1.0)
        c_base = c_night if (night_now and c_night is not None) else c_day
        c = c_base[flat].astype(np.float64)
        ori = _heading_orient(heading)
        aligned = (rd_arr[flat] != 255) & (rd_arr[flat] == ori)
        road_c = movement.ROAD_C_NIGHT if night_now else movement.ROAD_C_DAY
        c = np.where(aligned, road_c, c)
        v_kmh = fatigue.terrain_speed_kmh(slope, c, 1.0) * speed_k
        v_ms = np.maximum(v_kmh, 0.0) / 3.6

        # --- 3. Усталость/погода/G ---
        out = fatigue.advance(
            R=R, G=G, awake_h=awake, moving=moving,
            v_terrain_ms=v_ms, slope=slope, eta_cover=eta_arr[flat],
            sample=ws, dt_h=dt,
            p_lim_base=p_lim_base, mass_kg=mass, load_kg=load,
            w_prime_j=w_prime, e_glycogen_j=e_glyc,
            protected=bool(prof.weather_protection), is_night=night_now,
        )
        R, G, awake = out["R"], out["G"], out["awake_h"]
        dist = np.where(moving, out["dist_m"], 0.0)
        view_walk = view_walk + np.where(moving & (beh == VIEW), dt, 0.0)

        # --- 4. Перемещение с подшагами (не перепрыгивать барьеры) ---
        max_d = float(dist.max()) if dist.size else 0.0
        if max_d > 0.0:
            n_sub = max(1, int(math.ceil(max_d / max(0.6 * step, 1e-6))))
            n_sub = min(n_sub, 256)
            sdx = dist * cos_h / n_sub
            sdy = dist * sin_h / n_sub
            still = moving & (dist > 0.0)
            for _ in range(n_sub):
                if not still.any():
                    break
                xn = x + sdx
                yn = y + sdy
                col = np.floor((xn + radius_m) / step).astype(np.int64)
                row = np.floor((radius_m - yn) / step).astype(np.int64)
                ok_in = (col >= 0) & (col < n) & (row >= 0) & (row < n)
                cc = np.clip(col, 0, n - 1)
                rr2 = np.clip(row, 0, n - 1)
                cell = rr2 * n + cc
                ok = ok_in & passable[cell]
                # Вход в жилую зону: частица вышла к жилью и снимается с POC.
                hit = still & ok & absorb[cell]
                if hit.any():
                    alive[hit] = False
                    still = still & ~hit
                good = still & ok
                x = np.where(good, xn, x)
                y = np.where(good, yn, y)
                still = still & ok
            blocked = alive & moving & (dist > 0.0) & ~still
            if blocked.any():
                heading = np.where(blocked, rng.uniform(-math.pi, math.pi, n_particles), heading)

        t += dt

        # --- 5. Срезы POC ---
        if k in step_to_times:
            poc_raw = hist_poc()
            poc_s = smooth_poc(poc_raw, sigma_cells)
            inside = _cell_lookup(x, y, radius_m, step, n)[3] & alive
            r_km = np.hypot(x[inside], y[inside]) / 1000.0
            if r_km.size:
                q50, q90, q99 = np.quantile(r_km, [0.5, 0.90, 0.99])
            else:
                q50 = q90 = q99 = 0.0
            areas = region_areas(poc_s, cell_area_km2)
            for tt in step_to_times[k]:
                recorded.append({
                    "t_h": round(float(tt), 3),
                    "r50_km": round(float(q50), 3),
                    "r90_km": round(float(q90), 3),
                    "r99_km": round(float(q99), 3),
                    "area50_km2": round(areas[0.5], 3),
                    "area90_km2": round(areas[0.9], 3),
                    "area99_km2": round(areas[0.99], 3),
                    "mean_R": round(float(R.mean()), 4),
                    "mean_G": round(float(G.mean()), 4),
                    "moving_share": round(float(moving.mean()), 4),
                })
                recorded_pocs.append(poc_s.copy())

    # --- Итоговые метрики ---
    poc_raw = hist_poc()
    poc_s = smooth_poc(poc_raw, sigma_cells)
    rr, cc, flat_end, inside_end = _cell_lookup(x, y, radius_m, step, n)
    inside_end = inside_end & alive
    r_km = np.hypot(x[inside_end], y[inside_end]) / 1000.0
    if r_km.size:
        q50, q90, q99 = np.quantile(r_km, [0.5, 0.90, 0.99])
    else:
        q50 = q90 = q99 = 0.0
    areas = region_areas(poc_s, cell_area_km2)
    # масса частиц на краю квадрата (кандидат на авто-расширение)
    alive_n = int(alive.sum())
    on_edge = inside_end & ((rr == 0) | (rr == n - 1) | (cc == 0) | (cc == n - 1))
    edge_mass = float(on_edge.sum() / max(alive_n, 1))
    settlement_mass = float((~alive).sum() / n_particles)
    beh_counts = {BEHAVIOR_NAMES[b]: round(float((beh == b).mean()), 4) for b in range(len(BEHAVIOR_NAMES)) if np.any(beh == b)}

    night_at_T = daylight is not None and (not sun.is_daytime(horizon_h, daylight))
    moving_at_T = 0.0 if (day_only and night_at_T) else float(moving.mean())
    metrics = {
        "n_particles": int(n_particles),
        "particles_in_grid": round(float(inside_end.sum() / max(alive_n, 1)), 5),
        "edge_mass": round(edge_mass, 5),
        "settlement_mass": round(settlement_mass, 5),
        "absorbed_particles": int(n_particles - alive_n),
        "r50_km": round(float(q50), 3),
        "r90_km": round(float(q90), 3),
        "r99_km": round(float(q99), 3),
        "mean_r_km": round(float(r_km.mean()) if r_km.size else 0.0, 3),
        "area50_km2": round(areas[0.5], 3),
        "area90_km2": round(areas[0.9], 3),
        "area99_km2": round(areas[0.99], 3),
        "area90_eff_km": round(math.sqrt(areas[0.9] / math.pi), 3),
        "mean_R": round(float(R.mean()), 4),
        "mean_G": round(float(G.mean()), 4),
        "R_zero_share": round(float((R <= 1e-9).mean()), 4),
        "mean_awake_h": round(float(awake.mean()), 2),
        "moving_share_at_T": round(moving_at_T, 4),
        "behaviors": beh_counts,
    }
    return {
        "poc": poc_s,
        "poc_raw": poc_raw,
        "metrics": metrics,
        "by_time": recorded,
        "snapshot_pocs": recorded_pocs,
        "grid": {"n": n, "step_m": step, "radius_km": float(radius_km), "cell_area_km2": cell_area_km2},
        "daylight_intervals_h": None if daylight is None else [[round(a, 3), round(b, 3)] for a, b in daylight],
        "dt_h": dt,
        "steps": n_steps,
        "seed": int(seed),
        "behavior_weights": [round(float(w), 4) for w in weights],
    }
