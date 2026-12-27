"""Вероятностная карта местонахождения (POC) — particle filter на numpy.

Частица: позиция (м от центра), направление, одна из 7 стратегий поведения
(random, route, direction, stay, view, backtrack, contour), ресурсы R/G,
время бодрствования. Шаг dt — календарное время; местность/покров/дороги/вода,
погода и усталость меняют скорость и доступность клеток. Ночь в режиме
«только днём» — отдых/сон до рассвета.

Поведение по умолчанию — профиль взрослого хайкера Hashimoto et al. (2022):
p_hiker = [RW 0.055, RT 0.377, DT 0.559, SP 0.003, VE 0.006, BT 0.0] для
6 стратегий; контуринг (CT, индекс 6) вынесен седьмой стратегией с весом 0
по умолчанию и включается только ручными весами. Стратегия сохраняется до
временной точки принятия решения (по умолчанию каждые 3 ч, Hashimoto et al.
2026) или до столкновения с барьером; затем перевыбирается по PMF. Backtrack
идёт по собственному следу частицы, а не к точке старта.

Численные коэффициенты поведения (повороты, притяжение, порог контуринга) —
явные допущения (ASSUMPTIONS).

Опционально режим гипотез: смесь нескольких пользовательских PMF поведения.
Гипотеза = имя, вес и 7 весов стратегий; частицы распределяются между
гипотезами пропорционально весам и не переходят между ними, профиль, погода
и местность общие, итоговая POC — смесь по весам гипотез.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

import config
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
    "backtrack": "возврат по своему следу",
    "contour": "движение по горизонтали (контуринг)",
}
# Профиль взрослого хайкера Hashimoto et al. (2022), 6 стратегий:
# [RW, RT, DT, SP, VE, BT] = [0.055, 0.377, 0.559, 0.003, 0.006, 0.0].
BASE_WEIGHTS = np.array([0.055, 0.377, 0.559, 0.003, 0.006, 0.0], dtype=np.float64)

# --- Допущения поведения/шага (не измерения) ---
RANDOM_TURN_SIGMA = 0.35      # рад за шаг (5 мин)
DIRECTION_TURN_SIGMA = 0.03
ROUTE_STEER = 0.25
ROUTE_SIGMA = 0.08
VIEW_STEER = 0.30
VIEW_SIGMA = 0.10
VIEW_MAX_H = 3.0              # ч идти к обзорной точке, затем остановка
BACKTRACK_STEER = 1.0         # доля поворота к предыдущей точке своего следа (1 — сразу к ней)
BACKTRACK_SIGMA = 0.10
CONTOUR_SIGMA = 0.05
CONTOUR_ELEV_THRESHOLD_M = 5.0  # допущение: порог |Δвысоты| для CT (в SI Hashimoto 2026 значение иное/не извлечено)
DEFAULT_DECISION_INTERVAL_H = 3.0  # Hashimoto et al. 2026: DPT 3 ч — лучший Jaccard (~2 %)
DEFAULT_DT_H = 1.0 / 12.0     # 5 минут
DEFAULT_PARTICLES = 50000
DEFAULT_SIGMA_CELLS = 2.0

ASSUMPTIONS = [
    "Поведение по умолчанию — профиль взрослого хайкера Hashimoto et al. (2022): "
    "random 5.5 %, route 37.7 %, direction 55.9 %, stay 0.3 %, view 0.6 %, backtrack 0 %; "
    "контуринг (CT) выключен (вес 0) и включается только ручными весами.",
    "Стратегия сохраняется до временной точки принятия решения (по умолчанию 3 ч, Hashimoto et al. 2026) "
    "или до столкновения с барьером; затем перевыбирается по PMF. Backtrack идёт по собственному следу частицы.",
    "Шаг симуляции 5 мин; повороты/притяжение к дорогам/высоте, порог контуринга — экспертные допущения (константы в simulate.py).",
    "Одна стартовая точка без начального разброса; частицы стартуют в центре с R=1, G=1.",
    "Погода и освещённость одни на весь радиус (одна точка старта).",
    "При старте без даты ночь не учитывается; с датой — по солнечной высоте (sun.py).",
    "Движение по непрерывной позиции с подшагами <= 0.5 клетки; склоны круче 45° и широкая вода — барьер; "
    "мост/брод снижают стоимость только на воде/мелких ручьях и не открывают широкую воду.",
    "Жилые зоны (WorldCover класс 50 и OSM landuse=residential/commercial/industrial/construction/retail): "
    "частица, вошедшая в застройку, считается вышедшей к жилью и исключается из POC (доля — settlement_mass).",
    "Если точка старта в застройке, связная застройка вокруг старта разрешена для выхода, но её клетки также "
    "исключаются из POC (доля — start_settlement_mass); остальные жилые зоны поглощают частицы.",
    "Учёт массы: poc_mass + settlement_mass + start_settlement_mass + outside_grid_mass = 1; "
    "сглаживание POC — только визуализация, после маски застройки карта не перенормируется.",
    "Средние R/G/awake, доли R=0 и движения считаются только по живым частицам; behavior — по живым после перевыбора.",
    "Режим гипотез (опционально): каждая гипотеза задаёт свой PMF 7 стратегий и вес; частицы распределяются между "
    "гипотезами пропорционально весам и не меняют гипотезу, общая POC — смесь по весам гипотез. "
    "Пользовательские веса — гипотеза штаба, не калибровка по данным.",
]


RADIUS_ALGORITHM_NOTE = (
    "Радиус квадрата — запрошенный R; если доля частиц на краю квадрата превышает "
    "config.EDGE_MASS_EXPAND (0.5 %), радиус удваивается (не более config.MAX_RADIUS_KM) "
    "и расчёт повторяется. С R ≥ 60 км сетка не меньше 1024. Повторный расчёт можно "
    "отключить полем auto_expand=false — тогда частицы на краю дают только предупреждение."
)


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
    """Гауссово сглаживание POC (сепарабельное, без scipy); масса сохраняется."""
    p = np.asarray(poc, dtype=np.float64)
    total_in = float(p.sum())
    if total_in <= 0.0:
        return np.zeros_like(p, dtype=np.float32)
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
    # Свёртка сохраняет сумму; правка только на округление до исходной массы.
    s = float(out2.sum())
    if s > 0:
        out2 *= total_in / s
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
    hypotheses: list[dict] | None = None,
    snapshot_hours: list[float] | None = None,
    sigma_cells: float = DEFAULT_SIGMA_CELLS,
    initial_heading: float | None = None,
    decision_interval_h: float | None = None,
) -> dict:
    """Симуляция частиц до horizon_h; возвращает POC, метрики и срезы по времени."""
    if horizon_h <= 0:
        raise ValueError("horizon_h должен быть > 0")
    if n_particles <= 0:
        raise ValueError("n_particles должен быть > 0")
    if decision_interval_h is None:
        decision_interval_h = float(DEFAULT_DECISION_INTERVAL_H)
    if decision_interval_h < 0:
        raise ValueError("decision_interval_h должен быть >= 0")
    n = int(terrain["n"])
    step = float(terrain["step"])
    radius_m = float(radius_km) * 1000.0
    cell_area_km2 = (step / 1000.0) ** 2
    rng = np.random.default_rng(int(seed))

    dt = float(dt_h) if dt_h is not None else float(DEFAULT_DT_H)
    if dt <= 0:
        raise ValueError("dt_h должен быть > 0")
    n_steps = max(1, int(math.ceil(float(horizon_h) / dt - 1e-9)))
    dt = float(horizon_h) / n_steps

    if hypotheses is not None:
        if behavior_weights is not None:
            raise ValueError("hypotheses и behavior_weights взаимоисключающие")
        if not isinstance(hypotheses, (list, tuple)) or not hypotheses:
            raise ValueError("hypotheses: нужен непустой список гипотез")
        names: list[str] = []
        hyp_w_rows: list[float] = []
        hyp_bw_rows: list[list[float]] = []
        for i, h in enumerate(hypotheses):
            if not isinstance(h, dict):
                raise ValueError(f"hypotheses[{i}]: ожидается объект")
            name = str(h.get("name", "")).strip()
            if not name:
                raise ValueError(f"hypotheses[{i}].name: пустое имя")
            try:
                hw = float(h["weight"])
                row = [float(x) for x in h["behavior_weights"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"hypotheses[{i}]: нужны weight и behavior_weights (7 чисел)"
                ) from exc
            if not math.isfinite(hw) or hw <= 0.0:
                raise ValueError(f"hypotheses[{i}].weight: должно быть > 0")
            if (
                len(row) != len(BEHAVIOR_NAMES)
                or any((not math.isfinite(x)) or x < 0.0 for x in row)
                or sum(row) <= 0.0
            ):
                raise ValueError(
                    f"hypotheses[{i}].behavior_weights: "
                    f"нужно {len(BEHAVIOR_NAMES)} неотрицательных чисел с суммой > 0"
                )
            names.append(name)
            hyp_w_rows.append(hw)
            hyp_bw_rows.append(row)
        hyp_w = np.asarray(hyp_w_rows, dtype=np.float64)
        hyp_w = hyp_w / hyp_w.sum()
        hyp_matrix = np.asarray(hyp_bw_rows, dtype=np.float64)
        hyp_matrix = hyp_matrix / hyp_matrix.sum(axis=1, keepdims=True)
        # Детерминированное распределение частиц пропорционально весам гипотез
        # (метод наибольших остатков), без случайных колебаний численностей.
        raw_counts = hyp_w * n_particles
        counts = np.floor(raw_counts).astype(np.int64)
        rem = int(n_particles - counts.sum())
        if rem > 0:
            order = np.argsort(-(raw_counts - counts), kind="stable")
            counts[order[:rem]] += 1
        hyp_of = np.repeat(np.arange(len(names), dtype=np.int32), counts)
        weights = hyp_w @ hyp_matrix
    else:
        if behavior_weights is None:
            weights = np.concatenate([BASE_WEIGHTS, [0.0]])
        else:
            weights = np.asarray(behavior_weights, dtype=np.float64)
            if weights.size != len(BEHAVIOR_NAMES) or np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError("behavior_weights: 7 неотрицательных значений с суммой > 0")
            weights = weights / weights.sum()
        names = []
        hyp_w = np.ones(0, dtype=np.float64)
        hyp_matrix = weights[None, :]
        counts = None
        hyp_of = np.zeros(n_particles, dtype=np.int32)

    def _sample_for(idx: np.ndarray) -> np.ndarray:
        """Выбор стратегии для каждой частицы из PMF её гипотезы."""
        hy = hyp_of[idx]
        out = np.empty(idx.size, dtype=np.int8)
        for h in np.unique(hy):
            mask = hy == h
            out[mask] = _sample_behaviors(rng, int(mask.sum()), hyp_matrix[int(h)])
        return out

    beh = _sample_for(np.arange(n_particles, dtype=np.int64))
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

    # След частицы для backtrack (нужен, только если BT есть в PMF хотя бы одной гипотезы).
    has_bt = bool(np.any(hyp_matrix[:, BACKTRACK] > 0.0))
    bt_idx = np.full(n_particles, -1, dtype=np.int32)
    trail_x = np.zeros((n_particles, n_steps + 1), dtype=np.float32) if has_bt else None
    trail_y = np.zeros((n_particles, n_steps + 1), dtype=np.float32) if has_bt else None

    def resample_behaviors(idx: np.ndarray, prev_step: int) -> None:
        """Перевыбор стратегии для idx; при входе в BT — идти по своему следу.

        Сразу пересчитывается курс новой стратегии (без потери остатка шага).
        """
        if idx.size == 0:
            return
        old = beh[idx]
        new = _sample_for(idx)
        beh[idx] = new
        view_walk[idx] = 0.0
        if has_bt:
            was_bt = old == BACKTRACK
            now_bt = new == BACKTRACK
            enter = now_bt & ~was_bt
            leave = ~now_bt
            bt_idx[idx[enter]] = max(prev_step, -1)
            bt_idx[idx[leave]] = -1
        steer(idx)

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
    settle = (
        np.zeros(n * n, dtype=bool)
        if terrain.get("settlement") is None
        else np.asarray(terrain["settlement"], dtype=bool).ravel()
    )
    settle_grid = settle.reshape(n, n)
    has_settlement = bool(settle.any())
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

    def state_stats(moving_mask: np.ndarray) -> dict:
        """Единый учёт массы и метрик состояния (для срезов и финала)."""
        rr, cc, flat, inside = _cell_lookup(x, y, radius_m, step, n)
        alive_in = alive & inside
        alive_out = alive & ~inside
        in_settle = alive_in & settle[flat] if has_settlement else np.zeros(n_particles, dtype=bool)
        ok = alive_in & ~in_settle  # частицы, попадающие в POC (клетки застройки исключены)
        cnt = np.bincount(flat[ok], minlength=n * n).astype(np.float64)
        raw = (cnt / n_particles).reshape(n, n).astype(np.float32)

        n_alive = int(alive.sum())
        n_ok = int(ok.sum())
        r_km = np.hypot(x[ok], y[ok]) / 1000.0
        if r_km.size:
            q50, q90, q99 = np.quantile(r_km, [0.5, 0.90, 0.99])
            mean_r = float(r_km.mean())
        else:
            q50 = q90 = q99 = mean_r = 0.0
        on_edge = ok & ((rr == 0) | (rr == n - 1) | (cc == 0) | (cc == n - 1))
        edge_mass = float(on_edge.sum() / n_ok) if n_ok > 0 else 0.0
        if n_alive:
            mean_R = float(R[alive].mean())
            mean_G = float(G[alive].mean())
            R_zero_share = float((R[alive] <= 1e-9).mean())
            mean_awake = float(awake[alive].mean())
            moving_share = float(moving_mask[alive].mean())
        else:
            mean_R = mean_G = R_zero_share = mean_awake = moving_share = 0.0
        return {
            "rr": rr, "cc": cc, "flat": flat,
            "raw": raw,
            "ok": ok, "in_settle": in_settle,
            "n_alive": n_alive, "n_ok": n_ok,
            "q50": float(q50), "q90": float(q90), "q99": float(q99),
            "mean_r_km": mean_r,
            "edge_mass": edge_mass,
            "poc_mass": float(raw.sum()),
            "settlement_mass": float((~alive).sum() / n_particles),
            "start_settlement_mass": float(in_settle.sum() / n_particles),
            "outside_grid_mass": float(alive_out.sum() / n_particles),
            "particles_in_grid": float(alive_in.sum() / n_particles),
            "mean_R": mean_R, "mean_G": mean_G,
            "R_zero_share": R_zero_share,
            "mean_awake_h": mean_awake,
            "moving_share": moving_share,
        }

    def finalize_poc(raw):
        p = smooth_poc(raw, sigma_cells)
        if has_settlement:
            p[settle_grid] = 0.0
        return p  # без перенормировки после маски застройки

    def behavior_shares() -> dict[str, float]:
        src = alive if alive.any() else np.ones(n_particles, dtype=bool)
        return {
            BEHAVIOR_NAMES[b]: round(float((beh[src] == b).mean()), 4)
            for b in range(len(BEHAVIOR_NAMES)) if np.any(beh[src] == b)
        }

    # При равном |Δвысоты| предпочтение прямому курсу (0°), затем ±45°:
    # на ровном месте контуринг идёт прямо, а не закручивается спиралью.
    CONTOUR_OFFSETS = (0.0, -math.pi / 4.0, math.pi / 4.0)

    def _contour_dirs(idx: np.ndarray, base_heading: np.ndarray):
        """Выбор клетки для контуринга: (best_dir, ok) из -45/0/+45° к курсу."""
        _, _, f, _ = _cell_lookup(x[idx], y[idx], radius_m, step, n)
        h = np.asarray(base_heading, dtype=np.float64)
        best_delta = np.full(idx.size, np.inf, dtype=np.float64)
        best_dir = h.copy()
        for off in CONTOUR_OFFSETS:
            ang = h + off
            dx = step * np.cos(ang)
            dy = step * np.sin(ang)
            # прибл. изменение высоты на одну клетку по локальному градиенту
            dz = np.abs(dzdx[f] * dx + dzdy[f] * dy)
            valid = (dz <= CONTOUR_ELEV_THRESHOLD_M) & (dz < best_delta)
            if np.any(valid):
                best_delta[valid] = dz[valid]
                best_dir[valid] = ang[valid]
        return best_dir, np.isfinite(best_delta)

    def _bt_targets(idx: np.ndarray):
        """Пропустить уже достигнутые точки своего следа; вернуть (ii, tx, ty)."""
        while True:
            has = bt_idx[idx] >= 0
            if not has.any():
                break
            bi = np.maximum(bt_idx[idx], 0)
            tx = trail_x[idx, bi].astype(np.float64)
            ty = trail_y[idx, bi].astype(np.float64)
            close = has & (np.hypot(tx - x[idx], ty - y[idx]) <= max(0.15 * step, 1.0))
            if not close.any():
                break
            bt_idx[idx[close]] -= 1
        has = bt_idx[idx] >= 0
        ii = idx[has]
        if not ii.size:
            return ii, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        bi = bt_idx[ii]
        return (
            ii,
            trail_x[ii, bi].astype(np.float64),
            trail_y[ii, bi].astype(np.float64),
        )

    def steer(idx: np.ndarray) -> None:
        """Повернуть курс по текущей стратегии (шум — на событие выбора курса)."""
        if idx.size == 0:
            return
        b = beh[idx]
        # random
        sel = idx[b == RANDOM]
        if sel.size:
            heading[sel] += rng.normal(0.0, RANDOM_TURN_SIGMA, sel.size)
        # direction
        sel = idx[b == DIRECTION]
        if sel.size:
            heading[sel] += rng.normal(0.0, DIRECTION_TURN_SIGMA, sel.size)
        # route: на дороге — вдоль неё, вне — к размытой плотности дорог
        sel = idx[b == ROUTE]
        if sel.size:
            _, _, f, _ = _cell_lookup(x[sel], y[sel], radius_m, step, n)
            rd_cell = rd_arr[f]
            on_road = rd_cell != 255
            h = heading[sel]
            noise = rng.normal(0.0, ROUTE_SIGMA, sel.size)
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
            heading[sel] = h
        # view: вверх по сглаженному рельефу, пока не истекло VIEW_MAX_H
        sel = idx[(b == VIEW) & (view_walk[idx] < VIEW_MAX_H - 1e-9)]
        if sel.size:
            _, _, f, _ = _cell_lookup(x[sel], y[sel], radius_m, step, n)
            attr = up_attr[f]
            h = heading[sel]
            noise = rng.normal(0.0, VIEW_SIGMA, sel.size)
            if np.any(attr):
                target = np.arctan2(up_y[f[attr]], up_x[f[attr]])
                h[attr] = _turn_to(h[attr], target, VIEW_STEER, noise[attr])
            if np.any(~attr):
                h[~attr] += rng.normal(0.0, RANDOM_TURN_SIGMA, int((~attr).sum()))
            heading[sel] = h
        # backtrack: по собственному следу (от последней точки назад)
        sel = idx[b == BACKTRACK]
        if sel.size and has_bt:
            ii, tx, ty = _bt_targets(sel)
            if ii.size:
                target = np.arctan2(ty - y[ii], tx - x[ii])
                noise = rng.normal(0.0, BACKTRACK_SIGMA, ii.size)
                heading[ii] = _turn_to(heading[ii], target, BACKTRACK_STEER, noise)
        # contour: из трёх передних клеток выбрать с минимальным |Δвысоты|
        sel = idx[b == CONTOUR]
        if sel.size:
            best_dir, ok_ct = _contour_dirs(sel, heading[sel])
            if np.any(ok_ct):
                noise = rng.normal(0.0, CONTOUR_SIGMA, int(ok_ct.sum()))
                heading[sel[ok_ct]] = best_dir[ok_ct] + noise
        heading[:] = (heading + math.pi) % (2.0 * math.pi) - math.pi

    beh_clock = 0.0
    has_decisions = decision_interval_h > 0
    next_decision = float(decision_interval_h) if has_decisions else float("inf")
    moving = np.zeros(n_particles, dtype=bool)
    t = 0.0
    for k in range(1, n_steps + 1):
        mid = t + 0.5 * dt
        night_now = False if daylight is None else (not sun.is_daytime(mid, daylight))
        allowed = (not day_only) or (not night_now)
        ws = weather.at(mid)

        # Курс на шаге dt: шум поворота начисляется один раз за шаг dt.
        if allowed:
            steer(np.flatnonzero(alive))

        rem = dt
        while rem > 1e-12:
            # Точные моменты перевыбора по часам бодрствования.
            if allowed and has_decisions:
                while beh_clock + 1e-9 >= next_decision:
                    resample_behaviors(np.flatnonzero(alive), k - 1)
                    next_decision += decision_interval_h
                to_dec = next_decision - beh_clock
            else:
                to_dec = float("inf")

            rr, cc, flat, inside = _cell_lookup(x, y, radius_m, step, n)
            view_done = (beh == VIEW) & (view_walk >= VIEW_MAX_H - 1e-9)
            bt_idle = (beh == BACKTRACK) & (bt_idx < 0)
            # Непроходимая текущая клетка (старт в воде/на крутом склоне) — не двигаться.
            cur_ok = passable[flat]
            active = alive & allowed & cur_ok & (beh != STAY) & (~view_done) & (~bt_idle)

            # contour: пересчёт по текущей клетке (без шума)
            ct_stopped = np.zeros(n_particles, dtype=bool)
            idx = np.flatnonzero(active & (beh == CONTOUR))
            if idx.size:
                best_dir, ok_ct = _contour_dirs(idx, heading[idx])
                heading[idx[ok_ct]] = best_dir[ok_ct]
                ct_stopped[idx[~ok_ct]] = True

            # backtrack: направление на ближайшую недостигнутую точку следа
            idx = np.flatnonzero(active & (beh == BACKTRACK))
            if idx.size and has_bt:
                ii, tx, ty = _bt_targets(idx)
                if ii.size:
                    target = np.arctan2(ty - y[ii], tx - x[ii])
                    heading[ii] = _turn_to(heading[ii], target, BACKTRACK_STEER, 0.0)
            heading[:] = (heading + math.pi) % (2.0 * math.pi) - math.pi

            moving = active & ~ct_stopped
            cos_h = np.cos(heading)
            sin_h = np.sin(heading)

            # --- Скорость по местности текущей клетки ---
            slope = np.clip(dzdx[flat] * cos_h + dzdy[flat] * sin_h, -1.0, 1.0)
            c_base = c_night if (night_now and c_night is not None) else c_day
            c = c_base[flat].astype(np.float64)
            is_road = rd_arr[flat] != 255
            if np.any(is_road):
                ir = np.flatnonzero(is_road)
                ori = _heading_orient(heading[ir])
                aligned_r = rd_arr[flat[ir]] == ori
                if np.any(aligned_r):
                    road_c = movement.ROAD_C_NIGHT if night_now else movement.ROAD_C_DAY
                    c[ir[aligned_r]] = road_c
            v_kmh = fatigue.terrain_speed_kmh(slope, c, 1.0) * speed_k
            v_ms = np.maximum(v_kmh, 0.0) / 3.6

            # Подшаг: не более 0.5 клетки пути и не дальше точного момента решения.
            v_max = float(v_ms[moving].max()) if moving.any() else 0.0
            tau_cell = (0.5 * step / v_max) / 3600.0 if v_max > 1e-9 else rem
            tau = min(rem, tau_cell, to_dec)
            if tau <= 1e-12:
                tau = min(rem, 1e-9)

            # --- Усталость/погода/G за подшаг ---
            out = fatigue.advance(
                R=R, G=G, awake_h=awake, moving=moving,
                v_terrain_ms=v_ms, slope=slope, eta_cover=eta_arr[flat],
                sample=ws, dt_h=tau,
                p_lim_base=p_lim_base, mass_kg=mass, load_kg=load,
                w_prime_j=w_prime, e_glycogen_j=e_glyc,
                protected=bool(prof.weather_protection), is_night=night_now,
            )
            R, G, awake = out["R"], out["G"], out["awake_h"]
            dist = np.where(moving, out["dist_m"], 0.0)
            if has_bt:
                # не перешагивать точку своего следа
                bt_act = moving & (beh == BACKTRACK) & (bt_idx >= 0)
                if bt_act.any():
                    ii = np.flatnonzero(bt_act)
                    bi = bt_idx[ii]
                    rem_bt = np.hypot(trail_x[ii, bi] - x[ii], trail_y[ii, bi] - y[ii])
                    dist[ii] = np.minimum(dist[ii], rem_bt)
            view_walk = view_walk + np.where(moving & (beh == VIEW), tau, 0.0)

            # --- Перемещение (dist <= 0.5 клетки, одна проверка клетки) ---
            dist_pos = dist > 0.0
            xn = x + dist * cos_h
            yn = y + dist * sin_h
            col = np.floor((xn + radius_m) / step).astype(np.int64)
            row = np.floor((radius_m - yn) / step).astype(np.int64)
            ok_in = (col >= 0) & (col < n) & (row >= 0) & (row < n)
            cc2 = np.clip(col, 0, n - 1)
            rr2 = np.clip(row, 0, n - 1)
            cell = rr2 * n + cc2
            ok = ok_in & passable[cell]
            # Вход в жилую зону: частица вышла к жилью и снимается с POC.
            hit = alive & moving & dist_pos & ok & absorb[cell]
            if hit.any():
                alive[hit] = False
            good = alive & moving & dist_pos & ok
            x = np.where(good, xn, x)
            y = np.where(good, yn, y)
            blocked = alive & moving & dist_pos & ~ok
            if blocked.any():
                # Барьер: остаёмся в последней валидной точке, сразу перевыбираем
                # поведение и продолжаем оставшееся время подшага/шага.
                resample_behaviors(np.flatnonzero(blocked), k - 1)

            if has_bt:
                done_idx = np.flatnonzero(alive & (beh == BACKTRACK) & (bt_idx >= 0))
                if done_idx.size:
                    bi = bt_idx[done_idx]
                    d = np.hypot(
                        trail_x[done_idx, bi] - x[done_idx],
                        trail_y[done_idx, bi] - y[done_idx],
                    )
                    near = d <= max(0.15 * step, 1.0)
                    if np.any(near):
                        bt_idx[done_idx[near]] -= 1

            t += tau
            rem -= tau
            if allowed and has_decisions:
                beh_clock += tau

        if has_bt:
            trail_x[:, k] = x
            trail_y[:, k] = y

        # --- 5. Срезы POC ---
        if k in step_to_times:
            st = state_stats(moving)
            poc_s = finalize_poc(st["raw"])
            areas = region_areas(poc_s, cell_area_km2)
            for tt in step_to_times[k]:
                recorded.append({
                    "t_h": round(float(tt), 3),
                    "r50_km": round(st["q50"], 3),
                    "r90_km": round(st["q90"], 3),
                    "r99_km": round(st["q99"], 3),
                    "area50_km2": round(areas[0.5], 3),
                    "area90_km2": round(areas[0.9], 3),
                    "area99_km2": round(areas[0.99], 3),
                    "poc_mass": round(st["poc_mass"], 5),
                    "settlement_mass": round(st["settlement_mass"], 5),
                    "start_settlement_mass": round(st["start_settlement_mass"], 5),
                    "outside_grid_mass": round(st["outside_grid_mass"], 5),
                    "edge_mass": round(st["edge_mass"], 5),
                    "mean_R": round(st["mean_R"], 4),
                    "mean_G": round(st["mean_G"], 4),
                    "R_zero_share": round(st["R_zero_share"], 4),
                    "mean_awake_h": round(st["mean_awake_h"], 2),
                    "moving_share": round(st["moving_share"], 4),
                    "behaviors": behavior_shares(),
                })
                recorded_pocs.append(poc_s.copy())

    # --- Итоговые метрики (те же правила учёта массы, что и в срезах) ---
    st_end = state_stats(moving)
    poc_raw = st_end["raw"]
    poc_s = finalize_poc(poc_raw)
    areas = region_areas(poc_s, cell_area_km2)
    alive_n = st_end["n_alive"]
    beh_counts = behavior_shares()

    night_at_T = daylight is not None and (not sun.is_daytime(horizon_h, daylight))
    moving_at_T = 0.0 if (day_only and night_at_T) else float(st_end["moving_share"])
    metrics = {
        "n_particles": int(n_particles),
        "particles_in_grid": round(st_end["particles_in_grid"], 5),
        "poc_mass": round(st_end["poc_mass"], 5),
        "poc_map_mass": round(float(poc_s.sum()), 5),
        "edge_mass": round(st_end["edge_mass"], 5),
        "settlement_mass": round(st_end["settlement_mass"], 5),
        "start_settlement_mass": round(st_end["start_settlement_mass"], 5),
        "outside_grid_mass": round(st_end["outside_grid_mass"], 5),
        "absorbed_particles": int(n_particles - alive_n),
        "r50_km": round(st_end["q50"], 3),
        "r90_km": round(st_end["q90"], 3),
        "r99_km": round(st_end["q99"], 3),
        "mean_r_km": round(st_end["mean_r_km"], 3),
        "area50_km2": round(areas[0.5], 3),
        "area90_km2": round(areas[0.9], 3),
        "area99_km2": round(areas[0.99], 3),
        "area90_eff_km": round(math.sqrt(areas[0.9] / math.pi), 3),
        "mean_R": round(st_end["mean_R"], 4),
        "mean_G": round(st_end["mean_G"], 4),
        "R_zero_share": round(st_end["R_zero_share"], 4),
        "mean_awake_h": round(st_end["mean_awake_h"], 2),
        "moving_share_at_T": round(moving_at_T, 4),
        "behaviors": beh_counts,
    }
    hyp_out = [
        {
            "name": names[h],
            "weight": round(float(hyp_w[h]), 6),
            "behavior_weights": [round(float(x), 4) for x in hyp_matrix[h]],
            "n_particles": int(counts[h]),
        }
        for h in range(len(names))
    ] if hypotheses is not None else []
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
        "hypotheses": hyp_out,
        "decision_interval_h": float(decision_interval_h),
    }
