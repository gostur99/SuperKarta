"""Morris screening чувствительности параметров «СуперКарты» (воспроизводимо).

Зачем: не подгонять все параметры реестра, а отобрать те, что реально влияют
на метрики POC в сценарных условиях. Стенд синтетический (не DEM/WorldCover):
сетка 160×160, радиус 40 км, частицы 800 (если не задано иначе), seed
частиц 42, 4 уровня Морриса (Δ = 2/3). Результаты — чувствительность
модели, а не валидация на реальных инцидентах.

Сценарии (по умолчанию):
  S1 день            T=12 ч, 800 частиц, r=12 траекторий
  S2 зима-ночь       T=24 ч, 800 частиц, r=10
  S3 жара            T=24 ч, 600 частиц, r=12
  S4 backtrack+contour T=12 ч, 800 частиц, r=12
  S5 лес             T=12 ч, 800 частиц, r=8
Сид генератора дизайна для сценария k: 1042 + 1000*k (1042…5042).

По умолчанию в скрининг входят все параметры реестра, кроме health_*
(они неактивны без заданной патологии; проверяются отдельным OAT) и
simulate.default_dt_h (численный шаг, а не коэффициент модели). Для
simulate.decision_interval_h диапазон ограничен [0, T] сценария: значения
0 и ≥ T эквивалентны (промежуточных перевыборов поведения нет).

Примеры:
  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\morris_screening.py --quick
  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\morris_screening.py --scenarios S1,S4
  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\morris_screening.py --params simulate.route_steer,fatigue.g_floor
  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\morris_screening.py --output data\\morris.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import config  # noqa: E402
import model_params  # noqa: E402
import movement  # noqa: E402
import profile  # noqa: E402
import simulate  # noqa: E402
import terrain  # noqa: E402
import weather  # noqa: E402

TZ3 = timezone(timedelta(hours=3))
LEVELS = 4
DELTA = LEVELS / (2.0 * (LEVELS - 1))       # 2/3
GRID_STEP = 1.0 / (LEVELS - 1)              # 1/3

GRID_N = 160
RADIUS_KM = 40.0
PARTICLES = 800
SIM_SEED = 42

METRICS = ("r50_km", "r90_km", "mean_r_km", "area90_km2", "mean_R", "mean_G")
PRIMARY_METRIC = "r90_km"

SKIP_PREFIXES = ("profile.health_",)
SKIP_KEYS = {"simulate.default_dt_h"}

CLASS_IDS = np.array(sorted(movement.COVER_TABLE), dtype=np.int64)
_CLASS_POS = {int(cid): i for i, cid in enumerate(CLASS_IDS)}


def _summer(hour: int, day: int = 21) -> datetime:
    return datetime(2026, 6, day, hour, 0, tzinfo=TZ3)


SCENARIOS: list[dict] = [
    {
        "id": "S1", "label": "день",
        "hours": 12.0, "particles": 800, "trajectories": 12,
        "seed": 1042, "day_only": True, "start_dt": _summer(9),
        "forest_share": 0.25, "weather": dict(temp_c=18.0, wind_kmh=3.0, humidity_pct=60.0),
    },
    {
        "id": "S2", "label": "зима-ночь",
        "hours": 24.0, "particles": 800, "trajectories": 10,
        "seed": 2042, "day_only": False,
        "start_dt": datetime(2026, 12, 21, 18, 0, tzinfo=TZ3),
        "forest_share": 0.35,
        "weather": dict(temp_c=-18.0, wind_kmh=12.0, humidity_pct=70.0,
                        snowfall_cm_h=2.0, snow_depth_m=0.30),
    },
    {
        "id": "S3", "label": "жара",
        "hours": 24.0, "particles": 600, "trajectories": 12,
        "seed": 3042, "day_only": True, "start_dt": _summer(9, day=15),
        "forest_share": 0.20, "weather": dict(temp_c=32.0, wind_kmh=4.0, humidity_pct=35.0),
    },
    {
        "id": "S4", "label": "backtrack+contour",
        "hours": 12.0, "particles": 800, "trajectories": 12,
        "seed": 4042, "day_only": True, "start_dt": _summer(10),
        "forest_share": 0.45,
        "behavior_weights": [0.055, 0.30, 0.50, 0.003, 0.01, 0.07, 0.062],
        "weather": dict(temp_c=12.0, wind_kmh=5.0, humidity_pct=65.0),
    },
    {
        "id": "S5", "label": "лес",
        "hours": 12.0, "particles": 800, "trajectories": 8,
        "seed": 5042, "day_only": True, "start_dt": _summer(9),
        "forest_share": 0.85, "weather": dict(temp_c=6.0, wind_kmh=4.0, humidity_pct=70.0),
    },
]


def default_param_keys() -> list[str]:
    return [
        s.key for s in model_params.SPECS
        if s.key not in SKIP_KEYS
        and not any(s.key.startswith(p) for p in SKIP_PREFIXES)
    ]


def scenario_trajectories(sc: dict, override: int | None = None) -> int:
    return int(override if override is not None else sc["trajectories"])


def morris_design(k: int, r: int, rng: np.random.Generator,
                  levels: int = LEVELS) -> list[list[np.ndarray]]:
    """r траекторий Морриса в нормированном кубе [0,1]^k.

    Каждая траектория — k+1 точка; за шаг меняется ровно один параметр на ±Δ.
    Стартовая точка выбирается из сетки {0, 1/(p-1), …, 1-Δ}; направление
    случайно, поэтому все точки остаются в [0,1].
    """
    if levels % 2 != 0 or levels < 2:
        raise ValueError("levels должно быть чётным >= 2")
    delta = levels / (2.0 * (levels - 1))
    step = 1.0 / (levels - 1)
    grid = []
    v = 0.0
    while v <= 1.0 - delta + 1e-12:
        grid.append(round(v, 12))
        v += step
    trajectories: list[list[np.ndarray]] = []
    for _ in range(r):
        base = rng.choice(grid, size=k)
        signs = rng.choice([-1.0, 1.0], size=k)
        perm = rng.permutation(k)
        state = np.where(signs > 0, base, base + delta)
        traj = [state.copy()]
        for idx in perm:
            state = state.copy()
            state[idx] += signs[idx] * delta
            # Защита от накопленной погрешности.
            state[idx] = min(1.0, max(0.0, float(state[idx])))
            traj.append(state)
        trajectories.append(traj)
    return trajectories


def _cover_fractions(n: int, forest_share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Детерминированная мозаика классов WorldCover + полоса воды с разными долями.

    Возвращает (fractions [n_classes,n,n], water_wide_frac, water_narrow_frac).
    """
    ii, jj = np.mgrid[0:n, 0:n]
    block = 20
    cls_idx = ((ii // block) * 3 + (jj // block) * 5) % len(CLASS_IDS)
    dominant = CLASS_IDS[cls_idx]
    if forest_share > 0:
        convert = np.isin(dominant, [20, 30, 40, 60, 70, 100])
        keep_open = ((ii * 7 + jj * 3) % 10) < int(round((1.0 - forest_share) * 10))
        dominant = np.where(convert & ~keep_open, 10, dominant)
    fractions = np.zeros((len(CLASS_IDS), n, n), dtype=np.float32)
    for cid, pos in _CLASS_POS.items():
        fractions[pos] = (dominant == cid)
    wide_frac = np.zeros((n, n), dtype=np.float32)
    narrow_frac = np.zeros((n, n), dtype=np.float32)

    # Горизонтальная полоса воды с переменной долей в клетке: пороги water_*_frac
    # меняют классификацию этих клеток (широкая — барьер, узкая — штраф).
    r0, r1 = n // 2 - 28, n // 2 - 25
    w_vals = np.zeros(n, dtype=np.float32)
    w_vals[:40] = 0.12
    w_vals[40:80] = 0.35
    w_vals[80:120] = 0.06
    w_vals[120:] = 0.02
    grass_pos = _CLASS_POS[30]
    water_pos = _CLASS_POS[80]
    fractions[:, r0:r1, :] = 0.0
    fractions[grass_pos, r0:r1, :] = 1.0 - w_vals[None, :]
    fractions[water_pos, r0:r1, :] = w_vals[None, :]
    wide_frac[r0:r1, :] = 0.85 * w_vals[None, :]
    narrow_frac[r0:r1, :] = 0.15 * w_vals[None, :]
    return fractions, wide_frac, narrow_frac


def _build_landscape(sc: dict, n: int, radius_km: float) -> dict:
    """Статичные поля синтетического ландшафта (без параметров реестра)."""
    fractions, wide_frac, narrow_frac = _cover_fractions(n, float(sc.get("forest_share", 0.0)))
    ii, jj = np.mgrid[0:n, 0:n]
    # Пологий рельеф + крутой уступ (активирует barrier max_slope_deg).
    x = (jj + 0.5) * (2.0 * radius_km / n)
    y = (ii + 0.5) * (2.0 * radius_km / n)
    elevation = (300.0 + 60.0 * np.sin(x / 9.0) * np.cos(y / 11.0)
                 + 25.0 * np.sin((x + y) / 5.0)).astype(np.float32)
    ridge_row = int(n * 0.77)
    elevation[ridge_row:, :] += np.float32(1200.0)

    road_dir = np.full((n, n), 255, dtype=np.uint8)
    road_row = n // 2
    road_dir[road_row, n // 5: n - n // 5] = terrain.orient_code(1.0, 0.0)
    river = np.zeros((n, n), dtype=bool)
    river[:, int(n * 0.72)] = True          # пересекает дорогу
    river[:, int(n * 0.25)] = True
    ford = np.zeros((n, n), dtype=bool)
    ford[road_row, int(n * 0.72)] = True
    bridge = np.zeros((n, n), dtype=bool)
    bridge[road_row, int(n * 0.25)] = True
    return {
        "fractions": fractions,
        "wide_frac": wide_frac,
        "narrow_frac": narrow_frac,
        "class_ids": CLASS_IDS.copy(),
        "elevation": elevation,
        "road_dir": road_dir,
        "river": river,
        "ford": ford,
        "bridge": bridge,
        "step_m": 2.0 * radius_km * 1000.0 / n,
        "start_cell": (road_row, n // 2),
    }


def _make_weather(sc: dict) -> weather.WeatherSeries:
    w = dict(sc["weather"])
    temp = float(w.get("temp_c", 10.0))
    wind = float(w.get("wind_kmh", 0.0))
    hum = float(w.get("humidity_pct", 60.0))
    sample = weather.WeatherSample(
        temp_c=temp,
        apparent_c=weather.apparent_temperature_c(temp, wind, hum),
        precip_mm_h=float(w.get("precip_mm_h", 0.0)),
        snowfall_cm_h=float(w.get("snowfall_cm_h", 0.0)),
        snow_depth_m=float(w.get("snow_depth_m", 0.0)),
        wind_kmh=wind,
        cloud_pct=float(w.get("cloud_pct", 50.0)),
        humidity_pct=hum,
        code=int(w.get("code", 0)),
    )
    return weather.manual_series(sample, float(sc["hours"]))


def _evaluate(sc: dict, land: dict, *, particles: int, seed: int,
              radius_km: float) -> dict:
    """Один прогон simulate_poc с текущими (возможно, override) параметрами."""
    c_day, _, _ = movement.cover_costs(land["fractions"], land["class_ids"], False)
    c_night, _, _ = movement.cover_costs(land["fractions"], land["class_ids"], True)
    eta = movement.cover_eta(land["fractions"], land["class_ids"])
    water_wide = land["wide_frac"] >= float(config.WATER_WIDE_FRAC)
    water_narrow = land["narrow_frac"] >= float(config.WATER_NARROW_FRAC)
    n = int(land["elevation"].shape[0])
    ter = terrain.prepare_terrain(
        land["elevation"], c_day, c_night,
        land["road_dir"], land["river"], land["ford"], land["bridge"],
        eta=eta, water_wide=water_wide, water_narrow=water_narrow,
        radius_m=radius_km * 1000.0, start_cell=land["start_cell"],
    )
    w = _make_weather(sc)
    prof = profile.Profile().validate()
    res = simulate.simulate_poc(
        ter, lat0=61.67, lon0=50.82, radius_km=radius_km,
        horizon_h=float(sc["hours"]), profile=prof, weather=w,
        start_dt=sc["start_dt"], day_only=bool(sc["day_only"]),
        n_particles=int(particles), seed=int(seed),
        behavior_weights=sc.get("behavior_weights"),
        snapshot_hours=None,
        decision_interval_h=None,   # читает simulate.DEFAULT_DECISION_INTERVAL_H
    )
    m = res["metrics"]
    return {k: float(m[k]) for k in METRICS}


def _bounds_for(key: str, sc: dict) -> tuple[float, float]:
    spec = model_params.BY_KEY[key]
    lo, hi = float(spec.min), float(spec.max)
    if key == "simulate.decision_interval_h":
        hi = min(hi, float(sc["hours"]))
    return lo, hi


def _point_overrides(keys: list[str], x: np.ndarray, sc: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, xi in zip(keys, x):
        lo, hi = _bounds_for(key, sc)
        out[key] = lo + float(xi) * (hi - lo)
    return out


_WORKER: dict = {}


def _worker_init(sc: dict, land: dict, particles: int, seed: int, radius_km: float) -> None:
    _WORKER.update({
        "sc": sc, "land": land, "particles": int(particles),
        "seed": int(seed), "radius_km": float(radius_km),
    })


def _worker_eval(overrides: dict) -> dict:
    w = _WORKER
    with model_params.apply_overrides(overrides):
        return _evaluate(
            w["sc"], w["land"], particles=w["particles"], seed=w["seed"],
            radius_km=w["radius_km"])


def _summary_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mu_star": float(np.mean(np.abs(arr))),
        "mu": float(np.mean(arr)),
        "sigma": float(np.std(arr)),
        "n": int(arr.size),
    }


def run_scenario(sc: dict, keys: list[str], *, n: int, radius_km: float,
                 particles: int | None = None, trajectories: int | None = None,
                 sim_seed: int = SIM_SEED, progress=None, workers: int = 1) -> dict:
    k = len(keys)
    r = scenario_trajectories(sc, trajectories)
    p = int(particles if particles is not None else sc["particles"])
    land = _build_landscape(sc, n, radius_km)
    rng = np.random.default_rng(int(sc["seed"]))
    design = morris_design(k, r, rng)

    # База — значения по умолчанию при том же seed частиц.
    base_metrics = _evaluate(sc, land, particles=p, seed=sim_seed, radius_km=radius_km)
    base_abs = {m: abs(base_metrics[m]) for m in METRICS}

    def norm(metrics: dict[str, float]) -> dict[str, float]:
        return {
            m: (metrics[m] / base_abs[m]) if base_abs[m] > 1e-9 else 0.0
            for m in METRICS
        }

    effects: dict[str, dict[str, list[float]]] = {
        key: {m: [] for m in METRICS} for key in keys
    }
    total_runs = r * (k + 1)
    done = 0
    jobs: list[tuple[int, int, dict]] = []
    for ti, tr in enumerate(design):
        for si, x in enumerate(tr):
            jobs.append((ti, si, _point_overrides(keys, x, sc)))

    if workers and workers > 1:
        prepared: list[list[dict | None]] = [
            [None] * (k + 1) for _ in design
        ]
        with ProcessPoolExecutor(
            max_workers=int(workers), initializer=_worker_init,
            initargs=(sc, land, p, sim_seed, radius_km),
        ) as ex:
            futures = {ex.submit(_worker_eval, ov): (ti, si) for ti, si, ov in jobs}
            for fut in list(futures):
                ti, si = futures[fut]
                prepared[ti][si] = norm(fut.result())
                done += 1
                if progress and (done % max(1, total_runs // 20) == 0 or done == total_runs):
                    progress(f"  {sc['id']}: {done}/{total_runs}")
        all_ys = prepared
    else:
        all_ys = []
        for tr in design:
            ys = []
            for x in tr:
                ov = _point_overrides(keys, x, sc)
                with model_params.apply_overrides(ov):
                    metrics = _evaluate(sc, land, particles=p, seed=sim_seed,
                                        radius_km=radius_km)
                ys.append(norm(metrics))
                done += 1
                if progress and (done % max(1, total_runs // 20) == 0 or done == total_runs):
                    progress(f"  {sc['id']}: {done}/{total_runs}")
            all_ys.append(ys)

    # Каждый шаг траектории меняет ровно один параметр: восстанавливаем,
    # какой именно, по разности нормированных векторов.
    for tr, ys in zip(design, all_ys):
        for step in range(1, k + 1):
            diff = tr[step] - tr[step - 1]
            changed = int(np.argmax(np.abs(diff)))
            for m in METRICS:
                dy = ys[step][m] - ys[step - 1][m]
                effects[keys[changed]][m].append(dy / DELTA)

    summary = {
        key: {m: _summary_stats(effects[key][m]) for m in METRICS}
        for key in keys
    }
    ranking = sorted(
        keys,
        key=lambda key: summary[key][PRIMARY_METRIC]["mu_star"],
        reverse=True,
    )
    return {
        "id": sc["id"],
        "label": sc["label"],
        "protocol": {
            "hours": sc["hours"], "particles": p, "trajectories": r,
            "seed": int(sc["seed"]), "sim_seed": int(sim_seed),
            "day_only": bool(sc["day_only"]),
            "behavior_weights": sc.get("behavior_weights"),
            "weather": sc["weather"],
            "forest_share": sc.get("forest_share", 0.0),
        },
        "baseline": base_metrics,
        "summary": summary,
        "ranking": ranking,
    }


def aggregate_scenarios(results: dict[str, dict]) -> dict[str, dict]:
    """Средние μ* по сценариям (для ранжирования чувствительных параметров)."""
    keys: list[str] = []
    for res in results.values():
        for key in res["summary"]:
            if key not in keys:
                keys.append(key)
    agg: dict[str, dict] = {}
    for key in keys:
        row: dict[str, float] = {}
        scen = [res for res in results.values() if key in res["summary"]]
        for m in METRICS:
            vals = [res["summary"][key][m]["mu_star"] for res in scen]
            row[f"mu_star_{m}"] = float(np.mean(vals)) if vals else 0.0
        row["n_scenarios"] = len(scen)
        agg[key] = row
    return dict(sorted(
        agg.items(), key=lambda kv: kv[1][f"mu_star_{PRIMARY_METRIC}"], reverse=True
    ))


def _print_summary(report: dict, top: int) -> None:
    agg = report["aggregate"]
    print(f"Параметров: {len(agg)}; сценариев: {len(report['scenarios'])}; "
          f"метрика: {PRIMARY_METRIC} (относительное изменение за полный диапазон).")
    print(f"\nТоп-{top} по среднему μ* ({PRIMARY_METRIC}):")
    for key, row in list(agg.items())[:top]:
        print(f"  {key:40s} μ*={row[f'mu_star_{PRIMARY_METRIC}']:.4f} "
              f"area90={row['mu_star_area90_km2']:.4f} "
              f"R={row['mu_star_mean_R']:.4f} G={row['mu_star_mean_G']:.4f}")
    print("\nПо сценариям (топ-5):")
    for sid, res in report["scenarios"].items():
        base = res["baseline"]
        print(f"  {sid} ({res['label']}): T={res['protocol']['hours']:g} ч, "
              f"r50={base['r50_km']:.2f} км, r90={base['r90_km']:.2f} км, "
              f"area90={base['area90_km2']:.1f} км², mean_R={base['mean_R']:.3f}, "
              f"mean_G={base['mean_G']:.3f}")
        for key in res["ranking"][:5]:
            s = res["summary"][key][PRIMARY_METRIC]
            print(f"      {key:40s} μ*={s['mu_star']:.4f} μ={s['mu']:+.4f} σ={s['sigma']:.4f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Morris screening параметров (синтетика)")
    ap.add_argument("--scenarios", type=str, default=None,
                    help="список id через запятую (по умолчанию все S1..S5)")
    ap.add_argument("--params", type=str, default=None,
                    help="ключи через запятую или файл со списком (по одному в строке); "
                         "по умолчанию все параметры реестра, кроме health_* и default_dt_h")
    ap.add_argument("--trajectories", type=int, default=None,
                    help="переопределить число траекторий Морриса во всех сценариях")
    ap.add_argument("--particles", type=int, default=None,
                    help="переопределить число частиц во всех сценариях")
    ap.add_argument("--grid", type=int, default=GRID_N)
    ap.add_argument("--radius-km", type=float, default=RADIUS_KM)
    ap.add_argument("--seed", type=int, default=SIM_SEED, help="seed частиц")
    ap.add_argument("--workers", type=int, default=1,
                    help="число процессов для параллельных прогонов (1 — последовательно)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--quick", action="store_true",
                    help="быстрый дымовой прогон: S1, 2 траектории, 300 частиц")
    ap.add_argument("--output", type=str, default=None,
                    help="куда сохранить JSON (по умолчанию не сохранять)")
    args = ap.parse_args(argv)

    all_scenarios = {sc["id"]: sc for sc in SCENARIOS}
    if args.quick:
        scen_ids = ["S1"]
        args.trajectories = args.trajectories or 2
        args.particles = args.particles or 300
    elif args.scenarios:
        scen_ids = [s.strip().upper() for s in args.scenarios.split(",") if s.strip()]
    else:
        scen_ids = list(all_scenarios)
    unknown_sc = [s for s in scen_ids if s not in all_scenarios]
    if unknown_sc:
        ap.error(f"неизвестные сценарии: {', '.join(unknown_sc)}")

    if args.params:
        p = Path(args.params)
        if p.is_file():
            keys = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.strip().startswith("#")]
        else:
            keys = [x.strip() for x in args.params.split(",") if x.strip()]
    else:
        keys = default_param_keys()
    bad = [k for k in keys if k not in model_params.BY_KEY]
    if bad:
        ap.error(f"неизвестные параметры: {', '.join(bad)}")
    if not keys:
        ap.error("пустой список параметров")

    t0 = time.perf_counter()

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    results: dict[str, dict] = {}
    for sid in scen_ids:
        sc = all_scenarios[sid]
        progress(f"{sid} ({sc['label']}): T={sc['hours']:g} ч, "
                 f"k={len(keys)}, r={scenario_trajectories(sc, args.trajectories)}")
        results[sid] = run_scenario(
            sc, keys, n=args.grid, radius_km=args.radius_km,
            particles=args.particles, trajectories=args.trajectories,
            sim_seed=args.seed, progress=progress, workers=args.workers,
        )

    report = {
        "protocol": {
            "algorithm_version": model_params.ALGORITHM_VERSION,
            "grid": args.grid,
            "radius_km": args.radius_km,
            "levels": LEVELS,
            "delta": DELTA,
            "particles_default": args.particles or PARTICLES,
            "sim_seed": args.seed,
            "workers": int(args.workers),
            "primary_metric": PRIMARY_METRIC,
            "metrics": list(METRICS),
            "params": keys,
            "parameter_ranges": {
                k: {
                    "min": _bounds_for(k, all_scenarios[scen_ids[0]])[0],
                    "max": _bounds_for(k, all_scenarios[scen_ids[0]])[1],
                    "default": model_params.BY_KEY[k].default,
                    "status": model_params.BY_KEY[k].status,
                } for k in keys
            },
            "note": (
                "Синтетический ландшафт 160×160, R=40 км: не DEM/WorldCover. "
                "Эффекты — элементарные эффекты Морриса для относительного изменения "
                "метрик POC; это отбор чувствительных параметров, а не валидация."
            ),
            "elapsed_s": None,
        },
        "scenarios": results,
        "aggregate": aggregate_scenarios(results),
    }
    report["protocol"]["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _print_summary(report, args.top)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nОтчёт: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
