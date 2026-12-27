"""Ограниченная калибровка модели на Hashimoto 2022 (бенчмарк, не внешняя валидация).

Протокол:
* 65 инцидентов, R=30 км, сетка 96, погода нейтральная, профиль по умолчанию.
* Детерминированное разбиение 45 train / 20 holdout (seed 2026).
* Меняются только чувствительные параметры из Morris (не все 94), по одному
  в координатном спуске; целевая метрика — среднее energy distance (км) по
  горизонтам T=12 и T=24 ч на train (меньше — лучше).
* Итог проверяется на отложенных 20 случаях и на всех 65.
* Это подгонка к публичному бенчмарку без времени находки; внешняя валидность
  не подтверждается, коэффициенты не становятся «калиброванной вероятностью».

Пример:
  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\calibrate_hiker.py --workers 6 --passes 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model_params  # noqa: E402
import validation  # noqa: E402

_DEFAULT_CACHE = (
    "data/validation/hashimoto2022/bundles_r30_g96"
)
_DEFAULT_OUTPUT = "data/validation/hashimoto2022/calibration_report.json"

PARAM_ORDER = [
    "simulate.route_sigma",
    "simulate.direction_turn_sigma",
    "fatigue.g_floor",
    "simulate.route_steer",
    "profile.sustainable_fraction",
]

PARAM_GRID = {
    "simulate.route_sigma": [0.0, 0.04, 0.08, 0.16, 0.32, 0.5],
    "simulate.direction_turn_sigma": [0.0, 0.015, 0.03, 0.06, 0.12, 0.25],
    "fatigue.g_floor": [0.1, 0.2, 0.35, 0.5, 0.7, 1.0],
    "simulate.route_steer": [0.0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "profile.sustainable_fraction": [0.2, 0.3, 0.45, 0.6, 0.8],
}

_ROWS: dict[int, dict] = {}
_BUNDLES: dict[int, dict] = {}


def _worker_init(rows: list[dict], cache_dir: str, radius_km: float, n: int) -> None:
    _ROWS.clear()
    _BUNDLES.clear()
    for row in rows:
        idx = int(row["incident_index"])
        _ROWS[idx] = row
        _BUNDLES[idx] = validation.prepare_model_bundle(
            row, radius_km=radius_km, n=n, cache_dir=cache_dir)


def _worker_case(task: tuple[int, float, dict, int, int]) -> dict:
    idx, horizon, overrides, particles, seed = task
    row = _ROWS[int(idx)]
    bundle = _BUNDLES[int(idx)]
    with model_params.apply_overrides(overrides):
        res = validation.simulate_model_bundle(
            bundle, float(horizon), n_particles=int(particles), seed=int(seed))
    ev = validation.evaluate_prediction(
        res["poc"], res["radius_km"],
        row["ipp_lat"], row["ipp_lon"], row["find_lat"], row["find_lon"],
        q=0.9, max_samples=500, seed=int(row["incident_index"]),
    )
    return {
        "incident_index": int(idx),
        "horizon": float(horizon),
        "edges": bool(res["edges"]),
        **ev,
    }


def _compact(agg: dict) -> dict:
    keys = (
        "n_cases", "n_scored", "mean_energy_distance_km",
        "median_energy_distance_km", "mean_jaccard", "hit_rate", "edge_rate",
    )
    return {k: agg[k] for k in keys}


def _score_rows(results: list[dict]) -> dict:
    all_cases = []
    by_h: dict[float, list[dict]] = {}
    for r in results:
        case = {"incident_index": r["incident_index"], "edges": r["edges"]}
        case.update({k: v for k, v in r.items()
                     if k not in ("incident_index", "horizon", "edges")})
        all_cases.append(case)
        by_h.setdefault(float(r["horizon"]), []).append(case)
    return {
        "all": _compact(validation.aggregate_scores(all_cases)),
        "by_horizon": {
            f"T={h:g}h": _compact(validation.aggregate_scores(cases))
            for h, cases in sorted(by_h.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ограниченная калибровка на Hashimoto 2022")
    ap.add_argument("--cache-dir", default=_DEFAULT_CACHE,
                    help="папка с pickle-bundle (validate_hiker.py --bundle-cache)")
    ap.add_argument("--radius-km", type=float, default=30.0)
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--particles", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--horizons", type=str, default="12,24")
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--train-size", type=int, default=45)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--output", default=_DEFAULT_OUTPUT)
    args = ap.parse_args(argv)

    import numpy as np

    rows = validation.load_incidents()
    indices = [int(r["incident_index"]) for r in rows]
    rng = np.random.default_rng(args.split_seed)
    perm = rng.permutation(len(rows))
    train_set = {indices[i] for i in perm[:args.train_size]}
    holdout_set = set(indices) - train_set
    horizons = [float(x) for x in args.horizons.split(",") if x.strip()]
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_dir() or not list(cache_dir.glob("*.pkl")):
        print(f"Нет bundle-кэша: {cache_dir}. Сначала запустите "
              "validate_hiker.py --prefetch.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    result_cache: dict[tuple, dict] = {}
    trials: list[dict] = []

    with ProcessPoolExecutor(
        max_workers=int(args.workers), initializer=_worker_init,
        initargs=(rows, str(cache_dir), args.radius_km, args.grid),
    ) as ex:
        def evaluate(overrides: dict, use_indices: list[int]) -> dict:
            ov = model_params.validate_overrides(overrides) if overrides else {}
            key = (tuple(sorted(ov.items())),
                   tuple(sorted(int(i) for i in use_indices)),
                   tuple(sorted(horizons)))
            if key in result_cache:
                return result_cache[key]
            tasks = [
                (int(idx), float(h), ov, int(args.particles), int(args.seed))
                for idx in use_indices for h in horizons
            ]
            results = list(ex.map(_worker_case, tasks))
            score = _score_rows(results)
            result_cache[key] = score
            return score

        def trial(name: str, overrides: dict, use_indices: list[int],
                  phase: str) -> dict:
            score = evaluate(overrides, use_indices)
            rec = {
                "name": name, "phase": phase,
                "overrides": dict(overrides),
                "n_cases": len(use_indices),
                "summary": score,
            }
            trials.append(rec)
            ed = score["all"]["mean_energy_distance_km"]
            hit = score["all"]["hit_rate"]
            print(f"[{len(trials):03d}] {phase:8s} {name:38s} "
                  f"ED={ed:6.3f} hit={hit:5.3f} overrides={overrides}",
                  file=sys.stderr, flush=True)
            return score

        train_indices = sorted(train_set)
        holdout_indices = sorted(holdout_set)
        baseline_train = trial("baseline", {}, train_indices, "baseline")
        best_overrides: dict = {}
        best_score = baseline_train["all"]["mean_energy_distance_km"]

        for pass_no in range(1, int(args.passes) + 1):
            improved = False
            for key in PARAM_ORDER:
                default = float(model_params.BY_KEY[key].default)
                base_overrides = dict(best_overrides)
                base_score = evaluate(base_overrides, train_indices)["all"][
                    "mean_energy_distance_km"]
                best_val = None
                best_val_score = base_score
                for val in PARAM_GRID[key]:
                    if abs(float(val) - default) < 1e-12:
                        continue
                    cand = dict(base_overrides)
                    cand[key] = float(val)
                    score = trial(
                        f"p{pass_no}:{key}={val:g}", cand, train_indices,
                        f"pass{pass_no}")
                    ed = score["all"]["mean_energy_distance_km"]
                    if ed < best_val_score - 1e-6:
                        best_val_score = ed
                        best_val = float(val)
                if best_val is not None:
                    cand = dict(base_overrides)
                    cand[key] = best_val
                    best_overrides = cand
                    best_score = best_val_score
                    improved = True
                    print(f"  -> {key} = {best_val:g} (ED_train={best_score:.3f})",
                          file=sys.stderr, flush=True)
            if not improved:
                break

        # Финальные срезы: baseline и найденный набор на train/holdout/всех 65.
        final = {}
        for label, use_indices in (
            ("train", train_indices),
            ("holdout", holdout_indices),
            ("all", sorted(indices)),
        ):
            base_score = evaluate({}, use_indices)
            best = evaluate(best_overrides, use_indices) if best_overrides else base_score
            final[label] = {
                "n_cases": len(use_indices),
                "baseline": base_score,
                "calibrated": best,
                "delta_mean_energy_distance_km": (
                    best["all"]["mean_energy_distance_km"]
                    - base_score["all"]["mean_energy_distance_km"]
                ),
            }
            print(f"FINAL {label:7s}: baseline ED="
                  f"{base_score['all']['mean_energy_distance_km']:.3f}, "
                  f"calibrated ED={best['all']['mean_energy_distance_km']:.3f} "
                  f"(Δ={final[label]['delta_mean_energy_distance_km']:+.3f})",
                  file=sys.stderr, flush=True)

    report = {
        "protocol": {
            "algorithm_version": model_params.ALGORITHM_VERSION,
            "dataset": f"{validation.REPO}@{validation.COMMIT}",
            "n_cases": len(rows),
            "radius_km": args.radius_km,
            "grid": args.grid,
            "particles": args.particles,
            "seed": args.seed,
            "horizons_h": horizons,
            "split_seed": args.split_seed,
            "train_size": len(train_indices),
            "holdout_size": len(holdout_indices),
            "train_indices": train_indices,
            "holdout_indices": holdout_indices,
            "params": PARAM_ORDER,
            "grids": PARAM_GRID,
            "objective": "mean energy distance (km) по T=12 и T=24 на train",
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "note": (
                "Ограниченная калибровка на публичном бенчмарке Hashimoto 2022 "
                "(без времени находки, нейтральная погода). Внешняя валидность "
                "не подтверждена; это не калиброванная вероятность."
            ),
        },
        "baseline": final.get("all", {}),
        "best_overrides": best_overrides,
        "final": final,
        "trials": trials,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
