"""CLI воспроизводимого стенда v0.7 (Hashimoto 2022, 65 инцидентов).

Примеры:
  python scripts/validate_hiker.py --fetch
  python scripts/validate_hiker.py --baselines
  python scripts/validate_hiker.py --model --horizons 12,24,48 --limit 5
Данные кэшируются в data/validation/ (не в git) и не перераспространяются.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import validation  # noqa: E402


def _prefetch_one(task: dict) -> tuple[int, float]:
    row = task["row"]
    t0 = time.perf_counter()
    validation.prepare_model_bundle(
        row, radius_km=float(task["radius_km"]), n=int(task["n"]),
        cache_dir=task["cache_dir"],
    )
    return int(row["incident_index"]), time.perf_counter() - t0


def prefetch_bundles(rows, *, radius_km: float, n: int, cache_dir: str,
                     workers: int = 1) -> None:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tasks = [
        {"row": row, "radius_km": radius_km, "n": n, "cache_dir": str(cache)}
        for row in rows
    ]
    total = len(tasks)
    if workers <= 1:
        for k, task in enumerate(tasks, 1):
            idx, dt = _prefetch_one(task)
            print(f"bundle {k}/{total}: инцидент {idx} за {dt:.1f} с",
                  file=sys.stderr, flush=True)
        return
    with ProcessPoolExecutor(max_workers=int(workers)) as ex:
        futs = {ex.submit(_prefetch_one, task): task for task in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            idx, dt = fut.result()
            print(f"bundle {k}/{total}: инцидент {idx} за {dt:.1f} с",
                  file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Валидация хайкера по 65 случаям Hashimoto 2022")
    ap.add_argument("--fetch", action="store_true", help="скачать CSV в data/validation (не в git)")
    ap.add_argument("--input", type=str, default=None, help="свой CSV (IPP/find) вместо кэша")
    ap.add_argument("--baselines", dest="baselines", action="store_true", default=True)
    ap.add_argument("--no-baselines", dest="baselines", action="store_false")
    ap.add_argument("--model", action="store_true", help="запустить нашу модель (сеть/кэш слоёв)")
    ap.add_argument("--horizons", type=str, default=",".join(str(h) for h in validation.DEFAULT_HORIZONS_H))
    ap.add_argument("--limit", type=int, default=None, help="первые N инцидентов (для пробы)")
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--radius-km", type=float, default=validation.DEFAULT_RADIUS_KM)
    ap.add_argument("--particles", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--q", type=float, default=0.9)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--bundle-cache", type=str, default=None,
                    help="папка кэша подготовленных слоёв/рельефа (pickle)")
    ap.add_argument("--prefetch", action="store_true",
                    help="параллельно подготовить bundle для выбранных инцидентов")
    ap.add_argument("--workers", type=int, default=1,
                    help="число процессов для --prefetch")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args(argv)

    if args.fetch:
        path = validation.fetch_incidents()
        print(f"Скачано: {path}")

    try:
        if args.input:
            rows = validation.load_incidents(args.input)
        else:
            csv_path = validation.default_cache_dir() / "IPPandFindLocation.csv"
            if not csv_path.is_file() and not args.fetch:
                validation.fetch_incidents()
            rows = validation.load_incidents()
    except Exception as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 2

    horizons = [float(x) for x in args.horizons.split(",") if x.strip()]
    use_rows = rows[:args.limit] if args.limit else rows
    if args.prefetch:
        cache_dir = args.bundle_cache or str(
            validation.default_cache_dir() / f"bundles_r{args.radius_km:g}_g{args.grid}")
        prefetch_bundles(
            use_rows, radius_km=args.radius_km, n=args.grid,
            cache_dir=cache_dir, workers=args.workers,
        )
        if not args.bundle_cache:
            args.bundle_cache = cache_dir
    report = validation.run_validation(
        rows, horizons_h=horizons, baselines=args.baselines, model=args.model,
        limit=args.limit, n=args.grid, radius_km=args.radius_km,
        n_particles=args.particles, seed=args.seed, q=args.q,
        max_samples=args.samples, bundle_cache_dir=args.bundle_cache,
        progress=lambda s: print(s, file=sys.stderr),
    )
    out_path = Path(args.output) if args.output else (
        validation.default_cache_dir() / "validation_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {k: {m: v[m] for m in (
        "n_cases", "mean_energy_distance_km", "median_energy_distance_km",
        "mean_jaccard", "hit_rate", "edge_rate",
    )} for k, v in (report.get("baselines") or {}).items()}
    for h, block in (report.get("model") or {}).items():
        summary[f"model {h}"] = {m: block[m] for m in (
            "n_cases", "mean_energy_distance_km", "median_energy_distance_km",
            "mean_jaccard", "hit_rate", "edge_rate",
        )}
    print(json.dumps({"protocol": report["protocol"], "summary": summary}, ensure_ascii=False, indent=2))
    print(f"Отчёт: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
