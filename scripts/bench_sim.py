"""Воспроизводимый бенчмарк худшего случая расчёта POC (v0.8).

Примеры:
  python scripts/bench_sim.py
  python scripts/bench_sim.py --grid 1024 --particles 50000 --hours 48 --radius-km 120
  python scripts/bench_sim.py --grid 1024 --particles 100000 --hours 48 --radius-km 120

Плоская синтетическая местность без сети и без обращений к кэшу: измеряется
только prepare_terrain + simulate_poc. Ориентир на одном потоке: 50 000
частиц, сетка 1024, T=48 ч, R=120 км — около 45 с (цель ≤ 2 мин).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import profile  # noqa: E402
import simulate  # noqa: E402
import terrain  # noqa: E402
import weather  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Бенчмарк худшего случая POC")
    ap.add_argument("--grid", type=int, default=1024)
    ap.add_argument("--particles", type=int, default=50000)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--radius-km", type=float, default=120.0)
    ap.add_argument("--hypotheses", type=int, default=0, help="число гипотез (0 — обычный режим)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    n = int(args.grid)
    elev = np.zeros((n, n), dtype=np.float32)
    c_day = np.ones((n, n), dtype=np.float32)
    eta = np.full((n, n), 1.1, dtype=np.float32)
    ter = terrain.prepare_terrain(
        elev, c_day, None, None, None, None, None,
        eta=eta, water_wide=None, water_narrow=None,
        radius_m=args.radius_km * 1000.0, start_cell=(n // 2, n // 2),
    )
    t1 = time.perf_counter()

    prof = profile.Profile().validate()
    w = weather.neutral_series(args.hours)
    hyps = None
    if args.hypotheses > 0:
        base = [0.055, 0.377, 0.559, 0.003, 0.006, 0.0, 0.0]
        alt = [0.1, 0.2, 0.7, 0.0, 0.0, 0.0, 0.0]
        hyps = [
            {"name": f"h{i}", "weight": 1.0, "behavior_weights": base if i % 2 == 0 else alt}
            for i in range(args.hypotheses)
        ]
    res = simulate.simulate_poc(
        ter, lat0=61.67, lon0=50.82, radius_km=args.radius_km,
        horizon_h=args.hours, profile=prof, weather=w, start_dt=None,
        day_only=False, n_particles=args.particles, seed=42,
        sigma_cells=2.0, hypotheses=hyps,
    )
    t2 = time.perf_counter()
    print(json.dumps({
        "grid": n, "particles": args.particles, "hours": args.hours,
        "radius_km": args.radius_km, "hypotheses": args.hypotheses,
        "terrain_s": round(t1 - t0, 2),
        "simulate_s": round(t2 - t1, 2),
        "total_s": round(t2 - t0, 2),
        "steps": res["steps"],
        "edge_mass": round(float(res["metrics"]["edge_mass"]), 5),
        "r90_km": round(float(res["metrics"]["r90_km"]), 2),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
