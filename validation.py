"""Воспроизводимый стенд валидации v0.7 на 65 публичных инцидентах Hashimoto 2022.

Протокол (зафиксирован здесь, чтобы расчёт можно было повторить):

* Датасет: `supplementary data/IPPandFindLocation.csv` из репозитория
  ahashimoto13/2022LostPersonModel на закреплённом коммите
  `6a83af084f0ea65744db408ec739ee0efae4bd0a` (65 инцидентов: IPP и точка находки).
  Файл скачивается скриптом в `data/validation/` и НЕ распространяется вместе с
  проектом (каталог `data/` в .gitignore). Рядом сохраняется `provenance.json`
  с URL, коммитом и sha256.
* В публичных файлах нет времени находки/горизонта. Поэтому стенд не выдумывает
  T: он считает метрики на явно перечисленных горизонтах (по умолчанию
  6/12/24/48 ч) и сообщает каждый отдельно. Погода нейтральная, дата старта не
  задана (ночь/освещённость не учитываются), профиль — взрослый хайкер по
  умолчанию. Это ограничения протокола, а не измеренные условия инцидентов.
* Energy distance (км): U-статистика между распределением модели (выборка
  клеток по POC, детерминированный seed) и точечной массой в точке находки:
  E = 2·mean|X−f| − mean_{i≠j}|X_i−X_j|. Меньше — лучше.
* Jaccard@q: пересечение/объединение множества клеток, содержащих q (0.9)
  массы POC, и одной клетки с точкой находки. При одной точке находки это
  1/k при попадании (0 иначе); k — число клеток в q-области. Это честная
  мера локализации, но не «площадь поиска»; интерпретировать вместе с hit@q.
* Бейзлайны:
    - uniform     — равномерно по всей сетке;
    - ring        — радиальное кольцо вокруг IPP (только расстояние, без азимута),
                    радиус = медиана расстояний IPP→find ДРУГИХ инцидентов (LOO),
                    чтобы не использовать ответ целевого случая;
    - random_walk — изотропная гауссиана вокруг IPP с σ = та же LOO-медиана.
* Оговорка о выборке: 65 случаев — не независимая случайная выборка (один
  регион/период, публикация уже использовалась для подбора поведения в
  Hashimoto 2022). Результаты — диагностика, а не оценка обобщения.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import statistics
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

import config

COMMIT = "6a83af084f0ea65744db408ec739ee0efae4bd0a"
REPO = "ahashimoto13/2022LostPersonModel"
CSV_REL = "supplementary data/IPPandFindLocation.csv"
RAW_URL = (
    f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
    "supplementary%20data/IPPandFindLocation.csv"
)
EXPECTED_CASES = 65
DEFAULT_HORIZONS_H = (6.0, 12.0, 24.0, 48.0)
DEFAULT_RADIUS_KM = 15.0

PROTOCOL_NOTE = (
    "65 публичных случаев Hashimoto et al. (2022) — не независимая выборка "
    "(один регион/период, часть данных уже использовалась для калибровки поведения "
    "в исходной работе). Время находки в публичных данных отсутствует, поэтому "
    "метрики считаются на явных горизонтах T, погода нейтральная, без даты старта."
)


def default_cache_dir() -> Path:
    return Path(config.DATA_DIR) / "validation" / "hashimoto2022"


def fetch_incidents(cache_dir: Path | str | None = None) -> Path:
    """Скачать CSV на закреплённом коммите в data/validation (не в git)."""
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    csv_path = cache / "IPPandFindLocation.csv"
    meta_path = cache / "provenance.json"
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        return csv_path
    req = urllib.request.Request(RAW_URL, headers={"User-Agent": "supermapa-validation/0.7"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    csv_path.write_bytes(data)
    meta_path.write_text(json.dumps({
        "source_repo": f"https://github.com/{REPO}",
        "commit": COMMIT,
        "url": RAW_URL,
        "file": CSV_REL,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "license_note": "Данные не распространяются с проектом; только кэш в data/.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path


def load_incidents(
    path: Path | str | None = None,
    *,
    expected_count: int | None = EXPECTED_CASES,
) -> list[dict[str, float | int]]:
    """Прочитать IPP/find; ожидается 65 уникальных инцидентов (если не отключено)."""
    p = Path(path) if path is not None else default_cache_dir() / "IPPandFindLocation.csv"
    if not p.is_file():
        raise FileNotFoundError(
            f"нет {p}: вызовите fetch_incidents() или scripts/validate_hiker.py --fetch"
        )
    rows: list[dict[str, float | int]] = []
    with p.open(encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            idx = int(float(raw["incident_index"]))
            rows.append({
                "incident_index": idx,
                "ipp_lat": float(raw["IPP_lat"]),
                "ipp_lon": float(raw["IPP_lon"]),
                "find_lat": float(raw["find_lat"]),
                "find_lon": float(raw["find_lon"]),
            })
    ids = [r["incident_index"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("дублирующиеся incident_index")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"ожидалось {expected_count} инцидентов, найдено {len(rows)}")
    return rows


def project_xy_km(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    x = (lon - lon0) * config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0)) / 1000.0
    y = (lat - lat0) * config.M_PER_DEG_LAT / 1000.0
    return x, y


def ipp_find_distance_km(row: dict[str, Any]) -> float:
    x, y = project_xy_km(row["find_lat"], row["find_lon"], row["ipp_lat"], row["ipp_lon"])
    return math.hypot(x, y)


def grid_xy_km(n: int, radius_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Координаты центров клеток относительно центра сетки (x — восток, y — север)."""
    step = 2.0 * radius_km / n
    xs = -radius_km + (np.arange(n, dtype=np.float64) + 0.5) * step
    ys = radius_km - (np.arange(n, dtype=np.float64) + 0.5) * step
    X, Y = np.meshgrid(xs, ys)
    return X, Y


def find_cell(poc: np.ndarray, radius_km: float, find_lat: float, find_lon: float,
              lat0: float, lon0: float) -> tuple[int, int] | None:
    n = poc.shape[0]
    step = 2.0 * radius_km / n
    fx, fy = project_xy_km(find_lat, find_lon, lat0, lon0)
    j = int(math.floor((fx + radius_km) / step))
    i = int(math.floor((radius_km - fy) / step))
    if 0 <= i < n and 0 <= j < n:
        return i, j
    return None


def top_q_cells(poc: np.ndarray, q: float = 0.9) -> np.ndarray:
    """Индексы плоского массива минимального множества клеток с массой ≥ q."""
    flat = np.asarray(poc, dtype=np.float64).ravel()
    total = float(flat.sum())
    if total <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(flat, kind="stable")[::-1]
    cum = np.cumsum(flat[order])
    k = int(np.searchsorted(cum, q * total - 1e-12)) + 1
    k = max(1, min(k, flat.size))
    return order[:k]


def jaccard_at_find(
    poc: np.ndarray, radius_km: float, lat0: float, lon0: float,
    find_lat: float, find_lon: float, q: float = 0.9,
) -> dict[str, Any]:
    """Jaccard@q между q-областью POC и клеткой точки находки (см. протокол)."""
    n = poc.shape[0]
    idx = top_q_cells(poc, q)
    cell = find_cell(poc, radius_km, find_lat, find_lon, lat0, lon0)
    hit = False
    if cell is not None:
        flat_idx = cell[0] * n + cell[1]
        hit = bool(np.isin(flat_idx, idx))
    k = int(idx.size)
    inter = 1 if hit else 0
    union = k + 1 - inter
    return {
        "jaccard": (inter / union) if union > 0 else 0.0,  # = 1/k при попадании
        "hit": hit,
        "cells_q": k,
        "q": q,
    }


def energy_distance_km(
    poc: np.ndarray, radius_km: float, lat0: float, lon0: float,
    find_lat: float, find_lon: float, *,
    max_samples: int = 500, seed: int = 0,
) -> dict[str, float]:
    """Energy distance между POC (выборка клеток) и точкой находки, км."""
    flat = np.asarray(poc, dtype=np.float64).ravel()
    total = float(flat.sum())
    if total <= 0:
        return {"energy_distance_km": float("nan"), "mean_to_find_km": float("nan"),
                "samples": 0}
    n = poc.shape[0]
    X, Y = grid_xy_km(n, radius_km)
    xs, ys = X.ravel(), Y.ravel()
    nz = np.flatnonzero(flat > 0)
    if nz.size == 0:
        return {"energy_distance_km": float("nan"), "mean_to_find_km": float("nan"),
                "samples": 0}
    probs = flat[nz] / total
    rng = np.random.default_rng(seed)
    m = min(max_samples, nz.size)
    pick = rng.choice(nz, size=m, replace=False, p=probs)
    px, py = xs[pick], ys[pick]
    fx, fy = project_xy_km(find_lat, find_lon, lat0, lon0)
    d_find = np.hypot(px - fx, py - fy)
    if m < 2:
        # Одна клетка: E = 2·|X−f| (вторая выборка вырождена), значение вырождено.
        e = float(2.0 * d_find.mean())
        return {"energy_distance_km": e, "mean_to_find_km": float(d_find.mean()),
                "samples": int(m)}
    dx = px[:, None] - px[None, :]
    dy = py[:, None] - py[None, :]
    pair = np.hypot(dx, dy)
    mean_pair = float(pair.sum() / (m * (m - 1)))
    mean_find = float(d_find.mean())
    return {
        "energy_distance_km": float(2.0 * mean_find - mean_pair),
        "mean_to_find_km": mean_find,
        "samples": int(m),
    }


def evaluate_prediction(
    poc: np.ndarray, radius_km: float, lat0: float, lon0: float,
    find_lat: float, find_lon: float, *,
    q: float = 0.9, max_samples: int = 500, seed: int = 0,
) -> dict[str, Any]:
    out = energy_distance_km(
        poc, radius_km, lat0, lon0, find_lat, find_lon,
        max_samples=max_samples, seed=seed,
    )
    out.update(jaccard_at_find(poc, radius_km, lat0, lon0, find_lat, find_lon, q=q))
    return out


def loo_distances_km(rows: list[dict[str, Any]], target_index: int) -> list[float]:
    return [
        ipp_find_distance_km(r)
        for k, r in enumerate(rows) if k != target_index
    ]


def baseline_poc(
    kind: str, n: int, radius_km: float, loo_dist_km: list[float],
) -> np.ndarray:
    """Бейзлайн-распределение на сетке с центром в IPP (сумма 1)."""
    X, Y = grid_xy_km(n, radius_km)
    r = np.hypot(X, Y)
    step = 2.0 * radius_km / n
    if kind == "uniform":
        p = np.ones((n, n), dtype=np.float64)
    elif kind in ("ring", "random_walk"):
        d_med = float(statistics.median(loo_dist_km)) if loo_dist_km else radius_km / 4.0
        d_med = max(d_med, step)
        if kind == "ring":
            width = max(step, 0.25 * d_med)
            p = np.exp(-((r - d_med) / width) ** 2)
            if float(p.sum()) <= 0:
                p = np.exp(-((r - d_med) / step) ** 2)
        else:
            sigma = d_med
            p = np.exp(-(r ** 2) / (2.0 * sigma ** 2))
    else:
        raise ValueError(f"неизвестный бейзлайн {kind!r}")
    s = float(p.sum())
    if s <= 0 or not math.isfinite(s):
        p = np.ones((n, n), dtype=np.float64)
        s = float(p.sum())
    return p / s


def score_predictions(
    rows: list[dict[str, Any]],
    predictor: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    q: float = 0.9,
    max_samples: int = 500,
) -> dict[str, Any]:
    """Прогнать predictor по инцидентам и агрегировать метрики.

    predictor(row) -> {"poc": array n×n (сумма > 0), "radius_km": float}
    (центр сетки — IPP случая). Возвращает построчные и сводные значения.
    """
    per_case: list[dict[str, Any]] = []
    for k, row in enumerate(rows):
        pred = predictor(row)
        poc = np.asarray(pred["poc"], dtype=np.float64)
        radius = float(pred["radius_km"])
        if poc.ndim != 2 or poc.shape[0] != poc.shape[1] or radius <= 0:
            raise ValueError(f"инцидент {row['incident_index']}: некорректная POC/радиус")
        metrics = evaluate_prediction(
            poc, radius, row["ipp_lat"], row["ipp_lon"],
            row["find_lat"], row["find_lon"],
            q=q, max_samples=max_samples, seed=int(row["incident_index"]),
        )
        per_case.append({
            "incident_index": row["incident_index"],
            "edges": bool(pred.get("edges", False)),
            **metrics,
        })
    return aggregate_scores(per_case)


def aggregate_scores(per_case: list[dict[str, Any]]) -> dict[str, Any]:
    def col(key: str) -> list[float]:
        return [float(r[key]) for r in per_case if math.isfinite(float(r[key]))]

    ed = col("energy_distance_km")
    jac = col("jaccard")
    hits = [bool(r["hit"]) for r in per_case]
    return {
        "n_cases": len(per_case),
        "n_scored": len(ed),
        "mean_energy_distance_km": float(np.mean(ed)) if ed else float("nan"),
        "median_energy_distance_km": float(np.median(ed)) if ed else float("nan"),
        "mean_jaccard": float(np.mean(jac)) if jac else float("nan"),
        "hit_rate": float(np.mean(hits)) if hits else float("nan"),
        "edge_rate": float(np.mean([bool(r.get("edges", False)) for r in per_case]))
        if per_case else float("nan"),
        "per_case": per_case,
    }


def score_baselines(
    rows: list[dict[str, Any]],
    *,
    n: int = 96,
    radius_km: float = DEFAULT_RADIUS_KM,
    q: float = 0.9,
    max_samples: int = 500,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind in ("uniform", "ring", "random_walk"):
        def predictor(row: dict[str, Any], _kind: str = kind) -> dict[str, Any]:
            k = next(i for i, r in enumerate(rows) if r["incident_index"] == row["incident_index"])
            poc = baseline_poc(_kind, n, radius_km, loo_distances_km(rows, k))
            return {"poc": poc, "radius_km": radius_km}
        out[kind] = score_predictions(rows, predictor, q=q, max_samples=max_samples)
    return out


def bundle_cache_path(
    cache_dir: Path | str, row: dict[str, Any], radius_km: float, n: int,
) -> Path:
    key = (
        f"idx{int(row['incident_index']):02d}_"
        f"{float(row['ipp_lat']):.6f}_{float(row['ipp_lon']):.6f}_"
        f"r{float(radius_km):g}_n{int(n)}.pkl"
    )
    return Path(cache_dir) / key


def prepare_model_bundle(
    row: dict[str, Any], *,
    radius_km: float = DEFAULT_RADIUS_KM, n: int = 96,
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Подготовить слои и рельеф для одного инцидента (сеть/кэш, как /api/simulate).

    Слои не зависят от горизонта T, поэтому один bundle можно использовать для
    нескольких горизонтов и калибровочных прогонов. Возвращает
    {"ter", "lat", "lon", "radius_km"}.
    """
    cache_path = (
        bundle_cache_path(cache_dir, row, radius_km, n)
        if cache_dir is not None else None
    )
    if cache_path is not None and cache_path.is_file():
        try:
            with cache_path.open("rb") as f:
                bundle = pickle.load(f)
            if isinstance(bundle, dict) and "ter" in bundle:
                return bundle
        except Exception:
            pass

    import asyncio

    async def _run() -> dict[str, Any]:
        import app as app_mod
        import movement
        import terrain

        lat, lon = float(row["ipp_lat"]), float(row["ipp_lon"])
        g = await app_mod._sim_grid(lat, lon, radius_km, n)
        if g["fractions"] is not None and g["class_ids"] is not None:
            c_day, _, _ = await asyncio.to_thread(
                movement.cover_costs, g["fractions"], g["class_ids"], False)
            eta = await asyncio.to_thread(movement.cover_eta, g["fractions"], g["class_ids"])
        else:
            c_day = np.full((n, n), movement.UNKNOWN_COVER_C_DAY, dtype=np.float32)
            eta = np.full((n, n), movement.UNKNOWN_COVER_ETA, dtype=np.float32)
        elevation = g.get("elevation")
        if elevation is None:
            elevation = np.zeros((n, n), dtype=np.float32)
        bbox = g["bbox"]
        try:
            elements, *_ = await app_mod._osm_raw_elements(bbox)
        except Exception:
            elements = []
        osm = await asyncio.to_thread(
            terrain.rasterize_osm, elements, lat, lon, radius_km * 1000.0,
            g["step_m"], n,
        )
        ww, wn = g.get("water_wide"), g.get("water_narrow")
        water_wide = None if ww is None else (ww >= config.WATER_WIDE_FRAC)
        water_narrow = None if wn is None else (wn >= config.WATER_NARROW_FRAC)
        settlement = app_mod._settlement_mask(g, n, osm.get("settlement"))
        ter = await asyncio.to_thread(
            terrain.prepare_terrain, elevation, c_day, None,
            osm["road_dir"], osm["river"], osm["ford"], osm["bridge"],
            eta=eta, water_wide=water_wide, water_narrow=water_narrow,
            radius_m=radius_km * 1000.0, start_cell=(n // 2, n // 2),
            settlement=settlement,
        )
        return {"ter": ter, "lat": lat, "lon": lon, "radius_km": float(radius_km)}

    bundle = asyncio.run(_run())
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.part")
            with tmp.open("wb") as f:
                pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_path)
        except Exception:
            pass
    return bundle


def simulate_model_bundle(
    bundle: dict[str, Any], horizon_h: float, *,
    n_particles: int = 3000, seed: int = 1,
) -> dict[str, Any]:
    """POC модели по готовому bundle (учитывает активные overrides параметров)."""
    import profile as profile_mod
    import simulate
    import weather as weather_mod

    w = weather_mod.neutral_series(horizon_h)
    prof = profile_mod.Profile().validate()
    res = simulate.simulate_poc(
        bundle["ter"], lat0=bundle["lat"], lon0=bundle["lon"],
        radius_km=bundle["radius_km"], horizon_h=horizon_h, profile=prof,
        weather=w, start_dt=None, day_only=False,
        n_particles=n_particles, seed=seed,
        snapshot_hours=None, sigma_cells=simulate.DEFAULT_SIGMA_CELLS,
        decision_interval_h=simulate.DEFAULT_DECISION_INTERVAL_H,
    )
    return {
        "poc": np.asarray(res["poc"], dtype=np.float32),
        "radius_km": bundle["radius_km"],
        "edges": bool(res["metrics"]["edge_mass"] > config.EDGE_MASS_EXPAND),
        "metrics": res["metrics"],
    }


def predict_model_case(
    row: dict[str, Any], horizon_h: float, *,
    radius_km: float = DEFAULT_RADIUS_KM, n: int = 96,
    n_particles: int = 3000, seed: int = 1,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """POC нашей модели для одного инцидента (сеть/кэш, как в /api/simulate).

    Нейтральная погода, без даты старта; профиль по умолчанию. Возвращает
    {"poc", "radius_km", "edges"} (и metrics).
    """
    if bundle is None:
        bundle = prepare_model_bundle(row, radius_km=radius_km, n=n)
    return simulate_model_bundle(
        bundle, horizon_h, n_particles=n_particles, seed=seed)


def run_validation(
    rows: list[dict[str, Any]],
    *,
    horizons_h: Iterable[float] = DEFAULT_HORIZONS_H,
    baselines: bool = True,
    model: bool = False,
    limit: int | None = None,
    n: int = 96,
    radius_km: float = DEFAULT_RADIUS_KM,
    n_particles: int = 3000,
    seed: int = 1,
    q: float = 0.9,
    max_samples: int = 500,
    bundle_cache_dir: Path | str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    use_rows = rows[:limit] if limit else rows
    report: dict[str, Any] = {
        "protocol": {
            "algorithm_version": __import__("model_params").ALGORITHM_VERSION,
            "dataset": f"{REPO}@{COMMIT}",
            "n_cases": len(use_rows),
            "horizons_h": [float(h) for h in horizons_h],
            "grid": n,
            "radius_km": radius_km,
            "q": q,
            "note": PROTOCOL_NOTE,
        },
    }
    if baselines:
        report["baselines"] = score_baselines(
            use_rows, n=n, radius_km=radius_km, q=q, max_samples=max_samples)
    if model:
        model_res: dict[str, Any] = {}
        bundles: dict[int, dict[str, Any]] = {}
        for row in use_rows:
            idx = int(row["incident_index"])
            bundles[idx] = prepare_model_bundle(
                row, radius_km=radius_km, n=n, cache_dir=bundle_cache_dir)
        for h in horizons_h:
            preds: dict[int, dict[str, Any]] = {}
            for row in use_rows:
                idx = int(row["incident_index"])
                if progress:
                    progress(f"модель T={float(h):g} ч: инцидент {idx}")
                preds[idx] = simulate_model_bundle(
                    bundles[idx], float(h), n_particles=n_particles, seed=seed)
            model_res[f"T={float(h):g}h"] = score_predictions(
                use_rows, lambda row: preds[int(row["incident_index"])],
                q=q, max_samples=max_samples)
        report["model"] = model_res
    return report
