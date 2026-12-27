"""v0.7: офлайн-проверки стенда валидации (без сети и без перераспространения данных)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import validation


def _center_cell_poc(n: int, i: int, j: int) -> np.ndarray:
    p = np.zeros((n, n), dtype=np.float64)
    p[i, j] = 1.0
    return p


def test_protocol_pins_commit_and_marks_limitations():
    assert validation.COMMIT == "6a83af084f0ea65744db408ec739ee0efae4bd0a"
    assert validation.EXPECTED_CASES == 65
    assert validation.COMMIT in validation.RAW_URL
    assert "не независимая" in validation.PROTOCOL_NOTE.lower()
    assert "T" in validation.PROTOCOL_NOTE and "отсутствует" in validation.PROTOCOL_NOTE


def test_load_incidents_parses_and_validates(tmp_path):
    p = tmp_path / "IPPandFindLocation.csv"
    p.write_text(
        "incident_index,IPP_lat,IPP_lon,find_lat,find_lon\n"
        "1,31.397,-111.206,31.406,-111.196\n"
        "2,32.000,-110.000,32.010,-110.020\n",
        encoding="utf-8",
    )
    rows = validation.load_incidents(p, expected_count=None)
    assert [r["incident_index"] for r in rows] == [1, 2]
    assert rows[0]["ipp_lat"] == pytest.approx(31.397)
    with pytest.raises(ValueError):
        validation.load_incidents(p, expected_count=65)
    p.write_text(
        "incident_index,IPP_lat,IPP_lon,find_lat,find_lon\n"
        "1,31.397,-111.206,31.406,-111.196\n"
        "1,32.000,-110.000,32.010,-110.020\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validation.load_incidents(p, expected_count=None)


def test_energy_distance_zero_at_find_and_larger_when_far():
    n = 15  # нечётная сетка: центральная клетка ровно в (0,0)
    radius = 10.0
    lat0, lon0 = 60.0, 30.0
    at_find = _center_cell_poc(n, n // 2, n // 2)
    far = _center_cell_poc(n, 0, 0)
    e_hit = validation.evaluate_prediction(at_find, radius, lat0, lon0, lat0, lon0)
    e_far = validation.evaluate_prediction(far, radius, lat0, lon0, lat0, lon0)
    assert e_hit["energy_distance_km"] == pytest.approx(0.0, abs=1e-9)
    assert e_far["energy_distance_km"] > 1.0
    assert e_hit["jaccard"] == pytest.approx(1.0)
    assert e_hit["hit"] is True
    assert e_far["hit"] is False
    assert e_far["jaccard"] == pytest.approx(0.0)


def test_energy_distance_improves_for_distribution_near_find():
    n = 31
    radius = 10.0
    lat0, lon0 = 60.0, 30.0
    X, Y = validation.grid_xy_km(n, radius)
    near = np.exp(-((X - 2.0) ** 2 + (Y - 1.0) ** 2) / 1.5)
    far = np.exp(-((X + 4.0) ** 2 + (Y + 3.0) ** 2) / 1.5)
    # Точка находки — на 2 км восточнее и 1 км севернее старта.
    d_lat = 1.0 / (validation.config.M_PER_DEG_LAT / 1000.0)
    d_lon = 2.0 / (validation.config.M_PER_DEG_LON_EQ
                   * math.cos(math.radians(lat0)) / 1000.0)
    e_near = validation.energy_distance_km(near, radius, lat0, lon0, lat0 + d_lat, lon0 + d_lon)
    e_far = validation.energy_distance_km(far, radius, lat0, lon0, lat0 + d_lat, lon0 + d_lon)
    assert 0.0 <= e_near["energy_distance_km"] < e_far["energy_distance_km"]
    assert near.sum() > 0 and far.sum() > 0


def test_jaccard_threshold_and_cells():
    n = 21
    radius = 10.0
    lat0, lon0 = 45.0, 10.0
    poc = np.zeros((n, n))
    poc[n // 2, n // 2] = 0.95
    poc[0, 0] = 0.05
    j = validation.jaccard_at_find(poc, radius, lat0, lon0, lat0, lon0, q=0.9)
    assert j["hit"] is True and j["cells_q"] == 1
    assert j["jaccard"] == pytest.approx(1.0)
    j99 = validation.jaccard_at_find(poc, radius, lat0, lon0, lat0, lon0, q=0.99)
    assert j99["cells_q"] == 2
    assert j99["jaccard"] == pytest.approx(0.5)


def test_baselines_normalized_and_radial_not_oracle():
    n = 48
    radius = 10.0
    loo = [1.5, 2.0, 2.5, 4.0]
    for kind in ("uniform", "ring", "random_walk"):
        p = validation.baseline_poc(kind, n, radius, loo)
        assert p.shape == (n, n)
        assert float(p.sum()) == pytest.approx(1.0, abs=1e-9)
        assert np.isfinite(p).all()
        assert (p >= 0).all()
    uniform = validation.baseline_poc("uniform", n, radius, loo)
    assert uniform[0, 0] == pytest.approx(uniform[-1, -1])
    # Кольцо концентрируется на медианном расстоянии (2.0 + 2.5)/2 = 2.25 км.
    ring = validation.baseline_poc("ring", n, radius, loo)
    X, Y = validation.grid_xy_km(n, radius)
    r = np.hypot(X, Y)
    weighted_r = float((ring * r).sum())
    assert weighted_r == pytest.approx(2.25, abs=0.35)
    # Случайное блуждание изотропно и не зависит от направления на находку.
    rw = validation.baseline_poc("random_walk", n, radius, loo)
    assert rw[n // 2, n // 2] == pytest.approx(rw.max())


def test_score_predictions_and_baselines_on_synthetic_rows():
    rows = [
        {"incident_index": 1, "ipp_lat": 45.0, "ipp_lon": 10.0, "find_lat": 45.01, "find_lon": 10.0},
        {"incident_index": 2, "ipp_lat": 45.0, "ipp_lon": 10.0, "find_lat": 45.02, "find_lon": 10.02},
    ]
    n = 31
    radius = 5.0
    res = validation.score_baselines(rows, n=n, radius_km=radius)
    assert set(res) == {"uniform", "ring", "random_walk"}
    for block in res.values():
        assert block["n_cases"] == 2
        assert 0.0 <= block["hit_rate"] <= 1.0
        assert block["mean_energy_distance_km"] >= 0.0
    # Пользовательский predictor: вся масса в клетке находки (k=1) даёт Jaccard 1.
    row = rows[0]
    def predictor(r):
        poc = np.zeros((n, n))
        # найти клетку точки находки и положить туда всю массу
        step = 2.0 * radius / n
        fx, fy = validation.project_xy_km(r["find_lat"], r["find_lon"], r["ipp_lat"], r["ipp_lon"])
        j = int(math.floor((fx + radius) / step))
        i = int(math.floor((radius - fy) / step))
        poc[i, j] = 1.0
        return {"poc": poc, "radius_km": radius}
    scored = validation.score_predictions([row], predictor, max_samples=10)
    assert scored["per_case"][0]["hit"] is True
    assert scored["per_case"][0]["jaccard"] == pytest.approx(1.0)


def test_run_validation_structure_without_model():
    rows = [
        {"incident_index": 1, "ipp_lat": 45.0, "ipp_lon": 10.0, "find_lat": 45.01, "find_lon": 10.0},
    ]
    report = validation.run_validation(rows, horizons_h=(6.0,), baselines=True, model=False, n=32)
    assert report["protocol"]["n_cases"] == 1
    assert report["protocol"]["dataset"].endswith(validation.COMMIT)
    assert "baselines" in report and "model" not in report
    assert set(report["baselines"]) == {"uniform", "ring", "random_walk"}
