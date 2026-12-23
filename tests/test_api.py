"""Контракт /api/simulate, /api/osm, /api/landcover (без сети)."""
from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app
import config
import grid
import sources


def _cache_dirs(tmp_path):
    for sub in ("grids", "overlays", "landcover", "osm", "dem", "weather"):
        (tmp_path / sub).mkdir()
    return tmp_path


def _fake_layers(lat, lon, radius_km, n, *, known=True, settlement_mask=None):
    if settlement_mask is None:
        settlement_mask = np.zeros((n, n), bool)
    # 50 — застройка, 30 — луг/дикая природа
    wc = np.asarray(settlement_mask, dtype=np.float16)
    frac = np.stack([np.float16(1.0) - wc, wc], axis=0).astype(np.float16)
    class_ids = np.array([30, 50], np.uint16)
    classes = np.where(settlement_mask, 50, 30).astype(np.uint8)
    bbox = app.grid.bbox_from_center(lat, lon, radius_km)
    return {
        "key": f"test-{radius_km:g}-{n}",
        "step_m": 2.0 * radius_km * 1000.0 / n,
        "bbox": bbox,
        "fractions": frac if known else None,
        "class_ids": class_ids if known else None,
        "classes": classes,
        "water_wide": None,
        "water_narrow": None,
        "elevation": np.zeros((n, n), np.float32),
        "seconds": 0.0,
        "layers": {
            "landcover": {"status": "ok" if known else "unavailable",
                          "error": None if known else "нет данных", "seconds": 0.0},
            "dem": {"status": "ok", "seconds": 0.0, "zoom": 10},
        },
    }


async def _fake_surface(lat, lon, radius_km, n):
    bbox = app.grid.bbox_from_center(lat, lon, radius_km)
    return {
        "key": "surface-test",
        "radius_km": radius_km,
        "extent": [[bbox[0], bbox[1]], [bbox[2], bbox[3]]],
        "overlay_url": "/api/overlay/surface-test.png",
        "overlay": {"px": 512, "source": "cache", "seconds": 0.0},
        "seconds": 0.0,
    }


def _patch_api(monkeypatch, tmp_path, *, known=True, grid_calls=None, settlement_ring=False,
               settlement_start=False):
    _cache_dirs(tmp_path)
    monkeypatch.setattr(app.config, "CACHE_DIR", tmp_path)

    async def fake_grid(lat, lon, radius_km, n):
        if grid_calls is not None:
            grid_calls.append((radius_km, n))
        mask = None
        if settlement_ring:
            mask = np.ones((n, n), bool)
            c = n // 2
            mask[c - 3:c + 4, c - 3:c + 4] = False  # дикая природа вокруг старта
        elif settlement_start:
            mask = np.zeros((n, n), bool)
            c = n // 2
            mask[c - 2:c + 3, c - 2:c + 3] = True  # городок вокруг старта
        return _fake_layers(lat, lon, radius_km, n, known=known, settlement_mask=mask)

    async def fake_osm(_bbox):
        return [], 1, 0, 0, False

    monkeypatch.setattr(app, "_sim_grid", fake_grid)
    monkeypatch.setattr(app, "_osm_raw_elements", fake_osm)
    monkeypatch.setattr(app, "_ensure_landcover_overlay", _fake_surface)


def test_api_simulate_autoexpand_and_contract(monkeypatch, tmp_path):
    """Сквозной контракт /api/simulate с подменёнными слоями (без сети)."""
    grid_calls = []
    _patch_api(monkeypatch, tmp_path, grid_calls=grid_calls)

    with TestClient(app.app) as client:
        r = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 1.0, "radius_km": 1.0, "n": 64,
            "n_particles": 500, "seed": 1, "weather_mode": "neutral",
        })
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["status"] == "ok"
        assert d["expanded"] is True
        assert d["params"]["radius_km"] == pytest.approx(8.0)
        assert [run["radius_km"] for run in d["runs"]] == [1.0, 2.0, 4.0, 8.0]
        assert d["runs"][-1]["edge_reached"] is False
        m = d["metrics"]
        assert 3.5 < m["r99_km"] < 6.5  # 1 ч по ровному покрытию ≈5 км
        assert m["area50_km2"] > 0 and m["area90_km2"] >= m["area50_km2"]
        assert m["particles_in_grid"] == 1.0
        assert d["weather"]["source"] == "neutral"
        assert d["profile"]["p_lim_base_w"] > 0
        assert d["warnings"]["critical"] == []
        assert d["warnings"]["start_in_settlement"] is False
        assert d["warnings"]["assumptions"]
        assert d["metrics"]["settlement_mass"] == 0.0
        assert d["metrics"]["start_settlement_mass"] == 0.0
        assert d["overlay"]["contour_data_url"].startswith("data:image/png;base64,")
        assert d["snapshots"][-1]["contour_data_url"].startswith("data:image/png;base64,")
        assert d["overlay"]["extent"] == d["grid"]["extent"]
        assert d["overlay"]["surface_extent"] == d["grid"]["extent"]
        assert d["overlay"]["surface_url"] == "/api/overlay/surface-test.png"
        bbox = app.grid.bbox_from_center(61.67, 50.82, d["params"]["radius_km"])
        assert np.allclose(d["overlay"]["extent"], [[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
        assert d["overlay"]["data_url"].startswith("data:image/png;base64,")
        assert d["snapshots"] and d["snapshots"][-1]["t_h"] == pytest.approx(1.0)
        assert all(s["data_url"].startswith("data:image/png;base64,") for s in d["snapshots"])
        assert d["by_time"][-1]["t_h"] == pytest.approx(1.0)
        assert len(d["model"]["behavior_names"]) == 7
        assert d["model"]["cover_table"]
        assert d["grid"]["daylight_intervals_h"] is None

        # ручная погода и профиль
        manual = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 2.0, "radius_km": 30.0, "n": 64,
            "n_particles": 500, "seed": 1, "weather_mode": "manual", "auto_expand": False,
            "weather": {"temp_c": -15, "wind_kmh": 20, "snow_depth_m": 0.3},
            "profile": {"age": 65, "sex": "f", "mass_kg": 60, "height_m": 1.6,
                        "activity_rating": 2, "pack_kg": 10, "health": "heart",
                        "weather_protection": True},
            "behavior_weights": [2, 1, 1, 1, 1, 1, 0],
        })
        assert manual.status_code == 200, manual.text
        md = manual.json()
        assert md["weather"]["source"] == "manual"
        assert md["weather"]["temp_c"] == pytest.approx([-15.0, -15.0])
        assert md["profile"]["health"] == "heart"
        assert md["profile"]["weather_protection"] is True
        assert md["params"]["seed"] == 1

        # валидация
        bad = client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "t_hours": 1.0, "n": 32})
        assert bad.status_code == 422
        bad_dt = client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "start_datetime": "кривая дата"})
        assert bad_dt.status_code == 422
        assert client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "t_hours": 49.0}).status_code == 422
        assert client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "weather_mode": "foo"}).status_code == 422
        assert client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "behavior_weights": [1, 1]}).status_code == 422
        assert client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 2.0, "snapshot_hours": [3.0],
        }).status_code == 422
        assert client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "profile": {"age": 5},
        }).status_code == 422
        assert client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "n_particles": 10}).status_code == 422

        # R ≥ 60 км принудительно поднимает сетку до 1024; R > 120 отклоняется.
        large = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 120.0,
            "n": 64, "n_particles": 500, "auto_expand": False, "weather_mode": "neutral",
        })
        assert large.status_code == 200, large.text
        ld = large.json()
        assert ld["params"]["grid"] == 1024
        assert ld["params"]["radius_km"] == 120.0
        assert ld["params"]["step_m"] == pytest.approx(234.375, abs=0.01)
        assert grid_calls[-1] == (120.0, 1024)
        too_far = client.post("/api/simulate", json={"lat": 61.67, "lon": 50.82, "radius_km": 121.0})
        assert too_far.status_code == 422


def test_api_simulate_settlement_absorbs_outside_start(monkeypatch, tmp_path):
    """Старт вне застройки: частицы, вышедшие к жилью, исключаются из POC."""
    _patch_api(monkeypatch, tmp_path, settlement_ring=True)
    with TestClient(app.app) as client:
        r = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 2.0, "radius_km": 10.0, "n": 64,
            "n_particles": 500, "seed": 1, "weather_mode": "neutral",
            "auto_expand": False, "behavior_weights": [0, 0, 1, 0, 0, 0, 0],
        })
        assert r.status_code == 200, r.text
        d = r.json()
        m = d["metrics"]
        assert d["warnings"]["start_in_settlement"] is False
        assert m["settlement_mass"] > 0.5
        assert m["absorbed_particles"] > 0
        assert any("Все частицы вошли в жилые зоны" in c for c in d["warnings"]["critical"])


def test_api_simulate_start_in_settlement_excluded_from_poc(monkeypatch, tmp_path):
    """Старт в застройке: из неё можно выйти, но её клетки исключены из POC."""
    _patch_api(monkeypatch, tmp_path, settlement_start=True)
    with TestClient(app.app) as client:
        r = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 10.0, "n": 64,
            "n_particles": 500, "seed": 1, "weather_mode": "neutral",
            "auto_expand": False, "behavior_weights": [0, 0, 0, 1, 0, 0, 0],
        })
        assert r.status_code == 200, r.text
        d = r.json()
        m = d["metrics"]
        assert d["warnings"]["start_in_settlement"] is True
        assert m["start_settlement_mass"] == pytest.approx(1.0, abs=1e-3)
        assert m["settlement_mass"] == 0.0
        assert m["r99_km"] == 0.0
        assert any("стартовой застройке" in c for c in d["warnings"]["critical"])
        assert any("start_settlement_mass" in a for a in d["warnings"]["assumptions"])


def test_api_simulate_degradation_and_weather_fallback(monkeypatch, tmp_path):
    """Недоступные покров/погода: расчёт продолжается с предупреждениями."""
    _patch_api(monkeypatch, tmp_path, known=False)

    async def broken_fetch(*_args):
        raise RuntimeError("no net")

    monkeypatch.setattr(app.weather_mod, "_fetch_openmeteo", broken_fetch)
    with TestClient(app.app) as client:
        r = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 1.0, "radius_km": 40.0, "n": 64,
            "n_particles": 500, "auto_expand": False, "weather_mode": "auto",
            "start_datetime": "2026-12-21T10:00", "tz_offset_h": 3,
        })
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["weather"]["source"] == "neutral"
        assert any("Open-Meteo" in a for a in d["warnings"]["assumptions"])
        assert any("Покров WorldCover недоступен" in c for c in d["warnings"]["critical"])
        assert d["grid"]["daylight_intervals_h"]


def test_api_simulate_surface_fallback_from_grid(monkeypatch, tmp_path):
    """WMS недоступен — оверлей поверхностей строится из сетки классов."""
    _patch_api(monkeypatch, tmp_path)

    async def broken_surface(*_args):
        raise RuntimeError("wms down")

    monkeypatch.setattr(app, "_ensure_landcover_overlay", broken_surface)
    with TestClient(app.app) as client:
        fb = client.post("/api/simulate", json={
            "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 10.0,
            "n": 64, "n_particles": 500, "auto_expand": False, "weather_mode": "neutral",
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
    _cache_dirs(tmp_path)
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

        # другой радиус (например, после авто-расширения) — новый ключ и extent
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
