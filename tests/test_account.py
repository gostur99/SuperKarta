"""Личный кабинет, калибровка и сохранённые расчёты (без сети)."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
import config
import fatigue
import movement
import profile
import storage


def _fake_layers(lat, lon, radius_km, n):
    frac = np.zeros((1, n, n), dtype=np.float16)
    frac[0] = 1.0
    class_ids = np.array([30], np.uint16)
    classes = np.full((n, n), 30, dtype=np.uint8)
    bbox = app.grid.bbox_from_center(lat, lon, radius_km)
    return {
        "key": f"acct-{radius_km:g}-{n}",
        "step_m": 2.0 * radius_km * 1000.0 / n,
        "bbox": bbox,
        "fractions": frac,
        "class_ids": class_ids,
        "classes": classes,
        "water_wide": None,
        "water_narrow": None,
        "elevation": np.zeros((n, n), np.float32),
        "seconds": 0.0,
        "layers": {
            "landcover": {"status": "ok", "seconds": 0.0},
            "dem": {"status": "ok", "seconds": 0.0, "zoom": 10},
        },
    }


def _patch(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    data = tmp_path / "data"
    for sub in ("grids", "overlays", "landcover", "osm", "dem", "weather"):
        (cache / sub).mkdir(parents=True)
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    monkeypatch.setattr(config, "DATA_DIR", data)

    async def fake_grid(lat, lon, radius_km, n):
        return _fake_layers(lat, lon, radius_km, n)

    async def fake_osm(_bbox):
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

    monkeypatch.setattr(app, "_sim_grid", fake_grid)
    monkeypatch.setattr(app, "_osm_raw_elements", fake_osm)
    monkeypatch.setattr(app, "_ensure_landcover_overlay", fake_surface)
    return cache, data


def test_auth_account_calibration_and_presets(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    with TestClient(app.app) as client:
        assert client.get("/api/auth/me").json()["user"] is None

        bad = client.post("/api/auth/register", json={"username": "a", "password": "123"})
        assert bad.status_code == 422
        reg = client.post("/api/auth/register", json={"username": "alice", "password": "secret1"})
        assert reg.status_code == 200, reg.text
        assert reg.json()["user"]["username"] == "alice"
        assert client.get("/api/auth/me").json()["user"]["username"] == "alice"
        assert client.post("/api/auth/register", json={
            "username": "alice", "password": "secret2"
        }).status_code == 409

        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/auth/me").json()["user"] is None
        assert client.post("/api/auth/login", json={
            "username": "alice", "password": "wrong"
        }).status_code == 401
        assert client.post("/api/auth/login", json={
            "username": "alice", "password": "secret1"
        }).status_code == 200

        # смена пароля
        assert client.post("/api/auth/password", json={
            "old_password": "wrong", "new_password": "secret2"
        }).status_code == 400
        assert client.post("/api/auth/password", json={
            "old_password": "secret1", "new_password": "secret2"
        }).status_code == 200
        client.post("/api/auth/logout")
        assert client.post("/api/auth/login", json={
            "username": "alice", "password": "secret1"
        }).status_code == 401
        assert client.post("/api/auth/login", json={
            "username": "alice", "password": "secret2"
        }).status_code == 200

        # настройки формы
        saved = client.put("/api/account/settings", json={
            "settings": {"tHours": "12", "pAge": "55", "showPoc": True}
        })
        assert saved.status_code == 200
        assert client.get("/api/auth/me").json()["settings"]["tHours"] == "12"

        # реестр параметров и валидация
        schema = client.get("/api/params/schema")
        assert schema.status_code == 200
        sd = schema.json()
        assert sd["algorithm_version"]
        assert any(p["key"] == "fatigue.k_rec_per_h" for g in sd["groups"] for p in g["params"])
        assert any(p["key"] == "simulate.decision_interval_h" for g in sd["groups"] for p in g["params"])
        assert client.get("/api/params/schema").status_code == 200

        assert client.put("/api/account/calibration", json={
            "overrides": {"nope.param": 1.0}
        }).status_code == 422
        assert client.put("/api/account/calibration", json={
            "overrides": {"fatigue.k_rec_per_h": 999.0}
        }).status_code == 422
        cal = client.put("/api/account/calibration", json={
            "overrides": {"fatigue.k_rec_per_h": 0.8}
        })
        assert cal.status_code == 200, cal.text
        cd = cal.json()
        assert cd["overrides"] == {"fatigue.k_rec_per_h": 0.8}
        assert cd["effective_params"]["fatigue.k_rec_per_h"] == pytest.approx(0.8)
        assert cd["effective_params"]["fatigue.g_floor"] == pytest.approx(fatigue.G_FLOOR)
        assert cd["params_hash"]
        me = client.get("/api/auth/me").json()
        assert me["active_params"] == {"fatigue.k_rec_per_h": 0.8}

        # пресеты
        created = client.post("/api/calibration/presets", json={
            "name": "Зима", "overrides": {"fatigue.cold_slope_per_c": 0.02}
        })
        assert created.status_code == 200, created.text
        pid = created.json()["preset"]["id"]
        assert client.post("/api/calibration/presets", json={
            "name": "Зима", "overrides": {}
        }).status_code == 422
        assert client.put(f"/api/calibration/presets/{pid}", json={
            "name": "Зима-2", "overrides": {"fatigue.cold_slope_per_c": 0.025}
        }).status_code == 200
        listed = client.get("/api/calibration/presets").json()["presets"]
        assert listed[0]["name"] == "Зима-2"
        act = client.post(f"/api/calibration/presets/{pid}/activate")
        assert act.status_code == 200
        assert act.json()["overrides"] == {"fatigue.cold_slope_per_c": 0.025}
        assert client.delete(f"/api/calibration/presets/{pid}").status_code == 200
        assert client.post(f"/api/calibration/presets/{pid}/activate").status_code == 404
        assert client.put("/api/account/calibration", json={"overrides": {}}).json()["overrides"] == {}


def test_saved_runs_artifacts_history_and_isolation(monkeypatch, tmp_path):
    cache, data = _patch(monkeypatch, tmp_path)
    body = {
        "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 10.0, "n": 64,
        "n_particles": 500, "seed": 1, "weather_mode": "neutral",
        "behavior_weights": [0, 0, 1, 0, 0, 0, 0],
    }
    with TestClient(app.app) as alice:
        assert alice.post("/api/runs", json={}).status_code == 405
        assert alice.get("/api/runs").status_code == 401
        alice.post("/api/auth/register", json={"username": "alice", "password": "secret1"})
        alice.put("/api/account/calibration", json={
            "overrides": {"fatigue.g_floor": 0.5}
        })

        r = alice.post("/api/simulate", json=body)
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["params"]["model_params"]["modified"] is True
        assert d["params"]["model_params"]["overrides"] == {"fatigue.g_floor": 0.5}
        assert d["params"]["model_params"]["effective"]["fatigue.g_floor"] == pytest.approx(0.5)
        assert "saved_run" in d
        run_id = d["saved_run"]["id"]
        assert (data / "runs" / run_id / "overlay_fill.png").is_file()
        assert (data / "runs" / run_id / "overlay_contours.png").is_file()
        assert (data / "runs" / run_id / "snap_00_fill.png").is_file()

        # статические данные в БД не раздуты base64
        loaded = alice.get(f"/api/runs/{run_id}")
        assert loaded.status_code == 200, loaded.text
        ld = loaded.json()
        resp = ld["response"]
        assert resp["overlay"]["data_url"] == f"/api/runs/{run_id}/artifact/overlay_fill.png"
        assert resp["overlay"]["contour_data_url"].endswith("/overlay_contours.png")
        assert all(s["data_url"].startswith(f"/api/runs/{run_id}/artifact/") for s in resp["snapshots"])
        assert ld["request"]["lat"] == pytest.approx(61.67)
        assert ld["model_params"]["overrides"] == {"fatigue.g_floor": 0.5}
        assert ld["algorithm_version"] == d["params"]["model_params"]["algorithm_version"]
        assert ld["params_hash"] == d["params"]["model_params"]["params_hash"]
        assert "saved_run" not in resp

        art = alice.get(resp["overlay"]["data_url"])
        assert art.status_code == 200
        assert art.headers["content-type"] == "image/png"
        assert art.content.startswith(b"\x89PNG")
        assert alice.get(f"/api/runs/{run_id}/artifact/nope.png").status_code == 404
        assert alice.get(f"/api/runs/{run_id}/artifact/..%2Fsupermapa.db").status_code == 404

        # список, поиск, переименование, заметки
        lst = alice.get("/api/runs").json()["runs"]
        assert len(lst) == 1 and lst[0]["id"] == run_id
        patched = alice.patch(f"/api/runs/{run_id}", json={
            "title": "Поиск у реки", "notes": "Проверить болото", "tags": ["лес", "зима"]
        })
        assert patched.status_code == 200, patched.text
        assert patched.json()["run"]["title"] == "Поиск у реки"
        assert patched.json()["run"]["tags"] == ["лес", "зима"]
        assert len(alice.get("/api/runs", params={"search": "болото"}).json()["runs"]) == 1
        assert len(alice.get("/api/runs", params={"search": "нет-такого"}).json()["runs"]) == 0

        # изменение калибровки не меняет старый результат
        alice.put("/api/account/calibration", json={
            "overrides": {"fatigue.g_floor": 0.9}
        })
        old = alice.get(f"/api/runs/{run_id}").json()
        assert old["model_params"]["overrides"] == {"fatigue.g_floor": 0.5}
        assert old["response"]["params"]["model_params"]["overrides"] == {"fatigue.g_floor": 0.5}

        # второй пользователь не видит чужие расчёты и файлы
        with TestClient(app.app) as bob:
            bob.post("/api/auth/register", json={"username": "bob", "password": "secret2"})
            assert bob.get("/api/runs").json()["runs"] == []
            assert bob.get(f"/api/runs/{run_id}").status_code == 404
            assert bob.get(resp["overlay"]["data_url"]).status_code == 404
            assert bob.patch(f"/api/runs/{run_id}", json={"title": "чужое"}).status_code == 404
            assert bob.delete(f"/api/runs/{run_id}").status_code == 404

        # удаление
        assert alice.delete(f"/api/runs/{run_id}").status_code == 200
        assert alice.get(f"/api/runs/{run_id}").status_code == 404
        assert not (data / "runs" / run_id).exists()

    # гость не сохраняет расчёты
    with TestClient(app.app) as guest:
        g = guest.post("/api/simulate", json=body)
        assert g.status_code == 200
        assert "saved_run" not in g.json()
        assert client_runs_disabled(guest)


def test_hypotheses_snapshot_saved_in_history(monkeypatch, tmp_path):
    _cache, data = _patch(monkeypatch, tmp_path)
    body = {
        "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 10.0, "n": 64,
        "n_particles": 500, "seed": 1, "weather_mode": "neutral",
        "decision_interval_h": 0.0,
        "hypotheses": [
            {"name": "восток", "weight": 2, "behavior_weights": [0, 0, 1, 0, 0, 0, 0]},
            {"name": "стоять", "weight": 1, "behavior_weights": [0, 0, 0, 1, 0, 0, 0]},
        ],
    }
    with TestClient(app.app) as client:
        client.post("/api/auth/register", json={"username": "hyp", "password": "secret1"})
        r = client.post("/api/simulate", json=body)
        assert r.status_code == 200, r.text
        run_id = r.json()["saved_run"]["id"]
        loaded = client.get(f"/api/runs/{run_id}").json()
        assert loaded["request"]["hypotheses"] == body["hypotheses"]
        assert [h["name"] for h in loaded["response"]["hypotheses"]] == ["восток", "стоять"]
        assert [h["weight"] for h in loaded["response"]["hypotheses"]] == pytest.approx([2 / 3, 1 / 3])
        # снимок также доступен в списке истории
        lst = client.get("/api/runs").json()["runs"]
        assert lst[0]["id"] == run_id


def client_runs_disabled(client) -> bool:
    return client.get("/api/runs").status_code == 401


def test_demo_account_seeded_once_with_known_data(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DEMO_USERNAME", "demo")
    monkeypatch.setattr(config, "DEMO_PASSWORD", "demo12345")
    monkeypatch.setattr(config, "DEMO_SHOW_HINT", True)

    with TestClient(app.app) as client:
        me = client.get("/api/auth/me").json()
        assert me["user"] is None
        assert me["demo"] == {"username": "demo", "password": "demo12345"}

        login = client.post("/api/auth/login", json={
            "username": "demo", "password": "demo12345"
        })
        assert login.status_code == 200, login.text
        data = login.json()
        assert data["user"]["username"] == "demo"
        assert data["settings"]["tHours"] == config.DEMO_SETTINGS["tHours"]
        assert data["settings"]["radius"] == config.DEMO_SETTINGS["radius"]
        assert data["active_params"] == {}
        assert [p["name"] for p in data["presets"]] == ["Базовый"]

        # смена пароля демо-аккаунта сохраняется после повторной инициализации
        changed = client.post("/api/auth/password", json={
            "old_password": "demo12345", "new_password": "newsecret"
        })
        assert changed.status_code == 200, changed.text
        storage._initialized.clear()

    with TestClient(app.app) as client:
        assert client.post("/api/auth/login", json={
            "username": "demo", "password": "demo12345"
        }).status_code == 401
        assert client.post("/api/auth/login", json={
            "username": "demo", "password": "newsecret"
        }).status_code == 200
        assert client.get("/api/auth/me").json()["settings"]["tHours"] == config.DEMO_SETTINGS["tHours"]


def test_model_params_affect_simulation_and_restore(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    old_frac = profile.SUSTAINABLE_FRACTION
    body = {
        "lat": 61.67, "lon": 50.82, "t_hours": 0.5, "radius_km": 15.0, "n": 64,
        "n_particles": 800, "seed": 7, "weather_mode": "manual",
        "weather": {"temp_c": 10.0, "precip_mm_h": 2.0},
        "behavior_weights": [0, 0, 1, 0, 0, 0, 0],
    }
    with TestClient(app.app) as client:
        base = client.post("/api/simulate", json=body)
        slow = client.post("/api/simulate", json={
            **body, "model_params": {"profile.sustainable_fraction": 0.2}
        })
        assert base.status_code == 200 and slow.status_code == 200
        assert slow.json()["metrics"]["r50_km"] < base.json()["metrics"]["r50_km"]
        assert slow.json()["metrics"]["r50_km"] > 0
        assert profile.SUSTAINABLE_FRACTION == pytest.approx(old_frac)
        bad = client.post("/api/simulate", json={
            **body, "model_params": {"unknown.param": 1.0}
        })
        assert bad.status_code == 422
