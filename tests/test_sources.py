"""Проверки загрузчика OSM/Overpass на моках (без сети)."""
from __future__ import annotations

import asyncio
import json

import pytest

import app
import config
import sources


class FakeResp:
    def __init__(self, data=None, *, ctype="application/json", content=None, bad_json=False):
        self.headers = {"content-type": ctype}
        self._data = data
        self._bad_json = bad_json
        if content is None:
            content = json.dumps(data).encode("utf-8")
        self.content = content

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._data


@pytest.fixture(autouse=True)
def _isolated_osm(monkeypatch, tmp_path):
    sources._mirror_down_until.clear()
    sources._mirror_failures.clear()
    sources._good_mirrors.clear()
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    for sub in ("osm",):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        config, "OVERPASS_MIRRORS",
        ["https://m1.test/api/interpreter", "https://m2.test/api/interpreter"],
    )
    yield
    sources._mirror_down_until.clear()
    sources._mirror_failures.clear()
    sources._good_mirrors.clear()


def test_osm_html_200_is_error_and_mirrors_paused(monkeypatch):
    calls = []
    monkeypatch.setattr(config, "OSM_MIRROR_FAILS", 2)
    monkeypatch.setattr(config, "OSM_QUERY_ATTEMPTS", 1)

    async def fake_get(url, params=None, retries=0, sem=None, timeout=None):
        calls.append(url)
        return FakeResp(
            None, ctype="text/html",
            content=b"<html><body>runtime error: open64</body></html>", bad_json=True,
        )

    monkeypatch.setattr(sources, "_get", fake_get)
    # Одна ошибка подряд ещё не банит зеркало: пробуем оба зеркала дважды.
    for _ in range(2):
        with pytest.raises(RuntimeError, match="недоступен"):
            asyncio.run(sources.osm_tile(49, 202))
    assert calls == config.OVERPASS_MIRRORS * 2
    assert not list((config.CACHE_DIR / "osm").glob("*.json"))

    # После серии отказов зеркала на паузе — повторно не дёргаем.
    with pytest.raises(RuntimeError, match="паузе"):
        asyncio.run(sources.osm_tile(49, 203))
    assert len(calls) == 4


def test_osm_504_fallback_cooldown_and_truncated(monkeypatch):
    calls = []
    monkeypatch.setattr(config, "OSM_TILE_LIMIT", 2)
    monkeypatch.setattr(config, "OSM_MIRROR_FAILS", 1)
    monkeypatch.setattr(config, "OSM_QUERY_ATTEMPTS", 1)
    monkeypatch.setattr(config, "OSM_TILE_MIN_DEG", config.OSM_TILE_DEG)  # без деления тайла
    monkeypatch.setattr(config, "OSM_MIRROR_COOLDOWN_S", 60.0)

    async def fake_get(url, params=None, retries=0, sem=None, timeout=None):
        calls.append(url)
        if "m1" in url:
            raise RuntimeError("HTTP 504")
        return FakeResp({"elements": [{"type": "node"}, {"type": "node"}]})

    monkeypatch.setattr(sources, "_get", fake_get)
    data = asyncio.run(sources.osm_tile(49, 202))
    assert len(data["elements"]) == 2
    assert data["_truncated"] is True
    assert calls == config.OVERPASS_MIRRORS
    assert not sources._mirror_available(config.OVERPASS_MIRRORS[0])

    calls.clear()
    again = asyncio.run(sources.osm_tile(49, 203))
    assert len(again["elements"]) == 2
    assert calls == [config.OVERPASS_MIRRORS[1]]  # упавшее зеркало на паузе

    # Флаг обрезания сохраняется и при чтении из кэша.
    cached = asyncio.run(sources.osm_tile(49, 202))
    assert cached["_truncated"] is True


def test_osm_truncated_tile_splits_into_children(monkeypatch):
    monkeypatch.setattr(config, "OSM_TILE_LIMIT", 2)
    queries = []

    async def fake_get(url, params=None, retries=0, sem=None, timeout=None):
        queries.append(params["data"])
        if len(queries) == 1:
            return FakeResp({"elements": [{"type": "node", "id": 1}, {"type": "node", "id": 2}]})
        return FakeResp({"elements": [{"type": "node", "id": len(queries)}]})

    monkeypatch.setattr(sources, "_get", fake_get)
    data = asyncio.run(sources.osm_tile(49, 202))
    assert len(queries) == 5  # родитель + 4 подтайла 0.125°
    assert len(data["elements"]) == 4
    assert data["_truncated"] is False
    # Склеенный родитель закэширован (4 элемента > лимита 2), флаг не становится True.
    for child in (config.CACHE_DIR / "osm").glob("*_d1_*.json"):
        child.unlink()
    again = asyncio.run(sources.osm_tile(49, 202))
    assert len(queries) == 5
    assert len(again["elements"]) == 4
    assert again["_truncated"] is False


def test_osm_invalid_schema_and_bad_json(monkeypatch):
    monkeypatch.setattr(config, "OVERPASS_MIRRORS", ["https://only.test/api/interpreter"])

    async def bad_schema(url, params=None, retries=0, sem=None, timeout=None):
        return FakeResp({"error": "no elements"})

    monkeypatch.setattr(sources, "_get", bad_schema)
    with pytest.raises(RuntimeError, match="elements"):
        asyncio.run(sources.osm_tile(49, 202))

    sources._mirror_down_until.clear()

    async def broken_json(url, params=None, retries=0, sem=None, timeout=None):
        return FakeResp(None, ctype="application/json", content=b"<html>oops</html>", bad_json=True)

    monkeypatch.setattr(sources, "_get", broken_json)
    with pytest.raises(RuntimeError, match="не JSON"):
        asyncio.run(sources.osm_tile(49, 203))


def test_osm_raw_keeps_completed_tiles_on_deadline(monkeypatch):
    monkeypatch.setattr(config, "OSM_TILE_DEG", 1.0)
    monkeypatch.setattr(config, "OSM_TIMEOUT", 0.05)
    done_element = {"type": "node", "lat": 0.5, "lon": 0.5, "tags": {"ford": "yes"}}

    async def fake_tile(i, j):
        if (i, j) == (0, 0):
            return {"elements": [done_element]}
        await asyncio.sleep(1.0)
        return {"elements": []}

    monkeypatch.setattr(sources, "osm_tile", fake_tile)
    elements, tiles, failed, truncated, timed_out = asyncio.run(
        app._osm_raw_elements((0.1, 0.1, 1.1, 1.1))
    )
    assert elements == [done_element]
    assert tiles == 4
    assert failed == 3
    assert truncated == 0
    assert timed_out is True


def test_osm_504_retries_same_mirror_with_changed_query(monkeypatch):
    seen = []
    monkeypatch.setattr(config, "OSM_QUERY_ATTEMPTS", 2)

    async def fake_get(url, params=None, retries=0, sem=None, timeout=None):
        seen.append(params["data"])
        if len(seen) == 1:
            return FakeResp(None, ctype="text/html", content=b"<html>504</html>", bad_json=True)
        return FakeResp({"elements": [{"type": "node", "id": 1}]})

    monkeypatch.setattr(sources, "_get", fake_get)
    data = asyncio.run(sources.osm_tile(49, 202))
    assert len(data["elements"]) == 1
    assert len(seen) == 2 and seen[0] != seen[1]
    assert seen[1].startswith(seen[0]) and seen[1].endswith("\n")
    assert sources._good_mirrors[0] == config.OVERPASS_MIRRORS[0]


def test_mirror_cooldown_expires(monkeypatch):
    mirror = config.OVERPASS_MIRRORS[0]
    monkeypatch.setattr(config, "OSM_MIRROR_FAILS", 2)
    monkeypatch.setattr(config, "OSM_MIRROR_COOLDOWN_S", 60.0)
    sources._mark_mirror_failed(mirror)
    assert sources._mirror_available(mirror)  # одна ошибка не банит
    sources._mark_mirror_failed(mirror)
    assert not sources._mirror_available(mirror)
    monkeypatch.setattr(config, "OSM_MIRROR_COOLDOWN_S", 0.0)
    sources._mark_mirror_failed(mirror)
    sources._mark_mirror_failed(mirror)
    assert sources._mirror_available(mirror)
    sources._mark_mirror_ok(mirror)
    assert sources._mirror_available(mirror)
    assert mirror not in sources._mirror_down_until
    assert mirror not in sources._mirror_failures


def test_overpass_query_includes_settlement_landuse_and_geojson_skips_it():
    q = sources._overpass_query(61.0, 50.0, 62.0, 51.0)
    assert 'way["landuse"~' in q
    assert "residential" in q
    # relation[...] с out geom на доступных зеркалах даёт 504/таймаут — не шлём
    assert 'relation["landuse"' not in q
    elements = [
        {"type": "way", "tags": {"landuse": "residential"}, "geometry": [
            {"lat": 61.6, "lon": 50.7}, {"lat": 61.7, "lon": 50.8}, {"lat": 61.8, "lon": 50.7},
        ]},
        {"type": "way", "tags": {"highway": "path"}, "geometry": [
            {"lat": 61.6, "lon": 50.7}, {"lat": 61.7, "lon": 50.9},
        ]},
    ]
    geojson, counts = sources.osm_to_geojson(elements, 10, bbox=(61.0, 50.0, 62.0, 51.0))
    assert counts == {"дорога": 1}
    assert len(geojson["features"]) == 1


def test_osm_to_geojson_skips_broken_and_crops():
    elements = [
        {"type": "node", "tags": {"ford": "yes"}},  # нет координат
        {"type": "node", "lat": 61.6, "lon": 50.8, "tags": {"ford": "yes", "name": "брод"}},
        {"type": "node", "lat": 70.0, "lon": 50.8, "tags": {"ford": "yes"}},  # вне bbox
        {"type": "way", "tags": {"highway": "path"}, "geometry": [
            {"lat": 61.6, "lon": 50.7}, {"lat": 70.0, "lon": 50.8}, {"lat": 70.1, "lon": 50.9},
        ]},  # после обрезки < 2 точек
        {"type": "way", "tags": {"highway": "path"}, "geometry": [
            {"lat": 61.6, "lon": 50.7}, {"lat": 61.7, "lon": 50.9},
        ]},
    ]
    geojson, counts = sources.osm_to_geojson(elements, 10, bbox=(61.0, 50.0, 62.0, 51.0))
    assert counts == {"брод": 1, "дорога": 1}
    assert [f["properties"]["kind"] for f in geojson["features"]] == ["брод", "дорога"]


def test_osm_raw_all_failed_and_truncated_count(monkeypatch):
    monkeypatch.setattr(config, "OSM_TILE_DEG", 1.0)
    monkeypatch.setattr(config, "OSM_TIMEOUT", 1.0)

    async def fail(_i, _j):
        raise RuntimeError("boom")

    monkeypatch.setattr(sources, "osm_tile", fail)
    with pytest.raises(RuntimeError, match="недоступны"):
        asyncio.run(app._osm_raw_elements((0.1, 0.1, 0.2, 0.2)))

    async def cut(_i, _j):
        return {"elements": [], "_truncated": True}

    monkeypatch.setattr(sources, "osm_tile", cut)
    elements, tiles, failed, truncated, timed_out = asyncio.run(
        app._osm_raw_elements((0.1, 0.1, 0.2, 0.2))
    )
    assert (elements, tiles, failed, truncated, timed_out) == ([], 1, 0, 1, False)
