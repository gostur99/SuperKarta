"""Проверки чистки кэша (без сети)."""
import os
import time
from pathlib import Path

import app
import config


def _make_cache(tmp_path: Path) -> Path:
    for sub in ("grids", "overlays", "landcover", "osm"):
        (tmp_path / sub).mkdir()
    return tmp_path


def _touch(path: Path, size: int, age_s: float) -> Path:
    path.write_bytes(b"x" * size)
    t = time.time() - age_s
    os.utime(path, (t, t))
    return path


def test_prune_keeps_latest_results(tmp_path, monkeypatch):
    """Хранятся последние N расчётов вместе с оверлеями и bbox-кэшем."""
    _make_cache(tmp_path)
    for i in range(5):
        _touch(tmp_path / "grids" / f"k{i}.npz", 100, 1000 - i * 100)
        _touch(tmp_path / "overlays" / f"k{i}.png", 100, 1000 - i * 100)
        _touch(tmp_path / "landcover" / f"bbox_k{i}_2048.png", 100, 1000 - i * 100)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    app.prune_cache(keep_results=2, max_mb=100)

    grids = sorted(p.stem for p in (tmp_path / "grids").glob("*.npz"))
    overlays = sorted(p.stem for p in (tmp_path / "overlays").glob("*.png"))
    bboxes = sorted(p.name for p in (tmp_path / "landcover").glob("bbox_*.png"))
    assert grids == ["k3", "k4"]
    assert overlays == ["k3", "k4"]
    assert bboxes == ["bbox_k3_2048.png", "bbox_k4_2048.png"]


def test_prune_size_limit_spares_kept_and_temp(tmp_path, monkeypatch):
    """При превышении лимита удаляются старые файлы, но не последние расчёты и не .part/.tmp."""
    _make_cache(tmp_path)
    for i in range(3):
        _touch(tmp_path / "grids" / f"k{i}.npz", 1000, 1000 - i * 100)
        _touch(tmp_path / "overlays" / f"k{i}.png", 1000, 1000 - i * 100)
    old_osm = _touch(tmp_path / "osm" / "old.json", 5000, 900)
    _touch(tmp_path / "osm" / "fresh.part", 5000, 900)
    _touch(tmp_path / "landcover" / "download.tmp.png", 5000, 900)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    app.prune_cache(keep_results=2, max_mb=0.003)  # 3 КБ

    assert not old_osm.exists()
    assert (tmp_path / "osm" / "fresh.part").exists()
    assert (tmp_path / "landcover" / "download.tmp.png").exists()
    assert sorted(p.stem for p in (tmp_path / "grids").glob("*.npz")) == ["k1", "k2"]


def test_prune_ignores_missing_files(tmp_path, monkeypatch):
    """Гонка с параллельным удалением не должна ронять чистку."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    app.prune_cache(keep_results=1, max_mb=0)  # пустой кэш — без ошибок
