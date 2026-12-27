"""Проверки растеризации и сетки (без сети)."""
import asyncio
import math

import numpy as np
import pytest
from PIL import Image

import config
import grid
import sources


def test_palette_exact_match():
    """Каждый класс из легенды распознаётся, незнакомый цвет — unknown."""
    colors = [rgb for rgb, _ in config.CLASSES.values()] + [(1, 2, 3)]
    img = Image.new("RGBA", (len(colors), 1))
    img.putdata([(*c, 255) for c in colors])
    cls = grid.classify(img)
    expected = list(config.CLASSES) + [config.UNKNOWN_CLASS]
    assert cls[0].tolist() == expected


def test_transparent_is_nodata():
    img = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    img.putpixel((1, 0), (0, 100, 0, 255))
    cls = grid.classify(img)
    assert cls[0, 0] == config.NODATA_CLASS
    assert cls[0, 1] == 10


def test_terrarium_decode():
    img = Image.new("RGB", (1, 1), (128, 0, 0))  # 128*256 - 32768 = 0 м
    assert grid.decode_terrarium(img)[0, 0] == pytest.approx(0.0)
    img.putpixel((0, 0), (129, 128, 0))          # 129*256 + 128 - 32768 = 384 м
    assert grid.decode_terrarium(img)[0, 0] == pytest.approx(384.0)


def test_cell_index_center():
    """Точка в центре района попадает в центральную клетку сетки."""
    n = 512
    radius_m = 15000.0
    step = 2 * radius_m / n
    i, j, valid = grid.cell_index(61.67, 50.82, 61.67, 50.82, radius_m, step, n)
    assert bool(valid) is True
    assert int(i) == n // 2 and int(j) == n // 2


def test_decode_cached_refetches_broken_file(tmp_path):
    broken = tmp_path / "tile.png"
    broken.write_bytes(b"broken")
    fresh = tmp_path / "fresh.png"
    Image.new("RGB", (1, 1), (128, 0, 0)).save(fresh)

    async def refetch():
        return fresh

    arr = asyncio.run(grid._decode_cached(broken, grid.decode_terrarium, refetch))
    assert arr[0, 0] == pytest.approx(0.0)
    assert not broken.exists()


def test_cell_index_outside():
    i, j, valid = grid.cell_index(70.0, 50.82, 61.67, 50.82, 15000.0, 58.6, 512)
    assert bool(valid) is False


def test_water_width_masks_and_aggregate():
    a = np.zeros((20, 20), bool)
    a[10, :] = True            # ручей 1 px
    wide, narrow = grid._water_wide_narrow(a)
    assert not wide.any() and narrow.sum() == 20
    b = np.zeros((20, 20), bool)
    b[9:11, :] = True          # ручей 2 px
    wide, narrow = grid._water_wide_narrow(b)
    assert not wide.any() and narrow.sum() == 40
    c = np.zeros((20, 20), bool)
    c[7:13, :] = True          # русло 6 px
    wide, narrow = grid._water_wide_narrow(c)
    assert narrow.sum() == 0 and wide.sum() == 120

    lat0, lon0, radius_m, n = 61.67, 50.82, 2500.0, 32
    step = 2 * radius_m / n
    lat_rows = np.linspace(lat0 - 0.03, lat0 + 0.03, 220)   # ~30 м/px
    lon_cols = np.linspace(lon0 - 0.06, lon0 + 0.06, 210)   # ~30 м/px
    classes = np.full((220, 210), 10, dtype=np.uint8)
    classes[:, 55:57] = 80      # ручей ~60 м
    classes[:, 150:159] = 80    # русло ~270 м
    ww, wn = grid.aggregate_water(classes, lat_rows, lon_cols, lat0, lon0, radius_m, step, n)
    k = config.M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))

    def col(lon):
        return int(math.floor(((lon - lon0) * k + radius_m) / step))

    j_stream, j_river = col(lon_cols[56]), col(lon_cols[154])
    assert wn[:, j_stream].max() > 0.2
    assert ww[:, j_stream].max() == 0
    assert ww[:, j_river].max() > 0.9
    assert wn[:, j_river].max() < config.WATER_NARROW_FRAC


def test_aggregate_single_class():
    """Однородный массив класса «лес» даёт долю 1.0 во всех клетках."""
    lat0, lon0, radius_m, n = 61.67, 50.82, 5000.0, 32
    step = 2 * radius_m / n
    lat_rows = np.linspace(lat0 - 0.05, lat0 + 0.05, 60)
    lon_cols = np.linspace(lon0 - 0.11, lon0 + 0.11, 120)
    classes = np.full((60, 120), 10, dtype=np.uint8)

    agg = grid.aggregate_classes(classes, lat_rows, lon_cols, lat0, lon0, radius_m, step, n)
    k = agg["ids"].index(10)
    assert agg["unknown_share"] == pytest.approx(0.0)
    assert agg["covered"].all()
    assert agg["frac"][k].mean() == pytest.approx(1.0)


def test_aggregate_unknown_share():
    lat0, lon0, radius_m, n = 61.67, 50.82, 5000.0, 32
    step = 2 * radius_m / n
    lat_rows = np.linspace(lat0 - 0.05, lat0 + 0.05, 60)
    lon_cols = np.linspace(lon0 - 0.11, lon0 + 0.11, 120)
    classes = np.full((60, 120), 10, dtype=np.uint8)
    classes[:, :60] = config.UNKNOWN_CLASS  # половина площади неизвестна

    agg = grid.aggregate_classes(classes, lat_rows, lon_cols, lat0, lon0, radius_m, step, n)
    assert agg["unknown_share"] == pytest.approx(0.5, abs=0.05)


def test_tile_math_roundtrip():
    lat, lon, z = 61.67, 50.82, 10
    x, y = sources.deg2tile(lat, lon, z)
    assert sources.tile2lat(y, z) == pytest.approx(lat, abs=1e-6)
    assert sources.tile2lon(x, z) == pytest.approx(lon, abs=1e-6)


def test_bbox_from_center_size():
    bbox = grid.bbox_from_center(61.67, 50.82, 15.0)
    lat_span_m = (bbox[2] - bbox[0]) * config.M_PER_DEG_LAT
    assert lat_span_m == pytest.approx(30000.0, rel=1e-3)


def test_overlay_has_class_colors():
    display = np.array([[10, 80], [config.UNKNOWN_CLASS, 30]], dtype=np.uint8)
    img = grid.class_overlay(display)
    arr = np.asarray(img)
    assert tuple(arr[0, 0]) == (*config.DISPLAY_RGB[10], 255)
    assert arr[1, 0][3] == 0  # unknown прозрачен


def test_overlay_px_for_radius():
    assert grid.overlay_px_for(5.0) == 1024
    assert grid.overlay_px_for(15.0) == 2048
    assert grid.overlay_px_for(25.0) == 2048
    assert grid.overlay_px_for(60.0) == 2048


def test_aggregate_scalar_coarse_source_fills_all_cells():
    """DEM грубее сетки: пиксель делится между клетками, пропусков нет."""
    lat0, lon0, radius_m, n = 61.67, 50.82, 5000.0, 32
    step = 2 * radius_m / n
    lat_rows = np.linspace(lat0 + 0.08, lat0 - 0.08, 4)   # ~5 км/пиксель
    lon_cols = np.linspace(lon0 - 0.14, lon0 + 0.14, 4)
    vals = np.full((4, 4), 150.0)
    out = grid.aggregate_scalar(vals, lat_rows, lon_cols, lat0, lon0, radius_m, step, n)
    assert np.isfinite(out).all()
    assert out == pytest.approx(150.0)


def test_aggregate_scalar_fine_source_and_nan():
    """Источник мельче сетки усредняется; зона NaN остаётся NaN."""
    lat0, lon0, radius_m, n = 61.67, 50.82, 1000.0, 4
    step = 2 * radius_m / n
    lat_rows = np.linspace(lat0 + 0.009, lat0 - 0.009, 8)
    lon_cols = np.linspace(lon0 - 0.02, lon0 + 0.02, 8)
    vals = np.full((8, 8), 10.0)
    vals[:, 4:] = 200.0
    out = grid.aggregate_scalar(vals, lat_rows, lon_cols, lat0, lon0, radius_m, step, n)
    assert np.isfinite(out).all()
    assert out.min() == pytest.approx(10.0)
    assert out.max() == pytest.approx(200.0)
    assert out.mean() == pytest.approx(105.0, abs=5.0)
    nan_vals = np.full((4, 4), np.nan)
    nan_out = grid.aggregate_scalar(nan_vals, np.linspace(lat0 + 0.08, lat0 - 0.08, 4),
                                    np.linspace(lon0 - 0.14, lon0 + 0.14, 4),
                                    lat0, lon0, radius_m, step, n)
    assert not np.isfinite(nan_out).any()


def test_recolor_uses_display_palette():
    # PNG в натуральных цветах WorldCover: лес и болото
    rgb_forest, rgb_bog = config.CLASSES[10][0], config.CLASSES[90][0]
    img = Image.new("RGB", (3, 1))
    img.putdata([rgb_forest, rgb_bog, (1, 2, 3)])
    out, bad = grid.recolor(img)
    arr = np.asarray(out)
    assert tuple(arr[0, 0]) == (*config.DISPLAY_RGB[10], 255)
    assert tuple(arr[0, 1]) == (*config.DISPLAY_RGB[90], 255)
    assert arr[0, 2][3] == 0
    assert bad == pytest.approx(1 / 3)
