"""v0.6: реестр параметров, статусы, хэш эффективных значений."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import config
import fatigue
import model_params
import movement
import profile
import simulate
import terrain

ROOT = Path(__file__).resolve().parent.parent

# Константы модулей, которые не являются коэффициентами расчёта.
_NOT_MODEL = {
    ("profile", "JACKSON_AGE_MIN"),
    ("profile", "JACKSON_AGE_MAX"),
    ("movement", "CALIBRATION_MIN_KMH"),
    ("simulate", "DEFAULT_PARTICLES"),
    ("simulate", "DEFAULT_SIGMA_CELLS"),
}


def _numeric_constants(module: str) -> set[str]:
    tree = ast.parse((ROOT / f"{module}.py").read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        if not target or not target.isupper() or value is None:
            continue
        try:
            literal = ast.literal_eval(value)
        except Exception:
            continue
        if isinstance(literal, (int, float)) and not isinstance(literal, bool):
            names.add(target)
    return names


# В реестре оставлены только параметры с заметным эффектом по Morris
# (композитный эффект >= 5 % от максимума по 6 метрикам, отчёт
# data/morris_report.json). Остальные коэффициенты зафиксированы в модулях.
EXPECTED_ACTIVE = {
    "simulate.route_sigma", "simulate.direction_turn_sigma", "fatigue.g_floor",
    "simulate.route_steer", "profile.sustainable_fraction",
    "movement.cover_c_10_day", "profile.glycogen_j", "simulate.decision_interval_h",
    "simulate.random_turn_sigma", "movement.cover_c_30_day", "profile.o2_kj_per_l",
    "movement.cover_c_80_day", "movement.cover_c_100_day", "movement.cover_c_60_day",
    "movement.road_c_day", "movement.cover_c_80_night", "fatigue.k_rec_per_h",
    "fatigue.cold_slope_per_c", "movement.pandolf_eta_10", "movement.cover_c_50_day",
    "movement.cover_c_10_night", "movement.road_c_night",
    "movement.cover_c_30_night", "movement.pandolf_eta_60",
    "fatigue.snowfall_ramp_cm_h", "movement.pandolf_eta_80", "simulate.view_max_h",
    "movement.pandolf_eta_30", "fatigue.heat_floor",
    "profile.w_prime_j", "fatigue.grade_min", "movement.pandolf_eta_50",
    "movement.cover_c_60_night", "fatigue.heat_ref_c", "movement.cover_c_100_night",

    "fatigue.grip_snow",
}


def test_registry_contains_only_morris_active_params():
    keys = {s.key for s in model_params.SPECS}
    assert keys == EXPECTED_ACTIVE
    assert len(model_params.SPECS) == 36
    # Все spec ссылаются на реальные числовые коэффициенты модулей.
    for s in model_params.SPECS:
        assert isinstance(s.default, float)
        assert s.min <= s.default <= s.max
    # Исключённые Моррисом/технические коэффициенты не редактируются из UI.
    for key in (
        "simulate.default_dt_h", "profile.health_aerobic_heart",
        "fatigue.grip_rain", "fatigue.precip_ramp_mm_h", "terrain.max_slope_deg",
        "config.water_wide_frac", "config.water_narrow_frac",
        "movement.cover_c_40_day", "movement.cover_c_50_night",
        "movement.pandolf_eta_70", "simulate.backtrack_steer",
        "simulate.contour_sigma", "simulate.view_steer",
    ):
        assert key not in model_params.BY_KEY
    # Значения калибровки, дающей отклонение от бенчмарка, входят в диапазоны
    # редактируемых параметров (пользователь может их выставить вручную).
    for key, value in {
        "simulate.route_sigma": 0.5,
        "simulate.direction_turn_sigma": 0.25,
        "fatigue.g_floor": 0.1,
        "simulate.route_steer": 1.0,
        "profile.sustainable_fraction": 0.2,
    }.items():
        spec = model_params.BY_KEY[key]
        assert spec.min <= value <= spec.max


def test_schema_statuses_and_assumptions():
    schema = model_params.schema()
    assert schema["algorithm_version"] == model_params.ALGORITHM_VERSION
    assert schema["params_count"] == len(model_params.SPECS) == 36
    assert set(schema["status_counts"]) == {"source", "prior", "assumption"}
    assert schema["status_counts"] == {"source": 4, "prior": 4, "assumption": 28}
    assert sum(schema["status_counts"].values()) == schema["params_count"]
    for group in schema["groups"]:
        assert group["label"]
        assert group["params"], "пустая группа не должна отдаваться"
        for p in group["params"]:
            assert p["status"] in model_params.STATUS_LABELS
            assert p["source"].strip()
    labels = {g["group"]: g["label"] for g in schema["assumptions"]}
    assert labels["profile"] and labels["fatigue"] and labels["movement"]
    assert all(g["items"] for g in schema["assumptions"])
    # Статусы согласованы с паспортами движения.
    for key in (10, 30, 60, 80, 100):
        spec = model_params.BY_KEY[f"movement.cover_c_{key}_night"]
        assert spec.status == "assumption"
    assert model_params.BY_KEY["fatigue.grade_min"].status == "source"
    assert model_params.BY_KEY["profile.o2_kj_per_l"].status == "source"
    assert "внешняя валидность не подтверждена" in schema["disclaimer"]
    assert "36" in schema["disclaimer"]
    assert schema["calibration"]["calibrated_on_local_data"] is False
    assert schema["calibration"]["external_validity"] == "not_confirmed"
    assert schema["status_counts"] == model_params.status_counts()

    assert model_params.BY_KEY["fatigue.grade_min"].source_ref.endswith("10.1152/jappl.1977.43.4.577")
    assert model_params.BY_KEY["simulate.decision_interval_h"].source_ref.endswith("10.1038/s41598-026-54411-5")


def test_params_hash_uses_effective_values():
    base = model_params.params_hash({})
    defaults = model_params.effective_values({})
    # Override, равный значению по умолчанию, не меняет хэш и расчёт.
    assert model_params.params_hash({"fatigue.grip_snow": defaults["fatigue.grip_snow"]}) == base
    changed = model_params.params_hash({"fatigue.grip_snow": 0.91})
    assert changed != base
    assert model_params.params_hash({"fatigue.grip_snow": 0.91, "fatigue.g_floor": 0.4}) == \
        model_params.params_hash({"fatigue.g_floor": 0.4, "fatigue.grip_snow": 0.91})
    # Любое отличие эффективного значения (даже очень малое) меняет хэш.
    assert model_params.params_hash({"fatigue.grip_snow": 0.9000000001}) != base
    # Вложенные таблицы участвуют в хэше.
    assert model_params.params_hash({"movement.cover_c_30_day": 1.04}) != base
    assert model_params.params_hash({"movement.pandolf_eta_30": 1.11}) != base


def test_apply_overrides_nested_tables_and_restore():
    orig_cover = movement.COVER_TABLE
    orig_eta = movement.PANDOLF_ETA
    orig_c = movement.COVER_TABLE[30]["c"]
    orig_night = movement.COVER_TABLE[30]["c_night"]
    orig_eta30 = movement.PANDOLF_ETA[30]
    with model_params.apply_overrides({
        "movement.cover_c_30_day": 2.5,
        "movement.pandolf_eta_30": 1.7,
    }):
        assert movement.COVER_TABLE[30]["c"] == pytest.approx(2.5)
        assert movement.COVER_TABLE[30]["c_night"] == pytest.approx(orig_night)
        assert movement.COVER_TABLE[90]["c"] == orig_cover[90]["c"]
        assert movement.PANDOLF_ETA[30] == pytest.approx(1.7)
        # Исходные контейнеры не должны мутироваться.
        assert orig_cover[30]["c"] == pytest.approx(orig_c)
    assert movement.COVER_TABLE is orig_cover
    assert movement.PANDOLF_ETA is orig_eta
    assert movement.COVER_TABLE[30]["c"] == pytest.approx(orig_c)
    assert movement.COVER_TABLE[30]["c_night"] == pytest.approx(orig_night)
    assert movement.PANDOLF_ETA[30] == pytest.approx(orig_eta30)


def test_o2_override_recomputes_power_in_runtime():
    """Override profile.o2_kj_per_l должен менять мощность, а не только реестр."""
    p = profile.Profile()
    base_watts = profile.vo2max_watts(p)
    base_lim = profile.sustainable_power_w(p)
    with model_params.apply_overrides({"profile.o2_kj_per_l": 25.0}):
        assert profile.O2_KJ_PER_L == pytest.approx(25.0)
        assert profile.vo2max_watts(p) == pytest.approx(base_watts * 25.0 / 20.9, rel=1e-9)
        assert profile.sustainable_power_w(p) == pytest.approx(base_lim * 25.0 / 20.9, rel=1e-9)
    assert profile.O2_KJ_PER_L == pytest.approx(20.9)
    assert profile.vo2max_watts(p) == pytest.approx(base_watts, rel=1e-12)


def test_validate_overrides_rejects_bad_values():
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"unknown.key": 1.0})
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"fatigue.grip_snow": 2.0})
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"fatigue.grip_snow": True})
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"fatigue.grip_snow": float("nan")})
    with pytest.raises(model_params.ParamError):
        model_params.validate_overrides({"fatigue.grip_rain": 0.9})
    assert model_params.validate_overrides({"fatigue.grip_snow": 0.9}) == {"fatigue.grip_snow": 0.9}
