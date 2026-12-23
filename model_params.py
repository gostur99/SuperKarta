"""Реестр редактируемых параметров модели для калибровки.

Меняются только явно перечисленные константы; значения по умолчанию берутся
из модулей алгоритма. Overrides применяются на время одного расчёта и всегда
сохраняются в снимке результата, поэтому старые расчёты не зависят от будущих
изменений кода или настроек аккаунта.
"""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import fatigue
import movement
import profile as profile_mod
import simulate

ALGORITHM_VERSION = "2026.12-hiker-poc-1"


@dataclass(frozen=True)
class ParamSpec:
    key: str
    module: Any
    attr: str
    group: str
    label: str
    unit: str
    min: float
    max: float
    step: float
    description: str
    source: str

    @property
    def default(self) -> float:
        return float(getattr(self.module, self.attr))


SPECS: tuple[ParamSpec, ...] = (
    # --- Профиль / энергетика ---
    ParamSpec(
        "profile.sustainable_fraction", profile_mod, "SUSTAINABLE_FRACTION",
        "energy", "Доля VO2max в P_lim", "доля", 0.20, 0.80, 0.01,
        "Устойчивая доля VO2max на многочасовом переходе.",
        "допущение; в MOVE используется 40–69 % VO2max",
    ),
    ParamSpec(
        "profile.w_prime_j", profile_mod, "DEFAULT_W_PRIME_J",
        "energy", "Анаэробная ёмкость W′", "Дж", 5000.0, 60000.0, 1000.0,
        "Запас R сверх аэробного предела.",
        "допущение порядка величины (20 кДж)",
    ),
    ParamSpec(
        "profile.glycogen_j", profile_mod, "DEFAULT_GLYCOGEN_J",
        "energy", "Запас гликогена E_G", "Дж", 2_000_000.0, 20_000_000.0, 500_000.0,
        "Пищевой/гликогеновый ресурс G.",
        "допущение (~1900 ккал = 8 МДж)",
    ),
    # --- Усталость / погода ---
    ParamSpec(
        "fatigue.k_rec_per_h", fatigue, "K_REC_PER_H",
        "fatigue", "Скорость восстановления R", "1/ч", 0.05, 3.0, 0.05,
        "Насколько быстро восстанавливается R при нагрузке ниже P_lim.",
        "допущение",
    ),
    ParamSpec(
        "fatigue.g_floor", fatigue, "G_FLOOR",
        "fatigue", "Пол P_lim при G→0", "доля", 0.10, 1.0, 0.01,
        "Минимальная доля аэробного предела при исчерпании гликогена.",
        "допущение (0.35)",
    ),
    ParamSpec(
        "fatigue.heat_slope_per_c", fatigue, "HEAT_SLOPE_PER_C",
        "fatigue", "Жара: снижение P_lim", "1/°C", 0.0, 0.05, 0.002,
        "Снижение P_lim на °C кажущейся температуры выше порога.",
        "допущение по WBGT (+11 % времени, n=12)",
    ),
    ParamSpec(
        "fatigue.heat_ref_c", fatigue, "HEAT_REF_C",
        "fatigue", "Порог жары", "°C", 10.0, 35.0, 1.0,
        "Кажущаяся температура, с которой начинается жара.",
        "допущение (20 °C)",
    ),
    ParamSpec(
        "fatigue.heat_floor", fatigue, "HEAT_FLOOR",
        "fatigue", "Пол жары для P_lim", "доля", 0.30, 1.0, 0.01,
        "Минимальный множитель P_lim от жары.",
        "допущение (0.65)",
    ),
    ParamSpec(
        "fatigue.cold_slope_per_c", fatigue, "COLD_SLOPE_PER_C",
        "fatigue", "Холод: рост расхода P", "1/°C", 0.0, 0.06, 0.002,
        "Рост метаболической мощности на °C ниже 0 °C (wind chill).",
        "допущение по литературе (−10 °C: +18 % VO2, n=11)",
    ),
    ParamSpec(
        "fatigue.cold_max_drop_c", fatigue, "COLD_MAX_DROP_C",
        "fatigue", "Предел холода", "°C", 5.0, 40.0, 1.0,
        "Ниже этой кажущейся температуры поправка на холод не растёт.",
        "допущение (20 °C)",
    ),
    ParamSpec(
        "fatigue.awake_free_h", fatigue, "AWAKE_FREE_H",
        "fatigue", "Бодрствование без штрафа", "ч", 8.0, 24.0, 0.5,
        "Сколько часов бодрствования не снижают P_lim.",
        "допущение (16 ч)",
    ),
    ParamSpec(
        "fatigue.awake_decay_per_h", fatigue, "AWAKE_DECAY_PER_H",
        "fatigue", "Снижение P_lim от бодрствования", "1/ч", 0.0, 0.05, 0.002,
        "Падение P_lim за час сверх порога бодрствования.",
        "допущение (1 %/ч)",
    ),
    ParamSpec(
        "fatigue.awake_floor", fatigue, "AWAKE_FLOOR",
        "fatigue", "Пол бодрствования", "доля", 0.30, 1.0, 0.01,
        "Минимальный множитель P_lim при длительном бодрствовании.",
        "допущение (0.60)",
    ),
    ParamSpec(
        "fatigue.snow_eta_per_m", fatigue, "SNOW_ETA_PER_M",
        "fatigue", "Снег: добавка к η", "1/м", 0.0, 20.0, 0.5,
        "Рост коэффициента рельефа η с глубиной снега.",
        "допущение (Pandolf снег 1.8)",
    ),
    ParamSpec(
        "fatigue.snow_eta_max", fatigue, "SNOW_ETA_MAX",
        "fatigue", "Снег: предел добавки η", "η", 0.0, 2.0, 0.1,
        "Максимальная добавка к η от снега.",
        "допущение (0.8)",
    ),
    ParamSpec(
        "fatigue.grip_rain", fatigue, "GRIP_RAIN",
        "fatigue", "Сцепление: дождь", "множитель", 0.5, 1.0, 0.01,
        "Прямой множитель скорости при дожде.",
        "допущение (0.95)",
    ),
    ParamSpec(
        "fatigue.grip_snow", fatigue, "GRIP_SNOW",
        "fatigue", "Сцепление: снегопад", "множитель", 0.5, 1.0, 0.01,
        "Прямой множитель скорости при снегопаде.",
        "допущение (0.90)",
    ),
    # --- Движение по местности ---
    ParamSpec(
        "movement.road_c_day", movement, "ROAD_C_DAY",
        "movement", "Дорога днём: коэффициент времени C", "C", 0.5, 3.0, 0.05,
        "Во сколько раз медленнее/быстрее движение вдоль дороги.",
        "допущение (как pavement 1.0)",
    ),
    ParamSpec(
        "movement.road_c_night", movement, "ROAD_C_NIGHT",
        "movement", "Дорога ночью: коэффициент C", "C", 0.5, 5.0, 0.05,
        "Ночной коэффициент времени для дороги.",
        "допущение (1.67)",
    ),
    ParamSpec(
        "movement.river_c_day", movement, "RIVER_C_DAY",
        "movement", "Река/ручей днём: C", "C", 1.0, 12.0, 0.1,
        "Штраф клетки с линией реки/ручья OSM днём.",
        "допущение (3.5)",
    ),
    ParamSpec(
        "movement.river_c_night", movement, "RIVER_C_NIGHT",
        "movement", "Река/ручей ночью: C", "C", 1.0, 30.0, 0.1,
        "Штраф клетки с линией реки/ручья OSM ночью.",
        "допущение (11.67)",
    ),
    ParamSpec(
        "movement.ford_c_day", movement, "FORD_C_DAY",
        "movement", "Брод днём: C", "C", 1.0, 10.0, 0.1,
        "Штраф брода OSM днём.",
        "допущение (2.5)",
    ),
    ParamSpec(
        "movement.ford_c_night", movement, "FORD_C_NIGHT",
        "movement", "Брод ночью: C", "C", 1.0, 25.0, 0.1,
        "Штраф брода OSM ночью.",
        "допущение (8.33)",
    ),
    ParamSpec(
        "movement.narrow_water_c_day", movement, "NARROW_WATER_C_DAY",
        "movement", "Узкая вода днём: C", "C", 1.0, 20.0, 0.1,
        "Штраф узкой воды (ручья) по WorldCover днём.",
        "допущение (6.0)",
    ),
    ParamSpec(
        "movement.narrow_water_c_night", movement, "NARROW_WATER_C_NIGHT",
        "movement", "Узкая вода ночью: C", "C", 1.0, 40.0, 0.1,
        "Штраф узкой воды (ручья) по WorldCover ночью.",
        "допущение (20.0)",
    ),
    # --- Поведение ---
    ParamSpec(
        "simulate.random_turn_sigma", simulate, "RANDOM_TURN_SIGMA",
        "behavior", "Случайное блуждание: поворот", "рад/шаг", 0.0, 1.5, 0.01,
        "СКО поворота за шаг 5 мин для стратегии random.",
        "допущение",
    ),
    ParamSpec(
        "simulate.direction_turn_sigma", simulate, "DIRECTION_TURN_SIGMA",
        "behavior", "Движение по направлению: поворот", "рад/шаг", 0.0, 0.5, 0.005,
        "СКО случайного поворота для стратегии direction.",
        "допущение",
    ),
    ParamSpec(
        "simulate.route_steer", simulate, "ROUTE_STEER",
        "behavior", "Выход на дорогу: сила притяжения", "доля", 0.0, 1.0, 0.01,
        "Доля поворота к дороге за шаг для стратегии route.",
        "допущение",
    ),
    ParamSpec(
        "simulate.route_sigma", simulate, "ROUTE_SIGMA",
        "behavior", "Выход на дорогу: шум", "рад/шаг", 0.0, 0.5, 0.01,
        "СКО случайного поворота для стратегии route.",
        "допущение",
    ),
    ParamSpec(
        "simulate.view_steer", simulate, "VIEW_STEER",
        "behavior", "Обзорная точка: сила притяжения", "доля", 0.0, 1.0, 0.01,
        "Доля поворота к подъёму за шаг для стратегии view.",
        "допущение",
    ),
    ParamSpec(
        "simulate.view_max_h", simulate, "VIEW_MAX_H",
        "behavior", "Обзорная точка: время подъёма", "ч", 0.5, 12.0, 0.5,
        "Сколько часов частица идёт к обзорной точке, затем останавливается.",
        "допущение (3 ч)",
    ),
    ParamSpec(
        "simulate.backtrack_steer", simulate, "BACKTRACK_STEER",
        "behavior", "Возврат по следу: сила притяжения", "доля", 0.0, 1.0, 0.01,
        "Доля поворота к предыдущей точке собственного следа за шаг для стратегии backtrack.",
        "допущение",
    ),
    ParamSpec(
        "simulate.decision_interval_h", simulate, "DEFAULT_DECISION_INTERVAL_H",
        "behavior", "Перевыбор поведения, ч", "ч", 0.0, 48.0, 0.25,
        "Интервал временных точек принятия решения (0 — не перевыбирать).",
        "Hashimoto et al. 2026: DPT 3 ч — лучший Jaccard (~2 %)",
    ),
    ParamSpec(
        "simulate.contour_elev_threshold_m", simulate, "CONTOUR_ELEV_THRESHOLD_M",
        "behavior", "Контуринг: порог Δвысоты", "м", 0.1, 50.0, 0.5,
        "Допустимое изменение высоты на клетку для выбора передней клетки при contour.",
        "допущение; значение порога из SI Hashimoto 2026 не извлечено",
    ),
)

BY_KEY: dict[str, ParamSpec] = {s.key: s for s in SPECS}


class ParamError(ValueError):
    """Некорректный ключ или значение калибровочного параметра."""


def schema() -> dict:
    groups: dict[str, list[dict]] = {}
    for s in SPECS:
        groups.setdefault(s.group, []).append({
            "key": s.key, "group": s.group, "label": s.label, "unit": s.unit,
            "default": s.default, "min": s.min, "max": s.max, "step": s.step,
            "description": s.description, "source": s.source,
        })
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "groups": [
            {"id": gid, "params": rows}
            for gid, rows in groups.items()
        ],
        "defaults": {s.key: s.default for s in SPECS},
    }


def validate_overrides(raw: dict[str, Any] | None) -> dict[str, float]:
    """Проверить частичные overrides; неизвестные ключи отклоняются."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ParamError("model_params: ожидается объект {ключ: число}")
    out: dict[str, float] = {}
    for key, value in raw.items():
        spec = BY_KEY.get(str(key))
        if spec is None:
            raise ParamError(f"model_params: неизвестный параметр {key!r}")
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            raise ParamError(f"model_params.{key}: нужно число") from exc
        if not math.isfinite(v):
            raise ParamError(f"model_params.{key}: значение должно быть конечным")
        if v < spec.min or v > spec.max:
            raise ParamError(
                f"model_params.{key}: {v:g} вне диапазона {spec.min:g}…{spec.max:g} {spec.unit}"
            )
        out[key] = v
    return out


def effective_values(overrides: dict[str, float] | None = None) -> dict[str, float]:
    ov = overrides or {}
    return {s.key: float(ov.get(s.key, s.default)) for s in SPECS}


def params_hash(overrides: dict[str, float] | None = None) -> str:
    payload = {
        "algorithm_version": ALGORITHM_VERSION,
        "overrides": {k: round(float(v), 10) for k, v in sorted((overrides or {}).items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def describe_overrides(overrides: dict[str, float] | None) -> list[str]:
    rows = []
    for key, value in sorted((overrides or {}).items()):
        spec = BY_KEY.get(key)
        if spec:
            rows.append(f"{spec.label} = {value:g} {spec.unit}".strip())
    return rows


@contextmanager
def apply_overrides(overrides: dict[str, float] | None):
    """Временно подставить overrides в модули; вызывать под общей блокировкой расчёта."""
    ov = validate_overrides(overrides)
    saved: list[tuple[Any, str, Any]] = []
    try:
        for key, value in ov.items():
            spec = BY_KEY[key]
            saved.append((spec.module, spec.attr, getattr(spec.module, spec.attr)))
            setattr(spec.module, spec.attr, float(value))
        yield
    finally:
        for module, attr, old in reversed(saved):
            setattr(module, attr, old)
