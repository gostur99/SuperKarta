"""Реестр редактируемых параметров модели для калибровки.

В реестре — 36 параметров с заметным влиянием на POC по Morris-скринингу
(композитный эффект >= 5 % от максимума по 6 метрикам; отчёт
`data/morris_report.json`, 5 синтетических сценариев). Остальные коэффициенты
зафиксированы в модулях алгоритма и не редактируются из интерфейса.

Меняются только явно перечисленные константы; значения по умолчанию берутся
из модулей алгоритма. Overrides применяются на время одного расчёта и всегда
сохраняются в снимке результата, поэтому старые расчёты не зависят от будущих
изменений кода или настроек аккаунта.

Статус каждого параметра:
  * source     — коэффициент/граница из публикации или физическая константа;
  * prior      — приближённо перенесённое из литературы/модели стартовое значение;
  * assumption — экспертное допущение, не измерение.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import config
import fatigue
import movement
import profile as profile_mod
import simulate
import terrain
import weather

ALGORITHM_VERSION = "2026.12-hiker-poc-7"

STATUS_LABELS = {
    "source": "источник",
    "prior": "априорное (литература)",
    "assumption": "допущение",
}

GROUP_LABELS = {
    "energy": "Энергетика и профиль",
    "fatigue": "Усталость и погода",
    "movement": "Движение по местности",
    "behavior": "Поведение",
    "terrain": "Рельеф и вода",
}

# Допущения, не сводимые к одному числовому параметру (модель, протокол, ограничения).
ASSUMPTION_GROUPS: list[tuple[str, Any]] = [
    ("profile", profile_mod),
    ("fatigue", fatigue),
    ("movement", movement),
    ("terrain", terrain),
    ("weather", weather),
    ("simulate", simulate),
]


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
    status: str = "assumption"
    subkey: Any = None
    source_ref: str = ""

    @property
    def default(self) -> float:
        return float(_nested_get(getattr(self.module, self.attr), self.subkey))


def _nested_path(subkey: Any) -> tuple:
    if subkey is None:
        return ()
    return subkey if isinstance(subkey, tuple) else (subkey,)


def _nested_get(container: Any, subkey: Any) -> Any:
    path = _nested_path(subkey)
    out = container
    for part in path:
        out = out[part]
    return out


def _nested_set(container: Any, subkey: Any, value: float) -> None:
    path = _nested_path(subkey)
    parent = container
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = float(value)


def _spec(
    key: str, module: Any, attr: str, group: str, label: str, unit: str,
    min_: float, max_: float, step: float, description: str, source: str,
    status: str = "assumption", subkey: Any = None, source_ref: str = "",
) -> ParamSpec:
    return ParamSpec(
        key, module, attr, group, label, unit, min_, max_, step,
        description, source, status, subkey, source_ref,
    )


_BASE_SPECS: list[ParamSpec] = [
    # --- Профиль / энергетика ---
    _spec(
        "profile.o2_kj_per_l", profile_mod, "O2_KJ_PER_L",
        "energy", "Калорический эквивалент O2", "кДж/л", 15.0, 25.0, 0.1,
        "Перевод потребления O2 в метаболическую мощность (1 л O2 ≈ 20.9 кДж).",
        "стандартный физиологический эквивалент (RQ ≈ 0.96)", "source",
    ),
    _spec(
        "profile.sustainable_fraction", profile_mod, "SUSTAINABLE_FRACTION",
        "energy", "Доля VO2max в P_lim", "доля", 0.20, 0.80, 0.01,
        "Устойчивая доля VO2max на многочасовом переходе.",
        "допущение; в MOVE используется 40–69 % VO2max",
    ),
    _spec(
        "profile.w_prime_j", profile_mod, "DEFAULT_W_PRIME_J",
        "energy", "Анаэробная ёмкость W′", "Дж", 5000.0, 60000.0, 1000.0,
        "Запас R сверх аэробного предела.",
        "допущение порядка величины (20 кДж)",
    ),
    _spec(
        "profile.glycogen_j", profile_mod, "DEFAULT_GLYCOGEN_J",
        "energy", "Запас гликогена E_G", "Дж", 2_000_000.0, 20_000_000.0, 500_000.0,
        "Пищевой/гликогеновый ресурс G.",
        "допущение (~1900 ккал = 8 МДж)",
    ),
    # --- Усталость / погода ---
    _spec(
        "fatigue.k_rec_per_h", fatigue, "K_REC_PER_H",
        "fatigue", "Скорость восстановления R", "1/ч", 0.05, 3.0, 0.05,
        "Насколько быстро восстанавливается R при нагрузке ниже P_lim.",
        "допущение",
    ),
    _spec(
        "fatigue.g_floor", fatigue, "G_FLOOR",
        "fatigue", "Пол P_lim при G→0", "доля", 0.10, 1.0, 0.01,
        "Минимальная доля аэробного предела при исчерпании гликогена.",
        "допущение (0.35)",
    ),
    _spec(
        "fatigue.heat_ref_c", fatigue, "HEAT_REF_C",
        "fatigue", "Порог жары", "°C", 10.0, 35.0, 1.0,
        "Кажущаяся температура, с которой начинается жара.",
        "допущение (20 °C)",
    ),
    _spec(
        "fatigue.heat_floor", fatigue, "HEAT_FLOOR",
        "fatigue", "Пол жары для P_lim", "доля", 0.30, 1.0, 0.01,
        "Минимальный множитель P_lim от жары.",
        "допущение (0.65)",
    ),
    _spec(
        "fatigue.cold_slope_per_c", fatigue, "COLD_SLOPE_PER_C",
        "fatigue", "Холод: рост расхода P", "1/°C", 0.0, 0.06, 0.002,
        "Рост метаболической мощности на °C ниже 0 °C (wind chill).",
        "допущение по литературе (−10 °C: +18 % VO2, n=11)",
    ),

    _spec(
        "fatigue.grip_snow", fatigue, "GRIP_SNOW",
        "fatigue", "Сцепление: снегопад", "множитель", 0.5, 1.0, 0.01,
        "Прямой множитель скорости при полной интенсивности снегопада.",
        "допущение (0.90)",
    ),
    _spec(
        "fatigue.snowfall_ramp_cm_h", fatigue, "SNOWFALL_RAMP_CM_H",
        "fatigue", "Рампа снегопада: полный штраф", "см/ч", 0.05, 10.0, 0.05,
        "Порог интенсивности снегопада для полного штрафа сцепления; ниже — линейно.",
        "допущение (прежняя ступенька >0.5 см/ч)",
    ),
    _spec(
        "fatigue.grade_min", fatigue, "GRADE_MIN",
        "fatigue", "Pandolf: нижняя граница уклона", "м/м", -0.5, 0.0, 0.01,
        "Нижний предел уклона, на котором применяется формула Pandolf.",
        "Pandolf et al. (1977): −15 %", "source",
    ),
    # --- Движение по местности ---
    _spec(
        "movement.road_c_day", movement, "ROAD_C_DAY",
        "movement", "Дорога днём: коэффициент времени C", "C", 0.5, 3.0, 0.05,
        "Во сколько раз медленнее/быстрее движение вдоль дороги.",
        "допущение (как pavement 1.0)",
    ),
    _spec(
        "movement.road_c_night", movement, "ROAD_C_NIGHT",
        "movement", "Дорога ночью: коэффициент C", "C", 0.5, 5.0, 0.05,
        "Ночной коэффициент времени для дороги.",
        "допущение (1.67)",
    ),
    # --- Поведение ---
    _spec(
        "simulate.random_turn_sigma", simulate, "RANDOM_TURN_SIGMA",
        "behavior", "Случайное блуждание: поворот", "рад/шаг", 0.0, 1.5, 0.01,
        "СКО поворота за шаг 5 мин для стратегии random.",
        "допущение",
    ),
    _spec(
        "simulate.direction_turn_sigma", simulate, "DIRECTION_TURN_SIGMA",
        "behavior", "Движение по направлению: поворот", "рад/шаг", 0.0, 0.5, 0.005,
        "СКО случайного поворота для стратегии direction.",
        "допущение",
    ),
    _spec(
        "simulate.route_steer", simulate, "ROUTE_STEER",
        "behavior", "Выход на дорогу: сила притяжения", "доля", 0.0, 1.0, 0.01,
        "Доля поворота к дороге за шаг для стратегии route.",
        "допущение",
    ),
    _spec(
        "simulate.route_sigma", simulate, "ROUTE_SIGMA",
        "behavior", "Выход на дорогу: шум", "рад/шаг", 0.0, 0.5, 0.01,
        "СКО случайного поворота для стратегии route.",
        "допущение",
    ),
    _spec(
        "simulate.view_max_h", simulate, "VIEW_MAX_H",
        "behavior", "Обзорная точка: время подъёма", "ч", 0.5, 12.0, 0.5,
        "Сколько часов частица идёт к обзорной точке, затем останавливается.",
        "допущение (3 ч)",
    ),
    _spec(
        "simulate.decision_interval_h", simulate, "DEFAULT_DECISION_INTERVAL_H",
        "behavior", "Перевыбор поведения, ч", "ч", 0.0, 48.0, 0.25,
        "Интервал перевыбора поведения; 0 или значение ≥ горизонта T означают отсутствие промежуточных решений (в Morris диапазон ограничивать [0, T]).",
        "Hashimoto et al. 2026: DPT 3 ч — лучший Jaccard (~2 %)",
        "prior",
    ),
    # --- Рельеф и вода ---
]

# Числовые коэффициенты таблиц покрова и η: каждая ячейка — отдельный
# параметр реестра. Статус наследуется из паспорта движения.
# В реестре оставлены классы с заметным эффектом по Morris (5 сценариев).
_ACTIVE_COVER = {
    "day": {10, 30, 50, 60, 80, 100},
    "night": {10, 30, 60, 80, 100},
}
for _cid, _info in sorted(movement.COVER_TABLE.items()):
    _name = str(config.CLASSES.get(_cid, (_info.get("rgb", (0, 0, 0)), f"класс {_cid}"))[1])
    for _suffix, _table_key, _status_key, _source_key, _status_default in (
        ("day", "c", "status", "source", "assumption"),
        ("night", "c_night", "status_night", "source_night", "assumption"),
    ):
        if _cid not in _ACTIVE_COVER[_suffix]:
            continue
        _is_day = _suffix == "day"
        _movement_status = str(_info.get(_status_key, "expert"))
        _reg_status = "prior" if (_is_day and _movement_status == "approximate") else "assumption"
        _range_max = 15.0 if _is_day else 40.0
        _BASE_SPECS.append(_spec(
            f"movement.cover_c_{_cid}_{_suffix}", movement, "COVER_TABLE", "movement",
            f"Покров: {_name} ({'день' if _is_day else 'ночь'})", "C",
            0.5, _range_max, 0.05 if _is_day else 0.1,
            f"Коэффициент времени C для класса WorldCover {_cid} ({_name}), "
            f"{'день' if _is_day else 'ночь'}; C=1 — твёрдое покрытие.",
            str(_info.get(_source_key, _status_default)),
            _reg_status, (_cid, _table_key),
        ))

_ACTIVE_PANDOLF_ETA = {10, 30, 50, 60, 80}
for _cid, _eta in sorted(movement.PANDOLF_ETA.items()):
    if _cid not in _ACTIVE_PANDOLF_ETA:
        continue
    _name = str(config.CLASSES.get(_cid, ((0, 0, 0), f"класс {_cid}"))[1])
    _is_pandolf = _cid in (50, 30, 70)
    _BASE_SPECS.append(_spec(
        f"movement.pandolf_eta_{_cid}", movement, "PANDOLF_ETA", "movement",
        f"η Пандольфа: {_name}", "η", 0.8, 3.0, 0.05,
        f"Коэффициент рельефа η в формуле Pandolf для класса WorldCover {_cid} ({_name}).",
        "Pandolf et al. (1977)" if _is_pandolf else "экспертное допущение",
        "source" if _is_pandolf else "assumption", _cid,
    ))

# DOI/URL только для тех значений, для которых первоисточник известен и
# проверен; «источник» без ссылки — физическая/нормативная константа или
# ориентир, точное место в публикации ещё не сверено.
_SOURCE_REFS: dict[str, str] = {
    "fatigue.grade_min": "https://doi.org/10.1152/jappl.1977.43.4.577",
    "movement.pandolf_eta_30": "https://doi.org/10.1152/jappl.1977.43.4.577",
    "movement.pandolf_eta_50": "https://doi.org/10.1152/jappl.1977.43.4.577",

    "movement.cover_c_30_day": "https://doi.org/10.11141/ia.45.4",
    "movement.cover_c_50_day": "https://doi.org/10.11141/ia.45.4",
    "movement.cover_c_60_day": "https://doi.org/10.11141/ia.45.4",

    "simulate.decision_interval_h": "https://doi.org/10.1038/s41598-026-54411-5",
}

SPECS: tuple[ParamSpec, ...] = tuple(
    replace(s, source_ref=_SOURCE_REFS.get(s.key, "")) for s in _BASE_SPECS
)
BY_KEY: dict[str, ParamSpec] = {s.key: s for s in SPECS}
if len(BY_KEY) != len(SPECS):
    raise RuntimeError("model_params: дублирующиеся ключи в реестре")
for _s in SPECS:
    if _s.status not in STATUS_LABELS:
        raise RuntimeError(f"model_params: недопустимый статус {_s.status!r} у {_s.key}")


class ParamError(ValueError):
    """Некорректный ключ или значение калибровочного параметра."""


def status_counts() -> dict[str, int]:
    counts = {key: 0 for key in STATUS_LABELS}
    for s in SPECS:
        counts[s.status] += 1
    return counts


def calibration_note() -> str:
    """Короткая честная сводка о доказательности параметров и валидации."""
    c = status_counts()
    return (
        "Сценарная оценка: модель не калибрована на локальных данных; "
        f"параметров {len(SPECS)} (источник {c['source']}, априорные {c['prior']}, "
        f"допущения {c['assumption']}). 65 случаев Hashimoto et al. (2022) — "
        "внешний бенчмарк, внешняя валидность не подтверждена."
    )


def schema() -> dict:
    groups: dict[str, list[dict]] = {}
    status_counts_ = {key: 0 for key in STATUS_LABELS}
    for s in SPECS:
        status_counts_[s.status] += 1
        groups.setdefault(s.group, []).append({
            "key": s.key, "group": s.group, "label": s.label, "unit": s.unit,
            "default": s.default, "min": s.min, "max": s.max, "step": s.step,
            "description": s.description, "source": s.source, "source_ref": s.source_ref,
            "status": s.status,
        })
    assumptions = [
        {
            "group": gid,
            "label": GROUP_LABELS.get(gid, gid),
            "items": list(getattr(module, "ASSUMPTIONS", ())),
        }
        for gid, module in ASSUMPTION_GROUPS
        if getattr(module, "ASSUMPTIONS", None)
    ]
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "params_count": len(SPECS),
        "statuses": STATUS_LABELS,
        "status_counts": status_counts_,
        "disclaimer": calibration_note(),
        "calibration": {
            "calibrated_on_local_data": False,
            "external_validity": "not_confirmed",
            "benchmark": "Hashimoto et al. (2022), 65 случаев",
        },
        "groups": [
            {"id": gid, "label": GROUP_LABELS.get(gid, gid), "params": rows}
            for gid, rows in groups.items()
        ],
        "assumptions": assumptions,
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
        if isinstance(value, bool):
            raise ParamError(f"model_params.{key}: нужно число, не bool")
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
    """Хэш версии алгоритма и всех эффективных значений реестра.

    Одинаковый params_hash (при прочих равных входных данных: координаты,
    профиль, seed, погода, сетка) означает одинаковые коэффициенты расчёта.
    Override, равный значению по умолчанию, не меняет хэш.
    """
    values = {k: float(v) for k, v in sorted(effective_values(overrides).items())}
    payload = {"algorithm_version": ALGORITHM_VERSION, "values": values}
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
            old = getattr(spec.module, spec.attr)
            saved.append((spec.module, spec.attr, old))
            if spec.subkey is None:
                setattr(spec.module, spec.attr, float(value))
            else:
                # Таблицы (COVER_TABLE, PANDOLF_ETA, HEALTH_*): копия контейнера,
                # затем правка одного вложенного значения; исходный объект не мутируем.
                updated = copy.deepcopy(old)
                _nested_set(updated, spec.subkey, float(value))
                setattr(spec.module, spec.attr, updated)
        yield
    finally:
        for module, attr, old in reversed(saved):
            setattr(module, attr, old)
