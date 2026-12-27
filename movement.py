"""Модель скорости движения для расчёта дальности ухода.

Здесь собраны только параметры движения по местности и их происхождение.
Всё, что не подтверждено измерениями, явно помечено как приближение или
экспертное допущение — см. `COVER_TABLE`, `ROAD_C_DAY`/`RIVER_C_DAY`,
`PANDOLF_ETA`.

Проверено по первоисточнику (de Gruchy et al. 2017, Internet Archaeology 45,
doi:10.11141/ia.45.4, таблица 2):
  * коэффициенты — относительное время прохождения ровных участков
    (pavement = 1.00; скорость = базисная / C): lawn grass 1.03,
    loose beach sand 1.19, disturbed ground 1.24, tall grassland 1.35,
    bog 1.79; decayed asphalt/gravel значимо не отличается от 1.00;
  * уклон в C не входит: замеры шли по выровненным отрезкам, slope
    рассматривается отдельно (поэтому Тоблер и C не дублируют друг друга);
  * выборка: 10 взрослых 20–50 лет, Великобритания (Дарем/Тайнсайд),
    отрезки 50–200 м; густой тайги, бурелома, глубокого снега и воды в
    выборке нет — для них только экспертные допущения;
  * ночь в исследовании не измерялась: ночной столбец — экспертное
    допущение по военным ориентирам (0.5–0.7 дороги, 0.2–0.4 лес),
    отдельный ночной множитель поверх таблицы не применяется.
"""
from __future__ import annotations

import numpy as np

UNKNOWN_COVER_C_DAY = 1.50
UNKNOWN_COVER_C_NIGHT = 3.75
UNKNOWN_COVER_SOURCE = "неизвестный покров (нет данных WorldCover); экспертное допущение"

NIGHT_NOTE = "ночное экспертное допущение (ориентиры: 0.5–0.7 дороги, 0.2–0.4 лес); не измерение"
DAY_EXPERT = "эмпирики нет; экспертное допущение"

# Покров: коэффициент времени C (во сколько раз дольше, чем по pavement 1.0).
# Классы — id ESA WorldCover 2021. day — днём, night — ночью (экспертное).
COVER_TABLE: dict[int, dict[str, object]] = {
    50: {
        "c": 1.00, "c_night": 1.67, "status": "approximate", "status_night": "expert",
        "source": "de Gruchy 2017: pavement 1.00; застройка ≈ твёрдое покрытие",
        "source_night": NIGHT_NOTE,
    },
    30: {
        "c": 1.03, "c_night": 2.58, "status": "approximate", "status_night": "expert",
        "source": "de Gruchy 2017: lawn grass 1.03; диапазон 1.03–1.35 (высокотравье)",
        "source_night": NIGHT_NOTE,
    },
    60: {
        "c": 1.24, "c_night": 3.10, "status": "approximate", "status_night": "expert",
        "source": "de Gruchy 2017: disturbed ground 1.24; песок 1.19",
        "source_night": NIGHT_NOTE,
    },
    20: {
        "c": 1.35, "c_night": 3.86, "status": "approximate", "status_night": "expert",
        "source": "de Gruchy 2017: tall grassland 1.35; кустарник плотнее — верх не измерен",
        "source_night": NIGHT_NOTE,
    },
    90: {
        "c": 1.79, "c_night": 7.16, "status": "approximate", "status_night": "expert",
        "source": "de Gruchy 2017: bog 1.79; глубокая топь Коми может быть дороже",
        "source_night": NIGHT_NOTE,
    },
    10: {
        "c": 2.00, "c_night": 6.67, "status": "expert", "status_night": "expert",
        "source": "лес/тайга: " + DAY_EXPERT + " (скорость ×0.5); бурелом не отделён",
        "source_night": NIGHT_NOTE,
    },
    40: {
        "c": 1.30, "c_night": 3.25, "status": "expert", "status_night": "expert",
        "source": "пашня/поле: " + DAY_EXPERT,
        "source_night": NIGHT_NOTE,
    },
    70: {
        "c": 2.00, "c_night": 6.67, "status": "expert", "status_night": "expert",
        "source": "снег/лёд: " + DAY_EXPERT + " (глубокий снег ×0.5); сезон не различается",
        "source_night": NIGHT_NOTE,
    },
    80: {
        "c": 6.00, "c_night": 20.00, "status": "expert", "status_night": "expert",
        "source": "вода: очень дорого, но проходимо; " + DAY_EXPERT,
        "source_night": NIGHT_NOTE,
    },
    95: {
        "c": 2.00, "c_night": 6.67, "status": "expert", "status_night": "expert",
        "source": "мангры: " + DAY_EXPERT + " (вне региона)",
        "source_night": NIGHT_NOTE,
    },
    100: {
        "c": 1.50, "c_night": 3.75, "status": "expert", "status_night": "expert",
        "source": "мхи/лишайники (тундра): " + DAY_EXPERT,
        "source_night": NIGHT_NOTE,
    },
}

# Линейные объекты OSM: коэффициенты времени по дню/ночи (экспертные допущения).
ROAD_C_DAY = 1.00            # дорога/тропа вдоль ребра: как pavement
ROAD_C_NIGHT = 1.67
BRIDGE_C_DAY = 1.00          # настил моста: без штрафа воды
BRIDGE_C_NIGHT = 1.67
RIVER_C_DAY = 3.50           # клетка с линией реки/ручья OSM
RIVER_C_NIGHT = 11.67
FORD_C_DAY = 2.50            # брод OSM: пересечение дешевле воды
FORD_C_NIGHT = 8.33
NARROW_WATER_C_DAY = 6.0     # ручей/узкая вода (WorldCover): дорого, но проходимо
NARROW_WATER_C_NIGHT = 20.0

# Порог только для ФЛАГА «скорость вне диапазона калибровки», не ограничение.
CALIBRATION_MIN_KMH = 0.80

# Коэффициент рельефа η в формуле Пандольфа (метаболическая мощность).
# Pandolf, Givoni & Goldman (1977): твёрдое покрытие 1.0, трава 1.1,
# болото 1.2, песок 1.5, глубокий снег 1.8. Остальные классы — допущения.
PANDOLF_ETA: dict[int, float] = {
    50: 1.0,   # застройка/твёрдое покрытие (Pandolf)
    30: 1.1,   # луг/трава (Pandolf)
    90: 1.3,   # болото (Pandolf swamp 1.2; верх — допущение)
    60: 1.2,   # открытый грунт (допущение; песок 1.5)
    20: 1.3,   # кустарник (допущение)
    10: 1.3,   # лес/тайга (допущение)
    40: 1.2,   # пашня/поле (допущение)
    70: 1.8,   # снег/лёд (Pandolf глубокий снег)
    80: 1.5,   # вода (допущение)
    95: 1.5,   # мангры (допущение)
    100: 1.2,  # мхи/лишайники (допущение)
}
UNKNOWN_COVER_ETA = 1.5

# Что важно знать пользователю о происхождении коэффициентов движения.
ASSUMPTIONS = [
    "Коэффициенты покрова (COVER_TABLE): дневные значения опираются на de Gruchy et al. "
    "(2017, Internet Archaeology 45, табл. 2: pavement 1.00, трава 1.03–1.35, рыхлый грунт 1.24, "
    "болото 1.79; выборка 10 взрослых, ровные отрезки); перенос на классы WorldCover приблизителен "
    "(статус «априорное»). Лес, кустарник, пашня, мангры, мхи — экспертные допущения.",
    "Ночные коэффициенты C — экспертные допущения по военным ориентирам (0.5–0.7 дороги, "
    "0.2–0.4 леса); ночь в исходных измерениях не исследовалась.",
    "Линейные объекты OSM (дороги, мосты, реки/ручьи, броды) и узкая вода — экспертные "
    "коэффициенты времени; мост/брод меняют стоимость только на клетках с водой/ручьями.",
    "η Пандольфа: твёрдое покрытие 1.0, трава 1.1, снег 1.8 — из Pandolf et al. (1977); "
    "остальные классы и η для неизвестного покрова — допущения.",
    "Пороги воды (config.WATER_WIDE_FRAC, WATER_NARROW_FRAC) и снега — экспертные допущения.",
]


def cover_eta(fractions: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    """Доли классов -> средневзвешенный коэффициент рельефа η (n×n, float32)."""
    ids = [int(x) for x in class_ids]
    n = fractions.shape[1]
    denom = np.zeros((n, n), dtype=np.float64)
    weighted = np.zeros((n, n), dtype=np.float64)
    for k, cid in enumerate(ids):
        f = np.asarray(fractions[k], dtype=np.float64)
        denom += f
        weighted += f * PANDOLF_ETA.get(cid, UNKNOWN_COVER_ETA)
    known = denom > 1e-6
    out = np.full((n, n), UNKNOWN_COVER_ETA, dtype=np.float32)
    np.divide(weighted, denom, out=out, where=known)
    return out

MODEL_INFO: dict[str, object] = {
    "slope": {
        "name": "Tobler (1993)",
        "formula": "v = 6 * exp(-3.5 * |s + 0.05|), км/ч; s = dz / dx (м/м)",
        "status": "эмпирическая формула; на ровном s=0 даёт ≈5.04 км/ч",
        "note": "базовая скорость модели, не универсальная скорость человека",
    },
    "cover": {
        "name": "de Gruchy et al. (2017), doi:10.11141/ia.45.4",
        "formula": "v = v_Тоблер / C; C — коэффициент времени (таблица COVER_TABLE)",
        "checked": "замеры на выровненных отрезках; уклон в C не входит; 10 взрослых 20–50 лет, Великобритания; тайга, бурелом, глубокий снег и вода не измерялись",
        "status": "часть классов приближённо перенесена с WorldCover; остальные — экспертные допущения",
    },
    "water": {
        "status": "экспертное допущение: широкая вода WorldCover (~>50–80 м) — жёсткий барьер; "
                  "мост/брод действуют только на клетках с водой/мелкими ручьями (не открывают широкую воду и всю клетку); "
                  "узкая вода (ручьи) проходима с высоким C",
        "wide_rule": "эрозия 1 px (ручьи 1–2 px исчезают) + дилатация 2 px; доля в клетке ≥ порога -> барьер",
        "narrow_c": [NARROW_WATER_C_DAY, NARROW_WATER_C_NIGHT],
        "road_c": [ROAD_C_DAY, ROAD_C_NIGHT],
        "bridge_c": [BRIDGE_C_DAY, BRIDGE_C_NIGHT],
        "river_line_c": [RIVER_C_DAY, RIVER_C_NIGHT],
        "ford_c": [FORD_C_DAY, FORD_C_NIGHT],
    },
    "terrain_barrier": {
        "name": "Барьер крутизны",
        "formula": "|∇z| > tan(max_slope_deg) -> клетка непроходима",
        "default_max_slope_deg": 45.0,
        "status": "экспертное допущение (Tobler/Pandolf работают до ~45°; проверить атрибуцию); "
                  "DEM ~73 м грубый — уклон на скалах/обрывах приблизителен",
    },
    "energy": {
        "name": "Pandolf, Givoni & Goldman (1977)",
        "formula": "P = 1.5W + 2.0(W+L)(L/W)² + η(W+L)(1.5v² + 0.35·v·grade%)",
        "eta": "см. PANDOLF_ETA (твёрдое 1.0, трава 1.1, снег 1.8 по Pandolf; остальные — допущения)",
    },
    "night": {
        "status": "экспериментальный режим: ночные C — экспертные допущения (см. COVER_TABLE); в режиме «только днём» ночью движения нет",
    },
    "calibration": {
        "status": "коэффициенты не откалиброваны на случаях Коми/России; публичной пообъектной базы нет",
        "low_speed_flag_kmh": CALIBRATION_MIN_KMH,
        "note": "скорость ниже порога только помечается флагом; глобального минимума скорости нет",
    },
}


def tobler_speed_kmh(slope: np.ndarray | float) -> np.ndarray | float:
    """Базовая скорость Тоблера по уклону s = dz/dx (м/м); сохраняет dtype массива."""
    s = np.asarray(slope)
    return 6.0 * np.exp(-3.5 * np.abs(s + 0.05))


def cover_costs(
    fractions: np.ndarray, class_ids: np.ndarray, night: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Доли классов по клеткам -> (C_покрова, known, expert_share).

    C — средневзвешенный коэффициент времени по клетке (день или ночь);
    клетки без известных классов получают UNKNOWN_COVER_C и known=False.
    expert_share — доля площади клетки, где коэффициент не из измерений.
    """
    ids = [int(x) for x in class_ids]
    n = fractions.shape[1]
    unknown_c = UNKNOWN_COVER_C_NIGHT if night else UNKNOWN_COVER_C_DAY
    denom = np.zeros((n, n), dtype=np.float64)
    weighted = np.zeros((n, n), dtype=np.float64)
    expert_sum = np.zeros((n, n), dtype=np.float64)

    for k, cid in enumerate(ids):
        f = np.asarray(fractions[k], dtype=np.float64)
        entry = COVER_TABLE.get(cid)
        if entry:
            c = float(entry["c_night"] if night else entry["c"])
            status = str(entry["status_night"] if night else entry["status"])
        else:
            c, status = unknown_c, "expert"
        denom += f
        weighted += f * c
        if status == "expert":
            expert_sum += f

    known = denom > 1e-6
    c_cell = np.full((n, n), unknown_c, dtype=np.float32)
    np.divide(weighted, denom, out=c_cell, where=known)
    expert_share = np.ones((n, n), dtype=np.float64)
    np.divide(expert_sum, denom, out=expert_share, where=known)
    return c_cell, known, expert_share.astype(np.float32)


def table_summary() -> list[dict]:
    """Таблица коэффициентов для API/интерфейса (прозрачность)."""
    rows = []
    for cid, info in sorted(COVER_TABLE.items()):
        rows.append({
            "class_id": cid,
            "c_day": info["c"], "status_day": info["status"], "source_day": info["source"],
            "c_night": info["c_night"], "status_night": info["status_night"], "source_night": info["source_night"],
        })
    rows.append({
        "class_id": None,
        "c_day": UNKNOWN_COVER_C_DAY, "status_day": "expert", "source_day": UNKNOWN_COVER_SOURCE,
        "c_night": UNKNOWN_COVER_C_NIGHT, "status_night": "expert", "source_night": NIGHT_NOTE,
    })
    return rows
