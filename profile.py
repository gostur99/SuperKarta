"""Профиль потерявшегося: антропометрия, подготовка, груз, здоровье.

Минимум полей: возраст, пол, масса, рост (BMI), уровень подготовки (PAR 0–10),
вес груза, ограничения по здоровью, флаг защиты от непогоды (допущение).
Опыт и категория (грибник/хайкер/…) в скорость не входят — они относятся к
поведению.

VO2max оценивается по не-упражнёнческой формуле Jackson et al. (1990),
проверенной по цитированию в PMC11444349:
  VO2max (мл/кг/мин) = 56.363 + 1.921·PAR − 0.381·возраст − 0.754·BMI + 10.987·пол
  (пол = 1 мужской, 0 женский; PAR — шкала физической активности 0–10).

Перевод в мощность и доли — явные допущения (помечены ASSUMPTIONS).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

# Калорический эквивалент 1 л O2: ~20.9 кДж (RQ ≈ 0.96) -> 348.3 Вт на 1 л/мин.
# Допущение: применяем среднее значение 20.9 кДж/л. В ватты переводим в runtime,
# чтобы override profile.o2_kj_per_l действительно влиял на расчёт.
O2_KJ_PER_L = 20.9

# Допущение: доля VO2max, устойчивая на многочасовом переходе. В MOVE
# (Whaley, моделирование outdoor-скорости) используются 40–69% VO2max;
# берём середину нижней половины — 0.45 (для длительного пешего хода).
SUSTAINABLE_FRACTION = 0.45

# Допущение (порядок величины из литературы по W'): анаэробная ёмкость 20 кДж.
DEFAULT_W_PRIME_J = 20_000.0

# Допущение: запас гликогена ~8 МДж (~1900 ккал) на человека; тратится всегда.
DEFAULT_GLYCOGEN_J = 8_000_000.0

# Допущение: ограничения по здоровью — множитель аэробного предела и скорости.
HEALTH_AEROBIC = {"none": 1.0, "heart": 0.80, "lungs": 0.80, "chronic": 0.85, "frailty": 0.75, "mobility": 1.0}
HEALTH_SPEED = {"none": 1.0, "heart": 1.0, "lungs": 1.0, "chronic": 1.0, "frailty": 0.80, "mobility": 0.70}

# Диапазон применимости формулы Jackson et al. (1990): выборка 2009 взрослых
# (MeSH: adolescent/adult/aged; 9.7% женщин), точный возрастной диапазон
# первоисточника не извлечён. Вне [20, 79] формула не экстраполируется.
JACKSON_AGE_MIN = 20.0
JACKSON_AGE_MAX = 79.0
HEALTH_FACTORS = {
    "none": "без ограничений",
    "heart": "сердечно-сосудистые ограничения: P_lim ×0.80 (допущение)",
    "lungs": "дыхательные ограничения: P_lim ×0.80 (допущение)",
    "chronic": "хроническое заболевание: P_lim ×0.85 (допущение)",
    "frailty": "слабость/пожилой возраст: P_lim ×0.75, скорость ×0.80 (допущение)",
    "mobility": "ограничение подвижности: скорость ×0.70 (допущение)",
}

ASSUMPTIONS = [
    "VO2max: не-упражнёнческая формула Jackson et al. (1990) по возрасту, полу, BMI и PAR 0–10.",
    "Устойчивая мощность P_lim = 0.45·VO2max·масса·20.9 кДж/л (допущение, в диапазоне MOVE 40–69%).",
    "Анаэробная ёмкость W' = 20 кДж и запас гликогена E_G = 8 МДж — допущения порядка величины.",
    "Ограничения по здоровью — множители (допущения, см. HEALTH_FACTORS); опыт и категория в скорость не входят.",
    "Возраст для формулы Jackson et al. (1990) ограничен 20…79 годами: точный диапазон выборки "
    "первоисточника (2009 взрослых) не извлечён, вне диапазона расчёт запрещён (без экстраполяции).",
]


@dataclass(frozen=True)
class Profile:
    age: float = 40.0
    sex: str = "m"                 # "m" или "f"
    mass_kg: float = 75.0
    height_m: float = 1.75
    activity_rating: float = 5.0   # PAR 0..10 (Jackson 1990)
    pack_kg: float = 5.0
    health: str = "none"           # none / heart / lungs / chronic / frailty / mobility
    weather_protection: bool = False  # защита от непогоды (допущение)
    category: str = "hiker"

    def validate(self) -> "Profile":
        if self.sex not in ("m", "f"):
            raise ValueError("sex: ожидается 'm' или 'f'")
        if not (JACKSON_AGE_MIN <= self.age <= JACKSON_AGE_MAX):
            raise ValueError(
                f"age: {JACKSON_AGE_MIN:g}…{JACKSON_AGE_MAX:g} лет — диапазон применимости "
                "формулы Jackson et al. (1990); вне диапазона не экстраполируется"
            )
        if not (25 <= self.mass_kg <= 250):
            raise ValueError("mass_kg: 25…250 кг")
        if not (1.0 <= self.height_m <= 2.5):
            raise ValueError("height_m: 1.0…2.5 м")
        if not (0 <= self.activity_rating <= 10):
            raise ValueError("activity_rating: 0…10")
        if not (0 <= self.pack_kg <= 80):
            raise ValueError("pack_kg: 0…80 кг")
        if self.health not in HEALTH_AEROBIC or self.health not in HEALTH_SPEED:
            raise ValueError(f"health: неизвестное значение {self.health!r}")
        return self

    @property
    def bmi(self) -> float:
        return float(self.mass_kg / (self.height_m ** 2))

    @property
    def total_mass_kg(self) -> float:
        return float(self.mass_kg + self.pack_kg)

    @property
    def sex_value(self) -> float:
        return 1.0 if self.sex == "m" else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bmi"] = round(self.bmi, 2)
        return d


def vo2max_ml_kg_min(p: Profile) -> float:
    """Оценка VO2max (мл/кг/мин) по Jackson et al. (1990); вне диапазона возраста — ошибка."""
    if not (JACKSON_AGE_MIN <= float(p.age) <= JACKSON_AGE_MAX):
        raise ValueError(
            f"age: {JACKSON_AGE_MIN:g}…{JACKSON_AGE_MAX:g} лет — вне диапазона формулы Jackson et al. (1990)"
        )
    v = (
        56.363
        + 1.921 * float(p.activity_rating)
        - 0.381 * float(p.age)
        - 0.754 * p.bmi
        + 10.987 * p.sex_value
    )
    return float(max(10.0, min(90.0, v)))


def vo2max_watts(p: Profile) -> float:
    """Валовая метаболическая мощность на VO2max, Вт (1 л O2 ≈ O2_KJ_PER_L кДж)."""
    liters_per_min = vo2max_ml_kg_min(p) * p.mass_kg / 1000.0
    w_per_l_min = float(O2_KJ_PER_L) * 1000.0 / 60.0
    return float(max(1.0, liters_per_min * w_per_l_min))


def sustainable_power_w(p: Profile) -> float:
    """Базовый аэробный предел P_lim до поправок погоды/гликогена/бодрствования."""
    p = p.validate()
    base = SUSTAINABLE_FRACTION * vo2max_watts(p)
    return float(base * HEALTH_AEROBIC[p.health])


def speed_factor(p: Profile) -> float:
    """Множитель скорости от ограничений подвижности (допущение)."""
    return float(HEALTH_SPEED.get(p.health, 1.0))
