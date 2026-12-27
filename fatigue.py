"""Физика усталости: мощность, два ресурса R и G, погодные поправки.

Модель (согласованные требования):
  * P — метаболическая мощность, Вт (Pandolf, Givoni & Goldman 1977):
        P = 1.5·W + 2.0·(W+L)·(L/W)² + η·(W+L)·(1.5·v² + 0.35·v·grade%)
    W — масса тела, L — груз, v — м/с, grade% — уклон в процентах, η — рельеф.
  * R ∈ [0,1] — запас сверх аэробного предела (W' = 20 кДж, допущение):
        P > P_lim_eff:  Ṙ = −(P − P_lim_eff)/W'
        P ≤ P_lim_eff:  Ṙ = k_rec·(1−R)·(P_lim_eff−P)/P_lim_eff
  * R=0 не блокирует движение: мощность ограничивается P_lim_eff, скорость
    снижается до v_lim (Pandolf(v_lim)=P_lim_eff), платим временем.
  * G ∈ [0,1] — пищевой/гликогеновый ресурс (E_G = 8 МДж, допущение):
        Ġ = −P/E_G в движении и покое (в покое P = P_basal при v=0).
    При G→0 P_lim_eff падает до пола 0.35·P_lim (не до нуля).
  * P_lim_eff = P_lim_база · f(G) · f(жара) · f(бодрствование),
    и не ниже 1.05·P_basal.
  * Погода без двойного штрафа: жара снижает P_lim, холод повышает P через
    кажущуюся температуру (wind chill), снег — через η; прямой множитель
    скорости только за сцепление (дождь/снегопад) и видимость не моделируется.
  * Ночь/отдых: R восстанавливается, G тратится; холод/осадки без защиты
    ускоряют расход G (дрожь/согревание) — допущение.

Все коэффициенты, не взятые из измерений, помечены ASSUMPTIONS.
"""
from __future__ import annotations

import numpy as np

import movement
from weather import WeatherSample

# --- Допущения (не измерения) ---
K_REC_PER_H = 0.5          # скорость восстановления R, 1/ч
G_FLOOR = 0.35             # пол P_lim_eff при G→0 (доля от P_lim)
HEAT_REF_C = 20.0          # с этой кажущейся температуры начинается жара
HEAT_SLOPE_PER_C = 0.01    # −1% P_lim на °C (WBGT 31.6 vs 19.0: +11% времени, n=12)
HEAT_FLOOR = 0.65
COLD_SLOPE_PER_C = 0.018   # +1.8% P на °C ниже 0 (−10 °C: +18% VO2, n=11)
COLD_MAX_DROP_C = 20.0
AWAKE_FREE_H = 16.0        # первые 16 ч бодрствования без штрафа
AWAKE_DECAY_PER_H = 0.01   # далее −1% P_lim в час
AWAKE_FLOOR = 0.60
SNOW_ETA_PER_M = 8.0       # +0.8 η на 0.1 м снега (Pandolf снег 1.8)
SNOW_ETA_MAX = 0.8
REST_COLD_SLOPE = 0.05     # +5% расхода в покое на °C ниже 0 без защиты
REST_COLD_MAX = 0.5
REST_WET_FACTOR = 1.2      # дождь/снегопад без укрытия в покое (при полной интенсивности)
GRIP_RAIN = 0.95           # мокрое покрытие (допущение)
GRIP_SNOW = 0.90           # снегопад (допущение)
# Непрерывная рампа осадков: 0 при 0, полный штраф при >= порога.
# Порог 0.5 — прежняя ступенька >0.5 мм/ч (или см/ч), источник функции не измерен — допущение.
PRECIP_RAMP_MM_H = 0.5
SNOWFALL_RAMP_CM_H = 0.5
GRADE_MIN, GRADE_MAX = -0.15, 0.50  # предел применимости Pandolf

ASSUMPTIONS = [
    "Pandolf et al. (1977): P = 1.5W + 2.0(W+L)(L/W)² + η(W+L)(1.5v² + 0.35·v·grade%), уклон ограничен −15…+50%.",
    "η классов покрова: твёрдое 1.0, трава 1.1, болото 1.3, снег 1.8 (Pandolf); лес/кустарник/пашня и др. — допущения (movement.PANDOLF_ETA).",
    "R: W'=20 кДж, восстановление k_rec=0.5/ч — допущения порядка величины.",
    "G: E_G=8 МДж (~1900 ккал); при G→0 P_lim падает до пола 0.35·P_lim — допущения.",
    "Жара: −1% P_lim на °C выше 20 °C кажущейся (до 0.65); холод: +1.8% P на °C ниже 0 °C (до −20 °C) — допущения по WBGT/+11% времени и −10 °C/+18% VO2.",
    "Снег: η += 0.8 на 0.1 м глубины (до +0.8); сцепление: дождь ×0.95, снегопад ×0.90 — допущения.",
    "Бодрствование: без штрафа до 16 ч, далее −1% P_lim в час (пол 0.60); сон ночью при отдыхе восстанавливает бодрствование — допущение.",
    "В покое холод без защиты ускоряет расход G до +50% при −10 °C, осадки ×1.2 — допущение.",
    "Защита от непогоды (weather_protection): отменяет холодовую надбавку к расходу при движении "
    "и холод/осадки в покое; снег на местности (η, сцепление), покров, уклон, вода и жара остаются — допущение.",
    "Осадки/снегопад влияют на сцепление и расход в покое непрерывной рампой от 0 до порога "
    "(0.5 мм/ч и 0.5 см/ч): при пороге — прежние ×0.95/×0.90 и ×1.2, функция рампы — допущение.",
]


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def p_basal_w(mass_kg, load_kg) -> np.ndarray:
    """Мощность покоя из Pandolf при v=0 (Вт)."""
    W = _as_array(mass_kg)
    L = _as_array(load_kg)
    return 1.5 * W + 2.0 * (W + L) * (L / W) ** 2


def pandolf_w(v_ms, slope, mass_kg, load_kg, eta=1.0) -> np.ndarray:
    """Метаболическая мощность (Вт), не ниже P_basal; векторизовано."""
    v = np.maximum(_as_array(v_ms), 0.0)
    s = np.clip(_as_array(slope), GRADE_MIN, GRADE_MAX)
    W = _as_array(mass_kg)
    L = _as_array(load_kg)
    e = _as_array(eta)
    basal = p_basal_w(W, L)
    p = basal + e * (W + L) * (1.5 * v * v + 0.35 * v * (s * 100.0))
    return np.maximum(p, basal)


def v_from_power_ms(p_target, slope, mass_kg, load_kg, eta=1.0) -> np.ndarray:
    """Скорость (м/с), при которой Pandolf даёт p_target; 0 если p_target<=P_basal."""
    pt = _as_array(p_target)
    s = np.clip(_as_array(slope), GRADE_MIN, GRADE_MAX)
    W = _as_array(mass_kg)
    L = _as_array(load_kg)
    e = _as_array(eta)
    basal = p_basal_w(W, L)
    wsum = e * (W + L)
    A = 1.5 * wsum
    B = 0.35 * wsum * (s * 100.0)
    C = basal - pt
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    v = (-B + np.sqrt(disc)) / (2.0 * np.maximum(A, 1e-9))
    return np.where(pt > basal, np.maximum(v, 0.0), 0.0)


def terrain_speed_kmh(slope, c_cover, grip=1.0):
    """Скорость по местности: Тоблер / C покрова · сцепление (км/ч)."""
    return movement.tobler_speed_kmh(_as_array(slope)) / np.maximum(_as_array(c_cover), 1e-6) * _as_array(grip)


# --------------------------------------------------------------------------
# Погодные поправки (без двойного штрафа)
# --------------------------------------------------------------------------
def heat_p_lim_factor(apparent_c) -> np.ndarray:
    a = _as_array(apparent_c)
    f = 1.0 - HEAT_SLOPE_PER_C * np.maximum(a - HEAT_REF_C, 0.0)
    return np.clip(f, HEAT_FLOOR, 1.0)


def cold_p_factor(apparent_c) -> np.ndarray:
    a = _as_array(apparent_c)
    drop = np.minimum(np.maximum(-a, 0.0), COLD_MAX_DROP_C)
    return 1.0 + COLD_SLOPE_PER_C * drop


def snow_eta_add(snow_depth_m) -> np.ndarray:
    d = np.maximum(_as_array(snow_depth_m), 0.0)
    return np.minimum(SNOW_ETA_PER_M * d, SNOW_ETA_MAX)


def _ramp(value, threshold) -> np.ndarray:
    """0…1: линейная рампа от 0 до порога (порог > 0)."""
    v = np.maximum(_as_array(value), 0.0)
    t = float(threshold)
    if t <= 0.0:
        return (v > 0.0).astype(np.float64)
    return np.clip(v / t, 0.0, 1.0)


def grip_factor(precip_mm_h, snowfall_cm_h) -> np.ndarray:
    """Непрерывный множитель сцепления: 1 при 0, GRIP_* при осадках ≥ порога."""
    r = _ramp(precip_mm_h, PRECIP_RAMP_MM_H)
    s = _ramp(snowfall_cm_h, SNOWFALL_RAMP_CM_H)
    out = 1.0 - (1.0 - GRIP_RAIN) * r
    out = out * (1.0 - (1.0 - GRIP_SNOW) * s)
    return out.astype(np.float64)


def rest_energy_factor(sample: WeatherSample, protected: bool = False) -> float:
    """Множитель расхода G в покое: холод/осадки без защиты (допущение)."""
    if protected:
        return 1.0
    f = 1.0
    cold = min(max(-float(sample.apparent_c), 0.0), 10.0)
    if cold > 0:
        f += REST_COLD_SLOPE * cold
        f = min(f, 1.0 + REST_COLD_MAX)
    wet = max(
        float(_ramp(sample.precip_mm_h, PRECIP_RAMP_MM_H)),
        float(_ramp(sample.snowfall_cm_h, SNOWFALL_RAMP_CM_H)),
    )
    f *= 1.0 + (REST_WET_FACTOR - 1.0) * wet
    return float(f)


def alertness_factor(awake_h) -> np.ndarray:
    a = _as_array(awake_h)
    f = 1.0 - AWAKE_DECAY_PER_H * np.maximum(a - AWAKE_FREE_H, 0.0)
    return np.clip(f, AWAKE_FLOOR, 1.0)


def p_lim_eff(
    p_lim_base, G, sample: WeatherSample, awake_h, mass_kg, load_kg
) -> np.ndarray:
    """Эффективный аэробный предел с учётом G, погоды и бодрствования."""
    g = np.clip(_as_array(G), 0.0, 1.0)
    g_factor = G_FLOOR + (1.0 - G_FLOOR) * g
    out = (
        _as_array(p_lim_base)
        * g_factor
        * heat_p_lim_factor(sample.apparent_c)
        * alertness_factor(awake_h)
    )
    floor = p_basal_w(mass_kg, load_kg) * 1.05
    return np.maximum(out, floor)


# --------------------------------------------------------------------------
# Шаг состояния
# --------------------------------------------------------------------------
def advance(
    R,
    G,
    awake_h,
    moving,
    v_terrain_ms,
    slope,
    eta_cover,
    sample: WeatherSample,
    dt_h: float,
    *,
    p_lim_base,
    mass_kg,
    load_kg,
    w_prime_j,
    e_glycogen_j,
    protected: bool = False,
    is_night: bool = False,
) -> dict:
    """Один шаг dt_h часов для массива частиц (или скаляров).

    Возвращает словарь массивов: R, G, awake_h, dist_m (пройденный путь за шаг),
    v_ms (фактическая скорость), power_w, p_lim_w, exhausted (доля шага при R=0).
    """
    R0 = np.clip(_as_array(R), 0.0, 1.0)
    G0 = np.clip(_as_array(G), 0.0, 1.0)
    A0 = _as_array(awake_h)
    mov = np.asarray(moving, dtype=bool)
    vt = np.maximum(_as_array(v_terrain_ms), 0.0)
    sl = _as_array(slope)
    eta = _as_array(eta_cover) + snow_eta_add(sample.snow_depth_m)
    W = _as_array(mass_kg)
    L = _as_array(load_kg)
    wp = float(w_prime_j)
    eg = float(e_glycogen_j)
    dt = float(dt_h)
    dt_s = dt * 3600.0

    basal = p_basal_w(W, L)
    P_lim = p_lim_eff(p_lim_base, G0, sample, A0, W, L)
    # Защита от непогоды: личная экипировка снимает холодовую надбавку к
    # расходу в движении (cold_p_factor); снег/покров, уклон, вода и жара остаются.
    cold = 1.0 if protected else float(cold_p_factor(sample.apparent_c))
    grip = float(grip_factor(sample.precip_mm_h, sample.snowfall_cm_h))

    shape = np.broadcast(R0, G0, A0, mov, vt, sl, eta, P_lim).shape
    R1 = np.broadcast_to(R0, shape).copy()
    G1 = np.broadcast_to(G0, shape).copy()
    A1 = np.broadcast_to(A0, shape).copy()
    dist = np.zeros(shape, dtype=np.float64)
    v_act = np.zeros(shape, dtype=np.float64)
    p_avg = np.zeros(shape, dtype=np.float64)
    famished = np.zeros(shape, dtype=np.float64)

    # --- отдых / сон ---
    rest = ~mov
    if np.any(rest):
        p_rest = np.broadcast_to(basal, shape) * rest_energy_factor(sample, protected)
        p_rest = np.maximum(p_rest, np.broadcast_to(basal, shape))
        rec = K_REC_PER_H * (1.0 - R1) * np.maximum(P_lim - p_rest, 0.0) / np.maximum(P_lim, 1e-9)
        R1 = np.where(rest, np.clip(R1 + rec * dt, 0.0, 1.0), R1)
        p_avg = np.where(rest, p_rest, p_avg)
        v_act = np.where(rest, 0.0, v_act)

    # --- движение ---
    if np.any(mov):
        # снег/холод уже в eta и cold; сцепление — прямой множитель скорости
        vt_eff = np.broadcast_to(vt, shape) * grip
        p_req = pandolf_w(vt_eff, sl, W, L, eta) * cold
        safe_plim = np.maximum(P_lim, 1e-9)
        over = mov & (p_req > safe_plim)
        under = mov & ~over

        # P_req <= P_lim: идём с terrain-скоростью, R восстанавливается
        if np.any(under):
            rec = K_REC_PER_H * (1.0 - R1) * np.maximum(safe_plim - p_req, 0.0) / safe_plim
            R1 = np.where(under, np.clip(R1 + rec * dt, 0.0, 1.0), R1)
            v_act = np.where(under, vt_eff, v_act)
            dist = np.where(under, vt_eff * dt_s, dist)
            p_avg = np.where(under, p_req, p_avg)

        if np.any(over):
            excess = np.maximum(p_req - safe_plim, 1e-9)
            t_exh_h = R1 * wp / excess / 3600.0  # часы до R=0
            has_R = R1 > 1e-12
            # пока R>0 — полная скорость, R тает
            t1 = np.where(has_R, np.minimum(dt, t_exh_h), 0.0)
            R_after = np.where(has_R, np.maximum(0.0, R1 - excess * t1 * 3600.0 / wp), R1)
            # остаток шага при R=0 — скорость ограничена мощностью P_lim
            t2 = dt - t1
            v_lim = np.minimum(vt_eff, v_from_power_ms(safe_plim / cold, sl, W, L, eta))
            v_lim = np.maximum(v_lim, 0.0)
            p_lim2 = pandolf_w(v_lim, sl, W, L, eta) * cold
            # если в остатке есть запас P_lim>P — небольшое восстановление R
            rec2 = K_REC_PER_H * (1.0 - R_after) * np.maximum(safe_plim - p_lim2, 0.0) / safe_plim
            R_after = np.clip(R_after + np.where(t2 > 0, rec2 * t2, 0.0), 0.0, 1.0)
            R_end = np.where(has_R, R_after, R1)  # при R=0 восстановление не идёт? оставляем 0
            R_end = np.where(R1 <= 1e-12, 0.0, R_end)

            d_over = vt_eff * t1 * 3600.0 + v_lim * t2 * 3600.0
            p_int = p_req * t1 + p_lim2 * t2
            p_avg_over = np.where(dt > 0, p_int / dt, 0.0)
            v_avg_over = np.where(dt_s > 0, d_over / dt_s, 0.0)

            R1 = np.where(over, R_end, R1)
            v_act = np.where(over, v_avg_over, v_act)
            dist = np.where(over, d_over, dist)
            p_avg = np.where(over, p_avg_over, p_avg)
            famished = np.where(over & (t2 > 0), t2 / dt, famished)

    # --- расход гликогена (G) и бодрствование ---
    G1 = np.clip(G1 - p_avg * dt_s / eg, 0.0, 1.0)
    awake_next = A1 + dt
    if np.any(rest):
        # сон ночью в покое восстанавливает бодрствование
        asleep = rest & bool(is_night)
        awake_next = np.where(asleep, np.maximum(0.0, A1 - dt), awake_next)
    A1 = awake_next

    return {
        "R": R1,
        "G": G1,
        "awake_h": A1,
        "dist_m": dist,
        "v_ms": v_act,
        "power_w": p_avg,
        "p_lim_w": P_lim,
        "limited_share": famished,
    }
