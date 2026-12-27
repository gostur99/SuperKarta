"""Настройки источников геоданных, классов поверхностей и расчёта POC.

Коэффициенты движения — в movement.py, физика усталости — в fatigue.py,
ядро симуляции частиц — в simulate.py.
"""
import os
import sys
from pathlib import Path


def _bundle_dir() -> Path:
    """Каталог ресурсов, упакованных в exe (PyInstaller _MEIPASS) или проекта."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def _runtime_dir() -> Path:
    """Каталог для изменяемых данных: рядом с exe или с исходниками."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


BASE_DIR = _runtime_dir()
STATIC_DIR = _bundle_dir() / "static"
CACHE_DIR = BASE_DIR / "cache"
DATA_DIR = BASE_DIR / "data"       # постоянное хранилище аккаунтов и сохранённых расчётов

for _sub in ("landcover", "dem", "osm", "overlays", "grids", "weather"):
    (CACHE_DIR / _sub).mkdir(parents=True, exist_ok=True)
for _sub in ("", "runs"):
    (DATA_DIR / _sub).mkdir(parents=True, exist_ok=True)

# --- Стартовый (демонстрационный) аккаунт ---
# Создаётся один раз при инициализации пустой БД; существующие данные не перезаписывает.
DEMO_USERNAME = os.environ.get("SUPERMAPA_DEMO_USER", "demo").strip()
DEMO_PASSWORD = os.environ.get("SUPERMAPA_DEMO_PASSWORD", "demo12345")
DEMO_SHOW_HINT = os.environ.get("SUPERMAPA_DEMO_HINT", "1").lower() not in ("0", "false", "no", "off")
DEMO_SETTINGS = {
    "radius": "15", "gridsize": "512",
    "showSurface": True, "showOsm": True, "showPoc": True,
    "opacity": "100", "pocOpacity": "95", "pocContoursOnly": False,
    "tHours": "24", "reachMode": "day_only", "startDatetime": "", "tzOffset": "3",
    "weatherMode": "auto", "nParticles": "50000", "pocSigma": "2.0",
    "decisionInterval": "3", "hypEnabled": False,
    "wTemp": "10", "wWind": "0", "wPrecip": "0", "wSnow": "0",
    "pAge": "40", "pSex": "m", "pMass": "75", "pHeight": "1.75",
    "pActivity": "5", "pPack": "5", "pHealth": "none", "pProtection": False,
}

# --- ESA WorldCover 10 м через WMS Terrascope ---
WORLDCOVER_WMS = "https://titiler.terrascope.be/wms"
WORLDCOVER_LAYER = "esa-worldcover-map-10m-2021-v2_map"
WORLDCOVER_TIME = "2021-01-01"
WORLDCOVER_TILE_DEG = 0.25          # размер тайла кэша в градусах
WORLDCOVER_TILE_PX = 1024           # ~27 м/пиксель (для расчёта долей классов)
WORLDCOVER_UNKNOWN_LIMIT = 0.02     # доля непалитровых пикселей -> источник недоступен

# --- Ширина воды по WorldCover (эрозия/дилатация нативных пикселей) ---
WATER_ERODE_PX = 1                  # эрозия 4-соседством: ручьи 1–2 px исчезают, русла шире выживают
WATER_DILATE_PX = 2                 # возврат берегов вокруг выжившего ядра русла
WATER_WIDE_FRAC = 0.25              # доля широкой воды в клетке -> барьер (кроме моста/брода)
WATER_NARROW_FRAC = 0.05            # доля узкой воды в клетке -> проходимо с высоким C

# --- Оверлей для карты: отдельный запрос WMS почти в нативном разрешении ---
OVERLAY_TARGET_M = 15.0             # желаемый размер пикселя оверлея, м
OVERLAY_MIN_PX = 512
OVERLAY_MAX_PX = 2048               # выше нельзя: 4096² RGBA съедает сотни МБ на кадр

# --- Рельеф: Terrarium (AWS Open Data, Mapzen) ---
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DEM_ZOOM = 10                       # ~73 м/пиксель на 61.5° с. ш.

# --- OpenStreetMap через Overpass API ---
OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]
OSM_TILE_DEG = 0.25
OSM_TILE_MIN_DEG = 0.0078125  # при обрезке тайл делится на 4 (до ~0.9x0.4 км) — только густые города
OSM_TILE_LIMIT = 5000         # выше старого 1500: меньше молчаливых обрезаний
OSM_MAX_FEATURES = 3000       # только для отображения на карте
OSM_CACHE_VERSION = 9         # + landuse=residential (way, жилые зоны), уровень деления (d0..d5)
OSM_SETTLEMENT_LANDUSE = ("residential", "commercial", "industrial", "construction", "retail")

# --- Жилые зоны (застройка): не поисковая область ---
SETTLEMENT_WC_FRAC = 0.15     # доля класса 50 WorldCover в клетке -> застройка (допущение)
SETTLEMENT_DILATE_CELLS = 1   # расширение маски застройки на 1 клетку (допущение)
OSM_MIRROR_FAILS = 3          # ошибок подряд, после которых зеркало ставится на паузу
OSM_MIRROR_COOLDOWN_S = 120.0  # упавшее зеркало не трогаем столько секунд

# --- Сеть и ограничения времени ---
TILE_CONCURRENCY = 3      # одновременно качаемых тайлов (WMS, Terrarium)
OSM_CONCURRENCY = 6       # одновременно запросов к Overpass
REQUEST_TIMEOUT = 15.0    # таймаут одной попытки скачать тайл, с
OVERLAY_TIMEOUT = 30.0    # таймаут запроса оверлея WMS (PNG до 2048 px), с
OSM_MIRROR_TIMEOUT = 60.0 # таймаут одного зеркала Overpass (ответ бывает 10–45 с), с
OSM_QUERY_TIMEOUT_S = 50  # серверный лимит Overpass в запросе, с (меньше клиентского)
OSM_QUERY_ATTEMPTS = 3    # попыток на зеркало (повтор с другим хвостом запроса обходит кэш 504)
LAYER_TIMEOUT = 40.0      # общий дедлайн на слой покрытия/рельефа, с
OSM_TIMEOUT = 240.0       # общий дедлайн на запрос OSM, с
USER_AGENT = "SuperKarta/0.1 (student prototype; contact: local)"

# --- Кэш на диске ---
CACHE_VERSION = 3         # менять при изменении палитры/формата: старый кэш не используется
GRID_CACHE_VERSION = 3    # версия кэша сеток расчёта (площадное усреднение DEM)
CACHE_KEEP_RESULTS = 100  # сколько последних расчётов (сетки + оверлеи) хранить
CACHE_MAX_MB = 300        # общий предел размера папки cache/

# --- Классы WorldCover: id -> (RGB в данных, название) ---
CLASSES = {
    10: ((0, 100, 0), "лес"),
    20: ((255, 187, 34), "кустарник"),
    30: ((255, 255, 76), "луг/трава"),
    40: ((240, 150, 255), "пашня/поле"),
    50: ((250, 0, 0), "застройка"),
    60: ((180, 180, 180), "открытый грунт"),
    70: ((240, 240, 240), "снег/лёд"),
    80: ((0, 100, 200), "вода"),
    90: ((0, 150, 160), "болото"),
    95: ((0, 207, 117), "мангры"),
    100: ((250, 230, 160), "мхи/лишайники"),
}
UNKNOWN_CLASS = 255
NODATA_CLASS = 254

# --- Палитра для отображения на карте (контрастная, чтобы зелёные не сливались) ---
DISPLAY_RGB = {
    10: (27, 94, 32),      # лес — тёмно-зелёный
    20: (124, 179, 66),    # кустарник — оливково-зелёный
    30: (220, 231, 117),   # луг/трава — светло-салатовый
    40: (244, 143, 177),   # пашня/поле — розовый
    50: (229, 57, 53),     # застройка — красный
    60: (158, 158, 158),   # открытый грунт — серый
    70: (255, 255, 255),   # снег/лёд — белый
    80: (30, 136, 229),    # вода — синий
    90: (0, 172, 193),     # болото — бирюзовый
    95: (38, 166, 154),    # мангры — зелёно-бирюзовый
    100: (212, 160, 23),   # мхи/лишайники — охристый
}

# --- Локальная равнопромежуточная проекция (метры от центра) ---
M_PER_DEG_LAT = 111400.0
M_PER_DEG_LON_EQ = 111320.0

# --- Сетка расчёта ---
DEFAULT_GRID = 512
MIN_RADIUS_KM = 1.0
MAX_RADIUS_KM = 120.0
DEFAULT_RADIUS_KM = 15.0
LARGE_RADIUS_KM = 60.0          # с этого радиуса шаг сетки не должен быть грубее
LARGE_RADIUS_GRID = 1024        # минимум сетки при R >= LARGE_RADIUS_KM

# --- Расчёт POC (симуляция частиц) ---
MIN_HOURS = 0.5
MAX_HOURS = 48.0
DEFAULT_HOURS = 24.0
DEFAULT_TZ_OFFSET_H = 3.0       # Коми/Москва (UTC+3); дата-время без пояса трактуется в нём
MAX_REACH_GRID = 2048
MIN_PARTICLES = 500
MAX_PARTICLES = 100000
DEFAULT_PARTICLES = 50000
EDGE_MASS_EXPAND = 0.005        # доля частиц на краю квадрата -> удвоение радиуса (auto_expand)

ATTRIBUTION = (
    "Покрытие: © ESA WorldCover 2021 (CC-BY 4.0) / WMS Terrascope · "
    "Рельеф: Mapzen Terrain Tiles (ArcticDEM, SRTM/GMTED2010 USGS, ETOPO1 NOAA) · "
    "Объекты: © OpenStreetMap contributors (ODbL) · "
    "Погода: Open-Meteo.com (CC-BY 4.0) · "
    "Подложка: © OpenStreetMap, © OpenTopoMap (CC-BY-SA)"
)
