"use strict";

const ANALYZE_TIMEOUT_MS = 120000;
const OSM_TIMEOUT_MS = 260000;
const REACH_TIMEOUT_MS = 600000;

const map = L.map("map", { center: [61.67, 50.82], zoom: 9, zoomControl: true });
// Порядок слоёв: поверхности (WorldCover) -> линии OSM -> POC (POC поверх всего).
for (const [name, z] of [["surfacePane", 410], ["osmPane", 420], ["reachPane", 430]]) {
  map.createPane(name).style.zIndex = String(z);
}

const osmLayer = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "© OpenStreetMap contributors",
});
const topoLayer = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
  maxZoom: 17,
  attribution: "© OpenTopoMap (CC-BY-SA), © OpenStreetMap contributors",
});
osmLayer.addTo(map);
L.control.layers({ "OSM": osmLayer, "OpenTopoMap": topoLayer }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);

const state = {
  lat: null,
  lon: null,
  marker: null,
  circle: null,
  overlay: null,
  overlayRadiusKm: null,
  osmFeatures: null,
  layers: {},
  warnings: [],
  osmWarnings: [],
  busy: false,
  abort: null,   // AbortController текущего клика (анализ + OSM)
  osmSeq: 0,
  osmAbort: null, // фоновое обновление OSM при синхронизации радиуса
  syncSeq: 0,
  pocLayers: [],
  pocLayer: null,
  pocOverlay: null,
  pocSnapshots: [],
  pocSnapIndex: -1,
  pocBusy: false,
  pocSeq: 0,
  pocAbort: null,
};

const el = (id) => document.getElementById(id);
const statusEl = el("status");
const coordsEl = el("coords");
const runBtn = el("run");

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.className = "status" + (isError ? " err" : "");
}

function setPoint(lat, lon) {
  state.lat = lat;
  state.lon = lon;
  coordsEl.textContent = `Точка: ${lat.toFixed(5)}, ${lon.toFixed(5)}`;
  runBtn.disabled = state.busy;
  el("runPoc").disabled = state.pocBusy;

  if (state.marker) state.marker.setLatLng([lat, lon]);
  else state.marker = L.marker([lat, lon]).addTo(map);

  const radius = Number(el("radius").value) * 1000;
  if (state.circle) state.circle.setLatLng([lat, lon]).setRadius(radius);
  else state.circle = L.circle([lat, lon], { radius, color: "#1f6feb", weight: 1, fill: false, dashArray: "4 4", pane: "reachPane" }).addTo(map);
}

map.on("click", (e) => {
  setPoint(e.latlng.lat, e.latlng.lng);
  runAnalysis();
});

el("radius").addEventListener("change", () => {
  if (state.lat === null) return;
  state.circle.setRadius(Number(el("radius").value) * 1000);
});

function applySurfaceVisibility() {
  if (!state.overlay) return;
  const show = el("showSurface").checked;
  if (show && !map.hasLayer(state.overlay)) state.overlay.addTo(map);
  if (!show && map.hasLayer(state.overlay)) map.removeLayer(state.overlay);
  state.overlay.setOpacity(Number(el("opacity").value) / 100);
}

function applyOsmVisibility() {
  if (!state.osmFeatures) return;
  const show = el("showOsm").checked;
  if (show && !map.hasLayer(state.osmFeatures)) state.osmFeatures.addTo(map);
  if (!show && map.hasLayer(state.osmFeatures)) map.removeLayer(state.osmFeatures);
}

function updatePocLegend() {
  pocMapLegend.remove();
  if (state.pocLayer && el("showPoc").checked) pocMapLegend.addTo(map);
}

function applyPocVisibility() {
  if (!state.pocLayer) { updatePocLegend(); return; }
  const show = el("showPoc").checked;
  if (show && !map.hasLayer(state.pocLayer)) state.pocLayer.addTo(map);
  if (!show && map.hasLayer(state.pocLayer)) map.removeLayer(state.pocLayer);
  state.pocLayer.setOpacity(Number(el("pocOpacity").value) / 100);
  updatePocLegend();
}

function pocImageUrl(src) {
  if (!src) return "";
  return el("pocContoursOnly").checked
    ? (src.contour_data_url || src.data_url)
    : src.data_url;
}

function updatePocImage() {
  if (!state.pocLayer) return;
  const snaps = state.pocSnapshots;
  const snap = state.pocSnapIndex >= 0 && state.pocSnapIndex < snaps.length
    ? snaps[state.pocSnapIndex]
    : state.pocOverlay;
  if (snap) state.pocLayer.setUrl(pocImageUrl(snap));
}

el("opacity").addEventListener("input", () => {
  const pct = Number(el("opacity").value);
  el("opacityVal").textContent = `${pct}%`;
  if (state.overlay) state.overlay.setOpacity(pct / 100);
});
el("pocOpacity").addEventListener("input", () => {
  const pct = Number(el("pocOpacity").value);
  el("pocOpacityVal").textContent = `${pct}%`;
  if (state.pocLayer) state.pocLayer.setOpacity(pct / 100);
});
el("showSurface").addEventListener("change", applySurfaceVisibility);
el("showOsm").addEventListener("change", applyOsmVisibility);
el("showPoc").addEventListener("change", applyPocVisibility);
el("pocContoursOnly").addEventListener("change", updatePocImage);

const pocMapLegend = L.control({ position: "bottomright" });
pocMapLegend.onAdd = () => {
  const div = L.DomUtil.create("div", "poc-map-legend");
  div.innerHTML = `
    <div class="poc-legend-title">POC — вероятность</div>
    <div><span class="lg-sw lg-50"></span>50 %</div>
    <div><span class="lg-sw lg-90"></span>90 %</div>
    <div><span class="lg-sw lg-99"></span>99 %</div>
    <div><span class="lg-sw lg-radius"></span>радиус R</div>
    <div class="small">жилые зоны не закрашены</div>`;
  return div;
};

runBtn.addEventListener("click", runAnalysis);

const KIND_STYLE = {
  "дорога": { color: "#b45309", weight: 2 },
  "река": { color: "#1d4ed8", weight: 2.5 },
  "ручей": { color: "#3b82f6", weight: 1.2 },
  "мост": { color: "#dc2626", weight: 3 },
  "брод": { color: "#7c3aed", weight: 2 },
};

function drawFeatures(geojson) {
  if (state.osmFeatures) map.removeLayer(state.osmFeatures);
  state.osmFeatures = L.geoJSON(geojson, {
    pane: "osmPane",
    style: (f) => KIND_STYLE[f.properties.kind] || { color: "#64748b", weight: 1 },
    pointToLayer: (f, latlng) =>
      L.circleMarker(latlng, {
        radius: 4,
        color: (KIND_STYLE[f.properties.kind] || { color: "#64748b" }).color,
        fillOpacity: 0.8,
        pane: "osmPane",
      }),
    onEachFeature: (f, layer) => {
      const name = f.properties.name ? ` — ${f.properties.name}` : "";
      layer.bindTooltip(f.properties.kind + name, { sticky: true });
    },
  });
  if (el("showOsm").checked) state.osmFeatures.addTo(map);
}

function renderLegend(rows) {
  if (!rows.length) { el("legend").innerHTML = ""; return; }
  // показываем только классы, которые реально есть в районе (доля от 0.05%)
  const present = rows.filter((r) => r.share === null || r.share >= 0.0005);
  const shown = present.length ? present : rows;
  const lines = shown.map((r) => {
    const rgb = `rgb(${r.rgb.join(",")})`;
    const hint = r.share === null ? "" : ` title="Доля среди известных пикселей: ${(r.share * 100).toFixed(1)}%"`;
    return `<tr${hint}>
      <td><div class="sw" style="background:${rgb}"></div></td>
      <td>${r.name}</td>
    </tr>`;
  }).join("");
  el("legend").innerHTML = `<table>${lines}</table>`;
}

function renderWarnings() {
  el("warnings").innerHTML = state.warnings.map((w) => `<div>⚠ ${w}</div>`).join("");
}

function renderLayers() {
  const rows = Object.entries(state.layers).map(([name, info]) => {
    const label = { landcover: "Покрытие (WorldCover)", dem: "Рельеф (Terrarium)", osm: "Объекты (OSM)" }[name] || name;
    if (info.status !== "ok") {
      return `<div class="layer"><b>${label}</b>: <span class="unavailable">недоступно</span> — ${info.error || ""}</div>`;
    }
    const extra = [];
    if (name === "landcover") extra.push(`неизвестных пикселей ${(info.unknown_share * 100).toFixed(2)}%`);
    if (name === "dem") extra.push(`z${info.zoom}`, `высоты ${info.elevation_m.min}…${info.elevation_m.max} м`);
    if (name === "osm") {
      extra.push(`объектов ${info.features}`);
      extra.push(Object.entries(info.counts).map(([k, v]) => `${k}: ${v}`).join(", "));
      if (info.failed_tiles) extra.push(`не загрузилось тайлов: ${info.failed_tiles}`);
      if (info.truncated_tiles) extra.push(`обрезано тайлов: ${info.truncated_tiles}`);
      if (info.timed_out) extra.push("истёк общий дедлайн");
    }
    return `<div class="layer"><b>${label}</b>: <span class="ok">ок</span> ${extra.join(" · ")} <span class="small">(${info.seconds} с)</span></div>`;
  });
  el("layers").innerHTML = rows.join("");
}

function describeError(err) {
  if (err && (err.name === "TimeoutError" || err.name === "AbortError")) return "превышено время загрузки";
  return (err && err.message) || String(err);
}

async function postJson(url, body, signal, timeoutMs) {
  // совместимо со старыми браузерами: свой AbortController + таймер
  const ctrl = new AbortController();
  const onAbort = () => ctrl.abort();
  if (signal) {
    if (signal.aborted) ctrl.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    if (!resp.ok) {
      const detail = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${detail.slice(0, 200)}`);
    }
    return resp.json();
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

function applySurfaceOverlay(url, extent, radiusKm) {
  if (!url || !extent) return;
  if (state.overlay) map.removeLayer(state.overlay);
  state.overlay = L.imageOverlay(`${url}?t=${Date.now()}`, extent, {
    opacity: Number(el("opacity").value) / 100,
    interactive: false,
    pane: "surfacePane",
  });
  if (el("showSurface").checked) state.overlay.addTo(map);
  state.overlayRadiusKm = radiusKm;
  if (state.circle) state.circle.setRadius(radiusKm * 1000);
}

async function requestOsm(body, ctrl, isCurrent, statusText) {
  const seq = ++state.osmSeq;
  setStatus(statusText);
  try {
    const data = await postJson("/api/osm", body, ctrl.signal, OSM_TIMEOUT_MS);
    if (!isCurrent() || seq !== state.osmSeq) return;
    let newWarnings = data.warnings || [];
    if (data.status !== "ok") {
      newWarnings = [`OSM (R=${body.radius_km} км): ${data.error || "недоступен"} — линии не показаны.`];
      if (state.osmFeatures) {
        map.removeLayer(state.osmFeatures);
        state.osmFeatures = null;
      }
    }
    state.warnings = state.warnings.filter((w) => !state.osmWarnings.includes(w)).concat(newWarnings);
    state.osmWarnings = newWarnings;
    state.layers.osm = data.status === "ok"
      ? data
      : { status: "unavailable", error: data.error, seconds: data.seconds };
    if (data.status === "ok") drawFeatures(data.geojson);
    renderLayers();
    renderWarnings();
    setStatus(`Готово: поверхности + OSM (${data.seconds} с)`);
  } catch (err) {
    if (!isCurrent() || seq !== state.osmSeq) return;
    if (state.osmFeatures) {
      map.removeLayer(state.osmFeatures);
      state.osmFeatures = null;
    }
    const msg = `OSM (R=${body.radius_km} км): ${describeError(err)} — линии не показаны.`;
    state.warnings = state.warnings.filter((w) => !state.osmWarnings.includes(w)).concat(msg);
    state.osmWarnings = [msg];
    state.layers.osm = { status: "unavailable", error: describeError(err), seconds: 0 };
    renderLayers();
    renderWarnings();
    setStatus("Поверхности готовы, OSM недоступен", true);
  }
}

function loadOsm(body, ctrl) {
  return requestOsm(
    body,
    ctrl,
    () => state.abort === ctrl,
    "Карта поверхностей готова. Догружаю OSM: дороги, реки, мосты…",
  );
}

function cancelSync() {
  state.syncSeq += 1;
  if (state.osmAbort) {
    state.osmAbort.abort();
    state.osmAbort = null;
  }
}

async function syncOsmToRadius(lat, lon, radiusKm) {
  cancelSync();
  const token = state.syncSeq;
  const ctrl = new AbortController();
  state.osmAbort = ctrl;
  const isCurrent = () => token === state.syncSeq && state.osmAbort === ctrl;
  const n = Math.min(512, Number(el("gridsize").value));
  await requestOsm(
    { lat, lon, radius_km: radiusKm, n },
    ctrl,
    isCurrent,
    `Карта поверхностей: R=${radiusKm} км. Догружаю OSM: дороги, реки, мосты…`,
  );
  if (state.osmAbort === ctrl) state.osmAbort = null;
}

function clearPoc() {
  for (const layer of state.pocLayers) map.removeLayer(layer);
  state.pocLayers = [];
  state.pocLayer = null;
  state.pocOverlay = null;
  state.pocSnapshots = [];
  state.pocSnapIndex = -1;
  pocMapLegend.remove();
  el("reachSummary").innerHTML = "";
  el("reachWarnings").innerHTML = "";
  el("reachAssumptionList").innerHTML = "";
  el("reachStatus").textContent = "";
  el("reachStatus").className = "status";
}

function setPocSnapshot(index) {
  const snaps = state.pocSnapshots;
  if (!snaps.length || !state.pocLayer) return;
  const i = Math.max(0, Math.min(snaps.length - 1, index));
  state.pocSnapIndex = i;
  state.pocLayer.setUrl(pocImageUrl(snaps[i]));
  const label = el("pocSnapLabel");
  if (label) label.textContent = `${snaps[i].t_h} ч`;
}

function renderPoc(data) {
  clearPoc();
  const m = data.metrics;
  const p = data.params;
  const ext = data.overlay.extent;
  state.pocOverlay = data.overlay;
  state.pocSnapshots = data.snapshots || [];
  state.pocSnapIndex = state.pocSnapshots.length - 1;
  const firstSrc = state.pocSnapIndex >= 0 ? state.pocSnapshots[state.pocSnapIndex] : data.overlay;
  const img = L.imageOverlay(pocImageUrl(firstSrc), ext, {
    opacity: Number(el("pocOpacity").value) / 100, interactive: false, pane: "reachPane",
  });
  state.pocLayer = img;
  state.pocLayers = [img];
  applyPocVisibility();

  const snaps = state.pocSnapshots;
  const snapCtl = snaps.length > 1
    ? `<label class="opacity">Срез POC: <span id="pocSnapLabel">${snaps[snaps.length - 1].t_h} ч</span>
         <input type="range" id="pocSnap" min="0" max="${snaps.length - 1}" value="${snaps.length - 1}" step="1">
       </label>`
    : "";
  const rows = (data.by_time || []).map((r) =>
    `<tr><td>${r.t_h} ч</td><td>${r.r90_km}</td><td>${r.r99_km}</td><td>${r.area90_km2}</td><td>${r.mean_R}</td><td>${r.mean_G}</td></tr>`
  ).join("");
  const w = data.weather || {};
  const prof = data.profile || {};
  const labels = (data.model && data.model.behavior_labels) || {};
  const behaviors = Object.entries(m.behaviors || {})
    .map(([k, v]) => `${labels[k] || k} ${(v * 100).toFixed(1)}%`)
    .join(" · ");
  el("reachSummary").innerHTML = `
    <div class="reach-nums">
      <div><b>${m.r50_km.toFixed(2)} км</b><span>R50 — 50% частиц</span></div>
      <div><b>${m.r90_km.toFixed(2)} км</b><span>R90 — 90% частиц</span></div>
      <div><b>${m.r99_km.toFixed(2)} км</b><span>R99 — 99% частиц</span></div>
      <div><b>${m.area90_km2.toFixed(1)} км²</b><span>площадь 90% POC</span></div>
      <div><b>${m.mean_R.toFixed(2)}</b><span>средний запас R</span></div>
      <div><b>${m.mean_G.toFixed(2)}</b><span>средний запас G</span></div>
    </div>
    <p class="small">Контуры POC: красный — 50% вероятности, оранжевый — 90%, голубой — 99% (тёмная обводка).
      Частиц в сетке ${(m.particles_in_grid * 100).toFixed(1)}%, на краю ${(m.edge_mass * 100).toFixed(2)}%,
      идут в момент T ${(m.moving_share_at_T * 100).toFixed(0)}%, R=0 у ${(m.R_zero_share * 100).toFixed(0)}%.
      В жилые зоны вышло и исключено из POC: ${((m.settlement_mass || 0) * 100).toFixed(2)}%.</p>
    ${snapCtl}
    <table class="reach-table">
      <tr><th>T′</th><th>R90, км</th><th>R99, км</th><th>90%, км²</th><th>R</th><th>G</th></tr>
      ${rows}
    </table>
    <p class="small">Погода: ${w.source || "?"}${w.cached ? " (кэш)" : ""}, ${(w.temp_c || []).join("…")} °C,
      ветер до ${w.wind_max_kmh ?? "?"} км/ч, осадки до ${w.precip_max_mm_h ?? "?"} мм/ч, снег до ${w.snow_depth_max_m ?? "?"} м.
      ${w.note ? "(" + w.note + ")" : ""}</p>
    <p class="small">Профиль: ${prof.age} лет, ${prof.sex === "f" ? "жен." : "муж."}, ${prof.mass_kg} кг, рост ${prof.height_m} м,
      груз ${prof.pack_kg} кг, подготовка ${prof.activity_rating}/10, здоровье: ${prof.health};
      VO2max ≈ ${prof.vo2max_ml_kg_min} мл/кг/мин, P_lim ≈ ${prof.p_lim_base_w} Вт.</p>
    <p class="small">Поведение: ${behaviors}.</p>`;

  const snap = el("pocSnap");
  if (snap) snap.addEventListener("input", () => setPocSnapshot(Number(snap.value)));

  const crit = (data.warnings && data.warnings.critical) || [];
  const startWarn = data.warnings && data.warnings.start_in_settlement
    ? "<div>⚠ Точка старта в застройке: связная застройка вокруг старта разрешена, остальные жилые зоны исключаются из POC.</div>"
    : "";
  el("reachWarnings").innerHTML = startWarn + crit.map((x) => `<div>⚠ ${x}</div>`).join("");
  const assum = (data.warnings && data.warnings.assumptions) || [];
  const info = data.model && data.model.info ? data.model.info : {};
  el("reachAssumptionList").innerHTML = `
    <ul>${assum.map((a) => `<li>${a}</li>`).join("")}</ul>
    <p class="small">Параметры: T=${p.t_hours} ч · R=${p.radius_km} км · сетка ${p.grid} (шаг ${p.step_m} м) ·
      частиц ${p.n_particles} · seed ${p.seed} · шаг ${(p.dt_h * 60).toFixed(1)} мин (${p.steps}) · режим ${p.mode} ·
      погода ${p.weather_source}.</p>
    <details><summary>Таблица коэффициентов покрова</summary>
      <table class="reach-table"><tr><th>Класс</th><th>День</th><th>Ночь</th></tr>
      ${(data.model && data.model.cover_table ? data.model.cover_table : []).map((r) => `<tr><td>${r.class_id === null ? "неизвестно" : r.class_id}</td><td>${r.c_day}</td><td>${r.c_night}</td></tr>`).join("")}
      </table>
      <p class="small">${(info.cover && info.cover.checked) || ""}</p>
    </details>`;
  el("reachStatus").className = "status";
  el("reachStatus").textContent = `POC за ${data.seconds} с · R=${p.radius_km} км · сетка ${p.grid} (шаг ${p.step_m} м)${data.expanded ? ` · расширено, попыток ${data.runs.length}` : ""} · OSM объектов ${data.osm ? data.osm.elements : "?"}`;
  setPocSnapshot(snaps.length - 1);
}

async function runPoc() {
  if (state.lat === null || state.pocBusy) return;
  state.pocBusy = true;
  const seq = ++state.pocSeq;
  cancelSync();
  if (state.pocAbort) state.pocAbort.abort();
  const ctrl = new AbortController();
  state.pocAbort = ctrl;
  el("runPoc").disabled = true;
  const rs = el("reachStatus");
  rs.textContent = "Расчёт POC: слои, OSM, погода, частицы…";
  rs.className = "status";
  const radiusKm = Number(el("radius").value);
  const n = radiusKm >= 60 ? 1024 : Number(el("gridsize").value);
  const weatherMode = el("weatherMode").value;
  const body = {
    lat: state.lat,
    lon: state.lon,
    t_hours: Number(el("tHours").value),
    radius_km: radiusKm,
    n,
    mode: el("reachMode").value,
    start_datetime: el("startDatetime").value || null,
    tz_offset_h: Number(el("tzOffset").value),
    n_particles: Number(el("nParticles").value),
    weather_mode: weatherMode,
    weather: weatherMode === "manual" ? {
      temp_c: Number(el("wTemp").value),
      wind_kmh: Number(el("wWind").value),
      precip_mm_h: Number(el("wPrecip").value),
      snow_depth_m: Number(el("wSnow").value),
    } : null,
    profile: {
      age: Number(el("pAge").value),
      sex: el("pSex").value,
      mass_kg: Number(el("pMass").value),
      height_m: Number(el("pHeight").value),
      activity_rating: Number(el("pActivity").value),
      pack_kg: Number(el("pPack").value),
      health: el("pHealth").value,
      weather_protection: el("pProtection").checked,
    },
  };
  try {
    const data = await postJson("/api/simulate", body, ctrl.signal, REACH_TIMEOUT_MS);
    if (seq !== state.pocSeq) return;
    renderPoc(data);
    const finalR = data.params.radius_km;
    if (state.overlayRadiusKm === null || Math.abs(finalR - state.overlayRadiusKm) > 1e-6) {
      if (data.overlay.surface_url && data.overlay.surface_extent) {
        applySurfaceOverlay(data.overlay.surface_url, data.overlay.surface_extent, finalR);
      } else if (state.circle) {
        state.circle.setRadius(finalR * 1000);
      }
      syncOsmToRadius(data.params.lat, data.params.lon, finalR);
    }
  } catch (err) {
    if (seq !== state.pocSeq) return;
    rs.textContent = `Ошибка расчёта POC: ${describeError(err)}`;
    rs.className = "status err";
  } finally {
    if (state.pocAbort === ctrl) state.pocAbort = null;
    state.pocBusy = false;
    el("runPoc").disabled = state.lat === null || state.busy;
  }
}

el("runPoc").addEventListener("click", runPoc);

el("weatherMode").addEventListener("change", () => {
  const show = el("weatherMode").value === "manual" ? "" : "none";
  el("manualWeather").style.display = show;
  el("manualWeather2").style.display = show;
});

async function runAnalysis() {
  if (state.lat === null) return;
  if (state.abort) state.abort.abort();   // отменяем прошлый клик (анализ и OSM)
  cancelSync();
  const ctrl = new AbortController();
  state.abort = ctrl;
  state.busy = true;
  runBtn.disabled = true;
  el("runPoc").disabled = true;
  if (state.pocAbort) {
    state.pocAbort.abort();
    state.pocAbort = null;
  }
  state.pocSeq += 1;   // устаревший ответ /api/simulate не должен рисоваться поверх нового клика
  clearPoc();
  setStatus("Загрузка тайлов WorldCover и Terrarium…");

  const body = {
    lat: state.lat,
    lon: state.lon,
    radius_km: Number(el("radius").value),
    n: Math.min(512, Number(el("gridsize").value)),
  };

  try {
    const data = await postJson("/api/analyze", body, ctrl.signal, ANALYZE_TIMEOUT_MS);
    if (state.abort !== ctrl) return;

    applySurfaceOverlay(data.overlay_url, data.extent, data.radius_km);

    state.layers = data.layers;
    state.warnings = data.warnings || [];
    state.osmWarnings = [];
    renderLegend(data.legend);
    renderLayers();
    renderWarnings();
    el("attribution").textContent = data.attribution;

    const ov = data.overlay || {};
    setStatus(`Поверхности за ${data.seconds} с · сетка ${Math.round(data.step_m)} м (${data.grid}×${data.grid}) · оверлей ${ov.m_per_px || "?"} м/px (${ov.px || "?"} px) · ${data.grid_file}`);
    loadOsm(body, ctrl);
  } catch (err) {
    if (state.abort !== ctrl) return;
    setStatus(`Ошибка: ${describeError(err)}`, true);
  } finally {
    if (state.abort === ctrl) {
      state.busy = false;
      runBtn.disabled = state.lat === null;
      el("runPoc").disabled = state.pocBusy;
    }
  }
}

fetch("/api/legend")
  .then((r) => r.json())
  .then((d) => { el("attribution").textContent = d.attribution; })
  .catch(() => {});
