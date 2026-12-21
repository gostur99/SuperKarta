"use strict";

const ANALYZE_TIMEOUT_MS = 120000;
const OSM_TIMEOUT_MS = 150000;
const REACH_TIMEOUT_MS = 600000;

const map = L.map("map", { center: [61.67, 50.82], zoom: 9, zoomControl: true });
// Порядок слоёв: поверхности (WorldCover) -> достижимость -> линии OSM.
for (const [name, z] of [["surfacePane", 410], ["reachPane", 420], ["osmPane", 430]]) {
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
  reachLayers: [],
  reachBusy: false,
  reachSeq: 0,
  reachAbort: null,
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
  el("runReach").disabled = state.reachBusy;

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

el("opacity").addEventListener("input", () => {
  const pct = Number(el("opacity").value);
  el("opacityVal").textContent = `${pct}%`;
  if (state.overlay) state.overlay.setOpacity(pct / 100);
});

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
  }).addTo(map);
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
  }).addTo(map);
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

function clearReach() {
  for (const layer of state.reachLayers) map.removeLayer(layer);
  state.reachLayers = [];
  el("reachSummary").innerHTML = "";
  el("reachWarnings").innerHTML = "";
  el("reachAssumptionList").innerHTML = "";
  el("reachStatus").textContent = "";
  el("reachStatus").className = "status";
}

function renderReachChart(points) {
  if (!points || points.length < 2) return "";
  const w = 286, h = 96, pl = 30, pr = 8, pt = 8, pb = 20;
  const tMax = points[points.length - 1].t_h || 1;
  const rMax = Math.max(...points.map((p) => p.r_max_km), 0.1);
  const x = (t) => pl + (w - pl - pr) * (t / tMax);
  const y = (r) => pt + (h - pt - pb) * (1 - r / rMax);
  const poly = points.map((p) => `${x(p.t_h).toFixed(1)},${y(p.r_max_km).toFixed(1)}`).join(" ");
  const mid = points[Math.floor(points.length / 2)];
  return `<svg class="reach-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="R(T')">
    <line x1="${pl}" y1="${h - pb}" x2="${w - pr}" y2="${h - pb}" stroke="#cbd5e1"/>
    <line x1="${pl}" y1="${pt}" x2="${pl}" y2="${h - pb}" stroke="#cbd5e1"/>
    <polyline points="${poly}" fill="none" stroke="#0f766e" stroke-width="2"/>
    <text x="${pl}" y="${h - 5}" font-size="9" fill="#64748b">${Math.round(mid.t_h)} ч</text>
    <text x="${w - pr}" y="${h - 5}" font-size="9" fill="#64748b" text-anchor="end">${tMax.toFixed(1)} ч</text>
    <text x="2" y="${pt + 8}" font-size="9" fill="#64748b">${rMax.toFixed(1)} км</text>
    <text x="${w - pr}" y="${pt + 8}" font-size="9" fill="#64748b" text-anchor="end">R(T′)</text>
  </svg>`;
}

function renderReach(data) {
  clearReach();
  const m = data.metrics;
  const f = data.flags || {};
  const ext = data.overlay.extent;
  const img = L.imageOverlay(data.overlay.data_url, ext, { opacity: 0.85, interactive: false, pane: "reachPane" }).addTo(map);
  const circle = L.circle([data.params.lat, data.params.lon], {
    radius: m.R_max_km * 1000, color: "#b91c1c", weight: 2, dashArray: "6 6", fill: false, pane: "reachPane",
  }).addTo(map);
  const far = L.circleMarker([m.far_point.lat, m.far_point.lon], {
    radius: 5, color: "#7c3aed", fillColor: "#7c3aed", fillOpacity: 1, pane: "reachPane",
  }).addTo(map).bindTooltip(`Макс. дальность ${m.R_max_km} км, прибытие ${m.far_point.arrival_h} ч`);
  const path = L.polyline(m.path, { color: "#7c3aed", weight: 3, opacity: 0.9, pane: "reachPane" }).addTo(map);
  state.reachLayers = [img, circle, far, path];

  const dirs8 = m.R_by_direction["8"].map((d) => `<tr><td>${d.dir}</td><td>${d.r_km.toFixed(1)} км</td></tr>`).join("");
  const dirs16 = (m.R_by_direction["16"] || []).map((d) => `<tr><td>${d.dir}</td><td>${d.r_km.toFixed(1)} км</td></tr>`).join("");
  const flagNote = f.below_calibration_cells > 0
    ? `<p class="small">Оранжевым: ${f.below_calibration_cells} клеток (${(f.below_calibration_share * 100).toFixed(1)}%) со скоростью ниже ${f.calibration_min_kmh} км/ч — флаг «вне диапазона калибровки», не запрет.</p>`
    : "";
  el("reachSummary").innerHTML = `
    <div class="reach-nums">
      <div><b>${m.R_max_km.toFixed(2)} км</b><span>R_max — максимальное удаление по прямой</span></div>
      <div><b>${m.L_max_km.toFixed(2)} км</b><span>L_max — длина пути по предшественникам</span></div>
      <div><b>${m.area_km2.toFixed(1)} км²</b><span>площадь достижимой области</span></div>
      <div><b>${m.R_eff_km.toFixed(2)} км</b><span>R_eff = √(S/π), справочно</span></div>
    </div>
    <div class="reach-path">Макс. точка: ${m.far_point.lat.toFixed(5)}, ${m.far_point.lon.toFixed(5)} · прибытие ${m.far_point.arrival_h} ч · клеток ${m.reachable_cells}</div>
    <table class="reach-table"><tr><th>Направление</th><th>R(θ)</th></tr>${dirs8}</table>
    <details><summary>16 румбов</summary><table class="reach-table"><tr><th>Направление</th><th>R(θ)</th></tr>${dirs16}</table></details>
    ${renderReachChart(m.R_by_time)}
    ${flagNote}
    <p class="small">Цвет области: зелёный — прибытие раньше, синий — у предела T. Пунктир — круг R_max; фиолетовый — маршрут до самой удалённой клетки. R — полусторона квадрата расчёта (не физический предел); это модельная достижимость, не вероятность.</p>`;

  const crit = (data.warnings && data.warnings.critical) || [];
  el("reachWarnings").innerHTML = crit.map((w) => `<div>⚠ ${w}</div>`).join("");
  const assum = (data.warnings && data.warnings.assumptions) || [];
  const info = data.model && data.model.info ? data.model.info : {};
  el("reachAssumptionList").innerHTML = `
    <ul>${assum.map((a) => `<li>${a}</li>`).join("")}</ul>
    <p class="small">Параметры: T=${data.params.t_hours} ч · R=${data.params.radius_km} км · сетка ${data.params.grid} (шаг ${data.params.step_m} м) · режим ${data.params.mode} · темп ${data.params.tempo}.</p>
    <details><summary>Таблица коэффициентов покрова</summary>
      <table class="reach-table"><tr><th>Класс</th><th>День</th><th>Ночь</th></tr>
      ${(data.model ? data.model.cover_table : []).map((r) => `<tr><td>${r.class_id === null ? "неизвестно" : r.class_id}</td><td>${r.c_day}</td><td>${r.c_night}</td></tr>`).join("")}
      </table>
      <p class="small">${(info.cover && info.cover.checked) || ""}</p>
    </details>`;
  el("reachStatus").className = "status";
  const runs = data.runs ? data.runs.length : 1;
  el("reachStatus").textContent = `Дальность за ${data.seconds} с · R=${data.params.radius_km} км · сетка ${data.params.grid} (шаг ${data.params.step_m} м)${data.expanded ? ` · расширено, попыток ${runs}` : ""} · OSM объектов ${data.osm ? data.osm.elements : "?"}`;
}

async function runReach() {
  if (state.lat === null || state.reachBusy) return;
  state.reachBusy = true;
  const seq = ++state.reachSeq;
  cancelSync();
  if (state.reachAbort) state.reachAbort.abort();
  const ctrl = new AbortController();
  state.reachAbort = ctrl;
  el("runReach").disabled = true;
  const rs = el("reachStatus");
  rs.textContent = "Расчёт дальности: слои, OSM, Дейкстра…";
  rs.className = "status";
  const radiusKm = Number(el("radius").value);
  const n = radiusKm >= 60 ? 1024 : Number(el("gridsize").value);
  const body = {
    lat: state.lat,
    lon: state.lon,
    t_hours: Number(el("tHours").value),
    radius_km: radiusKm,
    n,
    mode: el("reachMode").value,
    start_datetime: el("startDatetime").value || null,
    tz_offset_h: Number(el("tzOffset").value),
    tempo: Number(el("tempo").value),
    schedule: el("schedule").value,
  };
  try {
    const data = await postJson("/api/reach", body, ctrl.signal, REACH_TIMEOUT_MS);
    if (seq !== state.reachSeq) return;
    renderReach(data);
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
    if (seq !== state.reachSeq) return;
    rs.textContent = `Ошибка расчёта дальности: ${describeError(err)}`;
    rs.className = "status err";
  } finally {
    if (state.reachAbort === ctrl) state.reachAbort = null;
    state.reachBusy = false;
    el("runReach").disabled = state.lat === null || state.busy;
  }
}

el("runReach").addEventListener("click", runReach);

async function runAnalysis() {
  if (state.lat === null) return;
  if (state.abort) state.abort.abort();   // отменяем прошлый клик (анализ и OSM)
  cancelSync();
  const ctrl = new AbortController();
  state.abort = ctrl;
  state.busy = true;
  runBtn.disabled = true;
  el("runReach").disabled = true;
  if (state.reachAbort) {
    state.reachAbort.abort();
    state.reachAbort = null;
  }
  state.reachSeq += 1;   // устаревший ответ /api/reach не должен рисоваться поверх нового клика
  clearReach();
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
      el("runReach").disabled = state.reachBusy;
    }
  }
}

fetch("/api/legend")
  .then((r) => r.json())
  .then((d) => { el("attribution").textContent = d.attribution; })
  .catch(() => {});
