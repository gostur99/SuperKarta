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
  user: null,
  settings: {},
  activeParams: {},
  presets: [],
  paramSchema: null,
  historyRuns: [],
  historyTimer: null,
  loadedRequest: null,
  currentRunId: null,
  sourceRunId: null,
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
  state.sourceRunId = null;
  state.currentRunId = null;
  renderHistory();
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
    <div class="small">жилые зоны исключены из POC</div>`;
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

function esc(value) {
  return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

async function apiJson(url, options = {}) {
  const opts = { credentials: "same-origin", ...options };
  if (opts.body !== undefined && opts.body !== null) {
    opts.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
    if (typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  }
  const resp = await fetch(url, opts);
  const text = await resp.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (_) {}
  if (!resp.ok) {
    let detail = data && data.detail !== undefined ? data.detail : text.slice(0, 200);
    if (typeof detail !== "string") detail = JSON.stringify(detail);
    throw new Error(`HTTP ${resp.status}: ${detail}`);
  }
  return data;
}

const apiGet = (url) => apiJson(url);
const apiSend = (url, method, body) => apiJson(url, { method, body });

const SETTING_IDS = [
  "radius", "gridsize", "showSurface", "showOsm", "showPoc", "opacity", "pocOpacity",
  "pocContoursOnly", "tHours", "reachMode", "startDatetime", "tzOffset", "weatherMode",
  "nParticles", "pocSigma", "decisionInterval", "wTemp", "wWind", "wPrecip", "wSnow", "pAge", "pSex", "pMass", "pHeight",
  "pActivity", "pPack", "pHealth", "pProtection",
];

function collectSettings() {
  const out = {};
  for (const id of SETTING_IDS) {
    const node = el(id);
    if (!node) continue;
    out[id] = node.type === "checkbox" ? node.checked : node.value;
  }
  return out;
}

function setSelectValue(select, value) {
  const text = String(value);
  if (!Array.from(select.options).some((o) => o.value === text)) {
    select.add(new Option(text, text));
  }
  select.value = text;
}

function applySettings(settings) {
  if (!settings || typeof settings !== "object") return;
  for (const id of SETTING_IDS) {
    if (!Object.prototype.hasOwnProperty.call(settings, id)) continue;
    const node = el(id);
    if (!node) continue;
    if (node.type === "checkbox") node.checked = Boolean(settings[id]);
    else if (node.tagName === "SELECT") setSelectValue(node, settings[id]);
    else node.value = settings[id];
    if (id === "opacity" || id === "pocOpacity") node.dispatchEvent(new Event("input"));
    if (id === "weatherMode") node.dispatchEvent(new Event("change"));
  }
}

function applyRequestToForm(req) {
  if (!req || typeof req !== "object") return;
  if (req.t_hours !== null && req.t_hours !== undefined) el("tHours").value = req.t_hours;
  if (req.radius_km !== null && req.radius_km !== undefined) setSelectValue(el("radius"), req.radius_km);
  if (req.n !== null && req.n !== undefined) setSelectValue(el("gridsize"), req.n);
  if (req.mode) el("reachMode").value = req.mode;
  el("startDatetime").value = req.start_datetime || "";
  if (req.tz_offset_h !== null && req.tz_offset_h !== undefined) el("tzOffset").value = req.tz_offset_h;
  if (req.weather_mode) {
    setSelectValue(el("weatherMode"), req.weather_mode);
    el("weatherMode").dispatchEvent(new Event("change"));
  }
  if (req.n_particles !== null && req.n_particles !== undefined) {
    setSelectValue(el("nParticles"), req.n_particles);
  }
  if (req.sigma_cells !== null && req.sigma_cells !== undefined) {
    el("pocSigma").value = req.sigma_cells;
  }
  if (req.decision_interval_h !== null && req.decision_interval_h !== undefined) {
    el("decisionInterval").value = req.decision_interval_h;
  }
  const w = req.weather || {};
  if (w.temp_c !== undefined) el("wTemp").value = w.temp_c;
  if (w.wind_kmh !== undefined) el("wWind").value = w.wind_kmh;
  if (w.precip_mm_h !== undefined) el("wPrecip").value = w.precip_mm_h;
  if (w.snow_depth_m !== undefined) el("wSnow").value = w.snow_depth_m;
  const p = req.profile || {};
  if (p.age !== undefined) el("pAge").value = p.age;
  if (p.sex) el("pSex").value = p.sex;
  if (p.mass_kg !== undefined) el("pMass").value = p.mass_kg;
  if (p.height_m !== undefined) el("pHeight").value = p.height_m;
  if (p.activity_rating !== undefined) el("pActivity").value = p.activity_rating;
  if (p.pack_kg !== undefined) el("pPack").value = p.pack_kg;
  if (p.health) el("pHealth").value = p.health;
  el("pProtection").checked = Boolean(p.weather_protection);
}

function setAuthStatus(text, err = false) {
  const node = el("authStatus");
  node.textContent = text || "";
  node.className = "small" + (err ? " err" : "");
}

function setAccountStatus(text, err = false) {
  const node = el("accountStatus");
  node.textContent = text || "";
  node.className = "small" + (err ? " err" : "");
}

function setCalibrationStatus(text, err = false) {
  const node = el("calibrationStatus");
  node.textContent = text || "";
  node.className = "small" + (err ? " err" : "");
}

function setHistoryStatus(text, err = false) {
  const node = el("historyStatus");
  node.textContent = text || "";
  node.className = "small" + (err ? " err" : "");
}

function populateCalibrationValues(overrides = null) {
  const ov = overrides || state.activeParams || {};
  for (const input of document.querySelectorAll(".cal-input")) {
    const key = input.dataset.key;
    input.value = Object.prototype.hasOwnProperty.call(ov, key) ? ov[key] : "";
  }
}

function renderCalibrationGroups() {
  const schema = state.paramSchema;
  if (!schema) return;
  const groupNames = {
    energy: "Энергетика и профиль",
    fatigue: "Усталость и погода",
    movement: "Движение по местности",
    behavior: "Поведение",
  };
  state.paramByKey = {};
  el("calibrationGroups").innerHTML = (schema.groups || []).map((group, gi) => {
    const rows = (group.params || []).map((p) => {
      state.paramByKey[p.key] = p;
      return `<div class="cal-param">
        <label title="${esc(p.description)} Источник: ${esc(p.source)}">
          ${esc(p.label)} <span class="cal-unit">(${esc(p.unit)})</span>
          <input class="cal-input" type="number" data-key="${esc(p.key)}"
            min="${p.min}" max="${p.max}" step="${p.step}" placeholder="${p.default}">
        </label>
      </div>`;
    }).join("");
    return `<details class="cal-group"${gi === 0 ? " open" : ""}>
      <summary>${esc(groupNames[group.id] || group.id)} (${(group.params || []).length})</summary>
      ${rows}
    </details>`;
  }).join("");
  populateCalibrationValues();
}

function collectCalibrationOverrides() {
  const out = {};
  for (const input of document.querySelectorAll(".cal-input")) {
    if (input.value.trim() === "") continue;
    const key = input.dataset.key;
    const spec = (state.paramByKey || {})[key];
    const v = Number(input.value);
    if (!Number.isFinite(v)) throw new Error(`Параметр ${key}: нужно число`);
    if (spec && (v < spec.min || v > spec.max)) {
      throw new Error(`${spec.label}: диапазон ${spec.min}…${spec.max} ${spec.unit}`);
    }
    if (spec && Math.abs(v - spec.default) <= 1e-12) continue;
    out[key] = v;
  }
  return out;
}

function renderPresets() {
  const select = el("presetSelect");
  const prev = select.value;
  const presets = state.presets || [];
  if (!presets.length) {
    select.innerHTML = `<option value="">— нет пресетов —</option>`;
  } else {
    select.innerHTML = presets.map((p) =>
      `<option value="${p.id}">${esc(p.name)} (${Object.keys(p.overrides || {}).length})</option>`
    ).join("");
    if (presets.some((p) => String(p.id) === prev)) select.value = prev;
  }
  el("applyPresetBtn").disabled = !presets.length;
  el("deletePresetBtn").disabled = !presets.length;
}

function renderHistory() {
  const box = el("historyList");
  if (!state.user) {
    box.innerHTML = `<div class="history-empty">Войдите в личный кабинет, чтобы видеть сохранённые расчёты.</div>`;
    return;
  }
  const runs = state.historyRuns || [];
  if (!runs.length) {
    box.innerHTML = `<div class="history-empty">Сохранённых расчётов пока нет.</div>`;
    return;
  }
  box.innerHTML = runs.map((r) => {
    const m = r.metrics || {};
    const date = r.created_at ? new Date(r.created_at).toLocaleString("ru-RU") : "";
    const coords = (r.lat !== null && r.lat !== undefined)
      ? `${Number(r.lat).toFixed(4)}, ${Number(r.lon).toFixed(4)}` : "";
    const active = r.id === state.currentRunId ? " active" : "";
    return `<div class="history-item${active}" data-id="${esc(r.id)}">
      <div class="history-title">${esc(r.title)}</div>
      <div class="small history-meta">${esc(date)} · ${esc(coords)} · T=${esc(r.t_hours)} ч ·
        R90=${Number(m.r90_km || 0).toFixed(2)} км · R99=${Number(m.r99_km || 0).toFixed(2)} км
        ${r.algorithm_version ? ` · модель ${esc(r.algorithm_version)}` : ""}
        ${r.notes ? `<br>Заметка: ${esc(r.notes)}` : ""}</div>
      <div class="history-actions">
        <button class="open-run" data-action="open" data-id="${esc(r.id)}">Открыть</button>
        <button data-action="rename" data-id="${esc(r.id)}">Переименовать</button>
        <button data-action="notes" data-id="${esc(r.id)}">Заметка</button>
        <button class="danger" data-action="delete" data-id="${esc(r.id)}">Удалить</button>
      </div>
    </div>`;
  }).join("");
}

async function loadHistory() {
  if (!state.user) { renderHistory(); return; }
  try {
    const search = el("historySearch").value.trim();
    const data = await apiGet(`/api/runs?search=${encodeURIComponent(search)}&limit=100`);
    state.historyRuns = data.runs || [];
    renderHistory();
    setHistoryStatus(state.historyRuns.length ? `Показано расчётов: ${state.historyRuns.length}` : "");
  } catch (err) {
    setHistoryStatus(`История: ${describeError(err)}`, true);
  }
}

async function openRun(id) {
  try {
    setHistoryStatus("Загрузка сохранённого расчёта…");
    const data = await apiGet(`/api/runs/${encodeURIComponent(id)}`);
    const resp = data.response;
    const req = data.request || {};
    state.currentRunId = id;
    state.sourceRunId = id;
    state.loadedRequest = req;
    applyRequestToForm(req);
    setPoint(resp.params.lat, resp.params.lon);
    map.setView([resp.params.lat, resp.params.lon], map.getZoom());
    const finalR = Number(resp.params.radius_km || req.radius_km || 15);
    if (state.circle) state.circle.setRadius(finalR * 1000);
    if (state.osmFeatures) {
      map.removeLayer(state.osmFeatures);
      state.osmFeatures = null;
    }
    if (resp.overlay && resp.overlay.surface_url && resp.overlay.surface_extent) {
      applySurfaceOverlay(resp.overlay.surface_url, resp.overlay.surface_extent, finalR);
    } else {
      if (state.overlay) map.removeLayer(state.overlay);
      state.overlay = null;
      state.overlayRadiusKm = null;
    }
    renderPoc(resp);
    renderHistory();
    el("rerunBtn").disabled = false;
    const when = data.run && data.run.created_at
      ? new Date(data.run.created_at).toLocaleString("ru-RU") : "";
    setHistoryStatus(`Открыт сохранённый расчёт${when ? " от " + when : ""} · модель ${data.algorithm_version || "?"}`);
  } catch (err) {
    setHistoryStatus(`Не удалось открыть расчёт: ${describeError(err)}`, true);
  }
}

async function refreshAccount(applyFormSettings) {
  try {
    const data = await apiGet("/api/auth/me");
    handleAccount(data, applyFormSettings);
  } catch (err) {
    setAccountStatus(`Аккаунт: ${describeError(err)}`, true);
  }
}

function handleAccount(data, applyFormSettings = true) {
  const user = data && data.user ? data.user : null;
  state.user = user;
  if (!user) {
    el("accountGuest").style.display = "";
    el("accountUser").style.display = "none";
    const hint = el("demoHint");
    if (data && data.demo && data.demo.username) {
      hint.textContent = `Стартовый аккаунт: логин ${data.demo.username}, пароль ${data.demo.password}`;
      hint.style.display = "";
    } else {
      hint.style.display = "none";
    }
    el("accountName").textContent = "";
    el("calibrationGuestHint").style.display = "";
    setAccountStatus("");
    state.settings = {};
    state.activeParams = {};
    state.presets = [];
    state.currentRunId = null;
    state.sourceRunId = null;
    state.loadedRequest = null;
    el("rerunBtn").disabled = true;
    renderPresets();
    populateCalibrationValues();
    renderHistory();
    setHistoryStatus("");
    return;
  }
  el("accountGuest").style.display = "none";
  el("accountUser").style.display = "";
  el("accountName").textContent = user.username;
  el("calibrationGuestHint").style.display = "none";
  state.settings = data.settings || {};
  if (applyFormSettings) applySettings(state.settings);
  state.activeParams = data.active_params || {};
  state.presets = data.presets || [];
  renderPresets();
  populateCalibrationValues();
  loadHistory();
}

async function authAction(mode) {
  const username = el("authUser").value.trim();
  const password = el("authPass").value;
  if (!username || !password) {
    setAuthStatus("Укажите логин и пароль.", true);
    return;
  }
  setAuthStatus(mode === "register" ? "Регистрация…" : "Вход…");
  try {
    const data = await apiSend(`/api/auth/${mode}`, "POST", { username, password });
    el("authPass").value = "";
    setAuthStatus("");
    handleAccount(data, true);
    setAccountStatus(`Вы вошли как ${data.user.username}.`);
    setCalibrationStatus("");
  } catch (err) {
    setAuthStatus(describeError(err), true);
  }
}

async function logout() {
  try {
    await apiSend("/api/auth/logout", "POST", {});
  } catch (_) {}
  await refreshAccount(false);
  setAuthStatus("Вы вышли из аккаунта.");
}

async function saveSettings() {
  if (!state.user) { setAuthStatus("Войдите, чтобы сохранить настройки.", true); return; }
  try {
    const data = await apiSend("/api/account/settings", "PUT", { settings: collectSettings() });
    state.settings = data.settings || {};
    setAccountStatus("Настройки формы сохранены для аккаунта.");
  } catch (err) {
    setAccountStatus(`Настройки: ${describeError(err)}`, true);
  }
}

async function changePassword() {
  if (!state.user) return;
  try {
    await apiSend("/api/auth/password", "POST", {
      old_password: el("oldPass").value,
      new_password: el("newPass").value,
    });
    el("oldPass").value = "";
    el("newPass").value = "";
    setAccountStatus("Пароль изменён, сессия обновлена.");
  } catch (err) {
    setAccountStatus(`Пароль: ${describeError(err)}`, true);
  }
}

async function loadParamSchema() {
  try {
    state.paramSchema = await apiGet("/api/params/schema");
    renderCalibrationGroups();
  } catch (err) {
    setCalibrationStatus(`Не удалось загрузить параметры: ${describeError(err)}`, true);
  }
}

async function saveCalibration() {
  if (!state.user) {
    setCalibrationStatus("Войдите в личный кабинет, чтобы применить калибровку.", true);
    return;
  }
  try {
    const overrides = collectCalibrationOverrides();
    const data = await apiSend("/api/account/calibration", "PUT", { overrides });
    state.activeParams = data.overrides || {};
    populateCalibrationValues();
    setCalibrationStatus(
      `Активно параметров: ${Object.keys(state.activeParams).length} · хэш ${data.params_hash}.`
    );
  } catch (err) {
    setCalibrationStatus(describeError(err), true);
  }
}

async function resetCalibration() {
  if (!state.user) {
    state.activeParams = {};
    populateCalibrationValues();
    setCalibrationStatus("Поля сброшены к значениям по умолчанию.");
    return;
  }
  try {
    const data = await apiSend("/api/account/calibration", "PUT", { overrides: {} });
    state.activeParams = data.overrides || {};
    populateCalibrationValues();
    setCalibrationStatus("Калибровка сброшена к значениям по умолчанию.");
  } catch (err) {
    setCalibrationStatus(describeError(err), true);
  }
}

async function savePreset() {
  if (!state.user) {
    setCalibrationStatus("Войдите в личный кабинет, чтобы сохранять пресеты.", true);
    return;
  }
  try {
    const name = el("presetName").value.trim();
    if (!name) throw new Error("Укажите название пресета.");
    const overrides = collectCalibrationOverrides();
    const data = await apiSend("/api/calibration/presets", "POST", { name, overrides });
    await refreshAccount(false);
    const created = data.preset && data.preset.id;
    if (created !== undefined) el("presetSelect").value = String(created);
    setCalibrationStatus(`Пресет «${name}» сохранён.`);
  } catch (err) {
    setCalibrationStatus(describeError(err), true);
  }
}

async function applyPreset() {
  if (!state.user) { setCalibrationStatus("Войдите в личный кабинет.", true); return; }
  const id = el("presetSelect").value;
  if (!id) { setCalibrationStatus("Нет выбранного пресета.", true); return; }
  try {
    const data = await apiSend(`/api/calibration/presets/${encodeURIComponent(id)}/activate`, "POST", {});
    state.activeParams = data.overrides || {};
    populateCalibrationValues();
    setCalibrationStatus(`Пресет активирован · хэш ${data.params_hash}.`);
  } catch (err) {
    setCalibrationStatus(describeError(err), true);
  }
}

async function deletePreset() {
  if (!state.user) return;
  const id = el("presetSelect").value;
  if (!id) return;
  const preset = (state.presets || []).find((p) => String(p.id) === String(id));
  if (!confirm(`Удалить пресет «${preset ? preset.name : id}»?`)) return;
  try {
    await apiSend(`/api/calibration/presets/${encodeURIComponent(id)}`, "DELETE");
    await refreshAccount(false);
    setCalibrationStatus("Пресет удалён.");
  } catch (err) {
    setCalibrationStatus(describeError(err), true);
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
    <p class="small">Контуры POC (условная карта, без перенормировки после маски застройки): красный — 50%,
      оранжевый — 90%, голубой — 99% (тёмная обводка).
      Частиц в сетке ${(m.particles_in_grid * 100).toFixed(1)}%, POC-масса ${((m.poc_mass || 0) * 100).toFixed(2)}%
      (на карте после сглаживания/маски ${((m.poc_map_mass || 0) * 100).toFixed(2)}%),
      на краю ${(m.edge_mass * 100).toFixed(2)}%,
      идут в момент T ${(m.moving_share_at_T * 100).toFixed(0)}%, R=0 у ${(m.R_zero_share * 100).toFixed(0)}%.
      Поглощено жилыми зонами и исключено из POC: ${((m.settlement_mass || 0) * 100).toFixed(2)}%;
      осталось в стартовой застройке и исключено: ${((m.start_settlement_mass || 0) * 100).toFixed(2)}%;
      вне сетки: ${((m.outside_grid_mass || 0) * 100).toFixed(2)}%.</p>
    ${snapCtl}
    <table class="reach-table">
      <tr><th>T′</th><th>R90, км</th><th>R99, км</th><th>90%, км²</th><th>R</th><th>G</th></tr>
      ${rows}
    </table>
    <p class="small">Погода: ${w.source || "?"}${w.cached ? " (кэш)" : ""}, ${(w.temp_c || []).join("…")} °C,
      ветер до ${w.wind_max_kmh ?? "?"} км/ч, осадки до ${w.precip_max_mm_h ?? "?"} мм/ч, снег до ${w.snow_depth_max_m ?? "?"} м.
      ${w.note ? "(" + w.note + ")" : ""}</p>
    <p class="small">Профиль (физика): ${prof.age} лет, ${prof.sex === "f" ? "жен." : "муж."}, ${prof.mass_kg} кг, рост ${prof.height_m} м,
      груз ${prof.pack_kg} кг, подготовка ${prof.activity_rating}/10, здоровье: ${prof.health};
      VO2max ≈ ${prof.vo2max_ml_kg_min} мл/кг/мин, P_lim ≈ ${prof.p_lim_base_w} Вт.</p>
    <p class="small">Поведенческая тактика: ${behaviors}.
      ${(data.model && data.model.behavior_model) || "взрослый хайкер (Hashimoto)"}.</p>`;

  const snap = el("pocSnap");
  if (snap) snap.addEventListener("input", () => setPocSnapshot(Number(snap.value)));

  const crit = (data.warnings && data.warnings.critical) || [];
  const startWarn = data.warnings && data.warnings.start_in_settlement
    ? "<div>⚠ Точка старта в застройке: из связной застройки вокруг старта можно выйти, но она и остальные жилые зоны исключаются из POC.</div>"
    : "";
  el("reachWarnings").innerHTML = startWarn + crit.map((x) => `<div>⚠ ${x}</div>`).join("");
  const assum = (data.warnings && data.warnings.assumptions) || [];
  const info = data.model && data.model.info ? data.model.info : {};
  el("reachAssumptionList").innerHTML = `
    <ul>${assum.map((a) => `<li>${a}</li>`).join("")}</ul>
    <p class="small">Параметры: T=${p.t_hours} ч · R=${p.radius_km} км · сетка ${p.grid} (шаг ${p.step_m} м) ·
      частиц ${p.n_particles} · сглаживание ${p.sigma_cells ?? "?"} кл. · перевыбор поведения ${p.decision_interval_h ?? "?"} ч ·
      seed ${p.seed} · шаг ${(p.dt_h * 60).toFixed(1)} мин (${p.steps}) · режим ${p.mode} ·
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
  const activeOverrides = state.activeParams || {};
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
    sigma_cells: Number(el("pocSigma").value),
    decision_interval_h: Number(el("decisionInterval").value),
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
    model_params: Object.keys(activeOverrides).length ? activeOverrides : null,
    source_run_id: state.sourceRunId || null,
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
    state.loadedRequest = body;
    state.sourceRunId = null;
    if (data.saved_run) {
      state.currentRunId = data.saved_run.id;
      el("rerunBtn").disabled = false;
      setHistoryStatus(`Сохранено в личном кабинете: ${data.saved_run.title}`);
      loadHistory();
      renderHistory();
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

el("loginBtn").addEventListener("click", () => authAction("login"));
el("registerBtn").addEventListener("click", () => authAction("register"));
el("logoutBtn").addEventListener("click", logout);
el("changePassBtn").addEventListener("click", changePassword);
el("saveSettingsBtn").addEventListener("click", saveSettings);
el("saveCalibrationBtn").addEventListener("click", saveCalibration);
el("resetCalibrationBtn").addEventListener("click", resetCalibration);
el("savePresetBtn").addEventListener("click", savePreset);
el("applyPresetBtn").addEventListener("click", applyPreset);
el("deletePresetBtn").addEventListener("click", deletePreset);
el("presetSelect").addEventListener("change", () => {
  const id = el("presetSelect").value;
  const preset = (state.presets || []).find((p) => String(p.id) === String(id));
  if (!preset) return;
  el("presetName").value = preset.name;
  populateCalibrationValues(preset.overrides || {});
});
el("historyRefresh").addEventListener("click", loadHistory);
el("historySearch").addEventListener("input", () => {
  clearTimeout(state.historyTimer);
  state.historyTimer = setTimeout(loadHistory, 300);
});
el("rerunBtn").addEventListener("click", () => {
  if (!state.loadedRequest) return;
  state.sourceRunId = state.currentRunId;
  runPoc();
});
el("historyList").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-action]");
  if (!btn) return;
  const id = btn.dataset.id;
  const action = btn.dataset.action;
  const run = (state.historyRuns || []).find((r) => r.id === id);
  if (!run) return;
  if (action === "open") {
    await openRun(id);
  } else if (action === "rename") {
    const title = prompt("Новое название расчёта", run.title);
    if (title === null) return;
    try {
      await apiSend(`/api/runs/${encodeURIComponent(id)}`, "PATCH", { title });
      await loadHistory();
    } catch (err) {
      setHistoryStatus(`Переименование: ${describeError(err)}`, true);
    }
  } else if (action === "notes") {
    const notes = prompt("Заметка к расчёту", run.notes || "");
    if (notes === null) return;
    try {
      await apiSend(`/api/runs/${encodeURIComponent(id)}`, "PATCH", { notes });
      await loadHistory();
    } catch (err) {
      setHistoryStatus(`Заметка: ${describeError(err)}`, true);
    }
  } else if (action === "delete") {
    if (!confirm(`Удалить расчёт «${run.title}»?`)) return;
    try {
      await apiSend(`/api/runs/${encodeURIComponent(id)}`, "DELETE");
      if (state.currentRunId === id) {
        state.currentRunId = null;
        state.sourceRunId = null;
        el("rerunBtn").disabled = true;
      }
      await loadHistory();
    } catch (err) {
      setHistoryStatus(`Удаление: ${describeError(err)}`, true);
    }
  }
});

loadParamSchema();
apiGet("/api/auth/me")
  .then((d) => handleAccount(d, true))
  .catch(() => handleAccount({ user: null }, false));

fetch("/api/legend")
  .then((r) => r.json())
  .then((d) => { el("attribution").textContent = d.attribution; })
  .catch(() => {});
