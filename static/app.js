"use strict";

const ANALYZE_TIMEOUT_MS = 60000;
const OSM_TIMEOUT_MS = 60000;

const map = L.map("map", { center: [61.67, 50.82], zoom: 9, zoomControl: true });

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
  osmFeatures: null,
  layers: {},
  warnings: [],
  busy: false,
  abort: null,   // AbortController текущего клика (анализ + OSM)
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

  if (state.marker) state.marker.setLatLng([lat, lon]);
  else state.marker = L.marker([lat, lon]).addTo(map);

  const radius = Number(el("radius").value) * 1000;
  if (state.circle) state.circle.setLatLng([lat, lon]).setRadius(radius);
  else state.circle = L.circle([lat, lon], { radius, color: "#1f6feb", weight: 1, fill: false, dashArray: "4 4" }).addTo(map);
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
    style: (f) => KIND_STYLE[f.properties.kind] || { color: "#64748b", weight: 1 },
    pointToLayer: (f, latlng) =>
      L.circleMarker(latlng, { radius: 4, color: (KIND_STYLE[f.properties.kind] || { color: "#64748b" }).color, fillOpacity: 0.8 }),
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

async function loadOsm(body, ctrl) {
  setStatus("Карта поверхностей готова. Догружаю OSM: дороги, реки, мосты…");
  try {
    const data = await postJson("/api/osm", body, ctrl.signal, OSM_TIMEOUT_MS);
    if (state.abort !== ctrl) return;   // клик устарел — его отменили
    state.layers.osm = data.status === "ok"
      ? data
      : { status: "unavailable", error: data.error, seconds: data.seconds };
    if (data.status === "ok") drawFeatures(data.geojson);
    state.warnings = state.warnings.concat(data.warnings || []);
    renderLayers();
    renderWarnings();
    setStatus(`Готово: поверхности + OSM (${data.seconds} с)`);
  } catch (err) {
    if (state.abort !== ctrl) return;
    state.layers.osm = { status: "unavailable", error: describeError(err), seconds: 0 };
    renderLayers();
    setStatus("Поверхности готовы, OSM недоступен", true);
  }
}

async function runAnalysis() {
  if (state.lat === null) return;
  if (state.abort) state.abort.abort();   // отменяем прошлый клик (анализ и OSM)
  const ctrl = new AbortController();
  state.abort = ctrl;
  state.busy = true;
  runBtn.disabled = true;
  setStatus("Загрузка тайлов WorldCover и Terrarium…");

  const body = {
    lat: state.lat,
    lon: state.lon,
    radius_km: Number(el("radius").value),
    n: Number(el("gridsize").value),
  };

  try {
    const data = await postJson("/api/analyze", body, ctrl.signal, ANALYZE_TIMEOUT_MS);
    if (state.abort !== ctrl) return;

    if (state.overlay) map.removeLayer(state.overlay);
    state.overlay = L.imageOverlay(`${data.overlay_url}?t=${Date.now()}`, data.extent, {
      opacity: Number(el("opacity").value) / 100,
      interactive: false,
    }).addTo(map);

    state.layers = data.layers;
    state.warnings = data.warnings || [];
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
    }
  }
}

fetch("/api/legend")
  .then((r) => r.json())
  .then((d) => { el("attribution").textContent = d.attribution; })
  .catch(() => {});
