"use strict";

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------

const S = {
  areas: null,       // [{code,name,grid,walkable_pct,size,tags}]
  algoNames: {},     // raw algorithm name -> display name
  mapCode: null,
  mapDoc: null,      // raw map.json document
  meta: {},          // corpus metadata for the open map
  bg: null,          // HTMLImageElement (background)
  walk: null,        // Uint8Array(width*height), row-major
  start: null,       // [x, y]
  goal: null,        // [x, y]
  blockers: [],      // [[x, y], ...]
  routes: null,      // last /api/search response
  mode: "start",     // start | goal | blocker
  conn: 8,
  heuristic: "auto",
  inflation: 1.0,
  showWalkable: true,
  highlight: -1,     // results-table row to emphasize on the canvas
  hidden: new Set(), // route indices hidden via the per-row checkboxes
  hover: null,       // [x, y] cell under the cursor
};

// Blocker change history for Ctrl+Z / Ctrl+Y (undo/redo). Ops:
//   {t:"add", cell} | {t:"remove", cell, index} | {t:"clear", cells:[...]}
const hist = { undo: [], redo: [] };
const HIST_CAP = 500;

function record(op) {
  hist.undo.push(op);
  if (hist.undo.length > HIST_CAP) hist.undo.shift();
  hist.redo.length = 0; // a new action invalidates the redo branch
}

function undoBlocker() {
  const op = hist.undo.pop();
  if (!op) return false;
  if (op.t === "add") {
    const i = S.blockers.findIndex((b) => b[0] === op.cell[0] && b[1] === op.cell[1]);
    if (i >= 0) S.blockers.splice(i, 1);
  } else if (op.t === "remove") {
    if (!isBlocked(op.cell[0], op.cell[1])) {
      S.blockers.splice(Math.min(op.index, S.blockers.length), 0, op.cell);
    }
  } else { // clear
    S.blockers = [...op.cells];
  }
  hist.redo.push(op);
  draw();
  return true;
}

function redoBlocker() {
  const op = hist.redo.pop();
  if (!op) return false;
  if (op.t === "add") {
    if (!isBlocked(op.cell[0], op.cell[1])) S.blockers.push(op.cell);
  } else if (op.t === "remove") {
    const i = S.blockers.findIndex((b) => b[0] === op.cell[0] && b[1] === op.cell[1]);
    if (i >= 0) S.blockers.splice(i, 1);
  } else { // clear
    S.blockers = [];
  }
  hist.undo.push(op);
  draw();
  return true;
}

const cam = { scale: 1, ox: 0, oy: 0 }; // screen = world_px * scale + offset
let fitScale = 1;
let openSeq = 0;   // guards against stale async map loads racing navigation

// Same per-algorithm colors as the CLI renderer (visualize.ROUTE_COLORS).
const ROUTE_COLORS = ["#d62728", "#1f77b4", "#17becf", "#9467bd", "#ff7f0e", "#8c564b"];

// ---------------------------------------------------------------------------
// dom helpers
// ---------------------------------------------------------------------------

const $ = (id) => document.getElementById(id);
const canvas = $("map-canvas");
const ctx = canvas.getContext("2d");

let toastTimer = null;
function toast(msg, kind = "") {
  const el = $("toast");
  el.textContent = msg;
  el.className = kind;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 3400);
}

function setStatus(msg, isErr = false) {
  const el = $("status");
  el.textContent = msg || "";
  el.className = isErr ? "err" : "";
}

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, opts);
  const doc = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(doc.error || `HTTP ${res.status}`);
  return doc;
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------

function route() {
  const m = location.hash.match(/^#\/map\/([A-Z0-9]{2,16})$/);
  if (m) openMap(m[1]);
  else showBrowse();
}

function showBrowse() {
  openSeq++; // cancel any in-flight map load
  S.mapCode = null;
  $("map-view").hidden = true;
  $("browse-view").hidden = false;
  $("map-title").textContent = "";
  setStatus(S.areas ? `browsing ${S.areas.length} areas` : "loading corpus…");
}

async function openMap(code) {
  const seq = ++openSeq;
  $("browse-view").hidden = true;
  $("map-view").hidden = false;
  $("map-title").textContent = code;
  S.mapCode = code;
  S.start = null; S.goal = null; S.blockers = []; S.routes = null; S.hover = null;
  S.highlight = -1; S.hidden.clear(); S.bg = null; walkCv = null;
  hist.undo.length = 0; hist.redo.length = 0;
  stopAnim(); // a new map invalidates any running search animation
  updateEndpointLabels();
  clearResults();
  setStatus(`loading ${code}…`);
  try {
    const doc = await api(`/api/area/${code}`);
    if (seq !== openSeq) return; // user navigated away while loading
    S.mapDoc = doc.map;
    S.meta = doc.meta || {};
    buildWalkable();
    $("map-title").textContent = S.meta.name ? `${code} — ${S.meta.name}` : code;
    const img = new Image();
    img.onload = () => {
      if (seq !== openSeq) return;
      S.bg = img;
      fitCamera();
      draw();
      setStatus(""); // the map is ready; drop the "loading…" note
    };
    img.onerror = () => { if (seq === openSeq) toast(`could not load background for ${code}`, "err"); };
    img.src = `/media/${code}/background.png`;
    resizeCanvas(); // the canvas was hidden until now
    draw();
  } catch (e) {
    if (seq !== openSeq) return;
    setStatus(e.message, true);
    toast(e.message, "err");
    showBrowse();
  }
}

function buildWalkable() {
  const d = S.mapDoc;
  S.walk = new Uint8Array(d.width * d.height);
  for (let y = 0; y < d.height; y++) {
    const row = d.walkable_rows[y];
    for (let x = 0; x < d.width; x++) S.walk[y * d.width + x] = row[x] ? 1 : 0;
  }
}

window.addEventListener("hashchange", route);

// ---------------------------------------------------------------------------
// browse view
// ---------------------------------------------------------------------------

async function loadAreas() {
  if (S.areas) return;
  try {
    const doc = await api("/api/areas");
    S.areas = doc.areas;
    buildSizeFilter();
    buildTagChips();
    renderCards();
    if ($("map-view").hidden) setStatus(`browsing ${S.areas.length} areas`);
  } catch (e) {
    setStatus(e.message, true);
  }
}

function buildSizeFilter() {
  const sizes = [...new Set(S.areas.map((a) => a.size).filter(Boolean))].sort();
  const sel = $("size-filter");
  for (const s of sizes) {
    const o = document.createElement("option");
    o.value = s;
    o.textContent = s;
    sel.appendChild(o);
  }
}

function buildTagChips() {
  const counts = new Map();
  for (const a of S.areas) for (const t of a.tags || []) counts.set(t, (counts.get(t) || 0) + 1);
  const top = [...counts.entries()]
    .sort((x, y) => y[1] - x[1] || x[0].localeCompare(y[0]))
    .slice(0, 14);
  const wrap = $("tag-chips");
  for (const [t] of top) {
    const c = document.createElement("span");
    c.className = "chip";
    c.textContent = t;
    c.onclick = () => { c.classList.toggle("on"); renderCards(); };
    wrap.appendChild(c);
  }
}

function filteredAreas() {
  const q = $("q").value.trim().toLowerCase();
  const size = $("size-filter").value;
  const tags = [...document.querySelectorAll(".chip.on")].map((c) => c.textContent.toLowerCase());
  return S.areas.filter((a) => {
    if (size && a.size !== size) return false;
    if (tags.length && !tags.some((t) => (a.tags || []).includes(t))) return false;
    if (!q) return true;
    const hay = `${a.code} ${a.name} ${(a.tags || []).join(" ")}`.toLowerCase();
    return q.split(/\s+/).every((part) => hay.includes(part));
  });
}

function renderCards() {
  const list = filteredAreas();
  $("browse-count").textContent = `${list.length} of ${S.areas.length} areas`;
  const grid = $("cards");
  grid.innerHTML = "";
  for (const a of list) {
    const card = document.createElement("div");
    card.className = "card";
    card.onclick = () => { location.hash = `#/map/${a.code}`; };
    const img = document.createElement("img");
    img.loading = "lazy";
    img.src = `/media/${a.code}/thumb.png?w=430`;
    img.alt = a.name || a.code;
    const body = document.createElement("div");
    body.className = "card-body";
    const [gw, gh] = a.grid || [0, 0];
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = a.name || a.code;
    const code = document.createElement("div");
    code.className = "code";
    code.textContent = a.code;
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = `${gw}×${gh} · ${a.walkable_pct ?? "?"}% walkable${a.size ? ` · ${a.size}` : ""}`;
    body.append(code, name, meta);
    card.append(img, body);
    grid.appendChild(card);
  }
}

$("q").addEventListener("input", renderCards);
$("size-filter").addEventListener("change", renderCards);

// ---------------------------------------------------------------------------
// camera + canvas
// ---------------------------------------------------------------------------

function mapPx() {
  const d = S.mapDoc;
  return [d.width * d.cell_size_px[0], d.height * d.cell_size_px[1]];
}

function resizeCanvas() {
  const wrap = $("canvas-wrap");
  if (wrap.clientWidth === 0) return; // hidden
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(wrap.clientWidth * dpr));
  canvas.height = Math.max(1, Math.round(wrap.clientHeight * dpr));
  draw();
}

function fitCamera() {
  if (!S.mapDoc) return;
  const wrap = $("canvas-wrap");
  const [W, H] = mapPx();
  fitScale = Math.min(wrap.clientWidth / W, wrap.clientHeight / H) * 0.96;
  cam.scale = fitScale;
  cam.ox = (wrap.clientWidth - W * fitScale) / 2;
  cam.oy = (wrap.clientHeight - H * fitScale) / 2;
}

function toWorld(sx, sy) { return [(sx - cam.ox) / cam.scale, (sy - cam.oy) / cam.scale]; }

function toCell(wx, wy) {
  const d = S.mapDoc;
  if (!d) return null;
  const cx = Math.floor(wx / d.cell_size_px[0]);
  const cy = Math.floor(wy / d.cell_size_px[1]);
  if (cx < 0 || cy < 0 || cx >= d.width || cy >= d.height) return null;
  return [cx, cy];
}

// Walkable overlay: one canvas pixel per cell, scaled up with nearest-neighbour.
let walkCv = null;
function ensureWalkCanvas() {
  if (walkCv && walkCv._code === S.mapCode) return walkCv;
  const d = S.mapDoc;
  walkCv = document.createElement("canvas");
  walkCv.width = d.width;
  walkCv.height = d.height;
  const wctx = walkCv.getContext("2d");
  const img = wctx.createImageData(d.width, d.height);
  for (let i = 0; i < S.walk.length; i++) {
    if (S.walk[i]) {
      img.data[i * 4] = 0; img.data[i * 4 + 1] = 200; img.data[i * 4 + 2] = 60; img.data[i * 4 + 3] = 255;
    }
  }
  wctx.putImageData(img, 0, 0);
  walkCv._code = S.mapCode;
  return walkCv;
}

function colorFor(i) { return ROUTE_COLORS[i % ROUTE_COLORS.length]; }

function drawEndpoint(cell, kind) {
  const d = S.mapDoc;
  const [x, y] = cell;
  const px = (x + 0.5) * d.cell_size_px[0];
  const py = (y + 0.5) * d.cell_size_px[1];
  if (kind === "start") {
    const r = 7 / cam.scale;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = "#3fbf3f";
    ctx.fill();
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 2 / cam.scale;
    ctx.stroke();
  } else {
    const s = 8 / cam.scale;
    ctx.beginPath();
    ctx.moveTo(px - s, py - s); ctx.lineTo(px + s, py + s);
    ctx.moveTo(px + s, py - s); ctx.lineTo(px - s, py + s);
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 5 / cam.scale;
    ctx.stroke();
    ctx.strokeStyle = "#ff2d2d";
    ctx.lineWidth = 2.5 / cam.scale;
    ctx.stroke();
  }
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!S.mapDoc) return;
  const [W, H] = mapPx();
  ctx.setTransform(dpr * cam.scale, 0, 0, dpr * cam.scale, dpr * cam.ox, dpr * cam.oy);

  if (S.bg) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(S.bg, 0, 0, W, H);
  } else {
    ctx.fillStyle = "#1a1d22";
    ctx.fillRect(0, 0, W, H);
  }

  if (S.showWalkable) {
    const wc = ensureWalkCanvas();
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = 0.55; // same overlay strength as the CLI renderer
    ctx.drawImage(wc, 0, 0, W, H);
    ctx.globalAlpha = 1;
    ctx.imageSmoothingEnabled = true;
  }

  const d = S.mapDoc;
  const csx = d.cell_size_px[0], csy = d.cell_size_px[1];
  const lw = (px) => px / cam.scale; // constant on-screen width, in world units

  // Search animation layers: expanded (closed) cells + current frontier.
  if (anim.route >= 0 && closedCv) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(closedCv, 0, 0, W, H);
    ctx.drawImage(frontierCv, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    if (anim.step > 0 && anim.step < anim.total) { // outline the cell being expanded now
      const [cx, cy] = S.routes.routes[anim.route].expansion[anim.step - 1];
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = lw(2);
      ctx.strokeRect(cx * csx + 0.5, cy * csy + 0.5, Math.max(1, csx - 1), Math.max(1, csy - 1));
    }
  }

  if (S.routes) {
    // Same lane scheme as the CLI renderer (visualize.annotate_multi_search):
    // routes are ordered longest-first into lanes and each shifted perpendicular
    // to its start-goal direction, so no route can hide under another — agreeing
    // routes read as tight parallel lines. Two passes (all halos, then all
    // lines) keep crossings clean. The gap is constant on screen at any zoom.
    const gap = lw(4);
    // Solo mode: only the animating route is drawn — always while exporting
    // (a clean per-algorithm video), or on demand via the "hide others" box.
    const solo = anim.route >= 0 && (anim.solo || anim.exporting);
    const vis = [];
    for (let i = 0; i < S.routes.routes.length; i++) {
      const r = S.routes.routes[i];
      if (!r.success || !r.path || !r.path.length || S.hidden.has(i)) continue;
      if (solo && i !== anim.route) continue;
      if (i === anim.route && anim.step < anim.total) continue; // path appears when the search finishes
      vis.push({ i, pts: r.path.map(([x, y]) => [(x + 0.5) * csx, (y + 0.5) * csy]) });
    }
    if (vis.length) {
      const plen = (p) => {
        let s = 0;
        for (let j = 1; j < p.length; j++) s += Math.hypot(p[j][0] - p[j - 1][0], p[j][1] - p[j - 1][1]);
        return s;
      };
      const lanePts = vis
        .map((v) => ({ ...v, len: plen(v.pts) }))
        .sort((a, b) => b.len - a.len)
        .map(({ i, pts }, lane) => {
          let ox = 0;
          let oy = 0;
          if (lane > 0) {
            const dx = pts[pts.length - 1][0] - pts[0][0];
            const dy = pts[pts.length - 1][1] - pts[0][1];
            const L = Math.hypot(dx, dy);
            if (L > 0) {
              ox = (-dy / L) * gap * lane;
              oy = (dx / L) * gap * lane;
            }
          }
          return { i, pts: pts.map(([x, y]) => [x + ox, y + oy]) };
        });
      const trace = (p) => {
        ctx.beginPath();
        for (let j = 0; j < p.length; j++) {
          if (j) ctx.lineTo(p[j][0], p[j][1]);
          else ctx.moveTo(p[j][0], p[j][1]);
        }
      };
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      for (let pass = 0; pass < 2; pass++) {
        for (const { i, pts } of lanePts) {
          // Non-highlighted routes go near-invisible so the hovered one reads clean.
          const dimmed = S.highlight >= 0 && S.highlight !== i;
          ctx.globalAlpha = dimmed ? 0.07 : 1;
          trace(pts);
          if (pass === 0) {
            ctx.strokeStyle = "rgba(0,0,0,0.75)";
            ctx.lineWidth = lw(4.5);
          } else {
            ctx.strokeStyle = colorFor(i);
            ctx.lineWidth = lw(2.5);
          }
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
    }
  }

  for (const [x, y] of S.blockers) {
    ctx.fillStyle = "#8b0000"; // dark-red squares, like the CLI renderer
    ctx.strokeStyle = "#000";
    ctx.lineWidth = lw(1);
    ctx.fillRect(x * csx, y * csy, csx, csy);
    ctx.strokeRect(x * csx + 0.5, y * csy + 0.5, Math.max(1, csx - 1), Math.max(1, csy - 1));
  }

  if (S.start) drawEndpoint(S.start, "start");
  if (S.goal) drawEndpoint(S.goal, "goal");

  if (S.hover) {
    const [hx, hy] = S.hover;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = lw(1.5);
    ctx.strokeRect(hx * csx, hy * csy, csx, csy);
  }
}

// ---------------------------------------------------------------------------
// interaction
// ---------------------------------------------------------------------------

let drag = null; // {sx, sy, ox, oy, panning, painting, lastCell}

function evPos(e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function isBlocked(x, y) { return S.blockers.some((b) => b[0] === x && b[1] === y); }

function addBlocker(c) {
  if (isBlocked(c[0], c[1])) return;
  const cell = [c[0], c[1]];
  S.blockers.push(cell);
  record({ t: "add", cell });
  draw();
}

function removeBlocker(i) {
  const cell = S.blockers.splice(i, 1)[0];
  record({ t: "remove", cell, index: i });
  draw();
}

function clearBlockers() {
  if (!S.blockers.length) return;
  record({ t: "clear", cells: [...S.blockers] });
  S.blockers = [];
  draw();
}

function updateReadout() {
  const el = $("coord-readout");
  if (!S.hover || !S.mapDoc) { el.textContent = "–"; el.className = ""; return; }
  const [x, y] = S.hover;
  const walkable = S.walk[y * S.mapDoc.width + x] === 1;
  const blocked = isBlocked(x, y);
  el.textContent = `(${x}, ${y}) — ${blocked ? "blocker" : walkable ? "walkable" : "not walkable"}`;
  el.className = walkable && !blocked ? "walk" : "blocked";
}

canvas.addEventListener("mousedown", (e) => {
  if (!S.mapDoc) return;
  const [sx, sy] = evPos(e);
  drag = {
    sx, sy,
    ox: cam.ox, oy: cam.oy,
    panning: e.button === 1,
    painting: e.button === 0 && S.mode === "blocker",
    lastCell: null,
  };
  if (e.button === 1) canvas.classList.add("panning");
  // Paint the first cell immediately so a plain click places one blocker;
  // dragging then continues from that cell.
  if (drag.painting) {
    const [wx, wy] = toWorld(sx, sy);
    const c = toCell(wx, wy);
    if (c) { addBlocker(c); drag.lastCell = c; }
  }
  e.preventDefault();
});

canvas.addEventListener("mousemove", (e) => {
  const [sx, sy] = evPos(e);
  const [wx, wy] = toWorld(sx, sy);
  S.hover = toCell(wx, wy);
  updateReadout();
  if (drag) {
    const dx = sx - drag.sx, dy = sy - drag.sy;
    if (!drag.panning && !drag.painting && Math.hypot(dx, dy) > 4) {
      drag.panning = true; // left-drag in start/goal mode pans once it moves
      canvas.classList.add("panning");
    }
    if (drag.panning) {
      cam.ox = drag.ox + dx;
      cam.oy = drag.oy + dy;
    } else if (drag.painting && S.hover &&
               (!drag.lastCell || S.hover[0] !== drag.lastCell[0] || S.hover[1] !== drag.lastCell[1])) {
      addBlocker(S.hover);
      drag.lastCell = S.hover;
    }
  }
  draw();
});

window.addEventListener("mouseup", (e) => {
  if (!drag) return;
  const wasClick = e.button === 0 && !drag.panning && !drag.painting;
  drag = null;
  canvas.classList.remove("panning");
  if (wasClick) handleClick();
});

function handleClick() {
  const c = S.hover;
  if (!c || !S.mapDoc) return;
  const [x, y] = c;
  const walkable = S.walk[y * S.mapDoc.width + x] === 1;
  if (S.mode === "start" || S.mode === "goal") {
    if (!walkable) return toast(`(${x}, ${y}) is not walkable`, "err");
    if (isBlocked(x, y)) return toast(`(${x}, ${y}) is occupied by a blocker — right-click it to remove`, "err");
    S[S.mode] = c;
    updateEndpointLabels();
    draw();
  } else {
    if (!walkable) return toast(`(${x}, ${y}) is not walkable — nothing to block`, "err");
    addBlocker(c);
  }
}

canvas.addEventListener("mouseleave", () => { S.hover = null; updateReadout(); draw(); });

canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const [sx, sy] = evPos(e);
  const [wx, wy] = toWorld(sx, sy);
  const c = toCell(wx, wy);
  if (!c) return;
  const i = S.blockers.findIndex((b) => b[0] === c[0] && b[1] === c[1]);
  if (i >= 0) removeBlocker(i); // undoable via Ctrl+Z
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const [sx, sy] = evPos(e);
  zoomAt(sx, sy, Math.pow(1.0015, -e.deltaY));
}, { passive: false });

function zoomAt(sx, sy, f) {
  const ns = clamp(cam.scale * f, fitScale * 0.2, fitScale * 64);
  const real = ns / cam.scale;
  cam.ox = sx - (sx - cam.ox) * real;
  cam.oy = sy - (sy - cam.oy) * real;
  cam.scale = ns;
  draw();
}

$("zoom-in").onclick = () => { const w = $("canvas-wrap"); zoomAt(w.clientWidth / 2, w.clientHeight / 2, 1.4); };
$("zoom-out").onclick = () => { const w = $("canvas-wrap"); zoomAt(w.clientWidth / 2, w.clientHeight / 2, 1 / 1.4); };
$("zoom-fit").onclick = () => { fitCamera(); draw(); };

new ResizeObserver(() => resizeCanvas()).observe($("canvas-wrap"));

// ---------------------------------------------------------------------------
// sidebar: modes, endpoints, settings, algorithms
// ---------------------------------------------------------------------------

function setMode(mode) {
  S.mode = mode;
  document.querySelectorAll(".mode").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
}
document.querySelectorAll(".mode").forEach((b) => { b.onclick = () => setMode(b.dataset.mode); });

window.addEventListener("keydown", (e) => {
  const t = e.target;
  // Only text-like fields swallow shortcuts — checkboxes and buttons keep the
  // keyboard alive after a click, otherwise mode keys die after one use.
  const inField =
    (t instanceof HTMLInputElement && !["checkbox", "radio"].includes(t.type)) ||
    t instanceof HTMLSelectElement ||
    t instanceof HTMLTextAreaElement;
  // Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) undo/redo blocker changes. Each keydown —
  // including autorepeat while held — steps one operation, so holding the keys
  // erases/rebuilds a painted wall cell by cell.
  if (!inField && (e.ctrlKey || e.metaKey)) {
    const k = e.key.toLowerCase();
    if (k === "z" && !e.shiftKey) { e.preventDefault(); undoBlocker(); return; }
    if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); redoBlocker(); return; }
  }
  if (inField) return;
  if (e.key === "1") setMode("start");
  else if (e.key === "2") setMode("goal");
  else if (e.key === "3") setMode("blocker");
});

$("clear-blockers").onclick = () => clearBlockers();

function updateEndpointLabels() {
  $("start-label").textContent = `start: ${S.start ? `(${S.start[0]}, ${S.start[1]})` : "–"}`;
  $("goal-label").textContent = `goal: ${S.goal ? `(${S.goal[0]}, ${S.goal[1]})` : "–"}`;
}

$("clear-start").onclick = () => { S.start = null; updateEndpointLabels(); draw(); };
$("clear-goal").onclick = () => { S.goal = null; updateEndpointLabels(); draw(); };

$("auto-pick").onclick = async () => {
  if (!S.mapCode) return;
  try {
    const r = await api("/api/autopick", { code: S.mapCode, start: S.start, goal: S.goal, connectivity: S.conn });
    S.start = r.start;
    S.goal = r.goal;
    updateEndpointLabels();
    draw();
    if (r.notes && r.notes.length) toast(r.notes.join(" "), "ok");
  } catch (e) {
    toast(e.message, "err");
  }
};

$("show-walkable").onchange = (e) => { S.showWalkable = e.target.checked; draw(); };
$("conn").onchange = (e) => { S.conn = parseInt(e.target.value, 10); };
$("heuristic").onchange = (e) => { S.heuristic = e.target.value; };
$("inflation").oninput = (e) => { S.inflation = parseFloat(e.target.value) || 1.0; };

// Color chips next to the algorithm checkboxes show which route color each
// checked algorithm will get (colors are assigned by position in the checked
// list, same as the CLI). Recomputed on every toggle.
function updateAlgoChips() {
  let k = 0;
  for (const cb of document.querySelectorAll("#algo-list input")) {
    const chip = cb.closest("label").querySelector(".swatch");
    if (cb.checked) {
      chip.style.background = ROUTE_COLORS[k % ROUTE_COLORS.length];
      chip.classList.remove("off");
      k++;
    } else {
      chip.style.background = "";
      chip.classList.add("off");
    }
  }
}

async function loadAlgoMeta() {
  try {
    const doc = await api("/api/algorithms");
    S.algoNames = doc.display_names;
    const list = $("algo-list");
    for (const a of doc.algorithms) {
      const label = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = a;
      cb.checked = doc.defaults.includes(a);
      cb.addEventListener("change", updateAlgoChips);
      const chip = document.createElement("span");
      chip.className = "swatch";
      label.append(cb, chip, document.createTextNode(" " + doc.display_names[a]));
      list.appendChild(label);
    }
    updateAlgoChips();
    const hsel = $("heuristic");
    for (const h of doc.heuristics) {
      const o = document.createElement("option");
      o.value = h;
      o.textContent = h;
      hsel.appendChild(o);
    }
  } catch (e) {
    setStatus(e.message, true);
  }
}

// ---------------------------------------------------------------------------
// run + results
// ---------------------------------------------------------------------------

function selectedAlgos() {
  return [...document.querySelectorAll("#algo-list input:checked")].map((i) => i.value);
}

$("run").onclick = async () => {
  if (!S.mapCode) return;
  const algos = selectedAlgos();
  if (!algos.length) return toast("pick at least one algorithm", "err");
  $("run").disabled = true;
  setStatus(`running ${algos.length} algorithm(s)…`);
  try {
    S.routes = await api("/api/search", {
      code: S.mapCode,
      start: S.start,
      goal: S.goal,
      algorithms: algos,
      connectivity: S.conn,
      heuristic: S.heuristic,
      inflation: S.inflation,
      blockers: S.blockers,
      expansion: true, // per-step expansion log for the search animation
    });
    // the server echoes back the endpoints it actually used (auto-pick included)
    S.start = S.routes.start;
    S.goal = S.routes.goal;
    updateEndpointLabels();
    stopAnim();
    drawResults();
    draw();
    const ok = S.routes.routes.filter((r) => r.success).length;
    setStatus(`${ok}/${S.routes.routes.length} routes found`);
  } catch (e) {
    toast(e.message, "err");
  } finally {
    $("run").disabled = false;
  }
};

function numCell(text, best) {
  const td = document.createElement("td");
  td.className = "num" + (best ? " best" : "");
  td.textContent = text;
  return td;
}

function clearResults() {
  $("results-section").hidden = true;
  document.querySelector("#results-table tbody").innerHTML = "";
}

function drawResults() {
  const sec = $("results-section");
  const tb = document.querySelector("#results-table tbody");
  if (!S.routes) { clearResults(); return; }
  sec.hidden = false;
  tb.innerHTML = "";
  S.hidden.clear(); // a fresh run shows every route again
  const rs = S.routes.routes;
  // Bold every row whose DISPLAYED value ties for best (same rule as the CLI legend).
  const succ = rs.filter((r) => r.success);
  const bestLen = succ.length ? succ.map((r) => r.path_length).reduce((a, b) => Math.min(a, b)).toFixed(1) : null;
  const bestTime = succ.length
    ? succ.map((r) => Math.round(r.wall_time_ms)).reduce((a, b) => Math.min(a, b)).toString()
    : null;

  rs.forEach((r, i) => {
    const tr = document.createElement("tr");
    tr.onmouseenter = () => { S.highlight = r.success ? i : -1; draw(); };
    tr.onmouseleave = () => { S.highlight = -1; draw(); };
    const tdName = document.createElement("td");
    const vis = document.createElement("input");
    vis.type = "checkbox";
    vis.checked = true;
    vis.title = "show/hide this route on the map";
    vis.onchange = () => {
      if (vis.checked) S.hidden.delete(i);
      else S.hidden.add(i);
      draw();
    };
    const chip = document.createElement("span");
    chip.className = "swatch";
    chip.style.background = colorFor(i);
    tdName.append(vis, chip, document.createTextNode(" " + (S.algoNames[r.algorithm] || r.algorithm)));
    if (r.success && r.expansion && $("show-anim").checked) {
      const play = document.createElement("button");
      play.className = "mini";
      play.textContent = "\u25B6";
      play.title = "play this algorithm's search animation";
      play.onclick = () => {
        if (anim.exporting) return; // an export owns the animation until it finishes
        if (anim.route === i && anim.playing) pauseAnim();
        else startAnim(i);
      };
      tdName.appendChild(play);
    }
    tr.appendChild(tdName);
    if (r.success) {
      const lenS = r.path_length.toFixed(1);
      const timeS = Math.round(r.wall_time_ms).toString();
      tr.append(numCell(lenS, lenS === bestLen), numCell(timeS, timeS === bestTime), numCell(String(r.nodes_expanded), false));
    } else {
      tr.appendChild(numCell("–", false));
      tr.appendChild(numCell("–", false));
      const tdErr = document.createElement("td");
      tdErr.className = "err-cell";
      tdErr.textContent = r.error || "failed";
      tdErr.title = r.error || "failed";
      tr.appendChild(tdErr);
    }
    tb.appendChild(tr);
  });
}

$("clear-routes").onclick = () => { stopAnim(); S.routes = null; S.highlight = -1; clearResults(); draw(); setStatus(""); };

// ---------------------------------------------------------------------------
// search-process animation (5h)
//
// Replays the server's per-step expansion log: dark cells are expanded
// (closed), amber is the current frontier. The frontier is derived
// client-side — every algorithm pushes each non-closed walkable neighbour of
// the expanded cell (same corner rule as MovementModel.neighbors) — so only
// the expansion ORDER needs to come from the engine.
// ---------------------------------------------------------------------------

const anim = { route: -1, step: 0, playing: false, exporting: false, speed: "auto", solo: false, events: null, total: 0, recorder: null, stream: null, gen: 0, holdUntil: 0 };
let closedCv = null; // 1px/cell offscreen canvas, stamped incrementally
let frontierCv = null;
let frontierMark = null;
let animAcc = 0;
let animLast = 0;

const ANIM_CLOSED = "rgba(30, 64, 128, 0.75)";
const ANIM_FRONTIER = "rgba(255, 193, 7, 0.9)";
const ANIM_END_HOLD_MS = 2500; // hold the finished frame so the revealed path lands in exported videos

function animSpeedPerSec() {
  if (anim.speed === "auto" || anim.speed === "custom") {
    const secs = anim.speed === "custom" ? Math.max(1, parseInt($("anim-duration").value, 10) || 6) : 6;
    return Math.min(4000, Math.max(1, Math.round(anim.total / secs)));
  }
  return parseInt(anim.speed, 10);
}

// events[k] = frontier cells first discovered when expansion k happens.
function buildAnimEvents(routeIdx) {
  const d = S.mapDoc;
  const r = S.routes.routes[routeIdx];
  const conn = S.routes.connectivity;
  // Walkability exactly as the search saw it: original map minus this run's blockers.
  const walk = new Uint8Array(S.walk);
  for (const [x, y] of S.routes.blockers || []) walk[y * d.width + x] = 0;
  const closed = new Uint8Array(d.width * d.height);
  const events = [];
  for (const [x, y] of r.expansion) {
    closed[y * d.width + x] = 1;
    const frontier = [];
    for (let ny = y - 1; ny <= y + 1; ny++) {
      for (let nx = x - 1; nx <= x + 1; nx++) {
        if (nx === x && ny === y) continue;
        const diag = nx !== x && ny !== y;
        if (conn === 4 && diag) continue;
        if (nx < 0 || ny < 0 || nx >= d.width || ny >= d.height) continue;
        if (diag && !(walk[y * d.width + nx] && walk[ny * d.width + x])) continue; // corner rule
        const j = ny * d.width + nx;
        if (!walk[j] || closed[j]) continue;
        frontier.push([nx, ny]);
      }
    }
    events.push(frontier);
  }
  return events;
}

function resetAnimCanvases() {
  const d = S.mapDoc;
  closedCv = document.createElement("canvas");
  closedCv.width = d.width;
  closedCv.height = d.height;
  closedCv.getContext("2d").fillStyle = ANIM_CLOSED;
  frontierCv = document.createElement("canvas");
  frontierCv.width = d.width;
  frontierCv.height = d.height;
  frontierCv.getContext("2d").fillStyle = ANIM_FRONTIER;
  frontierMark = new Uint8Array(d.width * d.height);
}

function dropRecorder() {
  if (anim.recorder) {
    anim.recorder.onstop = null; // never download an abandoned export
    anim.recorder.stop();
    anim.recorder = null;
  }
  if (anim.stream) { // release the canvas capture
    for (const t of anim.stream.getTracks()) t.stop();
    anim.stream = null;
  }
}

function startAnim(routeIdx) {
  const r = S.routes && S.routes.routes[routeIdx];
  if (!r || !r.success || !r.expansion || !r.expansion.length) return;
  dropRecorder(); // abandon a stale export without downloading it
  anim.route = routeIdx;
  anim.step = 0;
  anim.events = buildAnimEvents(routeIdx);
  anim.total = r.expansion.length;
  anim.playing = true;
  animAcc = 0;
  animLast = 0;
  anim.gen++; // invalidate any stale animation frame chain
  resetAnimCanvases();
  paintAnimBar();
  draw();
  scheduleAnimTick();
}

function scheduleAnimTick() {
  const g = anim.gen;
  requestAnimationFrame((ts) => { if (g === anim.gen) animTick(ts); });
}

function pauseAnim() {
  anim.playing = false;
  paintAnimBar();
}

function stopAnim() {
  dropRecorder(); // suppress the download from a cancelled export
  anim.route = -1;
  anim.step = 0;
  anim.playing = false;
  anim.exporting = false;
  anim.events = null;
  anim.total = 0;
  anim.holdUntil = 0;
  closedCv = null;
  frontierCv = null;
  paintAnimBar();
}

function advanceAnim(n) {
  const d = S.mapDoc;
  const r = S.routes.routes[anim.route];
  const cc = closedCv.getContext("2d");
  const fc = frontierCv.getContext("2d");
  for (let k = 0; k < n; k++) {
    const s = anim.step++;
    const [x, y] = r.expansion[s];
    const i = y * d.width + x;
    if (frontierMark[i]) { // leaving the frontier as it gets expanded
      fc.clearRect(x, y, 1, 1);
      frontierMark[i] = 0;
    }
    cc.fillRect(x, y, 1, 1);
    for (const [fx, fy] of anim.events[s]) {
      const fj = fy * d.width + fx;
      if (!frontierMark[fj]) {
        fc.fillRect(fx, fy, 1, 1);
        frontierMark[fj] = 1;
      }
    }
  }
  paintAnimBar();
}

function finishAnim() {
  anim.playing = false;
  animLast = 0;
  paintAnimBar();
  // The explored nodes stay visible — the revealed route is drawn on top of them.
  draw();
  if (anim.exporting && anim.recorder) {
    anim.holdUntil = performance.now() + ANIM_END_HOLD_MS; // keep capturing the finished frame
    scheduleAnimTick();
  }
}

function animTick(ts) {
  if (anim.route < 0) return;
  if (!anim.playing) {
    // End-hold after an exported search finishes: keep recording the revealed
    // route until ANIM_END_HOLD_MS elapses, then stop (onstop downloads it).
    // captureStream only emits frames when the canvas content changes, so each
    // hold tick redraws AND explicitly requests a frame from the stream.
    if (anim.exporting && anim.recorder) {
      if (ts >= anim.holdUntil) anim.recorder.stop();
      else {
        draw();
        if (anim.stream) for (const t of anim.stream.getTracks()) if (typeof t.requestFrame === "function") t.requestFrame();
        scheduleAnimTick();
      }
    }
    return;
  }
  if (!animLast) animLast = ts;
  const dt = Math.min(0.25, (ts - animLast) / 1000); // clamp tab-switch gaps
  animLast = ts;
  animAcc += dt * animSpeedPerSec();
  const n = Math.floor(animAcc);
  if (n > 0) {
    animAcc -= n;
    advanceAnim(Math.min(n, anim.total - anim.step));
    draw();
  }
  if (anim.step >= anim.total) finishAnim();
  else scheduleAnimTick();
}

function paintAnimBar() {
  $("anim-bar").hidden = !(S.routes && anim.route >= 0);
  if (anim.route < 0) return;
  $("anim-play").textContent = anim.playing ? "\u23F8" : "\u25B6";
  $("anim-progress").textContent = anim.total ? `${anim.step} / ${anim.total}` : "";
}

$("show-anim").onchange = () => {
  if (!$("show-anim").checked) stopAnim();
  drawResults(); // (re)build rows with/without the play buttons
  draw();
};
$("anim-play").onclick = () => {
  if (anim.route < 0 || anim.exporting) return;
  if (anim.playing) pauseAnim();
  else if (anim.step >= anim.total) startAnim(anim.route); // replay from the top
  else { anim.playing = true; animLast = 0; scheduleAnimTick(); }
};
$("anim-restart").onclick = () => { if (anim.route >= 0 && !anim.exporting) startAnim(anim.route); };
$("anim-reset").onclick = () => {
  stopAnim(); // stops playback/recording and clears the explored overlay
  anim.solo = false;
  $("anim-solo").checked = false;
  S.hidden.clear(); // every route visible again
  drawResults(); // refresh the per-route checkboxes in the table
  draw();
};
$("anim-speed").onchange = (e) => {
  anim.speed = e.target.value;
  $("anim-duration").hidden = anim.speed !== "custom";
};
$("anim-solo").onchange = (e) => { anim.solo = e.target.checked; draw(); };

$("anim-export").onclick = () => {
  if (anim.route < 0) return toast("play a route first", "err");
  if (anim.exporting) return; // one recording at a time
  if (typeof canvas.captureStream !== "function" || !window.MediaRecorder) {
    return toast("video export needs MediaRecorder + captureStream (Chrome/Edge/Firefox)", "err");
  }
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((t) =>
    MediaRecorder.isTypeSupported(t),
  );
  if (!mime) return toast("no supported video codec in this browser", "err");
  const i = anim.route;
  anim.exporting = true; // solo: draw() hides the other routes for the whole recording
  startAnim(i); // restart at the selected speed; its draw() now paints the solo state
  anim.stream = canvas.captureStream(30); // kept so the end-hold can requestFrame()
  const rec = new MediaRecorder(anim.stream, { mimeType: mime, videoBitsPerSecond: 8_000_000 });
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    anim.exporting = false;
    if (anim.stream) { for (const t of anim.stream.getTracks()) t.stop(); anim.stream = null; }
    const blob = new Blob(chunks, { type: "video/webm" });
    const name = `${S.mapCode}_${S.routes.routes[i].algorithm}_search.webm`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    toast(`saved ${name} (${(blob.size / 1e6).toFixed(1)} MB)`, "ok");
    draw(); // refresh the view now that exporting (and its forced solo) is over
  };
  anim.recorder = rec;
  setStatus("recording search animation…");
  rec.start(250);
};

// ---------------------------------------------------------------------------
// save + download
// ---------------------------------------------------------------------------

async function doSave(title, force) {
  const r = await api("/api/save", { title, force, doc: S.routes });
  setStatus(`saved to ${r.saved}`);
  toast(`saved to runs/${title}/`, "ok");
}

$("save-run").onclick = async () => {
  if (!S.routes) return toast("run a search first", "err");
  const title = prompt("Run title (written to runs/<title>/):", `${S.mapCode}_web`);
  if (!title) return;
  try {
    await doSave(title, false);
  } catch (e) {
    if (/already exists/.test(e.message) && confirm(`${e.message} — overwrite?`)) {
      try { await doSave(title, true); } catch (e2) { toast(e2.message, "err"); }
    } else {
      toast(e.message, "err");
    }
  }
};

$("download-json").onclick = () => {
  if (!S.routes) return toast("run a search first", "err");
  const blob = new Blob([JSON.stringify(S.routes, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${S.mapCode}_routes.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// ---------------------------------------------------------------------------
// theme music (served from media/audio/ at /theme.mp3)
// ---------------------------------------------------------------------------

const themeAudio = $("theme-audio");
const themeBtn = $("theme-toggle");
const themePanel = $("theme-player");
const themePlay = $("theme-play");
const themeSeek = $("theme-seek");
const themeTime = $("theme-time");
let themeOk = true;

function fmtTime(s) {
  if (!Number.isFinite(s)) return "0:00";
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function paintTheme() {
  themeBtn.classList.toggle("on", !themeAudio.paused && themeOk);
  themePlay.textContent = themeAudio.paused ? "\u25B6" : "\u23F8";
  themeTime.textContent = `${fmtTime(themeAudio.currentTime)} / ${fmtTime(themeAudio.duration)}`;
}

function paintSeek() {
  if (themeAudio.duration > 0) {
    themeSeek.value = String((themeAudio.currentTime / themeAudio.duration) * 100);
  }
}

// The ♫ button opens/closes the player dropdown; a click outside closes it.
// No autoplay — playback only starts from the play button.
themeBtn.onclick = (e) => {
  e.stopPropagation();
  themePanel.hidden = !themePanel.hidden;
};
document.addEventListener("click", (e) => {
  if (!themePanel.hidden && !themePanel.contains(e.target)) themePanel.hidden = true;
});

themePlay.onclick = () => {
  if (themeOk && themeAudio.paused) themeAudio.play().catch(() => {});
  else themeAudio.pause();
};

let seeking = false; // don't let timeupdate fight the slider while dragging
themeSeek.addEventListener("input", () => {
  seeking = true;
  if (themeAudio.duration > 0) {
    themeAudio.currentTime = (parseFloat(themeSeek.value) / 100) * themeAudio.duration;
  }
});
themeSeek.addEventListener("change", () => { seeking = false; });

themeAudio.addEventListener("play", paintTheme);
themeAudio.addEventListener("pause", paintTheme);
themeAudio.addEventListener("loadedmetadata", paintTheme);
themeAudio.addEventListener("timeupdate", () => { if (!seeking) paintSeek(); paintTheme(); });
themeAudio.addEventListener("error", () => { // file missing: disable the controls
  themeOk = false;
  themePlay.disabled = true;
  themeSeek.disabled = true;
  themeTime.textContent = "track missing";
});
paintTheme();

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------

(async function init() {
  setMode("start");
  await Promise.all([loadAreas(), loadAlgoMeta()]);
  route();
})();
