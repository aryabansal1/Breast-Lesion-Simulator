const $ = (id) => document.getElementById(id);
const state = { comp: "fatty", clock: 1.5, opts: null, result: null, charts: {}, csv: null };
const PX_PER_MM = 100 / 60;           // breast drawing: ~60 mm radius
const SHAPE_SIZE = { sphere_r4: [8, 8], sphere_r7: [14, 14], ellipsoid_9x5x5: [18, 10], victre_spiculated_14: [14, 14] };
const COMP_DOTS = { fatty: 6, scattered: 20, hetero: 45, dense: 90 };

function rand(seed) { let s = seed; return () => (s = (s * 16807) % 2147483647) / 2147483647; }
function clockXY(h, r) { const t = (h % 12) / 12 * 2 * Math.PI; return [r * Math.sin(t), -r * Math.cos(t)]; }
function clockText(h) { const hh = Math.floor(h) || 12, m = Math.round((h % 1) * 60); return `${hh}:${String(m).padStart(2, "0")}`; }
function fmtHz(f) { return f >= 1e6 ? `${f / 1e6} MHz` : `${+(f / 1e3).toFixed(3)} kHz`; }
function measLabel(m) { return m.type === "bipolar" ? `${m.inject[0]}–${m.inject[1]} (bipolar)` : `${m.inject[0]}→${m.inject[1]} | ${m.sense[0]}–${m.sense[1]}`; }
function svgEl(tag, attrs) { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; }

function glandDots(svg, n, R, seed) {
  const r = rand(seed);
  for (let i = 0; i < n; i++) {
    const a = r() * 2 * Math.PI, d = Math.sqrt(r()) * R * 0.85;
    svg.appendChild(svgEl("ellipse", { cx: d * Math.cos(a), cy: d * Math.sin(a), rx: R * (0.05 + 0.07 * r()), ry: R * (0.04 + 0.05 * r()),
      transform: `rotate(${r() * 180} ${d * Math.cos(a)} ${d * Math.sin(a)})`, fill: "#C9B8EA", opacity: 0.85 }));
  }
}

function buildTiles() {
  const box = $("comps");
  Object.entries(state.opts.compositions).forEach(([k, label], i) => {
    const t = document.createElement("div");
    t.className = "tile" + (k === state.comp ? " sel" : "");
    const svg = svgEl("svg", { viewBox: "-40 -40 80 80", width: 70, height: 70 });
    svg.appendChild(svgEl("circle", { r: 36, fill: "#FCEFE6", stroke: "#D9C3B5" }));
    glandDots(svg, COMP_DOTS[k], 36, 7 + i);
    t.appendChild(svg);
    t.insertAdjacentHTML("beforeend", `<div>${label}</div>`);
    t.tabIndex = 0; t.setAttribute("role", "button");
    t.onclick = () => { state.comp = k; document.querySelectorAll(".tile").forEach((x) => x.classList.remove("sel")); t.classList.add("sel"); drawBreast(); };
    t.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); t.click(); } };
    box.appendChild(t);
  });
}

function lesionSize() {
  const s = $("shape").value;
  return s === "custom_sphere" ? [+$("diam").value, +$("diam").value] : SHAPE_SIZE[s];
}

function drawBreast() {
  const svg = $("breast");
  svg.innerHTML = "";
  svg.appendChild(svgEl("circle", { r: 100, fill: "#FCEFE6", stroke: "#D9C3B5", "stroke-width": 2 }));
  glandDots(svg, COMP_DOTS[state.comp] * 2, 100, 3 + Object.keys(COMP_DOTS).indexOf(state.comp));
  for (let h = 0; h < 12; h += 1.5) {
    const [x, y] = clockXY(h, 55), on = state.opts.grid_clock.some((g) => Math.abs(g - (h || 12)) < 1e-6 || Math.abs(g - h) < 1e-6);
    if (on) svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 2, fill: "#B9AFCF" }));
  }
  svg.appendChild(svgEl("circle", { r: 6, fill: "#D9A38F" }));
  if ($("lesionOn").checked) {
    const [x, y] = clockXY(state.clock, 55), [a, b] = lesionSize().map((d) => d * PX_PER_MM / 2);
    if ($("shape").value === "victre_spiculated_14") {
      const pts = []; for (let i = 0; i < 24; i++) { const r = i % 2 ? a * 0.6 : a * 1.25, t = i / 24 * 2 * Math.PI; pts.push(`${x + r * Math.cos(t)},${y + r * Math.sin(t)}`); }
      svg.appendChild(svgEl("polygon", { points: pts.join(" "), fill: "#D2315A", opacity: 0.9 }));
    } else svg.appendChild(svgEl("ellipse", { cx: x, cy: y, rx: a, ry: b, fill: "#D2315A", opacity: 0.9, transform: `rotate(${state.clock * 30} ${x} ${y})` }));
  }
  state.opts.electrodes.forEach((e) => {
    const [x, y] = clockXY(e.clock_hour, 55);
    svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 8.3, fill: "#5B3FA0", stroke: "white", "stroke-width": 2 }));
    const t = svgEl("text", { x, y: y + 3.5, "text-anchor": "middle", "font-size": 9, fill: "white", "font-weight": 700 }); t.textContent = e.id; svg.appendChild(t);
  });
  $("posText").textContent = $("lesionOn").checked ? `lesion at ${clockText(state.clock)} o'clock` : "no lesion";
  updateBadge();
}

function isPrecomputed() {
  if (!$("lesionOn").checked) return true;
  const clockOk = state.opts.grid_clock.some((g) => Math.abs(g - state.clock) < 1e-6);
  return $("shape").value !== "custom_sphere" && clockOk && state.opts.grid_depth.includes(+$("depth").value);
}

function updateBadge() {
  const b = $("modeBadge");
  if (isPrecomputed()) { b.className = "badge fast"; b.textContent = "Instant: from the precomputed 4-electrode dataset"; }
  else { b.className = "badge slow"; b.textContent = "Live finite-element run: about 1–3 min"; }
}

function request() {
  return { composition: state.comp, lesion: $("lesionOn").checked, shape: $("shape").value, diameter_mm: +$("diam").value,
           material: $("material").value, clock_hour: state.clock, depth_mm: +$("depth").value };
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail));
  return j;
}

async function runSim() {
  $("simError").classList.add("hidden");
  $("runBtn").disabled = true;
  const req = request();
  try {
    let j = await api("/api/simulate", req);
    if (j.status === "running") {
      $("progress").classList.remove("hidden");
      while (j.status === "running") {
        await new Promise((r) => setTimeout(r, 1500));
        const id = j.job_id ?? state.job; state.job = id;
        j = await api(`/api/job/${id}`);
        $("progFill").style.width = `${Math.max(4, 100 * j.done / j.total)}%`;
        $("progText").textContent = `solving ${j.done}/${j.total} frequencies · ${Math.round(j.elapsed)} s`;
      }
      if (j.status === "error") throw new Error(j.error);
    }
    state.result = { ...j.result, req };
    showResult();
  } catch (e) {
    $("simError").textContent = e.message; $("simError").classList.remove("hidden");
  } finally {
    $("runBtn").disabled = false; $("progress").classList.add("hidden"); state.job = null;
  }
}

function derived() {
  const { Z, Z_baseline } = state.result, mag = (p) => Math.hypot(p[0], p[1]);
  return Z.map((row, i) => row.map((p, j) => {
    const b = Z_baseline[i][j], m = mag(p), mb = mag(b);
    return { mag: m, magB: mb, pct: 100 * (m - mb) / mb, dOhm: m - mb, ph: Math.atan2(p[1], p[0]) * 180 / Math.PI, phB: Math.atan2(b[1], b[0]) * 180 / Math.PI };
  }));
}

function showResult() {
  $("step2").classList.remove("hidden");
  const D = derived(), M = state.opts.measurements, F = state.opts.frequencies_hz;
  let best = { v: 0, i: 0, j: 0 }, bestOhm = 0;
  D.forEach((row, i) => row.forEach((d, j) => { if (Math.abs(d.pct) > Math.abs(best.v)) best = { v: d.pct, i, j }; bestOhm = Math.max(bestOhm, Math.abs(d.dOhm)); }));
  const lesion = state.result.req.lesion;
  $("kMax").textContent = lesion ? `${best.v >= 0 ? "+" : ""}${best.v.toFixed(2)} %` : "0 %";
  $("kOhm").textContent = lesion ? `${bestOhm.toFixed(3)} Ω` : "0 Ω";
  $("kSrc").textContent = state.result.source === "live" ? `live, ${state.result.seconds} s` : "dataset";
  $("kSrcL").textContent = state.result.source === "live" ? "finite-element run" : "precomputed 4-electrode record";
  if (lesion) { $("freqSel").value = best.i; $("measSel").value = best.j; }
  drawCharts(); drawTable(D);
  $("step2").scrollIntoView({ behavior: "smooth" });
}

function drawCharts() {
  const D = derived(), M = state.opts.measurements, F = state.opts.frequencies_hz, fi = +$("freqSel").value, mj = +$("measSel").value;
  Object.values(state.charts).forEach((c) => c.destroy());
  const pct = D[fi].map((d) => d.pct);
  state.charts.bar = new Chart($("barChart"), {
    type: "bar",
    data: { labels: M.map(measLabel), datasets: [{ data: pct, backgroundColor: pct.map((v) => (v >= 0 ? "#D2315A" : "#5B3FA0")), borderRadius: 4 }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.toFixed(3)} %` } } },
               scales: { y: { title: { display: true, text: "% change in |Z| (lesion vs. none)" } }, x: { ticks: { font: { size: 10 } } } } },
  });
  state.charts.line = new Chart($("lineChart"), {
    type: "line",
    data: { labels: F.map(fmtHz), datasets: [
      { label: "no lesion", data: D.map((r) => r[mj].magB), borderColor: "#9C88D6", backgroundColor: "#9C88D6", tension: 0.3 },
      { label: state.result.req.lesion ? "with lesion" : "this breast", data: D.map((r) => r[mj].mag), borderColor: "#D2315A", backgroundColor: "#D2315A", borderDash: [6, 4], tension: 0.3 }] },
    options: { scales: { y: { title: { display: true, text: "|Z| (Ω)" } }, x: { title: { display: true, text: "frequency" } } } },
  });
}

function drawTable(D) {
  const M = state.opts.measurements, F = state.opts.frequencies_hz;
  let h = "<table><tr><th>frequency</th><th>measurement</th><th>|Z| no lesion (Ω)</th><th>|Z| this breast (Ω)</th><th>% change</th><th>phase no lesion (°)</th><th>phase this breast (°)</th></tr>";
  D.forEach((row, i) => row.forEach((d, j) => {
    h += `<tr><td>${fmtHz(F[i])}</td><td>${M[j].id}</td><td>${d.magB.toFixed(4)}</td><td>${d.mag.toFixed(4)}</td><td>${d.pct.toFixed(3)}</td><td>${d.phB.toFixed(3)}</td><td>${d.ph.toFixed(3)}</td></tr>`;
  }));
  $("table").innerHTML = h + "</table>";
}

function downloadCsv() {
  const M = state.opts.measurements, F = state.opts.frequencies_hz, { Z, Z_baseline } = state.result;
  let s = "side,frequency_hz,measurement_id,z_re_ohm,z_im_ohm\n";
  [["left", Z], ["right", Z_baseline]].forEach(([side, A]) => A.forEach((row, i) => row.forEach((p, j) => { s += `${side},${F[i]},${M[j].id},${p[0]},${p[1]}\n`; })));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([s], { type: "text/csv" }));
  a.download = "bioimpedance_readings.csv"; a.click();
}

function parseCsv(text) {
  const M = state.opts.measurements.map((m) => m.id), F = state.opts.frequencies_hz;
  const cells = (ln) => ln.split(",").map((c) => c.trim().replace(/^"(.*)"$/, "$1").trim());
  const lines = text.trim().split(/\r?\n/), head = cells(lines[0]).map((c) => c.toLowerCase());
  const col = (n) => { const k = head.indexOf(n); if (k < 0) throw new Error(`CSV is missing column "${n}"`); return k; };
  const [cs, cf, cm, cr, ci] = ["side", "frequency_hz", "measurement_id", "z_re_ohm", "z_im_ohm"].map(col);
  const out = { left: F.map(() => M.map(() => null)), right: F.map(() => M.map(() => null)) };
  lines.slice(1).forEach((ln) => {
    const v = cells(ln), side = (v[cs] ?? "").toLowerCase(), i = F.findIndex((f) => Math.abs(f - +v[cf]) < 1), j = M.indexOf(v[cm]);
    const num = (x) => (x === undefined || x === "" ? NaN : +x), re = num(v[cr]), im = num(v[ci]);
    if (out[side] && i >= 0 && j >= 0 && Number.isFinite(re) && Number.isFinite(im)) out[side][i][j] = [re, im];
  });
  const missing = ["left", "right"].reduce((n, s) => n + out[s].flat().filter((x) => x === null).length, 0);
  if (missing) throw new Error(`CSV is missing or has blank/invalid values for ${missing} of 98 readings (need 7 frequencies × 7 measurements per side)`);
  return out;
}

function setGauge(p) {
  const L = Math.PI * 80, arc = $("gArc");
  arc.style.strokeDasharray = L; arc.style.strokeDashoffset = L * (1 - p);
  arc.style.stroke = p >= 0.5 ? "#D2315A" : "#1E9E6A";
  $("gText").textContent = `${Math.round(p * 100)}%`;
}

async function runDetector() {
  $("detError").classList.add("hidden");
  try {
    let pair;
    if ($("srcCsv").checked) {
      if (!state.csv) throw new Error("Choose a CSV file first.");
      pair = state.csv;
    } else {
      if (!state.result) throw new Error("Run the simulator first (step 1), or upload a CSV.");
      pair = { left: state.result.Z, right: state.result.Z_baseline };
    }
    $("detBtn").disabled = true;
    const r = await api("/api/detect", { ...pair, noise: $("noiseOn").checked });
    setGauge(r.probability);
    const box = $("verdictBox");
    box.className = "verdict " + (r.flagged ? "flag" : "clear");
    $("verdict").textContent = r.flagged ? "Lesion flagged" : "No lesion flagged";
    $("members").textContent = `5 networks voted: ${r.members.map((p) => Math.round(p * 100) + "%").join(" · ")}`;
    drawHeat(r.difference_map);
  } catch (e) {
    $("detError").textContent = e.message; $("detError").classList.remove("hidden");
  } finally { $("detBtn").disabled = false; }
}

function drawHeat(H) {
  const M = state.opts.measurements, F = state.opts.frequencies_hz, mx = Math.max(3, ...H.flat());
  const g = $("heat"); g.className = "heat"; g.style.gridTemplateColumns = `90px repeat(${M.length}, 1fr)`;
  let h = `<div class="h"></div>` + M.map((m) => `<div class="h">${measLabel(m)}</div>`).join("");
  H.forEach((row, i) => {
    h += `<div class="h">${fmtHz(F[i])}</div>`;
    row.forEach((v) => { const a = Math.min(1, v / mx); h += `<div style="background:rgba(210,49,90,${a.toFixed(2)});color:${a > 0.55 ? "white" : "#1E1B2E"}">${v.toFixed(1)}</div>`; });
  });
  g.innerHTML = h; $("heatWrap").classList.remove("hidden");
}

async function init() {
  state.opts = await api("/api/options");
  buildTiles();
  Object.entries(state.opts.shapes).forEach(([k, v]) => $("shape").add(new Option(v, k, false, k === "sphere_r7")));
  Object.entries(state.opts.materials).forEach(([k, v]) => $("material").add(new Option(v, k)));
  state.opts.frequencies_hz.forEach((f, i) => $("freqSel").add(new Option(fmtHz(f), i)));
  state.opts.measurements.forEach((m, j) => $("measSel").add(new Option(measLabel(m), j)));
  $("breast").onclick = (ev) => {
    const pt = $("breast").createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform($("breast").getScreenCTM().inverse());
    let h = Math.round(((Math.atan2(p.x, -p.y) / (2 * Math.PI) * 12 + 12) % 12) * 2) / 2;
    state.clock = h === 0 ? 12 : h; drawBreast();
  };
  $("breast").setAttribute("tabindex", "0");
  $("breast").setAttribute("aria-label", "Lesion position: use the left/right arrow keys to move it around the clock");
  $("breast").onkeydown = (ev) => {
    const d = { ArrowRight: 0.5, ArrowUp: 0.5, ArrowLeft: -0.5, ArrowDown: -0.5 }[ev.key];
    if (d === undefined) return;
    ev.preventDefault();
    const h = (state.clock + d + 12) % 12; state.clock = h === 0 ? 12 : h; drawBreast();
  };
  $("lesionOn").onchange = () => { $("lesionOpts").classList.toggle("hidden", !$("lesionOn").checked); $("lesionLabel").textContent = $("lesionOn").checked ? "Lesion present" : "No lesion"; drawBreast(); };
  $("shape").onchange = () => { $("diamRow").classList.toggle("hidden", $("shape").value !== "custom_sphere"); drawBreast(); };
  $("diam").oninput = () => { $("diamVal").textContent = $("diam").value; drawBreast(); };
  const depth = () => { $("depthVal").textContent = $("depth").value; $("depthDot").style.left = `${8 + 84 * ($("depth").value - 6) / 18}%`; updateBadge(); };
  $("depth").oninput = depth; depth();
  $("runBtn").onclick = runSim; $("detBtn").onclick = runDetector; $("dlBtn").onclick = downloadCsv;
  $("freqSel").onchange = drawCharts; $("measSel").onchange = drawCharts;
  document.querySelectorAll("input[name=src]").forEach((r) => (r.onchange = () => $("csvFile").classList.toggle("hidden", !$("srcCsv").checked)));
  $("csvFile").onchange = async () => {
    try { state.csv = parseCsv(await $("csvFile").files[0].text()); $("csvStatus").textContent = "Loaded 98 readings (left + right)."; }
    catch (e) { state.csv = null; $("csvStatus").textContent = e.message; }
  };
  drawBreast();
}
init();
