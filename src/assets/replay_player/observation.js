/* Visor: what the observed being sees, senses and decides, synced to the replay clock.
   Data: window.REPLAY_OBSERVATION (src/replay/player_observation.rs). Shows only the last
   recorded snapshot at or before the playback tick; nothing is interpolated. */
(function (root) {
  "use strict";
  const O = root.REPLAY_OBSERVATION, C = root.ObservationCodec, R = root.__UNIVERSE_REPLAY__, T = root.VISOR_TEXT;
  if (!O || !C || !R || !T) return;
  const M = root.UniverseReplayModel;
  const bytes = C.base64ToBytes(O.blob);
  const rows = O.rows, ROWS = O.retina.rows, COLS = O.retina.cols;
  const meta = O.meta || {};
  const hz = R.data.meta.tick_rate || 64;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const $ = (id) => document.getElementById(id);
  const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d).replace(".", ",") : "—");
  const MATERIAL = Object.fromEntries([[70, 170, 105], [150, 172, 196], [245, 112, 92], [236, 196, 70], [190, 130, 235]].map((rgb, k) => [k, [T.material[k], rgb]]));
  const FAR_M = 80;
  const view = { sample: -1, retina: null, wave: null, hover: null, lastTick: null, lastSel: null, lastCam: "" };

  // ── geometry of a retina ray (retina.wgsl: row 0 is the tangent-warped fovea) ──
  const fovHalf = Number.isFinite(meta.fov_degrees) ? meta.fov_degrees * Math.PI / 360 : null;
  const pitches = Array.isArray(meta.retina_pitch_radians) ? meta.retina_pitch_radians : null;
  const TAN_K = 1.25;
  function rayYaw(row, col, gaze) {
    if (fovHalf === null) return null;
    const n = col / (COLS - 1) * 2 - 1;
    return row === 0 ? Math.tan(n * TAN_K) / Math.tan(TAN_K) * fovHalf + (gaze || 0) : n * fovHalf;
  }
  /** Sensor column shown at display column `col` of `row`: row 0 is redrawn by angle
      (nearest recorded ray); other rows are already evenly spaced in angle. */
  function sourceCol(row, col, gaze) {
    if (row !== 0 || fovHalf === null) return col;
    const yaw = (col / (COLS - 1) * 2 - 1) * fovHalf - (gaze || 0);
    const u = yaw / fovHalf * Math.tan(TAN_K);
    const n = Math.atan(u) / TAN_K;
    if (n < -1 || n > 1) return null;
    return Math.round((n + 1) / 2 * (COLS - 1));
  }

  // ── snapshot ──
  function currentTick() { return R.data.ticks[R.state.index] ?? 0; }
  function selectedId() { const b = R.data.beings[R.state.selected]; return b ? M.beingId(b, R.state.selected) : null; }
  function observedIndex() { return R.data.beings.findIndex((b, i) => String(M.beingId(b, i)) === String(O.being)); }
  function loadSample(k) {
    if (k === view.sample) return;
    view.sample = k;
    if (k < 0) { view.retina = view.wave = null; return; }
    view.retina = C.decodeRetina(bytes, O.retina.offsets[k], O.retina.offsets[k + 1]);
    view.wave = C.waveValues(bytes, O.wave, k);
  }
  function pixel(row, col) {
    const i = row * COLS + col;
    return { material: view.retina.material[i], metres: view.retina.distanceMm[i] / 1000 };
  }
  function pixelText(row, col) {
    const p = pixel(row, col), name = (MATERIAL[p.material] || [T.materialUnknown(p.material)])[0];
    const yaw = rayYaw(row, col, rows[view.sample].pose.g);
    return T.pixel(row, col, name, fmt(p.metres, 3), yaw === null ? null : fmt(yaw * 180 / Math.PI, 1));
  }

  // ── channel decoding ──
  function channelText(i, code) {
    const ch = O.channels[i];
    let real = "";
    if (ch.unit || ch.scale !== 1 || ch.offset !== 0) {
      const v = code * ch.scale + ch.offset;
      if (i >= 16 && i <= 19 && code === 0) real = T.nothingWithin60;
      else if (i === 73) real = code === -128 ? T.yes : T.no;
      else real = `${fmt(v, Math.abs(v) < 10 && !ch.unit ? 2 : 1)}${ch.unit ? " " + ch.unit : ""}`;
    } else if (i === 89) real = code === 127 ? T.yes : T.no;
    return { name: ch.name, code, real, hint: ch.hint };
  }

  // ── DOM ──
  document.body.classList.add("obs-on");
  if (!root.DRIVING_DATA) document.body.classList.add("obs-nodock");
  const panel = el("section", "obs-panel"); panel.id = "obs-panel"; panel.setAttribute("aria-label", T.panelLabel);
  const head = el("header", "obs-head");
  const title = el("div"); title.append(el("h2", null, T.title(O.being)), el("span", "obs-stamp", "")); title.lastChild.id = "obs-stamp";
  const legendButton = el("button", "obs-button", T.legendButton); legendButton.type = "button";
  head.append(title, legendButton);
  const legend = el("div", "obs-legend"); legend.id = "obs-legend";
  const legendRows = rows.some((r) => r.trace?.actuator) ? T.legend.map(([k, t]) => (k === "Comandos" ? [k, T.honestLegend] : [k, t])) : T.legend;
  for (const [k, t] of legendRows) { const p = el("p"); p.append(el("strong", null, k + ": "), document.createTextNode(t)); legend.append(p); }
  legend.append(el("p", "obs-note", T.cadence(O.being, meta.sample_every || "?", fmt((meta.sample_every || 0) / hz * 1000, 0))));
  legendButton.addEventListener("click", () => legend.classList.toggle("open"));

  // vision card
  const vision = el("section", "obs-card obs-vision");
  vision.append(el("h3", null, T.visionTitle));
  vision.append(el("p", "obs-sub", T.visionSub));
  const retinaCanvas = el("canvas", "obs-retina"); retinaCanvas.id = "obs-retina"; retinaCanvas.width = COLS; retinaCanvas.height = ROWS;
  const axis = el("div", "obs-axis"); axis.append(...T.axis.map((t) => el("span", null, t)));
  const matLegend = el("div", "obs-matlegend");
  for (const k of [1, 0, 2, 3, 4]) { const s = el("span"); const sw = el("i"); sw.style.background = `rgb(${MATERIAL[k][1].join(",")})`; s.append(sw, document.createTextNode(MATERIAL[k][0])); matLegend.append(s); }
  const distLegend = el("canvas", "obs-distlegend"); distLegend.width = 400; distLegend.height = 28;
  const retinaHover = el("p", "obs-hover", T.retinaHoverIdle); retinaHover.id = "obs-retina-hover";
  const probes = el("div", "obs-probes"); probes.id = "obs-probes";
  vision.append(retinaCanvas, axis, matLegend, distLegend, retinaHover, probes);
  vision.append(el("p", "obs-note", T.fovea));

  // sensors card
  const sensors = el("section", "obs-card obs-sensors");
  sensors.append(el("h3", null, T.sensorsTitle));
  const sensorGrid = el("div", "obs-sensor-grid"); sensorGrid.id = "obs-sensors";
  const cellsByChannel = new Array(O.channels.length);
  for (const [key, label] of O.families) {
    const members = O.channels.filter((c) => c.family === key);
    if (!members.length) continue;
    const row = el("div", "obs-family");
    row.append(el("span", "obs-family-label", `${label} (${members.length})`));
    const cells = el("div", "obs-cells");
    for (const c of members) { const cell = el("i"); cell.dataset.ch = c.i; cells.append(cell); cellsByChannel[c.i] = cell; }
    row.append(cells); sensorGrid.append(row);
  }
  const sensorHover = el("p", "obs-hover", T.sensorsHoverIdle); sensorHover.id = "obs-sensor-hover";
  const keyReadout = el("div", "obs-keys"); keyReadout.id = "obs-keys";
  sensors.append(keyReadout, sensorGrid, sensorHover);
  sensors.append(el("p", "obs-note", T.sensorsNote));

  // brain card
  const brain = el("section", "obs-card obs-brain");
  brain.append(el("h3", null, T.brainTitle));
  const brainKind = el("p", "obs-sub"); brainKind.id = "obs-brain-kind";
  const brainRows = el("div", "obs-brain-rows"); brainRows.id = "obs-brain-rows";
  const brainHover = el("p", "obs-hover", T.brainHoverIdle); brainHover.id = "obs-brain-hover";
  const motor = el("div", "obs-motor"); motor.id = "obs-motor";
  // the network drawn as a network (brain_net.js); the per-stage strips stay available below it
  const net = root.VisorBrainNet ? root.VisorBrainNet.init({ O, bytes, channelText: (i, code) => channelText(i, code), stampText: () => $("obs-stamp")?.textContent || "" }) : null;
  const stripsBox = el("details", "obs-strips"); stripsBox.append(el("summary", null, T.stripsSummary), brainRows, brainHover);
  brain.append(brainKind);
  if (net) brain.append(net.mini);
  brain.append(stripsBox, el("h3", "obs-h3b", T.motorTitle), motor);
  const check = el("pre", "obs-check"); check.id = "obs-check"; check.hidden = true;
  panel.append(head, legend, vision, sensors, brain, check);
  const workspace = document.querySelector(".workspace");
  workspace.insertBefore(panel, $("inspector"));

  // overlay on the track + time strip
  const stage = $("scene-stage");
  const overlay = el("canvas", "obs-overlay"); overlay.id = "obs-overlay";
  $("scene").after(overlay);
  const strip = el("div", "obs-strip"); strip.id = "obs-strip";
  const stripCanvas = el("canvas"); const stripLegend = el("div", "obs-strip-legend");
  for (const [cls, key] of [["s", "speed"], ["f", "front"], ["b", "brake"], ["c", "contact"]]) stripLegend.append(el("span", cls, T.stripLegend[key]));
  const stripHover = el("span", "h"); stripHover.id = "obs-strip-hover"; stripLegend.append(stripHover);
  strip.append(stripLegend, stripCanvas); stage.append(strip);

  // ── brain stage layout ──
  const STAGE_LABEL = T.stage;
  const stageByName = Object.fromEntries(O.stages.map((s) => [s.name, s]));
  const brainStrips = [];
  function addStrip(label, count, kind, getter, note) {
    const row = el("div", "obs-brain-row" + (kind === "missing" ? " missing" : ""));
    row.append(el("span", "obs-brain-label", `${label}${count ? ` · ${count}` : ""}`));
    if (kind === "missing") { row.append(el("span", "obs-missing", note)); brainRows.append(row); return; }
    const canvas = el("canvas", "obs-brain-strip"); canvas.width = Math.max(1, count); canvas.height = 1;
    row.append(canvas); brainRows.append(row);
    const s = { label, count, getter, canvas, values: null, scaleNote: "" };
    canvas.addEventListener("pointermove", (e) => {
      if (!s.values) return;
      const r = canvas.getBoundingClientRect(), i = Math.max(0, Math.min(count - 1, Math.floor((e.clientX - r.left) / r.width * count)));
      brainHover.textContent = T.brainHover(label, i, !s.exact, fmt(s.values[i], 3), s.scaleNote);
    });
    brainStrips.push(s);
  }
  addStrip(T.stage.wave, 192, "wave", () => ({ values: Array.from(view.wave || [], (v) => v / 127), exact: false, note: T.waveNote }));
  const kind = O.brain?.kind;
  const nativeStages = ["cfc_state", "l1_matmul", "l1_effective", "l1_to_l2", "l2_matmul", "l2_effective", "l2_adapted", "bypass_adapted"];
  if (kind === "modular") {
    const layers = O.brain.layers || [];
    const chain = layers.map((l) => l.kind === "liquid" ? T.modularLiquid(l.width, fmt(l.tau_lo, 0), fmt(l.tau_hi, 0)) : T.modularStatic(l.width)).join(" → ") || T.modularDirect;
    brainKind.textContent = T.modularKind(O.brain.inputs, chain, O.brain.genome);
    let stateOff = 0;
    const recorded = (O.brain.net_samples?.state_samples || 0) > 0;
    for (const l of layers) {
      const off = stateOff, label = l.kind === "liquid" ? T.layerLiquid(fmt(l.tau_lo, 0), fmt(l.tau_hi, 0)) : T.layerStatic;
      if (recorded && net) addStrip(label, l.width, "stage", () => { const s = net.state.s; return s && s.hasState ? { values: Array.from(s.z.slice(s.K + off, s.K + off + l.width)), exact: true, note: "" } : null; });
      else addStrip(label, l.width, "missing", null, T.layerMissing);
      stateOff += l.width;
    }
    const quiet = nativeStages.filter((n) => stageByName[n] && !stageByName[n].nonzero).length;
    if (quiet) brainKind.textContent += T.modularQuiet(quiet);
  } else {
    brainKind.textContent = kind === "native" ? T.nativeKind(O.brain.genome) : T.unknownKind(O.brain?.why);
    for (const n of nativeStages) {
      const s = stageByName[n];
      if (!s) continue;
      if (!s.recorded) addStrip(STAGE_LABEL[n], s.len, "missing", null, T.notRecorded);
      else if (!s.nonzero) addStrip(STAGE_LABEL[n], s.len, "missing", null, T.alwaysZero);
      else addStrip(STAGE_LABEL[n], s.len, "stage", () => stageGetter(s));
    }
  }
  const finalStage = stageByName.final_intent;
  if (finalStage?.nonzero) {
    if (kind === "modular") addStrip(T.stage.final3, 3, "stage", () => { const v = stageGetter(finalStage); return v && { ...v, values: Array.from(v.values).slice(0, 3) }; });
    else addStrip(STAGE_LABEL.final_intent, finalStage.len, "stage", () => stageGetter(finalStage));
  }
  function stageGetter(s) {
    const v = C.stageValues(bytes, s, view.sample);
    return v && { values: Array.from(v.values), exact: false, note: T.scaleNote(fmt(v.scale, 3)), scale: v.scale };
  }

  // ── motor chain ──
  const MOTOR = [[T.motorNames[0], 0, false], [T.motorNames[1], 1, true], [T.motorNames[2], 2, false]];
  // Honest car (carro C2/C3, visor-junto): the recording carries the actuator stage. Its
  // chain has no output cap (linear head), no steering smoothing (alpha 1) and a rate-limited
  // actuator between the command and the wheels, so the columns are named for that chain.
  const honest = rows.some((r) => r.trace?.actuator);
  const hc = R.data.meta.honest_car || null;
  const rateText = (() => {
    if (!honest) return null;
    if (hc) return T.honestRates(fmt(hc.throttle_rate_per_s, 2), fmt(hc.steer_rate_per_s, 2), fmt(hc.brake_rate_per_s, 2), true);
    const top = [0, 0, 0];
    for (const r of rows) { const a = r.trace?.actuator; if (a) for (let k = 0; k < 3; k++) top[k] = Math.max(top[k], Math.abs(a.applied[k] - a.previous[k]) * hz); }
    return T.honestRates(fmt(top[0], 2), fmt(top[1], 2), fmt(top[2], 2), false);
  })();
  const headName = rows.find((r) => r.trace)?.trace.motor_head;
  const slowOff = hc ? hc.slow_brain_ablated : honest && rows.every((r) => !r.trace || (r.trace.slow_output || []).every((v) => v === 0));
  const STEPS = honest
    ? ["raw_intent", "after_head", "after_modulation", "target", "applied"].map((key, i) => [T.honestSteps(headName, slowOff)[i], key])
    : ["raw_intent", "after_head", "after_modulation", "smooth", "applied"].map((key, i) => [T.steps[i], key]);
  const OVERRIDE = T.override, BRAKE = T.brake;
  function motorValue(row, step, k) {
    const t = row.trace;
    if (step === "target") return t?.actuator?.target?.[k];
    if (step === "applied") return row.body.applied?.[k];
    if (!t) return step === "raw_intent" ? row.body.raw?.[k] : undefined;
    if (step === "smooth") return k === 1 ? t.steering_filtered : undefined;
    return t[step]?.[k];
  }
  function bar(value, signed) {
    const track = el("div", "obs-bar" + (signed ? " signed" : ""));
    if (Number.isFinite(value)) {
      const fill = el("i"), v = Math.max(-1, Math.min(1, value));
      if (signed) { fill.style.left = `${v < 0 ? 50 + v * 50 : 50}%`; fill.style.width = `${Math.abs(v) * 50}%`; }
      else { fill.style.left = "0"; fill.style.width = `${Math.max(0, v) * 100}%`; if (value < 0) track.classList.add("negative"); }
      track.append(fill);
    }
    return track;
  }
  function drawMotor(row) {
    motor.replaceChildren();
    const header = el("div", "obs-motor-row obs-motor-head"); header.append(el("span"));
    for (const [label] of STEPS) header.append(el("span", null, label));
    motor.append(header);
    for (const [name, k, signed] of MOTOR) {
      const r = el("div", "obs-motor-row"); r.append(el("strong", null, name));
      for (const [, step] of STEPS) {
        const v = motorValue(row, step, k), cell = el("div", "obs-motor-cell");
        cell.append(bar(v, signed), el("output", null, Number.isFinite(v) ? fmt(v, 3) : "—"));
        cell.dataset.step = step; cell.dataset.motor = name; r.append(cell);
      }
      motor.append(r);
    }
    const t = row.trace;
    const notes = el("p", "obs-note");
    notes.textContent = !t ? T.motorMissing
      : honest ? T.honestNote(OVERRIDE[t.override_cause] || t.override_cause, BRAKE[t.brake_suppression] || t.brake_suppression, rateText, t.actuator?.pedal_mode)
      : T.motorNote(OVERRIDE[t.override_cause] || t.override_cause, BRAKE[t.brake_suppression] || t.brake_suppression, t.motor_head);
    const ap = row.body.applied;
    if (honest && Array.isArray(ap) && ap[0] > 0 && ap[2] > 0) notes.textContent += T.bothPedals(fmt(ap[0], 2), fmt(ap[2], 2));
    if (t && Array.isArray(t.final_command) && t.final_command.some((v, i) => Math.abs(v - row.body.applied[i]) > 1e-6)) notes.textContent += T.motorFinal(t.final_command.map((v) => fmt(v, 3)).join(" / "));
    motor.append(notes);
  }

  // ── drawing ──
  function colour(material, metres) {
    const base = (MATERIAL[material] || [null, [200, 200, 200]])[1];
    const near = 1 - Math.min(1, Math.max(0, metres / FAR_M));
    const gain = 0.16 + 0.84 * near;
    return base.map((c) => Math.round(c * gain));
  }
  function drawRetina() {
    const ctx = retinaCanvas.getContext("2d");
    if (!view.retina) { ctx.fillStyle = "#11171f"; ctx.fillRect(0, 0, COLS, ROWS); return; }
    const img = ctx.createImageData(COLS, ROWS), gaze = rows[view.sample].pose.g;
    for (let row = 0; row < ROWS; row++) for (let col = 0; col < COLS; col++) {
      const src = sourceCol(row, col, gaze), o = (row * COLS + col) * 4;
      if (src === null) { img.data.set([17, 23, 31, 255], o); continue; }
      const p = pixel(row, src); img.data.set([...colour(p.material, p.metres), 255], o);
    }
    ctx.putImageData(img, 0, 0);
  }
  function drawDistLegend() {
    const ctx = distLegend.getContext("2d"), w = distLegend.width;
    ctx.clearRect(0, 0, w, 28);
    for (let x = 0; x < w; x++) { const g = colour(1, x / (w - 1) * FAR_M); ctx.fillStyle = `rgb(${g.join(",")})`; ctx.fillRect(x, 0, 1, 12); }
    ctx.fillStyle = "#dbe6f2"; ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "top";
    for (const m of [0, 20, 40, 60, 80]) {
      const label = T.distLabel(m), x = m / FAR_M * (w - 1);
      ctx.textAlign = m === 0 ? "left" : m === 80 ? "right" : "center"; ctx.fillText(label, x, 14);
    }
  }
  function drawSensors() {
    for (let i = 0; i < cellsByChannel.length; i++) {
      const cell = cellsByChannel[i]; if (!cell) continue;
      if (!view.wave) { cell.style.background = "#1a222c"; continue; }
      const v = view.wave[i] / 127, a = Math.min(1, Math.abs(v));
      cell.style.background = v >= 0 ? `rgba(255,170,70,${0.08 + 0.92 * a})` : `rgba(90,160,255,${0.08 + 0.92 * a})`;
    }
  }
  function heat(canvas, values, scale) {
    const ctx = canvas.getContext("2d"), n = canvas.width, img = ctx.createImageData(n, 1);
    for (let i = 0; i < n; i++) {
      const v = values ? values[i] / (scale || 1) : NaN, a = Math.min(1, Math.abs(v)), o = i * 4;
      if (!Number.isFinite(v)) img.data.set([26, 34, 44, 255], o);
      else if (v >= 0) img.data.set([Math.round(20 + 235 * a), Math.round(26 + 144 * a), Math.round(34 + 36 * a), 255], o);
      else img.data.set([Math.round(20 + 70 * a), Math.round(26 + 134 * a), Math.round(34 + 221 * a), 255], o);
    }
    ctx.putImageData(img, 0, 0);
  }
  function drawBrain() {
    for (const s of brainStrips) {
      const got = view.sample >= 0 ? s.getter() : null;
      s.values = got?.values || null; s.exact = !!got?.exact; s.scaleNote = got?.note || "";
      heat(s.canvas, s.values, got?.scale ? got.scale : 1);
    }
  }
  function frameNow(index, tick) { const b = R.data.beings[index]; return b ? M.frameAtOrBefore(b, tick) : null; }
  function updateProbes(tick) {
    const idx = observedIndex(), f = idx >= 0 ? frameNow(idx, tick) : null;
    probes.replaceChildren();
    const w = view.wave, ch82 = w ? channelText(82, w[82]).real : "—";
    for (const [label, value] of [[T.probes[0], f?.cf], [T.probes[1], f?.cr], [T.probes[2], f?.cl]]) {
      const d = el("div"); d.append(el("span", null, label), el("strong", null, Number.isFinite(value) ? `${fmt(value, 1)} m` : "—")); probes.append(d);
    }
    const d = el("div"); d.append(el("span", null, T.probes[3]), el("strong", null, ch82)); probes.append(d);
    return f;
  }
  function updateKeys() {
    keyReadout.replaceChildren();
    if (!view.wave) return;
    for (const i of [65, 69, 82, 78, 105, 20]) {
      const t = channelText(i, view.wave[i]), d = el("div");
      d.append(el("span", null, t.name), el("strong", null, t.real || String(t.code))); keyReadout.append(d);
    }
  }

  function drawOverlay() {
    const size = $("scene").getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(size.width * ratio)), h = Math.max(1, Math.round(size.height * ratio));
    if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
    const ctx = overlay.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, size.width, size.height);
    const cam = R.state.camera; if (!cam || view.sample < 0 || !view.retina || String(selectedId()) !== String(O.being)) return;
    const row0 = rows[view.sample], pose = row0.pose;
    if (!pose?.p || !pose.f || !pose.r || !pitches) return;
    const origin = M.project(cam, pose.p[0], pose.p[2]);
    const hit = (row, col) => {
      const yaw = rayYaw(row, col, pose.g), p = pixel(row, col), horiz = p.metres * Math.cos(pitches[row]);
      const dx = (pose.f[0] * Math.cos(yaw) + pose.r[0] * Math.sin(yaw)) * horiz, dz = (pose.f[1] * Math.cos(yaw) + pose.r[1] * Math.sin(yaw)) * horiz;
      return { ...M.project(cam, pose.p[0] + dx, pose.p[2] + dz), material: p.material };
    };
    ctx.save();
    ctx.lineWidth = 0.8; ctx.strokeStyle = "rgba(220,235,255,0.16)";
    for (let col = 0; col < COLS; col += 3) { const e = hit(0, col); ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(e.x, e.y); ctx.stroke(); }
    for (let row = 0; row < ROWS; row++) for (let col = 0; col < COLS; col += 2) {
      const e = hit(row, col), c = (MATERIAL[e.material] || [null, [200, 200, 200]])[1];
      ctx.fillStyle = `rgba(${c.join(",")},0.9)`; ctx.fillRect(e.x - 1.2, e.y - 1.2, 2.4, 2.4);
    }
    if (view.hover && view.hover.sample === view.sample) {
      const e = hit(view.hover.row, view.hover.col);
      ctx.strokeStyle = "#fff3c4"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(e.x, e.y); ctx.stroke();
      ctx.beginPath(); ctx.arc(e.x, e.y, 7, 0, Math.PI * 2); ctx.stroke();
    }
    // wall-probe labels at the probe tips (probes themselves are drawn by the player)
    const idx = observedIndex(), f = idx >= 0 ? frameNow(idx, currentTick()) : null;
    ctx.font = "600 13px system-ui, sans-serif"; ctx.textBaseline = "middle";
    for (const s of M.sensorSegments(f)) {
      const end = M.project(cam, s.x, s.y), name = T.probeTag[s.name] || s.name;
      const text = `${name} ${fmt(s.distance, 1)} m`, tw = ctx.measureText(text).width;
      ctx.fillStyle = "rgba(8,12,18,0.82)"; ctx.fillRect(end.x + 6, end.y - 10, tw + 10, 20);
      ctx.fillStyle = s.name === "front" ? "#ffd28a" : "#a9d4ff"; ctx.fillText(text, end.x + 11, end.y);
    }
    ctx.restore();
  }

  // ── time strip ──
  const series = (() => {
    const idx = observedIndex(), frames = idx >= 0 ? R.data.beings[idx].frames : [];
    return frames.filter((f) => Number.isFinite(f.t));
  })();
  const span = { first: R.data.ticks[0] || 0, last: R.data.ticks.at(-1) || 1 };
  function stripX(tick, w) { return (tick - span.first) / Math.max(1, span.last - span.first) * w; }
  function drawStrip() {
    const rect = stripCanvas.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width)), h = Math.max(1, Math.round(rect.height));
    if (stripCanvas.width !== w * ratio || stripCanvas.height !== h * ratio) { stripCanvas.width = w * ratio; stripCanvas.height = h * ratio; }
    const ctx = stripCanvas.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = "#0b1118"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(255,80,70,0.35)";
    for (const [first, last] of O.contacts) ctx.fillRect(stripX(first, w), 0, Math.max(2, stripX(last + 1, w) - stripX(first, w)), h);
    ctx.fillStyle = "#ff5a4a";
    for (const r of rows) if (r.body.contact) ctx.fillRect(stripX(r.tick, w) - 1, h - 6, 3, 6);
    const maxSpeed = Math.max(1, ...series.map((f) => f.spd || 0));
    const line = (key, scale, color, fill) => {
      ctx.beginPath(); let started = false;
      for (const f of series) { const v = f[key]; if (!Number.isFinite(v)) continue; const x = stripX(f.t, w), y = h - 3 - Math.min(1, v / scale) * (h - 8); if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y); }
      if (fill && started) { ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath(); ctx.fillStyle = color; ctx.fill(); }
      else { ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke(); }
    };
    line("brk", 1, "rgba(190,140,255,0.45)", true);
    line("cf", 50, "#ffd28a", false);
    line("spd", maxSpeed, "#8fd0ff", false);
    const x = stripX(currentTick(), w); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    strip.dataset.maxSpeed = maxSpeed;
  }
  function tickAtStrip(e) { const r = stripCanvas.getBoundingClientRect(); return span.first + (e.clientX - r.left) / r.width * (span.last - span.first); }
  function jumpTo(tick) {
    if (R.state.playing) $("play").click();
    let lo = 0, hi = R.data.ticks.length - 1, found = 0;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (R.data.ticks[mid] <= tick) { found = mid; lo = mid + 1; } else hi = mid - 1; }
    R.state.index = found;
    const idx = observedIndex(); if (idx >= 0 && idx !== R.state.selected) R.selectBeing(idx); else R.render();
    refresh(true);
  }
  stripCanvas.addEventListener("click", (e) => jumpTo(tickAtStrip(e)));
  stripCanvas.addEventListener("pointermove", (e) => {
    const t = Math.round(tickAtStrip(e)), idx = observedIndex(), f = idx >= 0 ? frameNow(idx, t) : null;
    stripHover.textContent = f ? T.stripHover(t, fmt(f.spd * 3.6, 0), fmt(f.cf, 1), fmt(f.brk, 2)) : "";
  });

  // ── hover ──
  retinaCanvas.addEventListener("pointermove", (e) => {
    if (!view.retina) return;
    const r = retinaCanvas.getBoundingClientRect();
    const col = Math.max(0, Math.min(COLS - 1, Math.floor((e.clientX - r.left) / r.width * COLS)));
    const row = Math.max(0, Math.min(ROWS - 1, Math.floor((e.clientY - r.top) / r.height * ROWS)));
    const src = sourceCol(row, col, rows[view.sample].pose.g);
    if (src === null) { retinaHover.textContent = T.retinaOutside; view.hover = null; return; }
    view.hover = { row, col: src, sample: view.sample };
    retinaHover.textContent = pixelText(row, src); drawOverlay();
  });
  retinaCanvas.addEventListener("pointerleave", () => { view.hover = null; drawOverlay(); });
  sensorGrid.addEventListener("pointermove", (e) => {
    const i = e.target?.dataset?.ch; if (i == null || !view.wave) return;
    const t = channelText(Number(i), view.wave[Number(i)]);
    sensorHover.textContent = T.sensorHover(i, t);
  });

  // ── main loop ──
  function refresh(force) {
    const tick = currentTick(), sel = R.state.selected, cam = R.state.camera ? `${R.state.camera.x}|${R.state.camera.y}|${R.state.camera.scale}` : "";
    const changedTick = force || tick !== view.lastTick || sel !== view.lastSel;
    if (changedTick) {
      const k = C.latestIndex(rows, tick);
      const prev = view.sample; loadSample(k);
      const observed = String(selectedId()) === String(O.being);
      const stamp = $("obs-stamp");
      if (k < 0) stamp.textContent = T.stampNone(tick, rows[0]?.tick);
      else { const age = tick - rows[k].tick; stamp.textContent = T.stamp(rows[k].tick, age, fmt(age / hz * 1000, 0), !observed, O.being); }
      if (prev !== k || force) { if (net) net.update(k, view.wave, tick, k >= 0 ? rows[k].tick : null); if (R.study?.brain && root.REPLAY_NATIVE_BRAIN) R.study.updateBrain(); drawRetina(); drawSensors(); drawBrain(); updateKeys(); if (k >= 0) drawMotor(rows[k]); else motor.replaceChildren(); }
      else if (net) net.update(k, view.wave, tick, k >= 0 ? rows[k].tick : null);
      updateProbes(tick); drawStrip(); writeCheck(tick);
      view.lastTick = tick; view.lastSel = sel;
    }
    if (changedTick || cam !== view.lastCam) { drawOverlay(); view.lastCam = cam; }
    if (net) net.tick();
  }
  const CHECK_PIXELS = [[0, 0], [0, 63], [5, 125], [7, 31], [13, 100]];
  function writeCheck(tick) {
    if (view.sample < 0) { check.textContent = JSON.stringify({ tick, sample: null }); return; }
    const r = rows[view.sample], probeTexts = Array.from(probes.querySelectorAll("strong"), (s) => s.textContent);
    const steer = Array.from(motor.querySelectorAll(`.obs-motor-cell[data-motor="${T.motorNames[1]}"] output`), (o) => o.textContent);
    check.textContent = JSON.stringify({ tick, sample_tick: r.tick, front_probe: probeTexts[0], front_channel82: probeTexts[3],
      steer_steps: steer, pixels: CHECK_PIXELS.map(([row, col]) => pixelText(row, col)), wave65: channelText(65, view.wave[65]) });
  }
  window.addEventListener("resize", () => refresh(true));
  (function loop() { try { refresh(false); } catch (error) { console.error(error); } requestAnimationFrame(loop); })();
  drawDistLegend();
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has("t")) {
    const t = Number(hash.get("t"));
    if (Number.isFinite(t)) {
      // Let the player finish its first layout before pausing on the requested tick.
      setTimeout(() => jumpTo(t), 0);
    }
  }
  if (hash.has("legend")) legend.classList.add("open");
  if (net && hash.has("sel")) { const m = /^(o|s|h)(\d+)$/.exec(hash.get("sel") || ""); if (m) net.state.sel = { layer: m[1], i: Number(m[2]) }; }
  if (net && hash.has("level")) net.setLevel(Number(hash.get("level")));
  if (net && hash.get("view") === "cerebro") setTimeout(() => net.openView(), 0);
  if (hash.get("view") === "brain") setTimeout(() => R.study?.setView("brain"), 0);
  const focus = { vision, sensors, brain }[hash.get("focus")];
  if (focus) setTimeout(() => focus.scrollIntoView({ block: "start" }), 0);
  /** The current sample in the shape the 3D view (native_brain.js) reads, built from the
      packed observation; stage arrays other than l1_to_l2 are the 8-bit quantised copies. */
  function brainSample() {
    const k = view.sample; if (k < 0 || !view.wave) return null;
    const r = rows[k], ns = net?.state.s;
    const stage = (name) => { const st = stageByName[name]; const v = st ? C.stageValues(bytes, st, k) : null; return v ? Array.from(v.values) : undefined; };
    const sample = { being: O.being, tick: r.tick, genome_file: O.brain?.genome, wave: Array.from(view.wave),
      body: { motor_trace: r.trace, raw_motor: r.body.raw, applied_motor: r.body.applied } };
    if (ns?.kind === "native") {
      sample.fast_state = stage("cfc_state") || null;
      sample.stages = { l1_to_l2: Array.from(ns.a), l1_effective: stage("l1_effective"), l2_adapted: stage("l2_adapted"), final_intent: ns.fin };
    } else if (ns?.kind === "modular") {
      sample.final = ns.fin; sample.modular_state = ns.hasState ? Array.from(ns.z.slice(ns.K)) : null;
    }
    return sample;
  }
  root.__VISOR__ = { refresh, jumpTo, pixelText, channelText, brainSample, net };
})(window);
