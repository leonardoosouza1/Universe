/* visor-junto follow-up: the reverse request, the brain's 4th command under
   --manual-reverse (race_action.wgsl: engage above 0.5 below 2 m/s, release below 0.3
   below 2 m/s, 0.3 s through neutral). Only injected on pages of runs with it. Adds a
   4th row to the command chain, a "Pedido de ré" section to the side panel (value, rule,
   state in words, the reason when nothing happens, gear, rpm and the automatic gearbox)
   and names negative pedal values ("pé fora"). The drawn network gets its 4th node from
   the patched brain_net copies (player_reverse.rs). Values come from observation.jsonl:
   `body.manual_reverse` (exact) or the 8-bit final_intent stage of older recordings. */
(function (root) {
  "use strict";
  const O = root.REPLAY_OBSERVATION, R = root.__UNIVERSE_REPLAY__, C = root.ObservationCodec, TT = root.VISOR_TEXT;
  if (!O || !O.reverse || !R || !C || !TT || !TT.rev) return;
  const T = TT.rev, RV = O.reverse, M = root.UniverseReplayModel;
  const recordedRule = !!RV.rule;
  const rule = RV.rule || { engage_above: 0.5, release_below: 0.3, speed_below_mps: 2, shift_time_s: 0.3,
    gearbox: { mode: "auto", ceiling_code: 3, up_above_rpm_fraction: 0.85, down_below_rpm_fraction: 0.3 } };
  const gb = rule.gearbox || {};
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d).replace(".", ",").replace(/^-/, "−") : "—");
  const kmh = (mps) => fmt(mps * 3.6, 1);
  const tick = () => R.data.ticks[R.state.index] ?? 0;

  /** Words for sample k: {value, approx, state, reason, gear, rpm}. */
  function describe(k) {
    const row = O.rows[k], rv = RV.rows[k] || [];
    const cmd = Number.isFinite(rv[0]) ? rv[0] : NaN, approx = rv[4] === false;
    const timer = Number.isFinite(rv[1]) ? rv[1] : 0, target = rv[2], gear = row.body.gear, speed = row.body.speed;
    const slow = speed < rule.speed_below_mps, v = fmt(cmd);
    let state, reason;
    if (gear === 1 && timer > 0) { state = T.state.neutral(fmt(timer, 2)); reason = T.shifting(target, fmt(timer, 2)); }
    else if (gear === 0) { state = T.state.reverse; reason = cmd < rule.release_below && !slow ? T.releaseBlocked(v, kmh(speed)) : T.holding(v); }
    else if (gear === 1) { state = T.state.neutral(fmt(rule.shift_time_s, 1)); reason = ""; }
    else {
      state = T.state.forward;
      reason = !Number.isFinite(cmd) ? "" : cmd > rule.engage_above && !slow ? T.askedNotEngaged(v, kmh(speed)) : cmd <= rule.engage_above ? T.notAsked(v) : "";
    }
    if (row.body.alive === false) reason = T.dead + (reason || "");
    return { value: T.value(v, approx), approx, state, reason, gear: T.gear(gear), rpm: Number.isFinite(rv[3]) ? T.rpm(fmt(rv[3] * 100, 0)) : "" };
  }
  const ruleText = () => `${T.rule(fmt(rule.engage_above, 1), fmt(rule.speed_below_mps * 3.6, 1), fmt(rule.release_below, 1), fmt(rule.shift_time_s, 1))} ${T.ruleSource(recordedRule)}`;
  const gearboxText = () => T.gearbox(gb.mode, fmt((gb.up_above_rpm_fraction ?? 0.85) * 100, 0), fmt((gb.down_below_rpm_fraction ?? 0.3) * 100, 0), gb.ceiling_code ?? 3, recordedRule);
  function pedalWords(raw) {
    if (!Array.isArray(raw)) return "";
    const out = [];
    if (raw[0] < 0) out.push(T.pedalWords(TT.motorNames[0], fmt(raw[0]), T.thrOff));
    if (raw[2] < 0) out.push(T.pedalWords(TT.motorNames[2], fmt(raw[2]), T.brkOff));
    return out.join(" · ");
  }

  // ── 4th row of the command chain (#obs-motor is rebuilt by observation.js) ──
  const motor = document.getElementById("obs-motor");
  let lastK = -2;
  function chainBlock(k) {
    if (!motor) return;
    motor.querySelector(".rev-chain")?.remove();
    if (k < 0) return;
    const d = describe(k), box = el("div", "rev-chain");
    const r = el("div", "obs-motor-row rev-row"); r.append(el("strong", null, TT.reverseName));
    const cols = motor.querySelector(".obs-motor-head")?.children.length - 1 || 5;
    for (let c = 0; c < cols; c++) {
      const cell = el("div", "obs-motor-cell");
      cell.append(el("output", null, c === 0 ? d.value : c === cols - 1 ? d.state : "—"));
      r.append(cell);
    }
    box.append(r);
    const raw = O.rows[k].body.raw, words = pedalWords(raw);
    if (words) box.append(el("p", "obs-note rev-words", `${words}. ${T.negativeNote}`));
    if (d.reason) box.append(el("p", "obs-note rev-reason", d.reason));
    box.append(el("p", "obs-note", ruleText()), el("p", "obs-note", `${T.stateLine(d.state, d.gear)} · ${d.rpm}`), el("p", "obs-note", gearboxText()));
    if (d.approx) box.append(el("p", "obs-note", T.approx));
    motor.append(box);
  }
  if (motor) new MutationObserver(() => { if (!motor.querySelector(".rev-chain")) chainBlock(C.latestIndex(O.rows, tick())); }).observe(motor, { childList: true });

  // ── side panel section ──
  const inspector = document.getElementById("inspector");
  const section = el("section", "tv-section rev-section"); section.id = "rev-panel";
  const title = el("h2", null, T.title), valueLine = el("p", "rev-big"), stateLine = el("p", "tv-line"), reasonLine = el("p", "tv-line rev-reason");
  const gearLine = el("p", "tv-line"), wordsLine = el("p", "tv-line"), ruleLine = el("p", "tv-line dim", ruleText()), gbLine = el("p", "tv-line dim", gearboxText());
  const who = el("p", "tv-line dim", "");
  section.append(title, valueLine, stateLine, reasonLine, gearLine, wordsLine, ruleLine, gbLine, who);
  function place() {
    if (!inspector) return;
    // right under the track section when the long-track view is on (it may be added later)
    const after = document.getElementById("tv-track") || inspector.querySelector(".inspector-head");
    if (after && after.nextElementSibling !== section) after.after(section);
    else if (!after && !section.isConnected) inspector.prepend(section);
  }
  function update() {
    place();
    const k = C.latestIndex(O.rows, tick());
    if (k === lastK) return; lastK = k;
    chainBlock(k);
    if (k < 0) { valueLine.textContent = "—"; return; }
    const d = describe(k);
    valueLine.textContent = `${TT.reverseName}: ${d.value}`;
    stateLine.textContent = T.stateLine(d.state, d.gear);
    reasonLine.textContent = d.reason; reasonLine.hidden = !d.reason;
    gearLine.textContent = d.rpm;
    const words = pedalWords(O.rows[k].body.raw); wordsLine.textContent = words ? `${words}. ${T.negativeNote}` : ""; wordsLine.hidden = !words;
    who.textContent = `carro ${O.being} · gravação do tick ${O.rows[k].tick}`;
  }
  // the honest-car panel (track view) lists asked values of every car: name negative pedals there too
  function annotateAsked() {
    for (const p of document.querySelectorAll("#tv-honest .tv-line")) {
      if (p.dataset.revDone === p.textContent) continue;
      const m = /^(acelerador|freio): pediu ([-−]\d+,\d+)/.exec(p.textContent);
      if (m) p.textContent += ` (${m[1]} ${m[2]} = ${m[1] === "acelerador" ? T.thrOff : T.brkOff})`;
      p.dataset.revDone = p.textContent;
    }
  }
  (function loop() { try { update(); annotateAsked(); } catch (e) { console.error(e); } requestAnimationFrame(loop); })();
  root.__REVERSE__ = { describe, rule };
})(window);
