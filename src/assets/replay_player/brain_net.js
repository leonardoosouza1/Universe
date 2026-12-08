/* Visor "Cérebro": the observed being's network drawn as a network — columns of
   neurons (sensors by family, hidden layer(s), the three motor outputs), lit by their
   activity at the sampled tick, with the strongest present contributions drawn as lines
   (thickness = |weight x activity|). Arithmetic: brain_net_model.js. Text: VISOR_TEXT.net.
   Mounted by observation.js: one large view (own tab) and one compact copy in the panel. */
(function (root) {
  "use strict";
  const NM = root.BrainNetModel, T = root.VISOR_TEXT;
  if (!NM || !T) return;
  const POS = [255, 170, 70], NEG = [90, 160, 255];
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d).replace(".", ",").replace(/^-/, "−") : "—");
  const signed = (v, d = 3) => (Number.isFinite(v) && v > 0 ? "+" : "") + fmt(v, d);
  const key = (n) => n.layer + n.i;

  function init(opts) {
    const { O, bytes, channelText, onOpen } = opts;
    const TX = T.net, model = NM.prepare(O.brain);
    const kind = O.brain?.kind;
    const channels = O.channels, families = O.families;
    const outNames = T.motorNames;
    const state = { k: -1, s: null, wave: null, tick: 0, sel: { layer: "o", i: 1 }, hover: null };
    const inputs = model?.kind === "modular" ? new Set(model.inputs) : null;
    const stateRecorded = model?.kind === "modular" ? (O.brain.net_samples?.state_samples || 0) > 0 : true;

    // ── large view (tab) ──
    const stage = el("section", "net-stage"); stage.id = "net-stage"; stage.setAttribute("aria-label", TX.stageLabel);
    const head = el("header", "net-head");
    const titleBox = el("div"); titleBox.append(el("h2", null, TX.title), el("p", "net-kind", ""));
    const stamp = el("span", "net-stamp", ""); titleBox.append(stamp);
    head.append(titleBox);
    const legend = el("div", "net-legend");
    for (const t of TX.legend) legend.append(el("p", null, t));
    const bigWrap = el("div", "net-canvas-wrap");
    const big = el("canvas", "net-canvas"); big.id = "net-canvas";
    const tip = el("div", "net-tip"); tip.hidden = true;
    bigWrap.append(big, tip);
    const info = el("div", "net-info"); info.id = "net-info";
    const check = el("pre", "obs-check"); check.id = "net-check"; check.hidden = true;
    stage.append(head, bigWrap, info, legend, check);
    const scenes = document.querySelector(".study-scenes");
    if (scenes) scenes.append(stage);
    // the tab button, next to "Track"
    const tabs = document.querySelector(".view-tabs");
    const tab = el("button", null, TX.tab); tab.type = "button"; tab.dataset.view = "cerebro"; tab.setAttribute("aria-pressed", "false");
    const trackTab = tabs?.querySelector('[data-view="track"]');
    if (trackTab) trackTab.after(tab); else tabs?.append(tab);
    function openView() {
      const ws = document.getElementById("study-workspace"); if (!ws) return;
      ws.dataset.view = "cerebro";
      document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === "cerebro")));
      requestAnimationFrame(() => draw(true));
    }
    tab.addEventListener("click", openView);
    const visible = () => document.getElementById("study-workspace")?.dataset.view === "cerebro";

    // ── compact copy (panel) ──
    const mini = el("div", "net-mini");
    const miniCanvas = el("canvas", "net-mini-canvas"); miniCanvas.id = "net-mini";
    const miniTip = el("div", "net-tip"); miniTip.hidden = true;
    const miniHint = el("p", "obs-note", TX.miniHint);
    const miniOpen = el("button", "obs-button", TX.openBig); miniOpen.type = "button";
    miniOpen.addEventListener("click", openView);
    const miniWrap = el("div", "net-mini-wrap"); miniWrap.append(miniCanvas, miniTip);
    const miniHead = el("div", "net-mini-head"); miniHead.append(el("span", "net-mini-title", TX.miniTitle), miniOpen);
    mini.append(miniHead, miniWrap, miniHint);

    // ── layout ──
    function layout(w, h, compact) {
      const nodes = new Map(), labels = [], titles = [];
      const top = compact ? 22 : 46, bottom = compact ? 6 : 14;
      const H = h - top - bottom;
      // sensors: one block per family, rows of up to 16 circles
      const sx0 = w * (compact ? 0.0 : 0.005), labelW = w * (compact ? 0.13 : 0.15), cx0 = sx0 + labelW, cw = w * (compact ? 0.30 : 0.27);
      const fam = families.map(([k, label]) => ({ k, label, members: channels.filter((c) => c.family === k) })).filter((f) => f.members.length);
      const rows = fam.reduce((a, f) => a + Math.ceil(f.members.length / 16), 0), gaps = fam.length - 1;
      const rowH = H / (rows + gaps * 0.45), dx = cw / 16, rS = Math.max(1.6, Math.min(dx, rowH) * 0.4);
      let y = top + rowH / 2;
      for (const f of fam) {
        labels.push({ x: sx0 + 2, y, text: f.label, w: labelW - 6, family: true });
        f.members.forEach((c, n) => {
          const r = Math.floor(n / 16), col = n % 16;
          nodes.set("s" + c.i, { x: cx0 + dx * (col + 0.5), y: y + r * rowH, r: rS, node: { layer: "s", i: c.i } });
        });
        y += Math.ceil(f.members.length / 16) * rowH + rowH * 0.45;
      }
      titles.push({ x: cx0 + cw / 2, text: TX.colSensors(channels.length) });
      if (model?.kind === "native" || (!model && kind !== "modular")) {
        // L1: 4 columns x 24 rows
        const x0 = w * 0.50, colW = w * 0.035, rH = H / 24, r = Math.max(2, Math.min(colW, rH) * 0.4);
        for (let j = 0; j < 96; j++) nodes.set("h" + j, { x: x0 + colW * (j % 4), y: top + rH * (Math.floor(j / 4) + 0.5), r, node: { layer: "h", i: j } });
        titles.push({ x: x0 + colW * 1.5, text: TX.colL1 });
        // L2 neurons 3..47 (not motor), 3 columns x 15 rows
        const x2 = w * 0.70, c2 = w * 0.022, r2H = H / 15, rr = Math.max(1.6, Math.min(c2, r2H) * 0.32);
        for (let q = 3; q < 48; q++) { const n = q - 3; nodes.set("l2" + q, { x: x2 + c2 * (n % 3), y: top + r2H * (Math.floor(n / 3) + 0.5), r: rr, node: { layer: "l2", i: q } }); }
        titles.push({ x: x2 + c2, text: compact ? TX.colL2short : TX.colL2 });
      } else {
        const widths = model ? model.layers.map((l) => l.width) : (O.brain?.layers || []).map((l) => l.width);
        let off = 0;
        widths.forEach((width, l) => {
          const x0 = w * (0.52 + 0.1 * l), per = Math.ceil(width / 24), cols = Math.max(1, per), rowsN = Math.ceil(width / cols);
          const rH = H / rowsN, colW = w * 0.035, r = Math.max(2.5, Math.min(rH * 0.36, compact ? 7 : 15));
          for (let m = 0; m < width; m++) nodes.set("h" + (off + m), { x: x0 + colW * (m % cols), y: top + rH * (Math.floor(m / cols) + 0.5), r, node: { layer: "h", i: off + m } });
          const ly = model?.layers[l] || O.brain.layers[l];
          titles.push({ x: x0 + colW * (cols - 1) / 2, text: ly.kind === "liquid" ? TX.colLiquid(width, fmt(ly.tau_lo, 0), fmt(ly.tau_hi, 0)) : TX.colStatic(width) });
          off += width;
        });
      }
      const ox = w * (compact ? 0.84 : 0.85), rO = compact ? 11 : 24;
      for (let q = 0; q < 3; q++) nodes.set("o" + q, { x: ox, y: top + H * (0.22 + 0.28 * q), r: rO, node: { layer: "o", i: q } });
      titles.push({ x: ox, text: TX.colOut });
      return { nodes, labels, titles, top, compact, w, h };
    }

    // ── activity of a node at this sample, in [-1, 1] (NaN = not recorded) ──
    function activity(n) {
      const s = state.s;
      if (!s && n.layer !== "s") return NaN;
      if (n.layer === "s") return state.wave ? state.wave[n.i] / 127 : NaN;
      if (n.layer === "o") return s.fin[n.i];
      if (s.kind === "native") return n.layer === "h" ? s.a[n.i] / 127 : s.l2out[n.i];
      return s.hasState ? s.z[s.K + n.i] : NaN;
    }
    function nodeName(n) {
      if (n.layer === "s") { const t = channelText(n.i, state.wave ? state.wave[n.i] : 0); return TX.sensorName(n.i, t.name === TX.channelWord(n.i) ? null : t.name, state.wave ? (t.real || String(t.code)) : "—"); }
      if (n.layer === "o") return TX.outName(outNames[n.i]);
      if (n.layer === "l2") return TX.l2Name(n.i);
      return model?.kind === "modular" || kind === "modular" ? TX.liquidName(n.i, model ? tauOf(n.i) : null) : TX.l1Name(n.i);
    }
    function tauOf(n) { for (const l of model.layers) if (n >= l.state_off && n < l.state_off + l.width) return l.tau.length ? fmt(l.tau[n - l.state_off], 2) : null; return null; }

    // ── edges for the current sample and selection ──
    function edges(compact) {
      const s = state.s, out = [];
      if (!s || !model || !s.valid) return out;
      const sel = state.sel;
      for (let q = 0; q < 3; q++) {
        const isSel = sel.layer === "o" && sel.i === q;
        const t = NM.outputTerms(model, s, q);
        const n = isSel ? (compact ? 10 : 18) : (compact ? 4 : 6);
        for (const term of NM.top(t.terms, n)) out.push({ from: key(term.node), to: "o" + q, value: term.value, group: "o", strong: isSel });
        if (t.residual) out.push({ from: "hblock", to: "o" + q, value: t.residual.value, group: "o", strong: isSel, residual: true });
        if (isSel && !compact) {
          // second hop: what feeds the hidden neurons that push this output most
          const hidden = NM.top(t.terms.filter((x) => x.node.layer === "h"), 6);
          for (const h of hidden) for (const term of NM.top(NM.hiddenInputs(model, s, h.node.i), 4)) out.push({ from: key(term.node), to: key(h.node), value: term.value, group: "in", strong: true });
        }
      }
      if (sel.layer === "s") for (const term of NM.top(NM.sensorTargets(model, s, sel.i), compact ? 8 : 16)) out.push({ from: "s" + sel.i, to: key(term.node), value: term.value, group: "sel", strong: true });
      if (sel.layer === "h") {
        for (const term of NM.top(NM.hiddenInputs(model, s, sel.i), compact ? 8 : 14)) out.push({ from: key(term.node), to: "h" + sel.i, value: term.value, group: "sel", strong: true });
        for (const term of NM.top(NM.hiddenTargets(model, s, sel.i), 6)) out.push({ from: "h" + sel.i, to: key(term.node), value: term.value, group: "sel2", strong: true });
      }
      return out;
    }

    // ── drawing ──
    const colour = (v, a) => { const c = v >= 0 ? POS : NEG; return `rgba(${c[0]},${c[1]},${c[2]},${a})`; };
    function fit(canvas) {
      const r = canvas.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      if (canvas.width !== w * ratio || canvas.height !== h * ratio) { canvas.width = w * ratio; canvas.height = h * ratio; }
      const ctx = canvas.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      return { ctx, w, h };
    }
    const layouts = new Map();
    function render(canvas, compact) {
      const { ctx, w, h } = fit(canvas);
      if (w < 40 || h < 40) return;
      const L = layout(w, h, compact); layouts.set(canvas, L);
      ctx.fillStyle = "#070b10"; ctx.fillRect(0, 0, w, h);
      // column titles
      ctx.fillStyle = "#e8f0f8"; ctx.font = `600 ${compact ? 10 : 14}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      for (const t of L.titles) t.text.split("\n").forEach((line, n) => ctx.fillText(line, t.x, (compact ? 8 : 14) + n * (compact ? 10 : 16)));
      // the hatched block of an unrecorded layer
      const hidden = [...L.nodes.values()].filter((n) => n.node.layer === "h");
      let block = null;
      if ((model?.kind === "modular" || kind === "modular") && !state.s?.hasState && hidden.length) {
        const xs = hidden.map((n) => n.x), ys = hidden.map((n) => n.y), pad = hidden[0].r + 6;
        block = { x: Math.min(...xs) - pad, y: Math.min(...ys) - pad, w: Math.max(...xs) - Math.min(...xs) + 2 * pad, h: Math.max(...ys) - Math.min(...ys) + 2 * pad };
        ctx.save(); ctx.beginPath(); ctx.rect(block.x, block.y, block.w, block.h); ctx.clip();
        ctx.strokeStyle = "rgba(255,207,138,0.22)"; ctx.lineWidth = 1;
        for (let d = -block.h; d < block.w; d += 9) { ctx.beginPath(); ctx.moveTo(block.x + d, block.y + block.h); ctx.lineTo(block.x + d + block.h, block.y); ctx.stroke(); }
        ctx.restore();
        ctx.strokeStyle = "#8a7448"; ctx.setLineDash([5, 4]); ctx.strokeRect(block.x, block.y, block.w, block.h); ctx.setLineDash([]);
      }
      // edges
      const E = edges(compact), maxBy = {};
      for (const e of E) maxBy[e.group] = Math.max(maxBy[e.group] || 0, Math.abs(e.value));
      const pos = (k) => (k === "hblock" && block ? { x: block.x + block.w, y: block.y + block.h / 2, r: 0 } : L.nodes.get(k));
      E.sort((a, b) => Math.abs(a.value) - Math.abs(b.value));
      for (const e of E) {
        const a = pos(e.from), b = pos(e.to); if (!a || !b) continue;
        const rel = Math.abs(e.value) / (maxBy[e.group] || 1);
        ctx.strokeStyle = colour(e.value, (e.strong ? 0.35 : 0.16) + (e.strong ? 0.6 : 0.3) * rel);
        ctx.lineWidth = (compact ? 0.5 : 0.8) + (compact ? 3 : (e.group === "o" ? 9 : 5)) * rel * (e.strong ? 1 : 0.6);
        if (e.residual) ctx.setLineDash([8, 5]);
        const x1 = a.x + (a.r || 0), x2 = b.x - (b.r || 0), mid = (x1 + x2) / 2;
        ctx.beginPath(); ctx.moveTo(x1, a.y); ctx.bezierCurveTo(mid, a.y, mid, b.y, x2, b.y); ctx.stroke();
        ctx.setLineDash([]);
      }
      // nodes
      for (const n of L.nodes.values()) {
        const v = activity(n.node), off = inputs && n.node.layer === "s" && !inputs.has(n.node.i);
        ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        if (!Number.isFinite(v)) { ctx.fillStyle = "#1b222c"; ctx.fill(); ctx.strokeStyle = "#8a7448"; ctx.lineWidth = 1; ctx.stroke(); continue; }
        const mag = Math.min(1, Math.abs(v));
        ctx.fillStyle = off ? "#151b22" : mag < 1e-9 ? "#18202a" : colour(v, 0.12 + 0.88 * mag);
        ctx.fill();
        ctx.strokeStyle = n.node.layer === "o" ? "#dfe9f3" : "rgba(170,190,210,0.28)"; ctx.lineWidth = n.node.layer === "o" ? 1.5 : 0.6; ctx.stroke();
      }
      // selection ring
      const sk = key(state.sel), sn = L.nodes.get(sk);
      if (sn) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sn.x, sn.y, sn.r + 3, 0, Math.PI * 2); ctx.stroke(); }
      if (state.hover?.canvas === canvas) { const hn = L.nodes.get(state.hover.key); if (hn) { ctx.strokeStyle = "#ffe3a8"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(hn.x, hn.y, hn.r + 2, 0, Math.PI * 2); ctx.stroke(); } }
      // family labels
      ctx.textAlign = "left"; ctx.font = `${compact ? 9 : 12}px system-ui, sans-serif`; ctx.fillStyle = "#c9d6e3";
      for (const l of L.labels) ctx.fillText(clip(ctx, l.text, l.w), l.x, l.y);
      // output labels and values
      for (let q = 0; q < 3; q++) {
        const n = L.nodes.get("o" + q), v = state.s?.fin[q];
        ctx.textAlign = "left"; ctx.fillStyle = "#ffffff"; ctx.font = `600 ${compact ? 10 : 15}px system-ui, sans-serif`;
        ctx.fillText(outNames[q], n.x + n.r + 6, n.y - (compact ? 6 : 9));
        ctx.font = `${compact ? 10 : 14}px system-ui, sans-serif`; ctx.fillStyle = "#ffd28a";
        ctx.fillText(fmt(v, compact ? 2 : 3), n.x + n.r + 6, n.y + (compact ? 6 : 10));
      }
      if (block) {
        ctx.textAlign = "center"; ctx.font = `600 ${compact ? 9 : 13}px system-ui, sans-serif`; ctx.fillStyle = "#ffcf8a";
        const lines = compact ? TX.notRecordedShort : TX.notRecordedLines;
        const lh = compact ? 11 : 17, bw = Math.max(...lines.map((t) => ctx.measureText(t).width)) + 16, cy = block.y + block.h / 2 - (lines.length - 1) * lh / 2;
        ctx.fillStyle = "rgba(10,14,20,0.92)"; ctx.fillRect(block.x + block.w / 2 - bw / 2, cy - lh, bw, lines.length * lh + lh * 0.6);
        ctx.strokeStyle = "#8a7448"; ctx.strokeRect(block.x + block.w / 2 - bw / 2, cy - lh, bw, lines.length * lh + lh * 0.6);
        ctx.fillStyle = "#ffcf8a"; lines.forEach((t, i) => ctx.fillText(t, block.x + block.w / 2, cy - lh * 0.2 + i * lh));
      }
      if (!model) { ctx.textAlign = "center"; ctx.fillStyle = "#ffcf8a"; ctx.font = "13px system-ui, sans-serif"; ctx.fillText(TX.noWeights, w / 2, h - 16); }
      else if (state.s && !state.s.valid) { ctx.textAlign = "center"; ctx.fillStyle = "#ffcf8a"; ctx.font = "13px system-ui, sans-serif"; ctx.fillText(TX.sampleInvalid, w / 2, h - 16); }
    }
    function clip(ctx, text, w) { if (ctx.measureText(text).width <= w) return text; let t = text; while (t.length > 1 && ctx.measureText(t + "…").width > w) t = t.slice(0, -1); return t + "…"; }

    // ── info box: what pushes the selected output / where the selected node goes ──
    function row(label, value, detail) {
      const r = el("div", "net-row"); r.append(el("span", "net-row-name", label), el("span", "net-row-detail", detail || ""), el("strong", Number.isFinite(value) ? (value >= 0 ? "pos" : "neg") : null, signed(value, 4)));
      return r;
    }
    function list(title, terms, detail) { const box = el("div", "net-list"); box.append(el("h4", null, title)); for (const t of terms) box.append(row(nodeName(t.node), t.value, detail ? detail(t) : null)); if (!terms.length) box.append(el("p", "obs-note", TX.nothing)); return box; }
    const termDetail = (t) => TX.termDetail(fmt(t.weight, 3), fmt(t.activity, 3));
    function writeInfo() {
      info.replaceChildren();
      const s = state.s, sel = state.sel;
      if (!model) { info.append(el("p", "obs-note", TX.noWeights)); return; }
      if (!s) { info.append(el("p", "obs-note", TX.noSample)); return; }
      if (!s.valid) { info.append(el("p", "obs-note", TX.sampleInvalid)); return; }
      const h = el("h3");
      if (sel.layer === "o") {
        const q = sel.i, t = NM.outputTerms(model, s, q);
        h.textContent = TX.pushTitle(outNames[q], state.sampleTick);
        info.append(h);
        if (s.kind === "native") {
          info.append(el("p", "net-formula", TX.nativeFormula(fmt(t.sum, 4), fmt(s.std, 3), fmt(model.gain, 1), fmt(s.outCheck[q], 4), fmt(s.fin[q], 4))));
          const cols = el("div", "net-cols");
          cols.append(list(TX.listL1, NM.top(t.terms, 10), termDetail));
          cols.append(list(TX.listSensorsShare, NM.top(NM.sensorShares(model, s, q), 10)));
          info.append(cols, el("p", "obs-note", TX.nativeNote));
        } else {
          if (t.residual) info.append(el("p", "net-formula", TX.modularFormulaResidual(fmt(t.bias, 4), fmt(t.terms.reduce((a, x) => a + x.value, 0), 4), fmt(t.residual.value, 4), fmt(s.fin[q], 4), t.residual.saturated)));
          else info.append(el("p", "net-formula", TX.modularFormula(fmt(t.bias, 4), fmt(t.sum, 4), fmt(s.outCheck[q], 4), fmt(s.fin[q], 4))));
          const cols = el("div", "net-cols");
          cols.append(list(t.residual ? TX.listSensorsDirect : TX.listMixed, NM.top(t.terms, 10), termDetail));
          info.append(cols, el("p", "obs-note", t.residual ? TX.modularNoteResidual : TX.modularNote));
        }
      } else if (sel.layer === "s") {
        h.textContent = TX.sensorTitle(nodeName(sel));
        info.append(h);
        if (inputs && !inputs.has(sel.i)) { info.append(el("p", "obs-note", TX.notAnInput)); return; }
        const cols = el("div", "net-cols");
        cols.append(list(TX.listTargets, NM.top(NM.sensorTargets(model, s, sel.i), 10), termDetail));
        if (s.kind === "native") {
          const box = el("div", "net-list"); box.append(el("h4", null, TX.listShareOutputs));
          for (let q = 0; q < 3; q++) box.append(row(outNames[q], NM.sensorShares(model, s, q)[sel.i].value));
          cols.append(box);
        }
        info.append(cols, el("p", "obs-note", s.kind === "native" ? TX.sensorNoteNative : TX.sensorNoteModular));
      } else if (sel.layer === "h") {
        h.textContent = TX.hiddenTitle(nodeName(sel), fmt(activity(sel), 3));
        info.append(h);
        const cols = el("div", "net-cols");
        cols.append(list(TX.listInputs, NM.top(NM.hiddenInputs(model, s, sel.i), 10), termDetail));
        cols.append(list(TX.listOutputs, NM.top(NM.hiddenTargets(model, s, sel.i), 6), termDetail));
        info.append(cols, el("p", "obs-note", s.kind === "native" ? TX.hiddenNoteNative : (s.hasState ? TX.hiddenNoteModular : TX.hiddenNoteModularMissing)));
      } else {
        h.textContent = nodeName(sel); info.append(h, el("p", "obs-note", TX.l2Note));
      }
    }
    function writeCheck() {
      const s = state.s;
      if (!model || !s || !s.valid) { check.textContent = JSON.stringify({ sample_tick: state.sampleTick, sample: null }); return; }
      const t = NM.outputTerms(model, s, 1);
      check.textContent = JSON.stringify({ sample_tick: state.sampleTick, kind: s.kind,
        steer_recorded: s.fin[1], steer_sum: t.sum, steer_top3: NM.top(t.terms, 3).map((x) => ({ node: key(x.node), value: x.value })),
        steer_residual: t.residual ? t.residual.value : null,
        steer_sensor_share_top3: s.kind === "native" ? NM.top(NM.sensorShares(model, s, 1), 3).map((x) => ({ node: key(x.node), value: x.value })) : null,
        info_rows: Array.from(info.querySelectorAll(".net-list:first-child .net-row"), (r) => r.textContent).slice(0, 3) });
    }

    // ── pointer ──
    function hit(canvas, e) {
      const L = layouts.get(canvas); if (!L) return null;
      const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bestD = Infinity;
      for (const [k, n] of L.nodes) { const d = Math.hypot(n.x - x, n.y - y); if (d < n.r + 4 && d < bestD) { best = { k, n }; bestD = d; } }
      return best && { ...best, x, y };
    }
    function bindPointer(canvas, tipEl, compact) {
      canvas.addEventListener("pointermove", (e) => {
        const h = hit(canvas, e);
        const prev = state.hover?.key;
        state.hover = h ? { canvas, key: h.k } : null;
        if (h) { const v = activity(h.n.node); tipEl.textContent = `${nodeName(h.n.node)}${h.n.node.layer === "s" ? "" : ` · ${Number.isFinite(v) ? fmt(v, 3) : TX.notRecorded}`}`; tipEl.style.left = `${Math.min(h.x + 14, canvas.clientWidth - 260)}px`; tipEl.style.top = `${h.y + 12}px`; tipEl.hidden = false; canvas.style.cursor = "pointer"; }
        else { tipEl.hidden = true; canvas.style.cursor = "default"; }
        if (prev !== state.hover?.key) render(canvas, compact);
      });
      canvas.addEventListener("pointerleave", () => { tipEl.hidden = true; state.hover = null; render(canvas, compact); });
      canvas.addEventListener("click", (e) => {
        const h = hit(canvas, e);
        if (h) state.sel = h.n.node;
        if (compact) openView();
        draw(true);
      });
    }
    bindPointer(big, tip, false);
    bindPointer(miniCanvas, miniTip, true);

    function draw(all) {
      render(miniCanvas, true);
      if (all || visible()) { render(big, false); }
      writeInfo(); writeCheck();
    }
    /** Called by the panel when the shown sample changes (k = -1: none). */
    function update(k, wave, tick, sampleTick) {
      state.tick = tick; state.sampleTick = sampleTick;
      stamp.textContent = opts.stampText();
      if (k === state.k && state.drawn) return;
      state.drawn = true;
      {
        state.k = k; state.wave = wave;
        state.s = model && k >= 0 ? NM.sample(model, bytes, k, wave) : null;
      }
      head.querySelector(".net-kind").textContent = kindText();
      draw(false);
    }
    function kindText() {
      if (!model) return TX.noWeights;
      const g = O.brain.genome;
      if (model.kind === "native") return TX.kindNative(g, model.gain, model.cfcShipped);
      const st = O.brain.net_samples;
      return TX.kindModular(g, model.inputs.length, model.layers.map((l) => `${l.kind === "liquid" ? TX.liquidWord : TX.staticWord} ${l.width}`).join(" + "), st.state_samples, st.samples);
    }
    let lastSize = "";
    function tick() { const s = `${big.clientWidth}x${big.clientHeight}|${miniCanvas.clientWidth}x${miniCanvas.clientHeight}`; if (s !== lastSize) { lastSize = s; draw(true); } }
    return { mini, update, openView, tick, state, stateRecorded, visible };
  }
  root.VisorBrainNet = { init };
})(window);
