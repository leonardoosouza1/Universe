/* Visor "Cérebro": the observed being's network drawn as a network, lit by the sampled
   activity. Columns: sensors (by family) -> hidden layer, grouped by the sensor family
   that feeds each neuron most -> commands. Only the paths of the current selection are
   drawn (a command by default), each line being one real term of a sum (hover it).
   Arithmetic: brain_net_model.js. Text: VISOR_TEXT.net. Mounted by observation.js:
   one large view (own tab "Cérebro") and one compact copy in the side panel. */
(function (root) {
  "use strict";
  const NM = root.BrainNetModel, T = root.VISOR_TEXT;
  if (!NM || !T) return;
  const POS = [255, 170, 70], NEG = [90, 160, 255];
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d).replace(".", ",").replace(/^-/, "−") : "—");
  const signed = (v, d = 3) => (Number.isFinite(v) && v > 0 ? "+" : "") + fmt(v, d);
  const key = (n) => n.layer + n.i;
  const colour = (v, a) => { const c = v >= 0 ? POS : NEG; return `rgba(${c[0]},${c[1]},${c[2]},${a})`; };

  function init(opts) {
    const { O, bytes, channelText } = opts;
    const TX = T.net, model = NM.prepare(O.brain);
    const kind = O.brain?.kind === "modular" ? "modular" : "native";
    const channels = O.channels, families = O.families.filter(([k]) => channels.some((c) => c.family === k));
    const famIndex = Object.fromEntries(families.map(([k], f) => [k, f]));
    const familyOf = channels.map((c) => famIndex[c.family] ?? 0);
    const outNames = T.motorNames;
    const typical = NM.typicalInput(bytes, O.wave, O.samples);
    const order = model ? NM.hiddenOrder(model, familyOf, families.length, typical) : null;
    const inputs = model?.kind === "modular" ? new Set(model.inputs) : null;
    const state = { k: -1, s: null, wave: null, sampleTick: null, sel: { layer: "o", i: 1 }, level: 1, hover: null, edges: [] };
    const views = [];

    // ── large view (own tab) ──
    const stage = el("section", "net-stage"); stage.id = "net-stage"; stage.setAttribute("aria-label", TX.stageLabel);
    const head = el("header", "net-head");
    const titleBox = el("div"); titleBox.append(el("h2", null, TX.title), el("p", "net-kind", ""), el("span", "net-stamp", ""));
    const howto = el("div", "net-howto"); howto.append(el("strong", null, TX.howtoTitle));
    for (const line of (kind === "modular" ? TX.howtoModular : TX.howtoNative)) howto.append(el("p", null, line));
    head.append(titleBox, howto);
    const tools = el("div", "net-tools");
    const cmdButtons = outNames.map((name, q) => { const b = el("button", "obs-button", name); b.type = "button"; b.addEventListener("click", () => select({ layer: "o", i: q })); return b; });
    const levelLabel = el("label", "net-level"); const slider = el("input"); slider.type = "range"; slider.min = "1"; slider.max = "3"; slider.step = "1"; slider.value = "1"; slider.id = "net-level";
    levelLabel.append(document.createTextNode(TX.moreLines + " "), slider);
    slider.addEventListener("input", () => { state.level = Number(slider.value) || 1; draw(true); });
    const count = el("span", "net-count", ""); count.id = "net-count";
    tools.append(el("span", "net-tools-label", TX.showCommand), ...cmdButtons, levelLabel, count);
    const bigWrap = el("div", "net-canvas-wrap");
    const big = el("canvas", "net-canvas"); big.id = "net-canvas";
    const tip = el("div", "net-tip"); tip.hidden = true;
    bigWrap.append(big, tip);
    const legend = el("div", "net-legend"); legend.id = "net-legend";
    for (const [cls, text] of (kind === "modular" ? TX.legendModular : TX.legendNative)) { const p = el("p"); p.append(el("i", "sw " + cls), document.createTextNode(text)); legend.append(p); }
    const info = el("div", "net-info"); info.id = "net-info";
    const check = el("pre", "obs-check"); check.id = "net-check"; check.hidden = true;
    stage.append(head, tools, bigWrap, legend, info, check);
    document.querySelector(".study-scenes")?.append(stage);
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
    const miniOpen = el("button", "obs-button", TX.openBig); miniOpen.type = "button"; miniOpen.addEventListener("click", openView);
    const miniWrap = el("div", "net-mini-wrap"); miniWrap.append(miniCanvas, miniTip);
    const miniHead = el("div", "net-mini-head"); miniHead.append(el("span", "net-mini-title", TX.miniTitle), miniOpen);
    mini.append(miniHead, miniWrap, el("p", "obs-note", TX.miniHint));

    // ── layout ──
    function layout(w, h, compact) {
      const nodes = new Map(), labels = [], titles = [], groupLabels = [];
      const top = compact ? 30 : 58, bottom = compact ? 6 : 12, H = h - top - bottom;
      // sensors: one block per family, rows of up to 16 circles
      const labelW = w * (compact ? 0.13 : 0.14), cx0 = labelW + 4, cw = w * (compact ? 0.24 : 0.22);
      const fam = families.map(([k, label]) => ({ label, members: channels.filter((c) => c.family === k) }));
      const rows = fam.reduce((a, f) => a + Math.ceil(f.members.length / 16), 0), gaps = fam.length - 1;
      const rowH = H / (rows + gaps * 0.45), dx = cw / 16, rS = Math.max(1.6, Math.min(dx, rowH) * 0.38);
      let y = top + rowH / 2;
      for (const f of fam) {
        labels.push({ x: 2, y, text: f.label, w: labelW - 6 });
        f.members.forEach((c, n) => nodes.set("s" + c.i, { x: cx0 + dx * (n % 16 + 0.5), y: y + Math.floor(n / 16) * rowH, r: rS, node: { layer: "s", i: c.i } }));
        y += Math.ceil(f.members.length / 16) * rowH + rowH * 0.45;
      }
      titles.push({ x: cx0 + cw / 2, lines: TX.colSensors(channels.length) });
      const gutter = { right: cx0 + cw + 6, half: rowH / 2 };
      // hidden layer, grouped (order rule: brain_net_model.hiddenOrder)
      const hx0 = w * (compact ? 0.47 : 0.45), perRow = kind === "native" ? 8 : 4, hdx = w * (compact ? 0.022 : 0.021);
      if (order) {
        const hRows = order.groups.reduce((a, g) => a + Math.ceil(g.members.length / perRow), 0) + order.groups.length * 0.8;
        const hRowH = Math.min(H / hRows, hdx * 1.8), rH = Math.max(2, Math.min(hdx, hRowH) * 0.4);
        let hy = top + (H - hRowH * hRows) / 2;
        for (const g of order.groups) {
          groupLabels.push({ x: hx0, y: hy + hRowH * 0.4, w: w * 0.24, text: TX.groupLabel(families[g.family][1], g.members.length) });
          hy += hRowH * 0.8;
          g.members.forEach((m, n) => nodes.set("h" + m, { x: hx0 + hdx * (n % perRow + 0.5), y: hy + hRowH * (Math.floor(n / perRow) + 0.5), r: rH, node: { layer: "h", i: m }, cmd: order.info[m].cmd }));
          hy += Math.ceil(g.members.length / perRow) * hRowH;
        }
      }
      titles.push({ x: hx0 + hdx * perRow / 2, lines: kind === "native" ? TX.colL1 : TX.colLiquid(model ? model.stateLen : 0, model?.layers[0] ? fmt(model.layers[0].tau_lo, 0) : "?", model?.layers[0] ? fmt(model.layers[0].tau_hi, 0) : "?") });
      // commands column (native: layer 2 = 3 commands + 45 unused, same column)
      const ox = w * (compact ? 0.80 : 0.80), rO = compact ? 10 : 22;
      const cmdY = [0, 1, 2].map((q) => top + H * (0.2 + 0.3 * q));
      for (let q = 0; q < 3; q++) nodes.set("o" + q, { x: ox, y: cmdY[q], r: rO, node: { layer: "o", i: q } });
      if (kind === "native") {
        const step = H / 70, free = [];
        for (let yy = top + step / 2; yy < top + H; yy += step) if (cmdY.every((c) => Math.abs(c - yy) > rO + 5)) free.push(yy);
        const pick = (n) => free[Math.round(n * (free.length - 1) / 44)];
        for (let q = 3; q < 48; q++) nodes.set("l2" + q, { x: ox, y: pick(q - 3), r: compact ? 1.6 : 2.6, node: { layer: "l2", i: q }, dim: true });
        titles.push({ x: ox, lines: compact ? TX.colL2short : TX.colL2 });
      } else titles.push({ x: ox, lines: TX.colOut });
      return { nodes, labels, titles, groupLabels, top, compact, w, h, gutter };
    }

    // ── values ──
    function activity(n) {
      const s = state.s;
      if (n.layer === "s") return state.wave ? state.wave[n.i] / 127 : NaN;
      if (!s) return NaN;
      if (n.layer === "o") return s.fin[n.i];
      if (s.kind === "native") return n.layer === "h" ? s.a[n.i] / 127 : s.l2out[n.i];
      return s.hasState ? s.z[s.K + n.i] : NaN;
    }
    function nodeName(n) {
      if (n.layer === "s") { const t = channelText(n.i, state.wave ? state.wave[n.i] : 0); return TX.sensorName(n.i, t.name === TX.channelWord(n.i) ? null : t.name, state.wave ? (t.real || String(t.code)) : "—"); }
      if (n.layer === "o") return TX.outName(outNames[n.i]);
      if (n.layer === "l2") return TX.l2Name(n.i);
      if (n.layer === "hblock") return TX.layerTotal;
      return kind === "modular" ? TX.liquidName(n.i, model ? tauOf(n.i) : null) : TX.l1Name(n.i);
    }
    function tauOf(n) { for (const l of model.layers) if (n >= l.state_off && n < l.state_off + l.width) return l.tau.length ? fmt(l.tau[n - l.state_off], 2) : null; return null; }

    // ── drawing ──
    function fit(canvas) {
      const r = canvas.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      if (canvas.width !== w * ratio || canvas.height !== h * ratio) { canvas.width = w * ratio; canvas.height = h * ratio; }
      const ctx = canvas.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      return { ctx, w, h };
    }
    function clip(ctx, text, w) { if (ctx.measureText(text).width <= w) return text; let t = text; while (t.length > 1 && ctx.measureText(t + "…").width > w) t = t.slice(0, -1); return t + "…"; }
    const layouts = new Map();
    function render(canvas, compact) {
      const { ctx, w, h } = fit(canvas);
      if (w < 40 || h < 40) return;
      const L = layout(w, h, compact), edges = state.edges; layouts.set(canvas, { L, paths: [] });
      const paths = layouts.get(canvas).paths;
      ctx.fillStyle = "#070b10"; ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "#e8f0f8"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      for (const t of L.titles) t.lines.forEach((line, n) => { ctx.font = `${n ? "" : "600 "}${compact ? 9 : n ? 12 : 14}px system-ui, sans-serif`; ctx.fillStyle = n ? "#b9c8d8" : "#ffffff"; ctx.fillText(line, t.x, (compact ? 7 : 12) + n * (compact ? 10 : 15)); });
      // hatched block of an unrecorded layer
      const hidden = [...L.nodes.values()].filter((n) => n.node.layer === "h");
      let block = null;
      if (kind === "modular" && !state.s?.hasState && hidden.length) {
        const xs = hidden.map((n) => n.x), ys = hidden.map((n) => n.y), pad = hidden[0].r + 6;
        block = { x: Math.min(...xs) - pad, y: Math.min(...ys) - pad, w: Math.max(...xs) - Math.min(...xs) + 2 * pad, h: Math.max(...ys) - Math.min(...ys) + 2 * pad };
        ctx.save(); ctx.beginPath(); ctx.rect(block.x, block.y, block.w, block.h); ctx.clip();
        ctx.strokeStyle = "rgba(255,207,138,0.22)"; ctx.lineWidth = 1;
        for (let d = -block.h; d < block.w; d += 9) { ctx.beginPath(); ctx.moveTo(block.x + d, block.y + block.h); ctx.lineTo(block.x + d + block.h, block.y); ctx.stroke(); }
        ctx.restore(); ctx.strokeStyle = "#8a7448"; ctx.setLineDash([5, 4]); ctx.strokeRect(block.x, block.y, block.w, block.h); ctx.setLineDash([]);
      }
      // edges: thickness comparable within one kind (one kind = one sum)
      const maxBy = {}; for (const e of edges) maxBy[e.kind] = Math.max(maxBy[e.kind] || 0, Math.abs(e.value));
      const pos = (n) => (n.layer === "hblock" ? (block ? { x: block.x + block.w, y: block.y + block.h / 2, r: 0 } : null) : L.nodes.get(key(n)));
      const onPath = new Set();
      const sorted = [...edges].sort((a, b) => Math.abs(a.value) - Math.abs(b.value));
      for (const e of sorted) {
        const a = pos(e.from), b = pos(e.to); if (!a || !b) continue;
        onPath.add(key(e.from)); onPath.add(key(e.to));
        const rel = Math.abs(e.value) / (maxBy[e.kind] || 1), hot = state.hover?.canvas === canvas && state.hover.edge === e;
        ctx.strokeStyle = hot ? "#ffffff" : colour(e.value, 0.35 + 0.6 * rel);
        ctx.lineWidth = (compact ? 0.6 : 1) + (compact ? 3 : 7) * rel;
        ctx.setLineDash(e.kind === "direct" ? [10, 6] : e.kind === "residual" ? [3, 4] : []);
        // A sensor line first drops into the gap under its row and runs along it to the
        // edge of the sensor block, so it never crosses the other sensors of that row.
        const pts = [];
        let x1 = a.x + (a.r || 0), y1 = a.y;
        if (e.from.layer === "s") {
          const gy = a.y + L.gutter.half;
          pts.push([a.x, a.y], [a.x, gy], [L.gutter.right, gy]);
          x1 = L.gutter.right; y1 = gy;
        }
        const x2 = b.x - (b.r || 0), mid = (x1 + x2) / 2;
        for (let t = 0; t <= 1.0001; t += 0.05) { const u = 1 - t; pts.push([u * u * u * x1 + 3 * u * u * t * mid + 3 * u * t * t * mid + t * t * t * x2, u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * b.y + t * t * t * b.y]); }
        ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
        if (e.from.layer === "s") { ctx.lineTo(pts[1][0], pts[1][1]); ctx.lineTo(pts[2][0], pts[2][1]); }
        ctx.bezierCurveTo(mid, y1, mid, b.y, x2, b.y); ctx.stroke();
        paths.push({ e, pts });
      }
      ctx.setLineDash([]);
      // nodes (those off the drawn paths are dimmed)
      const any = edges.length > 0;
      for (const n of L.nodes.values()) {
        const v = activity(n.node), off = inputs && n.node.layer === "s" && !inputs.has(n.node.i);
        const dimmed = n.dim || (any && !onPath.has(key(n.node)) && n.node.layer !== "o");
        ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        if (!Number.isFinite(v)) { ctx.fillStyle = "#1b222c"; ctx.fill(); ctx.strokeStyle = "#8a7448"; ctx.lineWidth = 1; ctx.stroke(); continue; }
        const mag = Math.min(1, Math.abs(v));
        ctx.fillStyle = off ? "#151b22" : mag < 1e-9 ? "#18202a" : colour(v, (0.12 + 0.88 * mag) * (dimmed ? 0.3 : 1));
        ctx.fill();
        ctx.strokeStyle = n.node.layer === "o" ? "#dfe9f3" : dimmed ? "rgba(170,190,210,0.12)" : "rgba(220,232,244,0.7)"; ctx.lineWidth = n.node.layer === "o" ? 1.5 : 0.7; ctx.stroke();
      }
      const sn = L.nodes.get(key(state.sel));
      if (sn) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sn.x, sn.y, sn.r + 3, 0, Math.PI * 2); ctx.stroke(); }
      if (state.hover?.canvas === canvas && state.hover.key) { const hn = L.nodes.get(state.hover.key); if (hn) { ctx.strokeStyle = "#ffe3a8"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(hn.x, hn.y, hn.r + 2, 0, Math.PI * 2); ctx.stroke(); } }
      // labels
      ctx.textAlign = "left"; ctx.font = `${compact ? 9 : 12}px system-ui, sans-serif`; ctx.fillStyle = "#c9d6e3";
      for (const l of L.labels) ctx.fillText(clip(ctx, l.text, l.w), l.x, l.y);
      if (!compact) { ctx.textAlign = "left"; ctx.font = "600 11px system-ui, sans-serif"; ctx.fillStyle = "#9fd0b8"; for (const g of L.groupLabels) ctx.fillText(clip(ctx, g.text, g.w), g.x, g.y); }
      for (let q = 0; q < 3; q++) {
        const n = L.nodes.get("o" + q), v = state.s?.fin[q];
        ctx.textAlign = "left"; ctx.fillStyle = "#ffffff"; ctx.font = `600 ${compact ? 10 : 15}px system-ui, sans-serif`;
        ctx.fillText(outNames[q], n.x + n.r + 6, n.y - (compact ? 6 : 9));
        ctx.font = `${compact ? 10 : 14}px system-ui, sans-serif`; ctx.fillStyle = "#ffd28a";
        ctx.fillText(fmt(v, compact ? 2 : 3), n.x + n.r + 6, n.y + (compact ? 6 : 10));
      }
      if (block) {
        ctx.textAlign = "center"; ctx.font = `600 ${compact ? 9 : 12}px system-ui, sans-serif`;
        const lines = compact ? TX.notRecordedShort : TX.notRecordedLines, lh = compact ? 11 : 16;
        const bw = Math.max(...lines.map((t) => ctx.measureText(t).width)) + 14, cy = block.y + block.h / 2 - (lines.length - 1) * lh / 2;
        ctx.fillStyle = "rgba(10,14,20,0.92)"; ctx.fillRect(block.x + block.w / 2 - bw / 2, cy - lh, bw, lines.length * lh + lh * 0.6);
        ctx.fillStyle = "#ffcf8a"; lines.forEach((t, i) => ctx.fillText(t, block.x + block.w / 2, cy - lh * 0.2 + i * lh));
      }
      if (!model || (state.s && !state.s.valid)) { ctx.textAlign = "center"; ctx.fillStyle = "#ffcf8a"; ctx.font = "13px system-ui, sans-serif"; ctx.fillText(model ? TX.sampleInvalid : TX.noWeights, w / 2, h - 14); }
    }

    // ── info box ──
    function row(node, value, detail) {
      const r = el("div", "net-row"); r.append(el("span", "net-row-name", nodeName(node)), el("span", "net-row-detail", detail || ""), el("strong", Number.isFinite(value) ? (value >= 0 ? "pos" : "neg") : null, signed(value, 4)));
      if (node && node.layer !== "hblock") { r.classList.add("clickable"); r.addEventListener("click", () => select(node)); }
      return r;
    }
    function list(title, terms, withDetail = true) { const box = el("div", "net-list"); box.append(el("h4", null, title)); for (const t of terms) box.append(row(t.node, t.value, withDetail && t.weight != null ? TX.termDetail(fmt(t.weight, 3), fmt(t.activity, 3)) : null)); if (!terms.length) box.append(el("p", "obs-note", TX.nothing)); return box; }
    function writeInfo() {
      info.replaceChildren();
      const s = state.s, sel = state.sel, h = el("h3");
      if (!model) { info.append(el("p", "obs-note", TX.noWeights)); return; }
      if (!s) { info.append(el("p", "obs-note", TX.noSample)); return; }
      if (!s.valid) { info.append(el("p", "obs-note", TX.sampleInvalid)); return; }
      const n = NM.top;
      if (sel.layer === "o") {
        const q = sel.i, t = NM.outputTerms(model, s, q);
        h.textContent = TX.pushTitle(outNames[q], state.sampleTick); info.append(h);
        const cols = el("div", "net-cols");
        if (s.kind === "native") {
          info.append(el("p", "net-formula", TX.nativeFormula(fmt(t.sum, 4), fmt(s.std, 3), fmt(model.gain, 1), fmt(s.outCheck[q], 4), fmt(s.fin[q], 4))));
          cols.append(list(TX.listL1, n(t.terms, 10)), list(TX.listSensorsShare, n(NM.sensorShares(model, s, q), 10), false));
          info.append(cols, el("p", "obs-note", TX.nativeNote));
        } else {
          info.append(el("p", "net-formula", t.residual ? TX.modularFormulaResidual(fmt(t.bias, 4), fmt(t.terms.reduce((a, x) => a + x.value, 0), 4), fmt(t.residual.value, 4), fmt(s.fin[q], 4), t.residual.saturated) : TX.modularFormula(fmt(t.bias, 4), fmt(t.sum, 4), fmt(s.outCheck[q], 4), fmt(s.fin[q], 4))));
          cols.append(list(t.residual ? TX.listSensorsDirect : TX.listMixed, n(t.terms, 10)));
          info.append(cols, el("p", "obs-note", t.residual ? TX.modularNoteResidual : TX.modularNote));
        }
      } else if (sel.layer === "s") {
        h.textContent = TX.sensorTitle(nodeName(sel)); info.append(h);
        if (inputs && !inputs.has(sel.i)) { info.append(el("p", "obs-note", TX.notAnInput)); return; }
        const cols = el("div", "net-cols");
        cols.append(list(TX.listTargets, n(NM.sensorTargets(model, s, sel.i), 10)));
        if (s.kind === "native") { const box = el("div", "net-list"); box.append(el("h4", null, TX.listShareOutputs)); for (let q = 0; q < 3; q++) box.append(row({ layer: "o", i: q }, NM.sensorShares(model, s, q)[sel.i].value)); cols.append(box); }
        info.append(cols, el("p", "obs-note", s.kind === "native" ? TX.sensorNoteNative : TX.sensorNoteModular));
      } else if (sel.layer === "h") {
        const ins = NM.hiddenInputs(model, s, sel.i), topIns = n(ins, 10), total = ins.reduce((a, x) => a + x.value, 0);
        const nonzero = ins.filter((x) => x.value !== 0).length, shown = topIns.reduce((a, x) => a + x.value, 0);
        h.textContent = TX.hiddenTitle(nodeName(sel), fmt(activity(sel), 3)); info.append(h);
        info.append(el("p", "net-formula", TX.hiddenSum(ins.length, nonzero, topIns.slice(0, 4).map((x) => signed(x.value, 3)).join(" "), signed(total - topIns.slice(0, 4).reduce((a, x) => a + x.value, 0), 3), signed(total, 4), fmt(activity(sel), 3), s.kind)));
        const cols = el("div", "net-cols");
        cols.append(list(TX.listInputsN(ins.length), topIns), list(TX.listOutputs, NM.top(NM.hiddenTargets(model, s, sel.i).filter((x) => x.node.layer === "o"), 3)));
        info.append(cols, el("p", "obs-note", TX.hiddenRest(signed(shown, 4), signed(total, 4))));
        info.append(el("p", "obs-note", s.kind === "native" ? TX.hiddenNoteNative : (s.hasState ? TX.hiddenNoteModular : TX.hiddenNoteModularMissing)));
      } else { h.textContent = nodeName(sel); info.append(h, el("p", "obs-note", TX.l2Note)); }
    }
    function writeCheck() {
      const s = state.s;
      if (!model || !s || !s.valid) { check.textContent = JSON.stringify({ sample_tick: state.sampleTick, sample: null }); return; }
      const t = NM.outputTerms(model, s, 1);
      check.textContent = JSON.stringify({ sample_tick: state.sampleTick, kind: s.kind, selection: key(state.sel), level: state.level,
        drawn_lines: state.edges.length, sensor_to_command_lines: state.edges.filter((e) => e.from.layer === "s" && e.to.layer === "o").length,
        steer_recorded: s.fin[1], steer_sum: t.sum, steer_top3: NM.top(t.terms, 3).map((x) => ({ node: key(x.node), value: x.value })),
        steer_residual: t.residual ? t.residual.value : null });
    }

    // ── pointer: nodes and lines ──
    function hit(canvas, e) {
      const got = layouts.get(canvas); if (!got) return null;
      const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bestD = Infinity;
      for (const [k, n] of got.L.nodes) { const d = Math.hypot(n.x - x, n.y - y); if (d < n.r + 4 && d < bestD) { best = { k, n }; bestD = d; } }
      if (best) return { ...best, x, y };
      let edge = null, ed = 6;
      const seg = (p, q) => { const dx = q[0] - p[0], dy = q[1] - p[1], l = dx * dx + dy * dy || 1, t = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / l)); return Math.hypot(p[0] + t * dx - x, p[1] + t * dy - y); };
      for (const p of got.paths) for (let k = 1; k < p.pts.length; k++) { const d = seg(p.pts[k - 1], p.pts[k]); if (d < ed) { ed = d; edge = p.e; } }
      return edge ? { edge, x, y } : null;
    }
    function edgeText(e) {
      if (e.kind === "residual") return TX.residualTip(signed(e.value, 4));
      return TX.edgeTip(nodeName(e.from), fmt(e.activity, 3), fmt(e.weight, 3), signed(e.value, 4), nodeName(e.to), e.kind);
    }
    function bindPointer(canvas, tipEl, compact) {
      canvas.addEventListener("pointermove", (e) => {
        const h = hit(canvas, e), prev = state.hover;
        state.hover = h ? { canvas, key: h.k || null, edge: h.edge || null } : null;
        if (h) {
          tipEl.textContent = h.edge ? edgeText(h.edge) : (() => { const v = activity(h.n.node); return `${nodeName(h.n.node)}${h.n.node.layer === "s" ? "" : ` · ${Number.isFinite(v) ? fmt(v, 3) : TX.notRecorded}`}`; })();
          tipEl.style.left = `${Math.min(h.x + 14, canvas.clientWidth - 330)}px`; tipEl.style.top = `${h.y + 12}px`; tipEl.hidden = false; canvas.style.cursor = "pointer";
        } else { tipEl.hidden = true; canvas.style.cursor = "default"; }
        if (prev?.key !== state.hover?.key || prev?.edge !== state.hover?.edge) render(canvas, compact);
      });
      canvas.addEventListener("pointerleave", () => { tipEl.hidden = true; state.hover = null; render(canvas, compact); });
      canvas.addEventListener("click", (e) => {
        const h = hit(canvas, e);
        if (h?.n) state.sel = h.n.node;
        if (compact) openView();
        recompute(); draw(true);
      });
    }
    bindPointer(big, tip, false);
    bindPointer(miniCanvas, miniTip, true);

    function select(node) { state.sel = node; recompute(); draw(true); }
    function recompute() { state.edges = NM.pathEdges(model, state.s, state.sel, state.level); }
    function draw(all) {
      recompute();
      render(miniCanvas, true);
      if (all || visible()) render(big, false);
      cmdButtons.forEach((b, q) => b.setAttribute("aria-pressed", String(state.sel.layer === "o" && state.sel.i === q)));
      count.textContent = TX.lineCount(state.edges.length);
      writeInfo(); writeCheck();
    }
    function update(k, wave, tick, sampleTick) {
      stage.querySelector(".net-stamp").textContent = opts.stampText();
      if (k === state.k && state.drawn) return;
      state.drawn = true; state.k = k; state.wave = wave; state.sampleTick = sampleTick;
      state.s = model && k >= 0 ? NM.sample(model, bytes, k, wave) : null;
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
    function setLevel(v) { state.level = Math.max(1, Math.min(3, v | 0)); slider.value = String(state.level); }
    return { mini, update, openView, tick, state, select, setLevel, model, order };
  }
  root.VisorBrainNet = { init };
})(window);
