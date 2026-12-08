/* Feeds the existing 3D brain view ("Cérebro 3D (detalhe)", native_brain.js) from the
   packed observation (only present with --observation). Rust attached the recorded genome
   as window.REPLAY_NATIVE_BRAIN after recomputing recorded values from it. The study
   builds its NativeBrain3D in a deferred callback, so this script can (1) extend the
   class with the modular brain's layout (sensors -> layer(s) -> commands, including the
   direct sensor -> command links) and (2) feed every sample from the visor. */
(function (root) {
  "use strict";
  const R = root.__UNIVERSE_REPLAY__, P = root.REPLAY_NATIVE_BRAIN, V = root.__VISOR__, T = root.VISOR_TEXT, Base = root.NativeBrain3D;
  if (!R || !P || !V || !T || !Base) return;
  const TX = T.net3d;
  const SENS = "sensors", CMD = "commands";

  function place(layers) {
    const offsets = {}, nodes = [], positions = []; let offset = 0;
    for (const [name, count, x, y] of layers) {
      offsets[name] = offset;
      const columns = Math.min(16, Math.ceil(Math.sqrt(count * 1.5))), rows = Math.ceil(count / columns);
      for (let i = 0; i < count; i++) { const col = i % columns, row = Math.floor(i / columns); nodes.push({ layer: name, index: i }); positions.push(x, y + (col - (columns - 1) / 2) * 0.075, (row - (rows - 1) / 2) * 0.105); }
      offset += count;
    }
    return { offsets, nodes, positions, n: offset };
  }

  class ObservedBrain3D extends Base {
    constructor(canvas, data) {
      super(canvas, data);
      this.ready = true;
      const model = V.net?.model;
      if (data.kind === "modular-controller" && model?.kind === "modular") {
        this.mod = model;
        const layers = [[SENS, 192, -1.1, 0]];
        model.layers.forEach((l, i) => layers.push(["layer" + i, l.width, 0.1 + 0.4 * i, 0]));
        layers.push([CMD, 3, 1.1 + 0.4 * (model.layers.length - 1), 0]);
        const L = place(layers);
        this.offsets = L.offsets; this.nodes = L.nodes; this.positions = L.positions; this.n = L.n;
        this.xyz = new Float32Array(L.positions); this.activity = new Float32Array(this.n).fill(-2);
        const g = this.gl;
        g.bindBuffer(g.ARRAY_BUFFER, this.posBuffer); g.bufferData(g.ARRAY_BUFFER, this.xyz, g.STATIC_DRAW);
        g.bindBuffer(g.ARRAY_BUFFER, this.actBuffer); g.bufferData(g.ARRAY_BUFFER, this.activity, g.DYNAMIC_DRAW);
        this.fitSize = null; this.setSelection(this.node(CMD, 1)); this.resize();
      } else this.setSelection(this.selection);
    }
    matching() { const s = this.sample; return !!s && String(this.selectedBeing) === String(this.data.traceBeing) && String(s.being) === String(this.selectedBeing); }
    /** z = [sensor/127 for the brain's inputs, layer state] of the current sample, or null. */
    z() { const s = this.sample; if (!this.matching()) return null; const x = this.mod.inputs.map((c) => s.wave[c] / 127); return x.concat(s.modular_state || new Array(this.mod.stateLen).fill(NaN)); }
    hiddenNode(n) { for (let l = 0; l < this.mod.layers.length; l++) { const ly = this.mod.layers[l]; if (n < ly.state_off + ly.width) return this.node("layer" + l, n - ly.state_off); } return 0; }
    incident(index) {
      if (!this.ready) return [];
      if (!this.mod) return super.incident(index);
      const out = [], node = this.nodes[index], M = this.mod, K = M.inputs.length, z = this.z();
      const c = (w, j) => (z && Number.isFinite(z[j]) ? w * z[j] : null);
      const source = (j) => (j < K ? this.node(SENS, M.inputs[j]) : this.hiddenNode(j - K));
      if (node.layer === SENS) {
        const j = M.inputs.indexOf(node.index); if (j < 0) return out;
        M.layers.forEach((ly, l) => { for (let m = 0; m < ly.width; m++) this.edge(out, index, this.node("layer" + l, m), ly.w_in[m * ly.in_dim + j], c(ly.w_in[m * ly.in_dim + j], j)); });
        for (let q = 0; q < 3; q++) this.edge(out, index, this.node(CMD, q), M.M[q * M.mi + j], c(M.M[q * M.mi + j], j));
      } else if (node.layer === CMD) {
        for (let j = 0; j < M.mi; j++) this.edge(out, source(j), index, M.M[node.index * M.mi + j], c(M.M[node.index * M.mi + j], j));
      } else {
        const l = Number(node.layer.slice(5)), ly = M.layers[l], m = node.index, h = K + ly.state_off + m;
        for (let j = 0; j < ly.in_dim; j++) this.edge(out, source(j), index, ly.w_in[m * ly.in_dim + j], c(ly.w_in[m * ly.in_dim + j], j));
        for (let q = 0; q < 3; q++) this.edge(out, index, this.node(CMD, q), M.M[q * M.mi + h], c(M.M[q * M.mi + h], h));
      }
      return out;
    }
    computeActivity(sample, being) {
      if (!this.mod) return super.computeActivity(sample, being);
      const activity = new Float32Array(this.n).fill(-2);
      if (!(sample && String(being) === String(this.data.traceBeing) && String(sample.being) === String(being))) return activity;
      for (let i = 0; i < 192; i++) activity[this.node(SENS, i)] = Math.max(-1, Math.min(1, sample.wave[i] / 127));
      if (sample.modular_state) for (let n = 0; n < sample.modular_state.length; n++) activity[this.hiddenNode(n)] = Math.max(-1, Math.min(1, sample.modular_state[n]));
      for (let q = 0; q < 3; q++) if (Number.isFinite(sample.final?.[q])) activity[this.node(CMD, q)] = Math.max(-1, Math.min(1, sample.final[q]));
      return activity;
    }
    nodeInfo(index = this.selection) {
      if (!this.mod) return super.nodeInfo(index);
      const n = this.nodes[index];
      const layer = n.layer === SENS ? TX.sensors : n.layer === CMD ? TX.commands : TX.layer(Number(n.layer.slice(5)) + 1);
      const detail = n.layer === SENS ? TX.sensorDetail(this.mod.inputs.includes(n.index)) : n.layer === CMD ? TX.commandDetail(T.motorNames[n.index]) : TX.layerDetail(this.sample?.modular_state != null);
      return { layer, index: n.index, detail, measurement: this.measurement(index) };
    }
    measurement(index = this.selection) {
      if (!this.mod) return super.measurement(index);
      const n = this.nodes[index], s = this.sample; if (!this.matching()) return null;
      if (n.layer === SENS) return TX.code(s.wave[n.index]);
      if (n.layer === CMD) return Number.isFinite(s.final?.[n.index]) ? TX.value(s.final[n.index].toFixed(4)) : null;
      const h = Number(n.layer.slice(5)), v = s.modular_state?.[this.mod.layers[h].state_off + n.index];
      return Number.isFinite(v) ? TX.value(v.toFixed(4)) : null;
    }
  }
  root.NativeBrain3D = ObservedBrain3D;
  // The study builds its viewer in requestAnimationFrame + setTimeout; with a large page
  // that can run before this script. Queue behind it and replace a viewer built (or
  // failed) with the plain class: drop its listeners, build this one on the same canvas.
  function ensure() {
    const study = R.study, canvas = document.getElementById("brain3d");
    if (!canvas || study.brain instanceof ObservedBrain3D) return;
    const old = study.brain;
    if (old) {
      for (const [name, fn] of [["pointerdown", old.down], ["pointermove", old.move], ["pointerup", old.up], ["pointercancel", old.up], ["wheel", old.wheel], ["contextmenu", old.context]]) canvas.removeEventListener(name, fn);
      old.observer?.disconnect();
    }
    try {
      study.brain = new ObservedBrain3D(canvas, P);
      study.brain.onSelection = () => study.updateBrain();
      study.error = undefined;
      document.getElementById("brain3d-message").hidden = true;
      study.updateBrain();
    } catch (error) { document.getElementById("brain3d-message").textContent = TX.failed(error.message); }
  }
  requestAnimationFrame(() => setTimeout(ensure, 0));

  // Every update of the 3D view reads the visor's current sample (the study itself has no
  // DRIVING_DATA rows in these pages).
  const study = R.study, original = study.updateBrain.bind(study);
  study.updateBrain = function () {
    const keep = this.sample; this.sample = V.brainSample();
    try { original(); } finally { this.sample = keep; }
    const v = P.verification || {};
    document.getElementById("brain3d-kind").textContent = TX.kind;
    document.getElementById("brain3d-name").textContent = TX.name(P.checkpoint, v.kind === "native" ? TX.verifiedNative(v.samples_recomputed, v.max_abs_error_l1?.toExponential(1), v.max_abs_error_l2?.toExponential(1)) : v.outputs_recomputed ? TX.verifiedModular(v.outputs_recomputed, v.max_abs_error?.toExponential(1)) : TX.boundModular(v.outputs_bound_checked));
  };
  const summary = document.getElementById("native-topology-summary");
  if (summary && P.kind === "modular-controller") summary.hidden = true;
})(window);
