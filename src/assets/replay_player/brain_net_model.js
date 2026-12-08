/* Arithmetic of the drawn network (visor "Cérebro" view). Pure: no DOM.
   Data: brain.net (weights, src/replay/player_network.rs) + brain.net_samples (exact
   per-sample values in the observation blob).
   Native brain (gpu/brain.wgsl): L1 input x_i = wave code (CfC bypassed) or
   trunc(tanh(cfc_i) * 127); l1m_j = sum_i w1[j,i] x_i / 127; emission a_j = recorded
   l1_to_l2 code; L2 sum s_k = sum_j w2[k,j] a_j / 127; output k = act(s_k / std * gain).
   Every term w2[k,j] a_j / 127 is exact; a sensor's share of a term is split in
   proportion to what that sensor added to l1m_j (an estimate, labelled as such).
   Modular brain (gpu/modular.wgsl): z = [wave[inputs] / 127, h]; output k =
   tanh(b_k + sum_j M[k,j] z_j). With h unrecorded the layer's total is
   atanh(output) - b_k - sum(sensor terms), exact up to float rounding unless the output
   is saturated. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.BrainNetModel = api;
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";
  const L1 = 96, L2 = 48, WAVE = 192;

  function b64Bytes(text) {
    if (typeof atob === "function") {
      const raw = atob(text), out = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(text, "base64"));
  }
  function f32(text) {
    const bytes = b64Bytes(text || ""), view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(bytes.length >> 2);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  function activation(id, x) { return id === 1 ? Math.max(0, x) : id === 2 ? x : id === 3 ? (x > 0 ? x : 0.01 * x) : Math.tanh(x); }
  const clamp1 = (v) => Math.max(-1, Math.min(1, v));
  const inverseTanh = (v) => Math.atanh(Math.max(-0.9999999, Math.min(0.9999999, v)));

  /** Decodes the weights once. Returns null when the page has no network data. */
  function prepare(brain) {
    const net = brain && brain.net, ns = brain && brain.net_samples;
    if (!net || !ns) return null;
    if (net.kind === "native") {
      const w1 = f32(net.l1), w2 = f32(net.l2);
      if (w1.length !== L1 * WAVE || w2.length !== L2 * L1) return null;
      const act = (net.l2_activation || []).map((v) => (net.activation_off ? 0 : v | 0));
      return { kind: "native", w1, w2, act, gain: Number.isFinite(net.out_gain) ? net.out_gain : null,
        beta: net.out_beta || 0, ns, cfcLive: ns.cfc_live || [], cfcShipped: !!ns.cfc_shipped };
    }
    if (net.kind === "modular") {
      const layers = net.layers.map((l) => ({ ...l, w_in: f32(l.w_in), w_rec: f32(l.w_rec) }));
      return { kind: "modular", inputs: net.inputs, layers, mi: net.motor_in, M: f32(net.motor), mb: net.motor_bias,
        stateLen: net.state_len, ns };
    }
    return null;
  }

  function readF32(bytes, at) { return new DataView(bytes.buffer, bytes.byteOffset + at, 4).getFloat32(0, true); }

  /** Exact values of sample k plus everything recomputed from them. `wave` = Int8Array(192). */
  function sample(model, bytes, k, wave) {
    const ns = model.ns, fAt = ns.f32.offset + k * ns.f32.stride * 4;
    const fin = [0, 1, 2].map((i) => readF32(bytes, fAt + i * 4));
    const valid = readF32(bytes, fAt + 12) === 1;
    if (model.kind === "native") {
      const std = readF32(bytes, fAt + 16);
      const a = new Int8Array(L1), at = ns.i8.offset + k * ns.i8.stride;
      for (let j = 0; j < L1; j++) { const q = bytes[at + j]; a[j] = q > 127 ? q - 256 : q; }
      const x = new Float64Array(WAVE);
      for (let i = 0; i < WAVE; i++) {
        if (i < L1 && model.cfcLive[i] && model.cfcShipped) {
          const s = readF32(bytes, fAt + (5 + i) * 4);
          x[i] = Math.trunc(Math.max(-127, Math.min(127, Math.tanh(s) * 127)));
        } else x[i] = wave[i];
      }
      const l1m = new Float64Array(L1);
      for (let j = 0; j < L1; j++) { let s = 0; for (let i = 0; i < WAVE; i++) s += model.w1[j * WAVE + i] * x[i]; l1m[j] = s / 127; }
      const l2m = new Float64Array(L2), l2out = new Float64Array(L2);
      for (let q = 0; q < L2; q++) {
        let s = 0; for (let j = 0; j < L1; j++) s += model.w2[q * L1 + j] * a[j];
        l2m[q] = s / 127;
        l2out[q] = model.gain === null || !Number.isFinite(std) ? NaN : clamp1(activation(model.act[q] || 0, l2m[q] / std * model.gain));
      }
      const outCheck = [0, 1, 2].map((q) => (model.beta ? NaN : l2out[q]));
      return { kind: "native", valid, fin, std, a, x, l1m, l2m, l2out, outCheck };
    }
    const K = model.inputs.length;
    const z = new Float64Array(K + model.stateLen);
    for (let i = 0; i < K; i++) z[i] = wave[model.inputs[i]] / 127;
    let hasState = true;
    for (let n = 0; n < model.stateLen; n++) { const v = readF32(bytes, fAt + (5 + n) * 4); z[K + n] = v; if (!Number.isFinite(v)) hasState = false; }
    const sums = [0, 1, 2].map((q) => { let s = model.mb[q]; for (let j = 0; j < model.mi; j++) s += model.M[q * model.mi + j] * z[j]; return s; });
    const outCheck = hasState ? sums.map((s) => Math.tanh(Math.max(-15, Math.min(15, s)))) : [NaN, NaN, NaN];
    return { kind: "modular", valid, fin, z, K, hasState, sums, outCheck };
  }

  function top(terms, n) { return terms.filter((t) => t.value !== 0 && Number.isFinite(t.value)).sort((p, q) => Math.abs(q.value) - Math.abs(p.value)).slice(0, n); }

  /** Terms of the sum that enters output q. Each term: {node, value, weight, activity}. */
  function outputTerms(model, s, q) {
    if (model.kind === "native") {
      const terms = [];
      for (let j = 0; j < L1; j++) terms.push({ node: { layer: "h", i: j }, value: model.w2[q * L1 + j] * s.a[j] / 127, weight: model.w2[q * L1 + j], activity: s.a[j] / 127 });
      return { terms, sum: s.l2m[q], bias: 0 };
    }
    const terms = [];
    for (let j = 0; j < s.K; j++) terms.push({ node: { layer: "s", i: model.inputs[j] }, value: model.M[q * model.mi + j] * s.z[j], weight: model.M[q * model.mi + j], activity: s.z[j] });
    let residual = null;
    if (s.hasState) {
      for (let n = 0; n < model.stateLen; n++) terms.push({ node: { layer: "h", i: n }, value: model.M[q * model.mi + s.K + n] * s.z[s.K + n], weight: model.M[q * model.mi + s.K + n], activity: s.z[s.K + n] });
    } else if (Number.isFinite(s.fin[q])) {
      const sensors = terms.reduce((acc, t) => acc + t.value, 0);
      const saturated = Math.abs(s.fin[q]) >= 0.999999;
      residual = { value: inverseTanh(s.fin[q]) - model.mb[q] - sensors, saturated };
    }
    const sum = s.hasState ? s.sums[q] : inverseTanh(s.fin[q]);
    return { terms, sum, bias: model.mb[q], residual };
  }

  /** Native only: sensor i's share of output q, split through L1 in proportion. */
  function sensorShares(model, s, q) {
    const share = new Float64Array(WAVE);
    for (let j = 0; j < L1; j++) {
      const term = model.w2[q * L1 + j] * s.a[j] / 127;
      if (term === 0 || Math.abs(s.l1m[j]) < 1e-12) continue;
      for (let i = 0; i < WAVE; i++) share[i] += term * (model.w1[j * WAVE + i] * s.x[i] / 127) / s.l1m[j];
    }
    return Array.from(share, (value, i) => ({ node: { layer: "s", i }, value }));
  }

  /** Terms entering hidden neuron n (native L1 or modular layer neuron, feed-forward part). */
  function hiddenInputs(model, s, n) {
    if (model.kind === "native") {
      return Array.from({ length: WAVE }, (_, i) => ({ node: { layer: "s", i }, value: model.w1[n * WAVE + i] * s.x[i] / 127, weight: model.w1[n * WAVE + i], activity: s.x[i] / 127 }));
    }
    const { l, m } = locate(model, n), ly = model.layers[l];
    const out = [];
    for (let j = 0; j < ly.in_dim; j++) {
      const node = j < s.K ? { layer: "s", i: model.inputs[j] } : { layer: "h", i: j - s.K };
      out.push({ node, value: ly.w_in[m * ly.in_dim + j] * s.z[j], weight: ly.w_in[m * ly.in_dim + j], activity: s.z[j] });
    }
    return out;
  }
  function locate(model, n) {
    for (let l = 0; l < model.layers.length; l++) { const ly = model.layers[l]; if (n < ly.state_off + ly.width) return { l, m: n - ly.state_off }; }
    return { l: model.layers.length - 1, m: 0 };
  }

  /** Where sensor (wave channel) ch goes now: terms into hidden neurons and outputs. */
  function sensorTargets(model, s, ch) {
    const out = [];
    if (model.kind === "native") {
      for (let j = 0; j < L1; j++) out.push({ node: { layer: "h", i: j }, value: model.w1[j * WAVE + ch] * s.x[ch] / 127, weight: model.w1[j * WAVE + ch], activity: s.x[ch] / 127 });
      return out;
    }
    const j = model.inputs.indexOf(ch);
    if (j < 0) return out;
    for (let q = 0; q < 3; q++) out.push({ node: { layer: "o", i: q }, value: model.M[q * model.mi + j] * s.z[j], weight: model.M[q * model.mi + j], activity: s.z[j] });
    for (const ly of model.layers) for (let m = 0; m < ly.width; m++) out.push({ node: { layer: "h", i: ly.state_off + m }, value: ly.w_in[m * ly.in_dim + j] * s.z[j], weight: ly.w_in[m * ly.in_dim + j], activity: s.z[j] });
    return out;
  }

  /** Where hidden neuron n goes now (native: into the 48 L2 neurons; modular: outputs). */
  function hiddenTargets(model, s, n) {
    if (model.kind === "native") return Array.from({ length: L2 }, (_, q) => ({ node: q < 3 ? { layer: "o", i: q } : { layer: "l2", i: q }, value: model.w2[q * L1 + n] * s.a[n] / 127, weight: model.w2[q * L1 + n], activity: s.a[n] / 127 }));
    if (!s.hasState) return [];
    return [0, 1, 2].map((q) => ({ node: { layer: "o", i: q }, value: model.M[q * model.mi + s.K + n] * s.z[s.K + n], weight: model.M[q * model.mi + s.K + n], activity: s.z[s.K + n] }));
  }

  return { L1, L2, WAVE, prepare, sample, outputTerms, sensorShares, hiddenInputs, sensorTargets, hiddenTargets, top, activation, f32 };
});
