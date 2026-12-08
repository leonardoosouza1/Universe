/* node src/assets/replay_player/brain_net_model.test.js */
"use strict";
const assert = require("assert");
const NM = require("./brain_net_model.js");

let seed = 12345;
const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
const b64 = (arr) => Buffer.from(new Float32Array(arr).buffer).toString("base64");
function blobOf(i8Rows, f32Rows) {
  const parts = [], i8 = Buffer.from(Int8Array.from(i8Rows.flat()).buffer);
  const f32 = Buffer.alloc(f32Rows.flat().length * 4);
  f32Rows.flat().forEach((v, i) => f32.writeFloatLE(v, i * 4));
  parts.push(i8, f32);
  return { bytes: new Uint8Array(Buffer.concat(parts)), i8Len: i8.length };
}
let checks = 0;
const close = (a, b, tol, what) => { assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`); checks++; };

// ── native ──
{
  const w1 = Array.from({ length: 96 * 192 }, rand), w2 = Array.from({ length: 48 * 96 }, rand);
  const wave = Int8Array.from({ length: 192 }, () => Math.round(rand() * 250));
  const x = Array.from(wave);
  const l1m = Array.from({ length: 96 }, (_, j) => x.reduce((s, v, i) => s + Math.fround(w1[j * 192 + i]) * v, 0) / 127);
  const a = l1m.map((v) => Math.max(-127, Math.min(127, Math.trunc(Math.tanh(v) * 127))));
  const std = 0.8, gain = 2;
  const l2m = Array.from({ length: 48 }, (_, q) => a.reduce((s, v, j) => s + Math.fround(w2[q * 96 + j]) * v, 0) / 127);
  const fin = [0, 1, 2].map((q) => Math.tanh(l2m[q] / std * gain));
  const { bytes, i8Len } = blobOf([a, a.map(() => 0)], [[...fin, 1, std], [NaN, NaN, NaN, 0, NaN]]);
  const brain = { net: { kind: "native", l1: b64(w1), l2: b64(w2), l2_activation: new Array(48).fill(0), activation_off: false, out_gain: gain, out_beta: 0 },
    net_samples: { i8: { offset: 0, stride: 96 }, f32: { offset: i8Len, stride: 5 }, cfc_live: new Array(96).fill(false), cfc_shipped: false } };
  const model = NM.prepare(brain);
  const s = NM.sample(model, bytes, 0, wave);
  assert.ok(s.valid); checks++;
  for (let j = 0; j < 96; j++) close(s.l1m[j], l1m[j], 1e-9, `l1m ${j}`);
  for (let q = 0; q < 3; q++) {
    const t = NM.outputTerms(model, s, q);
    close(t.terms.reduce((acc, v) => acc + v.value, 0), t.sum, 1e-9, `terms sum to the L2 sum ${q}`);
    close(t.sum, l2m[q], 1e-9, `L2 sum ${q}`);
    close(s.outCheck[q], fin[q], 1e-6, `output recomputed ${q}`);
    const shares = NM.sensorShares(model, s, q).reduce((acc, v) => acc + v.value, 0);
    close(shares, t.sum, 1e-9, `sensor shares add up to the sum ${q}`);
  }
  const top = NM.top(NM.outputTerms(model, s, 1).terms, 5);
  assert.strictEqual(top.length, 5); checks++;
  for (let k = 1; k < top.length; k++) assert.ok(Math.abs(top[k - 1].value) >= Math.abs(top[k].value)); checks++;
  // a channel's outgoing terms are w1[j,ch] * x / 127
  const out = NM.sensorTargets(model, s, 7);
  close(out[3].value, Math.fround(w1[3 * 192 + 7]) * wave[7] / 127, 1e-12, "sensor target term");
  // invalid sample is flagged
  assert.strictEqual(NM.sample(model, bytes, 1, wave).valid, false); checks++;
}

// ── modular ──
{
  const inputs = [3, 10, 65, 100], K = inputs.length, W = 5, mi = K + W;
  const w_in = Array.from({ length: W * K }, rand), w_rec = Array.from({ length: W * W }, rand);
  const M = Array.from({ length: 3 * mi }, rand), mb = [0.1, -0.2, 0.05];
  const wave = new Int8Array(192); inputs.forEach((c, i) => { wave[c] = (i + 1) * 30 - 70; });
  const h = Array.from({ length: W }, () => rand());
  const z = [...inputs.map((c) => wave[c] / 127), ...h];
  const sums = [0, 1, 2].map((q) => z.reduce((s, v, j) => s + Math.fround(M[q * mi + j]) * v, mb[q]));
  const fin = sums.map(Math.tanh);
  const withState = [...fin, 1, NaN, ...h], without = [...fin, 1, NaN, ...h.map(() => NaN)];
  const { bytes } = blobOf([], [withState, without]);
  const brain = { net: { kind: "modular", inputs, motor_in: mi, motor: b64(M), motor_bias: mb, state_len: W,
    layers: [{ kind: "liquid", width: W, in_dim: K, tau_lo: 1, tau_hi: 8, state_off: 0, w_in: b64(w_in), w_rec: b64(w_rec), bias: new Array(W).fill(0), tau: new Array(W).fill(2) }] },
    net_samples: { i8: { offset: 0, stride: 0 }, f32: { offset: 0, stride: 5 + W }, state_samples: 1 } };
  const model = NM.prepare(brain);
  const s0 = NM.sample(model, bytes, 0, wave);
  assert.ok(s0.hasState); checks++;
  for (let q = 0; q < 3; q++) {
    const t = NM.outputTerms(model, s0, q);
    close(t.terms.reduce((acc, v) => acc + v.value, 0) + t.bias, t.sum, 1e-6, `modular terms + bias = sum ${q}`);
    close(s0.outCheck[q], fin[q], 1e-6, `modular output ${q}`);
    assert.strictEqual(t.residual, null); checks++;
  }
  const s1 = NM.sample(model, bytes, 1, wave);
  assert.ok(!s1.hasState); checks++;
  for (let q = 0; q < 3; q++) {
    const t = NM.outputTerms(model, s1, q);
    const layer = h.reduce((acc, v, n) => acc + Math.fround(M[q * mi + K + n]) * v, 0);
    close(t.residual.value, layer, 1e-5, `deduced layer total ${q}`);
    assert.strictEqual(t.terms.length, K); checks++;
  }
  // a sensor reaches the outputs directly and every layer neuron
  const targets = NM.sensorTargets(model, s0, 65);
  assert.strictEqual(targets.length, 3 + W); checks++;
  close(targets[0].value, Math.fround(M[0 * mi + 2]) * wave[65] / 127, 1e-12, "direct sensor term");
  assert.strictEqual(NM.sensorTargets(model, s0, 11).length, 0); checks++;
  close(NM.hiddenInputs(model, s0, 2)[1].value, Math.fround(w_in[2 * K + 1]) * z[1], 1e-12, "layer input term");
  assert.strictEqual(NM.hiddenTargets(model, s1, 0).length, 0); checks++;
}
assert.strictEqual(NM.prepare({}), null); checks++;
console.log(`brain_net_model.test.js: ${checks} checks passed`);
