"use strict";
// Run with: node src/assets/replay_player/observation_codec.test.js
const assert = require("node:assert/strict");
const codec = require("./observation_codec.js");

// Golden stream produced by encode_retina in player_observation.rs
// (test retina_stream_matches_the_golden_bytes_used_by_the_javascript_test):
// every pixel is Road (1) at 1000 mm.
const golden = new Uint8Array([0xe4, 0x0d, 0x01, 0x01, 0xd0, 0x0f, 0xe3, 0x0d, 0x00]);
const flat = codec.decodeRetina(golden);
assert.equal(flat.material.length, 1764);
assert.ok(flat.material.every((m) => m === 1));
assert.ok(flat.distanceMm.every((d) => d === 1000));

// Same stream embedded in a larger buffer at an offset.
const padded = new Uint8Array([9, 9, ...golden, 7]);
assert.equal(codec.decodeRetina(padded, 2, 2 + golden.length).distanceMm[1763], 1000);

// Second-order prediction: a row whose distance rises 10 mm per column, two materials.
// material runs: 63 x Wall(2), 1701 x Road(1); distance: pixel 0 = 5000 (zigzag 10000),
// pixel 1 = 5010 (residual +10 vs left), then residual 0 to the end of row 0 (cols 2..125),
// row 1 col 0 predicted from above (5000) etc. — encode the residual sequence directly.
function encode(material, dist) {
  const out = [];
  const put = (v) => { while (v >= 128) { out.push((v % 128) | 128); v = Math.floor(v / 128); } out.push(v); };
  const zz = (v) => (v >= 0 ? 2 * v : -2 * v - 1);
  for (let i = 0; i < 1764;) { let j = i; while (j < 1764 && material[j] === material[i]) j++; put(j - i); out.push(material[i]); i = j; }
  const pred = (d, i) => { const r = Math.floor(i / 126), c = i % 126; return c === 0 ? (r === 0 ? 0 : d[i - 126]) : c === 1 ? d[i - 1] : 2 * d[i - 1] - d[i - 2]; };
  const res = dist.map((d, i) => zz(d - pred(dist, i)));
  for (let i = 0; i < 1764;) { let j = i; while (j < 1764 && res[j] === res[i]) j++; put(j - i); put(res[i]); i = j; }
  return new Uint8Array(out);
}
const material = Array.from({ length: 1764 }, (_, i) => (i % 126 < 63 ? 2 : 1));
const dist = Array.from({ length: 1764 }, (_, i) => 5000 + (i % 126) * 10 + Math.floor(i / 126) * 3 + ((i * 7919) % 13));
const decoded = codec.decodeRetina(encode(material, dist));
assert.deepEqual(Array.from(decoded.material), material);
assert.deepEqual(Array.from(decoded.distanceMm), dist);

// Malformed streams are rejected rather than drawn.
assert.throws(() => codec.decodeRetina(golden.subarray(0, 8)));
assert.throws(() => codec.decodeRetina(new Uint8Array([...golden, 0])));
assert.throws(() => codec.decodeRetina(new Uint8Array([0x00, 0x01])));

// Last snapshot at or before the playback tick (no interpolation, no look-ahead).
const rows = [{ tick: 16 }, { tick: 32 }, { tick: 48 }];
assert.equal(codec.latestIndex(rows, 0), -1);
assert.equal(codec.latestIndex(rows, 15), -1);
assert.equal(codec.latestIndex(rows, 16), 0);
assert.equal(codec.latestIndex(rows, 31), 0);
assert.equal(codec.latestIndex(rows, 32), 1);
assert.equal(codec.latestIndex(rows, 47), 1);
assert.equal(codec.latestIndex(rows, 1e9), 2);
assert.equal(codec.latestIndex([], 5), -1);

// Stage quantisation: f32 scale then i8 codes; NaN scale = not recorded.
const stageBytes = new Uint8Array(2 * (4 + 3));
new DataView(stageBytes.buffer).setFloat32(0, 2, true);
stageBytes.set([127, 0, 0x81], 4); // +127, 0, -127
new DataView(stageBytes.buffer).setFloat32(7, NaN, true);
const stage = { offset: 0, len: 3 };
assert.deepEqual(Array.from(codec.stageValues(stageBytes, stage, 0).values), [2, 0, -2]);
assert.equal(codec.stageValues(stageBytes, stage, 1), null);
assert.equal(codec.stageValues(stageBytes, { len: 3 }, 0), null);

// Wave codes are signed bytes.
assert.deepEqual(Array.from(codec.waveValues(new Uint8Array([1, 255, 128, 127]), { offset: 0, len: 2 }, 1)), [-128, 127]);
assert.equal(codec.unzigzag(2000), 1000);
assert.deepEqual(Array.from(codec.base64ToBytes("Zm9vYmFy")), [102, 111, 111, 98, 97, 114]);
console.log("observation_codec.test.js: all assertions passed");
