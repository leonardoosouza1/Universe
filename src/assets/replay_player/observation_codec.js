/* Decoding of the packed observation stream (see src/replay/player_observation.rs). */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ObservationCodec = api;
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";
  const ROWS = 14, COLS = 126, TOTAL = ROWS * COLS;

  function base64ToBytes(text) {
    if (typeof atob === "function") {
      const raw = atob(text), out = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(text, "base64"));
  }
  function varint(bytes, cursor) {
    let value = 0, scale = 1;
    for (let k = 0; k < 10; k++) {
      if (cursor.at >= bytes.length) throw new Error("truncated retina stream");
      const b = bytes[cursor.at++];
      value += (b & 0x7f) * scale;
      if (!(b & 0x80)) return value;
      scale *= 128;
    }
    throw new Error("bad varint");
  }
  function unzigzag(v) { return v % 2 === 0 ? v / 2 : -(v + 1) / 2; }
  function predict(dist, i) {
    const row = Math.floor(i / COLS), col = i % COLS;
    if (col === 0) return row === 0 ? 0 : dist[i - COLS];
    if (col === 1) return dist[i - 1];
    return 2 * dist[i - 1] - dist[i - 2];
  }
  /** Returns {material: Uint8Array(1764), distanceMm: Float64Array(1764)} — exact. */
  function decodeRetina(bytes, start = 0, end = bytes.length) {
    const view = bytes.subarray(start, end), cursor = { at: 0 };
    const material = new Uint8Array(TOTAL), dist = new Float64Array(TOTAL);
    let n = 0;
    while (n < TOTAL) {
      const run = varint(view, cursor), m = view[cursor.at++];
      if (run === 0 || n + run > TOTAL || m === undefined) throw new Error("bad material run");
      material.fill(m, n, n + run); n += run;
    }
    n = 0;
    while (n < TOTAL) {
      const run = varint(view, cursor), r = unzigzag(varint(view, cursor));
      if (run === 0 || n + run > TOTAL) throw new Error("bad distance run");
      for (let k = 0; k < run; k++, n++) dist[n] = predict(dist, n) + r;
    }
    if (cursor.at !== view.length) throw new Error("trailing retina bytes");
    return { material, distanceMm: dist };
  }
  /** Index of the last row with row.tick <= tick, or -1. Rows sorted by tick. */
  function latestIndex(rows, tick) {
    let lo = 0, hi = rows.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (rows[mid].tick <= tick) lo = mid + 1; else hi = mid; }
    return lo - 1;
  }
  /** Stage array k of sample s: {scale, values:Float64Array} or null when unrecorded. */
  function stageValues(bytes, stage, sample) {
    if (!Number.isInteger(stage.offset)) return null;
    const stride = 4 + stage.len, at = stage.offset + sample * stride;
    const scale = new DataView(bytes.buffer, bytes.byteOffset + at, 4).getFloat32(0, true);
    if (Number.isNaN(scale)) return null;
    const values = new Float64Array(stage.len);
    for (let i = 0; i < stage.len; i++) {
      const q = bytes[at + 4 + i], signed = q > 127 ? q - 256 : q;
      values[i] = signed / 127 * scale;
    }
    return { scale, values };
  }
  function waveValues(bytes, wave, sample) {
    const out = new Int8Array(wave.len), at = wave.offset + sample * wave.len;
    for (let i = 0; i < wave.len; i++) { const q = bytes[at + i]; out[i] = q > 127 ? q - 256 : q; }
    return out;
  }
  return { ROWS, COLS, TOTAL, base64ToBytes, decodeRetina, latestIndex, stageValues, waveValues, unzigzag };
});
