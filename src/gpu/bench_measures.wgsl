// carro-vivo bench measures v1 (#274, M7). One row of counters per car, GPU resident.
// `reset` runs once after birth (first resident tick, before any pass of that tick);
// `accumulate` runs every tick AFTER the organism post pass, so the car's own
// basal/motion payment of this tick (body 51/52) and its alive flag are final.
// A car is counted for a tick when it was alive at the start of that tick: the tick
// it dies in still counts (it moved and paid while alive); later ticks do not.
struct Params {
  n: u32,
  tick: u32,
  cells_x: u32,
  cells_z: u32,
  cell_m: f32,
  words: u32,
  _a: u32,
  _b: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> physics_in: array<f32>;
@group(0) @binding(2) var<storage, read> physics_out: array<f32>;
@group(0) @binding(3) var<storage, read> body: array<f32>;
@group(0) @binding(4) var<storage, read> street: array<u32>;
@group(0) @binding(5) var<storage, read_write> visited: array<u32>;
@group(0) @binding(6) var<storage, read_write> counters: array<f32>;

const PI: u32 = 92u;
const PO: u32 = 56u;
const BS: u32 = 128u;
const CS: u32 = 16u;
// Counter slots (bench_measures.rs mirrors these names).
const C_CELLS: u32 = 0u;
const C_TICKS: u32 = 1u;
const C_ALIVE_TICKS: u32 = 2u;
const C_REVERSE: u32 = 3u;
const C_BRAKE: u32 = 4u;
const C_IMPACT: u32 = 5u;
const C_COLLISION_J: u32 = 6u;
const C_BASAL_J: u32 = 7u;
const C_MOTION_J: u32 = 8u;
const C_ODOMETER_M: u32 = 9u;
const C_INTEGRITY_START: u32 = 10u;
const C_DEATH_TICK: u32 = 11u;
const C_CONTACT: u32 = 12u;
const C_BIRTH_CELL: u32 = 13u;
// Review HIGH-1: U earned in reverse gear and metres driven in reverse, reported apart.
// A cell first entered while reversing still counts in C_CELLS (U is unchanged).
const C_REVERSE_CELLS: u32 = 14u;
const C_REVERSE_ODOMETER_M: u32 = 15u;

// Street-cell index of a world position, or -1 when outside the map or not a street.
fn street_cell(x: f32, z: f32) -> i32 {
  let fx = floor(x / p.cell_m);
  let fz = floor(z / p.cell_m);
  if (fx < 0.0 || fz < 0.0 || fx >= f32(p.cells_x) || fz >= f32(p.cells_z)) { return -1; }
  let cell = u32(fz) * p.cells_x + u32(fx);
  if ((street[cell / 32u] & (1u << (cell % 32u))) == 0u) { return -1; }
  return i32(cell);
}

@compute @workgroup_size(64)
fn reset(@builtin(global_invocation_id) id: vec3<u32>) {
  let b = id.x;
  if (b >= p.n) { return; }
  for (var w = 0u; w < p.words; w++) { visited[b * p.words + w] = 0u; }
  let c = b * CS;
  for (var k = 0u; k < CS; k++) { counters[c + k] = 0.0; }
  counters[c + C_INTEGRITY_START] = body[b * BS + 8u];
  counters[c + C_DEATH_TICK] = -1.0;
  // The birth cell is already "visited" at birth: a parked car scores U = 0.
  let cell = street_cell(physics_in[b * PI + 36u], physics_in[b * PI + 38u]);
  counters[c + C_BIRTH_CELL] = f32(cell);
  if (cell >= 0) {
    let u = u32(cell);
    visited[b * p.words + u / 32u] |= 1u << (u % 32u);
  }
}

@compute @workgroup_size(64)
fn accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
  let b = id.x;
  if (b >= p.n) { return; }
  let c = b * CS;
  let i = b * PI;
  let o = b * PO;
  let s = b * BS;
  counters[c + C_TICKS] += 1.0;
  if (counters[c + C_DEATH_TICK] >= 0.0) { return; }
  if (body[s + 29u] < 0.5) { counters[c + C_DEATH_TICK] = f32(p.tick); }
  counters[c + C_ALIVE_TICKS] += 1.0;
  let reversing = bitcast<u32>(physics_in[i + 55u]) == 0u;
  if (reversing) { counters[c + C_REVERSE] += 1.0; }
  if (clamp(physics_in[i + 52u], 0.0, 1.0) > 0.05) { counters[c + C_BRAKE] += 1.0; }
  if (max(0.0, physics_out[o + 47u]) > 0.0) { counters[c + C_IMPACT] += 1.0; }
  if (u32(max(physics_out[o + 39u], 0.0)) != 0u) { counters[c + C_CONTACT] += 1.0; }
  counters[c + C_COLLISION_J] += max(0.0, physics_out[o + 55u]);
  counters[c + C_BASAL_J] += body[s + 51u];
  counters[c + C_MOTION_J] += body[s + 52u];
  let x = physics_out[o + 36u];
  let z = physics_out[o + 38u];
  let step = length(vec2<f32>(x - physics_in[i + 36u], z - physics_in[i + 38u]));
  counters[c + C_ODOMETER_M] += step;
  if (reversing) { counters[c + C_REVERSE_ODOMETER_M] += step; }
  let cell = street_cell(x, z);
  if (cell >= 0) {
    let u = u32(cell);
    let word = b * p.words + u / 32u;
    let bit = 1u << (u % 32u);
    if ((visited[word] & bit) == 0u) {
      visited[word] |= bit;
      counters[c + C_CELLS] += 1.0;
      if (reversing) { counters[c + C_REVERSE_CELLS] += 1.0; }
    }
  }
}
