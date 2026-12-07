// Race-v1 host sensors on the GPU (gputick S5). Ports the per-being prep of
// `gpu_evolve::context::tick` (poses, wall probes, racing-line channels, curve horizons,
// proprioception, reverse probe, extra2, fuel body slot) and the derived values the S3/S4
// kernels used to receive from the host (speed, rpm excess, wall_close, fwd_dist).
// NOT bit-identical with the host (GPU division/sqrt/atan2 are not correctly rounded);
// the old host path stays behind `--host-sensors`.

struct SenseParams {
    n_beings: u32,
    phys_stride_words: u32,
    temporal_stride: u32,
    grid_size: u32,
    n_points: u32,           // racing-line points (closed: last == first); 0 = no line
    life_cap: u32,           // life_cap().max(1)
    body_on: u32,            // --interoception (tyre/engine body slots)
    fuel_tank_on: u32,       // FUEL_TANK > 0
    continuous: u32,         // continuous DDA wall probes (`wall_probes::sample`, default)
    _q0: u32, _q1: u32, _q2: u32,
    cell_size: f32,
    half_width: f32,         // racing_line.half_width.max(1)
    total_len: f32,
    line_half_width: f32,    // racing_line.half_width (offset clamps)
    off_pos: u32, off_fwd: u32, off_lat: u32, off_vel: u32,
    off_av_y: u32, off_wheels: u32, off_rpm: u32, off_max_rpm: u32,
    off_gear: u32, off_steer: u32, off_brake: u32, off_engine_temp: u32,
}

// Mirror of race_action.wgsl RaceIn (fields written here are marked).
struct RaceIn {
    alive_mask: u32, prev_steer: f32,
    speed: f32,          // written
    rpm_excess: f32,     // written
    rpm_high: u32,       // written
    wall_close: u32,     // written
    dano: f32, shift_cooldown: f32, shift_up_prev: f32,
    shift_down_prev: f32,
    rpm: f32,            // written
    max_rpm1: f32,       // written
    rev_remaining: f32, rev_lockout: f32,
    rev_failures: u32, rev_since: f32,
    fwd_dist: f32,       // written
    stagnation: u32, _p0: u32, _p1: u32,
}

// Host → GPU per being (8 words): values that live in the host state.
struct SenseIn {
    joy_tick: f32,
    joy_streak: f32,
    edge6: f32,
    edge7: f32,
    h0: f32,              // sensor curve horizons (sensor_curve_ranges)
    h1: f32,
    h2: f32,
    _p0: u32,
}

// GPU → host per being (4 words).
struct SenseOut {
    dist_l: f32,
    dist_r: f32,
    dist_f: f32,
    on_grass: u32,
}

@group(0) @binding(0) var<uniform> p: SenseParams;
@group(0) @binding(1) var<storage, read> phys: array<u32>;
@group(0) @binding(2) var<storage, read> sense_in: array<SenseIn>;
@group(0) @binding(3) var<storage, read> line: array<f32>;   // [pts xy][tangents xy][arc]
@group(0) @binding(4) var<storage, read> grid: array<u32>;
@group(0) @binding(5) var<storage, read> f64s: array<f64>;   // race_body f64 block
@group(0) @binding(6) var<storage, read_write> race_in: array<RaceIn>;
@group(0) @binding(7) var<storage, read_write> temporal: array<f32>;
@group(0) @binding(8) var<storage, read_write> poses_retina: array<f32>;
@group(0) @binding(9) var<storage, read_write> poses_percept: array<f32>;
@group(0) @binding(10) var<storage, read_write> sense_out: array<SenseOut>;

const F64_HEAD: u32 = 8u;
const F64_STRIDE: u32 = 16u;
const FRAC_PI_2: f32 = 1.57079632679489661923;

fn ph(i: u32, off: u32) -> f32 { return bitcast<f32>(phys[i * p.phys_stride_words + off]); }

fn voxel_at(wx: f32, wz: f32) -> u32 {
    let xi = i32(round_away(wx / p.cell_size));
    let zi = i32(round_away(wz / p.cell_size));
    let ng = i32(p.grid_size);
    if (xi >= 0 && xi < ng && zi >= 0 && zi < ng) {
        return grid[u32(zi) * p.grid_size + u32(xi)];
    }
    return 2u;
}
fn round_away(x: f32) -> f32 {
    let t = trunc(x);
    if (abs(x - t) >= 0.5) { return t + select(1.0, -1.0, x < 0.0); }
    return t;
}
fn rem_euclid(a: f32, b: f32) -> f32 {
    let r = a - b * trunc(a / b);
    return select(r, r + abs(b), r < 0.0);
}
fn pt(k: u32) -> vec2<f32> { return vec2<f32>(line[2u * k], line[2u * k + 1u]); }
fn tg(k: u32) -> vec2<f32> {
    let b = 2u * p.n_points;
    return vec2<f32>(line[b + 2u * k], line[b + 2u * k + 1u]);
}
fn arc(k: u32) -> f32 { return line[4u * p.n_points + k]; }
fn normalize_or_zero(v: vec2<f32>) -> vec2<f32> {
    let l = length(v);
    if (l > 0.0) {
        let r = 1.0 / l;
        if (r == r && r < 3.4e38) { return v * r; }
    }
    return vec2<f32>(0.0, 0.0);
}

struct Proj { seg: u32, t: f32, point: vec2<f32>, tangent: vec2<f32>, }

fn project_at(pos: vec2<f32>) -> Proj {
    var best = Proj(0u, 0.0, pt(0u), tg(0u));
    var best_d = 3.4e38;
    for (var i = 0u; i + 1u < p.n_points; i = i + 1u) {
        let a = pt(i);
        let ab = pt(i + 1u) - a;
        let len2 = max(dot(ab, ab), 1e-6);
        let t = clamp(dot(pos - a, ab) / len2, 0.0, 1.0);
        let q = a + ab * t;
        let dq = pos - q;
        let d = dot(dq, dq);
        if (d < best_d) {
            best_d = d;
            best = Proj(i, t, q, normalize_or_zero(ab));
        }
    }
    return best;
}
fn lateral_offset(pr: Proj, pos: vec2<f32>) -> f32 {
    let nl = vec2<f32>(-pr.tangent.y, pr.tangent.x);
    return clamp(dot(pos - pr.point, nl), -p.line_half_width, p.line_half_width);
}
fn lookahead_offset(pr: Proj, pos: vec2<f32>, s: f32) -> f32 {
    let i = pr.seg;
    let seg_len = max(arc(i + 1u) - arc(i), 1e-4);
    let s0 = arc(i) + pr.t * seg_len;
    let tgt = rem_euclid(s0 + s, max(p.total_len, 1e-4));
    var j = 0u;
    for (var k = 0u; k + 1u < p.n_points; k = k + 1u) {
        if (arc(k) <= tgt && tgt <= arc(k + 1u)) { j = k; break; }
    }
    let seg_l = max(arc(j + 1u) - arc(j), 1e-4);
    let u = clamp((tgt - arc(j)) / seg_l, 0.0, 1.0);
    let look = pt(j) + (pt(j + 1u) - pt(j)) * u;
    let tan = tg(j);
    let nl = vec2<f32>(-tan.y, tan.x);
    return clamp(dot(pos - look, nl), -p.line_half_width, p.line_half_width);
}
fn lookahead_heading(pr: Proj, forward_in: vec2<f32>, distance: f32) -> f32 {
    if (p.n_points < 2u || p.total_len <= 1e-4) { return 0.0; }
    let i = pr.seg;
    let seg_len = max(arc(i + 1u) - arc(i), 1e-4);
    let current = arc(i) + pr.t * seg_len;
    let tgt = rem_euclid(current + max(distance, 0.0), p.total_len);
    var cnt = 0u;
    for (var k = 0u; k < p.n_points; k = k + 1u) {
        if (arc(k) <= tgt) { cnt = cnt + 1u; }
    }
    let seg = min(select(0u, cnt - 1u, cnt > 0u), p.n_points - 2u);
    let tt = normalize_or_zero(pt(seg + 1u) - pt(seg));
    let fw = normalize_or_zero(forward_in);
    if (dot(tt, tt) < 1e-6 || dot(fw, fw) < 1e-6) { return 0.0; }
    let cross = fw.x * tt.y - fw.y * tt.x;
    let d = clamp(dot(fw, tt), -1.0, 1.0);
    return clamp(atan2(cross, d) / FRAC_PI_2, -1.0, 1.0);
}

// `wall_probes::distance`: DDA over the voxel grid, distance to the first wall cell (and
// hole cell when `holes`), capped at `horizon`. Axes written out (no dynamic indexing).
fn ray_distance(px: f32, pz: f32, dx: f32, dz: f32, horizon: f32, holes: bool) -> f32 {
    let mag = sqrt(dx * dx + dz * dz);
    if (mag <= 1e-6) { return horizon; }
    let rx = dx / mag;
    let rz = dz / mag;
    var cx = i32(round_away(px / p.cell_size));
    var cz = i32(round_away(pz / p.cell_size));
    if (obstacle(cx, cz, holes)) { return 0.0; }
    var sx = 0;
    var sz = 0;
    var nx = 3.4e38;
    var nz = 3.4e38;
    var ddx = 3.4e38;
    var ddz = 3.4e38;
    if (abs(rx) > 1e-6) {
        sx = select(-1, 1, rx > 0.0);
        let b = (f32(cx) + 0.5 * f32(sx)) * p.cell_size;
        nx = max((b - px) / rx, 0.0);
        ddx = p.cell_size / abs(rx);
    }
    if (abs(rz) > 1e-6) {
        sz = select(-1, 1, rz > 0.0);
        let b = (f32(cz) + 0.5 * f32(sz)) * p.cell_size;
        nz = max((b - pz) / rz, 0.0);
        ddz = p.cell_size / abs(rz);
    }
    let iters = 2u * p.grid_size + 2u;
    var result = horizon;
    for (var it = 0u; it < iters; it = it + 1u) {
        let crossing = min(nx, nz);
        if (crossing > horizon) { result = horizon; break; }
        let hit_x = nx == crossing;
        let hit_z = nz == crossing;
        if (hit_x) { cx = cx + sx; nx = nx + ddx; }
        if (hit_z) { cz = cz + sz; nz = nz + ddz; }
        if (obstacle(cx, cz, holes)) { result = crossing; break; }
    }
    return result;
}
fn obstacle(cx: i32, cz: i32, holes: bool) -> bool {
    let ng = i32(p.grid_size);
    if (cx < 0 || cx >= ng || cz < 0 || cz >= ng) { return true; }
    let v = grid[u32(cz) * p.grid_size + u32(cx)];
    return v == 2u || (holes && v == 3u);
}

fn pos_of(i: u32) -> vec2<f32> { return vec2<f32>(ph(i, p.off_pos), ph(i, p.off_pos + 2u)); }

// Pass 1: poses, wall probes, reverse probe, grass voxel.
@compute @workgroup_size(64)
fn sense_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let px = ph(i, p.off_pos);
    let py = ph(i, p.off_pos + 1u);
    let pz = ph(i, p.off_pos + 2u);
    let fx = ph(i, p.off_fwd);
    let fz = ph(i, p.off_fwd + 2u);
    let lx = ph(i, p.off_lat);
    let lz = ph(i, p.off_lat + 2u);
    let pb = i * 8u;
    poses_retina[pb] = px; poses_retina[pb + 1u] = py; poses_retina[pb + 2u] = pz; poses_retina[pb + 3u] = 0.0;
    poses_retina[pb + 4u] = fx; poses_retina[pb + 5u] = fz; poses_retina[pb + 6u] = lx; poses_retina[pb + 7u] = lz;
    poses_percept[pb] = px; poses_percept[pb + 1u] = py; poses_percept[pb + 2u] = pz; poses_percept[pb + 3u] = 0.0;
    poses_percept[pb + 4u] = fx; poses_percept[pb + 5u] = fz; poses_percept[pb + 6u] = lx; poses_percept[pb + 7u] = lz;
    var dist_l = 40.0;
    var dist_r = 40.0;
    var dist_f = 50.0;
    if (p.continuous != 0u) {
        dist_l = ray_distance(px, pz, fz, -fx, 40.0, false);
        dist_r = ray_distance(px, pz, -fz, fx, 40.0, false);
        dist_f = ray_distance(px, pz, fx, fz, 50.0, true);
    } else {
        let perp_x = -fz;
        let perp_z = fx;
        var found_l = false;
        var found_r = false;
        for (var k = 0u; k < 10u; k = k + 1u) {
            var sd = 1.0;
            switch k {
                case 0u: { sd = 1.0; } case 1u: { sd = 3.0; } case 2u: { sd = 6.0; } case 3u: { sd = 9.0; }
                case 4u: { sd = 12.0; } case 5u: { sd = 16.0; } case 6u: { sd = 20.0; } case 7u: { sd = 26.0; }
                case 8u: { sd = 33.0; } default: { sd = 40.0; }
            }
            if (!found_l && voxel_at(px - perp_x * sd, pz - perp_z * sd) == 2u) { dist_l = sd; found_l = true; }
            if (!found_r && voxel_at(px + perp_x * sd, pz + perp_z * sd) == 2u) { dist_r = sd; found_r = true; }
        }
        var found_f = false;
        for (var k = 1u; k <= 10u; k = k + 1u) {
            let sd = 3.0 * f32(k);
            let v = voxel_at(px + fx * sd, pz + fz * sd);
            if (!found_f && (v == 2u || v == 3u)) { dist_f = sd; found_f = true; }
        }
    }
    var fwd_dist = 30.0;
    var found = false;
    for (var k = 1u; k <= 10u; k = k + 1u) {
        let sd = f32(k);
        let v = voxel_at(px + fx * sd, pz + fz * sd);
        if (!found && (v == 2u || v == 3u)) { fwd_dist = sd; found = true; }
    }
    let tb = i * p.temporal_stride;
    temporal[tb + 16u] = dist_l;
    temporal[tb + 17u] = dist_r;
    temporal[tb + 18u] = dist_f;
    var ri = race_in[i];
    ri.wall_close = select(0u, 1u, min(dist_f, min(dist_l, dist_r)) < 3.0);
    ri.fwd_dist = fwd_dist;
    race_in[i] = ri;
    sense_out[i] = SenseOut(dist_l, dist_r, dist_f, select(0u, 1u, voxel_at(px, pz) == 0u));
}

// Pass 2: racing-line channels, curve horizons and the curvature risk (temporal 28).
@compute @workgroup_size(64)
fn sense_line(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let tb = i * p.temporal_stride;
    for (var k = 0u; k < 6u; k = k + 1u) { temporal[tb + 10u + k] = 0.0; }
    for (var k = 0u; k < 7u; k = k + 1u) { temporal[tb + 66u + k] = 0.0; }
    temporal[tb + 28u] = 0.0;
    if (p.n_points < 2u) { return; }
    let si = sense_in[i];
    let pos2 = pos_of(i);
    let pr = project_at(pos2);
    let hw = p.half_width;
    let dl = temporal[tb + 16u];
    let dr = temporal[tb + 17u];
    let df = temporal[tb + 18u];
    temporal[tb + 10u] = clamp(lateral_offset(pr, pos2) / hw, -1.0, 1.0);
    temporal[tb + 12u] = clamp(lookahead_offset(pr, pos2, 5.0) / hw, -1.0, 1.0);
    temporal[tb + 13u] = clamp(df / (hw * 3.0), 0.0, 1.0);
    temporal[tb + 14u] = clamp((dl + dr) / (hw * 4.0), 0.0, 1.0);
    temporal[tb + 15u] = clamp(min(dl, dr) / (hw * 1.5), 0.0, 1.0);
    temporal[tb + 66u] = lookahead_heading(pr, pr.tangent, si.h0);
    temporal[tb + 67u] = lookahead_heading(pr, pr.tangent, si.h1);
    temporal[tb + 68u] = lookahead_heading(pr, pr.tangent, si.h2);
    temporal[tb + 69u] = lookahead_heading(pr, pr.tangent, 350.0);
    temporal[tb + 70u] = lookahead_heading(pr, pr.tangent, 200.0);
    temporal[tb + 71u] = lookahead_heading(pr, pr.tangent, 275.0);
    temporal[tb + 72u] = lookahead_heading(pr, pr.tangent, 260.0);
    let kappa = abs(lookahead_heading(pr, pr.tangent, 30.0) * FRAC_PI_2 / 30.0);
    let vx = ph(i, p.off_vel);
    let vz = ph(i, p.off_vel + 2u);
    temporal[tb + 28u] = clamp((vx * vx + vz * vz) * kappa / (0.9 * 9.81), 0.0, 1.0);
}

// Pass 3: proprioception (except the risk slot 28), extra2, body block, derived inputs.
@compute @workgroup_size(64)
fn sense_prop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let si = sense_in[i];
    let tb = i * p.temporal_stride;
    let fx = ph(i, p.off_fwd);
    let fz = ph(i, p.off_fwd + 2u);
    let lx = ph(i, p.off_lat);
    let lz = ph(i, p.off_lat + 2u);
    let vx = ph(i, p.off_vel);
    let vz = ph(i, p.off_vel + 2u);
    let speed = sqrt(vx * vx + vz * vz);
    var align = 1.0;
    if (speed > 0.1) { align = clamp((vx * fx + vz * fz) / speed, -1.0, 1.0); }
    let rpm = ph(i, p.off_rpm);
    let max_rpm = ph(i, p.off_max_rpm);
    var rpm_r = 0.0;
    if (max_rpm > 0.0) { rpm_r = clamp(rpm / max_rpm, 0.0, 1.0); }
    let tt = (ph(i, p.off_wheels + 4u) + ph(i, p.off_wheels + 12u) + ph(i, p.off_wheels + 20u)
        + ph(i, p.off_wheels + 28u)) / 4.0;
    let fb = F64_HEAD + i * F64_STRIDE;
    let time_life = clamp(f32(f64s[fb]) / f32(p.life_cap), 0.0, 1.0);
    let r = race_in[i];
    let temp_motor = clamp((ph(i, p.off_engine_temp) - 20.0) / 130.0, 0.0, 1.0);
    let steer = ph(i, p.off_steer);
    temporal[tb + 20u] = align;
    temporal[tb + 21u] = speed;
    temporal[tb + 22u] = vx * lx + vz * lz;
    temporal[tb + 23u] = min(time_life, 1.0 - clamp(r.dano, 0.0, 1.0));
    temporal[tb + 24u] = rpm_r;
    temporal[tb + 25u] = f32(phys[i * p.phys_stride_words + p.off_gear]);
    temporal[tb + 26u] = clamp(tt, 0.0, 1.0);
    temporal[tb + 27u] = temp_motor;
    temporal[tb + 29u] = select(0.0, 1.0, sense_out[i].on_grass != 0u);
    temporal[tb + 30u] = clamp(abs(steer), 0.0, 1.0);
    temporal[tb + 31u] = clamp(f32(r.stagnation) / 64.0, 0.0, 1.0);
    for (var k = 33u; k < 49u; k = k + 1u) { temporal[tb + k] = 0.0; }
    var slip = 0.0;
    if (speed > 1.0) {
        let inv = 1.0 / speed;
        slip = fx * (vz * inv) - fz * (vx * inv);
    }
    temporal[tb + 49u] = clamp(slip, -1.0, 1.0);
    temporal[tb + 50u] = si.joy_tick;
    temporal[tb + 51u] = si.joy_streak / 5.0;
    temporal[tb + 52u] = select(0.0, 1.0, abs(ph(i, p.off_av_y)) > 1.5 && speed < 2.0);
    temporal[tb + 53u] = 0.0;
    temporal[tb + 54u] = si.edge6;
    temporal[tb + 55u] = si.edge7;
    temporal[tb + 56u] = clamp(steer, -1.0, 1.0);
    temporal[tb + 57u] = clamp(ph(i, p.off_brake), 0.0, 1.0);
    for (var k = 58u; k < 66u; k = k + 1u) { temporal[tb + k] = 0.0; }
    if (p.fuel_tank_on != 0u) {
        let cap = max(f64s[fb + 8u], 1e-9lf);
        temporal[tb + 61u] = clamp(f32(f64s[fb + 1u] / cap), 0.0, 1.0);
    } else {
        temporal[tb + 61u] = 1.0;
    }
    if (p.body_on != 0u) {
        temporal[tb + 64u] = clamp(tt, 0.0, 1.0);
        temporal[tb + 65u] = temp_motor;
    }
    var ri = r;
    ri.speed = speed;
    ri.rpm = rpm;
    ri.max_rpm1 = max(max_rpm, 1.0);
    let rpm_frac = rpm / max(max_rpm, 1.0);
    ri.rpm_high = select(0u, 1u, rpm_frac > 0.9);
    ri.rpm_excess = select(0.0, min((rpm_frac - 0.9) / 0.1, 1.5), rpm_frac > 0.9);
    race_in[i] = ri;
}
