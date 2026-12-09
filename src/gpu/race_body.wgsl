// Race-v1 body bookkeeping on the GPU (gputick S4): life loop and fuel (f64), impact
// damage, track progress, hole contact, sector/checkpoint/lap counting, refuel and life
// gain. Each function is a line-by-line port of the host code it replaces:
//   race_life : `GpuCtx::life_tick` (context.rs)                 — before `race_action`
//   race_post : impact damage of `GpuCtx::apply_physics_results` — after physics kernel C
//               + main.rs per-being post-tick chain (progress, `survival::apply_hole_contact`,
//                 `statics::sector_of` / portals, checkpoint ratchet, refuel,
//                 `survival::life_gain_from_new_progress`) when the host requests it.
//
// Bit identity with the host (Rust, no FMA, correctly rounded f32/f64):
// * f64 add/sub/mul run natively (IEEE, correctly rounded); every product that feeds an
//   addition goes through `nf64` / `nf`, an XOR with a runtime zero (no contraction);
// * f32 division and sqrt are computed approximately and then corrected to the correctly
//   rounded result by comparing the operand with the two neighbouring midpoints; the
//   midpoint (25 significant bits) times a f32 (24 bits) is exact in f64 (49 < 53 bits);
// * Rust `f32::round` (half away from zero), `min`/`max`/`clamp` written explicitly.

struct BodyParams {
    n_beings: u32,
    zero_bits: u32,
    phys_stride_words: u32,
    off_throttle: u32,
    out_stride_words: u32,    // PhysicsOutputGpu stride (56)
    off_out_pos_x: u32,
    off_out_pos_z: u32,
    off_out_impulse: u32,     // _pad_lat
    off_out_energy: u32,      // _pad_eng
    digest_stride: u32,
    fuel_on: u32,
    contact_metrics: u32,
    chain_on: u32,
    portal_mode: u32,
    n_portals: u32,
    n_waypoints: u32,
    off_arcs: u32,            // track buffer: [x0,z0,x1,z1,...][arcs][portals]
    off_portals: u32,
    grid_size: u32,
    setor_paga: u32,
    refuel_laps: u32,
    life_earn_on: u32,        // LIFE_EARN > 0
    hole_cooldown_ticks: u32,
    n_checkpoints: u32,
    custo_rpm: f32,
    wall_near_m: f32,
    damage_scale: f32,
    lap_dist: f32,            // ld
    start_progress: f32,
    cell_size: f32,
    // gputick S5 (zero on the S4 path)
    s5_yaw: u32,              // rotate fwd/lat by av_y·dt here instead of on the host
    s5_chain: u32,            // odometer, joy and centering in the chain
    centro_simetrico: u32,
    off_out_fwd: u32,
    off_out_lat: u32,
    off_out_av_y: u32,
    dt: f32,
    half_track: f32,          // max(track_width·0.5, 1)
    honest_life: u32,         // carro: bit0 hits lower the life capacity, bit1 damage >= 1 kills, bit2 engine strain
    off_brake: u32,           // #313: applied brake (physics input)
    off_brake_max: u32,       // #313: brake torque at full pedal (physics input)
    off_out_drive: u32,       // #313: drive torque at the wheels (physics output)
    _pad2: u32,
    _pad3: u32,
}

// Host → GPU, one per being (12 words).
struct BodyIn {
    flags: u32,               // bit0 wiring cost present, bit1 sensor cost present
    fiacao: f32,
    sensor: f32,
    prog_prev: f32,
    checkpoint: u32,
    voltas: u32,
    hole_cooldown: u32,
    pos_prev_x: f32,          // S5 odometer
    pos_prev_z: f32,
    wp_near: u32,             // S5 centering
    joy_tick: f32,            // S5 joy
    joy_streak: f32,
}

// GPU → host, one per being (12 words).
struct BodyOut {
    flags: u32,               // see BODY_* below
    setor: u32,
    checkpoint: u32,
    voltas: u32,
    hole_cooldown: u32,
    cur: f32,
    avanco: f32,
    dano_d4: f32,             // dano before the impact pass (shadow check)
    lap_damage_d4: f32,       // lap damage before the impact pass (shadow check)
    wp_near: u32,
    joy_tick: f32,
    joy_streak: f32,
}

// Mirrors of race_action.wgsl structs (same layout, read/written here).
struct RaceIn {
    alive_mask: u32, prev_steer: f32, speed: f32, rpm_excess: f32, rpm_high: u32,
    wall_close: u32, dano: f32, shift_cooldown: f32, shift_up_prev: f32,
    shift_down_prev: f32, rpm: f32, max_rpm1: f32, rev_remaining: f32, rev_lockout: f32,
    rev_failures: u32, rev_since: f32, fwd_dist: f32, stagnation: u32, _p0: u32, _p1: u32,
}
struct RaceState {
    remaining: f32, lockout: f32, failures: u32, since: f32, reset: u32,
    life_bits: u32, _p1: u32, _p2: u32,
}
struct RaceOut {
    throttle: f32, steer: f32, brake: f32, gear: u32, dano: f32, shift_cooldown: f32,
    shift_up_prev: f32, shift_down_prev: f32, lap_damage: f32, flags: u32,
    rev_remaining: f32, rev_lockout: f32, rev_failures: u32, rev_since: f32, rev_reset: u32,
    raw0: f32, raw1: f32, raw2: f32, mem0: f32, _p0: u32,
    cmd_thr: f32, cmd_steer: f32, cmd_brake: f32, _p3: u32,   // carro
}

const LIFE_ALIVE: u32 = 1u;      // !(life <= 0) after the life loop
const LIFE_POS: u32 = 2u;        // life > 0 after the life loop (D4 gate)
const LIFE_WALL: u32 = 4u;       // wall tick counted
const LIFE_TICK: u32 = 8u;       // ticks_alive += 1
const LIFE_DRY: u32 = 16u;       // tank-empty crossing

const BODY_IMPACT: u32 = 1u;     // impulse > 0 (impact_count += 1)
const BODY_CHAIN: u32 = 2u;      // alive at the chain (life > 0 after impact)
const BODY_HOLE: u32 = 4u;       // hole contact applied
const BODY_SECTOR: u32 = 8u;     // entered the expected sector
const BODY_LAP: u32 = 16u;       // closed a lap
const BODY_EDGE: u32 = 32u;      // a corrected division/sqrt left its proven range (L1)

// f64 per being: stride F64_STRIDE, after F64_HEAD constants.
const F64_HEAD: u32 = 8u;        // [wall_drain, stag_drain, life_cap, hole_drain, ganho, impact_life, fuel_rate, 0]
const F64_STRIDE: u32 = 16u;     // [life, fuel, ec, prog_acum, best, collision_energy,
                                 //  life_after_tick, fuel_after_tick, fuel_capacity, (9-11 S5),
                                 //  life_after_loop, fuel_after_loop, 0, 0]

@group(0) @binding(0) var<uniform> p: BodyParams;
@group(0) @binding(1) var<storage, read> race_in: array<RaceIn>;
@group(0) @binding(2) var<storage, read> body_in: array<BodyIn>;
@group(0) @binding(3) var<storage, read> digest: array<f32>;
@group(0) @binding(4) var<storage, read> phys_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> phys_out: array<u32>;
@group(0) @binding(6) var<storage, read> track: array<f32>;
@group(0) @binding(7) var<storage, read> grid: array<u32>;
@group(0) @binding(8) var<storage, read_write> race_state: array<RaceState>;
@group(0) @binding(9) var<storage, read_write> race_out: array<RaceOut>;
@group(0) @binding(10) var<storage, read_write> body_out: array<BodyOut>;
@group(0) @binding(11) var<storage, read_write> f64s: array<f64>;
// gpuloop: `race_progress` result per being: [cur bits, numeric_edge of that search].
@group(0) @binding(12) var<storage, read_write> progress: array<u32>;

// ── exactness helpers ────────────────────────────────────────────────────────

fn nf(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p.zero_bits);
}
fn nf64(x: f64) -> f64 {
    return bitcast<f64>(bitcast<u64>(x) ^ u64(p.zero_bits));
}
fn is_nan32(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn is_finite32(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn is_finite64(x: f64) -> bool {
    return (bitcast<u64>(x) & 0x7ff0000000000000lu) != 0x7ff0000000000000lu;
}
fn is_nan64(x: f64) -> bool {
    return (bitcast<u64>(x) & 0x7ffffffffffffffflu) > 0x7ff0000000000000lu;
}
// Rust f32/f64 `max`/`min` (a NaN operand is dropped) and `clamp`.
fn rmax(a: f32, b: f32) -> f32 {
    if (is_nan32(a)) { return b; }
    if (is_nan32(b)) { return a; }
    return select(a, b, b > a);
}
fn rmin(a: f32, b: f32) -> f32 {
    if (is_nan32(a)) { return b; }
    if (is_nan32(b)) { return a; }
    return select(a, b, b < a);
}
fn rclamp(x: f32, lo: f32, hi: f32) -> f32 {
    var y = x;
    if (y < lo) { y = lo; }
    if (y > hi) { y = hi; }
    return y;
}
fn rmax64(a: f64, b: f64) -> f64 {
    if (is_nan64(a)) { return b; }
    if (is_nan64(b)) { return a; }
    return select(a, b, b > a);
}
fn rmin64(a: f64, b: f64) -> f64 {
    if (is_nan64(a)) { return b; }
    if (is_nan64(b)) { return a; }
    return select(a, b, b < a);
}

// Next / previous representable f32 for a positive finite x.
fn up32(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) + 1u); }
fn down32(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) - 1u); }
fn even32(x: f32) -> bool { return (bitcast<u32>(x) & 1u) == 0u; }

// Correctly rounded |a| / b for finite a, finite b > 0 (round to nearest, ties to even).
// gputick S4b (review L1): set when a corrected division/sqrt leaves the range where the
// correction is proven (f64 estimate below 2^-126 or above f32::MAX, or the loop did not
// settle). `race_post` reports it per car; the host aborts the run.
var<private> numeric_edge: bool = false;

fn div_pos(a: f32, b: f32) -> f32 {
    let A = f64(a);
    let B = f64(b);
    let qd = A / B;
    if (qd < 1.1754943508222875e-38lf || qd > 3.4028234663852886e38lf) { numeric_edge = true; }
    var q = f32(qd);
    if (q == 0.0) { return q; }
    var settled = false;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let mh = (f64(q) + f64(up32(q))) * 0.5lf;     // exact: two adjacent f32
        let ph = mh * B;                               // exact: 25 × 24 bits
        if (A > ph) { q = up32(q); continue; }
        if (A == ph) { if (!even32(q)) { q = up32(q); } settled = true; break; }
        let ml = (f64(q) + f64(down32(q))) * 0.5lf;
        let pl = ml * B;
        if (A < pl) { q = down32(q); continue; }
        if (A == pl) { if (!even32(q)) { q = down32(q); } settled = true; break; }
        settled = true;
        break;
    }
    if (!settled) { numeric_edge = true; }
    return q;
}
// Rust `a / b` for finite a, finite b > 0.
fn div_rn(a: f32, b: f32) -> f32 {
    if (a == 0.0) { return a / b; }
    let q = div_pos(abs(a), b);
    return select(q, -q, a < 0.0);
}
// Rust `x.sqrt()` for finite x >= 0.
fn sqrt_rn(x: f32) -> f32 {
    if (x == 0.0) { return x; }
    let X = f64(x);
    let sd = sqrt(X);
    if (sd < 1.1754943508222875e-38lf || sd > 3.4028234663852886e38lf) { numeric_edge = true; }
    var s = f32(sd);
    var settled = false;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let mh = (f64(s) + f64(up32(s))) * 0.5lf;     // 25 bits: square exact in f64
        let ph = mh * mh;
        if (X > ph) { s = up32(s); continue; }
        if (X == ph) { if (!even32(s)) { s = up32(s); } settled = true; break; }
        let ml = (f64(s) + f64(down32(s))) * 0.5lf;
        let pl = ml * ml;
        if (X < pl) { s = down32(s); continue; }
        if (X == pl) { if (!even32(s)) { s = down32(s); } settled = true; break; }
        settled = true;
        break;
    }
    if (!settled) { numeric_edge = true; }
    return s;
}
// Rust `f32::round`: half away from zero.
fn round_away(x: f32) -> f32 {
    let t = trunc(x);
    let frac = abs(x - t);   // exact for |x| < 2^23
    if (frac >= 0.5) {
        return t + select(1.0, -1.0, x < 0.0);
    }
    return t;
}

// glam `Vec2::distance(a, b)` = sqrt((a-b)·(a-b)), dot = (x*x) + (y*y).
fn dist2(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax - bx;
    let dy = ay - by;
    return sqrt_rn(nf(dx * dx) + nf(dy * dy));
}

// `VoxelWorld::get_track_progress`.
fn track_progress(wx: f32, wz: f32) -> f32 {
    var min_dist = 3.40282347e38;
    var best = 0.0;
    let nw = p.n_waypoints;
    for (var i = 0u; i + 1u < nw; i = i + 1u) {
        let p1x = track[2u * i];
        let p1y = track[2u * i + 1u];
        let p2x = track[2u * i + 2u];
        let p2y = track[2u * i + 3u];
        let seg_len = dist2(p1x, p1y, p2x, p2y);
        var dirx = p2x - p1x;
        var diry = p2y - p1y;
        if (seg_len > 0.0) {
            dirx = div_rn(dirx, seg_len);
            diry = div_rn(diry, seg_len);
        }
        let vx = wx - p1x;
        let vy = wz - p1y;
        let t = rclamp(nf(vx * dirx) + nf(vy * diry), 0.0, seg_len);
        let projx = p1x + nf(dirx * t);
        let projy = p1y + nf(diry * t);
        let d = dist2(wx, wz, projx, projy);
        if (d < min_dist) {
            min_dist = d;
            best = track[p.off_arcs + i] + t;
        }
    }
    return rmax(best - p.start_progress, 0.0);
}

// gpuloop: `track_progress` for every being, the segment loop spread over one workgroup
// per being (was one thread walking every segment with corrected f64 div/sqrt: ~1.4 ms per
// tick on a 1057-waypoint track). Same arithmetic per segment; the reduction keeps the
// serial loop's choice exactly: the serial loop takes segment i when d < min_dist (strict,
// min_dist starting at f32::MAX), i.e. the LOWEST index among the segments of minimal d,
// and never a NaN d or d == f32::MAX. Each thread scans its segments in increasing order
// with the same strict test, the tree keeps (smaller d) or (equal d, smaller index).
// Written to `progress` for `race_post`; the numeric edge flag of the search travels with
// it and is raised by `race_post` only where the serial call would have run.
const PROG_WG: u32 = 256u;
var<workgroup> pg_d: array<f32, 256>;
var<workgroup> pg_i: array<u32, 256>;
var<workgroup> pg_v: array<f32, 256>;
var<workgroup> pg_e: array<u32, 256>;

@compute @workgroup_size(256)
fn race_progress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let car = wid.x;
    let t_id = lid.x;
    var bd = 3.40282347e38;
    var bi = 0xffffffffu;
    var bv = 0.0;
    var wx = 0.0;
    var wz = 0.0;
    let car_ok = car < p.n_beings;
    if (car_ok) {
        let ob = car * p.out_stride_words;
        wx = bitcast<f32>(phys_out[ob + p.off_out_pos_x]);
        wz = bitcast<f32>(phys_out[ob + p.off_out_pos_z]);
        let nw = p.n_waypoints;
        for (var i = t_id; i + 1u < nw; i = i + PROG_WG) {
            let p1x = track[2u * i];
            let p1y = track[2u * i + 1u];
            let p2x = track[2u * i + 2u];
            let p2y = track[2u * i + 3u];
            let seg_len = dist2(p1x, p1y, p2x, p2y);
            var dirx = p2x - p1x;
            var diry = p2y - p1y;
            if (seg_len > 0.0) {
                dirx = div_rn(dirx, seg_len);
                diry = div_rn(diry, seg_len);
            }
            let vx = wx - p1x;
            let vy = wz - p1y;
            let t = rclamp(nf(vx * dirx) + nf(vy * diry), 0.0, seg_len);
            let projx = p1x + nf(dirx * t);
            let projy = p1y + nf(diry * t);
            let d = dist2(wx, wz, projx, projy);
            if (d < bd) {
                bd = d;
                bi = i;
                bv = track[p.off_arcs + i] + t;
            }
        }
    }
    pg_d[t_id] = bd;
    pg_i[t_id] = bi;
    pg_v[t_id] = bv;
    pg_e[t_id] = select(0u, 1u, numeric_edge);
    workgroupBarrier();
    for (var s = PROG_WG / 2u; s > 0u; s = s >> 1u) {
        if (t_id < s) {
            let od = pg_d[t_id + s];
            let oi = pg_i[t_id + s];
            if (od < pg_d[t_id] || (od == pg_d[t_id] && oi < pg_i[t_id])) {
                pg_d[t_id] = od;
                pg_i[t_id] = oi;
                pg_v[t_id] = pg_v[t_id + s];
            }
            pg_e[t_id] = pg_e[t_id] | pg_e[t_id + s];
        }
        workgroupBarrier();
    }
    if (t_id == 0u && car_ok) {
        var best = 0.0;
        if (pg_i[0] != 0xffffffffu) { best = pg_v[0]; }
        progress[2u * car] = bitcast<u32>(rmax(best - p.start_progress, 0.0));
        progress[2u * car + 1u] = pg_e[0];
    }
}

fn voxel_at(wx: f32, wz: f32) -> u32 {
    let xi = i32(round_away(div_rn(wx, p.cell_size)));
    let zi = i32(round_away(div_rn(wz, p.cell_size)));
    let ng = i32(p.grid_size);
    if (xi >= 0 && xi < ng && zi >= 0 && zi < ng) {
        return grid[u32(zi) * p.grid_size + u32(xi)];
    }
    return 2u;
}

// ── race_life: `GpuCtx::life_tick` ───────────────────────────────────────────
@compute @workgroup_size(64)
fn race_life(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let r = race_in[i];
    let bi = body_in[i];
    var rs = race_state[i];
    let fb = F64_HEAD + i * F64_STRIDE;
    var life = f64s[fb];
    var fuel = f64s[fb + 1u];
    var bits = 0u;
    // carro --damage-kills: a body with damage >= 1 is dead.
    if ((p.honest_life & 2u) != 0u && r.dano >= 1.0) { life = 0.0lf; }
    let near = digest[i * p.digest_stride] < p.wall_near_m;
    let stag = select(r.stagnation, 0u, rs.reset != 0u);
    if (near && life > 0.0lf) {
        bits = bits | LIFE_WALL;
        life = life - f64s[0];
    }
    if (p.custo_rpm > 0.0 && life > 0.0lf) {
        if (r.rpm_high != 0u) {
            life = life - f64(p.custo_rpm * r.rpm_excess);
        }
    }
    if ((bi.flags & 1u) != 0u && life > 0.0lf) {
        life = life - f64(bi.fiacao);
    }
    if ((bi.flags & 2u) != 0u && life > 0.0lf) {
        life = life - f64(bi.sensor);
    }
    if (stag > 128u && life > 0.0lf) {
        life = life - f64s[1];
    }
    if (p.fuel_on != 0u && fuel > 0.0lf) {
        let thr = f64(abs(bitcast<f32>(phys_in[i * p.phys_stride_words + p.off_throttle])));
        let ec = f64s[fb + 2u];
        var use_f = (0.002lf + nf64(nf64(thr * thr) * 0.004lf * ec)) * 0.015625lf;
        // carro C5 `--fuel-rate` (head slot 6; 0 = historical, no multiply).
        if (f64s[6] > 0.0lf) { use_f = nf64(use_f * f64s[6]); }
        fuel = fuel - use_f;
        if (fuel <= 0.0lf) {
            life = 0.0lf;
            bits = bits | LIFE_DRY;
        }
    }
    if (life > 0.0lf) {
        life = life - 1.0lf;
        bits = bits | LIFE_TICK;
    }
    if (!(life <= 0.0lf)) { bits = bits | LIFE_ALIVE; }
    if (life > 0.0lf) { bits = bits | LIFE_POS; }
    rs.life_bits = bits;
    race_state[i] = rs;
    f64s[fb] = life;
    f64s[fb + 1u] = fuel;
    f64s[fb + 12u] = life;
    f64s[fb + 13u] = fuel;
}

// #313 (host `honest_car::engine_strain`): engine torque held by the applied brakes / 4000 N m.
fn engine_strain(drive: f32, brake: f32, bmax: f32) -> f32 {
    if (brake > 0.0 && drive != 0.0) { return nf(rmin(abs(drive), nf(brake * bmax)) * 0.00025); }
    return 0.0;
}

// Rust `survival::impact_damage`.
fn impact_damage(e: f32, scale: f32) -> f32 {
    if (!is_finite32(e) || !is_finite32(scale) || e <= 0.0 || scale <= 0.0) {
        return 0.0;
    }
    return rclamp(div_pos(e, 1000000.0) * scale, 0.0, 1.0);
}

// ── race_post: impact damage + post-tick chain ───────────────────────────────
@compute @workgroup_size(64)
fn race_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let bi = body_in[i];
    var o = race_out[i];
    let dano_d4 = o.dano;
    let lapd_d4 = o.lap_damage;
    let fb = F64_HEAD + i * F64_STRIDE;
    var life = f64s[fb];
    var fuel = f64s[fb + 1u];
    var flags = 0u;
    // carro: life capacity lost for good (hits and holes, `--no-life-regen`).
    let cap_mode = (p.honest_life & 1u) != 0u;
    var cap_loss = f64s[fb + 14u];
    let ob = i * p.out_stride_words;
    // gputick S5: yaw rotation (was `apply_physics_results` on the host): every being.
    if (p.s5_yaw != 0u) {
        let theta = bitcast<f32>(phys_out[ob + p.off_out_av_y]) * p.dt;
        let s = glibc_sinf(theta);
        let c = glibc_cosf(theta);
        let fx = bitcast<f32>(phys_out[ob + p.off_out_fwd]);
        let fz = bitcast<f32>(phys_out[ob + p.off_out_fwd + 2u]);
        let lx = bitcast<f32>(phys_out[ob + p.off_out_lat]);
        let lz = bitcast<f32>(phys_out[ob + p.off_out_lat + 2u]);
        let nfx = nf(fx * c) - nf(fz * s);
        let nfz = nf(fx * s) + nf(fz * c);
        let nlx = nf(lx * c) - nf(lz * s);
        let nlz = nf(lx * s) + nf(lz * c);
        let fn_ = rmax(sqrt_rn(nf(nfx * nfx) + nf(nfz * nfz)), 1e-6);
        let ln_ = rmax(sqrt_rn(nf(nlx * nlx) + nf(nlz * nlz)), 1e-6);
        phys_out[ob + p.off_out_fwd] = bitcast<u32>(div_rn(nfx, fn_));
        phys_out[ob + p.off_out_fwd + 2u] = bitcast<u32>(div_rn(nfz, fn_));
        phys_out[ob + p.off_out_lat] = bitcast<u32>(div_rn(nlx, ln_));
        phys_out[ob + p.off_out_lat + 2u] = bitcast<u32>(div_rn(nlz, ln_));
    }
    // Impact damage (context.rs `apply_physics_results`).
    if (p.contact_metrics != 0u) {
        let e = bitcast<f32>(phys_out[ob + p.off_out_energy]);
        let j = bitcast<f32>(phys_out[ob + p.off_out_impulse]);
        f64s[fb + 5u] = f64s[fb + 5u] + f64(rmax(e, 0.0));
        if (j > 0.0) { flags = flags | BODY_IMPACT; }
        let inc = impact_damage(e, p.damage_scale);
        if (inc > 0.0) {
            let before = o.dano;
            o.dano = rmin(before + inc, 1.0);
            o.lap_damage = o.lap_damage + (o.dano - before);
            if (o.dano >= 1.0) { life = 0.0lf; }
        }
        // carro --impact-life-cost: life (ticks) per joule dissipated, permanent with cap_mode.
        let kj = f64s[5];
        if (kj > 0.0lf && e > 0.0 && life > 0.0lf) {
            let cost = nf64(f64(e) * kj);
            life = rmax64(life - cost, 0.0lf);
            if (cap_mode) { cap_loss = cap_loss + cost; }
        }
    }
    // #313 --engine-strain: the engine torque the applied brakes hold strains the drivetrain
    // (host `honest_car::engine_strain` / `strain_damage`, same operations).
    if ((p.honest_life & 4u) != 0u && life > 0.0lf) {
        let pb = i * p.phys_stride_words;
        let s = engine_strain(bitcast<f32>(phys_out[ob + p.off_out_drive]),
            bitcast<f32>(phys_in[pb + p.off_brake]), bitcast<f32>(phys_in[pb + p.off_brake_max]));
        if (s > 0.0) {
            let before = o.dano;
            o.dano = rmin(before + nf(s * nf(0.2 * p.dt)), 1.0);
            o.lap_damage = o.lap_damage + (o.dano - before);
            if (o.dano >= 1.0) { life = 0.0lf; }
        }
    }
    f64s[fb + 15u] = cap_loss;
    f64s[fb + 6u] = life;
    f64s[fb + 7u] = fuel;
    var bo: BodyOut;
    bo.dano_d4 = dano_d4;
    bo.lap_damage_d4 = lapd_d4;
    bo.setor = 0u;
    bo.checkpoint = bi.checkpoint;
    bo.voltas = bi.voltas;
    bo.hole_cooldown = bi.hole_cooldown;
    bo.cur = 0.0;
    bo.avanco = 0.0;
    if (p.chain_on != 0u && life > 0.0lf) {
        flags = flags | BODY_CHAIN;
        let wx = bitcast<f32>(phys_out[ob + p.off_out_pos_x]);
        let wz = bitcast<f32>(phys_out[ob + p.off_out_pos_z]);
        // gputick S5: odometer (f64), as main.rs `passo`.
        if (p.s5_chain != 0u) {
            let dx = f64(wx - bi.pos_prev_x);
            let dz = f64(wz - bi.pos_prev_z);
            let passo = sqrt(nf64(dx * dx) + nf64(dz * dz));
            f64s[fb + 9u] = f64s[fb + 9u] + passo;
            f64s[fb + 10u] = passo;
        }
        // Progress since the previous tick, the finish-line jump handled both ways.
        // gpuloop: computed by `race_progress` (same position, dispatched just before).
        let cur = bitcast<f32>(progress[2u * i]);
        if (progress[2u * i + 1u] != 0u) { numeric_edge = true; }
        let ld = p.lap_dist;
        var d = cur - bi.prog_prev;
        if (d < -ld * 0.5) {
            d = d + ld;
        } else if (d > ld * 0.5) {
            d = d - ld;
        }
        let avanco = rclamp(d, -ld * 0.1, ld * 0.1);
        f64s[fb + 3u] = f64s[fb + 3u] + f64(avanco);
        bo.cur = cur;
        bo.avanco = avanco;
        let vox_here = voxel_at(wx, wz);
        // gputick S5: joy (main.rs `joy_update`), after the yaw above.
        bo.joy_tick = bi.joy_tick;
        bo.joy_streak = bi.joy_streak;
        bo.wp_near = bi.wp_near;
        if (p.s5_chain != 0u) {
            let vx = bitcast<f32>(phys_out[ob]);
            let vz = bitcast<f32>(phys_out[ob + 2u]);
            let fx = bitcast<f32>(phys_out[ob + p.off_out_fwd]);
            let fz = bitcast<f32>(phys_out[ob + p.off_out_fwd + 2u]);
            let spd = sqrt_rn(nf(vx * vx) + nf(vz * vz));
            var align = 1.0;
            if (spd > 0.1) { align = rclamp(div_rn(nf(vx * fx) + nf(vz * fz), spd), -1.0, 1.0); }
            let progress_speed = rclamp(div_rn(spd * rmax(align, 0.0), 30.0), 0.0, 1.0);
            var sf = -1.0;
            if (vox_here == 1u) { sf = 1.0; } else if (vox_here == 0u) { sf = 0.2; } else if (vox_here == 2u) { sf = -0.5; }
            let joy = progress_speed * sf;
            let jdt = 1.0 / 64.0;
            if (joy > 0.5) {
                bo.joy_streak = rmin(bi.joy_streak + jdt, 5.0);
            } else {
                bo.joy_streak = rmax(bi.joy_streak - jdt * 2.0, 0.0);
            }
            bo.joy_tick = joy;
        }
        // Hole contact (`survival::apply_hole_contact`).
        var cd = bi.hole_cooldown;
        if (cd > 0u) { cd = cd - 1u; }
        if (vox_here == 3u && cd == 0u && life > 0.0lf) {
            life = rmax64(life - f64s[3], 0.0lf);
            if (cap_mode) { cap_loss = cap_loss + f64s[3]; }
            cd = p.hole_cooldown_ticks;
            flags = flags | BODY_HOLE;
            bo.joy_streak = select(bo.joy_streak, 0.0, p.s5_chain != 0u);
        }
        bo.hole_cooldown = cd;
        // gputick S5: centering (local ±4 waypoint search), fitness only.
        if (p.s5_chain != 0u) {
            let nw = p.n_waypoints;
            var melhor = bi.wp_near;
            var best_d = 3.40282347e38;
            for (var off = 0u; off < 9u; off = off + 1u) {
                let idx = (bi.wp_near + nw + off - 4u) % nw;
                let dxx = track[2u * idx] - wx;
                let dzz = track[2u * idx + 1u] - wz;
                let dd = nf(dxx * dxx) + nf(dzz * dzz);
                if (dd < best_d) { best_d = dd; melhor = idx; }
            }
            bo.wp_near = melhor;
            let prox = f64(rclamp(1.0 - div_rn(sqrt_rn(best_d), p.half_track), 0.0, 1.0));
            let av64 = f64(avanco);
            if (p.centro_simetrico != 0u || av64 > 0.0lf) {
                f64s[fb + 11u] = f64s[fb + 11u] + nf64(av64 * prox);
            }
        }
        // Sector / checkpoint ratchet / laps.
        var setor: u32;
        var total: u32;
        if (p.portal_mode != 0u) {
            var c = 0u;
            for (var k = 0u; k < p.n_portals; k = k + 1u) {
                if (cur >= track[p.off_portals + k]) { c = c + 1u; }
            }
            setor = select(0u, c - 1u, c > 0u);
            total = p.n_portals;
        } else {
            setor = u32(div_rn(cur, rmax(ld, 1.0)) * f32(p.n_checkpoints));
            total = p.n_checkpoints;
        }
        let tot1 = max(total, 1u);
        var cp = bi.checkpoint;
        if (setor == cp % tot1) {
            cp = cp + 1u;
            flags = flags | BODY_SECTOR;
            bo.setor = setor;
            // Sector-pays refuel is unreachable in this tree (`setor_paga` is always false
            // in main.rs); the host asserts it before requesting the chain (S4b).
            if (cp % tot1 == 0u) {
                bo.voltas = bo.voltas + 1u;
                flags = flags | BODY_LAP;
                if (bo.voltas % p.refuel_laps == 0u) {
                    fuel = f64s[fb + 8u];
                }
            }
        }
        bo.checkpoint = cp;
        // Life gain from new progress.
        if (p.life_earn_on != 0u) {
            let prog = f64s[fb + 3u];
            var best = f64s[fb + 4u];
            let ganho = f64s[4];
            var earned = 0.0lf;
            if (is_finite64(prog) && is_finite64(best) && is_finite64(ganho) && ganho > 0.0lf) {
                let frontier = rmax64(prog, 0.0lf);
                if (frontier > best) {
                    let delta = frontier - best;
                    best = frontier;
                    earned = delta * ganho;
                }
            }
            f64s[fb + 4u] = best;
            var cap_eff = f64s[2];
            if (cap_mode) { cap_eff = rmax64(cap_eff - cap_loss, 0.0lf); }
            // junto9 (review finding 1): a death in this tick (hole) is final; earned life is
            // credited only to a car still alive (`survival::credit_earned_life`).
            if (life > 0.0lf) { life = rmin64(life + nf64(earned), cap_eff); }
        }
    }
    if (numeric_edge) { flags = flags | BODY_EDGE; }
    bo.flags = flags;
    body_out[i] = bo;
    race_out[i] = o;
    f64s[fb] = life;
    f64s[fb + 1u] = fuel;
    f64s[fb + 14u] = cap_loss;
}

// gputick S5c: glibc 2.39 `sinf`/`cosf` (optimized-routines sincosf, FMA ifunc variant
// that this CPU selects: double polynomial with fused multiply-adds, table `__sincosf_table`
// read out of this machine's libm.so.6), so the GPU yaw equals the host `f32::sin_cos` bit for
// bit. Evidence: `src/gpu/glibc_math_tests.rs` (fixed seeds, 1e6 inputs per region: |x| < 2^-12,
// < pi/4, pi/4..3, 3..119): the Rust transcription vs host libm, and these WGSL functions on the
// GPU vs host libm. Valid for |x| < 120; outside it (or NaN) the car is flagged (`numeric_edge`)
// and the host aborts.
fn sc_sign(k: u32) -> f64 { return select(1.0lf, 0.0lf - 1.0lf, k == 1u || k == 2u); }
// p = 0: table 0 (c0 = 1); p = 1: table 1 (c0, c1, c2, c3, c4 negated).
fn sc_poly(x: f64, x2: f64, tab: u32, n: i32) -> f32 {
    let neg = select(1.0lf, 0.0lf - 1.0lf, tab == 1u);
    let c0 = bitcast<f64>(0x3ff0000000000000lu) * neg;
    let c1 = bitcast<f64>(0xbfdffffffd0c621clu) * neg;
    let s1 = bitcast<f64>(0xbfc555545995a603lu);
    let c2 = bitcast<f64>(0x3fa55553e1068f19lu) * neg;
    let s2 = bitcast<f64>(0x3f81107605230bc4lu);
    let c3 = bitcast<f64>(0xbf56c087e89a359dlu) * neg;
    let s3 = bitcast<f64>(0xbf2994eb3774cf24lu);
    let c4 = bitcast<f64>(0x3ef99343027bf8c3lu) * neg;
    if ((n & 1) == 0) {
        let x3 = x * x2;
        let sp1 = fma(x2, s3, s2);
        let x7 = x3 * x2;
        let s = fma(x3, s1, x);
        return f32(fma(x7, sp1, s));
    }
    let x4 = x2 * x2;
    let cp2 = fma(x2, c4, c3);
    let cp1 = fma(x2, c1, c0);
    let x6 = x4 * x2;
    let c = fma(x4, c2, cp1);
    return f32(fma(x6, cp2, c));
}
fn top12(y: f32) -> u32 { return (bitcast<u32>(y) >> 20u) & 0x7ffu; }
// `reduce_fast`: n = ((int)(x*hpi_inv) + 0x800000) >> 24; x - n*hpi.
fn sc_reduce(x: f64) -> vec2<f64> {
    let r = x * bitcast<f64>(0x41645f306dc9c883lu);
    let n = (i32(r) + 0x800000) >> 24u;
    return vec2<f64>(fma(0.0lf - f64(n), bitcast<f64>(0x3ff921fb54442d18lu), x), f64(n));
}
fn glibc_sinf(y: f32) -> f32 {
    let x = f64(y);
    if (top12(y) < top12(0.785398185)) {
        if (top12(y) < top12(bitcast<f32>(0x39800000u))) { return y; }
        return sc_poly(x, x * x, 0u, 0);
    }
    if (!(abs(y) < 120.0)) { numeric_edge = true; return 0.0; }
    let rr = sc_reduce(x);
    let n = i32(rr.y);
    let xs = rr.x * sc_sign(u32(n & 3));
    return sc_poly(xs, rr.x * rr.x, select(0u, 1u, (n & 2) != 0), n);
}
fn glibc_cosf(y: f32) -> f32 {
    let x = f64(y);
    if (top12(y) < top12(0.785398185)) {
        if (top12(y) < top12(bitcast<f32>(0x39800000u))) { return 1.0; }
        return sc_poly(x, x * x, 0u, 1);
    }
    if (!(abs(y) < 120.0)) { numeric_edge = true; return 1.0; }
    let rr = sc_reduce(x);
    let n = i32(rr.y);
    let xs = rr.x * sc_sign(u32(n & 3));
    return sc_poly(xs, rr.x * rr.x, select(0u, 1u, (n & 2) != 0), n ^ 1);
}
