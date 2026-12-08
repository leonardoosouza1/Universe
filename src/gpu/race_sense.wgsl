// Race-v1 host sensors on the GPU (gputick S5). Ports the per-being prep of
// `gpu_evolve::context::tick` (poses, wall probes, racing-line channels, curve horizons,
// proprioception, reverse probe, extra2, fuel body slot) and the derived values the S3/S4
// kernels used to receive from the host (speed, rpm excess, wall_close, fwd_dist).
// gputick S5b/S5c/S5d: the arithmetic follows the host operation by operation: correctly
// rounded f32 division/sqrt (f64-checked, as in race_body.wgsl), FMA and reassociation
// barriers (`nf`) on every product and sum, and ports of the glibc 2.39 float `atan2f`
// (curves, curve risk). Bit-identical to the host on every run tested; the host side is
// checked against glibc at startup (`libm_probe`) and sampled under `--shadow-host-check`.
// A division/sqrt outside its proven range sets bit 1 of `SenseOut.on_grass` (numeric edge)
// and the host aborts. The old host path stays behind `--host-sensors`.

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
    zero_bits: u32,          // always 0 (FMA barrier)
    g_mu_bits: u32,          // bits of the host f32 constant 0.9 * 9.81
    vision_flags: u32,       // visao: bit0 forward fan, bit1 manual reverse senses (vision.rs)
    cell_size: f32,
    half_width: f32,         // racing_line.half_width.max(1)
    total_len: f32,
    line_half_width: f32,    // racing_line.half_width (offset clamps)
    off_pos: u32, off_fwd: u32, off_lat: u32, off_vel: u32,
    off_av_y: u32, off_wheels: u32, off_rpm: u32, off_max_rpm: u32,
    off_gear: u32, off_steer: u32, off_brake: u32, off_engine_temp: u32,
    strain_on: u32,          // #313: ch70 = damage, ch74 = engine strain
    off_drive: u32, off_brake_max: u32, _ps: u32,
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
    stagnation: u32, shift_timer: f32, shift_target: u32, // race_action.wgsl RaceIn (A2 shift state)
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
// visao: per-car vision row (`vision.rs`, VISION_STRIDE f32), written only when
// `p.vision_flags != 0`.
@group(0) @binding(11) var<storage, read_write> vision: array<f32>;

// visao step B: per-car obstacle box (cx0, cz0, cx1, cz1) grid cells, inclusive; a wall
// for every probe/ray of this car while `vision_flags & 4`.
@group(0) @binding(12) var<storage, read> obst_boxes: array<vec4<i32>>;
var<private> obst_being: u32 = 0u;
// Set by `obstacle` when the cell that stopped the ray was a box cell (not the grid).
var<private> obst_hit: bool = false;
fn in_box(cx: i32, cz: i32) -> bool {
    if ((p.vision_flags & 4u) == 0u) { return false; }
    let b = obst_boxes[obst_being];
    return cx >= b.x && cx <= b.z && cz >= b.y && cz <= b.w;
}

const VISION_STRIDE: u32 = 28u;
// (cos, sin) f32 bits of the 21 vision rays (vision.rs RAY_CS_BITS, checked by a test):
// fan k = -45 + 6k degrees, rear 180/-150/+150, side -67.5/+67.5, centre 0. right = (-fz, fx).
const RAY_CS = array<vec2<u32>, 22>(
    vec2<u32>(0x3f3504f3u, 0xbf3504f3u),
    vec2<u32>(0x3f46f30au, 0xbf211b24u),
    vec2<u32>(0x3f56b31du, 0xbf0b6d77u),
    vec2<u32>(0x3f641901u, 0xbee87171u),
    vec2<u32>(0x3f6eff20u, 0xbeb77c01u),
    vec2<u32>(0x3f7746eau, 0xbe8483eeu),
    vec2<u32>(0x3f7cd925u, 0xbe20305bu),
    vec2<u32>(0x3f7fa62fu, 0xbd565e3au),
    vec2<u32>(0x3f7fa62fu, 0x3d565e3au),
    vec2<u32>(0x3f7cd925u, 0x3e20305bu),
    vec2<u32>(0x3f7746eau, 0x3e8483eeu),
    vec2<u32>(0x3f6eff20u, 0x3eb77c01u),
    vec2<u32>(0x3f641901u, 0x3ee87171u),
    vec2<u32>(0x3f56b31du, 0x3f0b6d77u),
    vec2<u32>(0x3f46f30au, 0x3f211b24u),
    vec2<u32>(0x3f3504f3u, 0x3f3504f3u),
    vec2<u32>(0xbf800000u, 0x00000000u),
    vec2<u32>(0xbf5db3d7u, 0xbf000000u),
    vec2<u32>(0xbf5db3d7u, 0x3f000000u),
    vec2<u32>(0x3ec3ef15u, 0xbf6c835eu),
    vec2<u32>(0x3ec3ef15u, 0x3f6c835eu),
    vec2<u32>(0x3f800000u, 0x00000000u),
);

const F64_HEAD: u32 = 8u;
const F64_STRIDE: u32 = 16u;
const FRAC_PI_2: f32 = 1.57079632679489661923;


// ── exactness helpers (same as race_body.wgsl) ───────────────────────────────
fn nf(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ p.zero_bits); }
fn up32(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) + 1u); }
fn down32(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) - 1u); }
fn even32(x: f32) -> bool { return (bitcast<u32>(x) & 1u) == 0u; }
// gputick S5d (review L2): same edge detection as race_body.wgsl (estimate below 2^-126 or
// above f32::MAX, or the correction loop did not settle).
var<private> numeric_edge: bool = false;
fn div_pos(a: f32, b: f32) -> f32 {
    let A = f64(a);
    let B = f64(b);
    let qd = A / B;
    if (qd < 1.1754943508222875e-38lf || qd > 3.4028234663852886e38lf) { numeric_edge = true; }
    var q = f32(qd);
    if (q == 0.0 || q > 3.4e38) { return q; }
    var settled = false;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let ph_ = ((f64(q) + f64(up32(q))) * 0.5lf) * B;
        if (A > ph_) { q = up32(q); continue; }
        if (A == ph_) { if (!even32(q)) { q = up32(q); } settled = true; break; }
        let pl_ = ((f64(q) + f64(down32(q))) * 0.5lf) * B;
        if (A < pl_) { q = down32(q); continue; }
        if (A == pl_) { if (!even32(q)) { q = down32(q); } settled = true; break; }
        settled = true;
        break;
    }
    if (!settled) { numeric_edge = true; }
    return q;
}
// Rust `a / b` for finite a and finite b != 0.
fn dv(a: f32, b: f32) -> f32 {
    if (a == 0.0) { return a / b; }
    let q = div_pos(abs(a), abs(b));
    return select(q, -q, (a < 0.0) != (b < 0.0));
}
fn sq(x: f32) -> f32 {
    if (x <= 0.0) { return sqrt(x); }
    let X = f64(x);
    var s = f32(sqrt(X));
    // sqrt of a positive finite f32 lies in [2^-75, 2^64]: only the loop can fail.
    var settled = false;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let mh = (f64(s) + f64(up32(s))) * 0.5lf;
        if (X > mh * mh) { s = up32(s); continue; }
        if (X == mh * mh) { if (!even32(s)) { s = up32(s); } settled = true; break; }
        let ml = (f64(s) + f64(down32(s))) * 0.5lf;
        if (X < ml * ml) { s = down32(s); continue; }
        if (X == ml * ml) { if (!even32(s)) { s = down32(s); } settled = true; break; }
        settled = true;
        break;
    }
    if (!settled) { numeric_edge = true; }
    return s;
}
fn is_nan32(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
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
// #313 (host `honest_car::engine_strain`, race_body.wgsl): engine torque held by the brakes / 4000 N m.
fn engine_strain(drive: f32, brake: f32, bmax: f32) -> f32 {
    if (brake > 0.0 && drive != 0.0) { return nf(rmin(abs(drive), nf(brake * bmax)) * 0.00025); }
    return 0.0;
}
fn rclamp(x: f32, lo: f32, hi: f32) -> f32 {
    var y = x;
    if (y < lo) { y = lo; }
    if (y > hi) { y = hi; }
    return y;
}
// glam dot: (a.x*b.x) + (a.y*b.y)
fn dot2(a: vec2<f32>, b: vec2<f32>) -> f32 { return nf(a.x * b.x) + nf(a.y * b.y); }
// gputick S5c (review M2): every sum and difference behind the barrier too, so the optimiser
// cannot reassociate `pos - (a + ab*t)` into `(pos - a) - ab*t`.
fn sub2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(nf(a.x - b.x), nf(a.y - b.y)); }
fn madd2(a: vec2<f32>, d: vec2<f32>, t: f32) -> vec2<f32> {
    return vec2<f32>(nf(a.x + nf(d.x * t)), nf(a.y + nf(d.y * t)));
}
// gputick S5c: glibc 2.39 x86_64 `atanf`/`atan2f` (fdlibm 11-term float code, plain SSE,
// no fused multiply-add; constants read out of this machine's libm.so.6), so the curve
// horizons and the curvature risk equal the host `f32::atan2` bit for bit. Every product
// and sum sits behind `nf` and divisions use the correctly rounded `dv`. Checked on the
// host libm by `src/gpu/glibc_math_tests.rs` (Rust transcription and this WGSL on the GPU).
fn fb(b: u32) -> f32 { return bitcast<f32>(b); }
fn glibc_atanf(x0: f32) -> f32 {
    let hx = bitcast<u32>(x0);
    let ix = hx & 0x7fffffffu;
    let neg = (hx >> 31u) == 1u;
    if (ix > 0x4bffffffu) {
        if (ix > 0x7f800000u) { return x0; }
        return select(nf(fb(0x33a22168u) + fb(0x3fc90fdau)), nf(fb(0xbfc90fdau) - fb(0x33a22168u)), neg);
    }
    var x = x0;
    var id = -1;
    var hi = 0.0;
    var lo = 0.0;
    if (ix <= 0x3edfffffu) {
        if (ix <= 0x30ffffffu) { return x0; }
    } else {
        x = abs(x0);
        if (ix <= 0x3f97ffffu) {
            if (ix <= 0x3f2fffffu) {
                id = 0; x = dv(nf(nf(x + x) - 1.0), nf(x + 2.0)); hi = fb(0x3eed6338u); lo = fb(0x31ac3769u);
            } else {
                id = 1; x = dv(nf(x - 1.0), nf(x + 1.0)); hi = fb(0x3f490fdau); lo = fb(0x33222168u);
            }
        } else if (ix <= 0x401bffffu) {
            id = 2; x = dv(nf(x - 1.5), nf(nf(x * 1.5) + 1.0)); hi = fb(0x3f7b985eu); lo = fb(0x33140fb4u);
        } else {
            id = 3; x = dv(-1.0, x); hi = fb(0x3fc90fdau); lo = fb(0x33a22168u);
        }
    }
    let z = nf(x * x);
    let w = nf(z * z);
    var s1 = fb(0x3c8569d7u);
    s1 = nf(nf(s1 * w) + fb(0x3d4bda59u));
    s1 = nf(nf(s1 * w) + fb(0x3d886b35u));
    s1 = nf(nf(s1 * w) + fb(0x3dba2e6eu));
    s1 = nf(nf(s1 * w) + fb(0x3e124925u));
    s1 = nf(nf(s1 * w) + fb(0x3eaaaaabu));
    s1 = nf(s1 * z);
    var s2 = fb(0xbd15a221u);
    s2 = nf(nf(s2 * w) - fb(0x3d6ef16bu));
    s2 = nf(nf(s2 * w) - fb(0x3d9d8795u));
    s2 = nf(nf(s2 * w) - fb(0x3de38e38u));
    s2 = nf(nf(s2 * w) - fb(0x3e4ccccdu));
    s2 = nf(s2 * w);
    let t = nf(nf(s1 + s2) * x);
    if (id < 0) { return nf(x - t); }
    let r = nf(hi - nf(nf(t - lo) - x));
    return select(r, -r, neg);
}
// Rust `f32::atan2(y, x)` (glibc `atan2f`) for finite y, x.
fn atan2_glibc(y: f32, x: f32) -> f32 {
    let hx = bitcast<u32>(x);
    let hy = bitcast<u32>(y);
    let ix = hx & 0x7fffffffu;
    let iy = hy & 0x7fffffffu;
    if (ix > 0x7f800000u || iy > 0x7f800000u) { return nf(x + y); }
    if (hx == 0x3f800000u) { return glibc_atanf(y); }
    let m = (hy >> 31u) | ((hx >> 30u) & 2u);
    let pi = fb(0x40490fdbu);
    let tiny = fb(0x0da24260u);
    let pio2 = fb(0x3fc90fdbu);
    let pilo = fb(0x33bbbd2eu);
    if (iy == 0u) {
        if (m <= 1u) { return y; }
        if (m == 2u) { return nf(tiny + pi); }
        return nf(fb(0xc0490fdbu) - tiny);
    }
    if (ix == 0u || iy == 0x7f800000u) {
        return select(nf(tiny + pio2), nf(fb(0xbfc90fdbu) - tiny), (hy >> 31u) == 1u);
    }
    let d = i32(iy) - i32(ix);
    var z: f32;
    if (d > 0x1e7fffff) {
        z = nf(pio2 - fb(0x333bbd2eu));
    } else if ((hx >> 31u) == 1u && (d >> 23u) < -60) {
        z = 0.0;
    } else {
        z = glibc_atanf(abs(dv(y, x)));
    }
    if (m == 0u) { return z; }
    if (m == 1u) { return bitcast<f32>(bitcast<u32>(z) ^ 0x80000000u); }
    if (m == 2u) { return nf(pi - nf(z + pilo)); }
    return nf(nf(z + pilo) - pi);
}
fn ph(i: u32, off: u32) -> f32 { return bitcast<f32>(phys[i * p.phys_stride_words + off]); }
fn round_away(x: f32) -> f32 {
    let t = trunc(x);
    if (abs(x - t) >= 0.5) { return t + select(1.0, -1.0, x < 0.0); }
    return t;
}
fn voxel_at(wx: f32, wz: f32) -> u32 {
    let xi = i32(round_away(dv(wx, p.cell_size)));
    let zi = i32(round_away(dv(wz, p.cell_size)));
    let ng = i32(p.grid_size);
    if (xi >= 0 && xi < ng && zi >= 0 && zi < ng) {
        return grid[u32(zi) * p.grid_size + u32(xi)];
    }
    return 2u;
}
// Rust f32 `rem_euclid` for a >= 0, b > 0 (fmod is exact).
fn rem_euclid(a: f32, b: f32) -> f32 {
    let A = f64(a);
    let B = f64(b);
    var r = A - floor(A / B) * B;
    if (r < 0.0lf) { r = r + B; }
    if (r >= B) { r = r - B; }
    return f32(r);
}
fn pt(k: u32) -> vec2<f32> { return vec2<f32>(line[2u * k], line[2u * k + 1u]); }
fn tg(k: u32) -> vec2<f32> {
    let b = 2u * p.n_points;
    return vec2<f32>(line[b + 2u * k], line[b + 2u * k + 1u]);
}
fn arc(k: u32) -> f32 { return line[4u * p.n_points + k]; }
// glam `normalize_or_zero`: rcp = 1/length; finite and > 0 → v * rcp.
fn normalize_or_zero(v: vec2<f32>) -> vec2<f32> {
    let len = sq(dot2(v, v));
    if (len == 0.0) { return vec2<f32>(0.0, 0.0); }
    let r = dv(1.0, len);
    if (r > 0.0 && r < 3.4e38) { return vec2<f32>(v.x * r, v.y * r); }
    return vec2<f32>(0.0, 0.0);
}

struct Proj { seg: u32, t: f32, point: vec2<f32>, tangent: vec2<f32>, }

fn project_at(pos: vec2<f32>) -> Proj {
    var best = Proj(0u, 0.0, pt(0u), tg(0u));
    var best_d = 3.4028235e38;
    var has = false;
    for (var i = 0u; i + 1u < p.n_points; i = i + 1u) {
        let a = pt(i);
        let ab = sub2(pt(i + 1u), a);
        let len2 = rmax(dot2(ab, ab), 1e-6);
        let t = rclamp(dv(dot2(sub2(pos, a), ab), len2), 0.0, 1.0);
        let q = madd2(a, ab, t);
        let dq = sub2(pos, q);
        let d = dot2(dq, dq);
        if (!has || d < best_d) {
            has = true;
            best_d = d;
            best = Proj(i, t, q, normalize_or_zero(ab));
        }
    }
    return best;
}
fn lateral_offset(pr: Proj, pos: vec2<f32>) -> f32 {
    let nl = vec2<f32>(-pr.tangent.y, pr.tangent.x);
    return rclamp(dot2(sub2(pos, pr.point), nl), -p.line_half_width, p.line_half_width);
}
fn lookahead_offset(pr: Proj, pos: vec2<f32>, s: f32) -> f32 {
    let i = pr.seg;
    let seg_len = rmax(nf(arc(i + 1u) - arc(i)), 1e-4);
    let s0 = nf(arc(i) + nf(pr.t * seg_len));
    let tgt = rem_euclid(nf(s0 + s), rmax(p.total_len, 1e-4));
    var j = 0u;
    for (var k = 0u; k + 1u < p.n_points; k = k + 1u) {
        if (arc(k) <= tgt && tgt <= arc(k + 1u)) { j = k; break; }
    }
    let seg_l = rmax(nf(arc(j + 1u) - arc(j)), 1e-4);
    let u = rclamp(dv(nf(tgt - arc(j)), seg_l), 0.0, 1.0);
    let d = sub2(pt(j + 1u), pt(j));
    let look = madd2(pt(j), d, u);
    let tan = tg(j);
    let nl = vec2<f32>(-tan.y, tan.x);
    return rclamp(dot2(sub2(pos, look), nl), -p.line_half_width, p.line_half_width);
}
fn lookahead_heading(pr: Proj, forward_in: vec2<f32>, distance: f32) -> f32 {
    if (p.n_points < 2u || p.total_len <= 1e-4) { return 0.0; }
    let i = pr.seg;
    let seg_len = rmax(nf(arc(i + 1u) - arc(i)), 1e-4);
    let current = nf(arc(i) + nf(pr.t * seg_len));
    let tgt = rem_euclid(nf(current + rmax(distance, 0.0)), p.total_len);
    var cnt = 0u;
    for (var k = 0u; k < p.n_points; k = k + 1u) {
        if (arc(k) <= tgt) { cnt = cnt + 1u; }
    }
    let seg = min(select(0u, cnt - 1u, cnt > 0u), p.n_points - 2u);
    let tt = normalize_or_zero(sub2(pt(seg + 1u), pt(seg)));
    let fw = normalize_or_zero(forward_in);
    if (dot2(tt, tt) < 1e-6 || dot2(fw, fw) < 1e-6) { return 0.0; }
    let cross = nf(fw.x * tt.y) - nf(fw.y * tt.x);
    let d = rclamp(dot2(fw, tt), -1.0, 1.0);
    return rclamp(dv(atan2_glibc(cross, d), FRAC_PI_2), -1.0, 1.0);
}
// `wall_probes::distance` (DDA). hypot evaluated in f64.
fn ray_distance(px: f32, pz: f32, dx: f32, dz: f32, horizon: f32, holes: bool) -> f32 {
    let mag = f32(sqrt(f64(dx) * f64(dx) + f64(dz) * f64(dz)));
    if (mag <= 1e-6) { return horizon; }
    let rx = dv(dx, mag);
    let rz = dv(dz, mag);
    var cx = i32(round_away(dv(px, p.cell_size)));
    var cz = i32(round_away(dv(pz, p.cell_size)));
    if (obstacle(cx, cz, holes)) { return 0.0; }
    var sx = 0;
    var sz = 0;
    var nx = 3.4028235e38;
    var nz = 3.4028235e38;
    var ddx = 3.4028235e38;
    var ddz = 3.4028235e38;
    if (abs(rx) > 1e-6) {
        sx = select(-1, 1, rx > 0.0);
        let b = nf(nf(f32(cx) + nf(0.5 * f32(sx))) * p.cell_size);
        nx = rmax(dv(nf(b - px), rx), 0.0);
        ddx = dv(p.cell_size, abs(rx));
    }
    if (abs(rz) > 1e-6) {
        sz = select(-1, 1, rz > 0.0);
        let b = nf(nf(f32(cz) + nf(0.5 * f32(sz))) * p.cell_size);
        nz = rmax(dv(nf(b - pz), rz), 0.0);
        ddz = dv(p.cell_size, abs(rz));
    }
    let iters = 2u * p.grid_size + 2u;
    var result = horizon;
    for (var it = 0u; it < iters; it = it + 1u) {
        let crossing = rmin(nx, nz);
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
    obst_hit = false;
    if (in_box(cx, cz)) { obst_hit = true; return true; }
    let ng = i32(p.grid_size);
    if (cx < 0 || cx >= ng || cz < 0 || cz >= ng) { return true; }
    let v = grid[u32(cz) * p.grid_size + u32(cx)];
    return v == 2u || (holes && v == 3u);
}
fn pos_of(i: u32) -> vec2<f32> { return vec2<f32>(ph(i, p.off_pos), ph(i, p.off_pos + 2u)); }
// Pass 1: poses, wall probes, reverse probe, grass voxel.
// gpuloop: one workgroup of 32 threads per car (dispatch n workgroups). The 22 vision rays
// and the 3 continuous wall rays (independent DDA walks, ~1 per thread) run in parallel;
// thread 0 then does the rest of the serial body with those distances. Each ray is the same
// call with the same arguments as before; only `obst_hit` of the front ray and the OR of
// every thread's numeric-edge flag cross threads.
var<workgroup> sp_dist: array<f32, 3>;
var<workgroup> sp_box_front: u32;
var<workgroup> sp_edge: array<u32, 32>;
@compute @workgroup_size(32)
fn sense_probes(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wid.x;
    let t = lid.x;
    if (i >= p.n_beings) { return; }
    obst_being = i;
    {
        let px = ph(i, p.off_pos);
        let pz = ph(i, p.off_pos + 2u);
        let fx = ph(i, p.off_fwd);
        let fz = ph(i, p.off_fwd + 2u);
        if ((p.vision_flags & 3u) != 0u && t < 22u) {
            let c = bitcast<f32>(RAY_CS[t].x);
            let s = bitcast<f32>(RAY_CS[t].y);
            let dx = nf(nf(fx * c) + nf(-fz * s));
            let dz = nf(nf(fz * c) + nf(fx * s));
            var hz = 150.0;
            if (t >= 16u && t < 19u) { hz = 40.0; }
            vision[i * VISION_STRIDE + t] = ray_distance(px, pz, dx, dz, hz, true);
        }
        if (p.continuous != 0u && t >= 22u && t < 25u) {
            var d = 0.0;
            if (t == 22u) { d = ray_distance(px, pz, fz, -fx, 40.0, false); }
            else if (t == 23u) { d = ray_distance(px, pz, -fz, fx, 40.0, false); }
            else {
                d = ray_distance(px, pz, fx, fz, 50.0, true);
                sp_box_front = select(0u, 1u, obst_hit && d < 50.0);
            }
            sp_dist[t - 22u] = d;
        }
    }
    sp_edge[t] = select(0u, 1u, numeric_edge);
    workgroupBarrier();
    if (t != 0u) { return; }
    for (var k = 1u; k < 32u; k = k + 1u) {
        if (sp_edge[k] != 0u) { numeric_edge = true; }
    }
    sense_probes_tail(i);
}

fn sense_probes_tail(i: u32) {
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
    var box_front = false;
    if (p.continuous != 0u) {
        // gpuloop: walked by threads 22..24 (same calls).
        dist_l = sp_dist[0];
        dist_r = sp_dist[1];
        dist_f = sp_dist[2];
        // visao step B: the front distance was set by the box (its stopping cell).
        box_front = sp_box_front != 0u;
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
            if (!found_l && voxel_at(px - nf(perp_x * sd), pz - nf(perp_z * sd)) == 2u) { dist_l = sd; found_l = true; }
            if (!found_r && voxel_at(px + nf(perp_x * sd), pz + nf(perp_z * sd)) == 2u) { dist_r = sd; found_r = true; }
        }
        var found_f = false;
        for (var k = 1u; k <= 10u; k = k + 1u) {
            let sd = 3.0 * f32(k);
            let v = voxel_at(px + nf(fx * sd), pz + nf(fz * sd));
            if (!found_f && (v == 2u || v == 3u)) { dist_f = sd; found_f = true; }
        }
    }
    var fwd_dist = 30.0;
    var found = false;
    for (var k = 1u; k <= 10u; k = k + 1u) {
        let sd = f32(k);
        let wx = px + nf(fx * sd);
        let wz = pz + nf(fz * sd);
        let v = voxel_at(wx, wz);
        let bx = in_box(i32(round_away(dv(wx, p.cell_size))), i32(round_away(dv(wz, p.cell_size))));
        if (!found && (v == 2u || v == 3u || bx)) { fwd_dist = sd; found = true; }
    }
    let tb = i * p.temporal_stride;
    temporal[tb + 16u] = dist_l;
    temporal[tb + 17u] = dist_r;
    temporal[tb + 18u] = dist_f;
    var ri = race_in[i];
    ri.wall_close = select(0u, 1u, min(dist_f, min(dist_l, dist_r)) < 3.0);
    ri.fwd_dist = fwd_dist;
    race_in[i] = ri;
    let grass = select(0u, 1u, voxel_at(px, pz) == 0u);
    if ((p.vision_flags & 3u) != 0u) {
        // visao: the 22 rays use the exact DDA of the probes above (host:
        // `wall_probes::vision_row`). dir = fwd*cos + right*sin, right = (-fz, fx).
        // gpuloop: the 22 rays were written by threads 0..21 of the workgroup.
        let vb = i * VISION_STRIDE;
        let vx = ph(i, p.off_vel);
        let vz = ph(i, p.off_vel + 2u);
        vision[vb + 22u] = nf(nf(vx * fx) + nf(vz * fz));
        let g = phys[i * p.phys_stride_words + p.off_gear];
        var dir23 = select(select(0.0, 0.5, g == 1u), 1.0, g == 0u);
        // junto-fix F5 --reverse-by-throttle: which way the shift goes (race_in carries the shift
        // target in this mode; host `vision::dir_value`).
        if ((p.vision_flags & 64u) != 0u && g == 1u) { dir23 = select(0.375, 0.625, race_in[i].shift_target == 1u); }
        vision[vb + 23u] = dir23;
    }
    // junto-fix --sense-wheel-slip / --sense-steer-limit (host `wall_probes::vision_row`,
    // `vision::wheel_slip_value` / `steer_limit_deg`, same operations).
    if ((p.vision_flags & 8u) != 0u) {
        let vb = i * VISION_STRIDE;
        let w = p.off_wheels;
        vision[vb + 24u] = rmax(rmax(abs(ph(i, w + 1u)), abs(ph(i, w + 9u))),
            rmax(abs(ph(i, w + 17u)), abs(ph(i, w + 25u))));
    }
    if ((p.vision_flags & 16u) != 0u) {
        let vb = i * VISION_STRIDE;
        let vx = ph(i, p.off_vel);
        let vz = ph(i, p.off_vel + 2u);
        let vs = sq(nf(vx * vx) + nf(vz * vz));
        var msd = 35.0;
        if (vs >= 15.0) { msd = rmax(35.0 - nf(nf(vs - 15.0) * 0.4), 12.0); }
        vision[vb + 25u] = msd;
    }
    sense_out[i] = SenseOut(dist_l, dist_r, dist_f,
        grass | select(0u, 2u, numeric_edge) | select(0u, 4u, box_front));
}

// ── gpuloop: workgroup-parallel racing-line search (one workgroup of LW threads per car) ──
// `sense_line` used to walk every racing-line segment in ONE thread per car (corrected f64
// division per segment, `normalize_or_zero` on every improving one) plus nine more walks for
// the look-ahead channels: ~1.4 ms per tick. The walks are spread over the workgroup; the
// scalar remainder is computed by every thread from the same values (identical results) and
// only thread 0 writes. Exactness of each replacement is argued at the function.
const LW: u32 = 256u;
var<workgroup> wl_u: array<u32, 256>;
var<workgroup> wl_f: array<f32, 256>;
var<workgroup> wl_h: array<u32, 256>;

// op 0: min, 1: max, 2: sum, 3: or (u32). Called from uniform control flow by all threads.
fn wg_reduce_u(v: u32, t: u32, op: u32) -> u32 {
    wl_u[t] = v;
    workgroupBarrier();
    for (var s = LW / 2u; s > 0u; s = s >> 1u) {
        if (t < s) {
            let a = wl_u[t];
            let b = wl_u[t + s];
            var r = a;
            if (op == 0u) { r = min(a, b); } else if (op == 1u) { r = max(a, b); }
            else if (op == 2u) { r = a + b; } else { r = a | b; }
            wl_u[t] = r;
        }
        workgroupBarrier();
    }
    let r = wl_u[0];
    workgroupBarrier();
    return r;
}

// Segment i of `project_at`: squared distance d and the projection parameter t.
fn seg_proj(pos: vec2<f32>, i: u32) -> vec2<f32> {
    let a = pt(i);
    let ab = sub2(pt(i + 1u), a);
    let len2 = rmax(dot2(ab, ab), 1e-6);
    let t = rclamp(dv(dot2(sub2(pos, a), ab), len2), 0.0, 1.0);
    let q = madd2(a, ab, t);
    let dq = sub2(pos, q);
    return vec2<f32>(dot2(dq, dq), t);
}

// `project_at`. The serial loop takes segment 0 unconditionally, then segment i whenever
// d_i < best_d (strict; a NaN never replaces, a NaN d_0 is never replaced) and calls
// `normalize_or_zero` on every segment it takes. Segment i is taken iff d_i < acc(i), acc(i)
// being that running value before i: d_0 if d_0 is NaN, else the minimum of the non-NaN
// d_0..d_{i-1}. Threads own contiguous chunks; acc at a chunk start comes from the minimum
// of the earlier chunks; each thread then replays the serial rule over its chunk (same
// taken set, so the same `normalize_or_zero` calls and numeric-edge flags), and the result
// is the last taken segment overall.
fn project_at_wg(pos: vec2<f32>, t: u32) -> Proj {
    let nseg = p.n_points - 1u;
    let chunk = (nseg + LW - 1u) / LW;
    let lo = min(t * chunk, nseg);
    let hi = min(lo + chunk, nseg);
    let d0 = seg_proj(pos, 0u).x;
    // minimum of the non-NaN d in this chunk (has = any)
    var m = 0.0;
    var has = false;
    for (var i = lo; i < hi; i = i + 1u) {
        let d = seg_proj(pos, i).x;
        if (!is_nan32(d) && (!has || d < m)) { m = d; has = true; }
    }
    wl_f[t] = m;
    wl_h[t] = select(0u, 1u, has);
    workgroupBarrier();
    var acc = d0;
    if (!is_nan32(d0)) {
        for (var k = 0u; k < t; k = k + 1u) {
            if (wl_h[k] != 0u && wl_f[k] < acc) { acc = wl_f[k]; }
        }
    }
    workgroupBarrier();
    var last = 0xffffffffu;
    for (var i = lo; i < hi; i = i + 1u) {
        let d = seg_proj(pos, i).x;
        if (i == 0u || d < acc) {
            acc = d;
            last = i;
            let ab = sub2(pt(i + 1u), pt(i));
            let unused = normalize_or_zero(ab); // numeric-edge flags of the serial call
        }
    }
    let lt = select(last, 0u, last == 0xffffffffu);
    let win = wg_reduce_u(lt, t, 1u);
    let a = pt(win);
    let ab = sub2(pt(win + 1u), a);
    let tw = seg_proj(pos, win).y;
    return Proj(win, tw, madd2(a, ab, tw), normalize_or_zero(ab));
}

// `lookahead_offset`; the search loop takes the FIRST k with arc(k) <= tgt <= arc(k+1)
// (j = 0 when none): the minimum such k over all threads.
fn lookahead_offset_wg(pr: Proj, pos: vec2<f32>, s: f32, t: u32) -> f32 {
    let i = pr.seg;
    let seg_len = rmax(nf(arc(i + 1u) - arc(i)), 1e-4);
    let s0 = nf(arc(i) + nf(pr.t * seg_len));
    let tgt = rem_euclid(nf(s0 + s), rmax(p.total_len, 1e-4));
    var first = 0xffffffffu;
    for (var k = t; k + 1u < p.n_points; k = k + LW) {
        if (first == 0xffffffffu && arc(k) <= tgt && tgt <= arc(k + 1u)) { first = k; }
    }
    let f = wg_reduce_u(first, t, 0u);
    let j = select(f, 0u, f == 0xffffffffu);
    let seg_l = rmax(nf(arc(j + 1u) - arc(j)), 1e-4);
    let u = rclamp(dv(nf(tgt - arc(j)), seg_l), 0.0, 1.0);
    let d = sub2(pt(j + 1u), pt(j));
    let look = madd2(pt(j), d, u);
    let tan = tg(j);
    let nl = vec2<f32>(-tan.y, tan.x);
    return rclamp(dot2(sub2(pos, look), nl), -p.line_half_width, p.line_half_width);
}

// `lookahead_heading`; the count of arc(k) <= tgt is a sum over all threads.
fn lookahead_heading_wg(pr: Proj, forward_in: vec2<f32>, distance: f32, t: u32) -> f32 {
    if (p.n_points < 2u || p.total_len <= 1e-4) { return 0.0; }
    let i = pr.seg;
    let seg_len = rmax(nf(arc(i + 1u) - arc(i)), 1e-4);
    let current = nf(arc(i) + nf(pr.t * seg_len));
    let tgt = rem_euclid(nf(current + rmax(distance, 0.0)), p.total_len);
    var c = 0u;
    for (var k = t; k < p.n_points; k = k + LW) {
        if (arc(k) <= tgt) { c = c + 1u; }
    }
    let cnt = wg_reduce_u(c, t, 2u);
    let seg = min(select(0u, cnt - 1u, cnt > 0u), p.n_points - 2u);
    let tt = normalize_or_zero(sub2(pt(seg + 1u), pt(seg)));
    let fw = normalize_or_zero(forward_in);
    var r = 0.0;
    if (!(dot2(tt, tt) < 1e-6 || dot2(fw, fw) < 1e-6)) {
        let cross = nf(fw.x * tt.y) - nf(fw.y * tt.x);
        let d = rclamp(dot2(fw, tt), -1.0, 1.0);
        r = rclamp(dv(atan2_glibc(cross, d), FRAC_PI_2), -1.0, 1.0);
    }
    return r;
}

// Pass 2: racing-line channels, curve horizons and the curvature risk (temporal 28).
// gpuloop: one workgroup per car (dispatch n workgroups), see `project_at_wg`.
@compute @workgroup_size(256)
fn sense_line(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wid.x;
    let t = lid.x;
    if (i >= p.n_beings) { return; }
    let tb = i * p.temporal_stride;
    if (t == 0u) {
        for (var k = 0u; k < 6u; k = k + 1u) { temporal[tb + 10u + k] = 0.0; }
        for (var k = 0u; k < 7u; k = k + 1u) { temporal[tb + 66u + k] = 0.0; }
        temporal[tb + 28u] = 0.0;
    }
    if (p.n_points < 2u) { return; }
    let si = sense_in[i];
    let pos2 = pos_of(i);
    let pr = project_at_wg(pos2, t);
    let hw = p.half_width;
    let dl = temporal[tb + 16u];
    let dr = temporal[tb + 17u];
    let df = temporal[tb + 18u];
    let c10 = rclamp(dv(lateral_offset(pr, pos2), hw), -1.0, 1.0);
    let c12 = rclamp(dv(lookahead_offset_wg(pr, pos2, 5.0, t), hw), -1.0, 1.0);
    let c13 = rclamp(dv(df, hw * 3.0), 0.0, 1.0);
    let c14 = rclamp(dv(dl + dr, hw * 4.0), 0.0, 1.0);
    let c15 = rclamp(dv(rmin(dl, dr), hw * 1.5), 0.0, 1.0);
    let c66 = lookahead_heading_wg(pr, pr.tangent, si.h0, t);
    let c67 = lookahead_heading_wg(pr, pr.tangent, si.h1, t);
    let c68 = lookahead_heading_wg(pr, pr.tangent, si.h2, t);
    let c69 = lookahead_heading_wg(pr, pr.tangent, 350.0, t);
    let c70 = lookahead_heading_wg(pr, pr.tangent, 200.0, t);
    let c71 = lookahead_heading_wg(pr, pr.tangent, 275.0, t);
    let c72 = lookahead_heading_wg(pr, pr.tangent, 260.0, t);
    let kappa = abs(dv(lookahead_heading_wg(pr, pr.tangent, 30.0, t) * FRAC_PI_2, 30.0));
    let vx = ph(i, p.off_vel);
    let vz = ph(i, p.off_vel + 2u);
    let speed_sq = nf(vx * vx) + nf(vz * vz);
    let c28 = rclamp(dv(speed_sq * kappa, bitcast<f32>(p.g_mu_bits)), 0.0, 1.0);
    let edge = wg_reduce_u(select(0u, 1u, numeric_edge), t, 3u);
    if (t == 0u) {
        temporal[tb + 10u] = c10;
        temporal[tb + 12u] = c12;
        temporal[tb + 13u] = c13;
        temporal[tb + 14u] = c14;
        temporal[tb + 15u] = c15;
        temporal[tb + 66u] = c66;
        temporal[tb + 67u] = c67;
        temporal[tb + 68u] = c68;
        temporal[tb + 69u] = c69;
        temporal[tb + 70u] = c70;
        temporal[tb + 71u] = c71;
        temporal[tb + 72u] = c72;
        temporal[tb + 28u] = c28;
        if (edge != 0u) { sense_out[i].on_grass = sense_out[i].on_grass | 2u; }
    }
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
    let speed = sq(nf(vx * vx) + nf(vz * vz));
    var align = 1.0;
    if (speed > 0.1) { align = rclamp(dv(nf(vx * fx) + nf(vz * fz), speed), -1.0, 1.0); }
    let rpm = ph(i, p.off_rpm);
    let max_rpm = ph(i, p.off_max_rpm);
    var rpm_r = 0.0;
    if (max_rpm > 0.0) { rpm_r = rclamp(dv(rpm, max_rpm), 0.0, 1.0); }
    let tt = nf(nf(nf(ph(i, p.off_wheels + 4u) + ph(i, p.off_wheels + 12u)) + ph(i, p.off_wheels + 20u))
        + ph(i, p.off_wheels + 28u)) * 0.25;
    let fb = F64_HEAD + i * F64_STRIDE;
    let time_life = rclamp(dv(f32(f64s[fb]), f32(p.life_cap)), 0.0, 1.0);
    let r = race_in[i];
    let temp_motor = rclamp(dv(ph(i, p.off_engine_temp) - 20.0, 130.0), 0.0, 1.0);
    let steer = ph(i, p.off_steer);
    temporal[tb + 20u] = align;
    temporal[tb + 21u] = speed;
    temporal[tb + 22u] = nf(vx * lx) + nf(vz * lz);
    temporal[tb + 23u] = rmin(time_life, 1.0 - rclamp(r.dano, 0.0, 1.0));
    temporal[tb + 24u] = rpm_r;
    temporal[tb + 25u] = f32(phys[i * p.phys_stride_words + p.off_gear]);
    // #313 --engine-strain: ch70 carries the damage (the tyre temperature it carried is a
    // constant 0.5 without the thermal model) and ch74 the engine strain (|steer| it
    // carried is already ch121).
    if (p.strain_on != 0u) {
        temporal[tb + 26u] = rclamp(r.dano, 0.0, 1.0);
    } else {
        temporal[tb + 26u] = rclamp(tt, 0.0, 1.0);
    }
    temporal[tb + 27u] = temp_motor;
    temporal[tb + 29u] = select(0.0, 1.0, (sense_out[i].on_grass & 1u) != 0u);
    if (p.strain_on != 0u) {
        let es = engine_strain(ph(i, p.off_drive), ph(i, p.off_brake), ph(i, p.off_brake_max));
        temporal[tb + 30u] = rclamp(es, 0.0, 1.0);
    } else {
        temporal[tb + 30u] = rclamp(abs(steer), 0.0, 1.0);
    }
    temporal[tb + 31u] = rclamp(f32(r.stagnation) * 0.015625, 0.0, 1.0);
    for (var k = 33u; k < 49u; k = k + 1u) { temporal[tb + k] = 0.0; }
    var slip = 0.0;
    if (speed > 1.0) {
        let inv = dv(1.0, speed);
        slip = nf(fx * nf(vz * inv)) - nf(fz * nf(vx * inv));
    }
    temporal[tb + 49u] = rclamp(slip, -1.0, 1.0);
    temporal[tb + 50u] = si.joy_tick;
    temporal[tb + 51u] = dv(si.joy_streak, 5.0);
    temporal[tb + 52u] = select(0.0, 1.0, abs(ph(i, p.off_av_y)) > 1.5 && speed < 2.0);
    temporal[tb + 53u] = 0.0;
    temporal[tb + 54u] = si.edge6;
    temporal[tb + 55u] = si.edge7;
    temporal[tb + 56u] = rclamp(steer, -1.0, 1.0);
    temporal[tb + 57u] = rclamp(ph(i, p.off_brake), 0.0, 1.0);
    for (var k = 58u; k < 66u; k = k + 1u) { temporal[tb + k] = 0.0; }
    if (p.fuel_tank_on != 0u) {
        let cap = max(f64s[fb + 8u], 1e-9lf);
        temporal[tb + 61u] = rclamp(f32(f64s[fb + 1u] / cap), 0.0, 1.0);
    } else {
        temporal[tb + 61u] = 1.0;
    }
    if (p.body_on != 0u) {
        temporal[tb + 64u] = rclamp(tt, 0.0, 1.0);
        temporal[tb + 65u] = temp_motor;
    }
    var ri = r;
    ri.speed = speed;
    ri.rpm = rpm;
    ri.max_rpm1 = max(max_rpm, 1.0);
    let rpm_frac = dv(rpm, rmax(max_rpm, 1.0));
    ri.rpm_high = select(0u, 1u, rpm_frac > 0.9);
    ri.rpm_excess = select(0.0, rmin(dv(rpm_frac - 0.9, 0.1), 1.5), rpm_frac > 0.9);
    race_in[i] = ri;
    if (numeric_edge) { sense_out[i].on_grass = sense_out[i].on_grass | 2u; }
}
