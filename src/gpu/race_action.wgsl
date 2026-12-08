// Race-v1 action stage on the GPU (gputick S3).
//
// Ports, operation by operation, the host code of `gpu_evolve::context::tick` that ran
// between the first readback and the physics upload:
//   race_reverse : the reverse state machine (legacy inline arm or `reverse_controller::step_v2`)
//   race_action  : alive gate, `native_action::map_native_action` (KAN spline head or linear head,
//                  slow modulation, steering EMA, brake gate), reverse override / post-reverse
//                  lockout / normal gear rules, hidden damage D4 and the automatic/neural gearbox,
//                  then the command written into the physics input record, plus memory0.
//
// Bit identity with the host (Rust, f32, no FMA):
// * every product that feeds an addition passes through `nf()`, an XOR with a runtime zero,
//   so the shader compiler cannot contract mul+add into one fused operation;
// * literal zeros that the host adds (hippocampus bias) come from a uniform, never a literal,
//   so `x + 0.0` cannot be folded away (it turns -0.0 into +0.0 on the host);
// * Rust `clamp`/`min`/`max` are written as the same comparisons the Rust code performs;
// * no division and no transcendental: the host uploads speed (sqrt) and the rpm excess
//   (division); `(x + 2) / 4` is the exact `* 0.25`.

struct RaceParams {
    n_beings: u32,
    zero_bits: u32,          // always 0, opaque to the compiler (FMA barrier)
    intent_stride: u32,      // 96 (brain buf_intent) or 4 (modular buf_out)
    intent_has_shift: u32,   // 1: intent[3]/[4] are the neural shift edges; 0: they are 0.0
    slow_on: u32,            // 1: read slow_out; 0: slow = [0,0,0]
    head_linear: u32,
    arb_signed: u32,
    reverse_v2: u32,
    gearbox_mode: u32,
    gear_ceiling: u32,
    phys_stride_words: u32,  // 92 (368 B)
    off_throttle: u32,
    off_brake: u32,
    off_steer: u32,
    off_gear: u32,
    temporal_stride: u32,
    dt: f32,
    steer_alpha: f32,
    slow_steer_auth: f32,
    damage_scale: f32,
    hip_zero: f32,           // 0.0 from the host (hippocampus bias is off on this path)
    wall_near_m: f32,
    rev_trigger_dist: f32,
    rev_trigger_speed: f32,
    rev_min_duration: f32,
    rev_max_duration: f32,
    rev_exit_clear: f32,
    rev_post_lockout: f32,
    rev_pedal: f32,
    rev_stag_ticks: u32,
    digest_stride: u32,
    manual_rev: u32,         // visao: 0 = automatic reverse; k+1 = manual, command at intents[ib+k]
    // carro (honest car): bit0 no control damage (no D4), bit1 single pedal axis,
    // bit2 actuator stage (rate limits / single pedal); 0 = historical path.
    honest: u32,
    step_thr: f32,           // max throttle travel per tick (4.0 = no limit)
    step_steer: f32,
    step_brake: f32,
    off_vel: u32,            // junto-fix K4: physics-state word offsets of vel and fwd
    off_fwd: u32,
    _pad_k4a: u32,
    _pad_k4b: u32,
}

// Host → GPU, one per being (20 words).
struct RaceIn {
    alive_mask: u32,       // unused since gputick S4 (the life loop runs on the GPU)
    prev_steer: f32,
    speed: f32,            // |vel| of the pre-physics state, computed on the host
    rpm_excess: f32,       // ((rpm/max(max_rpm,1) - 0.9)/0.1).min(1.5), host
    rpm_high: u32,         // rpm/max(max_rpm,1) > 0.9
    wall_close: u32,       // min(dist_wall_f, min(dist_wall_l, dist_wall_r)) < 3.0
    dano: f32,
    shift_cooldown: f32,
    shift_up_prev: f32,
    shift_down_prev: f32,
    rpm: f32,
    max_rpm1: f32,         // max(max_rpm, 1.0)
    rev_remaining: f32,
    rev_lockout: f32,
    rev_failures: u32,
    rev_since: f32,
    fwd_dist: f32,
    stagnation: u32,
    shift_timer: f32,      // visao A2 --manual-reverse: remaining shift time (s)
    shift_target: u32,     // visao A2: 1 = shifting to reverse, 0 = to forward
}

// Reverse state after this tick's step (8 words).
struct RaceState {
    remaining: f32,
    lockout: f32,
    failures: u32,
    since: f32,
    reset: u32,
    life_bits: u32,        // written by race_body.wgsl `race_life` (gputick S4)
    _p1: u32,
    _p2: u32,
}

// GPU → host, one per being (20 words).
struct RaceOut {
    throttle: f32,
    steer: f32,
    brake: f32,
    gear: u32,
    dano: f32,
    shift_cooldown: f32,
    shift_up_prev: f32,
    shift_down_prev: f32,
    lap_damage: f32,
    flags: u32,            // bit0 alive, bit1 D4 damage applied
    rev_remaining: f32,
    rev_lockout: f32,
    rev_failures: u32,
    rev_since: f32,
    rev_reset: u32,
    raw0: f32,
    raw1: f32,
    raw2: f32,
    mem0: f32,
    raw_rev_bits: u32,     // visao: raw reverse command bits under --manual-reverse
    // carro: the command before the single pedal and the actuators (0 when honest == 0).
    cmd_thr: f32,
    cmd_steer: f32,
    cmd_brake: f32,
    _p3: u32,
}

const HONEST_NO_DAMAGE: u32 = 1u;
const HONEST_SINGLE_PEDAL: u32 = 2u;
const HONEST_ACTUATORS: u32 = 4u;
const HONEST_NO_BRAKE_GATE: u32 = 8u;   // #313: the brake works at every speed
const HONEST_REV_BY_THROTTLE: u32 = 16u; // junto-fix R1: negative throttle = reverse (drive.rs)
const HONEST_ROAD_GEARBOX: u32 = 32u;    // junto-fix R2: speed-based five-gear box (drive.rs)
// junto-fix R2 upshift (85 % of the gear's redline speed) and downshift (70 % of the lower
// gear's redline speed) speeds, m/s, of internal gear g (host `drive::ROAD_UP`/`ROAD_DOWN`).
fn road_up(g: u32) -> f32 {
    switch g { case 2u: {return 7.103;} case 3u: {return 11.341;} case 4u: {return 15.513;} default: {return 27.933;} }
}
// junto-fix F3: the forward gear that matches `v` when forward (re)engages from neutral or reverse.
fn road_engage(v: f32, teto: u32) -> u32 {
    var g = 2u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (g < teto && g <= 5u && v >= road_up(g)) { g = g + 1u; }
    }
    return g;
}
// junto-fix K4: the speed re-engage uses: 0 when the car rolls backward (vel·fwd < 0), else |v|
// (host `drive::engage_speed`, same operations).
fn engage_speed(pb: u32, speed: f32) -> f32 {
    let vl = nf(bitcast<f32>(phys_in[pb + p.off_vel]) * bitcast<f32>(phys_in[pb + p.off_fwd]))
        + nf(bitcast<f32>(phys_in[pb + p.off_vel + 2u]) * bitcast<f32>(phys_in[pb + p.off_fwd + 2u]));
    return select(speed, 0.0, vl < 0.0);
}
fn road_down(g: u32) -> f32 {
    switch g { case 3u: {return 5.85;} case 4u: {return 9.34;} case 5u: {return 12.775;} default: {return 20.58;} }
}

// carro: actuator travel toward the target, at most `step` (host `honest_car::toward`).
fn toward(cur: f32, tgt: f32, step: f32) -> f32 {
    if (tgt > cur) { return rmin(cur + step, tgt); }
    return rmax(cur - step, tgt);
}

@group(0) @binding(0) var<uniform> p: RaceParams;
@group(0) @binding(1) var<storage, read> race_in: array<RaceIn>;
@group(0) @binding(2) var<storage, read> knots: array<f32>;        // 36 per being
@group(0) @binding(3) var<storage, read> intents: array<f32>;
@group(0) @binding(4) var<storage, read> slow_out: array<f32>;     // 3 per being
@group(0) @binding(5) var<storage, read> digest: array<f32>;       // digest_stride per being
@group(0) @binding(6) var<storage, read_write> race_state: array<RaceState>;
@group(0) @binding(7) var<storage, read_write> phys_in: array<u32>;
@group(0) @binding(8) var<storage, read_write> mem0: array<f32>;
@group(0) @binding(9) var<storage, read_write> race_out: array<RaceOut>;
@group(0) @binding(10) var<storage, read_write> temporal: array<f32>;

const KNOTS: u32 = 12u;

// FMA barrier: identity on the bits, invisible to the optimiser.
fn nf(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p.zero_bits);
}

// Rust `f32::clamp`: `if x < lo { lo }`, then `if x > hi { hi }`.
fn rclamp(x: f32, lo: f32, hi: f32) -> f32 {
    var y = x;
    if (y < lo) { y = lo; }
    if (y > hi) { y = hi; }
    return y;
}
// NaN test on the bits (a float self-compare may be folded by the optimiser).
fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
// Rust `f32::max(a, b)` / `min`: a NaN operand is dropped (the other one is returned).
fn rmax(a: f32, b: f32) -> f32 {
    if (is_nan(a)) { return b; }
    if (is_nan(b)) { return a; }
    return select(a, b, b > a);
}
fn rmin(a: f32, b: f32) -> f32 {
    if (is_nan(a)) { return b; }
    if (is_nan(b)) { return a; }
    return select(a, b, b < a);
}

// `universe::kan::eval_knots`.
fn eval_knots(being: u32, out_idx: u32, x: f32) -> f32 {
    let xc = rclamp(x, -2.0, 2.0);
    let u = (xc + 2.0) * 0.25;
    let fpos = u * f32(KNOTS - 1u);
    // Rust `fpos.floor() as usize` saturates NaN to 0.
    let i0 = select(u32(floor(fpos)), 0u, is_nan(fpos));
    let i1 = min(i0 + 1u, KNOTS - 1u);
    let frac = nf(fpos) - f32(i0);
    let base = being * 36u + out_idx * KNOTS;
    let a = knots[base + i0];
    let b = knots[base + i1];
    return rclamp(a + nf((b - a) * frac), -1.0, 1.0);
}

fn head(being: u32, out_idx: u32, raw: f32) -> f32 {
    if (p.head_linear != 0u) {
        return rclamp(raw, -1.0, 1.0);
    }
    return eval_knots(being, out_idx, raw);
}

@compute @workgroup_size(64)
fn race_reverse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let r = race_in[i];
    var rem = r.rev_remaining;
    var lock = r.rev_lockout;
    var fail = r.rev_failures;
    var since = r.rev_since;
    var reset = 0u;
    let dt = p.dt;
    if (p.manual_rev != 0u) {
        // visao --manual-reverse: no automatic reverse maneuver at all; the gear is the
        // brain's decision (race_action). The state stays idle.
        rem = 0.0;
        lock = 0.0;
        fail = 0u;
        since = since + dt;
    } else if (p.reverse_v2 == 0u) {
        // Historical inline controller (context.rs, default arm).
        if (lock > 0.0) {
            lock = rmax(lock - dt, 0.0);
        }
        if (rem <= 0.0 && lock <= 0.0 && r.fwd_dist < p.rev_trigger_dist
            && r.speed < p.rev_trigger_speed && r.stagnation > p.rev_stag_ticks) {
            if (since < 5.0) {
                fail = min(fail + 1u, 255u);
            } else {
                fail = 0u;
            }
            let escala = 1.0 + nf(f32(min(fail, 4u)) * 0.75);
            rem = p.rev_min_duration * escala;
            reset = 1u;
        }
        since = since + dt;
        if (rem > 0.0) {
            let nr = rem - dt;
            if (r.fwd_dist > p.rev_exit_clear || nr > p.rev_max_duration) {
                rem = 0.0;
                since = 0.0;
                lock = p.rev_post_lockout;
            } else {
                rem = rmax(nr, 0.0);
            }
        }
    } else {
        // `reverse_controller::step_v2` (exit clearance = trigger distance).
        let dts = rmax(dt, 0.0);
        since = since + dts;
        lock = rmax(lock - dts, 0.0);
        var done = false;
        if (rem > 0.0) {
            done = true;
            if (r.fwd_dist >= p.rev_trigger_dist) {
                rem = 0.0;
                lock = p.rev_post_lockout;
                since = 0.0;
            } else {
                rem = rmax(rem - dts, 0.0);
                if (rem <= 0.0) {
                    rem = 0.0;
                    lock = p.rev_post_lockout;
                    since = 0.0;
                }
            }
        }
        if (!done && !(lock > 0.0)) {
            let triggered = r.fwd_dist < p.rev_trigger_dist && r.speed < p.rev_trigger_speed
                && r.stagnation > p.rev_stag_ticks;
            if (triggered) {
                if (since < 5.0) {
                    fail = select(fail + 1u, 0xffffffffu, fail == 0xffffffffu);
                } else {
                    fail = 0u;
                }
                let scale = 1.0 + nf(f32(min(fail, 4u)) * 0.75);
                rem = rmax(rmin(p.rev_min_duration * scale, p.rev_max_duration) - dts, 0.0);
                reset = 1u;
            }
        }
        // `states[i].re_falhas = failures.min(u8::MAX)`.
        fail = min(fail, 255u);
    }
    race_state[i] = RaceState(rem, lock, fail, since, reset, 0u, 0u, 0u);
    // ch89 source (temporal slot 32), as `update_extra_temporal` wrote it.
    temporal[i * p.temporal_stride + 32u] = rem;
}

@compute @workgroup_size(64)
fn race_action(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let r = race_in[i];
    let rs = race_state[i];
    let ib = i * p.intent_stride;
    let raw0 = intents[ib];
    let raw1 = intents[ib + 1u];
    let raw2 = intents[ib + 2u];
    var raw3 = 0.0;
    var raw4 = 0.0;
    if (p.intent_has_shift != 0u) {
        raw3 = intents[ib + 3u];
        raw4 = intents[ib + 4u];
    }
    var o: RaceOut;
    o.dano = r.dano;
    o.shift_cooldown = r.shift_cooldown;
    o.shift_up_prev = r.shift_up_prev;
    o.shift_down_prev = r.shift_down_prev;
    o.lap_damage = 0.0;
    o.flags = 0u;
    o.rev_remaining = rs.remaining;
    o.rev_lockout = rs.lockout;
    o.rev_failures = rs.failures;
    o.rev_since = rs.since;
    o.rev_reset = rs.reset;
    o.raw0 = raw0;
    o.raw1 = raw1;
    o.raw2 = raw2;
    o.raw_rev_bits = 0u;
    o.cmd_thr = 0.0;
    o.cmd_steer = 0.0;
    o.cmd_brake = 0.0;
    o._p3 = 0u;
    var raw_rev = 0.0;
    if (p.manual_rev != 0u) {
        raw_rev = intents[ib + p.manual_rev - 1u];
        o.raw_rev_bits = bitcast<u32>(raw_rev);
        // A2: the shift state travels in rev_lockout/rev_failures in this mode (a dead
        // car keeps it unchanged).
        o.rev_lockout = r.shift_timer;
        o.rev_failures = r.shift_target;
    }

    let pb = i * p.phys_stride_words;
    var gear = phys_in[pb + p.off_gear];
    let gear_in = gear;

    // gputick S4: the life loop ran on the GPU (`race_body.wgsl` `race_life`) just before
    // this pass. bit0: !(life_left <= 0) (mapping gate); bit1: life_left > 0 (D4 gate).
    let alive = (rs.life_bits & 1u) != 0u;
    let life_pos = (rs.life_bits & 2u) != 0u;

    var thr: f32;
    var steer: f32;
    var brake: f32;
    if (!alive) {
        thr = 0.0;
        brake = 1.0;
        steer = 0.0;
    } else {
        o.flags = 1u;
        var slow0 = 0.0;
        var slow1 = 0.0;
        var slow2 = 0.0;
        if (p.slow_on != 0u) {
            slow0 = slow_out[i * 3u];
            slow1 = slow_out[i * 3u + 1u];
            slow2 = slow_out[i * 3u + 2u];
        }
        // ── map_native_action ──
        let ah0 = head(i, 0u, raw0);
        let ah1 = head(i, 1u, raw1);
        let ah2 = head(i, 2u, raw2);
        let slow_inh = rmax(slow1, 0.0);
        let throttle_cap = 1.0 - nf(slow_inh * 0.8);
        var t_head = ah0;
        if (p.arb_signed == 0u) {
            t_head = rmax(ah0, 0.0);
        }
        let m_thr = rclamp((t_head + nf(slow0 * 0.5)) + p.hip_zero, 0.0, throttle_cap);
        let m_steer = rclamp((ah1 + nf(slow2 * p.slow_steer_auth)) + p.hip_zero, -1.0, 1.0);
        let fast_brake = rmax(ah2 + p.hip_zero, 0.0);
        let bb = rmin(fast_brake + nf(slow_inh * 0.8), 1.0);
        let filtered = rclamp(nf(r.prev_steer * (1.0 - p.steer_alpha)) + nf(m_steer * p.steer_alpha), -1.0, 1.0);
        var m_brake = bb;
        if ((p.honest & HONEST_SINGLE_PEDAL) != 0u) {
            // carro C3 (#312): ONE signed pedal on output row 0 (the slow brain and the
            // hippocampus are refused with it, so m_thr = max(ah0, 0)): its negative half
            // is the brake, at every speed. Output row 2 is not read. `0 - ah0` with a
            // uniform zero keeps +0 (host `honest_car::signed_pedal`).
            m_brake = rmax(p.hip_zero - ah0, 0.0);
        } else if (bb <= 0.0) {
            m_brake = 0.0;
        } else if (r.speed < 2.0 && (p.honest & HONEST_NO_BRAKE_GATE) == 0u) {
            m_brake = 0.0;
        }
        let is_reversing = rs.remaining > 0.0;
        let in_lockout = rs.lockout > 0.0;
        if (p.manual_rev != 0u) {
            // visao --manual-reverse (A2): every pedal and the wheel are the brain's.
            // A change of direction needs |v| < 2 m/s, a command above 0.5 (to reverse) or
            // below 0.3 (back to forward), and passes through neutral (gear 1, no drive)
            // for the shift time (p.rev_min_duration in this mode). Host mirror:
            // statics.rs `manual_reverse_step`.
            // junto-fix R1 --reverse-by-throttle (owner: "a rede o mais livre possível"): the
            // signed throttle sp asks for the direction at ANY speed; |sp| <= dead zone
            // (p.rev_pedal in this mode, default 0) asks nothing. The only rule is the car's:
            // a change passes through neutral for the shift time and no new shift starts
            // before it ends. Drive is |sp| in the engaged direction. Host `drive::rbt_step`.
            let rbt = (p.honest & HONEST_REV_BY_THROTTLE) != 0u;
            let sp = (ah0 + nf(slow0 * 0.5)) + p.hip_zero;
            thr = m_thr;
            steer = filtered;
            brake = m_brake;
            let slow_enough = r.speed < 2.0;
            var timer = r.shift_timer;
            var shift_to = r.shift_target;
            if (rbt) {
                o.raw_rev_bits = bitcast<u32>(sp);
                if (timer > 0.0) {
                    timer = rmax(timer - p.dt, 0.0);
                    if (timer <= 0.0) { gear = select(2u, 0u, shift_to == 1u); } else { gear = 1u; }
                } else if (gear == 0u) {
                    if (sp > p.rev_pedal) {
                        shift_to = 0u;
                        timer = p.rev_min_duration;
                        gear = select(2u, 1u, timer > 0.0);
                    }
                } else if (sp < p.hip_zero - p.rev_pedal) {
                    shift_to = 1u;
                    timer = p.rev_min_duration;
                    gear = select(0u, 1u, timer > 0.0);
                } else {
                    if (gear <= 1u) { gear = 2u; }
                    if (gear > 2u && r.speed < 3.0) { gear = gear - 1u; }
                }
                // F5: rmax first drops a NaN like the forward path (host `drive::throttle`).
                if (gear == 0u) { thr = rclamp(rmax(p.hip_zero - sp, 0.0), 0.0, throttle_cap); }
            } else if (timer > 0.0) {
                timer = rmax(timer - p.dt, 0.0);
                if (timer <= 0.0) { gear = select(2u, 0u, shift_to == 1u); } else { gear = 1u; }
            } else if (gear == 0u) {
                if (raw_rev < 0.3 && slow_enough) {
                    shift_to = 0u;
                    timer = p.rev_min_duration;
                    gear = select(2u, 1u, timer > 0.0);
                }
            } else if (raw_rev > 0.5 && slow_enough) {
                shift_to = 1u;
                timer = p.rev_min_duration;
                gear = select(0u, 1u, timer > 0.0);
            } else {
                if (gear <= 1u) { gear = 2u; }
                if (gear > 2u && r.speed < 3.0) { gear = gear - 1u; }
            }
            o.rev_lockout = timer;
            o.rev_failures = shift_to;
        } else if (is_reversing) {
            thr = p.rev_pedal;
            if (rs.failures == 0u) {
                steer = 0.0;
            } else if ((rs.failures % 2u) == 1u) {
                steer = -0.6;
            } else {
                steer = 0.6;
            }
            brake = 0.0;
            gear = 0u;
        } else if (in_lockout) {
            thr = rmin(m_thr, 0.8);
            steer = filtered;
            brake = m_brake;
            if (gear <= 1u) { gear = 2u; }
        } else {
            thr = m_thr;
            steer = filtered;
            brake = m_brake;
            if (gear <= 1u) { gear = 2u; }
            if (gear > 2u && r.speed < 3.0) { gear = gear - 1u; }
        }
        // junto-fix F3: forward (re)engaged from neutral or reverse takes the gear of the speed.
        if ((p.honest & HONEST_ROAD_GEARBOX) != 0u && gear == 2u && gear_in <= 1u) {
            gear = road_engage(engage_speed(pb, r.speed), p.gear_ceiling);
        }
        // ── D4 hidden damage ──
        if (p.damage_scale > 0.0 && life_pos && (p.honest & HONEST_NO_DAMAGE) == 0u) {
            var inc = 0.0;
            if (r.rpm_high != 0u) {
                inc = inc + nf(0.00015 * r.rpm_excess);
            }
            if (r.wall_close != 0u) {
                inc = inc + 0.0004;
            }
            let before = r.dano;
            let d = rmin(before + nf(inc * p.damage_scale), 1.0);
            o.dano = d;
            o.lap_damage = d - before;
            o.flags = o.flags | 2u;
            thr = thr * (1.0 - nf(0.5 * d));
            steer = steer * (1.0 - nf(0.3 * d));
        }
        // ── gearbox ──
        if (p.gearbox_mode > 0u && !is_reversing && !(p.manual_rev != 0u && gear <= 1u)) {
            let engaged = gear >= 2u && r.speed > 3.5;
            var cd = rmax(r.shift_cooldown - p.dt, 0.0);
            if (cd <= 0.0) {
                var req: i32 = 0;
                let teto = p.gear_ceiling;
                if ((p.honest & HONEST_ROAD_GEARBOX) != 0u) {
                    // junto-fix R2: by speed, with hysteresis (host `drive::road_request`).
                    if (gear >= 2u && gear < teto && gear <= 5u && r.speed >= road_up(gear)) {
                        req = 1;
                    } else if (gear > 2u && r.speed < road_down(gear)) {
                        req = -1;
                    }
                } else if (engaged && r.rpm > r.max_rpm1 * 0.85 && gear < teto) {
                    req = 1;
                } else if (engaged && r.rpm < r.max_rpm1 * 0.30 && gear > 2u) {
                    req = -1;
                } else if (p.gearbox_mode == 2u && engaged) {
                    if (raw3 > 0.5 && r.shift_up_prev <= 0.5 && gear < teto) {
                        req = 1;
                    } else if (raw4 > 0.5 && r.shift_down_prev <= 0.5 && gear > 2u) {
                        req = -1;
                    }
                }
                if (req != 0) {
                    gear = u32(clamp(i32(gear) + req, 2, i32(teto)));
                    cd = 0.35;
                }
                o.shift_up_prev = raw3;
                o.shift_down_prev = raw4;
            }
            o.shift_cooldown = cd;
        }
    }
    // ── carro: one pedal axis and physical actuators (the brain sets the target) ──
    if ((p.honest & HONEST_ACTUATORS) != 0u) {
        o.cmd_thr = thr;
        o.cmd_steer = steer;
        o.cmd_brake = brake;
        var t_thr = thr;
        var t_brk = brake;
        let single = (p.honest & HONEST_SINGLE_PEDAL) != 0u;
        if (single) {
            let pedal = thr - brake;
            t_thr = rmax(pedal, 0.0);
            // `0 - pedal` with a uniform zero: a literal `0.0 - x` is folded into `-x`,
            // which turns +0 into -0 (measured, shadow check).
            t_brk = rmax(p.hip_zero - pedal, 0.0);
        }
        let prev_thr = bitcast<f32>(phys_in[pb + p.off_throttle]);
        let prev_steer = bitcast<f32>(phys_in[pb + p.off_steer]);
        let prev_brk = bitcast<f32>(phys_in[pb + p.off_brake]);
        steer = toward(prev_steer, steer, p.step_steer);
        if (single) {
            if (prev_brk > 0.0 || (prev_thr <= 0.0 && t_brk > 0.0)) {
                thr = 0.0;
                brake = toward(prev_brk, t_brk, p.step_brake);
            } else {
                thr = toward(prev_thr, t_thr, p.step_thr);
                brake = 0.0;
            }
        } else {
            thr = toward(prev_thr, t_thr, p.step_thr);
            brake = toward(prev_brk, t_brk, p.step_brake);
        }
    }
    o.throttle = thr;
    o.steer = steer;
    o.brake = brake;
    o.gear = gear;
    phys_in[pb + p.off_throttle] = bitcast<u32>(thr);
    phys_in[pb + p.off_brake] = bitcast<u32>(brake);
    phys_in[pb + p.off_steer] = bitcast<u32>(steer);
    phys_in[pb + p.off_gear] = gear;
    // memory0 → slot-7 mirror (copied into temporal slot 7 by the next tick's scatter).
    // carro (actuator stage on): ch120 = applied throttle (ch121/122: applied steer/brake).
    var m0 = rclamp(raw0, 0.0, 1.0);
    if ((p.honest & HONEST_ACTUATORS) != 0u) { m0 = rclamp(thr, 0.0, 1.0); }
    mem0[i] = m0;
    o.mem0 = m0;
    race_out[i] = o;
}
