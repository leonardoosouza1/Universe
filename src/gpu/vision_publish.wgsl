// Publishes the long-vision / manual-reverse senses (`vision.rs`) into the packed sensory
// wave. Runs after perception (spatial, temporal, motion) and the retina digest, before
// every reader of the wave. Each owned byte is cleared (atomicAnd) and then set
// (atomicOr), so whatever the older writer put there (block P copy of the fovea, the
// copies of ch60/ch90, the reverse-maneuver timer) does not leak into the new value.
// One invocation per car; the car's 48 words are touched by no other invocation.

struct VisionParams {
    n_beings: u32,
    flags: u32,        // bit0 forward fan, bit1 manual reverse
    wave_u32s: u32,
    stride: u32,
}

@group(0) @binding(0) var<uniform> p: VisionParams;
@group(0) @binding(1) var<storage, read> vision: array<f32>;
@group(0) @binding(2) var<storage, read_write> wave: array<atomic<u32>>;
// 127 thresholds for the 150 m horizon, then 127 for 40 m (vision.rs `threshold_tables`).
@group(0) @binding(3) var<storage, read> thresh: array<f32>;

fn set_channel(being: u32, ch: u32, val: i32) {
    let w = being * p.wave_u32s + ch / 4u;
    let sh = (ch % 4u) * 8u;
    let byte_val = u32(clamp(val, -128, 127) & 0xff);
    atomicAnd(&wave[w], ~(0xffu << sh));
    atomicOr(&wave[w], byte_val << sh);
}

// 0 = touching, 127 = at the horizon; log-spaced thresholds (exact host mirror:
// `vision::log_code` counts the same f32 table). `t0` = 0 (150 m) or 127 (40 m).
fn log_code(d: f32, t0: u32) -> i32 {
    var c = 0;
    for (var k = 0u; k < 127u; k = k + 1u) {
        if (d >= thresh[t0 + k]) { c = c + 1; }
    }
    return c;
}

@compute @workgroup_size(64)
fn vision_publish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n_beings) { return; }
    let b = i * p.stride;
    let fan = (p.flags & 1u) != 0u;
    let manual = (p.flags & 2u) != 0u;
    if (fan) {
        for (var k = 0u; k < 16u; k = k + 1u) {
            set_channel(i, 144u + k, log_code(vision[b + k], 0u));
        }
        set_channel(i, 92u, log_code(vision[b + 19u], 0u));
        set_channel(i, 93u, log_code(vision[b + 20u], 0u));
        set_channel(i, 125u, log_code(vision[b + 21u], 0u));
    }
    if (fan || manual) {
        set_channel(i, 61u, log_code(vision[b + 16u], 127u));
        set_channel(i, 62u, log_code(vision[b + 17u], 127u));
        set_channel(i, 63u, log_code(vision[b + 18u], 127u));
    }
    if (manual) {
        let dir = vision[b + 23u];
        // junto-fix F5: 96 / 32 = shifting toward reverse / forward (only --reverse-by-throttle
        // writes 0.625 / 0.375; --manual-reverse's 0.5 keeps 64). vision.rs `dir_code`.
        set_channel(i, 89u, select(select(select(select(0, 32, dir > 0.25), 64, dir > 0.45), 96, dir > 0.55), 127, dir > 0.75));
        set_channel(i, 91u, clamp(i32(floor(vision[b + 22u] * 4.0 + 0.5)), -127, 127));
    }
    // junto-fix --sense-wheel-slip: max |wheel slip ratio| (vision.rs `wheel_slip_code`).
    if ((p.flags & 8u) != 0u) {
        set_channel(i, 73u, clamp(i32(floor(vision[b + 24u] * 127.0)), 0, 127));
    }
    // junto-fix --sense-steer-limit: steering lock / 35 deg (vision.rs `steer_limit_code`).
    if ((p.flags & 16u) != 0u) {
        set_channel(i, 124u, clamp(i32(floor(vision[b + 25u] * 3.6285715)), 0, 127));
    }
    // junto-fix #317 --idle-timeout: fraction of the idle window used, ch75 (vision.rs `idle_code`).
    if ((p.flags & 32u) != 0u) {
        set_channel(i, 75u, clamp(i32(floor(vision[b + 26u] * 127.0)), 0, 127));
    }
    // junto-fix H2 --no-progress-timeout: fraction of the no-progress window used, ch127.
    if ((p.flags & 128u) != 0u) {
        set_channel(i, 127u, clamp(i32(floor(vision[b + 27u] * 127.0)), 0, 127));
    }
}
