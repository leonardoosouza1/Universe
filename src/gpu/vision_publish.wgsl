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

fn set_channel(being: u32, ch: u32, val: i32) {
    let w = being * p.wave_u32s + ch / 4u;
    let sh = (ch % 4u) * 8u;
    let byte_val = u32(clamp(val, -128, 127) & 0xff);
    atomicAnd(&wave[w], ~(0xffu << sh));
    atomicOr(&wave[w], byte_val << sh);
}

// 0 = touching, 127 = at the horizon; log scale so that near and far both resolve.
fn log_code(d: f32, horizon: f32) -> i32 {
    let v = 127.0 * log(1.0 + max(d, 0.0) * 0.5) / log(1.0 + horizon * 0.5);
    return clamp(i32(round(v)), 0, 127);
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
            set_channel(i, 144u + k, log_code(vision[b + k], 150.0));
        }
        set_channel(i, 92u, log_code(vision[b + 19u], 150.0));
        set_channel(i, 93u, log_code(vision[b + 20u], 150.0));
    }
    if (fan || manual) {
        set_channel(i, 61u, log_code(vision[b + 16u], 40.0));
        set_channel(i, 62u, log_code(vision[b + 17u], 40.0));
        set_channel(i, 63u, log_code(vision[b + 18u], 40.0));
    }
    if (manual) {
        set_channel(i, 89u, select(0, 127, vision[b + 22u] > 0.5));
        set_channel(i, 91u, clamp(i32(round(vision[b + 21u] * 4.0)), -127, 127));
    }
}
