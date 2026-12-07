// Modular brain (#290) — host: modular.rs. One workgroup per car, 128 threads.
//
// x = K selected channels of the packed sensory wave (i8 / 127). Layer l reads
// z_l = [x, h_0..h_{l-1}]; the motor reads z = [x, h_0..h_{L-1}].
//   static : h = tanh(b + W_in z_l)
//   liquid : h' = h + (1/tau) (tanh(b + W_in z_l + W_rec h) - h)
//   motor  : out[k] = tanh(bm_k + M_k . z), k = throttle, steer, brake
// Every sum runs in index order; a plugged layer only appends terms at the end.

const WAVE_U32S: u32 = 48u;
const MAX_LAYERS: u32 = 4u;
const MAX_WIDTH: u32 = 128u;
const MAX_IN: u32 = 192u;
const Z_MAX: u32 = 704u;      // MAX_IN + MAX_LAYERS * MAX_WIDTH
const S_MAX: u32 = 512u;      // MAX_LAYERS * MAX_WIDTH

struct Params {
    n_cars: u32,
    k_in: u32,
    n_layers: u32,
    motor_in: u32,
    stride: u32,
    state_stride: u32,
    motor_off: u32,
    rev_row: u32,                   // visao: 1 = 4th motor row (reverse command) present
    layer_a: array<vec4<u32>, 4>,   // width, kind (0 static, 1 liquid), in_dim, off_w
    layer_b: array<vec4<u32>, 4>,   // off_r, off_b, off_tau, state_off
    inputs: array<vec4<u32>, 48>,   // channel indices
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> wave: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> z: array<f32, 704>;
var<workgroup> hs: array<f32, 512>;

fn squash(a: f32) -> f32 {
    // clamp keeps tanh finite on every driver
    return tanh(clamp(a, -15.0, 15.0));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let car = wg.x;
    if (car >= P.n_cars) {
        return;
    }
    let wbase = car * P.stride;
    let sbase = car * P.state_stride;

    // inputs
    for (var i = t; i < P.k_in; i = i + MAX_WIDTH) {
        let ch = P.inputs[i / 4u][i % 4u];
        let word = wave[car * WAVE_U32S + ch / 4u];
        let byte = (word >> (8u * (ch % 4u))) & 0xffu;
        let v = (i32(byte << 24u)) >> 24u;
        z[i] = f32(v) / 127.0;
    }
    // previous recurrent state of the whole car
    for (var i = t; i < P.state_stride; i = i + MAX_WIDTH) {
        hs[i] = state[sbase + i];
    }
    workgroupBarrier();

    var zlen = P.k_in;
    for (var l = 0u; l < P.n_layers; l = l + 1u) {
        let a = P.layer_a[l];
        let b = P.layer_b[l];
        let width = a.x;
        let kind = a.y;
        let in_dim = a.z;
        if (t < width) {
            var acc = W[wbase + b.y + t];
            let row = wbase + a.w + t * in_dim;
            for (var j = 0u; j < in_dim; j = j + 1u) {
                acc = acc + W[row + j] * z[j];
            }
            var h = 0.0;
            if (kind == 1u) {
                let rrow = wbase + b.x + t * width;
                for (var m = 0u; m < width; m = m + 1u) {
                    acc = acc + W[rrow + m] * hs[b.w + m];
                }
                let old = hs[b.w + t];
                let alpha = 1.0 / max(W[wbase + b.z + t], 1.0);
                h = old + alpha * (squash(acc) - old);
            } else {
                h = squash(acc);
            }
            z[zlen + t] = h;
            state[sbase + b.w + t] = h;
        }
        workgroupBarrier();
        zlen = zlen + width;
    }

    if (t < 3u) {
        let mb = wbase + P.motor_off;
        var acc = W[mb + 3u * P.motor_in + t];
        let row = mb + t * P.motor_in;
        for (var j = 0u; j < P.motor_in; j = j + 1u) {
            acc = acc + W[row + j] * z[j];
        }
        out_buf[car * 4u + t] = squash(acc);
    }
    // visao --manual-reverse: reverse-gear command from the 4th motor row (weights after
    // the three motor biases, then its bias). Absent (rev_row 0): out[3] stays 0.
    if (t == 3u && P.rev_row == 1u) {
        let rb = wbase + P.motor_off + 3u * P.motor_in + 3u;
        var acc = W[rb + P.motor_in];
        for (var j = 0u; j < P.motor_in; j = j + 1u) {
            acc = acc + W[rb + j] * z[j];
        }
        out_buf[car * 4u + 3u] = squash(acc);
    }
}
