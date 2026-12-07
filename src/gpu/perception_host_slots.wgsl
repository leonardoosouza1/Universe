// Host-slot scatter (gputick S1): copies the per-being values the host computes every
// tick into `buf_temporal`, replacing one `queue.write_buffer` per being and per slot
// group (8 x n calls) by one contiguous upload plus this dispatch.
//
// Pure bit copy (u32 view of the same f32 storage), so the temporal kernel reads exactly
// the bytes the old per-being `write_buffer` calls produced. Two lanes:
//   lane A: t < n * HOST_SLOTS          -> temporal[being * stride + slot(k)] = stage[t]
//   lane B: next `cap` invocations     -> temporal[being * stride + 7]       = mem0[being]
// `slot(k)` maps 0..62 onto slots 10..18 and 20..72 (slot 19 is written by nobody and
// slots 0..9 except 7 belong to the temporal kernel). `mem0` mirrors slot 7 exactly:
// it is the only writer of that slot on this path, and every reset writes both.
// Must run in the same encoder BEFORE the temporal pass.

struct ScatterParams {
    n_beings: u32,
    capacity: u32,
    stride: u32,
    host_slots: u32,
}

@group(0) @binding(0) var<uniform> params: ScatterParams;
@group(0) @binding(1) var<storage, read> stage: array<u32>;
@group(0) @binding(2) var<storage, read> mem0: array<u32>;
@group(0) @binding(3) var<storage, read_write> temporal: array<u32>;

const FIRST_SLOT: u32 = 10u;
const GAP_SLOT: u32 = 19u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let lane_a = params.n_beings * params.host_slots;
    if (t < lane_a) {
        let being = t / params.host_slots;
        let k = t % params.host_slots;
        var slot = FIRST_SLOT + k;
        if (slot >= GAP_SLOT) {
            slot = slot + 1u;
        }
        temporal[being * params.stride + slot] = stage[t];
        return;
    }
    let being = t - lane_a;
    if (being < params.capacity) {
        temporal[being * params.stride + 7u] = mem0[being];
    }
}
