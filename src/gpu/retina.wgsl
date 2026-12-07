// RETINA ON THE GPU — returns PHYSICS, not judgment.
//
// 14 rows × 126 columns × N beings = 1764·N independent rays per tick. With 60 beings that is
// 105,840 DDA marches, all with no dependency between them: the canonical work format for a
// GPU. On the CPU this cost 57% of the entire simulation time (2440 PERF samples), versus
// 14% for the brain. Measured here: 40.5× faster than a single-thread CPU.
//
// # What this kernel returns, and why
//
// Two outputs per pixel: **distance in meters** and **material**. Raw. It is what a lidar
// delivers and what nature delivers — photons from the nearest opaque thing.
//
// The previous version returned a single `i8` per pixel, produced by a hand-written
// salience curve. Measured, it:
//
//   * normalized by 1200 m on a ray that geometry caps at 33.3 m (row 0 points
//     downward with pitch −0.012 and hits the GROUND there; the code then discards any wall
//     farther away). Result: **Road used 4 of the 256 values, Grass used 3**;
//   * put Wall at the top of the scale (127..53) and Road at the bottom (−125..−128), and consumption is by
//     `max`-pool — so **the track disappeared from any bin that had a wall**. There was
//     a separate tracker (channels 90-93) looking for the MINIMUM just to recover what the
//     max-pool erased: a patch on top of bias.
//
// Leonardo: *"the network has to fend for itself, we only provide the information"*. So the decision of
// what matters leaves here and goes to evolution, which is where the thesis says it belongs.
//
// The old encoding remains reconstructible on the host (`legacy_encoding`) so that the
// equivalence with the CPU stays demonstrable and the physical × encoded comparison stays possible.

struct Params {
    grid_size:  u32,
    n_beings:    u32,
    cell_size:  f32,
    fov_half:   f32,
    pitches:    array<vec4<f32>, 4>,  // 14 pitches in 4 vec4
    // `--retina-beings` (docs/RETINA-BEINGS.md §2): 0 = off (default — the DDA result
    // below is untouched, so this kernel is bit-for-bit what it was before this field
    // existed), 1 = on (also intersect the ray with every other being's body). Mirrors
    // `fly_map.wgsl`'s `params.eye_on` gate. `_pad0`/`_pad1`/`_pad2` keep this struct's
    // WGSL size (rounded up to the 16-byte alignment `pitches` forces) equal to the Rust
    // host's `RetinaParamsGpu` (`src/gpu/retina_types.rs`) — see the struct layout trap
    // documented in `src/gpu/CLAUDE.md`.
    beings_on:  u32,
    _pad0:      u32, // 0 legacy, 1 physical road-view, 2 centered legacy grid; 96B ABI
    _pad1:      u32, // visao step B: 1 = obstacle boxes on (RETINA_SHADER_OBST)
    _pad2:      u32,
}

struct Pose {
    pos_gaze: vec4<f32>,   // xyz position, w gaze_yaw
    dirs:     vec4<f32>,   // forward.xz, right.xz
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> poses: array<Pose>;
// Packed: bits 0-7 = material, bits 8-31 = distance in MILLIMETERS.
// Millimeters fit comfortably (max range 1200 m = 1,200,000 mm > 2^24? no: 2^24 = 16.7M, it fits)
// and avoid a second buffer and a second copy back.
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

const RETINA_ROWS: u32 = 14u;
const RETINA_COLS: u32 = 126u;
const RETINA_TOTAL: u32 = 1764u;
const TAN_K: f32 = 1.25;
const EYE_HEIGHT: f32 = 0.4;

// `--retina-beings` (docs/RETINA-BEINGS.md §2). `BEING_MATERIAL` mirrors
// `universe::gpu::BEING_MATERIAL` (`src/gpu/mod.rs`) — a code this kernel PRODUCES, never
// a voxel `grid[]` stores. `BEING_RADIUS` mirrors `config::iara::vision::BEING_RADIUS_M`
// (`src/config.rs`) — WGSL cannot `use` a Rust constant (docs/STYLE.md §4); the two are
// kept from drifting apart by the Rust-side test
// `gpu::being_radius_wgsl_mirror_matches_the_config_constant` (`src/gpu/mod.rs`).
const BEING_MATERIAL: u32 = 4u;
const BEING_RADIUS: f32 = 0.775;

// Rust's f32::round, used by VoxelWorld::get_voxel_at, breaks half-way ties away
// from zero. WGSL `round` has a different tie rule on this driver, so spell out the
// shared rule before indexing the grid. A ground ray exactly on a cell half-boundary
// otherwise produced Wall on CPU and Road on GPU.
fn round_away_from_zero(x: f32) -> i32 {
    if (x >= 0.0) {
        return i32(floor(x + 0.5));
    }
    return i32(ceil(x - 0.5));
}

fn voxel_at(wx: f32, wz: f32) -> u32 {
    // Match VoxelWorld::get_voxel_at, including its tie-away-from-zero behaviour.
    let x = round_away_from_zero(wx / params.cell_size);
    let y = round_away_from_zero(wz / params.cell_size);
    let n = i32(params.grid_size);
    if (obst_cell(x, y)) { return 2u; } // visao step B: obstacle box = wall
    if (x >= 0 && x < n && y >= 0 && y < n) {
        return grid[u32(y * n + x)];
    }
    return 2u; // outside the grid is Wall, same as the CPU
}

// Mirrors VoxelWorld::retina_ground_voxel_at. A ground intercept belongs to the cell
// that contains it; this is deliberately separate from DDA's centre-based grid lookup.
fn ground_voxel_at(wx: f32, wz: f32) -> u32 {
    let x = i32(floor(wx / params.cell_size));
    let z = i32(floor(wz / params.cell_size));
    let n = i32(params.grid_size);
    if (obst_cell(x, z)) { return 2u; } // visao step B
    if (x >= 0 && x < n && z >= 0 && z < n) {
        return grid[u32(z * n + x)];
    }
    return 2u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_beings * RETINA_TOTAL) { return; }

    let being = idx / RETINA_TOTAL;
    obst_being = being;
    let pix = idx % RETINA_TOTAL;
    let row = pix / RETINA_COLS;
    let col = pix % RETINA_COLS;

    let p = poses[being];
    let eye = vec3<f32>(p.pos_gaze.x, p.pos_gaze.y + EYE_HEIGHT, p.pos_gaze.z);
    let fwd = vec2<f32>(p.dirs.x, p.dirs.y);
    let rgt = vec2<f32>(p.dirs.z, p.dirs.w);

    let pitch = params.pitches[row / 4u][row % 4u];
    let gaze = select(0.0, p.pos_gaze.w, row == 0u);
    let dir_y = sin(pitch);
    let cos_pitch = cos(pitch);

    let normalized_i = (f32(col) / (f32(RETINA_COLS) - 1.0)) * 2.0 - 1.0;
    var yaw_angle: f32;
    if (row == 0u) {
        // Fovea: tangent warp, dense at the center.
        yaw_angle = (tan(normalized_i * TAN_K) / tan(TAN_K)) * params.fov_half + gaze;
    } else {
        yaw_angle = normalized_i * params.fov_half;
    }

    let dir_x = (fwd.x * cos(yaw_angle) + rgt.x * sin(yaw_angle)) * cos_pitch;
    let dir_z = (fwd.y * cos(yaw_angle) + rgt.y * sin(yaw_angle)) * cos_pitch;

    var hit_voxel: u32 = 1u;   // Road
    var hit_dist: f32 = 1200.0;
    if (params._pad0 == 1u) {
        let surface = trace_surface(eye, vec3<f32>(dir_x, dir_y, dir_z));
        hit_dist = surface.x;
        hit_voxel = u32(surface.y);
    } else {
    let dist_to_ground = select(1000.0, -eye.y / dir_y, dir_y < -0.001);

    // Translate grid queries only: being occlusion must retain the real eye origin.
    // Keep legacy pitches, horizontal wall ranges and materials to isolate this fix.
    let grid_shift = select(0.0, params.cell_size * 0.5, params._pad0 == 2u);
    let ray_start = vec2<f32>((eye.x + grid_shift) / params.cell_size, (eye.z + grid_shift) / params.cell_size);
    var ray_dir = vec2<f32>(dir_x, dir_z);
    let comp = length(ray_dir);
    if (comp > 1e-9) { ray_dir = ray_dir / comp; } else { ray_dir = vec2<f32>(0.0, 0.0); }

    var map_x = i32(floor(ray_start.x));
    var map_y = i32(floor(ray_start.y));
    let delta_x = select(abs(1.0 / ray_dir.x), 1e30, abs(ray_dir.x) < 1e-5);
    let delta_y = select(abs(1.0 / ray_dir.y), 1e30, abs(ray_dir.y) < 1e-5);

    var step_x: i32; var side_dist_x: f32;
    if (ray_dir.x < 0.0) {
        step_x = -1; side_dist_x = (ray_start.x - f32(map_x)) * delta_x;
    } else {
        step_x = 1; side_dist_x = ((f32(map_x) + 1.0) - ray_start.x) * delta_x;
    }
    var step_y: i32; var side_dist_y: f32;
    if (ray_dir.y < 0.0) {
        step_y = -1; side_dist_y = (ray_start.y - f32(map_y)) * delta_y;
    } else {
        step_y = 1; side_dist_y = ((f32(map_y) + 1.0) - ray_start.y) * delta_y;
    }

    var hit = false;
    var side: i32 = 0;
    for (var k: i32 = 0; k < 400; k = k + 1) {
        if (side_dist_x < side_dist_y) {
            side_dist_x = side_dist_x + delta_x; map_x = map_x + step_x; side = 0;
        } else {
            side_dist_y = side_dist_y + delta_y; map_y = map_y + step_y; side = 1;
        }
        let v = voxel_at(f32(map_x) * params.cell_size, f32(map_y) * params.cell_size);
        if (v == 2u || v == 3u) { hit_voxel = v; hit = true; break; }
    }

    if (hit) {
        var d: f32;
        if (side == 0) {
            d = ((f32(map_x) - ray_start.x + f32(1 - step_x) / 2.0) / ray_dir.x) * params.cell_size;
        } else {
            d = ((f32(map_y) - ray_start.y + f32(1 - step_y) / 2.0) / ray_dir.y) * params.cell_size;
        }
        // The ground intercepts before the wall: this is what caps vision at 33.3 m on row 0.
        // Still holds, because it is GEOMETRY, not salience judgment.
        if (dir_y < -0.001 && d > dist_to_ground) {
            hit_dist = dist_to_ground;
            hit_voxel = ground_voxel_at(eye.x + dir_x * hit_dist + grid_shift, eye.z + dir_z * hit_dist + grid_shift);
        } else {
            hit_dist = d;
        }
    } else if (dir_y < -0.001 && dist_to_ground <= 1200.0) {
        hit_dist = dist_to_ground;
        hit_voxel = ground_voxel_at(eye.x + dir_x * hit_dist + grid_shift, eye.z + dir_z * hit_dist + grid_shift);
    }

    }

    // ── Being occlusion (`--retina-beings`, docs/RETINA-BEINGS.md §2) ──────────────────
    // Off by default (`params.beings_on == 0u`): skipped entirely, so everything above is
    // untouched. Cylinder test in the (x, z) plane only — the eye sits at
    // EYE_HEIGHT = 0.4 m and the bodies are low, so a height/y test is skipped in v1
    // (stated explicitly here rather than left implicit, per docs/RETINA-BEINGS.md §2).
    //
    // `t` uses the SAME parametrisation `hit_dist` already does above: world position =
    // eye + (dir_x, dir_y, dir_z) * t (see the `voxel_at(eye.x + dir_x * hit_dist, ...)`
    // calls above), so a nearer `t` can directly replace `hit_dist`. `a`, the ray
    // direction's squared horizontal length, does not depend on which being is tested, so
    // it is computed once, outside the loop over other beings — positions come from
    // `poses[]`, which this kernel already binds for the ray origins, so no new buffer.
    if (params.beings_on != 0u) {
        let a = dir_x * dir_x + dir_z * dir_z;
        if (a > 1e-9) {
            for (var ob: u32 = 0u; ob < params.n_beings; ob = ob + 1u) {
                if (ob == being) { continue; }
                let other = poses[ob].pos_gaze;
                let lx = eye.x - other.x;
                let lz = eye.z - other.z;
                let b = 2.0 * (lx * dir_x + lz * dir_z);
                let c = lx * lx + lz * lz - BEING_RADIUS * BEING_RADIUS;
                let disc = b * b - 4.0 * a * c;
                if (disc < 0.0) { continue; }
                let sq = sqrt(disc);
                var t = (-b - sq) / (2.0 * a);
                if (t < 0.0) {
                    t = (-b + sq) / (2.0 * a);
                    if (t < 0.0) { continue; }
                    t = 0.0; // the eye is already inside the other being's cylinder
                }
                // Nearest wins.
                if (t < hit_dist) {
                    hit_dist = t;
                    hit_voxel = BEING_MATERIAL;
                }
            }
        }
    }

    let mm = u32(clamp(hit_dist, 0.0, 1200.0) * 1000.0);
    output[idx] = (mm << 8u) | (hit_voxel & 0xFFu);
}
