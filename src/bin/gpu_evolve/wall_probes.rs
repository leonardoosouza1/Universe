//! Continuous planar distance probes for the existing CPU sensory upload.
//!
//! This optional path replaces coarse sample bins with voxel-boundary traversal.
//! Front probes retain hole avoidance; lateral probes detect walls only. A miss
//! returns the finite sensing horizon, without a separate discontinuous sentinel.

/// Distance in metres to an obstacle, capped at `horizon_m`.
/// Cells are centred at integer multiples of `cell_size_m`, as in `VoxelWorld`.
pub fn distance(
    grid: &[u32],
    size: usize,
    cell_size_m: f32,
    position: [f32; 2],
    direction: [f32; 2],
    horizon_m: f32,
    detect_holes: bool,
) -> f32 {
    distance_box(grid, size, cell_size_m, position, direction, horizon_m, detect_holes, None).0
}

/// visao step B: `true` when grid cell `c` lies in the obstacle box `[cx0, cz0, cx1, cz1]`.
pub fn in_box(bx: Option<[i32; 4]>, c: [i32; 2]) -> bool {
    bx.is_some_and(|b| c[0] >= b[0] && c[0] <= b[2] && c[1] >= b[1] && c[1] <= b[3])
}

/// `distance` with an optional per-car obstacle box (a wall); the flag says the ray was
/// stopped by a box cell (host mirror of `race_sense.wgsl` `obstacle`/`obst_hit`).
#[allow(clippy::too_many_arguments)]
pub fn distance_box(
    grid: &[u32],
    size: usize,
    cell_size_m: f32,
    position: [f32; 2],
    direction: [f32; 2],
    horizon_m: f32,
    detect_holes: bool,
    bx: Option<[i32; 4]>,
) -> (f32, bool) {
    assert!(size > 0 && grid.len() == size * size);
    assert!(cell_size_m.is_finite() && cell_size_m > 0.0);
    assert!(horizon_m.is_finite() && horizon_m >= 0.0);
    assert!(
        position
            .iter()
            .chain(direction.iter())
            .all(|v| v.is_finite())
    );
    let magnitude = direction[0].hypot(direction[1]);
    if magnitude <= 1e-6 {
        return (horizon_m, false);
    }
    let ray = [direction[0] / magnitude, direction[1] / magnitude];
    let mut cell = [
        (position[0] / cell_size_m).round() as i32,
        (position[1] / cell_size_m).round() as i32,
    ];
    let obstacle = |c: [i32; 2]| {
        if in_box(bx, c) {
            return true;
        }
        if c.iter().any(|&x| x < 0 || x >= size as i32) {
            return true;
        }
        let value = grid[c[1] as usize * size + c[0] as usize];
        value == 2 || (detect_holes && value == 3)
    };
    if obstacle(cell) {
        return (0.0, in_box(bx, cell));
    }
    let mut step = [0; 2];
    let mut next = [f32::INFINITY; 2];
    let mut delta = [f32::INFINITY; 2];
    for axis in 0..2 {
        if ray[axis].abs() > 1e-6 {
            step[axis] = if ray[axis] > 0.0 { 1 } else { -1 };
            let boundary = (cell[axis] as f32 + 0.5 * step[axis] as f32) * cell_size_m;
            next[axis] = ((boundary - position[axis]) / ray[axis]).max(0.0);
            delta[axis] = cell_size_m / ray[axis].abs();
        }
    }
    // Every crossing advances at least one cell. Leaving the bounded grid hits a
    // wall, so 2*size+2 steps suffice even for a corner-to-corner diagonal.
    for _ in 0..2 * size + 2 {
        let crossing = next[0].min(next[1]);
        if crossing > horizon_m {
            return (horizon_m, false);
        }
        // At an exact corner, enter the diagonal cell; zero-length tangencies do
        // not count as a surface segment occupied by the ray.
        for axis in 0..2 {
            if next[axis] == crossing {
                cell[axis] += step[axis];
                next[axis] += delta[axis];
            }
        }
        if obstacle(cell) {
            return (crossing, in_box(bx, cell));
        }
    }
    (horizon_m, false)
}

pub fn sample(
    grid: &[u32],
    size: usize,
    cell_size_m: f32,
    position: [f32; 2],
    forward: [f32; 2],
) -> [f32; 3] {
    sample_box(grid, size, cell_size_m, position, forward, None).0
}

/// `sample` with the car's obstacle box; the flag says the box set the front distance
/// (host mirror of `SenseOut.on_grass` bit 2).
pub fn sample_box(
    grid: &[u32],
    size: usize,
    cell_size_m: f32,
    position: [f32; 2],
    forward: [f32; 2],
    bx: Option<[i32; 4]>,
) -> ([f32; 3], bool) {
    let left = [forward[1], -forward[0]];
    let right = [-forward[1], forward[0]];
    let (f, front_box) = distance_box(grid, size, cell_size_m, position, forward, 50.0, true, bx);
    (
        [
            distance_box(grid, size, cell_size_m, position, left, 40.0, false, bx).0,
            distance_box(grid, size, cell_size_m, position, right, 40.0, false, bx).0,
            f,
        ],
        front_box && f < 50.0,
    )
}

/// visao: host mirror of the vision row written by `race_sense.wgsl` `sense_probes`
/// (`universe::gpu::vision`): 21 rays (fan, rear, side) with the probe DDA (holes seen),
/// signed longitudinal speed `vel·fwd`, reverse-gear flag, box slot 0.
pub fn vision_row(
    grid: &[u32],
    size: usize,
    cell_size_m: f32,
    position: [f32; 2],
    forward: [f32; 2],
    velocity: [f32; 2],
    gear: u32,
    bx: Option<[i32; 4]>,
    slips: [f32; 4],
    shift_to_reverse: Option<bool>,
) -> [f32; universe::gpu::vision::VISION_STRIDE] {
    use universe::gpu::vision as v;
    let mut row = [0.0f32; v::VISION_STRIDE];
    for (k, slot) in row.iter_mut().enumerate().take(v::N_RAYS) {
        let dir = v::ray_dir(forward[0], forward[1], k);
        *slot = distance_box(grid, size, cell_size_m, position, dir, v::ray_horizon(k), true, bx).0;
    }
    row[v::VLONG_SLOT] = velocity[0] * forward[0] + velocity[1] * forward[1];
    row[v::DIR_SLOT] = v::dir_value(gear, shift_to_reverse);
    // junto-fix --sense-wheel-slip / --sense-steer-limit (race_sense.wgsl, same operations)
    row[v::WHEEL_SLIP_SLOT] = v::wheel_slip_value(slips);
    row[v::STEER_LIMIT_SLOT] = v::steer_limit_deg(velocity[0], velocity[1]);
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random walled grid: border walls, random wall/hole cells inside.
    fn random_grid(size: usize, seed: u64) -> Vec<u32> {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut g = vec![1u32; size * size];
        for z in 0..size {
            for x in 0..size {
                let r = next() % 100;
                g[z * size + x] = if x == 0 || z == 0 || x == size - 1 || z == size - 1 || r < 3 {
                    2
                } else if r < 4 {
                    3
                } else if r < 10 {
                    0
                } else {
                    1
                };
            }
        }
        g
    }

    #[test]
    fn fan_ray_at_angle_zero_equals_the_front_probe_on_random_poses() {
        // The fan reuses `distance`; a ray built with the fan formula at 0 degrees
        // (cos 1, sin 0) must equal the front probe wherever the front probe sees
        // (< 50 m), and reach >= 50 m where the front probe reports its horizon.
        let size = 120;
        let grid = random_grid(size, 0x9e37_79b9_7f4a_7c15);
        let mut s = 12345u64;
        let mut u = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32)
        };
        let (mut seen, mut far) = (0, 0);
        for _ in 0..20_000 {
            let pos = [3.0 + u() * 350.0, 3.0 + u() * 350.0];
            let a = u() * std::f32::consts::TAU;
            let fwd = [a.cos(), a.sin()];
            let (c, sn) = (1.0f32, 0.0f32);
            let dir = [fwd[0] * c + (-fwd[1]) * sn, fwd[1] * c + fwd[0] * sn];
            let fan = distance(&grid, size, 3.0, pos, dir, 150.0, true);
            let front = sample(&grid, size, 3.0, pos, fwd)[2];
            if front < 50.0 {
                assert_eq!(fan.to_bits(), front.to_bits(), "pos {pos:?} fwd {fwd:?}");
                seen += 1;
            } else {
                assert!(fan >= 50.0, "fan {fan} front {front}");
                far += 1;
            }
        }
        assert!(seen > 10_000 && far > 100, "seen {seen} far {far}");
    }

    #[test]
    fn vision_row_rays_match_direct_distance_and_mirror_symmetrically() {
        use universe::gpu::vision as v;
        let size = 100;
        // A grid symmetric about the column x = 50 (cells mirrored x -> 100 - x).
        let mut grid = random_grid(size, 77);
        for z in 0..size {
            for x in 51..size {
                grid[z * size + x] = grid[z * size + (100 - x)];
            }
        }
        let mut checked = 0;
        for i in 0..2000 {
            let z = 20.0 + (i % 50) as f32 * 5.1;
            let pos = [150.0, z]; // on the mirror axis x = 50 * 3 m
            let fwd = [0.0f32, if i % 2 == 0 { 1.0 } else { -1.0 }];
            let row = vision_row(&grid, size, 3.0, pos, fwd, [0.0, 3.0], 2, None, [0.0; 4], None);
            for k in 0..v::N_RAYS {
                let d = distance(&grid, size, 3.0, pos, v::ray_dir(fwd[0], fwd[1], k), v::ray_horizon(k), true);
                assert_eq!(row[k].to_bits(), d.to_bits());
            }
            // Rear left/right (17/18), side (19/20) and fan k / 15-k mirror each other.
            assert_eq!(row[17].to_bits(), row[18].to_bits(), "rear asym at {pos:?} {fwd:?}");
            assert_eq!(row[19].to_bits(), row[20].to_bits());
            for k in 0..8 {
                assert_eq!(row[k].to_bits(), row[15 - k].to_bits());
            }
            assert!(row[16] <= v::REAR_HORIZON_M);
            checked += 1;
        }
        assert_eq!(checked, 2000);
        let r = vision_row(&grid, size, 3.0, [150.0, 150.0], [0.0, 1.0], [0.0, -2.5], 0, None, [0.0; 4], None);
        assert_eq!(r[v::VLONG_SLOT], -2.5);
        assert_eq!(r[v::DIR_SLOT], 1.0);
    }

    #[test]
    fn constant_velocity_gives_continuous_approach_without_bin_spikes() {
        let mut grid = vec![0; 100 * 100];
        for z in 0..100 {
            grid[z * 100 + 40] = 2;
        }
        let dt = 1.0 / 64.0;
        for i in 0..128 {
            let x = 90.0 + i as f32 * 10.0 * dt;
            let before = distance(&grid, 100, 3.0, [x, 120.0], [1.0, 0.0], 50.0, true);
            let after = distance(
                &grid,
                100,
                3.0,
                [x + 10.0 * dt, 120.0],
                [1.0, 0.0],
                50.0,
                true,
            );
            assert!(((before - after) / dt - 10.0).abs() < 1e-3);
        }
    }

    #[test]
    fn left_right_symmetry_and_hole_semantics_are_preserved() {
        let mut grid = vec![0; 100 * 100];
        grid[40 * 100 + 35] = 2;
        grid[40 * 100 + 45] = 2;
        grid[45 * 100 + 40] = 3;
        assert_eq!(
            sample(&grid, 100, 3.0, [120.0, 120.0], [0.0, 1.0]),
            [13.5, 13.5, 13.5]
        );
        assert_eq!(
            distance(&grid, 100, 3.0, [120.0, 120.0], [0.0, 1.0], 40.0, false),
            40.0
        );
    }

    #[test]
    fn cell_boundaries_and_horizon_have_no_extra_sentinel_jump() {
        let mut grid = vec![0; 100 * 100];
        grid[40 * 100 + 40] = 2;
        assert_eq!(
            distance(&grid, 100, 3.0, [120.0, 120.0], [1.0, 0.0], 50.0, true),
            0.0
        );
        assert_eq!(
            distance(&grid, 100, 3.0, [-1.5, 120.0], [1.0, 0.0], 50.0, true),
            0.0
        );
        assert_eq!(
            distance(&grid, 100, 3.0, [67.5, 120.0], [1.0, 0.0], 50.0, true),
            50.0
        );
        assert!(
            (distance(&grid, 100, 3.0, [68.6, 120.0], [1.0, 0.0], 50.0, true) - 49.9).abs() < 1e-4
        );
    }
}

#[cfg(test)]
mod junto_fix_box_tests {
    //! junto-fix O-M4 (review mutation M4): the box is inclusive on every edge, and a ray
    //! stops at the box's first cell from either side.
    use super::*;

    #[test]
    fn box_is_inclusive_on_all_edges() {
        let b = Some([10, 20, 11, 21]);
        for c in [[10, 20], [11, 20], [10, 21], [11, 21]] {
            assert!(in_box(b, c), "{c:?}");
        }
        for c in [[9, 20], [12, 20], [10, 19], [10, 22]] {
            assert!(!in_box(b, c), "{c:?}");
        }
        assert!(!in_box(None, [10, 20]));
    }

    #[test]
    fn rays_stop_at_the_near_edge_of_the_box_from_both_sides() {
        let size = 60usize;
        let mut grid = vec![1u32; size * size];
        for k in 0..size {
            grid[k] = 2;
            grid[(size - 1) * size + k] = 2;
            grid[k * size] = 2;
            grid[k * size + size - 1] = 2;
        }
        let b = Some([30, 29, 31, 30]); // x 30..=31 (metres 88.5..94.5), z 29..=30
        // from the west, moving +x: box edge at x = 30*3 - 1.5 = 88.5 m
        let (d, hit) = distance_box(&grid, size, 3.0, [60.0, 88.5], [1.0, 0.0], 80.0, true, b);
        assert!(hit && (d - 28.5).abs() < 1e-3, "{d} {hit}");
        // from the east, moving -x: box edge at x = 31*3 + 1.5 = 94.5 m
        let (d, hit) = distance_box(&grid, size, 3.0, [120.0, 88.5], [-1.0, 0.0], 80.0, true, b);
        assert!(hit && (d - 25.5).abs() < 1e-3, "{d} {hit}");
        // from the north, moving -z, on the box's last column x = 31
        let (d, hit) = distance_box(&grid, size, 3.0, [93.0, 150.0], [0.0, -1.0], 80.0, true, b);
        assert!(hit && (d - 58.5).abs() < 1e-3, "{d} {hit}");
    }
}
