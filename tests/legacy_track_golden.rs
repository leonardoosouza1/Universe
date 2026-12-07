//! Golden test (#292 review H2): changing the DRILL generator must not move any legacy
//! challenge seed (5280800001..=5280800012) nor the family seed 5280800501.
//!
//! The hash covers what gpu_evolve drives on: the world's waypoints (x, z bits), the
//! voxel grid (holes included), the start position and the lap distance, built through
//! `VoxelWorld::new` exactly as the binary does. The constants were produced by the
//! source BEFORE the drill rework (curvas copy, front v1) and must never change.

use universe::world::{VoxelWorld, silence_map_diag};

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn world_hash(seed: u64, width: f32) -> u64 {
    let _q = silence_map_diag();
    let w = VoxelWorld::new(seed, width);
    let mut h = 0xcbf29ce484222325u64;
    for p in &w.waypoints_world {
        fnv(&mut h, &p.x.to_bits().to_le_bytes());
        fnv(&mut h, &p.y.to_bits().to_le_bytes());
    }
    for v in &w.grid {
        fnv(&mut h, &[*v as u8]);
    }
    for c in [w.start_pos.x, w.start_pos.y, w.start_pos.z, w.lap_distance] {
        fnv(&mut h, &c.to_bits().to_le_bytes());
    }
    h
}

const GOLDEN: [(u64, u64); 13] = [
    (5_280_800_001, 0x9562717fa6e11928),
    (5_280_800_002, 0x09f572cd2fcf0a30),
    (5_280_800_003, 0x6c86923567b8b3a9),
    (5_280_800_004, 0x7a2cf955038aac7c),
    (5_280_800_005, 0x3c2328f71df8a138),
    (5_280_800_006, 0xa381f227e9fc7828),
    (5_280_800_007, 0x382968252a8573ef),
    (5_280_800_008, 0x9e34708674b48778),
    (5_280_800_009, 0xe7cad59f022ea05d),
    (5_280_800_010, 0x94e9aebe32bf5d1c),
    (5_280_800_011, 0xa9b555f80a5e10e7),
    (5_280_800_012, 0x0b137e2f9970842f),
    (5_280_800_501, 0x49bf082592d5953d),
];

#[test]
fn legacy_and_family_challenge_worlds_are_bit_identical() {
    let got: Vec<(u64, u64)> = GOLDEN.iter().map(|(s, _)| (*s, world_hash(*s, 28.0))).collect();
    for (s, h) in &got {
        println!("    ({s}, 0x{h:016x}),");
    }
    assert_eq!(got.as_slice(), GOLDEN.as_slice());
}
