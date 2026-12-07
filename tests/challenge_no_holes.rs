//! Review item A1: the challenge world gate must not depend on `--no-holes`.
//!
//! Own test binary on purpose: it flips the process-wide `NO_HOLES` flag, which would
//! race with any library test that builds a world with holes.

use std::sync::atomic::Ordering;

use universe::challenge_track::encode;
use universe::world::{NO_HOLES, VoxelWorld, challenge_track_with_gate_policy, silence_map_diag};

fn bits(t: &Result<universe::challenge_track::ChallengeTrack, String>) -> Option<(u64, Vec<u32>)> {
    t.as_ref().ok().map(|t| {
        (
            t.attempt,
            t.wps_cells
                .iter()
                .flat_map(|p| [p.x.to_bits(), p.y.to_bits()])
                .collect(),
        )
    })
}

#[test]
fn accepted_challenge_track_is_independent_of_no_holes() {
    let mut seeds = Vec::new();
    for v in 1..=12u32 {
        seeds.push(encode(28, 800, v).unwrap());
        seeds.push(encode(20, 800, v).unwrap());
        seeds.push(encode(16, 700, v).unwrap());
    }
    for k in 1..=3u32 {
        seeds.push(encode(20, 800, 500 + k).unwrap());
    }
    NO_HOLES.store(false, Ordering::Relaxed);
    let with_holes: Vec<_> = seeds
        .iter()
        .map(|&s| bits(&challenge_track_with_gate_policy(s, false)))
        .collect();
    NO_HOLES.store(true, Ordering::Relaxed);
    let flag_on: Vec<_> = seeds
        .iter()
        .map(|&s| bits(&challenge_track_with_gate_policy(s, false)))
        .collect();
    // the OLD rule: the gate world obeyed the flag
    let old_rule: Vec<_> = seeds
        .iter()
        .map(|&s| bits(&challenge_track_with_gate_policy(s, true)))
        .collect();
    // what replay_view does: restore the run's --no-holes, then rebuild the world
    let rebuilt: Vec<Vec<bevy::math::Vec2>> = seeds
        .iter()
        .map(|&s| {
            let w = (s - 5_000_000_000) / 10_000_000;
            let _q = silence_map_diag();
            VoxelWorld::new(s, w as f32).waypoints_world
        })
        .collect();
    NO_HOLES.store(false, Ordering::Relaxed);

    let mut old_differs = 0;
    for (k, &s) in seeds.iter().enumerate() {
        assert_eq!(with_holes[k], flag_on[k], "seed {s}: --no-holes changed the track");
        let (_, b) = with_holes[k].as_ref().expect("accepted");
        let expect: Vec<u32> = rebuilt[k]
            .iter()
            .flat_map(|p| [(p.x / 3.0).to_bits(), (p.y / 3.0).to_bits()])
            .collect();
        // world points are cells * 3.0; compare in cells
        let got: Vec<f32> = b.iter().map(|x| f32::from_bits(*x)).collect();
        let back: Vec<f32> = expect.iter().map(|x| f32::from_bits(*x)).collect();
        for (g, e) in got.iter().zip(&back) {
            assert!((g - e).abs() < 1e-4, "seed {s}: viewer world differs");
        }
        if old_rule[k] != with_holes[k] {
            old_differs += 1;
            eprintln!(
                "seed {s}: old flag-dependent gate picked attempt {:?}, fixed gate attempt {:?}",
                old_rule[k].as_ref().map(|x| x.0),
                with_holes[k].as_ref().map(|x| x.0)
            );
        }
    }
    eprintln!("{old_differs} of {} seeds changed under the old rule", seeds.len());
    assert!(
        old_differs > 0,
        "expected at least one seed whose track the old rule changed under --no-holes"
    );
}
