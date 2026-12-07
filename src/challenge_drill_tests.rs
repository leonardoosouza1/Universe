//! Unit tests for the drill sub-band (#292). Generator only (no world gate); the world
//! gate is covered in `world.rs` (`drill_worlds_pass_the_world_gate_and_cover_the_lap`).

use super::super::{Kind, classify as band_classify, decode, in_band, strict};
use super::*;

fn build(kind: DrillKind, w: u32, lap: u32, v: u32) -> Result<ChallengeTrack, String> {
    generate_with(
        DrillSeed {
            kind,
            width_m: w,
            lap_m: lap,
            variant: v,
        },
        |_| Ok(()),
    )
}

#[test]
fn drill_seed_round_trip_and_example() {
    let s = encode(DrillKind::S, 28, 800, 1).unwrap();
    assert_eq!(s, 5_932_880_001);
    assert!(in_band(s));
    assert_eq!(
        classify(s),
        Some(Ok(DrillSeed {
            kind: DrillKind::S,
            width_m: 28,
            lap_m: 800,
            variant: 1
        }))
    );
    for k in ALL {
        for (w, lap, v) in [(8, 400, 0), (40, 999, 99), (16, 750, 42), (8, 1000, 0), (40, 1999, 99), (28, 1200, 1)] {
            let seed = encode(k, w, lap, v).unwrap();
            let d = classify(seed).unwrap().unwrap();
            assert_eq!((d.kind, d.width_m, d.lap_m, d.variant), (k, w, lap, v));
            assert_eq!(d.to_seed(), seed);
            assert_eq!(super::super::band_width_m(seed), Some(w));
        }
        assert_eq!(DrillKind::parse(k.label()), Some(k));
        assert_eq!(DrillKind::from_code(k.code()), Some(k));
    }
    assert_eq!(DrillKind::parse("s_chain"), Some(DrillKind::SChain));
    assert_eq!(DrillKind::parse("sgrow"), Some(DrillKind::SGrow));
    assert_eq!(encode(DrillKind::L, 7, 800, 0), None);
    assert_eq!(encode(DrillKind::L, 28, 2000, 0), None);
    // v2 long laps: width field + 50, lap field - 1000
    assert_eq!(encode(DrillKind::L, 28, 1200, 1), Some(5_957_820_001));
    assert_eq!(encode(DrillKind::L, 28, 1000, 0), Some(5_957_800_000));
    assert_eq!(encode(DrillKind::S, 16, 1999, 99), Some(5_936_699_999));
    assert_eq!(encode(DrillKind::L, 28, 399, 0), None);
    assert_eq!(encode(DrillKind::L, 28, 800, 100), None);
}

#[test]
fn bad_drill_seed_is_an_explicit_error_never_a_track() {
    // type 9, width 50, width 0, lap 300, lap 050
    for bad in [
        5_992_880_001u64,
        5_935_080_001,
        5_930_080_001,
        5_932_830_001,
        5_932_805_001,
    ] {
        assert!(in_sub_band(bad));
        assert!(matches!(classify(bad), Some(Err(_))), "{bad}");
        // the parent band never decodes a drill-sub-band seed as a challenge seed
        assert!(matches!(band_classify(bad), Some(Err(_))), "{bad}");
        assert_eq!(decode(bad), None);
        assert_eq!(super::super::band_width_m(bad), None);
        assert!(super::super::generate_for_seed(bad, |_| Ok(())).is_err());
    }
    // valid drill seeds are also not challenge seeds for `decode`
    assert_eq!(decode(5_932_880_001), None);
    // outside the sub-band
    assert_eq!(classify(5_280_800_001), None);
    assert_eq!(classify(6_000_000_000), None);
    assert_eq!(classify(5_899_999_999), None);
}

#[test]
fn every_drill_type_builds_at_lap_900_widths_28_and_16() {
    for k in ALL {
        for w in [28u32, 16] {
            for v in 1..=3 {
                let t = build(k, w, 900, v).unwrap_or_else(|e| panic!("{k:?} w{w} v{v}: {e}"));
                assert_eq!(t.drill.unwrap().kind, k);
                assert_eq!(t.world_seed, encode(k, w, 900, v).unwrap());
                assert!((t.lap_m - 900.0).abs() <= 90.0, "{k:?} lap {}", t.lap_m);
                let metres: Vec<bevy::math::Vec2> = t.wps_cells.iter().map(|p| *p * 3.0).collect();
                strict::check(&metres, w as f32).unwrap();
                // multiset of pieces = the drill set
                let mut got: Vec<Kind> = t.pieces.iter().map(|p| p.kind).collect();
                let mut want = k.set_n(copies(&t));
                assert!(copies(&t) == k.count_for(w as f32, 900) || t.attempt >= ATTEMPTS / 4, "{k:?}");
                got.sort();
                want.sort();
                assert_eq!(got, want, "{k:?}");
            }
        }
    }
}

/// Centre-line metres of straight between the end of piece `a` and the start of the next
/// piece (cyclic: the last piece's gap runs over the closing connector and the start
/// straight), and between the end of the previous piece and the start of `a`.
fn gap_after(t: &ChallengeTrack, a: usize) -> f32 {
    let m: Vec<bevy::math::Vec2> = t.wps_cells.iter().map(|p| *p * 3.0).collect();
    let arc = |i: usize, j: usize| -> f32 { (i..j).map(|k| m[k].distance(m[k + 1])).sum() };
    let p = &t.pieces[a];
    if a + 1 < t.pieces.len() {
        arc(p.last_wp, t.pieces[a + 1].first_wp)
    } else {
        arc(p.last_wp, m.len() - 1) + arc(0, t.pieces[0].first_wp)
    }
}

fn gap_before(t: &ChallengeTrack, a: usize) -> f32 {
    gap_after(t, if a == 0 { t.pieces.len() - 1 } else { a - 1 })
}

/// Review H2 + review-v2 M-A: every copy has at least 2 x width of straight BEFORE and
/// AFTER it (whatever is next to it: a copy, a ring arc, the start), at widths 28 and
/// 16, laps 800 and 900 (width 28, lap 800: S-CHAIN does not close, U builds only 2 of 6
/// variants; both are documented as lap 900).
#[test]
fn every_drilled_copy_is_isolated_by_two_widths_on_both_sides() {
    for k in ALL.into_iter().filter(|k| *k != DrillKind::Mix) {
        let piece = k.piece().unwrap();
        for (w, lap) in [(28u32, 800u32), (16, 800), (28, 900), (16, 900)] {
            if k == DrillKind::U && (w, lap) == (28, 800) {
                continue; // 2 of 6 variants build at width 28, lap 800 (documented: use 900)
            }
            if k == DrillKind::SChain && (w, lap) == (28, 800) {
                assert!(build(k, w, lap, 1).is_err(), "S-CHAIN w28 l800 is documented as not buildable");
                continue;
            }
            for v in 1..=3 {
                let t = build(k, w, lap, v).unwrap_or_else(|e| panic!("{k:?} w{w} l{lap} v{v}: {e}"));
                let mut checked = 0;
                for a in 0..t.pieces.len() {
                    if t.pieces[a].kind != piece {
                        continue;
                    }
                    let (b, g) = (gap_before(&t, a), gap_after(&t, a));
                    let need = 2.0 * w as f32 - 0.05;
                    assert!(g >= need && b >= need, "{k:?} w{w} l{lap} v{v} piece {}: before {b:.1} after {g:.1}", a + 1);
                    checked += 1;
                }
                assert_eq!(checked, copies(&t));
                assert!(checked >= k.min_count() && checked <= k.count_for(w as f32, lap));
            }
        }
    }
}

/// Turning drills have no filler ring: the corners are the drilled piece, all to one
/// side, and the jogs come in left/right pairs. S-type drills keep the identical ring.
#[test]
fn ring_is_the_drilled_piece_for_turning_types_and_the_filler_for_s_types() {
    for k in ALL.into_iter().filter(|k| *k != DrillKind::Mix) {
        let t = build(k, 28, 900, 2).unwrap();
        let piece = k.piece().unwrap();
        let drilled: Vec<_> = t.pieces.iter().filter(|p| p.kind == piece).collect();
        assert_eq!(copies(&t), drilled.len());
        assert!(drilled.len() <= k.count_for(28.0, 900) && drilled.len() >= k.min_count());
        let filler: Vec<_> = t.pieces.iter().filter(|p| p.kind == Kind::Filler).collect();
        if k.ring_corners() > 0 {
            assert!(filler.is_empty(), "{k:?} has no filler");
            let r = k.ring_corners();
            assert_eq!(r as f32 * piece.net_turn_deg(), 360.0);
            let left = drilled.iter().filter(|p| p.hand > 0.0).count();
            let right = drilled.len() - left;
            assert_eq!(left.abs_diff(right), r, "{k:?}: corners one side, jogs balanced");
        } else {
            assert_eq!(filler.len(), FILLER_ARCS);
            if piece.net_turn_deg() > 0.0 {
                let left = drilled.iter().filter(|p| p.hand > 0.0).count();
                assert_eq!(2 * left, drilled.len(), "{k:?} (U) pairs half left, half right");
            }
            let side = filler[0].hand;
            for f in &filler {
                assert_eq!(f.hand, side, "ring arcs turn to one side");
                assert!((f.length_m - FILLER_RADIUS_M * std::f32::consts::FRAC_PI_2).abs() < 1e-3);
            }
        }
        let (m, share) = drilled_share(&t);
        let want: f32 = drilled.iter().map(|p| p.length_m).sum();
        assert!((m - want).abs() < 1e-3 && share > 0.03 && share < 0.8, "{k:?} share {share}");
    }
}

#[test]
fn count_grows_with_the_lap_and_shrinks_with_the_width() {
    for k in ALL.into_iter().filter(|k| *k != DrillKind::Mix) {
        let (a, b) = (k.count_for(28.0, 800), k.count_for(28.0, 999));
        assert!(b >= a && a >= k.min_count(), "{k:?} {a} {b}");
        assert_eq!((a - k.min_count()) % k.step(), 0);
        assert!(k.count_for(16.0, 800) >= a, "{k:?}");
    }
}

#[test]
fn drill_generation_is_deterministic_and_variants_differ() {
    for k in [DrillKind::S, DrillKind::L, DrillKind::Long, DrillKind::Mix] {
        let a = build(k, 28, 800, 1).unwrap();
        let b = build(k, 28, 800, 1).unwrap();
        assert_eq!(a.wps_cells, b.wps_cells);
        let c = build(k, 28, 800, 2).unwrap();
        assert_ne!(a.wps_cells, c.wps_cells, "{k:?}");
    }
}

#[test]
fn mix_is_the_legacy_piece_set_and_lap_floor_is_enforced() {
    let t = build(DrillKind::Mix, 28, 800, 1).unwrap();
    let mut got: Vec<Kind> = t.pieces.iter().map(|p| p.kind).collect();
    let mut want = PIECE_SET.to_vec();
    got.sort();
    want.sort();
    assert_eq!(got, want);
    let e = build(DrillKind::Long, 28, 500, 1).unwrap_err();
    assert!(e.contains("minimum buildable"), "{e}");
}

#[test]
fn s_grow_starts_tight_and_ends_long() {
    let p = super::super::prims(Kind::SGrow, 1.0, 28.0);
    let radii: Vec<f32> = p
        .iter()
        .filter_map(|x| match x {
            super::super::Prim::Arc { r, .. } => Some(*r),
            _ => None,
        })
        .collect();
    assert_eq!(radii, vec![14.0, 45.0]);
    let chain = super::super::prims(Kind::SChain, 1.0, 28.0);
    assert_eq!(chain.len(), 3 * S_CHAIN_LEN);
}
