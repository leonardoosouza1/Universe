//! Unit tests for `challenge_track` (split out for the 600-line cap).

use super::*;

fn sorted_kinds(t: &ChallengeTrack) -> Vec<Kind> {
    let mut k: Vec<Kind> = t.pieces.iter().map(|p| p.kind).collect();
    k.sort();
    k
}

#[test]
fn encode_decode_round_trip_and_band_limits() {
    let s = encode(28, 800, 3).unwrap();
    assert_eq!(s, 5_280_800_003);
    assert_eq!(
        decode(s),
        Some(ChallengeSeed {
            width_m: 28,
            lap_m: 800,
            variant: 3
        })
    );
    for outside in [
        8005u64,
        1_004_003,
        4_999_999_999,
        6_000_000_000,
        5_000_000_000,
    ] {
        assert_eq!(decode(outside), None, "{outside}");
    }
    assert_eq!(encode(28, 399, 0), None);
    assert_eq!(encode(7, 800, 0), None);
}

#[test]
fn handedness_patterns_all_close_heading() {
    let p = handedness_patterns();
    assert!(!p.is_empty());
    for signs in &p {
        let net: f32 = (0..PIECE_SET.len())
            .map(|i| signs[i] * PIECE_SET[i].net_turn_deg())
            .sum();
        assert!((net - 360.0).abs() < 1e-3);
    }
}

#[test]
fn same_piece_multiset_for_every_seed() {
    let mut want = PIECE_SET.to_vec();
    want.sort();
    for v in 1..=12 {
        let t = generate(28, 800, v).unwrap();
        assert_eq!(sorted_kinds(&t), want, "variant {v}");
        // same piece geometry too: total arc length of the piece set is constant
        let total: f32 = t.pieces.iter().map(|p| p.length_m).sum();
        let t1 = generate(28, 800, 1).unwrap();
        let total1: f32 = t1.pieces.iter().map(|p| p.length_m).sum();
        assert!(
            (total - total1).abs() < 1e-3,
            "variant {v}: {total} vs {total1}"
        );
    }
}

#[test]
fn order_differs_across_seeds() {
    let mut seen: Vec<Vec<(Kind, i32)>> = Vec::new();
    for v in 1..=12 {
        let t = generate(28, 800, v).unwrap();
        let key: Vec<(Kind, i32)> = t.pieces.iter().map(|p| (p.kind, p.hand as i32)).collect();
        assert!(
            !seen.contains(&key),
            "variant {v} repeats an earlier layout"
        );
        seen.push(key);
    }
}

#[test]
fn generation_is_deterministic() {
    for v in [1u32, 7, 12] {
        let a = generate(28, 800, v).unwrap();
        let b = generate(28, 800, v).unwrap();
        assert_eq!(a.attempt, b.attempt);
        assert_eq!(a.wps_cells.len(), b.wps_cells.len());
        for (p, q) in a.wps_cells.iter().zip(&b.wps_cells) {
            assert_eq!(p.x.to_bits(), q.x.to_bits());
            assert_eq!(p.y.to_bits(), q.y.to_bits());
        }
    }
}

#[test]
fn accepted_tracks_pass_the_geometric_gate_and_close() {
    for v in 1..=12 {
        let t = generate(28, 800, v).unwrap();
        let m: Vec<Vec2> = t.wps_cells.iter().map(|p| *p * CELULA).collect();
        let g = measure_geometry(&m, 28.0);
        check_geometry(&g, 28.0).unwrap();
        assert_eq!(t.wps_cells.first(), t.wps_cells.last());
        assert!((g.lap_m - 800.0).abs() <= 80.0, "lap {}", g.lap_m);
        assert!(g.r_min_m >= MIN_RADIUS_M);
    }
}

#[test]
fn impossible_request_is_rejected_not_returned() {
    // the piece set alone is longer than 400 m: no valid track may come back
    assert!(generate(28, 400, 1).is_err());
}

#[test]
fn crossing_polyline_fails_clearance() {
    // figure-eight: crosses itself
    let mut pts = Vec::new();
    for k in 0..=72 {
        let t = k as f32 / 72.0 * std::f32::consts::TAU;
        pts.push(Vec2::new(200.0 * t.sin(), 100.0 * (2.0 * t).sin()));
    }
    let g = measure_geometry(&pts, 28.0);
    assert!(check_geometry(&g, 28.0).is_err());
}

// ── review items A2-A4 ──────────────────────────────────────────────────────

#[test]
fn band_seed_that_does_not_decode_is_an_error_not_another_track() {
    // width 7, lap 300, width 50, family at a width outside the set
    for bad in [5_070_800_001u64, 5_280_300_001, 5_500_800_001, 5_120_800_501] {
        assert!(in_band(bad));
        assert!(
            matches!(classify(bad), Some(Err(_))),
            "{bad} must be an explicit error"
        );
        assert_eq!(decode(bad), None);
    }
    assert!(classify(8005).is_none());
    assert!(classify(1_004_003).is_none());
    assert!(matches!(classify(5_280_800_001), Some(Ok(_))));
    assert!(matches!(classify(5_200_800_501), Some(Ok(_))));
}

#[test]
fn minimum_buildable_lap_is_computed_and_enforced() {
    // 60 start + pieces (U r 19.5 at width 28) + 13 connectors of 6 m
    let m28 = min_lap_m(28.0);
    assert!((m28 - 601.9).abs() < 0.5, "{m28}");
    assert!(min_lap_m(16.0) < m28, "the U is the only width-dependent piece");
    assert_eq!(min_lap_target_m(28.0), 548);
    let e = generate(28, 540, 1).unwrap_err();
    assert!(e.contains("minimum buildable"), "{e}");
}

#[test]
fn family_layout_has_the_same_order_and_sides_at_every_width() {
    for k in 1..=4u32 {
        let v = FAMILY_VARIANT_BASE + k;
        let tracks: Vec<ChallengeTrack> = FAMILY_WIDTHS_M
            .iter()
            .map(|&w| generate(w, 800, v).unwrap())
            .collect();
        let key = |t: &ChallengeTrack| -> Vec<(Kind, i32)> {
            t.pieces.iter().map(|p| (p.kind, p.hand as i32)).collect()
        };
        for t in &tracks[1..] {
            assert_eq!(t.attempt, tracks[0].attempt, "layout {k}");
            assert_eq!(key(t), key(&tracks[0]), "layout {k} width {}", t.seed.width_m);
        }
        // and every width passes the strict gate
        for t in &tracks {
            let m: Vec<Vec2> = t.wps_cells.iter().map(|p| *p * CELULA).collect();
            strict::check(&m, t.seed.width_m as f32).unwrap();
        }
    }
}

#[test]
fn crossing_polyline_is_found_by_the_segment_test() {
    let mut pts = Vec::new();
    for k in 0..=72 {
        let t = k as f32 / 72.0 * std::f32::consts::TAU;
        pts.push(Vec2::new(200.0 * t.sin(), 100.0 * (2.0 * t).sin()));
    }
    assert!(strict::first_crossing(&pts).is_some());
    // a plain circle does not cross
    let circle: Vec<Vec2> = (0..=72)
        .map(|k| {
            let t = k as f32 / 72.0 * std::f32::consts::TAU;
            Vec2::new(150.0 * t.cos(), 150.0 * t.sin())
        })
        .collect();
    assert!(strict::first_crossing(&circle).is_none());
    assert!(strict::check(&circle, 28.0).is_ok());
}

/// The reviewer's class of defect: a fold of the road INSIDE the window the original
/// gate skips (pairs closer than 2 (w + 9) m along the lap). Searched among the
/// generator's own legacy candidates (original gate only, no world gate), the first one
/// the original gate accepts while two folded legs sit closer than the road width (the
/// asphalt of the two legs joins: a shortcut) must be
/// refused by the strict gate. The pieces around the fold are printed.
#[test]
fn fold_inside_the_old_window_passes_the_old_gate_and_fails_the_strict_gate() {
    let patterns = handedness_patterns();
    let w = 28u32;
    let mut found = None;
    'search: for v in 1..=400u32 {
        let seed = ChallengeSeed {
            width_m: w,
            lap_m: 800,
            variant: v,
        };
        for attempt in 0..40u64 {
            let Ok(t) = build_attempt(seed, v, attempt, &patterns, false) else {
                continue;
            };
            let m: Vec<Vec2> = t.wps_cells.iter().map(|p| *p * CELULA).collect();
            if let Some(f) = strict::tightest_fold(&m, w as f32) {
                if f.0 < w as f32 && strict::first_crossing(&m).is_none() {
                    found = Some((t, m, f));
                    break 'search;
                }
            }
        }
    }
    let (t, m, (d, i, j, net)) = found.expect("an old-gate-accepted candidate with folded legs");
    let near = |wp: usize| {
        t.pieces
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| {
                if (p.first_wp..=p.last_wp).contains(&wp) {
                    0
                } else {
                    p.first_wp.abs_diff(wp).min(p.last_wp.abs_diff(wp))
                }
            })
            .map(|(k, p)| format!("#{} {}{}", k + 1, p.kind.label(), if p.hand > 0.0 { "<" } else { ">" }))
            .unwrap()
    };
    eprintln!(
        "variant {} attempt {}: legs {d:.1} m apart, {net:.0} deg fold, vertex {i} near {} / segment {j} near {}",
        t.seed.variant,
        t.attempt,
        near(i),
        near(j)
    );
    // the original gate accepted it ...
    check_geometry(&measure_geometry(&m, w as f32), w as f32).unwrap();
    // ... the strict gate does not
    let e = strict::check(&m, w as f32).unwrap_err();
    assert!(e.contains("folded legs"), "{e}");
}
