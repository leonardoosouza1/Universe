//! Unit tests for the gauntlet generator (pure geometry, no world gate).

use super::*;
use crate::challenge_track::{decode, in_band as band_in_band, strict};

fn make(w: u32, lap_hm: u32, holes: u32, v: u32) -> ChallengeTrack {
    let g = classify(encode(w, lap_hm, holes, v).unwrap()).unwrap().unwrap();
    generate_with(g, |_| Ok(())).unwrap_or_else(|e| panic!("{e}"))
}

fn metres(t: &ChallengeTrack) -> Vec<Vec2> {
    t.wps_cells.iter().map(|p| *p * CELULA).collect()
}

#[test]
fn seed_round_trip_and_band_limits() {
    let s = encode(12, 50, 3, 7).unwrap();
    assert_eq!(s, 6_125_030_007);
    assert_eq!(
        classify(s),
        Some(Ok(GauntletSeed { width_m: 12, lap_hm: 50, holes_per_km: 3, variant: 7 }))
    );
    for w in [8, 16, 28] {
        for lap in [20, 55, 80] {
            for h in [0, 9] {
                for v in [0, 1, 9999] {
                    let s = encode(w, lap, h, v).unwrap();
                    let g = classify(s).unwrap().unwrap();
                    assert_eq!((g.width_m, g.lap_hm, g.holes_per_km, g.variant), (w, lap, h, v));
                    assert_eq!(g.to_seed(), s);
                    assert!(band_in_band(s), "{s} routes to the challenge builder");
                    assert_eq!(decode(s), None, "{s} is not a challenge seed");
                    assert_eq!(crate::challenge_track::band_width_m(s), Some(w));
                }
            }
        }
    }
    assert_eq!(encode(7, 50, 0, 0), None);
    assert_eq!(encode(29, 50, 0, 0), None);
    assert_eq!(encode(12, 19, 0, 0), None);
    assert_eq!(encode(12, 81, 0, 0), None);
    assert_eq!(encode(12, 50, 10, 0), None);
    // inside the band but not decodable: an error, never another family
    for bad in [6_000_000_000u64, 6_070_000_000, 6_121_900_000, 6_290_000_000] {
        assert!(matches!(classify(bad), Some(Err(_))), "{bad}");
    }
    assert_eq!(classify(5_999_999_999), None);
    assert_eq!(classify(7_000_000_000), None);
    assert!(!band_in_band(7_000_000_000));
}

#[test]
fn closed_simple_deterministic_tracks() {
    for v in 1..=3 {
        let t = make(12, 30, 0, v);
        let again = make(12, 30, 0, v);
        assert_eq!(t.wps_cells, again.wps_cells, "determinism v{v}");
        assert_eq!(sequence(&t), sequence(&again));
        let pts = metres(&t);
        // closure: the polyline ends exactly where it starts, turning number +-1
        assert_eq!(pts.first(), pts.last());
        let n = pts.len() - 1;
        let mut turn = 0.0f32;
        for i in 0..n {
            let a = pts[i] - pts[(i + n - 1) % n];
            let b = pts[i + 1] - pts[i];
            turn += a.perp_dot(b).atan2(a.dot(b));
        }
        assert!((turn.abs() - std::f32::consts::TAU).abs() < 1e-2, "v{v}: turn {turn}");
        // no self-intersection, clearance, radius, span
        assert_eq!(strict::first_crossing(&pts), None, "v{v}");
        strict::check(&pts, 12.0).unwrap();
        let g = crate::challenge_track::measure_geometry(&pts, 12.0);
        crate::challenge_track::check_geometry(&g, 12.0).unwrap();
        assert!(g.min_clearance_m >= need_m(12.0));
        assert!((g.lap_m - 3000.0).abs() <= 300.0, "lap {}", g.lap_m);
        assert!(t.r_min_m >= 6.0);
        // the pieces' bends never go below the family minimum radius
        let info = t.gauntlet.as_ref().unwrap();
        assert!(info.bends.iter().all(|b| b.r_min_m >= MIN_RADIUS_M - 1e-3));
    }
}

#[test]
fn variants_draw_different_sequences() {
    let a = sequence(&make(12, 30, 0, 1));
    let b = sequence(&make(12, 30, 0, 2));
    assert_ne!(a, b);
}

#[test]
fn hole_density_changes_only_the_holes() {
    let t0 = make(12, 30, 0, 4);
    let t5 = make(12, 30, 5, 4);
    assert_eq!(t0.wps_cells, t5.wps_cells, "layout independent of the hole digit");
    assert!(holes::holes_cells(t0.world_seed, &t0.wps_cells, 12.0).is_empty());
    let h = holes::holes_cells(t5.world_seed, &t5.wps_cells, 12.0);
    let want = (5.0 * t5.lap_m / 1000.0).round() as usize;
    assert!(h.len() + 2 >= want && h.len() <= want, "{} of {want}", h.len());
    // every hole cell centre stays >= 3.1 m from the centre line
    let pts = metres(&t5);
    for a in &h {
        for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let c = (*a + Vec2::new(dx, dy)) * CELULA;
            let d = pts
                .windows(2)
                .map(|s| crate::challenge_track::dist_to_segment(c, s[0], s[1]))
                .fold(f32::INFINITY, f32::min);
            assert!(d >= 1.5 * std::f32::consts::SQRT_2 + 1.0 - 1e-3, "hole cell {c} at {d} m");
        }
    }
    // narrower than the hole floor: none
    assert!(holes::holes_cells(encode(8, 30, 5, 4).unwrap(), &t5.wps_cells, 8.0).is_empty());
}

/// junto: carro's --hole-density on a gauntlet seed scales holes/km with the seed's own
/// placement rule; X = 1 is the seed's list, a smaller X is a prefix of a larger one.
#[test]
fn hole_density_scales_gauntlet_holes_per_km() {
    let t = make(12, 30, 3, 4);
    let base = holes::holes_cells(t.world_seed, &t.wps_cells, 12.0);
    assert_eq!(base, holes::holes_cells_scaled(t.world_seed, &t.wps_cells, 12.0, 1.0));
    let h2 = holes::holes_cells_scaled(t.world_seed, &t.wps_cells, 12.0, 2.0);
    assert!(h2.len() > base.len(), "{} vs {}", h2.len(), base.len());
    assert_eq!(&h2[..base.len()], &base[..], "X = 1 holes are the first X = 2 holes");
    let h_half = holes::holes_cells_scaled(t.world_seed, &t.wps_cells, 12.0, 0.5);
    assert!(h_half.len() <= base.len() && base.starts_with(&h_half));
    assert!(holes::holes_cells_scaled(t.world_seed, &t.wps_cells, 12.0, 0.0).is_empty());
    let none = make(12, 30, 0, 4);
    assert!(holes::holes_cells_scaled(none.world_seed, &none.wps_cells, 12.0, 4.0).is_empty());
}

#[test]
fn dubins_words_reach_the_goal() {
    // drive each word with the turtle formula and land on the goal pose
    let (p0, th0, p1, th1, r) = (Vec2::new(0.0, 0.0), 0.3f32, Vec2::new(-120.0, 80.0), 0.0f32, 20.0);
    let words = grow_dubins_for_test(p0, th0, p1, th1, r);
    assert!(words.len() >= 2);
    for (a1, l, a2) in words {
        let mut p = p0;
        let mut h = th0;
        for (a, line) in [(a1, 0.0), (0.0, l), (a2, 0.0)] {
            if a != 0.0 {
                let c = p + Vec2::new(-h.sin(), h.cos()) * (a.signum() * r);
                h += a;
                p = c + Vec2::new(h.sin(), -h.cos()) * (a.signum() * r);
            }
            p += Vec2::new(h.cos(), h.sin()) * line;
        }
        assert!(p.distance(p1) < 1e-2, "end {p}");
        assert!((h - th1).rem_euclid(std::f32::consts::TAU).min(std::f32::consts::TAU - (h - th1).rem_euclid(std::f32::consts::TAU)) < 1e-3);
    }
}

fn grow_dubins_for_test(p0: Vec2, th0: f32, p1: Vec2, th1: f32, r: f32) -> Vec<(f32, f32, f32)> {
    grow::dubins_for_test(p0, th0, p1, th1, r)
}
