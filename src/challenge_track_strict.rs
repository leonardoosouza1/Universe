//! Strict self-clearance for FAMILY challenge seeds (review item A4).
//!
//! `measure_geometry` skips every pair of road points closer than `2 (w + 9)` m along
//! the lap, so a tight fold inside that window passed: V< + 6 m + L< turns 210 deg in
//! ~40 m and puts the entry and exit legs 20.9 m apart at width 28 (wall gone, asphalt
//! joined: a shortcut). Two rules close that window:
//!
//! 1. CROSSING: no two non-adjacent segments of the closed polyline may intersect
//!    (checked everywhere, independent of any window).
//! 2. FOLD: inside the window, a vertex i and a segment j more than `w + 9` m apart along
//!    the lap, whose headings differ by at least `FOLD_DEG` along the road between them
//!    (the road has folded back toward itself), must be at least `w + 9` m apart, i.e.
//!    a full wall on each side. A single corner below `FOLD_DEG` is exempt: cutting the
//!    inside of the V (120 deg) is that corner's apex, not two legs merging. The U piece
//!    passes by construction (`u_radius_m` keeps its legs `w + 11` m apart; the nearest
//!    folded pair, ~154 deg into the arc against the entry, is 38.0 m at width 28).
//!
//! Pairs more than `2 (w + 9)` m apart along the lap keep the original rule of
//! `check_geometry` (distance >= w + 9 regardless of heading).

use bevy::math::Vec2;

use super::{WALL_M, dist_to_segment};

/// Heading change (deg) from which two parts of the road count as folded legs.
pub const FOLD_DEG: f32 = 150.0;

fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Proper intersection of segments p1p2 and q1q2 (touching endpoints do not count).
fn segments_cross(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2) -> bool {
    let d1 = cross(q2 - q1, p1 - q1);
    let d2 = cross(q2 - q1, p2 - q1);
    let d3 = cross(p2 - p1, q1 - p1);
    let d4 = cross(p2 - p1, q2 - p1);
    d1 * d2 < 0.0 && d3 * d4 < 0.0
}

/// First pair (a, b) of non-adjacent segments that cross, on a CLOSED polyline
/// (`pts.last() == pts.first()`; segment k joins `pts[k]` and `pts[k + 1]`).
pub fn first_crossing(pts: &[Vec2]) -> Option<(usize, usize)> {
    let m = pts.len().saturating_sub(1);
    for a in 0..m {
        for b in a + 2..m {
            if a == 0 && b == m - 1 {
                continue; // they share pts[0] across the seam
            }
            if segments_cross(pts[a], pts[a + 1], pts[b], pts[b + 1]) {
                return Some((a, b));
            }
        }
    }
    None
}

/// Smallest distance between folded legs inside the local window, with the pair that
/// realises it: `(distance_m, vertex, segment, heading_change_deg)`.
pub fn tightest_fold(pts: &[Vec2], width_m: f32) -> Option<(f32, usize, usize, f32)> {
    let m = pts.len().checked_sub(1)?;
    if m < 3 {
        return None;
    }
    let need = width_m + 2.0 * WALL_M;
    let window = 2.0 * need;
    let mut arcs = vec![0.0f32; m + 1];
    for k in 1..=m {
        arcs[k] = arcs[k - 1] + pts[k].distance(pts[k - 1]);
    }
    let lap = arcs[m];
    let dir = |k: usize| (pts[k + 1] - pts[k]).normalize_or_zero();
    // signed turn at vertex v: from segment v-1 (wrapping) to segment v
    let turn: Vec<f32> = (0..m)
        .map(|v| {
            let (a, b) = (dir((v + m - 1) % m), dir(v));
            cross(a, b).atan2(a.dot(b))
        })
        .collect();
    // prefix over two laps so a forward run may wrap the seam
    let mut pre = vec![0.0f32; 2 * m + 1];
    for k in 0..2 * m {
        pre[k + 1] = pre[k] + turn[k % m];
    }
    // heading change from segment a to segment b going FORWARD: turns at a+1..=b
    let forward_turn = |a: usize, b: usize| {
        let b2 = if b >= a { b } else { b + m };
        pre[b2 + 1] - pre[a + 1]
    };
    let mut best: Option<(f32, usize, usize, f32)> = None;
    for i in 0..m {
        for j in 0..m {
            let seg = pts[j].distance(pts[j + 1]);
            let mid = arcs[j] + 0.5 * seg;
            let d = (arcs[i] - mid).abs();
            let along = d.min(lap - d) - 0.5 * seg;
            if along <= need || along > window {
                continue;
            }
            let fwd = (mid - arcs[i]).rem_euclid(lap) <= 0.5 * lap;
            let net = if fwd {
                forward_turn(i, j)
            } else {
                forward_turn(j, i)
            }
            .abs()
            .to_degrees();
            if net < FOLD_DEG {
                continue;
            }
            let dist = dist_to_segment(pts[i], pts[j], pts[j + 1]);
            if best.is_none_or(|b| dist < b.0) {
                best = Some((dist, i, j, net));
            }
        }
    }
    best
}

/// The strict gate: `Err` names the first failed rule.
pub fn check(pts: &[Vec2], width_m: f32) -> Result<(), String> {
    if let Some((a, b)) = first_crossing(pts) {
        return Err(format!("segments {a} and {b} cross"));
    }
    let need = width_m + 2.0 * WALL_M;
    if let Some((d, i, j, net)) = tightest_fold(pts, width_m) {
        if d < need {
            return Err(format!(
                "folded legs {d:.1} m < {need:.1} m (vertex {i}, segment {j}, heading change {net:.0} deg)"
            ));
        }
    }
    Ok(())
}
