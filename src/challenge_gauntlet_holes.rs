//! Holes of a gauntlet track: `holes_per_km` (from the seed) per km of lap, placed from
//! the waypoints alone (the world builds them through `world::track_holes_for_seed`, so
//! they cannot depend on the generator's piece table).
//!
//! Each hole is the world's 2x2-cell block (6 m) anchored at the returned cell. Sites:
//! 40 % at the middle of a bend on its INNER side (the apex), 30 % 10-40 m after a bend
//! on its OUTER side (where the car drifts out), 30 % anywhere on a random side. Never in
//! the first `START_FREE_M` of the lap nor the last 40 m, at least `SPACING_M` apart.
//! Safety (keeps `validar_pista` and a free lane): every cell of the block has its centre
//! at least `AXIS_CLEAR_M` from the centre line (its edge >= 1 m from the axis whatever
//! the road's orientation), and at least one cell lies on the road. The world overlays
//! holes only on road cells and, for this band, from `HOLES_MIN_WIDTH_M` up.

use bevy::math::Vec2;

use super::{classify, need_m};
use crate::pista_gen::{CELULA, Rng};

pub const HOLES_MIN_WIDTH_M: f32 = 10.0;
const START_FREE_M: f32 = 130.0;
const SPACING_M: f32 = 45.0;
const AXIS_CLEAR_M: f32 = 1.5 * std::f32::consts::SQRT_2 + 1.0;
const TURN_EPS_RAD: f32 = 0.01;

struct Line {
    pts: Vec<Vec2>,
    arcs: Vec<f32>,
}

impl Line {
    fn at(&self, s: f32) -> (usize, Vec2, Vec2) {
        let j = self.arcs.partition_point(|a| *a <= s).clamp(1, self.pts.len() - 1) - 1;
        let (a, b) = (self.pts[j], self.pts[j + 1]);
        let t = ((s - self.arcs[j]) / (self.arcs[j + 1] - self.arcs[j]).max(1e-6)).clamp(0.0, 1.0);
        let d = (b - a).normalize_or_zero();
        (j, a + (b - a) * t, Vec2::new(-d.y, d.x))
    }
    /// Distance to the centre line, searching segments within `win` metres along it.
    fn axis_dist(&self, q: Vec2, s: f32, win: f32) -> f32 {
        let mut best = f32::INFINITY;
        for j in 0..self.pts.len() - 1 {
            if (self.arcs[j] - s).abs() > win && (self.arcs[j + 1] - s).abs() > win {
                continue;
            }
            best = best.min(super::super::dist_to_segment(q, self.pts[j], self.pts[j + 1]));
        }
        best
    }
}

/// Hole anchor cells for a gauntlet seed on its own waypoints (cells). Empty for a seed
/// outside the band, a zero density or a width below `HOLES_MIN_WIDTH_M`.
pub fn holes_cells(seed: u64, wps_cells: &[Vec2], width_m: f32) -> Vec<Vec2> {
    holes_cells_scaled(seed, wps_cells, width_m, 1.0)
}

/// junto: `holes_cells` under carro's `--hole-density X`. The seed's own rule with
/// `round(holes_per_km * X * lap_km)` holes instead of `round(holes_per_km * lap_km)`:
/// same sites (apex / after the bend / anywhere), same start-free zone, same 45 m spacing
/// and axis clearance. The draws are sequential, so the holes of a smaller X are the first
/// holes of a larger X (X = 1 is bit-identical to `holes_cells`). A seed with 0 holes/km
/// stays without holes; when the spacing leaves no free site (30 tries per hole) the count
/// stops short of the target.
pub fn holes_cells_scaled(seed: u64, wps_cells: &[Vec2], width_m: f32, density: f32) -> Vec<Vec2> {
    let Some(Ok(g)) = classify(seed) else {
        return Vec::new();
    };
    holes_cells_draw(g.holes_per_km, seed ^ 0x4F1E_5B0C_A11E, wps_cells, width_m, density)
}

/// Holes per km of a gauntlet seed (`None` outside the band).
pub fn holes_per_km(seed: u64) -> Option<u32> {
    match classify(seed) {
        Some(Ok(g)) => Some(g.holes_per_km as u32),
        _ => None,
    }
}

/// junto-fix G2: the band's hole rule (sites, start-free zone, 45 m spacing, axis clearance)
/// driven by an explicit rng seed, so a track can get a NEW layout per lap / per distance.
/// `holes_cells_scaled` is this with `seed ^ 0x4F1E_5B0C_A11E` (bit-identical).
pub fn holes_cells_draw(holes_per_km: u32, rng_seed: u64, wps_cells: &[Vec2], width_m: f32, density: f32) -> Vec<Vec2> {
    if holes_per_km == 0 || width_m < HOLES_MIN_WIDTH_M - 1e-3 || wps_cells.len() < 4 {
        return Vec::new();
    }
    let pts: Vec<Vec2> = wps_cells.iter().map(|p| *p * CELULA).collect();
    let mut arcs = vec![0.0f32];
    for k in 1..pts.len() {
        arcs.push(arcs[k - 1] + pts[k].distance(pts[k - 1]));
    }
    let lap = *arcs.last().unwrap();
    let line = Line { pts, arcs };
    // bends: runs of same-sign turning vertices
    let n = line.pts.len() - 1;
    let mut bends: Vec<(f32, f32, f32)> = Vec::new(); // (start, end, sign)
    let mut cur: Option<(f32, f32, f32)> = None;
    for i in 1..n {
        let (a, b) = (line.pts[i] - line.pts[i - 1], line.pts[i + 1] - line.pts[i]);
        let t = a.perp_dot(b).atan2(a.dot(b));
        let sg = if t.abs() < TURN_EPS_RAD { 0.0 } else { t.signum() };
        match cur {
            Some((s0, _, cs)) if cs == sg => cur = Some((s0, line.arcs[i], cs)),
            _ => {
                if let Some(c) = cur.take() {
                    if c.2 != 0.0 {
                        bends.push(c);
                    }
                }
                cur = Some((line.arcs[i], line.arcs[i], sg));
            }
        }
    }
    if let Some(c) = cur {
        if c.2 != 0.0 {
            bends.push(c);
        }
    }
    let count = (holes_per_km as f32 * density.max(0.0) * lap / 1000.0).round() as usize;
    let half = 0.5 * width_m;
    let mut rng = Rng::novo(rng_seed);
    let mut placed: Vec<f32> = Vec::new();
    let mut out = Vec::new();
    for _ in 0..count {
        for _try in 0..30 {
            let u = rng.proximo();
            let (s, side) = if u < 0.4 && !bends.is_empty() {
                let b = bends[(rng.proximo() * bends.len() as f32) as usize % bends.len()];
                (0.5 * (b.0 + b.1), b.2)
            } else if u < 0.7 && !bends.is_empty() {
                let b = bends[(rng.proximo() * bends.len() as f32) as usize % bends.len()];
                (b.1 + rng.faixa(10.0, 40.0), -b.2)
            } else {
                (rng.faixa(0.0, lap), if rng.proximo() < 0.5 { 1.0 } else { -1.0 })
            };
            if s < START_FREE_M || s > lap - 40.0 || placed.iter().any(|p| (p - s).abs() < SPACING_M) {
                continue;
            }
            let (_, q, nrm) = line.at(s);
            let mut ok = None;
            for k in 0..8 {
                let off = AXIS_CLEAR_M + 1.0 + 0.5 * k as f32;
                if off > half + 3.0 {
                    break;
                }
                let c = (q + nrm * side * off) / CELULA; // block centre, cells
                let anchor = Vec2::new((c.x - 0.5).round(), (c.y - 0.5).round());
                let mut on_road = 0;
                let mut safe = true;
                for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    let centre = (anchor + Vec2::new(dx, dy)) * CELULA;
                    let d = line.axis_dist(centre, s, 3.0 * need_m(width_m));
                    if d < AXIS_CLEAR_M {
                        safe = false;
                    }
                    if d < half {
                        on_road += 1;
                    }
                }
                if safe && on_road >= 1 {
                    ok = Some(anchor);
                    break;
                }
            }
            if let Some(a) = ok {
                placed.push(s);
                out.push(a);
                break;
            }
        }
    }
    out
}
