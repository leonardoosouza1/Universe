//! Gauntlet tracks (owner requests #311 / #312): long, narrow laps made of a DIFFERENT
//! random sequence of curve pieces per seed, placed one right after another.
//!
//! Seed band `[6_000_000_000, 7_000_000_000)` (before this module every seed there went
//! to the curriculum arm of `world::track_waypoints_for_seed`, degree clamped to 4):
//!
//! `seed = 6_000_000_000 + width_m * 10_000_000 + lap_hm * 100_000 + holes_per_km * 10_000 + variant`
//!
//! e.g. `6_125_030_007` = width 12 m, lap 5.0 km (50 hm), 3 holes per km, variant 7.
//! Ranges: width 8..=28 m, lap 20..=80 hm (2..8 km), holes 0..=9 per km, variant
//! 0..=9999. A band seed outside those ranges is an ERROR, never another family.
//! The layout depends on (width, lap, variant) only: the same layout with another
//! hole density differs only in its holes (`holes`).
//!
//! Construction (declared, see `grow`): a turtle grows the lap piece by piece from the
//! start straight inside the 840 m box of the world (`SPAN_MAX_CELLS`). Every new
//! point must keep the clearance rules of `check_geometry` / `strict` against the road
//! already laid; a coarse free-space field (distance to a reserved "home" zone behind
//! the start) rejects pieces that would cut the way home and steers the return once the
//! remaining budget is the distance home. The loop is closed by a Dubins path
//! (arc-line-arc, radius >= `CLOSE_RADII_M[0]`) into a straight approach to the start.
//! A failed attempt backtracks pieces; after `ATTEMPTS` attempts the seed is REJECTED.
//! Accepted tracks pass `check_geometry`, `strict::check` and the world gate
//! (`validar_pista` with the holes), exactly like the other sub-bands.
//!
//! Minimum radius 8 m (centre line): the car turns at most 35 deg of wheel angle below
//! 15 m/s with a 2.65 m wheelbase (`gpu/physics*.wgsl`), a 3.8 m turning circle, so 8 m
//! is drivable at low speed; with mu_peak 1.6 its grip limit is v = sqrt(mu g r) =
//! 11.2 m/s (40 km/h). Radii are drawn up to 160 m (sweepers, 56 m/s = 202 km/h), so
//! the speeds a lap demands differ by a factor of ~5. The turn-rate gate of
//! `check_geometry` (8 deg/m) also allows >= 7.2 m. Folded legs (U, V) must keep a full
//! wall between them (`strict`), so their radius is at least (width + 9) / 2.

use bevy::math::Vec2;

use super::{ChallengeSeed, ChallengeTrack, Kind, PieceSpan, Prim, WALL_M};
use crate::pista_gen::{CELULA, Rng, SPAN_MAX_CELLS};

#[path = "challenge_gauntlet_grow.rs"]
mod grow;

#[path = "challenge_gauntlet_holes.rs"]
pub mod holes;

pub const BAND_BASE: u64 = 6_000_000_000;
pub const BAND_END: u64 = 7_000_000_000;
pub const WIDTH_RANGE_M: (u32, u32) = (8, 28);
pub const LAP_RANGE_HM: (u32, u32) = (20, 80);
pub const MAX_HOLES_PER_KM: u32 = 9;
pub const MAX_VARIANT: u32 = 9_999;
pub const ATTEMPTS: u64 = 60;
/// Accepted lap: target +-10 %.
pub const LAP_TOLERANCE: f32 = 0.10;
pub const MIN_RADIUS_M: f32 = 8.0;
pub const MU_PEAK: f32 = 1.6;
pub const G_MS2: f32 = 9.81;
/// Dubins closing radii, tried in order.
pub const CLOSE_RADII_M: [f32; 4] = [14.0, 20.0, 28.0, 40.0];

/// Every piece type of the family (the closing path is not drawn from the bag).
pub const PIECE_TYPES: [Kind; 10] = [
    Kind::Straight,
    Kind::SChain,
    Kind::U,
    Kind::V,
    Kind::L,
    Kind::Chicane,
    Kind::DecRadius,
    Kind::IncRadius,
    Kind::Sweeper,
    Kind::Kink,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GauntletSeed {
    pub width_m: u32,
    pub lap_hm: u32,
    pub holes_per_km: u32,
    pub variant: u32,
}

impl GauntletSeed {
    pub fn to_seed(&self) -> u64 {
        BAND_BASE
            + self.width_m as u64 * 10_000_000
            + self.lap_hm as u64 * 100_000
            + self.holes_per_km as u64 * 10_000
            + self.variant as u64
    }
    pub fn lap_m(&self) -> u32 {
        self.lap_hm * 100
    }
}

pub fn encode(width_m: u32, lap_hm: u32, holes_per_km: u32, variant: u32) -> Option<u64> {
    let ok = (WIDTH_RANGE_M.0..=WIDTH_RANGE_M.1).contains(&width_m)
        && (LAP_RANGE_HM.0..=LAP_RANGE_HM.1).contains(&lap_hm)
        && holes_per_km <= MAX_HOLES_PER_KM
        && variant <= MAX_VARIANT;
    ok.then(|| {
        GauntletSeed {
            width_m,
            lap_hm,
            holes_per_km,
            variant,
        }
        .to_seed()
    })
}

pub fn in_band(seed: u64) -> bool {
    (BAND_BASE..BAND_END).contains(&seed)
}

/// `None` outside the band; inside it the decoded seed or an explicit error.
pub fn classify(seed: u64) -> Option<Result<GauntletSeed, String>> {
    if !in_band(seed) {
        return None;
    }
    let x = seed - BAND_BASE;
    let g = GauntletSeed {
        width_m: (x / 10_000_000) as u32,
        lap_hm: ((x / 100_000) % 100) as u32,
        holes_per_km: ((x / 10_000) % 10) as u32,
        variant: (x % 10_000) as u32,
    };
    if encode(g.width_m, g.lap_hm, g.holes_per_km, g.variant).is_none() {
        return Some(Err(format!(
            "gauntlet seed {seed} does not decode: width {} m (allowed {}..={}), lap {} hm \
             (allowed {}..={}); format 6_000_000_000 + width*10_000_000 + lap_hm*100_000 + \
             holes_per_km*10_000 + variant",
            g.width_m, WIDTH_RANGE_M.0, WIDTH_RANGE_M.1, g.lap_hm, LAP_RANGE_HM.0, LAP_RANGE_HM.1
        )));
    }
    Some(Ok(g))
}

/// One bend of the centre line (consecutive same-side arcs of one piece).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Bend {
    /// 1-based piece number (as in `ChallengeTrack::pieces`).
    pub piece: usize,
    pub kind: &'static str,
    pub r_min_m: f32,
    /// Signed turn, positive = left.
    pub deg: f32,
    pub length_m: f32,
}

/// What the gauntlet generator knows beyond `ChallengeTrack`.
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub seed: GauntletSeed,
    pub bends: Vec<Bend>,
    /// Longest run of straight road (connectors and STRAIGHT pieces merged), metres.
    pub max_straight_m: f32,
    /// Placement tries spent by the accepted attempt (pieces placed + rejected).
    pub tries: u32,
}

/// Grip-limited speed on a radius (km/h), v = sqrt(mu g r).
pub fn v_grip_kmh(r_m: f32) -> f32 {
    (MU_PEAK * G_MS2 * r_m).sqrt() * 3.6
}

/// Difficulty summary of one gauntlet track.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Difficulty {
    pub seed: u64,
    pub width_m: u32,
    pub lap_m: f32,
    pub pieces: usize,
    pub curves: usize,
    pub curves_per_km: f32,
    pub min_radius_m: f32,
    pub mean_radius_m: f32,
    pub max_straight_m: f32,
    pub holes: usize,
    pub holes_per_km: f32,
    /// Grip-limited speed of every bend in lap order (km/h).
    pub v_curve_kmh: Vec<f32>,
    pub v_min_kmh: f32,
    pub v_mean_kmh: f32,
    /// Piece types in lap order.
    pub sequence: Vec<&'static str>,
}

pub fn difficulty(t: &ChallengeTrack) -> Option<Difficulty> {
    let info = t.gauntlet.as_ref()?;
    let km = t.lap_m / 1000.0;
    let n = info.bends.len().max(1) as f32;
    let radii: Vec<f32> = info.bends.iter().map(|b| b.r_min_m).collect();
    let v: Vec<f32> = radii.iter().map(|r| v_grip_kmh(*r)).collect();
    let holes = holes::holes_cells(t.world_seed, &t.wps_cells, t.seed.width_m as f32).len();
    Some(Difficulty {
        seed: t.world_seed,
        width_m: t.seed.width_m,
        lap_m: t.lap_m,
        pieces: t.pieces.len(),
        curves: info.bends.len(),
        curves_per_km: info.bends.len() as f32 / km,
        min_radius_m: radii.iter().cloned().fold(f32::INFINITY, f32::min),
        mean_radius_m: radii.iter().sum::<f32>() / n,
        max_straight_m: info.max_straight_m,
        holes,
        holes_per_km: holes as f32 / km,
        v_min_kmh: v.iter().cloned().fold(f32::INFINITY, f32::min),
        v_mean_kmh: v.iter().sum::<f32>() / n,
        v_curve_kmh: v,
        sequence: t.pieces.iter().map(|p| p.kind.label()).collect(),
    })
}

/// `need` of `check_geometry`: road plus a wall on each side.
pub fn need_m(width_m: f32) -> f32 {
    width_m + 2.0 * WALL_M
}

/// Smallest radius of a folded piece (U, V) whose legs keep a full wall between them.
pub fn fold_radius_m(width_m: f32) -> f32 {
    (0.5 * need_m(width_m) + 0.5).max(MIN_RADIUS_M)
}

fn coin(rng: &mut Rng) -> f32 {
    if rng.proximo() < 0.5 { 1.0 } else { -1.0 }
}

/// Geometry of one piece. `want_deg` (return phase) asks for a total turn magnitude,
/// clamped to the type's own range; `None` draws it. Lines inside a piece are >= 4 m.
pub(super) fn draw_piece(kind: Kind, hand: f32, want_deg: Option<f32>, width_m: f32, rng: &mut Rng) -> Vec<Prim> {
    let arc = |r: f32, deg: f32| Prim::Arc { r, deg };
    let pick = |rng: &mut Rng, lo: f32, hi: f32| match want_deg {
        Some(w) => w.clamp(lo, hi),
        None => rng.faixa(lo, hi),
    };
    match kind {
        Kind::Straight => {
            let long = rng.proximo() < 0.3;
            vec![Prim::Line(if long { rng.faixa(200.0, 420.0) } else { rng.faixa(40.0, 150.0) })]
        }
        Kind::SChain => {
            let n = 2 + (rng.proximo() * 3.0) as usize; // 2..=4 bends
            let mut v = Vec::new();
            let mut h = hand;
            for k in 0..n {
                if k > 0 && rng.proximo() < 0.5 {
                    v.push(Prim::Line(rng.faixa(4.0, 12.0)));
                }
                v.push(arc(rng.faixa(12.0, 40.0), h * rng.faixa(45.0, 100.0)));
                h = -h;
            }
            v
        }
        Kind::U => vec![arc(rng.faixa(fold_radius_m(width_m), fold_radius_m(width_m) + 15.0), 180.0 * hand)],
        Kind::V => {
            let r = rng.faixa(fold_radius_m(width_m), fold_radius_m(width_m) + 4.0);
            vec![arc(r, hand * pick(rng, 150.0, 170.0))]
        }
        Kind::L => vec![arc(rng.faixa(MIN_RADIUS_M, 25.0), hand * pick(rng, 80.0, 100.0))],
        Kind::Chicane => {
            let r = rng.faixa(10.0, 22.0);
            let (a, b) = (rng.faixa(20.0, 40.0), rng.faixa(20.0, 40.0));
            vec![arc(r, hand * a), arc(r, -hand * (a + b)), arc(r, hand * b)]
        }
        Kind::DecRadius | Kind::IncRadius => {
            let total = pick(rng, 70.0, 180.0);
            let f = rng.faixa(0.45, 0.65);
            let r2 = rng.faixa(MIN_RADIUS_M, 16.0);
            let mut radii = [r2 / (f * f), r2 / f, r2];
            if kind == Kind::IncRadius {
                radii.reverse();
            }
            radii.iter().map(|r| arc(*r, hand * total / 3.0)).collect()
        }
        Kind::Sweeper => vec![arc(rng.faixa(70.0, 160.0), hand * pick(rng, 40.0, 140.0))],
        Kind::Kink => vec![arc(rng.faixa(20.0, 60.0), hand * pick(rng, 10.0, 25.0))],
        // not drawn from the bag (legacy kinds and the closing path)
        _ => vec![Prim::Line(40.0)],
    }
}

/// One fixed shape per gauntlet kind (keeps `challenge_track::prims` total; the
/// generator draws its own geometry per piece).
pub(super) fn representative(kind: Kind, hand: f32) -> Vec<Prim> {
    let arcs = |v: &[(f32, f32)]| v.iter().map(|(r, d)| Prim::Arc { r: *r, deg: d * hand }).collect();
    match kind {
        Kind::Chicane => arcs(&[(15.0, 30.0), (15.0, -60.0), (15.0, 30.0)]),
        Kind::DecRadius => arcs(&[(40.0, 30.0), (22.0, 30.0), (12.0, 30.0)]),
        Kind::IncRadius => arcs(&[(12.0, 30.0), (22.0, 30.0), (40.0, 30.0)]),
        Kind::Sweeper => arcs(&[(100.0, 90.0)]),
        Kind::Kink => arcs(&[(40.0, 15.0)]),
        _ => vec![Prim::Line(40.0)],
    }
}

/// Generates the gauntlet track for `g`, with the world gate `accept`.
pub fn generate_with(
    g: GauntletSeed,
    accept: impl Fn(&ChallengeTrack) -> Result<(), String>,
) -> Result<ChallengeTrack, String> {
    let seed = g.to_seed();
    if encode(g.width_m, g.lap_hm, g.holes_per_km, g.variant).is_none() {
        return Err(format!("gauntlet seed out of range: {g:?}"));
    }
    let (w, target) = (g.width_m as f32, g.lap_m() as f32);
    let mut last = String::new();
    let mut counts = [0u32; 4]; // grow, geometry, strict, world
    for attempt in 0..ATTEMPTS {
        let mut rng = Rng::novo(
            (g.variant as u64 + 1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((g.width_m as u64) << 40)
                .wrapping_add((g.lap_hm as u64) << 48)
                .wrapping_add(attempt.wrapping_mul(0xD1B5_4A32_D192_ED03))
                ^ 0x6A_0A86_5EED,
        );
        let grown = match grow::grow(w, target, &mut rng) {
            Ok(x) => x,
            Err(e) => {
                counts[0] += 1;
                last = e;
                continue;
            }
        };
        let geo = super::measure_geometry(&grown.pts, w);
        if let Err(e) = super::check_geometry(&geo, w) {
            counts[1] += 1;
            last = format!("geometry: {e}");
            continue;
        }
        if let Err(e) = super::strict::check(&grown.pts, w) {
            counts[2] += 1;
            last = format!("strict: {e}");
            continue;
        }
        let track = to_track(g, attempt, grown, geo);
        if let Err(e) = accept(&track) {
            counts[3] += 1;
            last = format!("world gate: {e}");
            continue;
        }
        return Ok(track);
    }
    Err(format!(
        "gauntlet seed {seed}: no valid track in {ATTEMPTS} attempts (grow {}, geometry {}, \
         strict {}, world gate {}; last: {last})",
        counts[0], counts[1], counts[2], counts[3]
    ))
}

/// Metres -> centred cells, as `close_and_gate` does.
fn to_track(g: GauntletSeed, attempt: u64, grown: grow::Grown, geo: super::Geometry) -> ChallengeTrack {
    let (mut mn, mut mx) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in &grown.pts {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let centre = (mn + mx) * 0.5;
    let wps_cells = grown
        .pts
        .iter()
        .map(|p| Vec2::splat(super::GRID_CENTER_CELLS) + (*p - centre) / CELULA)
        .collect();
    debug_assert!(geo.span_cells <= SPAN_MAX_CELLS);
    ChallengeTrack {
        seed: ChallengeSeed {
            width_m: g.width_m,
            lap_m: g.lap_m(),
            variant: g.variant,
        },
        world_seed: g.to_seed(),
        drill: None,
        gauntlet: Some(Info {
            seed: g,
            bends: grown.bends,
            max_straight_m: grown.max_straight_m,
            tries: grown.tries,
        }),
        attempt,
        wps_cells,
        pieces: grown.spans,
        lap_m: geo.lap_m,
        r_min_m: geo.r_min_m,
        min_clearance_m: geo.min_clearance_m,
    }
}

/// Piece spans as plain data (used by the tests and the gallery).
pub fn sequence(t: &ChallengeTrack) -> Vec<Kind> {
    t.pieces.iter().map(|p: &PieceSpan| p.kind).collect()
}

#[cfg(test)]
#[path = "challenge_gauntlet_tests.rs"]
mod tests;
