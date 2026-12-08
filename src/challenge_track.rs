//! Challenge tracks (owner request #290): a short closed circuit built from a FIXED SET of
//! named pieces (long curve, short curve, S, U, L, V, short straights). The piece set is
//! "the same track"; the seed only permutes piece order and left/right handedness.
//!
//! Construction (declared, not hidden):
//! 1. Turtle walk: START straight, then `connector + piece` for every piece, then a closing
//!    connector. Heading closes because handedness is drawn only among the sign patterns
//!    whose net turn is exactly +360 deg (then the whole track may be mirrored to -360).
//! 2. Position closes exactly by lengthening two connectors (2x2 linear solve with
//!    non-negative extras, the pair with the smallest extra wins).
//! 3. The common connector length is iterated so the lap hits the requested length
//!    (accepted within +-10%).
//! 4. Geometric check: radius floor 6 m, turn rate <= 8 deg/m (`world::validate_track`
//!    rule), self-clearance (no crossing and no two non-local parts of the road closer than
//!    width + both walls), grid fit. A failed candidate is resampled with the next attempt
//!    sub-seed; after `ATTEMPTS` the seed is REJECTED (`Err`), never returned unvalidated.
//!
//! Seed band used by `world::track_waypoints_for_seed`:
//! `seed = 5_000_000_000 + width_m * 10_000_000 + lap_m * 1_000 + variant`,
//! e.g. `5_280_800_003` = width 28 m, lap ~800 m, variant 3. Before this module every
//! seed >= 1_000_000 went to the curriculum branch (degree clamped to 4). Every seed in
//! [5e9, 6e9) now belongs to this band: one that does not decode is an ERROR
//! (`classify`), never a curriculum track.
//!
//! Two sub-bands, by `variant`:
//! - `0..=499` LEGACY: the first attempt that passes the gates at the seed's own width.
//!   Frozen: seeds 5280800001..12 are bit-identical to the first release of this module.
//!   The same variant can therefore be a DIFFERENT layout at another width.
//! - `500..=999` FAMILY: layout `k = variant - 500`. An attempt is accepted only if it
//!   passes every gate (geometry, the strict self-clearance of `strict`, and the world
//!   gate) at EVERY width of `FAMILY_WIDTHS_M`, so layout k has the same piece order and
//!   sides at 28, 24, 20 and 16 m for a given lap target ("same track, narrower"). The
//!   width of a family seed must be one of `FAMILY_WIDTHS_M`.
//!
//! A third sub-band, DRILL (#292), takes [5_900_000_000, 6_000_000_000) — values that
//! were all "does not decode" errors before — with its own format: one curve type per
//! track, see `drill`. `generate_for_seed` dispatches any band seed; `classify` keeps
//! returning `Err` for drill seeds, so `decode` never mistakes one for a challenge seed.
//! The GAUNTLET band [6e9, 7e9) (#311/#312, see `gauntlet`) is dispatched the same way.

use bevy::math::Vec2;

use crate::pista_gen::{CELULA, Rng, SPAN_MAX_CELLS};

#[path = "challenge_track_strict.rs"]
pub mod strict;

#[path = "challenge_drill.rs"]
pub mod drill;

#[path = "challenge_track_pieces.rs"]
pub mod pieces;

/// Gauntlet band (#311/#312): [6e9, 7e9), long narrow laps of random piece sequences.
#[path = "challenge_gauntlet.rs"]
pub mod gauntlet;

pub const BAND_BASE: u64 = 5_000_000_000;
const BAND_SPAN: u64 = 1_000_000_000;
pub const WIDTH_RANGE_M: (u32, u32) = (8, 40);
/// Encoding range only. The lap a piece set can actually close is `min_lap_m(width)`
/// (about 600 m at width 28); a target below `min_lap_m / 1.1` is rejected up front.
pub const LAP_RANGE_M: (u32, u32) = (400, 2000);
/// First variant of the FAMILY sub-band (see the module header).
pub const FAMILY_VARIANT_BASE: u32 = 500;
/// Widths at which a family layout must pass every gate.
pub const FAMILY_WIDTHS_M: [u32; 4] = [28, 24, 20, 16];
/// `world::GRID_CELLS / 2`; duplicated because `world` depends on this module.
const GRID_CENTER_CELLS: f32 = 160.0;
/// Wall band beyond each road edge (`world.rs`, `new_internal`).
const WALL_M: f32 = 4.5;
pub const MIN_RADIUS_M: f32 = 6.0;
const MAX_TURN_DEG_PER_M: f32 = 8.0;
const ARC_STEP_M: f32 = 3.0;
const LINE_STEP_M: f32 = 20.0;
const START_M: f32 = 60.0;
const MIN_CONNECTOR_M: f32 = 6.0;
pub const ATTEMPTS: u64 = 400;
const LAP_TOLERANCE: f32 = 0.10;

/// Decoded challenge seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChallengeSeed {
    pub width_m: u32,
    pub lap_m: u32,
    pub variant: u32,
}

pub fn encode(width_m: u32, lap_m: u32, variant: u32) -> Option<u64> {
    let ok = (WIDTH_RANGE_M.0..=WIDTH_RANGE_M.1).contains(&width_m)
        && (LAP_RANGE_M.0..=LAP_RANGE_M.1).contains(&lap_m)
        && variant < 1000;
    ok.then(|| BAND_BASE + width_m as u64 * 10_000_000 + lap_m as u64 * 1000 + variant as u64)
}

impl ChallengeSeed {
    /// `Some(k)` for a FAMILY seed (variant 500..999 -> layout k = variant - 500).
    pub fn family_layout(&self) -> Option<u32> {
        (self.variant >= FAMILY_VARIANT_BASE).then(|| self.variant - FAMILY_VARIANT_BASE)
    }
    pub fn to_seed(&self) -> u64 {
        BAND_BASE + self.width_m as u64 * 10_000_000 + self.lap_m as u64 * 1000 + self.variant as u64
    }
}

/// `true` for every seed in [5e9, 6e9) (challenge band) and in the gauntlet band
/// [6e9, 7e9): all of them are built here, never by another track family.
pub fn in_band(seed: u64) -> bool {
    (BAND_BASE..BAND_BASE + BAND_SPAN).contains(&seed) || gauntlet::in_band(seed)
}

/// `None` outside the band; inside it, the decoded seed or an explicit error (a band
/// seed must never fall through to another track family).
pub fn classify(seed: u64) -> Option<Result<ChallengeSeed, String>> {
    if !in_band(seed) {
        return None;
    }
    // Gauntlet band: its own format; see `gauntlet` and `generate_for_seed`.
    if let Some(g) = gauntlet::classify(seed) {
        return Some(Err(match g {
            Ok(_) => format!("seed {seed} is a gauntlet seed; it is built by `gauntlet`, not as a challenge seed"),
            Err(e) => e,
        }));
    }
    // Drill sub-band (#292): its own format; see `drill` and `generate_for_seed`.
    if let Some(d) = drill::classify(seed) {
        return Some(Err(match d {
            Ok(_) => format!("seed {seed} is a drill seed; it is built by `drill`, not as a challenge seed"),
            Err(e) => e,
        }));
    }
    let x = seed - BAND_BASE;
    let c = ChallengeSeed {
        width_m: (x / 10_000_000) as u32,
        lap_m: ((x / 1000) % 10_000) as u32,
        variant: (x % 1000) as u32,
    };
    if encode(c.width_m, c.lap_m, c.variant).is_none() {
        return Some(Err(format!(
            "challenge seed {seed} does not decode: width {} m (allowed {}..={}), lap {} m \
             (allowed {}..={}); format 5_000_000_000 + width*10_000_000 + lap*1_000 + variant",
            c.width_m, WIDTH_RANGE_M.0, WIDTH_RANGE_M.1, c.lap_m, LAP_RANGE_M.0, LAP_RANGE_M.1
        )));
    }
    if c.family_layout().is_some() && !FAMILY_WIDTHS_M.contains(&c.width_m) {
        return Some(Err(format!(
            "challenge seed {seed}: family variant {} needs a width in {FAMILY_WIDTHS_M:?}, got {} m",
            c.variant, c.width_m
        )));
    }
    Some(Ok(c))
}

pub fn decode(seed: u64) -> Option<ChallengeSeed> {
    classify(seed)?.ok()
}

/// Width (m) a band seed was validated for, drill or not; `None` outside the band or
/// for a seed that does not decode.
pub fn band_width_m(seed: u64) -> Option<u32> {
    if let Some(g) = gauntlet::classify(seed) {
        return g.ok().map(|g| g.width_m);
    }
    match drill::classify(seed) {
        Some(Ok(d)) => Some(d.width_m),
        Some(Err(_)) => None,
        None => decode(seed).map(|c| c.width_m),
    }
}

/// Any band seed (legacy, family or drill) through its generator, with the world gate
/// `accept`. `Err` for a seed outside the band or one that does not decode.
pub fn generate_for_seed(
    seed: u64,
    accept: impl Fn(&ChallengeTrack) -> Result<(), String>,
) -> Result<ChallengeTrack, String> {
    if let Some(g) = gauntlet::classify(seed) {
        return gauntlet::generate_with(g?, accept);
    }
    if let Some(d) = drill::classify(seed) {
        return drill::generate_with(d?, accept);
    }
    match classify(seed) {
        None => Err(format!("seed {seed} is outside the challenge band")),
        Some(Err(e)) => Err(e),
        Some(Ok(c)) => generate_with(c.width_m, c.lap_m, c.variant, accept),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Long,
    Short,
    S,
    U,
    L,
    V,
    Straight,
    /// Drill only (#292): `drill::S_CHAIN_LEN` S pieces back to back, no connector.
    SChain,
    /// Drill only (#292): an S whose first bend is tight (SHORT radius) and second long
    /// (LONG radius).
    SGrow,
    /// Drill only (#292): the gentle closing arc (`drill::FILLER_RADIUS_M`, 90 deg).
    Filler,
    /// Gauntlet only: left-right-left (net zero) tight arcs.
    Chicane,
    /// Gauntlet only: one bend in three arcs of shrinking radius.
    DecRadius,
    /// Gauntlet only: one bend in three arcs of growing radius.
    IncRadius,
    /// Gauntlet only: long fast curve (radius 70-160 m).
    Sweeper,
    /// Gauntlet only: small direction change (10-25 deg).
    Kink,
    /// Gauntlet only: the Dubins closing path (arc-line-arc).
    Close,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Long => "LONG",
            Kind::Short => "SHORT",
            Kind::S => "S",
            Kind::U => "U",
            Kind::L => "L",
            Kind::V => "V",
            Kind::Straight => "STRAIGHT",
            Kind::SChain => "S-CHAIN",
            Kind::SGrow => "S-GROW",
            Kind::Filler => "FILLER",
            Kind::Chicane => "CHICANE",
            Kind::DecRadius => "DEC-RADIUS",
            Kind::IncRadius => "INC-RADIUS",
            Kind::Sweeper => "SWEEPER",
            Kind::Kink => "KINK",
            Kind::Close => "CLOSE",
        }
    }
    /// Net turn magnitude in degrees (S and straights turn net zero).
    fn net_turn_deg(self) -> f32 {
        match self {
            Kind::Long | Kind::L | Kind::Filler => 90.0,
            Kind::Short => 60.0,
            Kind::U => 180.0,
            Kind::V => 120.0,
            Kind::S | Kind::Straight | Kind::SChain | Kind::SGrow => 0.0,
            // gauntlet kinds: representative values (their geometry is drawn per piece)
            Kind::DecRadius | Kind::IncRadius | Kind::Sweeper => 90.0,
            Kind::Kink => 15.0,
            Kind::Chicane | Kind::Close => 0.0,
        }
    }
}

/// The fixed piece set: identical for every seed.
pub const PIECE_SET: [Kind; 12] = [
    Kind::Long,
    Kind::Long,
    Kind::Short,
    Kind::Short,
    Kind::S,
    Kind::S,
    Kind::U,
    Kind::L,
    Kind::L,
    Kind::V,
    Kind::Straight,
    Kind::Straight,
];

#[derive(Debug, Clone, Copy)]
enum Prim {
    Line(f32),
    /// Signed degrees: positive turns left (counter-clockwise).
    Arc {
        r: f32,
        deg: f32,
    },
}

/// Hairpin radius: its two legs must keep a wall between them at this width.
pub fn u_radius_m(width_m: f32) -> f32 {
    (0.5 * (width_m + 2.0 * WALL_M) + 1.0).max(12.0)
}

/// Shortest lap the piece set can close at this width: the start straight, every piece
/// and every connector at its floor (`MIN_CONNECTOR_M`). Closure only ever ADDS length,
/// so no track of this width is shorter (about 602 m at width 28, 583 m at 16).
pub fn min_lap_m(width_m: f32) -> f32 {
    let pieces: f32 = PIECE_SET
        .iter()
        .flat_map(|k| prims(*k, 1.0, width_m))
        .map(|p| match p {
            Prim::Line(l) => l,
            Prim::Arc { r, deg } => r * deg.to_radians().abs(),
        })
        .sum();
    START_M + pieces + (PIECE_SET.len() + 1) as f32 * MIN_CONNECTOR_M
}

/// Smallest lap TARGET that can be accepted at all (`LAP_TOLERANCE` above it).
pub fn min_lap_target_m(width_m: f32) -> u32 {
    (min_lap_m(width_m) / (1.0 + LAP_TOLERANCE)).ceil() as u32
}

/// Geometry of one piece. `hand` is +1 (left first) or -1 (right first).
fn prims(kind: Kind, hand: f32, width_m: f32) -> Vec<Prim> {
    match kind {
        Kind::Long => vec![Prim::Arc {
            r: 45.0,
            deg: 90.0 * hand,
        }],
        Kind::Short => vec![Prim::Arc {
            r: 14.0,
            deg: 60.0 * hand,
        }],
        Kind::L => vec![Prim::Arc {
            r: 10.0,
            deg: 90.0 * hand,
        }],
        Kind::U => vec![Prim::Arc {
            r: u_radius_m(width_m),
            deg: 180.0 * hand,
        }],
        Kind::V => vec![Prim::Arc {
            r: 8.0,
            deg: 120.0 * hand,
        }],
        Kind::S => vec![
            Prim::Arc {
                r: 20.0,
                deg: 60.0 * hand,
            },
            Prim::Line(10.0),
            Prim::Arc {
                r: 20.0,
                deg: -60.0 * hand,
            },
        ],
        Kind::Straight => vec![Prim::Line(40.0)],
        Kind::SChain => (0..drill::S_CHAIN_LEN)
            .flat_map(|_| prims(Kind::S, hand, width_m))
            .collect(),
        Kind::SGrow => vec![
            Prim::Arc {
                r: 14.0,
                deg: 60.0 * hand,
            },
            Prim::Line(10.0),
            Prim::Arc {
                r: 45.0,
                deg: -60.0 * hand,
            },
        ],
        Kind::Filler => vec![Prim::Arc {
            r: drill::FILLER_RADIUS_M,
            deg: 90.0 * hand,
        }],
        // drawn per piece by `gauntlet::draw_piece`; one representative shape here
        Kind::Chicane | Kind::DecRadius | Kind::IncRadius | Kind::Sweeper | Kind::Kink | Kind::Close => {
            gauntlet::representative(kind, hand)
        }
    }
}

/// Centre-line length of one piece (metres).
pub fn piece_length_m(kind: Kind, width_m: f32) -> f32 {
    prims(kind, 1.0, width_m)
        .into_iter()
        .map(|p| match p {
            Prim::Line(l) => l,
            Prim::Arc { r, deg } => r * deg.to_radians().abs(),
        })
        .sum()
}

/// Where one placed piece lies in the waypoint list (metres, before recentring).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PieceSpan {
    pub kind: Kind,
    pub hand: f32,
    pub first_wp: usize,
    pub last_wp: usize,
    pub length_m: f32,
}

/// One accepted track.
#[derive(Debug, Clone)]
pub struct ChallengeTrack {
    /// Width / lap target / variant of the request. For a drill seed this only carries
    /// those three numbers; `world_seed` and `drill` say what it really is.
    pub seed: ChallengeSeed,
    /// The seed the world is built from (holes, start): `seed.to_seed()` for the legacy
    /// and family sub-bands, the drill seed itself for the drill sub-band.
    pub world_seed: u64,
    /// `Some` for a drill seed (#292).
    pub drill: Option<drill::DrillSeed>,
    /// `Some` for a gauntlet seed (#311/#312).
    pub gauntlet: Option<gauntlet::Info>,
    pub attempt: u64,
    /// Waypoints in CELLS, closed (last == first), centred on the grid.
    pub wps_cells: Vec<Vec2>,
    pub pieces: Vec<PieceSpan>,
    pub lap_m: f32,
    pub r_min_m: f32,
    pub min_clearance_m: f32,
}

/// Sign patterns (+1/-1 per turning piece of `PIECE_SET`) whose net turn is +360 deg.
fn handedness_patterns() -> Vec<Vec<f32>> {
    let turning: Vec<usize> = (0..PIECE_SET.len())
        .filter(|&i| PIECE_SET[i].net_turn_deg() > 0.0)
        .collect();
    let mut out = Vec::new();
    for mask in 0u32..(1 << turning.len()) {
        let mut signs = vec![1.0f32; PIECE_SET.len()];
        let mut net = 0.0f32;
        for (b, &i) in turning.iter().enumerate() {
            if mask & (1 << b) != 0 {
                signs[i] = -1.0;
            }
            net += signs[i] * PIECE_SET[i].net_turn_deg();
        }
        if (net - 360.0).abs() < 1e-3 {
            out.push(signs);
        }
    }
    out
}

struct Walk {
    pts: Vec<Vec2>,
    spans: Vec<PieceSpan>,
    connector_dirs: Vec<Vec2>,
}

/// Turtle walk in metres: START, then (connector, piece) per piece, then the closing
/// connector. `connectors.len() == order.len() + 1`.
/// `set[order[k]]` is the k-th piece and `hands[order[k]]` its side (`PIECE_SET` for the
/// legacy and family sub-bands, a drill set for the drill sub-band).
fn walk(set: &[Kind], order: &[usize], hands: &[f32], connectors: &[f32], width_m: f32) -> Walk {
    let mut pos = Vec2::ZERO;
    let mut heading = 0.0f32;
    let mut pts = vec![pos];
    let mut spans = Vec::new();
    let mut connector_dirs = Vec::new();
    let line = |pos: &mut Vec2, heading: f32, len: f32, pts: &mut Vec<Vec2>| {
        let dir = Vec2::new(heading.cos(), heading.sin());
        let n = (len / LINE_STEP_M).ceil().max(1.0) as usize;
        let start = *pos;
        for k in 1..=n {
            pts.push(start + dir * (len * k as f32 / n as f32));
        }
        *pos = start + dir * len;
    };
    let arc = |pos: &mut Vec2, heading: &mut f32, r: f32, deg: f32, pts: &mut Vec<Vec2>| {
        let a = deg.to_radians();
        let s = a.signum();
        let h0 = *heading;
        let centre = *pos + Vec2::new(-h0.sin(), h0.cos()) * (s * r);
        let n = (r * a.abs() / ARC_STEP_M).ceil().max(1.0) as usize;
        for k in 1..=n {
            let th = h0 + a * k as f32 / n as f32;
            pts.push(centre + Vec2::new(th.sin(), -th.cos()) * (s * r));
        }
        *heading = h0 + a;
        *pos = *pts.last().unwrap();
    };
    line(&mut pos, heading, START_M, &mut pts);
    for (k, &pi) in order.iter().enumerate() {
        connector_dirs.push(Vec2::new(heading.cos(), heading.sin()));
        line(&mut pos, heading, connectors[k], &mut pts);
        let first = pts.len() - 1;
        let mut len = 0.0;
        for p in prims(set[pi], hands[pi], width_m) {
            match p {
                Prim::Line(l) => {
                    line(&mut pos, heading, l, &mut pts);
                    len += l;
                }
                Prim::Arc { r, deg } => {
                    arc(&mut pos, &mut heading, r, deg, &mut pts);
                    len += r * deg.to_radians().abs();
                }
            }
        }
        spans.push(PieceSpan {
            kind: set[pi],
            hand: hands[pi],
            first_wp: first,
            last_wp: pts.len() - 1,
            length_m: len,
        });
    }
    connector_dirs.push(Vec2::new(heading.cos(), heading.sin()));
    line(&mut pos, heading, connectors[order.len()], &mut pts);
    Walk {
        pts,
        spans,
        connector_dirs,
    }
}

fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Non-negative extras on two connectors that move the end point by `t`.
fn solve_closure(t: Vec2, dirs: &[Vec2]) -> Option<Vec<f32>> {
    let mut extra = vec![0.0f32; dirs.len()];
    if t.length() < 1e-4 {
        return Some(extra);
    }
    let mut best: Option<(f32, usize, f32, usize, f32)> = None;
    for i in 0..dirs.len() {
        for j in i + 1..dirs.len() {
            let det = cross(dirs[i], dirs[j]);
            if det.abs() < 1e-4 {
                continue;
            }
            let ei = cross(t, dirs[j]) / det;
            let ej = cross(dirs[i], t) / det;
            if ei >= 0.0 && ej >= 0.0 && best.map_or(true, |b| ei + ej < b.0) {
                best = Some((ei + ej, i, ei, j, ej));
            }
        }
    }
    let (_, i, ei, j, ej) = best?;
    extra[i] = ei;
    extra[j] = ej;
    Some(extra)
}

fn dist_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 < 1e-12 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Measured geometry of a closed metre polyline.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub lap_m: f32,
    pub r_min_m: f32,
    pub max_turn_deg_per_m: f32,
    pub min_clearance_m: f32,
    pub span_cells: f32,
}

/// Radius, turn rate, self-clearance and span of a closed polyline in METRES.
pub fn measure_geometry(pts: &[Vec2], width_m: f32) -> Geometry {
    let n = pts.len();
    let mut arcs = vec![0.0f32; n];
    for i in 1..n {
        arcs[i] = arcs[i - 1] + pts[i].distance(pts[i - 1]);
    }
    let lap = arcs[n - 1];
    let (mut r_min, mut rate_max) = (f32::INFINITY, 0.0f32);
    for i in 0..n - 1 {
        // wrap at the seam so the closing vertex is measured too
        let prev = if i == 0 { pts[n - 2] } else { pts[i - 1] };
        let (a, b) = (pts[i] - prev, pts[i + 1] - pts[i]);
        let ang = a
            .normalize_or_zero()
            .dot(b.normalize_or_zero())
            .clamp(-1.0, 1.0)
            .acos();
        if ang < 1e-4 {
            continue;
        }
        // same radius formula as `pista_gen::medir` (shorter segment / angle)
        r_min = r_min.min(a.length().min(b.length()) / ang);
        let avg = 0.5 * (a.length() + b.length());
        if avg > 0.5 {
            rate_max = rate_max.max(ang.to_degrees() / avg);
        }
    }
    // clearance between parts of the road that are far apart ALONG the lap
    let local_arc = 2.0 * (width_m + 2.0 * WALL_M);
    let mut clearance = f32::INFINITY;
    for i in 0..n - 1 {
        for j in 0..n - 1 {
            let seg = pts[j].distance(pts[j + 1]);
            let mid = arcs[j] + 0.5 * seg;
            let d = (arcs[i] - mid).abs();
            let along = d.min(lap - d) - 0.5 * seg;
            if along <= local_arc {
                continue;
            }
            clearance = clearance.min(dist_to_segment(pts[i], pts[j], pts[j + 1]));
        }
    }
    let (mut mn, mut mx) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in pts {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let span = (mx - mn) / CELULA;
    Geometry {
        lap_m: lap,
        r_min_m: if r_min.is_finite() { r_min } else { 0.0 },
        max_turn_deg_per_m: rate_max,
        min_clearance_m: clearance,
        span_cells: span.x.max(span.y),
    }
}

/// The geometric gate. `Err` carries the first failed rule.
pub fn check_geometry(g: &Geometry, width_m: f32) -> Result<(), String> {
    if g.r_min_m < MIN_RADIUS_M {
        return Err(format!("radius {:.1} m < {MIN_RADIUS_M} m", g.r_min_m));
    }
    if g.max_turn_deg_per_m > MAX_TURN_DEG_PER_M {
        return Err(format!("turn rate {:.2} deg/m", g.max_turn_deg_per_m));
    }
    let need = width_m + 2.0 * WALL_M;
    if g.min_clearance_m < need {
        return Err(format!(
            "clearance {:.1} m < {need:.1} m",
            g.min_clearance_m
        ));
    }
    if g.span_cells > SPAN_MAX_CELLS {
        return Err(format!("span {:.0} cells > {SPAN_MAX_CELLS}", g.span_cells));
    }
    Ok(())
}

/// Rejection counters, for the explicit error message.
#[derive(Debug, Default, Clone, Copy)]
pub struct Rejections {
    pub closure: u32,
    pub length: u32,
    pub geometry: u32,
    pub world: u32,
}

/// Generates the challenge track for (width, lap, variant), or rejects it explicitly.
pub fn generate(width_m: u32, lap_m: u32, variant: u32) -> Result<ChallengeTrack, String> {
    generate_with(width_m, lap_m, variant, |_| Ok(()))
}

/// Why one attempt failed (counted into `Rejections`).
enum AttemptReject {
    Closure,
    Length,
    Geometry(String),
}

/// One attempt at one width: draws order and handedness from (`rng_variant`, `attempt`)
/// only, closes the lap, applies the geometric gate (plus the strict self-clearance
/// rules when `strict`), and converts to centred cells. Body of the original loop,
/// unchanged in order and arithmetic so LEGACY seeds stay bit-identical.
fn build_attempt(
    seed: ChallengeSeed,
    rng_variant: u32,
    attempt: u64,
    patterns: &[Vec<f32>],
    strict_gate: bool,
) -> Result<ChallengeTrack, AttemptReject> {
    let n = PIECE_SET.len();
    // order and handedness depend only on (variant, attempt), never on width/lap
    let mut rng = Rng::novo(
        (rng_variant as u64 + 1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(attempt.wrapping_mul(0xD1B5_4A32_D192_ED03))
            ^ 0x00C4_A11E_9DE5,
    );
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.proximo() * (i + 1) as f32) as usize % (i + 1);
        order.swap(i, j);
    }
    let pat = &patterns[(rng.proximo() * patterns.len() as f32) as usize % patterns.len()];
    let mirror = if rng.proximo() < 0.5 { 1.0 } else { -1.0 };
    let hands: Vec<f32> = (0..n)
        .map(|i| match PIECE_SET[i] {
            Kind::S => {
                if rng.proximo() < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            _ => pat[i] * mirror,
        })
        .collect();
    close_and_gate(seed, attempt, &PIECE_SET, &order, &hands, &[], strict_gate)
}

/// Second half of an attempt, shared by every sub-band: closes the lap for this piece
/// order and sides, applies the gates and converts to centred cells. Arithmetic and
/// order of operations are the original ones (LEGACY seeds stay bit-identical).
///
/// `conn_add[k]` (drill only, #292 review H2) is a fixed length added on top of the
/// common connector `c0` for connector k (connector k precedes `order[k]`, connector
/// `n` closes the lap): the separation straight after a drilled piece. Empty = none,
/// and then every connector is exactly `c0` as before (legacy / family / MIX).
fn close_and_gate(
    seed: ChallengeSeed,
    attempt: u64,
    set: &[Kind],
    order: &[usize],
    hands: &[f32],
    conn_add: &[f32],
    strict_gate: bool,
) -> Result<ChallengeTrack, AttemptReject> {
    let (w, target) = (seed.width_m as f32, seed.lap_m as f32);
    let n = order.len();
    assert!(conn_add.is_empty() || conn_add.len() == n + 1, "one addition per connector");
    // connector length iterated toward the lap target, closure re-solved each time
    let mut c0 = 20.0f32;
    let mut done: Option<(Walk, f32)> = None;
    for _ in 0..12 {
        let base: Vec<f32> = if conn_add.is_empty() {
            vec![c0; n + 1]
        } else {
            conn_add.iter().map(|a| c0 + a).collect()
        };
        let probe = walk(set, order, hands, &base, w);
        let end = *probe.pts.last().unwrap();
        let Some(extra) = solve_closure(-end, &probe.connector_dirs) else {
            done = None;
            break;
        };
        let conns: Vec<f32> = base.iter().zip(&extra).map(|(b, e)| b + e).collect();
        let wk = walk(set, order, hands, &conns, w);
        let lap: f32 = wk.pts.windows(2).map(|p| p[0].distance(p[1])).sum();
        // (drill: the separation straights are inside `lap`, so the common part `c0`
        // alone absorbs the difference; same formula as legacy)
        let next = (c0 + (target - lap) / (n + 1) as f32).max(MIN_CONNECTOR_M);
        done = Some((wk, lap));
        if (next - c0).abs() < 0.05 {
            break;
        }
        c0 = next;
    }
    let Some((mut wk, lap)) = done else {
        return Err(AttemptReject::Closure);
    };
    if (lap - target).abs() > LAP_TOLERANCE * target {
        return Err(AttemptReject::Length);
    }
    let first = wk.pts[0];
    if wk.pts.last().unwrap().distance(first) > 0.05 {
        return Err(AttemptReject::Closure);
    }
    *wk.pts.last_mut().unwrap() = first;
    let g = measure_geometry(&wk.pts, w);
    check_geometry(&g, w).map_err(AttemptReject::Geometry)?;
    if strict_gate {
        strict::check(&wk.pts, w).map_err(AttemptReject::Geometry)?;
    }
    // metres -> cells, centred on the grid
    let (mut mn, mut mx) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in &wk.pts {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let centre = (mn + mx) * 0.5;
    let wps_cells = wk
        .pts
        .iter()
        .map(|p| Vec2::splat(GRID_CENTER_CELLS) + (*p - centre) / CELULA)
        .collect();
    Ok(ChallengeTrack {
        seed,
        world_seed: seed.to_seed(),
        drill: None,
        gauntlet: None,
        attempt,
        wps_cells,
        pieces: wk.spans,
        lap_m: g.lap_m,
        r_min_m: g.r_min_m,
        min_clearance_m: g.min_clearance_m,
    })
}

impl Rejections {
    fn count(&mut self, r: AttemptReject, last: &mut String) {
        match r {
            AttemptReject::Closure => self.closure += 1,
            AttemptReject::Length => self.length += 1,
            AttemptReject::Geometry(e) => {
                self.geometry += 1;
                *last = e;
            }
        }
    }
}

/// Like `generate`, plus an extra gate `accept` (the world build: holes + `validar_pista`,
/// see `world::challenge_track_for_seed`); a candidate it refuses is resampled too.
/// `accept` receives each candidate with its own `seed` (for a family seed: one call per
/// width of `FAMILY_WIDTHS_M`, each carrying that width's seed).
pub fn generate_with(
    width_m: u32,
    lap_m: u32,
    variant: u32,
    accept: impl Fn(&ChallengeTrack) -> Result<(), String>,
) -> Result<ChallengeTrack, String> {
    let seed = ChallengeSeed {
        width_m,
        lap_m,
        variant,
    };
    match classify(seed.to_seed()) {
        Some(Ok(_)) => {}
        Some(Err(e)) => return Err(e),
        None => return Err(format!("out of range: {seed:?}")),
    }
    if encode(width_m, lap_m, variant).is_none() {
        return Err(format!("out of range: {seed:?}"));
    }
    let widths: Vec<u32> = match seed.family_layout() {
        Some(_) => FAMILY_WIDTHS_M.to_vec(),
        None => vec![width_m],
    };
    // the shortest closable lap: every connector at its floor (closure only adds)
    let need = widths
        .iter()
        .map(|w| min_lap_target_m(*w as f32))
        .max()
        .unwrap_or(0);
    if lap_m < need {
        return Err(format!(
            "{seed:?}: lap target {lap_m} m is below the minimum buildable target {need} m \
             (pieces + start + connectors = {:.0} m at width {width_m}, tolerance {:.0}%)",
            min_lap_m(width_m as f32),
            LAP_TOLERANCE * 100.0
        ));
    }
    let patterns = handedness_patterns();
    let mut rej = Rejections::default();
    let mut last_error = String::new();
    'attempts: for attempt in 0..ATTEMPTS {
        let Some(layout) = seed.family_layout() else {
            // LEGACY: own width only, original gates.
            let track = match build_attempt(seed, variant, attempt, &patterns, false) {
                Ok(t) => t,
                Err(r) => {
                    rej.count(r, &mut last_error);
                    continue;
                }
            };
            if let Err(e) = accept(&track) {
                rej.world += 1;
                last_error = e;
                continue;
            }
            return Ok(track);
        };
        // FAMILY: the same (layout, attempt) must pass at every width of the set.
        let mut tracks = Vec::with_capacity(widths.len());
        for &w in &widths {
            let s = ChallengeSeed { width_m: w, ..seed };
            match build_attempt(s, layout, attempt, &patterns, true) {
                Ok(t) => tracks.push(t),
                Err(r) => {
                    rej.count(r, &mut last_error);
                    continue 'attempts;
                }
            }
        }
        for t in &tracks {
            if let Err(e) = accept(t) {
                rej.world += 1;
                last_error = format!("width {}: {e}", t.seed.width_m);
                continue 'attempts;
            }
        }
        return Ok(tracks
            .into_iter()
            .find(|t| t.seed.width_m == width_m)
            .expect("own width is in the family set"));
    }
    Err(format!(
        "{seed:?}: no valid track in {ATTEMPTS} attempts (closure {}, length {}, geometry {}, world gate {}; last: {})",
        rej.closure, rej.length, rej.geometry, rej.world, last_error
    ))
}

#[cfg(test)]
#[path = "challenge_track_tests.rs"]
mod tests;
