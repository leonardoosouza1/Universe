//! Drill tracks (owner request #292): closed circuits made of ONE curve type, so the
//! training a brain needs per curve type, and what it forgets, can be measured.
//!
//! v3 (review-v2 M-A / M-B) — every copy ISOLATED on both sides, and no foreign ring
//! for the turning pieces:
//!
//! - TURNING pieces LONG, L, SHORT, V: the lap's +360 deg is carried by the drilled
//!   piece itself. `ring_corners` = 360 / turn copies, all to one side, are the corners
//!   of a polygon (LONG and L: square, V: triangle, SHORT: hexagon); more copies come as
//!   left/right JOG pairs on its sides. There is no filler arc at all: the lap is copies
//!   of the drilled piece and straights.
//! - U and the S-TYPE pieces (S, S-CHAIN, S-GROW) keep the FIXED filler ring of
//!   `FILLER_ARCS` gentle arcs (radius `FILLER_RADIUS_M` > LONG's 45 m, 90 deg each,
//!   all to one side). U: two hairpins to one side make a stadium with parallel legs,
//!   which the two-connector closure cannot close, so U copies come as out-and-back
//!   switchback pairs (first hairpin outward) on the sides of the ring. S-types turn net
//!   zero; each copy draws its side; S, S-CHAIN and S-GROW keep their own internal
//!   alternation.
//! - ISOLATION: the straight BEFORE and AFTER every copy is at least
//!   `separation_m(width)` = 2 x width (after: plus a variant share of the lap's slack
//!   and a jitter). Two copies, or a copy and a ring arc, never touch. The start straight
//!   (60 m) counts as straight before the first piece. Separations are connectors (CONN
//!   in the piece table).
//! - COUNT: the largest number of copies whose expected lap (start + copies +
//!   separations + ring + connector floors, opposite sides padded, `expected_lap_for`)
//!   fits `FILL` x the lap target; the steps are one jog pair (turning) or one copy
//!   (S-type); at least the polygon corners (turning) or one copy (S-type). If no
//!   attempt of a quarter of the attempts passes the gates, the next quarter builds one
//!   step fewer; the built count is `copies(t)` and a fallback prints a warning.
//! - The share of the lap that is the drilled piece is capped by the isolation itself:
//!   a copy of length `p` needs at least 2 x width of straight per copy, so the share is
//!   at most p / (p + 2w + 6 m): L at width 28 at most 22 %, at width 16 at most 29 %.
//!
//! The seed permutes the order (units dealt round-robin onto the sides, opposite sides
//! first), sides, how the slack is shared among the separations, the start rotation and
//! a mirror. Closure, lap length, every gate (geometry, the STRICT self-clearance of
//! `challenge_track::strict`, and the world gate with the seed's holes) are the ones the
//! family sub-band uses, at the seed's own width, plus the strict gate again on the cell
//! waypoints.
//!
//! MIX (type 0) is the control: the existing 12-piece set (`PIECE_SET`) drawn exactly
//! like legacy variant `v` (same order/side stream), with the strict gate added, at the
//! seed's own width. Unchanged by v2 and v3.
//!
//! Recommended width for SHORT (r 14 m), L (r 10 m) and V (r 8 m): 16 m. At 28 m the
//! half-width (14 m) is at or above their radius, so a car can cut across the corner.
//!
//! Seed sub-band (every value previously an explicit "does not decode" error, so no
//! existing seed changes meaning):
//!
//! ```text
//! seed = 5_900_000_000 + type * 10_000_000 + width_m * 100_000 + lap_m * 100 + variant
//!   type 0 MIX, 1 LONG, 2 SHORT, 3 S, 4 U, 5 L, 6 V, 7 S-CHAIN, 8 S-GROW
//!   width 8..=40 m, lap 400..=999 m, variant 0..=99
//! laps 1000..=1999 m (v2): the width field holds width + 50 and the lap field lap - 1000
//! e.g. 5_957_820_001 = L drill, width 28 m, lap ~1200 m, variant 1
//! e.g. 5_932_880_001 = S drill, width 28 m, lap ~800 m, variant 1
//! ```
//!
//! A seed in [5_900_000_000, 6_000_000_000) that does not decode is an error (exit 1 in
//! the binaries), never another track.

use super::{
    ATTEMPTS, AttemptReject, ChallengeSeed, ChallengeTrack, Kind, LAP_TOLERANCE, MIN_CONNECTOR_M,
    PIECE_SET, Rejections, START_M, WIDTH_RANGE_M, build_attempt, close_and_gate,
    handedness_patterns, piece_length_m,
};
use crate::pista_gen::Rng;

pub const SUB_BAND_BASE: u64 = 5_900_000_000;
const SUB_BAND_END: u64 = 6_000_000_000;
pub const LAP_RANGE_M: (u32, u32) = (400, 1999);
/// Laps 1000..=1999 (v2) are encoded with the width field raised by this offset and the
/// lap field holding `lap - 1000`. Width fields 50..=99 never decoded before (widths are
/// 8..=40), so no seed that was valid changes meaning.
pub const LONG_LAP_WIDTH_OFFSET: u32 = 50;
pub const MAX_VARIANT: u32 = 99;
/// Radius of the filler arcs: gentler than LONG (45 m).
pub const FILLER_RADIUS_M: f32 = 50.0;
/// Number of filler arcs (90 deg each, +360 deg in all).
pub const FILLER_ARCS: usize = 4;
/// S pieces in one S-CHAIN.
pub const S_CHAIN_LEN: usize = 3;
/// Separation straight after each drilled copy, in track widths (review H2: >= 2).
pub const SEPARATION_WIDTHS: f32 = 2.0;
/// The copies, separations, ring and connector floors fill at most this share of the
/// lap target; the rest is slack (closure, and the variant's separation extras).
pub const FILL: f32 = 0.90;
/// Share of the slack the variant spreads over the separations (the rest stays with
/// the common connector, so the lap target can still be met after closure).
pub const SLACK_TO_SEPARATIONS: f32 = 0.5;
/// Variant jitter on every separation, in track widths (uniform 0..this).
pub const SEPARATION_JITTER_WIDTHS: f32 = 0.25;

/// Minimum separation straight after a drilled copy (metres).
pub fn separation_m(width_m: f32) -> f32 {
    SEPARATION_WIDTHS * width_m
}

/// The drilled curve type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrillKind {
    Mix,
    Long,
    Short,
    S,
    U,
    L,
    V,
    SChain,
    SGrow,
}

pub const ALL: [DrillKind; 9] = [
    DrillKind::Mix,
    DrillKind::Long,
    DrillKind::Short,
    DrillKind::S,
    DrillKind::U,
    DrillKind::L,
    DrillKind::V,
    DrillKind::SChain,
    DrillKind::SGrow,
];

impl DrillKind {
    pub fn code(self) -> u32 {
        ALL.iter().position(|k| *k == self).unwrap() as u32
    }
    pub fn from_code(c: u32) -> Option<DrillKind> {
        ALL.get(c as usize).copied()
    }
    pub fn label(self) -> &'static str {
        match self {
            DrillKind::Mix => "MIX",
            other => other.piece().unwrap().label(),
        }
    }
    /// Parses a label (`S-CHAIN`, `s_chain`, `schain`, ...) or a type code.
    pub fn parse(s: &str) -> Option<DrillKind> {
        if let Ok(c) = s.trim().parse::<u32>() {
            return DrillKind::from_code(c);
        }
        let norm: String = s
            .trim()
            .to_ascii_uppercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        ALL.iter().copied().find(|k| {
            let l: String = k.label().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            l == norm
        })
    }
    /// The drilled piece (`None` for MIX).
    pub fn piece(self) -> Option<Kind> {
        Some(match self {
            DrillKind::Mix => return None,
            DrillKind::Long => Kind::Long,
            DrillKind::Short => Kind::Short,
            DrillKind::S => Kind::S,
            DrillKind::U => Kind::U,
            DrillKind::L => Kind::L,
            DrillKind::V => Kind::V,
            DrillKind::SChain => Kind::SChain,
            DrillKind::SGrow => Kind::SGrow,
        })
    }
    /// Copies per unit step: 2 for the turning pieces (half left, half right), 1 for the
    /// Copies per unit step: 2 for the turning pieces (a jog pair), 1 for the S-types.
    pub fn step(self) -> usize {
        match self.piece().map(|k| k.net_turn_deg() > 0.0) {
            Some(true) => 2,
            _ => 1,
        }
    }
    /// Polygon corners made of the drilled piece (360 / turn) for a turning piece; 0 for
    /// the S-types and MIX (S-types use the filler ring).
    pub fn ring_corners(self) -> usize {
        match self.piece() {
            // U: two hairpins to one side make a stadium whose legs are parallel, and the
            // closure solve needs two non-parallel connectors: U keeps the filler ring
            Some(k) if k.net_turn_deg() > 0.0 && k != Kind::U => (360.0 / k.net_turn_deg()).round() as usize,
            _ => 0,
        }
    }
    /// Smallest count: the polygon corners (turning) or one copy (S-type).
    pub fn min_count(self) -> usize {
        match self {
            DrillKind::Mix => 0,
            _ if self.ring_corners() > 0 => self.ring_corners(),
            _ => self.step(),
        }
    }
    /// Copies per lap at this width and lap target (see the module header). 0 for MIX.
    pub fn count_for(self, width_m: f32, lap_m: u32) -> usize {
        if self == DrillKind::Mix {
            return 0;
        }
        let step = self.step();
        let mut n = self.min_count();
        while expected_lap_for(self, n + step, width_m) <= FILL * lap_m as f32 && n < 200 {
            n += step;
        }
        n
    }
    /// The full piece list of one lap at the target count; MIX is `PIECE_SET`.
    pub fn set(self, width_m: f32, lap_m: u32) -> Vec<Kind> {
        self.set_n(self.count_for(width_m, lap_m))
    }
    /// The piece list with `n` drilled copies: for a turning piece the first
    /// `ring_corners` are the polygon corners; S-types get the filler ring after them.
    pub fn set_n(self, n: usize) -> Vec<Kind> {
        match self.piece() {
            None => PIECE_SET.to_vec(),
            Some(k) => {
                let mut v = vec![k; n];
                if self.ring_corners() == 0 {
                    v.extend(std::iter::repeat_n(Kind::Filler, FILLER_ARCS));
                }
                v
            }
        }
    }
}


/// Decoded drill seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrillSeed {
    pub kind: DrillKind,
    pub width_m: u32,
    pub lap_m: u32,
    pub variant: u32,
}

impl DrillSeed {
    pub fn to_seed(&self) -> u64 {
        // laps 1000..=1999 (v2): width field + LONG_LAP_WIDTH_OFFSET, lap field - 1000
        let (wf, lf) = if self.lap_m >= 1000 {
            (self.width_m + LONG_LAP_WIDTH_OFFSET, self.lap_m - 1000)
        } else {
            (self.width_m, self.lap_m)
        };
        SUB_BAND_BASE
            + self.kind.code() as u64 * 10_000_000
            + wf as u64 * 100_000
            + lf as u64 * 100
            + self.variant as u64
    }
}

pub fn encode(kind: DrillKind, width_m: u32, lap_m: u32, variant: u32) -> Option<u64> {
    let ok = (WIDTH_RANGE_M.0..=WIDTH_RANGE_M.1).contains(&width_m)
        && (LAP_RANGE_M.0..=LAP_RANGE_M.1).contains(&lap_m)
        && variant <= MAX_VARIANT;
    ok.then(|| {
        DrillSeed {
            kind,
            width_m,
            lap_m,
            variant,
        }
        .to_seed()
    })
}

pub fn in_sub_band(seed: u64) -> bool {
    (SUB_BAND_BASE..SUB_BAND_END).contains(&seed)
}

/// `None` outside the drill sub-band; inside it, the decoded seed or an explicit error.
pub fn classify(seed: u64) -> Option<Result<DrillSeed, String>> {
    if !in_sub_band(seed) {
        return None;
    }
    let x = seed - SUB_BAND_BASE;
    let code = (x / 10_000_000) as u32;
    let y = x % 10_000_000;
    let (wf, lf, variant) = ((y / 100_000) as u32, ((y / 100) % 1000) as u32, (y % 100) as u32);
    let (width_m, lap_m) = if wf >= LONG_LAP_WIDTH_OFFSET {
        (wf - LONG_LAP_WIDTH_OFFSET, lf + 1000)
    } else {
        (wf, lf)
    };
    let fail = |why: String| {
        Some(Err(format!(
            "drill seed {seed} does not decode: {why}; format 5_900_000_000 + type*10_000_000 \
             + width*100_000 + lap*100 + variant for laps up to 999, and width field = \
             width + {LONG_LAP_WIDTH_OFFSET}, lap field = lap - 1000 for laps 1000..=1999 \
             (type 0..=8, width {}..={}, lap {}..={}, variant 0..={MAX_VARIANT})",
            WIDTH_RANGE_M.0, WIDTH_RANGE_M.1, LAP_RANGE_M.0, LAP_RANGE_M.1
        )))
    };
    let Some(kind) = DrillKind::from_code(code) else {
        return fail(format!("type {code}"));
    };
    if encode(kind, width_m, lap_m, variant).is_none() {
        return fail(format!("width {width_m} m, lap {lap_m} m"));
    }
    Some(Ok(DrillSeed {
        kind,
        width_m,
        lap_m,
        variant,
    }))
}


/// Sides of the polygon / ring: the corners of a turning drill, the filler arcs of an
/// S-type drill.
fn sides_of(kind: DrillKind) -> usize {
    match kind.ring_corners() {
        0 => FILLER_ARCS,
        r => r,
    }
}

/// Shortest lap of `n` copies at this width (closure only ever adds length): start,
/// copies, ring (S-types), every connector at its floor, and the separations: one after
/// every copy, plus one before the first copy of every side that has one (S-types: at
/// most `FILLER_ARCS`; turning: every copy follows a copy or the start straight).
pub fn min_lap_for(kind: DrillKind, n: usize, width_m: f32) -> f32 {
    let Some(piece) = kind.piece() else {
        return super::min_lap_m(width_m);
    };
    let ring = if kind.ring_corners() == 0 {
        FILLER_ARCS as f32 * piece_length_m(Kind::Filler, width_m)
    } else {
        0.0
    };
    let pieces = if kind.ring_corners() == 0 { n + FILLER_ARCS } else { n };
    let seps = if kind.ring_corners() == 0 { n + n.min(FILLER_ARCS) } else { n };
    START_M
        + n as f32 * piece_length_m(piece, width_m)
        + ring
        + seps as f32 * separation_m(width_m)
        + (pieces + 1) as f32 * MIN_CONNECTOR_M
}

/// Expected lap of `n` copies with closure: the units beyond the minimum are dealt to the
/// sides (opposite sides first, `draw`), and closure makes opposite sides equally long,
/// so an unbalanced unit costs about twice its length (odd polygons: the longest side).
pub fn expected_lap_for(kind: DrillKind, n: usize, width_m: f32) -> f32 {
    let Some(piece) = kind.piece() else {
        return super::min_lap_m(width_m);
    };
    let step = kind.step();
    let units = n.saturating_sub(kind.ring_corners()) / step;
    let unit_m = step as f32 * (piece_length_m(piece, width_m) + separation_m(width_m) + MIN_CONNECTOR_M);
    let s = sides_of(kind);
    let per: Vec<usize> = (0..s).map(|p| (units + s - 1 - p) / s).collect();
    let pad = if s % 2 == 0 {
        (0..s / 2).map(|t| per[2 * t].abs_diff(per[2 * t + 1])).sum::<usize>() as f32
    } else {
        (per.iter().max().unwrap() - per.iter().min().unwrap()) as f32
    };
    min_lap_for(kind, n, width_m) + pad * unit_m
}

/// Shortest lap of the drill as built at this width and lap target.
pub fn min_lap_m(kind: DrillKind, width_m: f32, lap_m: u32) -> f32 {
    min_lap_for(kind, kind.count_for(width_m, lap_m), width_m)
}

/// Order, sides, mirror and connector additions of one drill attempt; depends only on
/// (type, variant, attempt) and on the count / slack of (width, lap).
///
/// Layout: a polygon whose corners are the ring (turning: the first `ring_corners`
/// copies, all hand +1; S-types: the filler arcs). The units (turning: jog pairs, random
/// first side, U first hairpin outward; S-types: single copies, coin side) are dealt
/// round-robin onto the sides, opposite sides first. `conn_add[k]` (connector k precedes
/// `seq[k]`, connector n closes the lap) is: after a copy, `separation_m` + a random
/// share of `SLACK_TO_SEPARATIONS` x the slack + jitter; before a copy (after a ring arc
/// or a straight), `separation_m` (connector 0 is preceded by the 60 m start straight).
/// The start is rotated to a random piece and the whole track may be mirrored.
fn draw(d: DrillSeed, attempt: u64, set: &[Kind]) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let n = set.len();
    let w = d.width_m as f32;
    let mut rng = Rng::novo(
        ((d.kind.code() as u64 + 1) * 1000 + d.variant as u64 + 1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(attempt.wrapping_mul(0xD1B5_4A32_D192_ED03))
            ^ 0x0D21_11ED_5EED_0003,
    );
    let coin = |rng: &mut Rng| if rng.proximo() < 0.5 { 1.0f32 } else { -1.0 };
    let piece = d.kind.piece().expect("drill piece");
    let count = set.iter().filter(|k| **k == piece).count();
    let corners = d.kind.ring_corners();
    let mut hands = vec![1.0f32; n];
    // the ring: polygon corners (turning) or filler arcs (S-types), all hand +1
    let ring: Vec<usize> = if corners > 0 { (0..corners).collect() } else { (count..n).collect() };
    let units: Vec<Vec<usize>> = if piece.net_turn_deg() > 0.0 {
        (corners..count)
            .step_by(2)
            .map(|p| {
                // a U pair bulges OUTWARD (first hairpin away from the ring side, which
                // turns +1 before the mirror): folding inward would meet the other side
                let h = if piece == Kind::U { -1.0 } else { coin(&mut rng) };
                hands[p] = h;
                hands[p + 1] = -h;
                vec![p, p + 1]
            })
            .collect()
    } else {
        (0..count)
            .map(|i| {
                hands[i] = coin(&mut rng);
                vec![i]
            })
            .collect()
    };
    // dealing order of the sides: a, its opposite, a+1, its opposite, ... (odd polygons:
    // a, a+1, ...), direction random
    let s = ring.len();
    let a = (rng.proximo() * s as f32) as usize % s;
    let dir = if rng.proximo() < 0.5 { 1 } else { s - 1 };
    let side_order: Vec<usize> = if s % 2 == 0 {
        (0..s / 2)
            .flat_map(|t| {
                let x = (a + t * dir) % s;
                [x, (x + s / 2) % s]
            })
            .collect()
    } else {
        (0..s).map(|t| (a + t * dir) % s).collect()
    };
    let mut sides: Vec<Vec<usize>> = vec![Vec::new(); s];
    for (u, unit) in units.iter().enumerate() {
        sides[side_order[u % s]].extend(unit);
    }
    let mut seq: Vec<usize> = Vec::with_capacity(n);
    for (k, side) in sides.iter().enumerate() {
        seq.extend(side);
        seq.push(ring[k]);
    }
    let rot = (rng.proximo() * n as f32) as usize % n;
    seq.rotate_left(rot);
    let mirror = coin(&mut rng);
    for h in hands.iter_mut() {
        *h *= mirror;
    }
    // connectors: after a copy = separation + slack share + jitter; before a copy (not
    // after one) = separation (connector 0: minus the start straight)
    let expected = 0.5 * (min_lap_for(d.kind, count, w) + expected_lap_for(d.kind, count, w));
    let slack = (FILL * d.lap_m as f32 - expected).max(0.0);
    let weights: Vec<f32> = (0..count).map(|_| rng.proximo()).collect();
    let jitter: Vec<f32> = (0..count).map(|_| rng.proximo()).collect();
    let total: f32 = weights.iter().sum::<f32>().max(1e-6);
    let is_copy = |pi: usize| set[pi] == piece;
    let mut conn_add = vec![0.0f32; n + 1];
    for k in 0..=n {
        let prev = (k > 0).then(|| seq[k - 1]);
        let next = (k < n).then(|| seq[k]);
        if let Some(pi) = prev.filter(|p| is_copy(*p)) {
            conn_add[k] = separation_m(w)
                + SLACK_TO_SEPARATIONS * slack * weights[pi] / total
                + SEPARATION_JITTER_WIDTHS * w * jitter[pi];
        } else if next.is_some_and(is_copy) {
            conn_add[k] = if k == 0 { (separation_m(w) - START_M).max(0.0) } else { separation_m(w) };
        }
    }
    (seq, hands, conn_add)
}

/// Copies built by `attempt`: the target count on the first quarter of the attempts,
/// then one step fewer per quarter, never below `min_count`.
fn count_at(d: DrillSeed, attempt: u64) -> usize {
    let n = d.kind.count_for(d.width_m as f32, d.lap_m);
    let tier = (attempt / (ATTEMPTS / 4)) as usize;
    n.saturating_sub(tier * d.kind.step()).max(d.kind.min_count())
}

fn attempt_track(d: DrillSeed, attempt: u64, patterns: &[Vec<f32>]) -> Result<ChallengeTrack, AttemptReject> {
    let carrier = ChallengeSeed {
        width_m: d.width_m,
        lap_m: d.lap_m,
        variant: d.variant,
    };
    let mut t = match d.kind {
        DrillKind::Mix => build_attempt(carrier, d.variant, attempt, patterns, true)?,
        _ => {
            let set = d.kind.set_n(count_at(d, attempt));
            let (order, hands, conn_add) = draw(d, attempt, &set);
            close_and_gate(carrier, attempt, &set, &order, &hands, &conn_add, true)?
        }
    };
    // The strict gate again on the waypoints the world is built from (cells x 3 m, after
    // recentring): the fold rule has a hard 150 deg threshold, and float noise of the
    // recentring flipped one pair across it (L drill, width 16, variant 2: 24.4 m < 25 m).
    let metres: Vec<bevy::math::Vec2> = t.wps_cells.iter().map(|p| *p * crate::pista_gen::CELULA).collect();
    super::strict::check(&metres, d.width_m as f32).map_err(AttemptReject::Geometry)?;
    t.world_seed = d.to_seed();
    t.drill = Some(d);
    Ok(t)
}

/// Generates the drill track, or rejects it explicitly; `accept` is the world gate
/// (see `world::challenge_track_for_seed`), called with the drill seed in `world_seed`.
pub fn generate_with(
    d: DrillSeed,
    accept: impl Fn(&ChallengeTrack) -> Result<(), String>,
) -> Result<ChallengeTrack, String> {
    if encode(d.kind, d.width_m, d.lap_m, d.variant).is_none() {
        return Err(format!("out of range: {d:?}"));
    }
    // the floor of the smallest count (closure only adds length)
    let min = min_lap_for(d.kind, d.kind.min_count(), d.width_m as f32);
    let need = (min / (1.0 + LAP_TOLERANCE)).ceil() as u32;
    if d.lap_m < need {
        return Err(format!(
            "{d:?}: lap target {} m is below the minimum buildable target {need} m \
             (start + {} copies + separations + ring + connectors at their floor = \
             {min:.0} m, tolerance {:.0}%)",
            d.lap_m,
            d.kind.min_count(),
            LAP_TOLERANCE * 100.0
        ));
    }
    let patterns = handedness_patterns();
    let mut rej = Rejections::default();
    let mut last_error = String::new();
    for attempt in 0..ATTEMPTS {
        let t = match attempt_track(d, attempt, &patterns) {
            Ok(t) => t,
            Err(r) => {
                rej.count(r, &mut last_error);
                continue;
            }
        };
        if let Err(e) = accept(&t) {
            rej.world += 1;
            last_error = e;
            continue;
        }
        let target = d.kind.count_for(d.width_m as f32, d.lap_m);
        if copies(&t) < target {
            println!(
                "WARNING drill {} ({d:?}): built with {} copies, not the {target} the lap holds \
                 (no attempt with {target} passed the gates; attempt {})",
                d.to_seed(),
                copies(&t),
                t.attempt
            );
        }
        return Ok(t);
    }
    Err(format!(
        "{d:?}: no valid drill track in {ATTEMPTS} attempts (closure {}, length {}, geometry {}, \
         world gate {}; last: {})",
        rej.closure, rej.length, rej.geometry, rej.world, last_error
    ))
}


/// Copies of the drilled piece in an accepted track (0 for MIX / a non-drill track).
pub fn copies(t: &ChallengeTrack) -> usize {
    match t.drill.and_then(|d| d.kind.piece()) {
        Some(k) => t.pieces.iter().filter(|p| p.kind == k).count(),
        None => 0,
    }
}

/// Metres of the lap that are the drilled piece (all copies), and that share of the lap.
/// For MIX: every named piece except the two STRAIGHTs.
pub fn drilled_share(t: &ChallengeTrack) -> (f32, f32) {
    let drilled = |k: Kind| match t.drill.map(|d| d.kind) {
        Some(DrillKind::Mix) | None => k != Kind::Straight && k != Kind::Filler,
        Some(dk) => Some(k) == dk.piece(),
    };
    let m: f32 = t.pieces.iter().filter(|p| drilled(p.kind)).map(|p| p.length_m).sum();
    (m, m / t.lap_m.max(1.0))
}

#[cfg(test)]
#[path = "challenge_drill_tests.rs"]
mod tests;
