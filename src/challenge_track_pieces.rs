//! Piece table of a challenge / drill track (#292): which interval of the lap, in the
//! coordinate `VoxelWorld::get_track_progress` returns, belongs to which piece.
//!
//! The intervals cover the progress range `[0, lap - start_progress]` without gaps, in
//! lap order: the stretch before piece 1 (start straight + first connector), piece 1,
//! the connector after it, ..., the last piece, the closing connector. Connectors are
//! straight and carry `kind = "CONN"` and `piece = None`. Waypoint indices are the
//! generator's (`PieceSpan::first_wp/last_wp`), which `VoxelWorld` keeps 1:1
//! (`waypoints_world[k] = wps_cells[k] * 3`).

use super::ChallengeTrack;

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Interval {
    /// Position of this interval in the cover (0-based).
    pub index: usize,
    /// Piece label (`LONG`, `S-CHAIN`, `FILLER`, ...) or `CONN`.
    pub kind: &'static str,
    /// 1-based piece number along the lap, as drawn in the galleries; `None` for CONN.
    pub piece: Option<usize>,
    /// +1 first bend to the left in the generator's frame, -1 right, 0 for CONN.
    pub hand: f32,
    pub first_wp: usize,
    pub last_wp: usize,
    /// Progress coordinates (metres from the start line), `start_m < end_m`.
    pub start_m: f32,
    pub end_m: f32,
}

/// The cover of the lap. `waypoint_arcs` and `start_progress` are the world's
/// (`VoxelWorld::waypoint_arcs`, `VoxelWorld::start_progress`).
pub fn intervals(t: &ChallengeTrack, waypoint_arcs: &[f32], start_progress: f32) -> Vec<Interval> {
    let at = |k: usize| (waypoint_arcs[k] - start_progress).max(0.0);
    let last = waypoint_arcs.len() - 1;
    let mut out = Vec::new();
    let mut push = |kind: &'static str, piece: Option<usize>, hand: f32, a: usize, b: usize| {
        if at(b) > at(a) {
            out.push(Interval {
                index: 0,
                kind,
                piece,
                hand,
                first_wp: a,
                last_wp: b,
                start_m: at(a),
                end_m: at(b),
            });
        }
    };
    let mut cursor = 0usize;
    for (n, p) in t.pieces.iter().enumerate() {
        push("CONN", None, 0.0, cursor, p.first_wp);
        push(p.kind.label(), Some(n + 1), p.hand, p.first_wp, p.last_wp);
        cursor = p.last_wp;
    }
    push("CONN", None, 0.0, cursor, last);
    for (i, iv) in out.iter_mut().enumerate() {
        iv.index = i;
    }
    out
}

/// Interval containing progress `p` (binary search on `end_m`); clamps to the ends.
pub fn locate(ivs: &[Interval], p: f32) -> usize {
    let i = ivs.partition_point(|iv| iv.end_m <= p);
    i.min(ivs.len().saturating_sub(1))
}
