//! Growth engine of the gauntlet generator (see `challenge_gauntlet.rs` for the rules).
//!
//! Frame: metres, box `[-B, B]^2` with `B = SPAN_MAX_CELLS * CELULA / 2 - 1`; the start
//! `S` sits near the west edge heading east (+x). The HOME zone is a rectangle behind
//! `S`, kept free of road until the closing path; the approach point `A` lies in it,
//! `APPROACH_M` before `S`.
//!
//! Per point the rules of `check_geometry` / `strict` hold against the road laid so far
//! (`MARGIN_M` slack, fold angle 135 deg): distance >= need beyond `2 need` along the
//! lap, and between `need` and `2 need` where the road has folded back. A coarse occupancy grid (`OCC_CELL_M`) marks cells within `need` of the road; a
//! Dijkstra field from the HOME cells gives the free-space distance home. A piece whose
//! end has no free path home is refused; once `laid + 1.3 * distance_home + 120 m`
//! reaches the target the turtle turns home (pieces chosen to cut the heading error
//! toward the descending field) and tries a Dubins closure at every step.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f32::consts::TAU;

use bevy::math::Vec2;

use super::super::{Kind, PieceSpan, Prim, dist_to_segment};
use super::{Bend, CLOSE_RADII_M, LAP_TOLERANCE, PIECE_TYPES, coin, draw_piece, need_m};

#[path = "challenge_gauntlet_steer.rs"]
mod steer;
use steer::{connector, dubins, return_candidates, shuffle};
use crate::pista_gen::{CELULA, Rng, SPAN_MAX_CELLS};

const LINE_STEP_M: f32 = 10.0;
const START_M: f32 = 60.0;
const APPROACH_M: f32 = 40.0;
const MARGIN_M: f32 = 1.0;
const FOLD_INC_DEG: f32 = 135.0;
const OCC_CELL_M: f32 = 12.0;
const HASH_CELL_M: f32 = 30.0;
const TRIES: u32 = 5000;
const RETURN_FACTOR: f32 = 1.3;
const CLOSE_EST_M: f32 = 120.0;
const HOME_LEN_M: f32 = 150.0;
const HOME_HALF_M: f32 = 80.0;
const CLOSE_RANGE_M: f32 = 320.0;

pub(super) struct Grown {
    /// Closed polyline in metres (`last == first`).
    pub pts: Vec<Vec2>,
    pub spans: Vec<PieceSpan>,
    pub bends: Vec<Bend>,
    pub max_straight_m: f32,
    pub tries: u32,
}

#[derive(Clone, Copy)]
struct Cp {
    npts: usize,
    nspans: usize,
    nbends: usize,
}

/// Closing context: the lap length and the final cumulative heading are known.
#[derive(Clone, Copy)]
struct Close {
    lap: f32,
    h_end: f32,
}

struct G {
    need: f32,
    b: f32,
    s0: Vec2,
    home_lo: Vec2,
    home_hi: Vec2,
    pts: Vec<Vec2>,
    arcs: Vec<f32>,
    heads: Vec<f32>,
    hn: usize,
    hash: Vec<Vec<u32>>,
    on: usize,
    occ: Vec<u16>,
    home: Vec<bool>,
    dist: Vec<u32>,
    spans: Vec<PieceSpan>,
    bends: Vec<Bend>,
}

fn wrap_pi(x: f32) -> f32 {
    (x + std::f32::consts::PI).rem_euclid(TAU) - std::f32::consts::PI
}

impl G {
    fn new(width: f32, rng: &mut Rng) -> G {
        let b = SPAN_MAX_CELLS * CELULA * 0.5 - 1.0;
        let s0 = Vec2::new(
            -b + HOME_LEN_M + 10.0 + rng.faixa(0.0, 60.0),
            rng.faixa(-b + HOME_HALF_M + 10.0, b - HOME_HALF_M - 10.0),
        );
        let hn = ((2.0 * b + 100.0) / HASH_CELL_M).ceil() as usize;
        let on = (2.0 * b / OCC_CELL_M).ceil() as usize;
        let home_lo = Vec2::new(s0.x - HOME_LEN_M, s0.y - HOME_HALF_M);
        let home_hi = Vec2::new(s0.x - 5.0, s0.y + HOME_HALF_M);
        let mut g = G {
            need: need_m(width),
            b,
            s0,
            home_lo,
            home_hi,
            pts: vec![s0],
            arcs: vec![0.0],
            heads: vec![0.0],
            hn,
            hash: vec![Vec::new(); hn * hn],
            on,
            occ: vec![0; on * on],
            home: vec![false; on * on],
            dist: vec![u32::MAX; on * on],
            spans: Vec::new(),
            bends: Vec::new(),
        };
        for k in 0..on * on {
            let c = g.occ_centre(k);
            g.home[k] = g.in_home(c);
        }
        g
    }

    fn in_home(&self, p: Vec2) -> bool {
        p.x >= self.home_lo.x && p.x <= self.home_hi.x && p.y >= self.home_lo.y && p.y <= self.home_hi.y
    }
    fn occ_centre(&self, k: usize) -> Vec2 {
        let (i, j) = (k % self.on, k / self.on);
        Vec2::new(-self.b + (i as f32 + 0.5) * OCC_CELL_M, -self.b + (j as f32 + 0.5) * OCC_CELL_M)
    }
    fn hcell(&self, v: f32) -> usize {
        (((v + self.b + 50.0) / HASH_CELL_M).floor().max(0.0) as usize).min(self.hn - 1)
    }
    fn seg_hash_range(&self, j: usize) -> (usize, usize, usize, usize) {
        let (a, c) = (self.pts[j], self.pts[j + 1]);
        let (lo, hi) = (a.min(c), a.max(c));
        (self.hcell(lo.x), self.hcell(hi.x), self.hcell(lo.y), self.hcell(hi.y))
    }
    fn occ_add(&mut self, j: usize, delta: i32) {
        let (a, c) = (self.pts[j], self.pts[j + 1]);
        let (lo, hi) = (a.min(c) - Vec2::splat(self.need), a.max(c) + Vec2::splat(self.need));
        let idx = |v: f32| ((v + self.b) / OCC_CELL_M).floor();
        let (i0, i1) = (idx(lo.x).max(0.0) as usize, (idx(hi.x).max(0.0) as usize).min(self.on - 1));
        let (k0, k1) = (idx(lo.y).max(0.0) as usize, (idx(hi.y).max(0.0) as usize).min(self.on - 1));
        for k in k0..=k1 {
            for i in i0..=i1 {
                let cell = k * self.on + i;
                if dist_to_segment(self.occ_centre(cell), a, c) < self.need {
                    self.occ[cell] = (self.occ[cell] as i32 + delta) as u16;
                }
            }
        }
    }

    fn push(&mut self, p: Vec2, h: f32) {
        let s = self.arcs.last().unwrap() + p.distance(*self.pts.last().unwrap());
        self.pts.push(p);
        self.arcs.push(s);
        self.heads.push(h);
        let j = self.pts.len() - 2;
        let (x0, x1, y0, y1) = self.seg_hash_range(j);
        for y in y0..=y1 {
            for x in x0..=x1 {
                self.hash[y * self.hn + x].push(j as u32);
            }
        }
        self.occ_add(j, 1);
    }

    fn checkpoint(&self) -> Cp {
        Cp {
            npts: self.pts.len(),
            nspans: self.spans.len(),
            nbends: self.bends.len(),
        }
    }

    fn rollback(&mut self, cp: Cp) {
        while self.pts.len() > cp.npts {
            let j = self.pts.len() - 2;
            let (x0, x1, y0, y1) = self.seg_hash_range(j);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    self.hash[y * self.hn + x].retain(|&e| e as usize != j);
                }
            }
            self.occ_add(j, -1);
            self.pts.pop();
            self.arcs.pop();
            self.heads.pop();
        }
        self.spans.truncate(cp.nspans);
        self.bends.truncate(cp.nbends);
    }

    /// Clearance of a candidate point against every segment laid so far.
    fn clear(&self, p: Vec2, h: f32, close: Option<Close>) -> bool {
        if p.x.abs() > self.b || p.y.abs() > self.b {
            return false;
        }
        if close.is_none() && self.in_home(p) {
            return false;
        }
        let s = self.arcs.last().unwrap() + p.distance(*self.pts.last().unwrap());
        let r = self.need + MARGIN_M;
        let (x0, x1) = (self.hcell(p.x - r), self.hcell(p.x + r));
        let (y0, y1) = (self.hcell(p.y - r), self.hcell(p.y + r));
        let nseg = self.pts.len() - 1;
        for y in y0..=y1 {
            for x in x0..=x1 {
                for &j in &self.hash[y * self.hn + x] {
                    let j = j as usize;
                    if j >= nseg {
                        continue;
                    }
                    let (a, c) = (self.pts[j], self.pts[j + 1]);
                    if dist_to_segment(p, a, c) >= r {
                        continue;
                    }
                    let seg = a.distance(c);
                    let dd = s - (self.arcs[j] + 0.5 * seg);
                    let hseg = 0.5 * (self.heads[j] + self.heads[j + 1]);
                    let (along, turn) = match close {
                        Some(cl) if cl.lap - dd < dd => (cl.lap - dd, (cl.h_end - h) + hseg),
                        _ => (dd, h - hseg),
                    };
                    let along = along - 0.5 * seg;
                    if along > 2.0 * self.need {
                        return false;
                    }
                    if along > self.need && turn.abs().to_degrees() >= FOLD_INC_DEG {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn head(&self) -> (Vec2, f32) {
        (*self.pts.last().unwrap(), *self.heads.last().unwrap())
    }
    fn len(&self) -> f32 {
        *self.arcs.last().unwrap()
    }

    fn emit_line(&mut self, l: f32, close: Option<Close>) -> bool {
        let (p0, h) = self.head();
        let dir = Vec2::new(h.cos(), h.sin());
        let n = (l / LINE_STEP_M).ceil().max(1.0) as usize;
        for k in 1..=n {
            let p = p0 + dir * (l * k as f32 / n as f32);
            if !self.clear(p, h, close) {
                return false;
            }
            self.push(p, h);
        }
        true
    }

    /// Same arc construction as `challenge_track::walk`, with a radius-scaled step.
    fn emit_arc(&mut self, r: f32, deg: f32, close: Option<Close>) -> bool {
        let (p0, h0) = self.head();
        let a = deg.to_radians();
        let sg = a.signum();
        let centre = p0 + Vec2::new(-h0.sin(), h0.cos()) * (sg * r);
        let step = (r * 0.15).clamp(3.0, 10.0);
        let n = (r * a.abs() / step).ceil().max(1.0) as usize;
        for k in 1..=n {
            let th = h0 + a * k as f32 / n as f32;
            let p = centre + Vec2::new(th.sin(), -th.cos()) * (sg * r);
            if !self.clear(p, th, close) {
                return false;
            }
            self.push(p, th);
        }
        true
    }

    /// Connector + piece. On refusal everything is rolled back.
    fn place(&mut self, conn: f32, prims: &[Prim], kind: Kind, hand: f32, close: Option<Close>) -> bool {
        let cp = self.checkpoint();
        if conn > 0.0 && !self.emit_line(conn, close) {
            self.rollback(cp);
            return false;
        }
        let first = self.pts.len() - 1;
        let piece = self.spans.len() + 1;
        let mut open: Option<Bend> = None;
        let mut len = 0.0;
        for p in prims {
            let ok = match *p {
                Prim::Line(l) => {
                    if let Some(b) = open.take() {
                        self.bends.push(b);
                    }
                    len += l;
                    self.emit_line(l, close)
                }
                Prim::Arc { r, deg } => {
                    let arc_len = r * deg.to_radians().abs();
                    len += arc_len;
                    match open.as_mut() {
                        Some(b) if b.deg.signum() == deg.signum() => {
                            b.r_min_m = b.r_min_m.min(r);
                            b.deg += deg;
                            b.length_m += arc_len;
                        }
                        _ => {
                            if let Some(b) = open.take() {
                                self.bends.push(b);
                            }
                            open = Some(Bend {
                                piece,
                                kind: kind.label(),
                                r_min_m: r,
                                deg,
                                length_m: arc_len,
                            });
                        }
                    }
                    self.emit_arc(r, deg, close)
                }
            };
            if !ok {
                self.rollback(cp);
                return false;
            }
        }
        if let Some(b) = open.take() {
            self.bends.push(b);
        }
        self.spans.push(PieceSpan {
            kind,
            hand,
            first_wp: first,
            last_wp: self.pts.len() - 1,
            length_m: len,
        });
        true
    }

    /// Dijkstra (12 / 17 per orthogonal / diagonal step) from the free HOME cells.
    fn recompute_dist(&mut self) {
        let on = self.on as i64;
        self.dist.iter_mut().for_each(|d| *d = u32::MAX);
        let mut heap = BinaryHeap::new();
        for k in 0..self.on * self.on {
            if self.home[k] && self.occ[k] == 0 {
                self.dist[k] = 0;
                heap.push(Reverse((0u32, k)));
            }
        }
        while let Some(Reverse((d, k))) = heap.pop() {
            if d > self.dist[k] {
                continue;
            }
            let (i, j) = ((k % self.on) as i64, (k / self.on) as i64);
            for (di, dj, c) in [(1, 0, 12), (-1, 0, 12), (0, 1, 12), (0, -1, 12), (1, 1, 17), (1, -1, 17), (-1, 1, 17), (-1, -1, 17)] {
                let (ni, nj) = (i + di, j + dj);
                if ni < 0 || nj < 0 || ni >= on || nj >= on {
                    continue;
                }
                let nk = (nj * on + ni) as usize;
                if self.occ[nk] != 0 || d + c >= self.dist[nk] {
                    continue;
                }
                self.dist[nk] = d + c;
                heap.push(Reverse((d + c, nk)));
            }
        }
    }

    /// Free cells near the point just ahead of the head: (cell, distance home in metres).
    fn ahead_cell(&self) -> Option<(usize, f32)> {
        let (p, h) = self.head();
        let ahead = p + Vec2::new(h.cos(), h.sin()) * (self.need + 6.0);
        let mut best: Option<(usize, f32)> = None;
        let reach = (self.need / OCC_CELL_M).ceil() as i64 + 1;
        let ci = ((ahead.x + self.b) / OCC_CELL_M).floor() as i64;
        let cj = ((ahead.y + self.b) / OCC_CELL_M).floor() as i64;
        for j in cj - reach..=cj + reach {
            for i in ci - reach..=ci + reach {
                if i < 0 || j < 0 || i >= self.on as i64 || j >= self.on as i64 {
                    continue;
                }
                let k = j as usize * self.on + i as usize;
                let c = self.occ_centre(k);
                if self.occ[k] != 0 || self.dist[k] == u32::MAX || c.distance(ahead) > self.need {
                    continue;
                }
                let d = self.dist[k] as f32 + c.distance(ahead);
                if best.map_or(true, |b| d < b.1) {
                    best = Some((k, d));
                }
            }
        }
        best
    }

    /// Desired heading home: five steps down the field from the ahead cell.
    fn home_heading(&self, from: usize) -> f32 {
        let mut k = from;
        for _ in 0..5 {
            if self.home[k] {
                break;
            }
            let (i, j) = ((k % self.on) as i64, (k / self.on) as i64);
            let mut nk = k;
            for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let (ni, nj) = (i + di, j + dj);
                if ni < 0 || nj < 0 || ni >= self.on as i64 || nj >= self.on as i64 {
                    continue;
                }
                let c = nj as usize * self.on + ni as usize;
                if self.dist[c] < self.dist[nk] {
                    nk = c;
                }
            }
            if nk == k {
                break;
            }
            k = nk;
        }
        let t = self.occ_centre(k) - self.head().0;
        t.y.atan2(t.x)
    }

    /// Tries every Dubins closure to the approach point; `Some` when one fits.
    fn try_close(&mut self, lo: f32, hi: f32) -> bool {
        let (p, h) = self.head();
        let a0 = self.s0 - Vec2::new(APPROACH_M, 0.0);
        let mut cands: Vec<(f32, f32, f32, f32, f32)> = Vec::new(); // (total, r, a1, l, a2)
        for &r in &CLOSE_RADII_M {
            for (a1, l, a2) in dubins(p, h, a0, 0.0, r) {
                if a1.abs() > 1.5 * std::f32::consts::PI || a2.abs() > 1.5 * std::f32::consts::PI {
                    continue;
                }
                let h_end = h + a1 + a2;
                if (h_end.abs() - TAU).abs() > 1e-3 {
                    continue; // turning number must be +-1 (simple loop)
                }
                let total = self.len() + r * (a1.abs() + a2.abs()) + l + APPROACH_M;
                if total >= lo && total <= hi {
                    cands.push((total, r, a1, l, a2));
                }
            }
        }
        cands.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        for (total, r, a1, l, a2) in cands {
            let close = Some(Close { lap: total, h_end: h + a1 + a2 });
            let mut prims = Vec::new();
            if a1.abs().to_degrees() > 0.5 {
                prims.push(Prim::Arc { r, deg: a1.to_degrees() });
            }
            if l > 0.5 {
                prims.push(Prim::Line(l));
            }
            if a2.abs().to_degrees() > 0.5 {
                prims.push(Prim::Arc { r, deg: a2.to_degrees() });
            }
            let hand = if a1 >= 0.0 { 1.0 } else { -1.0 };
            let cp = self.checkpoint();
            if !self.place(0.0, &prims, Kind::Close, hand, close) {
                continue;
            }
            let end = self.head().0;
            if end.distance(a0) > 0.5 || !self.approach(close) {
                self.rollback(cp);
                continue;
            }
            return true;
        }
        false
    }

    /// Straight from the head to `S`; the last point is snapped onto `S` exactly.
    fn approach(&mut self, close: Option<Close>) -> bool {
        let (p0, h) = self.head();
        let v = self.s0 - p0;
        let n = (v.length() / LINE_STEP_M).ceil().max(1.0) as usize;
        for k in 1..=n {
            let p = if k == n { self.s0 } else { p0 + v * (k as f32 / n as f32) };
            if !self.clear(p, h, close) {
                return false;
            }
            self.push(p, h);
        }
        true
    }
}

pub(super) fn grow(width: f32, target: f32, rng: &mut Rng) -> Result<Grown, String> {
    let mut g = G::new(width, rng);
    if !g.emit_line(START_M, None) {
        return Err("start straight refused".into());
    }
    g.recompute_dist();
    let (lo, hi) = (target * (1.0 - LAP_TOLERANCE), target * (1.0 + LAP_TOLERANCE));
    let mut stack: Vec<Cp> = Vec::new();
    let mut bag: Vec<Kind> = Vec::new();
    let (mut tries, mut streak) = (0u32, 0u32);
    while tries < TRIES {
        let Some((cell, home_d)) = g.ahead_cell() else {
            return Err("head trapped at the start".into());
        };
        let returning = g.len() + RETURN_FACTOR * home_d + CLOSE_EST_M >= target;
        if g.len() > hi {
            return Err(format!("overshoot: {:.0} m laid", g.len()));
        }
        if returning && g.head().0.distance(g.s0) < CLOSE_RANGE_M && g.try_close(lo, hi) {
            return Ok(finish(g, tries));
        }
        let cands: Vec<(Kind, f32, Option<f32>)> = if returning {
            let e = wrap_pi(g.home_heading(cell) - g.head().1);
            return_candidates(e, rng)
        } else {
            if bag.is_empty() {
                bag = PIECE_TYPES.to_vec();
                shuffle(&mut bag, rng);
            }
            let mut others: Vec<Kind> = PIECE_TYPES.iter().copied().filter(|k| Some(k) != bag.last()).collect();
            shuffle(&mut others, rng);
            std::iter::once(*bag.last().unwrap())
                .chain(others.into_iter().take(4))
                .map(|k| (k, coin(rng), None))
                .collect()
        };
        let mut placed = None;
        'kinds: for (kind, hand, want) in cands {
            for _ in 0..2 {
                tries += 1;
                let conn = connector(rng);
                let prims = draw_piece(kind, hand, want, width, rng);
                let cp = g.checkpoint();
                if g.place(conn, &prims, kind, hand, None) {
                    g.recompute_dist();
                    if g.ahead_cell().is_some() {
                        stack.push(cp);
                        placed = Some(kind);
                        break 'kinds;
                    }
                    g.rollback(cp);
                    g.recompute_dist();
                }
            }
        }
        match placed {
            Some(k) => {
                if !returning && bag.last() == Some(&k) {
                    bag.pop();
                }
                streak = 0;
            }
            None => {
                streak += 1;
                for _ in 0..(1 + streak / 3).min(6) {
                    match stack.pop() {
                        Some(cp) => g.rollback(cp),
                        None => break,
                    }
                }
                g.recompute_dist();
            }
        }
    }
    Err(format!("no closure within {TRIES} tries ({:.0} m laid)", g.len()))
}

fn finish(g: G, tries: u32) -> Grown {
    // longest run of straight segments, wrapping over the seam
    let n = g.pts.len() - 1;
    let straight = |j: usize| (g.heads[j + 1] - g.heads[j]).abs() < 1e-5;
    let mut best = 0.0f32;
    let mut run = 0.0f32;
    for k in 0..2 * n {
        let j = k % n;
        if straight(j) {
            run += g.pts[j].distance(g.pts[j + 1]);
            best = best.max(run.min(g.arcs[n]));
        } else {
            run = 0.0;
        }
    }
    Grown {
        pts: g.pts,
        spans: g.spans,
        bends: g.bends,
        max_straight_m: best,
        tries,
    }
}

#[cfg(test)]
pub(super) fn dubins_for_test(p0: Vec2, th0: f32, p1: Vec2, th1: f32, r: f32) -> Vec<(f32, f32, f32)> {
    dubins(p0, th0, p1, th1, r)
}
