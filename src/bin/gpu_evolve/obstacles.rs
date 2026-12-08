//! visao step B — surprise obstacle box (OBSTACLE-DESIGN.md step 1).
//!
//! PEDIDO LITERAL: "preciso que a visão veja o bloco além dos sensores".
//!
//! One box per car (its own copy: no other car sees or hits it), `size × size` grid cells,
//! written every tick into the obstacle buffers of the sense pass (probes, fan, rear and
//! side rays), the retina, the perception grid samplers and the physics collision (see
//! `FLOW-visao.md`). Host state machine here; everything runs per `GpuCtx`, no process
//! statics, so `--batch` scenarios are independent.
//!
//! Schedule (shared by every car of a generation, hash only — the host RNG is untouched):
//! `S_j = S_{j-1} + spacing + (2/3)·spacing·u_j`, `S_{-1} = 150 − spacing` (first event
//! ≥ 150 m), `T_j = lo + (hi − lo)·v_j`, with `u_j, v_j` from splitmix64 of
//! (track key, `--obstacle-seed`, generation, j). Event j fires for a car when its
//! unwrapped racing-line progress `+ d ≥ S_j`, `d = clamp(v·T_j, 10, 45)` m: the box
//! appears centred on the point the car reaches after `d` metres if it keeps its current
//! yaw rate (its own path), only on straight stretches (car and line heading change
//! < `MAX_TURN_RAD` over `d`), else postponed 6 m at a time (up to 240 m, then skipped).

use std::io::Write;

use universe::simulation::racing_line::RacingLine;

/// Inactive box (cx1 < cx0): matches no cell.
pub const NO_BOX: [i32; 4] = [1, 1, 0, 0];
const ROAD: u32 = 1;
const CAR_HALF_WIDTH_M: f32 = 0.775;
const CAR_HALF_LENGTH_M: f32 = 2.25;
const LIFETIME_TICKS: u32 = 320;
const PASS_MARGIN_M: f64 = 3.0;
const POSTPONE_STEP_M: f64 = 6.0;
const POSTPONE_MAX_M: f64 = 240.0;
const D_MIN_M: f32 = 10.0;
const D_MAX_M: f32 = 45.0;
/// Placement only where the car's predicted heading change and the racing line's heading
/// change over the warning distance are both below this (rad, ≈ 8.6°).
const MAX_TURN_RAD: f64 = 0.15;
/// Farthest a body probe point (±2.25 m, ±0.775 m) can be from the car's centre (2.38 m)
/// plus one tick of travel at 60 m/s and the kernel's mid-state offset (1 m).
pub const CONTACT_TOL_M: f32 = 3.4;

#[derive(Clone, Debug, PartialEq)]
pub struct ObstacleConfig {
    pub seed: u64,
    pub spacing_m: f64,
    pub warn_lo_s: f32,
    pub warn_hi_s: f32,
    pub size_cells: i32,
    /// SUGGESTION (test control): the box collides but no sensor sees it.
    pub blind: bool,
}

impl Default for ObstacleConfig {
    fn default() -> Self {
        Self { seed: 1, spacing_m: 450.0, warn_lo_s: 1.0, warn_hi_s: 1.5, size_cells: 2, blind: false }
    }
}

pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Event list of one generation (independent of the number of cars).
#[derive(Clone, Debug)]
pub struct Schedule {
    key: u64,
    spacing: f64,
    lo: f32,
    hi: f32,
    s: Vec<f64>,
    t: Vec<f32>,
}

impl Schedule {
    pub fn new(cfg: &ObstacleConfig, track_key: u64, generation: u64) -> Self {
        let key = splitmix64(splitmix64(splitmix64(track_key) ^ cfg.seed) ^ generation);
        Self { key, spacing: cfg.spacing_m, lo: cfg.warn_lo_s, hi: cfg.warn_hi_s, s: Vec::new(), t: Vec::new() }
    }

    /// `(S_j, T_j)`.
    pub fn event(&mut self, j: usize) -> (f64, f32) {
        while self.s.len() <= j {
            let k = self.s.len() as u64;
            let h = splitmix64(self.key ^ splitmix64(k.wrapping_mul(2) + 1));
            let g = splitmix64(self.key ^ splitmix64(k.wrapping_mul(2) + 2));
            let prev = self.s.last().copied().unwrap_or(150.0 - self.spacing);
            self.s.push(prev + self.spacing + self.spacing * (2.0 / 3.0) * unit(h));
            self.t.push(self.lo + (self.hi - self.lo) * unit(g) as f32);
        }
        (self.s[j], self.t[j])
    }
}

/// Track geometry the placement needs.
pub struct Track<'a> {
    pub line: &'a RacingLine,
    pub grid: &'a [u32],
    pub size: usize,
    pub cell: f32,
}

impl Track<'_> {
    fn cell_of(&self, x: f32, z: f32) -> [i32; 2] {
        [(x / self.cell).round() as i32, (z / self.cell).round() as i32]
    }
    fn value(&self, c: [i32; 2]) -> u32 {
        let n = self.size as i32;
        if c[0] < 0 || c[1] < 0 || c[0] >= n || c[1] >= n {
            return 2;
        }
        self.grid[c[1] as usize * self.size + c[0] as usize]
    }
    /// Arc position of `pos` on the racing line.
    fn arc_of(&self, pos: [f32; 2]) -> Option<(f32, f32)> {
        let v = bevy::math::Vec2::new(pos[0], pos[1]);
        let p = self.line.project_at(v)?;
        let i = p.segment;
        let seg = (self.line.arc[i + 1] - self.line.arc[i]).max(1e-4);
        Some((self.line.arc[i] + p.t * seg, self.line.lateral_offset_from(&p, v)))
    }
    /// Point and left normal of the line at arc `s` (wrapped).
    fn at_arc(&self, s: f32) -> ([f32; 2], [f32; 2]) {
        let l = &self.line;
        let target = s.rem_euclid(l.total_len.max(1e-4));
        let mut j = 0usize;
        for k in 0..l.arc.len() - 1 {
            if l.arc[k] <= target && target <= l.arc[k + 1] {
                j = k;
                break;
            }
        }
        let seg = (l.arc[j + 1] - l.arc[j]).max(1e-4);
        let u = ((target - l.arc[j]) / seg).clamp(0.0, 1.0);
        let p = l.points[j] + (l.points[j + 1] - l.points[j]) * u;
        let t = l.tangents[j];
        ([p.x, p.y], [-t.y, t.x])
    }
}

/// Successful placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub cells: [i32; 4],
    /// Lateral offset of the box centre from the racing line (m, + = left).
    pub center_offset: f32,
    /// Free road cells beyond the box edge on the left / right.
    pub free_left: u32,
    pub free_right: u32,
}

/// Box of `n` cells centred at `q`, all road; at least one side with 2 free road cells
/// (6 m); otherwise one shift of one cell toward the wider side. `None` = postpone.
pub fn place(track: &Track<'_>, s: f32, lateral: f32, n: i32) -> Option<Placement> {
    let (p, nl) = track.at_arc(s);
    place_near(track, p, nl, lateral, n)
}

/// Point reached after `d` metres if the car keeps its current yaw rate (constant
/// curvature `k = yaw_rate / v`; heading `psi = atan2(fz, fx)` grows with `av_y`, as in
/// the host yaw step). This is "where the car is going", so a car that does not react
/// drives into the box.
pub fn predicted_point(pos: [f32; 2], fwd: [f32; 2], yaw_rate: f32, speed: f32, d: f32) -> [f32; 2] {
    let (x0, z0) = (f64::from(pos[0]), f64::from(pos[1]));
    let psi = f64::from(fwd[1]).atan2(f64::from(fwd[0]));
    let k = if speed > 0.5 { f64::from(yaw_rate) / f64::from(speed) } else { 0.0 };
    let d = f64::from(d);
    if k.abs() < 1e-5 {
        return [(x0 + psi.cos() * d) as f32, (z0 + psi.sin() * d) as f32];
    }
    let a = psi + k * d;
    [(x0 + (a.sin() - psi.sin()) / k) as f32, (z0 - (a.cos() - psi.cos()) / k) as f32]
}

/// Box centred on point `q` (world x, z), gap measured along the racing-line normal at
/// `q`'s projection; `center_offset` is `q`'s lateral offset from the line.
pub fn place_at_point(track: &Track<'_>, q: [f32; 2], n: i32) -> Option<Placement> {
    let v = bevy::math::Vec2::new(q[0], q[1]);
    let pr = track.line.project_at(v)?;
    let nl = [-pr.tangent.y, pr.tangent.x];
    let p = [pr.point.x, pr.point.y];
    let off = (q[0] - p[0]) * nl[0] + (q[1] - p[1]) * nl[1];
    place_near(track, p, nl, off, n)
}

fn place_near(track: &Track<'_>, p: [f32; 2], nl: [f32; 2], lateral: f32, n: i32) -> Option<Placement> {
    let try_at = |off: f32| -> Option<(Placement, u32, u32)> {
        let q = [p[0] + nl[0] * off, p[1] + nl[1] * off];
        let half = (n as f32 - 1.0) * 0.5;
        let cx0 = (q[0] / track.cell - half).round() as i32;
        let cz0 = (q[1] / track.cell - half).round() as i32;
        let cells = [cx0, cz0, cx0 + n - 1, cz0 + n - 1];
        for x in cells[0]..=cells[2] {
            for z in cells[1]..=cells[3] {
                if track.value([x, z]) != ROAD {
                    return None;
                }
            }
        }
        let inside = |c: [i32; 2]| c[0] >= cells[0] && c[0] <= cells[2] && c[1] >= cells[1] && c[1] <= cells[3];
        let free = |side: f32| -> u32 {
            let mut seen: Vec<[i32; 2]> = Vec::new();
            let start = n as f32 * track.cell * 0.5;
            let mut k = 0;
            while k < 64 {
                let r = start + (k as f32 + 0.5) * track.cell * 0.5;
                let c = track.cell_of(q[0] + nl[0] * side * r, q[1] + nl[1] * side * r);
                k += 1;
                if inside(c) || seen.contains(&c) {
                    continue;
                }
                if track.value(c) != ROAD {
                    break;
                }
                seen.push(c);
            }
            seen.len() as u32
        };
        let (fl, fr) = (free(1.0), free(-1.0));
        Some((Placement { cells, center_offset: off, free_left: fl, free_right: fr }, fl, fr))
    };
    let (pl, fl, fr) = try_at(lateral)?;
    if fl >= 2 || fr >= 2 {
        return Some(pl);
    }
    let side = if fl >= fr { 1.0 } else { -1.0 };
    let (pl2, fl2, fr2) = try_at(lateral + side * track.cell)?;
    (fl2 >= 2 || fr2 >= 2).then_some(pl2)
}

#[derive(Clone, Debug, Default)]
struct Active {
    j: usize,
    cells: [i32; 4],
    far_prog: f64,
    tick_appear: usize,
    d: f32,
    t_warn: f32,
    v_in: f32,
    v_min: f32,
    v_out: f32,
    shift_m: f32,
    brake_ok: bool,
    dodge_ok: bool,
    gap_side: &'static str,
    base_cmd: [f32; 3],
    latency: Option<usize>,
    tick_seen: Option<usize>,
    hit: bool,
    /// First tick whose physics reported a box contact.
    tick_hit: Option<usize>,
    min_clear: f32,
    postponed_m: f64,
    /// World rectangle of the box `[x0, z0, x1, z1]` m (cell edges), for the replay.
    rect_m: [f32; 4],
}

#[derive(Clone, Debug, Default)]
struct Car {
    prog: f64,
    last_s: Option<f32>,
    next_j: usize,
    postpone: f64,
    active: Option<Active>,
}

/// Per-car input of one `step` (pre-physics pose of this tick).
#[derive(Clone, Copy, Debug, Default)]
pub struct CarIn {
    pub pos: [f32; 2],
    pub fwd: [f32; 2],
    pub yaw_rate: f32,
    pub speed: f32,
    pub alive: bool,
}

/// Results of the last GPU tick for one car (consumed by the next `step`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CarFeedback {
    /// Physics kernel C: a probe point was in the box (contact bit 16).
    pub box_contact: bool,
    /// Sense pass: the box set the front probe distance (`SenseOut` bit 2).
    pub box_front: bool,
    /// Final command `[throttle, steer, brake]`.
    pub cmd: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub fired: u64,
    pub hit: u64,
    pub dodged: u64,
    pub stopped: u64,
    pub died: u64,
    pub expired: u64,
    pub skipped: u64,
    pub missed_busy: u64,
    /// Box still active when the evaluation pass ended (closed by `finish`).
    pub unfinished: u64,
}

pub struct Obstacles {
    pub cfg: ObstacleConfig,
    cars: Vec<Car>,
    schedule: Option<Schedule>,
    pub generation: u64,
    track_key: u64,
    pub feedback: Vec<CarFeedback>,
    pub boxes: Vec<[i32; 4]>,
    pub counts: Counts,
    pub brake_decel: f32,
    /// Box contacts reported by the GPU for the last tick: (car, distance from the car's
    /// centre to the box rectangle, m). A contact farther than `CONTACT_TOL_M` is impossible
    /// for the 4 body probe points (host geometry check under `--shadow-host-check`).
    pub contact_checks: Vec<(usize, f32)>,
    writer: Option<std::io::BufWriter<std::fs::File>>,
    last_tick: usize,
}

fn track_key(line: &RacingLine) -> u64 {
    let mut h = splitmix64(line.points.len() as u64 ^ (u64::from(line.total_len.to_bits()) << 20));
    for p in line.points.iter().take(8) {
        h = splitmix64(h ^ u64::from(p.x.to_bits()) ^ (u64::from(p.y.to_bits()) << 32));
    }
    h
}

impl Obstacles {
    pub fn new(cfg: ObstacleConfig, out_path: Option<&str>) -> Self {
        let writer = out_path.map(|p| {
            std::io::BufWriter::new(std::fs::File::create(p).expect("create obstacles.jsonl"))
        });
        Self {
            cfg,
            cars: Vec::new(),
            schedule: None,
            generation: 0,
            track_key: 0,
            feedback: Vec::new(),
            boxes: Vec::new(),
            counts: Counts::default(),
            brake_decel: 6.4,
            contact_checks: Vec::new(),
            writer,
            last_tick: 0,
        }
    }

    /// A new evaluation pass (tick 0): every car starts over; the schedule follows the
    /// current generation and track.
    pub fn reset(&mut self, n: usize, line: &RacingLine) {
        self.cars = vec![Car::default(); n];
        self.track_key = track_key(line);
        self.schedule = Some(Schedule::new(&self.cfg, self.track_key, self.generation));
        self.feedback = vec![CarFeedback::default(); n];
        self.boxes = vec![NO_BOX; n];
    }

    pub fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }

    pub fn summary(&self) -> String {
        let c = &self.counts;
        format!(
            "fired={} hit={} dodged={} stopped={} died={} expired={} unfinished={} skipped={} missed_busy={} hit_rate={:.4}",
            c.fired,
            c.hit,
            c.dodged,
            c.stopped,
            c.died,
            c.expired,
            c.unfinished,
            c.skipped,
            c.missed_busy,
            if c.fired > 0 { c.hit as f64 / c.fired as f64 } else { 0.0 }
        )
    }

    fn close(&mut self, car: usize, tick: usize, outcome: &'static str) {
        let Some(a) = self.cars[car].active.take() else { return };
        match outcome {
            "hit" => self.counts.hit += 1,
            "dodged" => self.counts.dodged += 1,
            "stopped" => self.counts.stopped += 1,
            "died" => self.counts.died += 1,
            "unfinished" => self.counts.unfinished += 1,
            _ => self.counts.expired += 1,
        }
        if let Some(w) = self.writer.as_mut() {
            let line = serde_json::json!({
                "gen": self.generation, "car": car, "j": a.j,
                "tick_appear": a.tick_appear, "tick_seen": a.tick_seen, "tick_hit": a.tick_hit, "tick_end": tick,
                "d": a.d, "T": a.t_warn, "v_in": a.v_in, "v_min": a.v_min, "v_out": a.v_out,
                "required_shift_m": a.shift_m, "brake_feasible": a.brake_ok, "dodge_feasible": a.dodge_ok,
                "latency_ticks": a.latency, "outcome": outcome, "min_clearance_m": a.min_clear,
                "gap_side": a.gap_side, "cells": a.cells, "rect_m": a.rect_m, "postponed_m": a.postponed_m,
            });
            let _ = writeln!(w, "{line}");
        }
    }

    fn skip(&mut self, car: usize, j: usize, tick: usize, why: &'static str) {
        self.counts.skipped += 1;
        if let Some(w) = self.writer.as_mut() {
            let line = serde_json::json!({
                "gen": self.generation, "car": car, "j": j, "tick": tick, "outcome": "skipped", "why": why,
            });
            let _ = writeln!(w, "{line}");
        }
    }

    /// One tick, before the GPU work: consumes the last tick's feedback, advances the
    /// state machines and fills `self.boxes` (one per car).
    pub fn step(&mut self, tick: usize, states: &[CarIn], track: &Track<'_>) {
        let n = states.len();
        if tick == 0 || self.cars.len() != n || self.schedule.is_none() {
            // a pass that ended without `finish` (e.g. a second pass in one generation)
            let end = self.last_tick + 1;
            self.finish(end);
            self.reset(n, track.line);
        }
        self.last_tick = tick;
        self.contact_checks.clear();
        let total = f64::from(track.line.total_len.max(1e-3));
        for i in 0..n {
            let CarIn { pos, fwd, yaw_rate, speed, alive } = states[i];
            let fb = self.feedback[i];
            // progress (unwrapped)
            let Some((s, lateral)) = track.arc_of(pos) else { continue };
            {
                let c = &mut self.cars[i];
                if let Some(ls) = c.last_s {
                    let mut ds = f64::from(s) - f64::from(ls);
                    if ds > total * 0.5 {
                        ds -= total;
                    } else if ds < -total * 0.5 {
                        ds += total;
                    }
                    c.prog += ds;
                }
                c.last_s = Some(s);
            }
            // active box bookkeeping
            if self.cars[i].active.is_some() {
                let prog = self.cars[i].prog;
                let cs = track.cell;
                let a = self.cars[i].active.as_mut().unwrap();
                a.hit |= fb.box_contact;
                let contact_now = fb.box_contact;
                if contact_now && a.tick_hit.is_none() {
                    a.tick_hit = Some(tick - 1);
                }
                if fb.box_front && a.tick_seen.is_none() {
                    a.tick_seen = Some(tick - 1);
                }
                if a.latency.is_none() && tick > a.tick_appear {
                    let c = fb.cmd;
                    if (c[1] - a.base_cmd[1]).abs() >= 0.15
                        || c[2] - a.base_cmd[2] >= 0.2
                        || a.base_cmd[0] - c[0] >= 0.3
                    {
                        a.latency = Some(tick - 1 - a.tick_appear);
                    }
                }
                a.v_min = a.v_min.min(speed);
                a.v_out = speed;
                // clearance: car centre to the box rectangle
                let (x0, z0) = (a.cells[0] as f32 * cs - cs * 0.5, a.cells[1] as f32 * cs - cs * 0.5);
                let (x1, z1) = (a.cells[2] as f32 * cs + cs * 0.5, a.cells[3] as f32 * cs + cs * 0.5);
                let dx = (x0 - pos[0]).max(pos[0] - x1).max(0.0);
                let dz = (z0 - pos[1]).max(pos[1] - z1).max(0.0);
                let centre_dist = (dx * dx + dz * dz).sqrt();
                a.min_clear = a.min_clear.min(centre_dist);
                if contact_now {
                    self.contact_checks.push((i, centre_dist));
                }
                let outcome = if !alive {
                    Some(if a.hit { "hit" } else { "died" })
                } else if prog > a.far_prog + PASS_MARGIN_M {
                    Some(if a.hit { "hit" } else { "dodged" })
                } else if tick - a.tick_appear >= LIFETIME_TICKS as usize {
                    Some(if a.hit {
                        "hit"
                    } else if a.v_min < 0.5 {
                        "stopped"
                    } else {
                        "expired"
                    })
                } else {
                    None
                };
                if let Some(o) = outcome {
                    self.close(i, tick, o);
                    // events passed while the box was active are not fired late
                    let sched = self.schedule.as_mut().unwrap();
                    let c = &mut self.cars[i];
                    while sched.event(c.next_j).0 + c.postpone < c.prog {
                        c.next_j += 1;
                        c.postpone = 0.0;
                        self.counts.missed_busy += 1;
                    }
                }
            }
            // a new event
            if self.cars[i].active.is_none() && alive {
                let (sj, tj) = self.schedule.as_mut().unwrap().event(self.cars[i].next_j);
                let d = (speed * tj).clamp(D_MIN_M, D_MAX_M);
                let c = &self.cars[i];
                if c.prog + f64::from(d) >= sj + c.postpone {
                    let j = c.next_j;
                    // The box goes where the car is heading (its own path, constant yaw
                    // rate), postponed 6 m at a time when that point is not road.
                    let q = predicted_point(pos, fwd, yaw_rate, speed, d);
                    let lateral = track
                        .line
                        .project_at(bevy::math::Vec2::new(q[0], q[1]))
                        .map_or(lateral, |pr| track.line.lateral_offset_from(&pr, bevy::math::Vec2::new(q[0], q[1])));
                    // Straight-ahead gate: the prediction is reliable only where neither the
                    // car (yaw rate) nor the track (line heading over [s, s+d]) turns much.
                    let turn_car = (f64::from(yaw_rate) / f64::from(speed.max(0.5)) * f64::from(d)).abs();
                    let (_, n0) = track.at_arc(s);
                    let (_, n1) = track.at_arc(s + d);
                    let turn_line = f64::from((n0[0] * n1[0] + n0[1] * n1[1]).clamp(-1.0, 1.0)).acos();
                    let straight = turn_car < MAX_TURN_RAD && turn_line < MAX_TURN_RAD;
                    let placed = if straight { place_at_point(track, q, self.cfg.size_cells) } else { None };
                    // Arc of the box centre on the line (for "passed"), relative to the car.
                    let box_ahead = |pl: &Placement| -> f64 {
                        let cx = (pl.cells[0] + pl.cells[2]) as f32 * 0.5 * track.cell;
                        let cz = (pl.cells[1] + pl.cells[3]) as f32 * 0.5 * track.cell;
                        let sb = track.arc_of([cx, cz]).map_or(s + d, |a| a.0);
                        let mut ds = f64::from(sb) - f64::from(s);
                        if ds < -total * 0.5 {
                            ds += total;
                        } else if ds > total * 0.5 {
                            ds -= total;
                        }
                        ds
                    };
                    match placed {
                        Some(pl) => {
                            let ahead = box_ahead(&pl);
                            let hb = self.cfg.size_cells as f32 * track.cell * 0.5;
                            let (side, sname) = if pl.free_left >= pl.free_right { (1.0f32, "left") } else { (-1.0, "right") };
                            let shift = (hb + CAR_HALF_WIDTH_M) + side * (pl.center_offset - lateral);
                            let shift = shift.max(0.0);
                            let room = d - hb - CAR_HALF_LENGTH_M;
                            let stop = speed * speed / (2.0 * self.brake_decel) + speed / 64.0;
                            let dodge_t = 0.1 + (2.0 * shift / 9.4).sqrt();
                            let a = Active {
                                j,
                                cells: pl.cells,
                                far_prog: c.prog + ahead + f64::from(hb),
                                tick_appear: tick,
                                d,
                                t_warn: tj,
                                v_in: speed,
                                v_min: speed,
                                v_out: speed,
                                shift_m: shift,
                                brake_ok: stop <= room,
                                dodge_ok: speed * dodge_t <= d - hb,
                                gap_side: sname,
                                base_cmd: fb.cmd,
                                latency: None,
                                tick_seen: None,
                                hit: false,
                                tick_hit: None,
                                min_clear: f32::INFINITY,
                                postponed_m: c.postpone,
                                rect_m: [
                                    (pl.cells[0] as f32 - 0.5) * track.cell,
                                    (pl.cells[1] as f32 - 0.5) * track.cell,
                                    (pl.cells[2] as f32 + 0.5) * track.cell,
                                    (pl.cells[3] as f32 + 0.5) * track.cell,
                                ],
                            };
                            let c = &mut self.cars[i];
                            c.active = Some(a);
                            c.next_j += 1;
                            c.postpone = 0.0;
                            self.counts.fired += 1;
                        }
                        None => {
                            let c = &mut self.cars[i];
                            c.postpone += POSTPONE_STEP_M;
                            if c.postpone > POSTPONE_MAX_M {
                                c.next_j += 1;
                                c.postpone = 0.0;
                                self.skip(i, j, tick, "no straight stretch with road cells and a 6 m gap within 240 m");
                            }
                        }
                    }
                }
            }
            if !alive && self.cars[i].active.is_some() {
                let o = if self.cars[i].active.as_ref().unwrap().hit { "hit" } else { "died" };
                self.close(i, tick, o);
            }
            self.boxes[i] = self.cars[i].active.as_ref().map_or(NO_BOX, |a| a.cells);
        }
        self.feedback = vec![CarFeedback::default(); n];
    }

    /// End of an evaluation pass: every box still active gets its line, `hit` when it was
    /// already hit, else `unfinished`.
    pub fn finish(&mut self, tick: usize) {
        for i in 0..self.cars.len() {
            if let Some(a) = self.cars[i].active.as_ref() {
                let o = if a.hit { "hit" } else { "unfinished" };
                self.close(i, tick, o);
            }
        }
        self.flush();
    }

    /// Box of car `i` for the host mirrors (`None` = no box).
    pub fn box_of(&self, i: usize) -> Option<[i32; 4]> {
        self.boxes.get(i).copied().filter(|b| b[2] >= b[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::Vec2;

    fn straight_track(width_cells: i32) -> (RacingLine, Vec<u32>, usize) {
        // A long straight corridor along +x in a 200×200 grid: road rows z in
        // [100 - w/2, 100 + w/2), walls around.
        let size = 200usize;
        let mut grid = vec![2u32; size * size];
        let z0 = 100 - width_cells / 2;
        for z in z0..z0 + width_cells {
            for x in 2..198 {
                grid[z as usize * size + x] = 1;
            }
        }
        let zc = (z0 as f32 + (width_cells as f32 - 1.0) * 0.5) * 3.0;
        let pts: Vec<Vec2> = (0..=60).map(|k| Vec2::new(15.0 + k as f32 * 9.5, zc)).collect();
        let mut closed = pts.clone();
        closed.extend(pts.iter().rev().skip(1).cloned());
        let line = RacingLine::from_centerline(&closed, width_cells as f32 * 3.0);
        (line, grid, size)
    }

    #[test]
    fn predicted_point_follows_the_current_arc() {
        assert_eq!(predicted_point([1.0, 2.0], [1.0, 0.0], 0.0, 20.0, 30.0), [31.0, 2.0]);
        // yaw rate +0.5 rad/s at 10 m/s: radius 20 m; heading grows from +x toward +z,
        // so the centre is at (0, 20) for a car at the origin.
        for d in [5.0f32, 15.0, 31.4] {
            let q = predicted_point([0.0, 0.0], [1.0, 0.0], 0.5, 10.0, d);
            let r = (q[0] * q[0] + (q[1] - 20.0) * (q[1] - 20.0)).sqrt();
            assert!((r - 20.0).abs() < 1e-3 && q[1] > 0.0, "d {d} q {q:?}");
        }
    }

    #[test]
    fn schedule_is_shared_and_independent_of_the_population() {
        let cfg = ObstacleConfig::default();
        let mut a = Schedule::new(&cfg, 7, 3);
        let mut b = Schedule::new(&cfg, 7, 3);
        let (s0, _) = b.event(0);
        assert!(s0 >= 150.0 && s0 <= 450.0, "{s0}");
        for j in (0..20).rev() {
            assert_eq!(a.event(j), b.event(j));
        }
        let mut prev = 150.0 - cfg.spacing_m;
        for j in 0..20 {
            let (s, t) = a.event(j);
            assert!(s - prev >= 450.0 && s - prev <= 750.0);
            assert!((1.0..=1.5).contains(&t));
            prev = s;
        }
        let mut c = Schedule::new(&cfg, 7, 4);
        assert_ne!(a.event(0), c.event(0));
        let huge = ObstacleConfig { spacing_m: 1e9, ..cfg };
        assert!(Schedule::new(&huge, 7, 3).event(0).0 > 1e6);
    }

    #[test]
    fn placement_on_widths_16_and_28_keeps_a_6m_gap() {
        for w in [6, 10] {
            // 6 cells = 18 m (the 16 m class), 10 cells = 30 m (the 28 m class)
            let (line, grid, size) = straight_track(w);
            let t = Track { line: &line, grid: &grid, size, cell: 3.0 };
            for lat in [-6.0f32, -3.0, 0.0, 2.5, 6.0] {
                let pl = place(&t, 200.0, lat, 2).expect("placement");
                for x in pl.cells[0]..=pl.cells[2] {
                    for z in pl.cells[1]..=pl.cells[3] {
                        assert_eq!(grid[z as usize * size + x as usize], 1);
                    }
                }
                assert!(pl.free_left >= 2 || pl.free_right >= 2, "w {w} lat {lat} {pl:?}");
                assert_eq!(pl.cells[2] - pl.cells[0], 1);
            }
        }
        // A corridor too narrow for a 6 m gap next to a 2-cell box: postponed.
        let (line, grid, size) = straight_track(3);
        let t = Track { line: &line, grid: &grid, size, cell: 3.0 };
        assert!(place(&t, 200.0, 0.0, 2).is_none());
    }

    #[test]
    fn a_car_driving_straight_gets_boxes_on_its_lane_and_hits_them_when_blind() {
        let (line, grid, size) = straight_track(8);
        let t = Track { line: &line, grid: &grid, size, cell: 3.0 };
        let mut o = Obstacles::new(ObstacleConfig { spacing_m: 120.0, ..Default::default() }, None);
        let mut st = CarIn { pos: [0.0, 0.0], fwd: [1.0, 0.0], yaw_rate: 0.0, speed: 20.0, alive: true };
        let z = line.points[0].y;
        let mut fired_ticks = Vec::new();
        for tick in 0..1500 {
            st.pos = [20.0 + tick as f32 * 20.0 / 64.0, z];
            if st.pos[0] > 540.0 {
                break;
            }
            let before = o.counts.fired;
            o.step(tick, std::slice::from_ref(&st), &t);
            if o.counts.fired > before {
                fired_ticks.push(tick);
                let b = o.boxes[0];
                // box on the car's lane, ahead by d in [10, 45] m
                let cx = (b[0] + b[2]) as f32 * 0.5 * 3.0;
                let ahead = cx - st.pos[0];
                assert!((10.0 - 3.0..=45.0 + 3.0).contains(&ahead), "ahead {ahead}");
                assert!((b[1] as f32 * 3.0 - 3.0..=b[3] as f32 * 3.0 + 3.0).contains(&z));
            }
            // a blind car keeps its lane: contact when its centre enters the box
            let b = o.boxes[0];
            let c = [(st.pos[0] / 3.0).round() as i32, (z / 3.0).round() as i32];
            o.feedback[0].box_contact = b[2] >= b[0] && c[0] >= b[0] && c[0] <= b[2] && c[1] >= b[1] && c[1] <= b[3];
        }
        assert!(o.counts.fired >= 2, "{}", o.summary());
        assert_eq!(o.counts.hit, o.counts.fired - u64::from(o.cars[0].active.is_some()), "{}", o.summary());
    }

    #[test]
    fn every_appearance_gets_one_outcome_and_contacts_are_checked() {
        let (line, grid, size) = straight_track(8);
        let t = Track { line: &line, grid: &grid, size, cell: 3.0 };
        let mut o = Obstacles::new(ObstacleConfig { spacing_m: 120.0, ..Default::default() }, None);
        let z = line.points[0].y;
        let mut st = CarIn { pos: [20.0, z], fwd: [1.0, 0.0], yaw_rate: 0.0, speed: 20.0, alive: true };
        let mut tick = 0;
        while o.counts.fired == 0 {
            st.pos[0] = 20.0 + tick as f32 * 20.0 / 64.0;
            o.step(tick, std::slice::from_ref(&st), &t);
            tick += 1;
        }
        let b = o.box_of(0).expect("active box");
        // a contact reported far from the box is recorded with its distance
        o.feedback[0].box_contact = true;
        o.step(tick, std::slice::from_ref(&st), &t);
        assert_eq!(o.contact_checks.len(), 1);
        assert!(o.contact_checks[0].1 > CONTACT_TOL_M, "{:?} box {b:?}", o.contact_checks);
        // the pass ends with the box still active: one `hit` line (it was touched)
        o.finish(tick + 1);
        assert_eq!(o.counts.hit + o.counts.unfinished, o.counts.fired);
        assert!(o.cars[0].active.is_none());
        // a new pass at tick 0 starts clean
        o.step(0, std::slice::from_ref(&st), &t);
        assert!(o.box_of(0).is_none());
    }
}
