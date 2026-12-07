//! `--piece-stats` (#292): per piece TYPE of a challenge / drill track, how the champion
//! and the population drive it — the measurement behind "how much training per curve
//! type".
//!
//! v3 (review-v2 H-A) — WHERE the car is comes from a LOCAL waypoint search, not from
//! the global progress projection. The global projection (`get_track_progress`, nearest
//! segment of the whole lap) jumps from the entry leg to the exit leg of a tight corner
//! when the car sits near the apex: at a 120 deg V at width 28 that jump passed 30 m and
//! the whole V vanished from the counts (v2 resync). Here each car keeps its own
//! nearest-waypoint index and searches only +-4 waypoints around it every tick (the
//! training loop's `wp_near` rule, `main.rs` centring block), from a global nearest
//! waypoint at birth. The index can move at most 4 waypoints per tick and every drilled
//! piece has at least 5 (arcs are sampled every <= 3 m), so a piece can no longer be
//! skipped: the car passes through its waypoint range.
//!
//! - The waypoint index is unwrapped along the laps; its maximum `hi` is the FRONTIER
//!   (a forward ratchet). Interval of a waypoint j (0 < j <= n): the interval with
//!   `first_wp < j <= last_wp`; waypoint 0 (= the closing one) opens interval 0.
//! - ENTRY: the frontier moves into an interval. When one tick moves it over a whole
//!   interval (possible only for intervals of <= 3 waypoints: short connectors), that
//!   interval is entered and exited and gets `cuts += 1` (0 ticks, no speed).
//! - Backward moves and wobble never create entries (ratchet = hysteresis).
//! - EXIT / COMPLETION: the frontier leaves an interval forward; completion = exit of
//!   an ENTERED interval (not the birth one) with no stall while it was the frontier.
//! - STALL: `STALL_TICKS` consecutive alive ticks below `STALL_SPEED_MS`, not reset by
//!   interval changes; booked where the car IS (its current waypoint's interval), and
//!   it marks the frontier interval as not completed.
//! - ticks / metres / mean speed: booked where the car IS (current interval).
//! - DEATH: booked where the car IS when its life runs out.
//! - LAPS (K1): the game's own lap count (`voltas_reais`, ordered sectors), handed in at
//!   each lap close (`on_lap`, inside the training loop's `life_left > 0` guard, so a
//!   lap is always closed alive); per car the laps, whether it was dead at the end of
//!   the generation, the first tick with `K1_LAPS` laps, and the first tick at which it
//!   had driven `K1_DISTANCE_M` metres alive (odometer; distance-normalised K1 measure).
//!
//! Pure host bookkeeping: no GPU, no change to anything the run computes.

use universe::challenge_track::pieces::Interval;

pub const TICK_HZ: f64 = 64.0;
pub const STALL_SPEED_MS: f64 = 1.0;
pub const STALL_TICKS: u32 = 128;
/// Laps for the K1 measure ("first tick with 3 laps").
pub const K1_LAPS: u32 = 3;
/// Distance for the distance-normalised K1 measure (3 x 800 m).
pub const K1_DISTANCE_M: f64 = 2400.0;
/// Local search half-window (waypoints), the training loop's `wp_near` rule.
pub const SEARCH_HALF: usize = 4;

#[derive(Clone, Copy, Default)]
struct Counters {
    entries: u32,
    exits: u32,
    completions: u32,
    cuts: u32,
    stalls: u32,
    deaths: u32,
    ticks: u64,
    metres: f64,
}

#[derive(Clone, Copy)]
enum End {
    Dead(usize),
    Stuck(usize),
    Running(usize),
}

#[derive(Clone)]
struct Car {
    /// nearest waypoint index (0..wps.len(), like `wp_near`)
    near: usize,
    /// unwrapped waypoint index and its maximum
    u: i64,
    hi: i64,
    /// frontier as a global interval id: lap * n_intervals + interval
    front: i64,
    entered: bool,
    stalled: bool,
    stall_run: u32,
    dead: bool,
    end: Option<End>,
    laps: u32,
    tick_k1: Option<u32>,
    odometer: f64,
    tick_dist: Option<u32>,
}

pub struct PieceStats {
    pub seed: u64,
    pub lap_m: f64,
    ivs: Vec<Interval>,
    /// waypoints (x, z), closed list (last == first)
    wps: Vec<[f32; 2]>,
    /// interval of each distinct waypoint 0..m (m = wps.len() - 1)
    wp_iv: Vec<usize>,
    cars: Vec<Car>,
    counts: Vec<Vec<Counters>>,
}

impl PieceStats {
    /// `wps` = the world's waypoints (x, z), closed; `start[i]` = each car's (x, z)
    /// before the first tick.
    pub fn new(seed: u64, lap_m: f64, ivs: Vec<Interval>, wps: Vec<[f32; 2]>, start: &[[f32; 2]]) -> Self {
        let m = wps.len().saturating_sub(1).max(1);
        let mut wp_iv = vec![0usize; m];
        for (j, slot) in wp_iv.iter_mut().enumerate().skip(1) {
            *slot = ivs
                .iter()
                .position(|iv| iv.first_wp < j && j <= iv.last_wp)
                .unwrap_or(ivs.len() - 1);
        }
        let mut ps = PieceStats {
            seed,
            lap_m,
            counts: vec![vec![Counters::default(); ivs.len()]; start.len()],
            ivs,
            wps,
            wp_iv,
            cars: Vec::new(),
        };
        ps.cars = start.iter().map(|p| ps.fresh(*p)).collect();
        ps
    }

    fn m(&self) -> usize {
        self.wps.len().saturating_sub(1).max(1)
    }

    fn dist2(&self, k: usize, p: [f32; 2]) -> f32 {
        let (dx, dz) = (self.wps[k][0] - p[0], self.wps[k][1] - p[1]);
        dx * dx + dz * dz
    }

    fn fresh(&self, p: [f32; 2]) -> Car {
        // global nearest waypoint at birth (the first index wins a tie, as in the search)
        let mut near = 0;
        for k in 0..self.wps.len() {
            if self.dist2(k, p) < self.dist2(near, p) {
                near = k;
            }
        }
        let j = (near % self.m()) as i64;
        Car {
            near,
            u: j,
            hi: j,
            front: self.wp_iv[j as usize] as i64,
            entered: false,
            stalled: false,
            stall_run: 0,
            dead: false,
            end: None,
            laps: 0,
            tick_k1: None,
            odometer: 0.0,
            tick_dist: None,
        }
    }

    pub fn intervals(&self) -> &[Interval] {
        &self.ivs
    }

    /// Global interval id (lap * n + interval) of an unwrapped waypoint index.
    fn global_id(&self, u: i64) -> i64 {
        let m = self.m() as i64;
        let lap = u.div_euclid(m);
        lap * self.ivs.len() as i64 + self.wp_iv[u.rem_euclid(m) as usize] as i64
    }

    fn here(&self, i: usize) -> usize {
        self.wp_iv[self.cars[i].near % self.m()]
    }

    /// One alive tick of car `i`: its position (x, z) after the step, the odometer step
    /// (m) and the generation tick (0-based).
    pub fn on_tick(&mut self, i: usize, pos: [f32; 2], step_m: f64, tick: u32) {
        if self.cars[i].dead {
            return;
        }
        let n = self.ivs.len() as i64;
        let nw = self.wps.len();
        let m = self.m() as i64;
        // local search, same rule as the training loop's `wp_near`
        let old = self.cars[i].near;
        let mut best = old;
        let mut best_d = f32::MAX;
        for off in 0..2 * SEARCH_HALF + 1 {
            let idx = (old + nw + off - SEARCH_HALF) % nw;
            let d = self.dist2(idx, pos);
            if d < best_d {
                best_d = d;
                best = idx;
            }
        }
        // unwrapped step in distinct-waypoint units
        let (a, b) = ((old as i64) % m, (best as i64) % m);
        let mut d = b - a;
        if d > m / 2 {
            d -= m;
        } else if d < -m / 2 {
            d += m;
        }
        let car_u = self.cars[i].u + d;
        let target = if car_u > self.cars[i].hi { self.global_id(car_u) } else { self.cars[i].front };
        {
            let car = &mut self.cars[i];
            car.near = best;
            car.u = car_u;
            if car_u > car.hi {
                car.hi = car_u;
            }
            let c = &mut self.counts[i];
            while car.front < target {
                let from = car.front.rem_euclid(n) as usize;
                c[from].exits += 1;
                if car.entered && !car.stalled {
                    c[from].completions += 1;
                }
                car.front += 1;
                let to = car.front.rem_euclid(n) as usize;
                c[to].entries += 1;
                if car.front < target {
                    // entered and left within this tick: a whole interval cut over
                    c[to].cuts += 1;
                }
                car.entered = true;
                car.stalled = car.stall_run >= STALL_TICKS;
            }
        }
        let here = self.here(i);
        let car = &mut self.cars[i];
        let cnt = &mut self.counts[i][here];
        cnt.ticks += 1;
        cnt.metres += step_m;
        car.odometer += step_m;
        if car.tick_dist.is_none() && car.odometer >= K1_DISTANCE_M {
            car.tick_dist = Some(tick);
        }
        if step_m * TICK_HZ < STALL_SPEED_MS {
            car.stall_run += 1;
            if car.stall_run == STALL_TICKS {
                car.stalled = true;
                cnt.stalls += 1;
            }
        } else {
            car.stall_run = 0;
        }
    }

    /// Car `i` closed a lap (the game's count, `voltas_reais`) at tick `tick` (0-based
    /// tick of the generation); `laps` = its lap count after the close.
    pub fn on_lap(&mut self, i: usize, tick: u32, laps: u32) {
        let car = &mut self.cars[i];
        if car.dead {
            return;
        }
        car.laps = laps;
        if laps >= K1_LAPS && car.tick_k1.is_none() {
            car.tick_k1 = Some(tick);
        }
    }

    /// Car `i` is dead this tick (idempotent: counted once, where the car is).
    pub fn mark_dead(&mut self, i: usize) {
        if self.cars[i].dead {
            return;
        }
        let k = self.here(i);
        let car = &mut self.cars[i];
        car.dead = true;
        car.end = Some(End::Dead(k));
        self.counts[i][k].deaths += 1;
    }

    /// A respawned slot (ecology births) starts over at position `pos`.
    pub fn reset_car(&mut self, i: usize, pos: [f32; 2]) {
        self.cars[i] = self.fresh(pos);
        self.counts[i] = vec![Counters::default(); self.ivs.len()];
    }

    fn end_of(&self, i: usize) -> End {
        let car = &self.cars[i];
        let k = self.here(i);
        car.end.unwrap_or(if car.stall_run >= STALL_TICKS {
            End::Stuck(k)
        } else {
            End::Running(k)
        })
    }

    /// Piece types in first-appearance order along the lap (CONN last).
    fn types(&self) -> Vec<&'static str> {
        let mut t: Vec<&'static str> = Vec::new();
        for iv in &self.ivs {
            if iv.kind != "CONN" && !t.contains(&iv.kind) {
                t.push(iv.kind);
            }
        }
        t.push("CONN");
        t
    }

    fn add(a: &mut Counters, c: &Counters) {
        a.entries += c.entries;
        a.exits += c.exits;
        a.completions += c.completions;
        a.cuts += c.cuts;
        a.stalls += c.stalls;
        a.deaths += c.deaths;
        a.ticks += c.ticks;
        a.metres += c.metres;
    }

    fn sum_type(&self, i: usize, kind: &str) -> Counters {
        let mut s = Counters::default();
        for (k, iv) in self.ivs.iter().enumerate() {
            if iv.kind == kind {
                Self::add(&mut s, &self.counts[i][k]);
            }
        }
        s
    }

    /// The per-generation JSON and a one-line log summary. `champion` = the slot the
    /// run saves as `evolve_best` (argmax of the selection score).
    pub fn report(&self, generation: usize, champion: usize) -> (serde_json::Value, String) {
        let n = self.cars.len();
        let speed = |c: &Counters| (c.ticks > 0).then(|| c.metres / c.ticks as f64 * TICK_HZ);
        let counters_json = |c: &Counters| {
            serde_json::json!({
                "entries": c.entries, "completions": c.completions, "exits": c.exits,
                "cuts": c.cuts, "stalls": c.stalls, "deaths": c.deaths, "ticks": c.ticks,
                "metres": c.metres, "mean_speed_ms": speed(c),
            })
        };
        let median = |mut v: Vec<f64>| -> Option<f64> {
            if v.is_empty() {
                return None;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = v.len() / 2;
            Some(if v.len() % 2 == 1 { v[m] } else { 0.5 * (v[m - 1] + v[m]) })
        };
        let mut by_type = serde_json::Map::new();
        let mut log = Vec::new();
        for kind in self.types() {
            let per: Vec<Counters> = (0..n).map(|i| self.sum_type(i, kind)).collect();
            let copies = self.ivs.iter().filter(|iv| iv.kind == kind).count();
            let length: f64 = self
                .ivs
                .iter()
                .filter(|iv| iv.kind == kind)
                .map(|iv| (iv.end_m - iv.start_m) as f64)
                .sum();
            let champ = per[champion];
            let mut total = Counters::default();
            for c in &per {
                Self::add(&mut total, c);
            }
            let speeds: Vec<f64> = per.iter().filter_map(speed).collect();
            by_type.insert(
                kind.to_string(),
                serde_json::json!({
                    "copies_per_lap": copies,
                    "metres_per_lap": length,
                    "share_of_lap": length / self.lap_m,
                    "champion": counters_json(&champ),
                    "population_median": {
                        "entries": median(per.iter().map(|c| c.entries as f64).collect()),
                        "completions": median(per.iter().map(|c| c.completions as f64).collect()),
                        "mean_speed_ms": median(speeds),
                        "cars_with_ticks_in_type": per.iter().filter(|c| c.ticks > 0).count(),
                    },
                    "population_total": counters_json(&total),
                }),
            );
            if kind != "CONN" {
                log.push(format!(
                    "{kind} {}/{} {}",
                    champ.completions,
                    champ.entries,
                    speed(&champ).map_or("-".into(), |v| format!("{v:.1}m/s"))
                ));
            }
        }
        // where cars end
        let mut ends: std::collections::BTreeMap<(String, String, usize), u32> = Default::default();
        for i in 0..n {
            let (what, k) = match self.end_of(i) {
                End::Dead(k) => ("dead", k),
                End::Stuck(k) => ("stuck", k),
                End::Running(k) => ("running", k),
            };
            *ends
                .entry((what.to_string(), self.ivs[k].kind.to_string(), k))
                .or_default() += 1;
        }
        let ends_json: Vec<serde_json::Value> = ends
            .iter()
            .map(|((what, kind, k), count)| {
                serde_json::json!({"end": what, "kind": kind, "interval": k,
                    "piece": self.ivs[*k].piece, "count": count})
            })
            .collect();
        let champ_end = match self.end_of(champion) {
            End::Dead(k) => ("dead", k),
            End::Stuck(k) => ("stuck", k),
            End::Running(k) => ("running", k),
        };
        let per_interval: Vec<serde_json::Value> = self
            .ivs
            .iter()
            .enumerate()
            .map(|(k, iv)| {
                let c = &self.counts[champion][k];
                serde_json::json!({
                    "interval": k, "kind": iv.kind, "piece": iv.piece,
                    "champion": counters_json(c),
                    "population_entries": (0..n).map(|i| self.counts[i][k].entries).sum::<u32>(),
                    "population_completions": (0..n).map(|i| self.counts[i][k].completions).sum::<u32>(),
                    "population_cuts": (0..n).map(|i| self.counts[i][k].cuts).sum::<u32>(),
                    "population_deaths": (0..n).map(|i| self.counts[i][k].deaths).sum::<u32>(),
                })
            })
            .collect();
        // K1 laps: the game's lap count, per car
        let laps: Vec<u32> = self.cars.iter().map(|c| c.laps).collect();
        let k1: Vec<u32> = self.cars.iter().filter_map(|c| c.tick_k1).collect();
        let kd: Vec<u32> = self.cars.iter().filter_map(|c| c.tick_dist).collect();
        let k1_alive = self.cars.iter().filter(|c| c.tick_k1.is_some() && !c.dead).count();
        let champ_car = &self.cars[champion];
        let laps_json = serde_json::json!({
            "rule": format!("laps = the game's own lap count (sectors in order, voltas_reais), \
                closed only while the car is alive; first_tick_{K1_LAPS}_laps = generation tick \
                (0-based) of its {K1_LAPS}rd lap; first_tick_{K1_DISTANCE_M:.0}_m = tick at which \
                its odometer (alive ticks only) reached {K1_DISTANCE_M:.0} m; died / alive_at_end \
                = life ran out before the LAST tick of the generation (a car whose life ends on the \
                last tick counts as alive)"),
            "lap_m": self.lap_m,
            "champion": {"laps": champ_car.laps, "died": champ_car.dead,
                "first_tick_3_laps": champ_car.tick_k1,
                "first_tick_2400_m": champ_car.tick_dist,
                "odometer_m": champ_car.odometer},
            "population": {
                "cars_ge_1_lap": laps.iter().filter(|l| **l >= 1).count(),
                "cars_ge_3_laps": k1.len(),
                "cars_ge_3_laps_alive_at_end": k1_alive,
                "first_tick_3_laps_min": k1.iter().min(),
                "first_tick_3_laps_median": median(k1.iter().map(|t| *t as f64).collect()),
                "cars_ge_2400_m": kd.len(),
                "first_tick_2400_m_min": kd.iter().min(),
                "first_tick_2400_m_median": median(kd.iter().map(|t| *t as f64).collect()),
            },
            "per_car_laps": laps,
            "per_car_died": self.cars.iter().map(|c| c.dead).collect::<Vec<_>>(),
            "per_car_first_tick_3_laps": self.cars.iter().map(|c| c.tick_k1).collect::<Vec<_>>(),
            "per_car_first_tick_2400_m": self.cars.iter().map(|c| c.tick_dist).collect::<Vec<_>>(),
        });
        let json = serde_json::json!({
            "schema_version": 3,
            "generation": generation,
            "seed": self.seed,
            "lap_m": self.lap_m,
            "cars": n,
            "champion_slot": champion,
            "rules": {
                "location": format!("per car a local nearest-waypoint search (+-{SEARCH_HALF} waypoints per tick, the training loop's wp_near rule; global nearest at birth); never the global progress projection"),
                "frontier": "maximum unwrapped waypoint index along the laps (forward ratchet); its interval is the frontier",
                "entry": "the frontier moves into an interval; an interval crossed whole within one tick is entered, exited and counted in `cuts` (0 ticks)",
                "hysteresis": "backward moves and wobble never create entries",
                "completion": "forward exit of an entered interval with no stall while it was the frontier",
                "stall": format!("{STALL_TICKS} consecutive alive ticks below {STALL_SPEED_MS} m/s, not reset by interval changes; booked where the car is"),
                "ticks_metres_deaths": "booked where the car is (interval of its current waypoint)",
                "tick_hz": TICK_HZ,
                "source": "training pass of the generation (not the --tracks-per-gen re-evaluation)",
            },
            "laps": laps_json,
            "by_type": by_type,
            "per_interval": per_interval,
            "ends": ends_json,
            "champion_end": {"end": champ_end.0, "kind": self.ivs[champ_end.1].kind,
                "interval": champ_end.1, "piece": self.ivs[champ_end.1].piece},
        });
        let line = format!(
            "[pieces] gen {generation:4} champion (completed/entered, speed): {} · ends {}@{}{} · laps {}{}{} · pop >=3 laps {}/{n} · pop >=2400 m {}/{n}",
            log.join(" | "),
            champ_end.0,
            self.ivs[champ_end.1].kind,
            self.ivs[champ_end.1].piece.map_or(String::new(), |p| format!("#{p}")),
            champ_car.laps,
            champ_car.tick_k1.map_or(String::new(), |t| format!(" ({K1_LAPS} at tick {t})")),
            champ_car.tick_dist.map_or(String::new(), |t| format!(" (2400 m at tick {t})")),
            k1.len(),
            kd.len()
        );
        (json, line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed loop (metres, x/z): start straight along +x (wps 0..3), a V-like hairpin
    /// to the left (wps 3..7, apex near (34, 5)), the return straight along -x (wps
    /// 7..10) and a closing bend back to the start (wps 10..12 = 0).
    fn wps() -> Vec<[f32; 2]> {
        vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
            [30.0, 0.0],
            [33.0, 2.0],
            [34.0, 5.0],
            [33.0, 8.0],
            [30.0, 10.0],
            [20.0, 10.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [-5.0, 5.0],
            [0.0, 0.0],
        ]
    }

    fn mk(index: usize, kind: &'static str, piece: Option<usize>, a: usize, b: usize) -> Interval {
        Interval {
            index,
            kind,
            piece,
            hand: 1.0,
            first_wp: a,
            last_wp: b,
            start_m: a as f32,
            end_m: b as f32,
        }
    }

    fn ivs() -> Vec<Interval> {
        vec![
            mk(0, "CONN", None, 0, 3),
            mk(1, "V", Some(1), 3, 7),
            mk(2, "CONN", None, 7, 10),
            mk(3, "L", Some(2), 10, 12),
        ]
    }

    /// Drive the centre line in `k` steps per segment from waypoint `a` to `b`.
    fn drive(ps: &mut PieceStats, i: usize, a: usize, b: usize, k: usize, tick: &mut u32) {
        let w = wps();
        for s in a..b {
            for t in 1..=k {
                let f = t as f32 / k as f32;
                let p = [w[s][0] + (w[s + 1][0] - w[s][0]) * f, w[s][1] + (w[s + 1][1] - w[s][1]) * f];
                ps.on_tick(i, p, 0.5, *tick);
                *tick += 1;
            }
        }
    }

    #[test]
    fn a_full_lap_and_the_wrap_at_the_start_line() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 12, 10, &mut t);
        drive(&mut ps, 0, 0, 4, 10, &mut t);
        let c = &ps.counts[0];
        assert_eq!((c[1].entries, c[1].completions), (2, 1), "V: lap 0 completed, lap 1 entered");
        assert_eq!((c[3].entries, c[3].completions), (1, 1), "L");
        assert_eq!((c[0].entries, c[0].completions, c[0].exits), (1, 1, 2), "start CONN: born, then re-entered");
        assert_eq!(ps.cars[0].front, 4 + 1, "lap 1, the V");
        let (json, line) = ps.report(0, 0);
        assert_eq!(json["by_type"]["V"]["champion"]["entries"], 2);
        assert!(line.contains("V 1/2"), "{line}");
    }

    /// Review-v2 H-A: a car near the apex of the V, cutting straight from the entry leg
    /// to the exit leg. The GLOBAL projection jumps from progress ~25 m (entry leg) to the
    /// exit leg (~ +45 m along the lap: more than 30 m); the local search walks through
    /// the V's waypoints, so the V is entered, completed and the car's ticks are booked.
    #[test]
    fn v_apex_projection_jump_does_not_lose_the_v() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 2, 10, &mut t); // to (20, 0)
        // the cut: (25, 0) -> (27, 5) -> (25, 9.5) -> (22, 10) -> along the exit leg
        for p in [[25.0, 0.0], [27.0, 5.0], [25.0, 9.5], [22.0, 10.0], [18.0, 10.0], [12.0, 10.0]] {
            ps.on_tick(0, p, 2.0, t);
            t += 1;
        }
        let c = &ps.counts[0];
        assert_eq!((c[1].entries, c[1].completions), (1, 1), "the V is entered and completed");
        assert!(c[1].ticks >= 1, "at least one tick booked in the V");
        assert_eq!(c[1].cuts, 0, "not jumped over: the search walks through it");
        assert_eq!((c[2].entries, c[0].completions), (1, 0), "born in CONN 0: exited, not completed");
    }

    /// Review-v2 H-A: a car stuck and dying AT the V apex is booked to the V (the global
    /// projection put it on the connector after it).
    #[test]
    fn death_and_stall_are_booked_where_the_car_is() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 4, 10, &mut t); // into the V
        for k in 0..300 {
            let p = if k % 2 == 0 { [33.6, 5.0] } else { [33.5, 5.1] };
            ps.on_tick(0, p, 0.005, t);
            t += 1;
        }
        ps.mark_dead(0);
        let c = &ps.counts[0];
        assert_eq!((c[1].stalls, c[1].deaths, c[2].deaths), (1, 1, 0));
        let (json, line) = ps.report(0, 0);
        assert_eq!(json["champion_end"]["kind"], "V");
        assert!(line.contains("ends dead@V#1"), "{line}");
    }

    /// Wobble across a boundary is one entry.
    #[test]
    fn wobble_across_a_boundary_is_one_entry() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 3, 10, &mut t); // at waypoint 3 = the V boundary
        for k in 0..40 {
            let p = if k % 2 == 0 { [32.0, 1.4] } else { [28.0, 0.0] };
            ps.on_tick(0, p, 0.3, t);
            t += 1;
        }
        let c = &ps.counts[0];
        assert_eq!((c[1].entries, c[0].exits), (1, 1));
    }

    /// Stall while wobbling: the run is not reset by the boundary, counted once.
    #[test]
    fn stall_while_wobbling_across_a_boundary() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 3, 10, &mut t);
        for k in 0..300 {
            let p = if k % 2 == 0 { [31.6, 1.0] } else { [28.4, 0.0] };
            ps.on_tick(0, p, 0.01, t);
            t += 1;
        }
        let c = &ps.counts[0];
        assert_eq!(c[1].entries, 1);
        assert_eq!(c[0].stalls + c[1].stalls, 1, "one stall, counted once");
        let (json, _) = ps.report(0, 0);
        assert_eq!(json["champion_end"]["end"], "stuck");
        drive(&mut ps, 0, 3, 9, 10, &mut t);
        assert_eq!((ps.counts[0][1].exits, ps.counts[0][1].completions), (1, 0), "stalled V not completed");
    }

    /// A whole short interval crossed in one tick is entered, exited and counted as cut.
    #[test]
    fn an_interval_crossed_within_one_tick_is_a_cut() {
        let ivs = vec![
            mk(0, "CONN", None, 0, 3),
            mk(1, "V", Some(1), 3, 5),
            mk(2, "CONN", None, 5, 12),
        ];
        let mut ps = PieceStats::new(1, 70.0, ivs, wps(), &[[0.0, 0.0]]);
        let mut t = 0;
        drive(&mut ps, 0, 0, 3, 10, &mut t);
        ps.on_tick(0, [33.0, 8.0], 3.0, t); // waypoint 3 -> 6 in one tick
        let c = &ps.counts[0];
        assert_eq!((c[1].entries, c[1].exits, c[1].cuts, c[1].ticks), (1, 1, 1, 0));
        assert_eq!((c[2].entries, c[2].cuts), (1, 0));
    }

    #[test]
    fn laps_distance_and_the_first_tick_with_three_laps() {
        let mut ps = PieceStats::new(1, 70.0, ivs(), wps(), &[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]);
        for (t, l) in [(100, 1), (200, 2), (300, 3), (400, 4)] {
            ps.on_lap(0, t, l);
        }
        ps.on_lap(1, 150, 1);
        ps.on_lap(1, 260, 2);
        ps.on_lap(1, 350, 3);
        ps.mark_dead(1);
        ps.on_lap(1, 999, 4); // dead cars do not close laps
        ps.on_lap(2, 500, 1);
        // car 0 drives 2400 m at 1 m per tick, in place (distance only)
        for t in 0..2500u32 {
            ps.on_tick(0, [0.0, 0.0], 1.0, t);
        }
        let (json, line) = ps.report(0, 0);
        let laps = &json["laps"];
        assert_eq!(laps["champion"]["laps"], 4);
        assert_eq!(laps["champion"]["first_tick_3_laps"], 300);
        assert_eq!(laps["champion"]["first_tick_2400_m"], 2399);
        assert_eq!(laps["champion"]["died"], false);
        assert_eq!(laps["population"]["cars_ge_1_lap"], 3);
        assert_eq!(laps["population"]["cars_ge_3_laps"], 2);
        assert_eq!(laps["population"]["cars_ge_3_laps_alive_at_end"], 1);
        assert_eq!(laps["population"]["cars_ge_2400_m"], 1);
        assert!(line.contains("laps 4 (3 at tick 300) (2400 m at tick 2399)"), "{line}");
    }
}
