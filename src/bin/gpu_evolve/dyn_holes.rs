//! junto-fix G2 — dynamic holes (owner, literal: "colocar buracos dinamicos que surge a cada
//! volta"). Opt-in; with both flags off nothing here runs.
//!
//! How holes exist today: the hole cells are voxels of the world grid (`VoxelType::Hole`),
//! built once per track by the world builder (gauntlet rule: holes/km x `--hole-density`,
//! sites apex / after the bend / anywhere, start-free zone, 45 m spacing, every block cell
//! >= 3.12 m off the axis). ONE grid per scenario is shared by every car: physics (hole
//! physics, kernel B), race sense (rays, material), perception and retina, the GPU race chain
//! (hole contact) and the host mirrors (`grid_cpu`).
//!
//! Design: PER SCENARIO, switched by the leader. A per-car layout would need a per-car grid in
//! every one of those consumers (about ten shaders and their host mirrors); the per-car box of
//! `--obstacles` shows what that costs. Instead the scenario's layout changes when the LEADER
//! (best progress of the live cars) completes a lap (`--holes-per-lap`) or passes a multiple of
//! D metres (`--holes-redraw-every-m D`). A car never sees a hole appear (or disappear) close
//! to it: every cell within `PROTECT_BEHIND_M` behind to `PROTECT_AHEAD_M` ahead (along its travel direction, K4) of ANY live car,
//! measured along the track, keeps its state at the switch. Layout k of a pass is a new draw of
//! the same gauntlet rule, deterministic from (run seed, track seed, k); layout 0 is the
//! world's own, restored at the start of every pass. Only gauntlet-band tracks (they carry
//! holes/km).

use std::collections::HashSet;
use std::io::Write;
use std::sync::atomic::Ordering;

use bevy::math::Vec2;
use universe::world::VoxelWorld;

pub static PER_LAP: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static EVERY_M: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
pub fn on() -> bool {
    PER_LAP.load(Ordering::Relaxed) || EVERY_M.load(Ordering::Relaxed) > 0.0
}

/// Cells this far behind / ahead of a live car, along its TRAVEL direction on the track, keep
/// their state at a switch (junto-fix K4: a car moving backward gets the 40 m on its rear side).
pub const PROTECT_BEHIND_M: f32 = 10.0;
pub const PROTECT_AHEAD_M: f32 = 40.0;
/// K4: how far ahead in time (s) the velocity is followed to tell the travel direction.
const DIRECTION_PROBE_S: f32 = 0.25;

/// K4: -1 when the car at (x, z) with velocity (vx, vz) moves backward along the track, else +1
/// (a stopped car counts as forward, the previous rule).
pub fn travel_sign(world: &VoxelWorld, x: f32, z: f32, vx: f32, vz: f32) -> f32 {
    let lap = world.lap_distance.max(1.0);
    let s0 = world.get_track_progress(x, z);
    let s1 = world.get_track_progress(x + vx * DIRECTION_PROBE_S, z + vz * DIRECTION_PROBE_S);
    let d = (s1 - s0 + lap * 0.5).rem_euclid(lap) - lap * 0.5;
    if d < 0.0 { -1.0 } else { 1.0 }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Rng seed of layout `k` of a track (k >= 1).
pub fn layout_seed(run_seed: u64, track_seed: u64, k: u64) -> u64 {
    splitmix64(splitmix64(track_seed ^ 0x686f_6c65_7364_796e) ^ splitmix64(run_seed.wrapping_add(0x5eed)) ^ splitmix64(k.wrapping_mul(0x9e37)))
}

/// Anchors of layout `k` (k >= 1) on waypoints in cells; empty off the gauntlet band.
pub fn draw(run_seed: u64, track_seed: u64, k: u64, wps_cells: &[Vec2], width_m: f32, density: f32) -> Vec<Vec2> {
    let Some(hpk) = universe::challenge_track::gauntlet::holes::holes_per_km(track_seed) else {
        return Vec::new();
    };
    universe::challenge_track::gauntlet::holes::holes_cells_draw(hpk, layout_seed(run_seed, track_seed, k), wps_cells, width_m, density)
}

/// Layout index the leader's progress asks for.
pub fn wanted(leader_m: f64, lap_m: f64) -> u64 {
    let d = EVERY_M.load(Ordering::Relaxed) as f64;
    let unit = if PER_LAP.load(Ordering::Relaxed) { lap_m } else { d };
    if !(unit > 0.0) || !(leader_m > 0.0) {
        return 0;
    }
    (leader_m / unit).floor() as u64
}

pub struct DynHoles {
    writer: std::io::BufWriter<std::fs::File>,
    pub run_seed: u64,
    orig: std::collections::HashMap<u64, Vec<[i32; 2]>>,
    pub layout: u64,
    prev: HashSet<[i32; 2]>,
    cur: HashSet<[i32; 2]>,
    pub redraws: u64,
    pub hits: u64,
    pub hits_new: u64,
    pub pass: u64,
}

impl DynHoles {
    pub fn new(path: &str, run_seed: u64) -> Self {
        Self {
            writer: std::io::BufWriter::new(std::fs::File::create(path).expect("create dyn_holes.jsonl")),
            run_seed,
            orig: Default::default(),
            layout: 0,
            prev: HashSet::new(),
            cur: HashSet::new(),
            redraws: 0,
            hits: 0,
            hits_new: 0,
            pass: 0,
        }
    }

    /// Start of an evaluation pass on `world`: restore its own layout (layout 0). Returns true
    /// when the grid changed (the caller uploads it with `reload_world`).
    pub fn begin_pass(&mut self, world: &mut VoxelWorld, track_seed: u64, generation: u64, kind: &str) -> bool {
        let now = world.hole_cells();
        let orig = self.orig.entry(track_seed).or_insert_with(|| now.clone()).clone();
        let changed = now != orig;
        if changed {
            world.restore_hole_cells(&orig);
        }
        self.layout = 0;
        self.cur = orig.iter().copied().collect();
        self.prev = self.cur.clone();
        self.pass += 1;
        let line = serde_json::json!({"event":"pass_start","gen":generation,"pass_kind":kind,"track":track_seed,"layout":0,"tick":0,"cells":orig});
        let _ = writeln!(self.writer, "{line}");
        changed
    }

    /// One tick of a pass: switch to the layout the leader asks for. `cars` = (alive, x, z).
    /// Returns true when the grid changed.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, world: &mut VoxelWorld, leader_m: f64, cars: &[(bool, f32, f32, f32, f32)], tick: usize, generation: u64, kind: &str, track_seed: u64, width_m: f32, density: f32) -> bool {
        let k = wanted(leader_m, world.lap_distance as f64);
        if k <= self.layout {
            return false;
        }
        let cell = world.cell_size;
        let wps: Vec<Vec2> = world.waypoints_world.iter().map(|p| *p / cell).collect();
        let anchors = draw(self.run_seed, track_seed, k, &wps, width_m, density);
        let lap = world.lap_distance.max(1.0);
        let arcs: Vec<(f32, f32)> = cars
            .iter()
            .filter(|c| c.0)
            .map(|c| (world.get_track_progress(c.1, c.2), travel_sign(world, c.1, c.2, c.3, c.4)))
            .collect();
        // every cell the switch could touch: current holes and the new blocks
        let mut cand: HashSet<[i32; 2]> = self.cur.clone();
        for a in &anchors {
            let (hx, hy) = (a.x.round() as i32, a.y.round() as i32);
            for d in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                cand.insert([hx + d[0], hy + d[1]]);
            }
        }
        let protected: HashSet<[i32; 2]> = cand
            .into_iter()
            .filter(|c| {
                let s = world.get_track_progress(c[0] as f32 * cell, c[1] as f32 * cell);
                arcs.iter().any(|&(si, sign)| {
                    // distance along the car's travel direction
                    let d = (sign * (s - si)).rem_euclid(lap);
                    d <= PROTECT_AHEAD_M || d >= lap - PROTECT_BEHIND_M
                })
            })
            .collect();
        let (removed, added) = world.relayout_holes(&anchors, |x, z| protected.contains(&[x, z]));
        self.prev = std::mem::take(&mut self.cur);
        let mut cells = world.hole_cells();
        cells.sort();
        self.cur = cells.iter().copied().collect();
        self.layout = k;
        self.redraws += 1;
        let line = serde_json::json!({
            "event":"redraw","gen":generation,"pass_kind":kind,"track":track_seed,"layout":k,"tick":tick,
            "leader_progress_m":leader_m,"removed":removed,"added":added,"protected_cells":protected.len(),
            "anchors":anchors.len(),"cells":cells,
        });
        let _ = writeln!(self.writer, "{line}");
        true
    }

    /// A hole contact of car `car` at (x, z): records whether that hole existed in the previous
    /// layout (a "new" hole the brain could not have memorised).
    pub fn note_hit(&mut self, tick: usize, car: usize, x: f32, z: f32, cell: f32, generation: u64) {
        let c = [(x / cell).round() as i32, (z / cell).round() as i32];
        let in_cur = self.cur.contains(&c);
        let in_prev = self.prev.contains(&c);
        let new_hole = self.layout > 0 && in_cur && !in_prev;
        self.hits += 1;
        if new_hole {
            self.hits_new += 1;
        }
        let line = serde_json::json!({"event":"hit","gen":generation,"tick":tick,"car":car,"cell":c,"layout":self.layout,"in_layout":in_cur,"in_previous_layout":in_prev,"new_hole":new_hole});
        let _ = writeln!(self.writer, "{line}");
    }

    pub fn flush(&mut self) {
        let _ = self.writer.flush();
    }

    pub fn summary(&self) -> String {
        format!("redraws={} hole_hits={} hits_on_holes_new_in_this_layout={} layout={}", self.redraws, self.hits, self.hits_new, self.layout)
    }

    pub fn current_cells(&self) -> &HashSet<[i32; 2]> {
        &self.cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band_seed_and_world() -> (u64, VoxelWorld) {
        let seed = 6165030101u64;
        let w = {
            let _q = universe::world::silence_map_diag();
            VoxelWorld::new(seed, 16.0)
        };
        (seed, w)
    }

    #[test]
    fn draws_are_deterministic_different_per_layout_and_clear_of_the_axis() {
        let (seed, w) = band_seed_and_world();
        let wps: Vec<Vec2> = w.waypoints_world.iter().map(|p| *p / w.cell_size).collect();
        let a1 = draw(7, seed, 1, &wps, 16.0, 2.0);
        let a1b = draw(7, seed, 1, &wps, 16.0, 2.0);
        let a2 = draw(7, seed, 2, &wps, 16.0, 2.0);
        let b1 = draw(8, seed, 1, &wps, 16.0, 2.0);
        assert!(!a1.is_empty());
        assert_eq!(a1, a1b, "same (seeds, layout) -> same layout");
        assert_ne!(a1, a2, "a new layout per lap");
        assert_ne!(a1, b1, "the run seed changes it");
        // never on the axis: every block cell centre >= 3.12 m from the centre line
        let line = &w.waypoints_world;
        let dist = |q: Vec2| -> f32 {
            line.windows(2)
                .map(|s| {
                    let (a, b) = (s[0], s[1]);
                    let ab = b - a;
                    let t = ((q - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    q.distance(a + ab * t)
                })
                .fold(f32::INFINITY, f32::min)
        };
        for layout in [&a1, &a2, &b1] {
            for a in layout.iter() {
                let (hx, hy) = (a.x.round(), a.y.round());
                for d in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                    let c = Vec2::new((hx + d[0]) * w.cell_size, (hy + d[1]) * w.cell_size);
                    assert!(dist(c) >= 1.5 * std::f32::consts::SQRT_2 + 1.0 - 1e-3, "cell {c:?} {}", dist(c));
                }
            }
        }
        // density within +-10 % of holes/km x density x lap, like the static rule
        let hpk = universe::challenge_track::gauntlet::holes::holes_per_km(seed).unwrap() as f32;
        let target = (hpk * 2.0 * w.lap_distance / 1000.0).round();
        for layout in [&a1, &a2, &b1] {
            let n = layout.len() as f32;
            assert!((n - target).abs() <= (0.1 * target).max(1.0), "{n} holes vs target {target}");
        }
    }

    #[test]
    fn a_switch_never_changes_cells_near_a_live_car_and_restores_at_pass_start() {
        let (seed, mut w) = band_seed_and_world();
        let dir = std::env::temp_dir().join(format!("dyn-holes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut d = DynHoles::new(dir.join("d.jsonl").to_str().unwrap(), 7);
        EVERY_M.store(100.0, Ordering::Relaxed);
        let orig = w.hole_cells();
        assert!(!d.begin_pass(&mut w, seed, 0, "train"));
        // a live car at the start; snapshot the cells within its protected zone
        let car = (true, w.start_pos.x, w.start_pos.z, 0.0, 0.0);
        let s0 = w.get_track_progress(car.1, car.2);
        let lap = w.lap_distance;
        let zone = |w: &VoxelWorld| -> Vec<usize> {
            (0..w.grid.len())
                .filter(|&i| {
                    if w.grid[i] != universe::world::VoxelType::Hole {
                        return false;
                    }
                    let (x, z) = ((i % w.size) as f32 * w.cell_size, (i / w.size) as f32 * w.cell_size);
                    let dd = (w.get_track_progress(x, z) - s0).rem_euclid(lap);
                    dd <= PROTECT_AHEAD_M || dd >= lap - PROTECT_BEHIND_M
                })
                .collect()
        };
        let before = zone(&w);
        assert!(d.step(&mut w, 250.0, &[car], 100, 0, "train", seed, 16.0, 2.0));
        assert_eq!(d.layout, 2);
        assert_ne!(w.hole_cells(), orig, "the layout changed");
        assert_eq!(zone(&w), before, "nothing changed near the live car");
        assert!(!d.step(&mut w, 260.0, &[car], 101, 0, "train", seed, 16.0, 2.0), "same layout index: no switch");
        assert!(d.begin_pass(&mut w, seed, 1, "train"));
        assert_eq!(w.hole_cells(), orig, "pass start restores layout 0");
        EVERY_M.store(0.0, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// review-fix (reviewer's own test, taken into the tree by junto-fix K2; review 2 item 7): several live cars spread over the lap,
/// placed where holes are dense; at every switch no cell in [-10 m, +40 m] of ANY live car changes,
/// and dead cars give no protection.
#[cfg(test)]
mod review_tests {
    use super::*;

    #[test]
    fn review_every_live_car_is_protected_at_every_switch() {
        for seed in [6165030101u64, 6125030102, 6105030103] {
            let width = match seed / 10_000_000 % 100 { 16 => 16.0, 12 => 12.0, _ => 10.0 };
            let mut w = {
                let _q = universe::world::silence_map_diag();
                VoxelWorld::new(seed, width)
            };
            let dir = std::env::temp_dir().join(format!("dyn-holes-review-{}-{seed}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mut d = DynHoles::new(dir.join("d.jsonl").to_str().unwrap(), 3);
            EVERY_M.store(50.0, Ordering::Relaxed);
            d.begin_pass(&mut w, seed, 0, "train");
            let lap = w.lap_distance;
            // cars right in front of existing holes: for each hole cell, a car 20 m before it
            let holes = w.hole_cells();
            assert!(!holes.is_empty());
            let wp = w.waypoints_world.clone();
            let arcs = w.waypoint_arcs.clone();
            let pos_at = |s: f32| -> (f32, f32) {
                let s = s.rem_euclid(lap);
                let j = arcs.partition_point(|a| *a <= s).clamp(1, wp.len() - 1) - 1;
                let t = ((s - arcs[j]) / (arcs[j + 1] - arcs[j]).max(1e-6)).clamp(0.0, 1.0);
                let p = wp[j] + (wp[j + 1] - wp[j]) * t;
                (p.x, p.y)
            };
            let mut total_checked = 0usize;
            for k in 1..12u64 {
                let mut cars = Vec::new();
                for (n, h) in holes.iter().enumerate().skip(k as usize).step_by(7).take(6) {
                    let s = w.get_track_progress(h[0] as f32 * w.cell_size, h[1] as f32 * w.cell_size);
                    let (x, z) = pos_at(s - 5.0 - (n % 30) as f32);
                    cars.push((true, x, z, 0.0, 0.0));
                }
                cars.push((false, pos_at(400.0).0, pos_at(400.0).1, 0.0, 0.0)); // a dead car: no protection
                let car_s: Vec<f32> = cars.iter().filter(|c| c.0).map(|c| w.get_track_progress(c.1, c.2)).collect();
                let snapshot: Vec<(usize, universe::world::VoxelType)> = (0..w.grid.len())
                    .filter(|&i| {
                        let (x, z) = ((i % w.size) as f32 * w.cell_size, (i / w.size) as f32 * w.cell_size);
                        let s = w.get_track_progress(x, z);
                        car_s.iter().any(|si| {
                            let dd = (s - si).rem_euclid(lap);
                            dd <= PROTECT_AHEAD_M || dd >= lap - PROTECT_BEHIND_M
                        }) && matches!(w.grid[i], universe::world::VoxelType::Hole | universe::world::VoxelType::Road)
                    })
                    .map(|i| (i, w.grid[i]))
                    .collect();
                let switched = d.step(&mut w, 50.0 * k as f64 + 1.0, &cars, k as usize, 0, "train", seed, width, 2.0);
                assert!(switched, "seed {seed} layout {k}: no switch");
                for (i, v) in &snapshot {
                    assert_eq!(w.grid[*i], *v, "seed {seed} layout {k}: protected cell {i} changed");
                }
                total_checked += snapshot.iter().filter(|(_, v)| *v == universe::world::VoxelType::Hole).count();
            }
            assert!(total_checked > 20, "seed {seed}: protection checked on only {total_checked} hole cells");
            EVERY_M.store(0.0, Ordering::Relaxed);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// junto-fix K4: a car moving BACKWARD along the track is protected 40 m on its rear side (its
/// travel direction) and 10 m on its front side. Cars are placed 20 m past holes, reversing
/// toward them at 5 m/s; the old rule (40 m ahead of the nose only) leaves those holes free to
/// change.
#[cfg(test)]
mod k4_tests {
    use super::*;

    #[test]
    fn k4_a_reversing_car_is_protected_in_its_travel_direction() {
        let mut total_checked = 0usize;
        for seed in [6165030101u64, 6125030102, 6105030103] {
            let width = match seed / 10_000_000 % 100 { 16 => 16.0, 12 => 12.0, _ => 10.0 };
            let mut w = {
                let _q = universe::world::silence_map_diag();
                VoxelWorld::new(seed, width)
            };
            let dir = std::env::temp_dir().join(format!("dyn-holes-k4-{}-{seed}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mut d = DynHoles::new(dir.join("d.jsonl").to_str().unwrap(), 5);
            EVERY_M.store(50.0, Ordering::Relaxed);
            d.begin_pass(&mut w, seed, 0, "train");
            let lap = w.lap_distance;
            let holes = w.hole_cells();
            let wp = w.waypoints_world.clone();
            let arcs = w.waypoint_arcs.clone();
            let pos_at = |s: f32| -> Vec2 {
                let s = s.rem_euclid(lap);
                let j = arcs.partition_point(|a| *a <= s).clamp(1, wp.len() - 1) - 1;
                let t = ((s - arcs[j]) / (arcs[j + 1] - arcs[j]).max(1e-6)).clamp(0.0, 1.0);
                wp[j] + (wp[j + 1] - wp[j]) * t
            };
            for k in 1..12u64 {
                let mut cars = Vec::new();
                for h in holes.iter().skip(k as usize).step_by(7).take(6) {
                    let s = w.get_track_progress(h[0] as f32 * w.cell_size, h[1] as f32 * w.cell_size) + 20.0;
                    let p = pos_at(s);
                    let back = (pos_at(s - 1.0) - p).normalize_or_zero() * 5.0;
                    cars.push((true, p.x, p.y, back.x, back.y));
                }
                let car_s: Vec<f32> = cars.iter().map(|c| w.get_track_progress(c.1, c.2)).collect();
                for (c, si) in cars.iter().zip(&car_s) {
                    assert_eq!(travel_sign(&w, c.1, c.2, c.3, c.4), -1.0, "seed {seed}: car at {si} not seen reversing");
                }
                let snapshot: Vec<(usize, universe::world::VoxelType)> = (0..w.grid.len())
                    .filter(|&i| {
                        let (x, z) = ((i % w.size) as f32 * w.cell_size, (i / w.size) as f32 * w.cell_size);
                        let s = w.get_track_progress(x, z);
                        car_s.iter().any(|si| {
                            let behind = (si - s).rem_euclid(lap); // metres behind the car = ahead in travel
                            (15.0..=PROTECT_AHEAD_M).contains(&behind)
                        }) && matches!(w.grid[i], universe::world::VoxelType::Hole | universe::world::VoxelType::Road)
                    })
                    .map(|i| (i, w.grid[i]))
                    .collect();
                assert!(d.step(&mut w, 50.0 * k as f64 + 1.0, &cars, k as usize, 0, "train", seed, width, 2.0));
                for (i, v) in &snapshot {
                    assert_eq!(w.grid[*i], *v, "seed {seed} layout {k}: cell {i} in the reversing car's path changed");
                }
                total_checked += snapshot.iter().filter(|(_, v)| *v == universe::world::VoxelType::Hole).count();
            }
            EVERY_M.store(0.0, Ordering::Relaxed);
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(total_checked > 20, "checked only {total_checked} hole cells");
    }
}
