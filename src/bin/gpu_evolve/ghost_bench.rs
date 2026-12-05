//! carro-vivo ghost bench (#274, META/CARRO-BANCADA-DE-TESTES.md section 7, pieces
//! M1/M3/M5/M6): many cars in the SAME city without touching each other.
//!
//! Owner's words: "vai ser o mesmo mundo, com os mesmos postos, as mesmas ruas, tudo
//! igual exatamente. Claro, os postos não podem ser já descrito aonde estão, ele tem
//! que descobrir [...] um lugar como uma casa [...] que também tem que ser algo que
//! ele tem que descobrir".
//!
//! What this module owns (host side only, no numerical simulation):
//! - the shared start pool and the slot -> start map (`slot % K`, rotated by
//!   generation exactly like `school_batch::start_index`), so every genome replica
//!   block of K slots meets the same K scenarios;
//! - the depot-free station layout of the bench world (station 0 is no longer on the
//!   depot, which is also the city spawn point);
//! - the hidden home: a lane point far from every station; starts are kept away from it;
//! - per-row flags: "no liquid" (tau sentinel) and "parked" (physics config bit).
//!
//! Isolation between cars is enforced elsewhere: `organism_tick.rs` skips the
//! car-to-car contact pass, `taxi.wgsl` mode 1 never touches shared stocks or
//! passengers, and `main.rs` rejects every flag that lets one car sense another.
use universe::organism_city::{CitySpawn, grid_spawn_slots_up_to, is_orthogonal_grid_city};
use universe::world::VoxelWorld;

/// Per-channel rate written into `buf_tau` for a "no liquid" row. `brain.wgsl` treats
/// any negative rate as "filter output = filter input, state untouched".
pub const LIQUID_BYPASS_RATE: f32 = -1.0;
/// Home must be at least this far from every station, and auto starts at least this
/// far from the home (design section 3: "a mais de 150 m de qualquer posto e de
/// qualquer largada").
pub const HOME_CLEARANCE_M: f32 = 150.0;
/// Upper bound passed to `grid_spawn_slots_up_to` to obtain every lane slot.
const ALL_SLOTS: usize = 1 << 20;

#[derive(Clone, Debug, Default)]
pub struct GhostBenchConfig {
    /// K: shared starts per generation. Slot s uses start `(s % K + gen*K) % pool`.
    pub starts_per_generation: usize,
    /// Candidate pool size (0 = K). Larger pools rotate the batch of K per generation.
    pub start_pool: usize,
    /// Explicit starts `[x_m, z_m, forward_x, forward_z]`; replace the automatic pool.
    pub explicit_starts: Vec<[f32; 4]>,
    /// Explicit home `[x_m, z_m]`; default is chosen from the station layout.
    pub home: Option<[f32; 2]>,
    /// Station layout: station i sits on intersection (c_i, c_{(2i+1+R) % n}).
    pub station_rotation: usize,
}

/// One generation's bench world, recorded verbatim in `ghost_bench_genNNNN.json`.
#[derive(Clone, Debug)]
pub struct GhostWorld {
    pub home: [f32; 2],
    pub home_source: &'static str,
    pub pool: Vec<CitySpawn>,
    pub pool_source: &'static str,
}

/// Slot ranges such as `0-39,120,200-201` (inclusive).
pub fn parse_rows(spec: &str) -> Result<Vec<usize>, String> {
    let mut rows = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a, b),
            None => (part, part),
        };
        let a: usize = a.trim().parse().map_err(|_| format!("bad row `{part}`"))?;
        let b: usize = b.trim().parse().map_err(|_| format!("bad row `{part}`"))?;
        if b < a {
            return Err(format!("descending row range `{part}`"));
        }
        rows.extend(a..=b);
    }
    if rows.is_empty() {
        return Err("empty row list".into());
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

/// Boolean mask over `n` slots; a row outside the population is an error, never ignored.
pub fn row_mask(rows: &[usize], n: usize) -> Result<Vec<bool>, String> {
    let mut mask = vec![false; n];
    for &row in rows {
        if row >= n {
            return Err(format!("row {row} is outside the population of {n}"));
        }
        mask[row] = true;
    }
    Ok(mask)
}

fn parse_floats<const N: usize>(spec: &str) -> Result<[f32; N], String> {
    let values: Vec<f32> = spec
        .split(',')
        .map(|v| v.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("`{spec}` must be {N} comma-separated numbers"))?;
    let array: [f32; N] = values
        .try_into()
        .map_err(|_| format!("`{spec}` must be {N} comma-separated numbers"))?;
    if array.iter().any(|v| !v.is_finite()) {
        return Err(format!("`{spec}` has a non-finite value"));
    }
    Ok(array)
}

pub fn parse_home(spec: &str) -> Result<[f32; 2], String> {
    parse_floats::<2>(spec)
}

/// `x,z,forward_x,forward_z`; the heading is normalised and must be non-zero.
pub fn parse_start(spec: &str) -> Result<[f32; 4], String> {
    let [x, z, fx, fz] = parse_floats::<4>(spec)?;
    let len = fx.hypot(fz);
    if len < 1e-6 {
        return Err(format!("start `{spec}` has a zero heading"));
    }
    Ok([x, z, fx / len, fz / len])
}

/// Bench station layout: same street centres and per-station resource rows, but
/// station i on intersection (c_i, c_{(2i+1+R) % n}). `build_city` puts station i on
/// (c_i, c_{(2i+1) % n}) and then overwrites station 0 with the depot, which is the
/// city spawn point; rotation 0 here is exactly that layout without the overwrite.
pub fn relayout_stations(
    world: &VoxelWorld,
    stations: &[[f32; 8]],
    rotation: usize,
) -> Result<Vec<[f32; 8]>, String> {
    if !is_orthogonal_grid_city(world) {
        return Err("the ghost bench needs the orthogonal grid city".into());
    }
    let centres = universe::organism_city::street_centres_m(world);
    let n = centres.len();
    if n != stations.len() {
        return Err(format!(
            "{} stations for {n} street centres; the bench layout needs one per street",
            stations.len()
        ));
    }
    let depot = [world.start_pos.x, world.start_pos.z];
    let mut out = stations.to_vec();
    for (i, station) in out.iter_mut().enumerate() {
        station[0] = centres[i];
        station[1] = centres[(2 * i + 1 + rotation) % n];
        if (station[0] - depot[0]).hypot(station[1] - depot[1]) < 1.0 {
            return Err(format!(
                "station rotation {rotation} puts station {i} on the depot; choose another"
            ));
        }
    }
    Ok(out)
}

fn min_distance(p: [f32; 2], points: impl Iterator<Item = [f32; 2]>) -> f32 {
    points
        .map(|q| (p[0] - q[0]).hypot(p[1] - q[1]))
        .fold(f32::INFINITY, f32::min)
}

fn lane_slots(world: &VoxelWorld, stations: &[[f32; 8]]) -> Result<Vec<CitySpawn>, String> {
    if !is_orthogonal_grid_city(world) {
        return Err("the ghost bench needs the orthogonal grid city".into());
    }
    Ok(grid_spawn_slots_up_to(world, stations, ALL_SLOTS))
}

/// The lane slot farthest from every station (first one on ties, slot order is the
/// deterministic depot-distance order of `spawn_slots`). Lane slots sit mid-block,
/// 18 m or more from every intersection, so the home is never on a crossing.
pub fn choose_home(world: &VoxelWorld, stations: &[[f32; 8]]) -> Result<[f32; 2], String> {
    let slots = lane_slots(world, stations)?;
    let mut best: Option<([f32; 2], f32)> = None;
    for slot in &slots {
        let p = [slot.position[0], slot.position[2]];
        let d = min_distance(p, stations.iter().map(|s| [s[0], s[1]]));
        if best.is_none_or(|(_, b)| d > b) {
            best = Some((p, d));
        }
    }
    let (home, distance) = best.ok_or("the city has no lane slot for a home")?;
    if distance < HOME_CLEARANCE_M {
        return Err(format!(
            "farthest lane point is only {distance:.1} m from a station (< {HOME_CLEARANCE_M} m)"
        ));
    }
    Ok(home)
}

/// `size` starts spread evenly over the depot-distance ordering of the lane slots that
/// are at least [`HOME_CLEARANCE_M`] from the home.
pub fn auto_start_pool(
    world: &VoxelWorld,
    stations: &[[f32; 8]],
    home: [f32; 2],
    size: usize,
) -> Result<Vec<CitySpawn>, String> {
    let eligible: Vec<CitySpawn> = lane_slots(world, stations)?
        .into_iter()
        .filter(|s| (s.position[0] - home[0]).hypot(s.position[2] - home[1]) >= HOME_CLEARANCE_M)
        .collect();
    if size == 0 || size > eligible.len() {
        return Err(format!(
            "start pool {size} exceeds the {} lane slots at least {HOME_CLEARANCE_M} m from the home",
            eligible.len()
        ));
    }
    Ok((0..size)
        .map(|j| eligible[(2 * j + 1) * eligible.len() / (2 * size)])
        .collect())
}

impl GhostBenchConfig {
    pub fn pool_size(&self) -> usize {
        if !self.explicit_starts.is_empty() {
            self.explicit_starts.len()
        } else {
            self.start_pool.max(self.starts_per_generation)
        }
    }

    /// Home and start pool for the current world and station layout.
    pub fn prepare(&self, world: &VoxelWorld, stations: &[[f32; 8]]) -> Result<GhostWorld, String> {
        let (home, home_source) = match self.home {
            Some(h) => (h, "explicit --ghost-home"),
            None => (choose_home(world, stations)?, "farthest lane slot from every station"),
        };
        let (pool, pool_source) = if self.explicit_starts.is_empty() {
            (
                auto_start_pool(world, stations, home, self.pool_size())?,
                "evenly spaced lane slots >= 150 m from the home",
            )
        } else {
            let depot = world.start_pos;
            (
                self.explicit_starts
                    .iter()
                    .map(|s| CitySpawn {
                        position: [s[0], 0.5, s[1]],
                        forward: [s[2], 0.0, s[3]],
                        depot_distance_m: (s[0] - depot.x).hypot(s[1] - depot.z),
                    })
                    .collect(),
                "explicit --ghost-start (fixture; home clearance not enforced)",
            )
        };
        Ok(GhostWorld {
            home,
            home_source,
            pool,
            pool_source,
        })
    }

    /// Start index of `slot` in generation `generation` (0-based within this run).
    pub fn start_index(&self, slot: usize, generation: usize, pool: usize) -> usize {
        let k = self.starts_per_generation;
        (slot % k + generation * k) % pool
    }
}

/// Overwrite the 96 τ rates of every masked slot with [`LIQUID_BYPASS_RATE`].
pub fn apply_liquid_bypass(taus: &mut [f32], mask: &[bool]) {
    const CHANNELS: usize = 96;
    assert_eq!(taus.len(), mask.len() * CHANNELS, "tau bank / bypass mask shape");
    for (slot, _) in mask.iter().enumerate().filter(|(_, on)| **on) {
        taus[slot * CHANNELS..(slot + 1) * CHANNELS].fill(LIQUID_BYPASS_RATE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_specs_parse_and_reject_out_of_range() {
        assert_eq!(parse_rows("0-2,5,5").unwrap(), vec![0, 1, 2, 5]);
        assert!(parse_rows("3-1").is_err());
        assert!(row_mask(&[0, 9], 9).is_err());
        assert_eq!(row_mask(&[1], 3).unwrap(), vec![false, true, false]);
    }

    #[test]
    fn replicas_share_starts_and_rotate_by_generation() {
        let cfg = GhostBenchConfig {
            starts_per_generation: 4,
            ..Default::default()
        };
        // genome g owns slots 4g..4g+3; each block sees starts 0,1,2,3 in generation 0.
        for g in 0..10 {
            let starts: Vec<_> = (0..4).map(|r| cfg.start_index(4 * g + r, 0, 160)).collect();
            assert_eq!(starts, vec![0, 1, 2, 3]);
        }
        assert_eq!(cfg.start_index(5, 1, 160), 5);
        assert_eq!(cfg.start_index(3, 40, 160), 3);
    }

    #[test]
    fn bypass_rewrites_only_masked_rows() {
        let mut taus = vec![4.0; 3 * 96];
        apply_liquid_bypass(&mut taus, &[false, true, false]);
        assert!(taus[..96].iter().all(|v| *v == 4.0));
        assert!(taus[96..192].iter().all(|v| *v == LIQUID_BYPASS_RATE));
        assert!(taus[192..].iter().all(|v| *v == 4.0));
    }
}
