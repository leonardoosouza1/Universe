//! carro-vivo fixed exam and population loader (#274, META/CARRO-BANCADA-DE-TESTES.md §4
//! and §7 M8).
//!
//! Owner's words: "uns 100, 200 cenários e avaliar como cada um se sai [...] vai ser o
//! mesmo mundo, com os mesmos postos, as mesmas ruas, tudo igual exatamente."
//!
//! - **S200**: 50 starts × 4 initial bodies, generated ONCE from the bench world and
//!   locked by the sha256 of its file. 40 starts (160 scenarios) are for training,
//!   10 starts (40 scenarios) are never seen in training. Loading checks the hash and
//!   that the world (voxel grid, stations, home) is exactly the one it was made from.
//! - **Population list**: text lines `label group arch path` naming saved genomes and
//!   the architecture line they run with (`default`, `no-liquid`, `parked`).
//! - **Exam plan**: every (entry × scenario) car, cut into batches of the GPU size.
use serde::{Deserialize, Serialize};
use universe::gpu::evolution::Genome;
use universe::organism_city::CitySpawn;
use universe::world::{VoxelType, VoxelWorld};

use crate::bench_stage::sha256_hex;

pub const EXAM_SCHEMA: &str = "carro-vivo-exam-s200-v1";
pub const STARTS: usize = 50;
/// Start j is held out (never seen in training) when `j % HELD_OUT_EVERY == HELD_OUT_EVERY-1`.
pub const HELD_OUT_EVERY: usize = 5;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExamWorld {
    pub size: usize,
    pub cell_size_m: f32,
    /// FNV-1a over the voxel grid (one byte per voxel type), hex.
    pub grid_fnv1a: String,
    pub home: [f32; 2],
    pub stations: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExamStart {
    pub id: usize,
    pub x_m: f32,
    pub z_m: f32,
    pub forward: [f32; 2],
    pub depot_distance_m: f32,
    pub home_distance_m: f32,
    pub nearest_station_m: f32,
    pub split: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExamBody {
    pub id: usize,
    pub name: String,
    pub fuel_fraction: f32,
    pub fatigue: f32,
    pub integrity: f32,
    pub tyre_wear: f32,
}

impl ExamBody {
    pub fn as_initial(&self) -> [f32; 4] {
        [self.fuel_fraction, self.fatigue, self.integrity, self.tyre_wear]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExamScenario {
    pub id: usize,
    pub start: usize,
    pub body: usize,
    pub split: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExamSet {
    pub schema: String,
    pub world: ExamWorld,
    pub starts: Vec<ExamStart>,
    pub bodies: Vec<ExamBody>,
    pub scenarios: Vec<ExamScenario>,
    /// Training rotation: batch b of K=4 is `train_order[4b..4b+4]` (4 distinct starts,
    /// the 4 bodies once each).
    pub train_order: Vec<usize>,
    pub test_ids: Vec<usize>,
}

/// Design §4: (cheio, descansado) · (combustível 0,3) · (cansaço 0,7) ·
/// (combustível 0,3, cansaço 0,7, integridade 0,7).
pub fn s200_bodies() -> Vec<ExamBody> {
    let body = |id, name: &str, fuel, fatigue, integrity| ExamBody {
        id,
        name: name.into(),
        fuel_fraction: fuel,
        fatigue,
        integrity,
        tyre_wear: 0.0,
    };
    vec![
        body(0, "full-rested", 1.0, 0.0, 1.0),
        body(1, "fuel-0.3", 0.3, 0.0, 1.0),
        body(2, "fatigue-0.7", 1.0, 0.7, 1.0),
        body(3, "fuel-0.3-fatigue-0.7-integrity-0.7", 0.3, 0.7, 0.7),
    ]
}

pub fn grid_fnv1a(world: &VoxelWorld) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in (world.size as u64).to_le_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    for voxel in &world.grid {
        let byte = match voxel {
            VoxelType::Grass => 0u8,
            VoxelType::Road => 1,
            VoxelType::Wall => 2,
            VoxelType::Hole => 3,
        };
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    format!("{hash:016x}")
}

pub fn exam_world(world: &VoxelWorld, stations: &[[f32; 8]], home: [f32; 2]) -> ExamWorld {
    ExamWorld {
        size: world.size,
        cell_size_m: world.cell_size,
        grid_fnv1a: grid_fnv1a(world),
        home,
        stations: stations.iter().map(|s| [s[0], s[1]]).collect(),
    }
}

/// Build S200 from the 50 evenly spread lane starts (>= 150 m from the home).
pub fn generate(world_id: ExamWorld, pool: &[CitySpawn]) -> Result<ExamSet, String> {
    if pool.len() != STARTS {
        return Err(format!("S200 needs {STARTS} starts, got {}", pool.len()));
    }
    let bodies = s200_bodies();
    let starts: Vec<ExamStart> = pool
        .iter()
        .enumerate()
        .map(|(id, s)| {
            let (x, z) = (s.position[0], s.position[2]);
            ExamStart {
                id,
                x_m: x,
                z_m: z,
                forward: [s.forward[0], s.forward[2]],
                depot_distance_m: s.depot_distance_m,
                home_distance_m: (x - world_id.home[0]).hypot(z - world_id.home[1]),
                nearest_station_m: world_id
                    .stations
                    .iter()
                    .map(|q| (x - q[0]).hypot(z - q[1]))
                    .fold(f32::INFINITY, f32::min),
                split: if id % HELD_OUT_EVERY == HELD_OUT_EVERY - 1 { "test" } else { "train" }.into(),
            }
        })
        .collect();
    let scenarios: Vec<ExamScenario> = starts
        .iter()
        .flat_map(|s| {
            bodies.iter().map(move |b| ExamScenario {
                id: s.id * 4 + b.id,
                start: s.id,
                body: b.id,
                split: s.split.clone(),
            })
        })
        .collect();
    let train_starts: Vec<usize> = starts.iter().filter(|s| s.split == "train").map(|s| s.id).collect();
    let t = train_starts.len();
    let mut train_order = Vec::with_capacity(4 * t);
    for batch in 0..t {
        for body in 0..4 {
            train_order.push(train_starts[(batch + body * t / 4) % t] * 4 + body);
        }
    }
    let test_ids = scenarios.iter().filter(|s| s.split == "test").map(|s| s.id).collect();
    let exam = ExamSet {
        schema: EXAM_SCHEMA.into(),
        world: world_id,
        starts,
        bodies,
        scenarios,
        train_order,
        test_ids,
    };
    exam.validate()?;
    Ok(exam)
}

impl ExamSet {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != EXAM_SCHEMA {
            return Err(format!("exam schema `{}` (expected {EXAM_SCHEMA})", self.schema));
        }
        for (i, s) in self.scenarios.iter().enumerate() {
            if s.id != i || s.start >= self.starts.len() || s.body >= self.bodies.len() {
                return Err(format!("exam scenario {i} is malformed"));
            }
        }
        let mut seen = vec![false; self.scenarios.len()];
        for &id in &self.train_order {
            if id >= seen.len() || seen[id] || self.scenarios[id].split != "train" {
                return Err(format!("train_order entry {id} is not a unique training scenario"));
            }
            seen[id] = true;
        }
        if self.train_order.len() % 4 != 0 {
            return Err("train_order must be whole batches of 4".into());
        }
        Ok(())
    }

    /// Load and check the lock: sha256 of the file bytes must equal `sha256`.
    pub fn load(path: &str, sha256: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("exam {path}: {e}"))?;
        Self::from_locked_bytes(&bytes, sha256).map_err(|e| format!("exam {path}: {e}"))
    }

    pub fn from_locked_bytes(bytes: &[u8], sha256: &str) -> Result<Self, String> {
        let found = sha256_hex(bytes);
        if found != sha256.to_ascii_lowercase() {
            return Err(format!("sha256 {found} != locked {sha256}"));
        }
        let exam: ExamSet = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        exam.validate()?;
        Ok(exam)
    }

    /// The exam belongs to exactly this world: same voxels, stations and home.
    pub fn check_world(&self, current: &ExamWorld) -> Result<(), String> {
        if &self.world != current {
            return Err(format!(
                "exam world differs from this run's world (exam {:?} vs run {:?})",
                (&self.world.grid_fnv1a, self.world.home, &self.world.stations),
                (&current.grid_fnv1a, current.home, &current.stations)
            ));
        }
        Ok(())
    }

    pub fn spawn(&self, scenario: usize, depot: [f32; 2]) -> CitySpawn {
        let s = &self.starts[self.scenarios[scenario].start];
        CitySpawn {
            position: [s.x_m, 0.5, s.z_m],
            forward: [s.forward[0], 0.0, s.forward[1]],
            depot_distance_m: (s.x_m - depot[0]).hypot(s.z_m - depot[1]),
        }
    }

    pub fn initial_body(&self, scenario: usize) -> [f32; 4] {
        self.bodies[self.scenarios[scenario].body].as_initial()
    }

    /// Scenario ids evaluated by `--bench-eval <split>`.
    pub fn split_ids(&self, split: &str) -> Result<Vec<usize>, String> {
        match split {
            "all" => Ok((0..self.scenarios.len()).collect()),
            "test" | "train" => Ok(self.scenarios.iter().filter(|s| s.split == split).map(|s| s.id).collect()),
            // Chosen scenarios (stage replay, task B3 M9): `ids:3,57,102`.
            other if other.starts_with("ids:") => {
                let ids: Vec<usize> = other[4..]
                    .split(',')
                    .map(|t| t.trim().parse::<usize>().map_err(|_| format!("--bench-eval `{other}`: bad id `{t}`")))
                    .collect::<Result<_, _>>()?;
                if ids.is_empty() || ids.iter().any(|&i| i >= self.scenarios.len()) {
                    return Err(format!("--bench-eval `{other}`: ids must be in 0..{}", self.scenarios.len()));
                }
                Ok(ids)
            }
            other => Err(format!("--bench-eval split `{other}` (all, test or train)")),
        }
    }
}

/// Architecture line of one loaded genome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arch {
    pub no_liquid: bool,
    pub parked: bool,
    /// Brainless reference R-reto (review HIGH-1): throttle 1, wheel centred.
    pub straight: bool,
}

impl Arch {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut arch = Arch::default();
        if spec == "default" {
            return Ok(arch);
        }
        for token in spec.split(',') {
            match token {
                "no-liquid" => arch.no_liquid = true,
                "parked" => arch.parked = true,
                "straight" => arch.straight = true,
                other => return Err(format!("arch token `{other}` (default, no-liquid, parked, straight)")),
            }
        }
        Ok(arch)
    }

    pub fn name(&self) -> String {
        let tokens: Vec<&str> = [(self.no_liquid, "no-liquid"), (self.parked, "parked"), (self.straight, "straight")]
            .iter()
            .filter(|(on, _)| *on)
            .map(|(_, t)| *t)
            .collect();
        if tokens.is_empty() { "default".into() } else { tokens.join(",") }
    }
}

#[derive(Clone)]
pub struct PopulationEntry {
    pub label: String,
    pub group: String,
    pub arch: Arch,
    pub path: String,
    pub file_sha256: String,
    pub genome: Genome,
}

/// Parse `label group arch path` lines (`#` comments, blank lines ignored).
pub fn parse_population(text: &str) -> Result<Vec<(String, String, Arch, String)>, String> {
    let mut rows: Vec<(String, String, Arch, String)> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [label, group, arch, path] = fields[..] else {
            return Err(format!("population line {}: expected `label group arch path`", n + 1));
        };
        if rows.iter().any(|r| r.0 == label) {
            return Err(format!("population line {}: duplicate label `{label}`", n + 1));
        }
        rows.push((label.into(), group.into(), Arch::parse(arch)?, path.into()));
    }
    if rows.is_empty() {
        return Err("population list is empty".into());
    }
    Ok(rows)
}

/// Load every genome through the canonical parser (the same `load_genome` `--resume` uses).
pub fn load_population(path: &str) -> Result<Vec<PopulationEntry>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("population {path}: {e}"))?;
    parse_population(&text)?
        .into_iter()
        .map(|(label, group, arch, file)| {
            let bytes = std::fs::read(&file).map_err(|e| format!("genome {file}: {e}"))?;
            let genome = crate::load_genome(&file).ok_or_else(|| format!("genome {file}: invalid"))?;
            Ok(PopulationEntry {
                label,
                group,
                arch,
                path: file,
                file_sha256: sha256_hex(&bytes),
                genome,
            })
        })
        .collect()
}

/// One car of the exam: population entry × scenario id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExamCar {
    pub entry: usize,
    pub scenario: usize,
}

/// Entry-major order of every car; batch `b` holds cars `[b*size, (b+1)*size)`.
pub fn exam_cars(entries: usize, scenarios: &[usize]) -> Vec<ExamCar> {
    (0..entries)
        .flat_map(|entry| scenarios.iter().map(move |&scenario| ExamCar { entry, scenario }))
        .collect()
}

pub fn batch(cars: &[ExamCar], index: usize, size: usize) -> Vec<Option<ExamCar>> {
    (0..size).map(|slot| cars.get(index * size + slot).copied()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool() -> Vec<CitySpawn> {
        (0..STARTS)
            .map(|i| CitySpawn {
                position: [10.0 * i as f32, 0.5, 5.0],
                forward: [1.0, 0.0, 0.0],
                depot_distance_m: i as f32,
            })
            .collect()
    }

    fn world_id() -> ExamWorld {
        ExamWorld {
            size: 4,
            cell_size_m: 3.0,
            grid_fnv1a: "00".into(),
            home: [0.0, 0.0],
            stations: vec![[100.0, 100.0]],
        }
    }

    #[test]
    fn s200_has_200_scenarios_40_held_out_and_a_stratified_rotation() {
        let exam = generate(world_id(), &pool()).unwrap();
        assert_eq!(exam.scenarios.len(), 200);
        assert_eq!(exam.test_ids.len(), 40);
        assert_eq!(exam.train_order.len(), 160);
        assert_eq!(exam.starts.iter().filter(|s| s.split == "test").count(), 10);
        for batch in exam.train_order.chunks(4) {
            let mut starts: Vec<_> = batch.iter().map(|&i| exam.scenarios[i].start).collect();
            let bodies: Vec<_> = batch.iter().map(|&i| exam.scenarios[i].body).collect();
            assert_eq!(bodies, vec![0, 1, 2, 3]);
            starts.dedup();
            assert_eq!(starts.len(), 4, "4 distinct starts per batch");
        }
        assert!(exam.train_order.iter().all(|&i| exam.scenarios[i].split == "train"));
    }

    #[test]
    fn chosen_scenario_ids_are_a_split() {
        let exam = generate(world_id(), &pool()).unwrap();
        assert_eq!(exam.split_ids("ids:4,9,199").unwrap(), vec![4, 9, 199]);
        assert!(exam.split_ids("ids:200").is_err(), "out of range");
        assert!(exam.split_ids("ids:").is_err(), "empty");
        assert!(exam.split_ids("ids:a").is_err(), "not a number");
    }

    #[test]
    fn locked_hash_and_world_are_enforced() {
        let exam = generate(world_id(), &pool()).unwrap();
        let bytes = serde_json::to_vec_pretty(&exam).unwrap();
        let sha = sha256_hex(&bytes);
        assert_eq!(ExamSet::from_locked_bytes(&bytes, &sha).unwrap(), exam);
        assert!(ExamSet::from_locked_bytes(&bytes, &"0".repeat(64)).is_err());
        let mut other = world_id();
        other.home = [1.0, 0.0];
        assert!(exam.check_world(&other).is_err());
        assert!(exam.check_world(&world_id()).is_ok());
    }

    #[test]
    fn population_lines_parse_with_their_architecture() {
        let rows = parse_population("# x\nR0 R0 parked /a.bin\nG0 G0-no-liquid no-liquid /b.bin\n").unwrap();
        assert_eq!(rows[0].2, Arch { no_liquid: false, parked: true, straight: false });
        assert_eq!(rows[1].2.name(), "no-liquid");
        let straight = parse_population("R R-reto straight /s.bin\n").unwrap();
        assert_eq!(straight[0].2, Arch { straight: true, ..Arch::default() });
        assert_eq!(straight[0].2.name(), "straight");
        assert_eq!(Arch { no_liquid: true, parked: true, straight: false }.name(), "no-liquid,parked");
        assert!(parse_population("A G default\n").is_err());
        assert!(parse_population("A G bogus /x\n").is_err());
        assert!(parse_population("A G default /x\nA G default /y\n").is_err());
    }

    #[test]
    fn batches_cover_every_car_once() {
        let cars = exam_cars(3, &[0, 1, 2, 3, 4]);
        assert_eq!(cars.len(), 15);
        let b: Vec<_> = (0..4).flat_map(|i| batch(&cars, i, 4)).flatten().collect();
        assert_eq!(b, cars);
        assert_eq!(batch(&cars, 3, 4), vec![Some(cars[12]), Some(cars[13]), Some(cars[14]), None]);
    }
}
