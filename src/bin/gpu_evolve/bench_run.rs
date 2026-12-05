//! carro-vivo bench runner glue (#274, M4/M7/M8): owns what `main.rs` needs per
//! generation so the generation loop only gains a few hooks.
//!
//! Modes (all require `--ghost-bench K` on `organism-taxi-v1`; all off by default):
//! - **stage** (`--bench-stage FILE`): groups from the stage file, K replicas per genome,
//!   selection = mean U over the K replicas, evolution separately inside each group.
//! - **population** (`--bench-population LIST`, `--gens 1`): the listed genomes, K
//!   replicas each, exactly as `--resume` would put them on the GPU.
//! - **exam** (`--bench-eval SPLIT` + population + `--bench-exam`): every listed genome on
//!   every scenario of the split, in batches of `--beings` cars; one batch per
//!   "generation", no selection, no mutation.
//! `--bench-exam FILE --bench-exam-sha256 HEX` without `--bench-eval` makes training use
//! the 160 S200 training scenarios (4 per generation, stratified rotation) and bodies.
use universe::gpu::bench_measures::COUNTER_STRIDE;
use universe::gpu::evolution::{EvoParams, Genome};
use universe::organism_city::CitySpawn;

use crate::bench_exam::{self, ExamCar, ExamSet, PopulationEntry};
use crate::bench_stage::{self, Stage};
use crate::bench_table::{self, Row, SlotInfo};
use crate::ghost_bench::{GhostBenchConfig, GhostWorld};

#[derive(Clone, Debug, Default)]
pub struct BenchArgs {
    pub stage: Option<String>,
    pub population: Option<String>,
    pub exam: Option<String>,
    pub exam_sha256: Option<String>,
    pub exam_write: Option<String>,
    pub eval_split: Option<String>,
}

impl BenchArgs {
    pub fn any(&self) -> bool {
        self.stage.is_some()
            || self.population.is_some()
            || self.exam.is_some()
            || self.exam_write.is_some()
            || self.eval_split.is_some()
    }
}

struct Eval {
    split: String,
    cars: Vec<ExamCar>,
}

pub struct Bench {
    pub k: usize,
    pub stage: Option<Stage>,
    stage_sha: String,
    population: Vec<PopulationEntry>,
    exam: Option<ExamSet>,
    exam_sha: String,
    eval: Option<Eval>,
    n_seres: usize,
    slots: Vec<SlotInfo>,
    scores: Option<Vec<f64>>,
    exam_rows: Vec<Row>,
}

/// Per-generation GPU inputs decided by the bench.
pub struct GenerationSetup {
    /// Explicit spawn per slot (exam); `None` keeps the ghost pool assignment.
    pub spawns: Option<Vec<CitySpawn>>,
    pub initial_bodies: Vec<Option<[f32; 4]>>,
    pub parked: Option<Vec<bool>>,
    /// R-reto rows (exam only): brainless full throttle, wheel centred.
    pub straight: Option<Vec<bool>>,
}

fn sha16(genome: &Genome) -> String {
    universe::gpu::evolution::immutable_genome_sha256(genome)[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl Bench {
    /// Validate the mode combination and load the files. `n_gens` is replaced by the
    /// batch count in exam mode.
    pub fn prepare(
        args: &BenchArgs,
        ghost: Option<&GhostBenchConfig>,
        n_seres: usize,
        n_gens: &mut usize,
    ) -> Result<Option<Self>, String> {
        if !args.any() || args.exam_write.is_some() {
            if args.exam_write.is_some() && ghost.is_none() {
                return Err("--bench-exam-write requires --ghost-bench".into());
            }
            return Ok(None);
        }
        let cfg = ghost.ok_or("--bench-* flags require --ghost-bench")?;
        let k = cfg.starts_per_generation;
        let (stage, stage_sha) = match args.stage.as_deref() {
            Some(path) => {
                let (s, sha) = Stage::load(path)?;
                (Some(s), sha)
            }
            None => (None, String::new()),
        };
        let population = match args.population.as_deref() {
            Some(path) => bench_exam::load_population(path)?,
            None => Vec::new(),
        };
        let exam = match (args.exam.as_deref(), args.exam_sha256.as_deref()) {
            (Some(path), Some(sha)) => Some((ExamSet::load(path, sha)?, sha.to_ascii_lowercase())),
            (Some(_), None) => return Err("--bench-exam needs --bench-exam-sha256 (the lock)".into()),
            (None, Some(_)) => return Err("--bench-exam-sha256 needs --bench-exam".into()),
            (None, None) => None,
        };
        if !cfg.explicit_starts.is_empty() && exam.is_some() {
            return Err("--bench-exam replaces the start pool; drop --ghost-start".into());
        }
        let mut eval = None;
        if let Some(split) = args.eval_split.as_deref() {
            let (exam, _) = exam.as_ref().ok_or("--bench-eval needs --bench-exam")?;
            if population.is_empty() || stage.is_some() {
                return Err("--bench-eval needs --bench-population and no --bench-stage".into());
            }
            if k != 1 {
                return Err("--bench-eval assigns every car explicitly: use --ghost-bench 1".into());
            }
            let cars = bench_exam::exam_cars(population.len(), &exam.split_ids(split)?);
            *n_gens = cars.len().div_ceil(n_seres);
            eval = Some(Eval {
                split: split.into(),
                cars,
            });
        } else if let Some(stage) = stage.as_ref() {
            if !population.is_empty() {
                return Err("--bench-stage starts from random founders; drop --bench-population".into());
            }
            if stage.genome_count() * k != n_seres {
                return Err(format!(
                    "--bench-stage needs --beings {} ({} groups x {} genomes x K={k})",
                    stage.genome_count() * k,
                    stage.groups.len(),
                    stage.genomes_per_group
                ));
            }
        } else if !population.is_empty() {
            if population.len() * k != n_seres || *n_gens != 1 {
                return Err(format!(
                    "--bench-population without --bench-eval runs one generation of {} genomes x K={k}: use --beings {} --gens 1",
                    population.len(),
                    population.len() * k
                ));
            }
            if population.iter().any(|e| e.arch != bench_exam::Arch::default()) {
                return Err("arch lines other than `default` need --bench-eval".into());
            }
        }
        let (exam, exam_sha) = match exam {
            Some((e, sha)) => (Some(e), sha),
            None => (None, String::new()),
        };
        Ok(Some(Self {
            k,
            stage,
            stage_sha,
            population,
            exam,
            exam_sha,
            eval,
            n_seres,
            slots: Vec::new(),
            scores: None,
            exam_rows: Vec::new(),
        }))
    }

    /// Identity a stage checkpoint must match (task B3, `bench_checkpoint.rs`).
    pub fn checkpoint_ids<'a>(&'a self, fingerprint: &'a str) -> crate::bench_checkpoint::Ids<'a> {
        crate::bench_checkpoint::Ids {
            fingerprint,
            stage_sha256: &self.stage_sha,
            exam_sha256: &self.exam_sha,
        }
    }

    pub fn is_eval(&self) -> bool {
        self.eval.is_some()
    }

    /// Selection, mutation and replica expansion belong to the bench (stage or exam).
    pub fn reproduces(&self) -> bool {
        self.stage.is_some() || self.eval.is_some()
    }

    pub fn exam(&self) -> Option<&ExamSet> {
        self.exam.as_ref()
    }

    fn eval_genomes(&self, batch: usize) -> Vec<Genome> {
        let eval = self.eval.as_ref().unwrap();
        bench_exam::batch(&eval.cars, batch, self.n_seres)
            .into_iter()
            .map(|car| self.population[car.map_or(0, |c| c.entry)].genome.clone())
            .collect()
    }

    /// GPU population of the first generation (`random` = the ordinary random founders).
    ///
    /// `region_mask` is `mascara_regioes` (on by default): main.rs masks every genome of
    /// generation 0 AFTER this call, and evolution masks every child, but nothing masks a
    /// genome that enters at a later exam batch. So the mask is applied here, once, to
    /// the loaded population and to the stage founders BEFORE their file is written: the
    /// R1 file is then the car that ran, and batch 7 sees the same car as batch 0.
    pub fn founders(
        &mut self,
        random: &[Genome],
        pop_seed: u64,
        out_dir: &str,
        region_mask: bool,
    ) -> Vec<Genome> {
        if region_mask {
            for entry in self.population.iter_mut() {
                universe::gpu::evolution::aplicar_mascara_regioes(&mut entry.genome);
            }
        }
        if self.eval.is_some() {
            return self.eval_genomes(0);
        }
        let founders: Vec<Genome> = if let Some(stage) = self.stage.as_ref() {
            // Review MEDIUM-1: every group starts from the same random genomes.
            let mut founders = bench_stage::paired_founders(stage, random);
            bench_stage::seed_group_taus(stage, &mut founders, pop_seed);
            if region_mask {
                founders.iter_mut().for_each(universe::gpu::evolution::aplicar_mascara_regioes);
            }
            // R1 of the exam: founder `j mod G` of group j (gen 0, never selected), so
            // the R1 rows are different random genomes (review HIGH-3).
            let dir = format!("{out_dir}/bench_founders");
            std::fs::create_dir_all(&dir).expect("bench founders directory");
            let mut list = String::new();
            for (j, group) in stage.groups.iter().enumerate() {
                let path = format!("{dir}/{}.bin", group.name);
                let local = bench_stage::r1_local_index(stage, j);
                crate::save_genome(&founders[j * stage.genomes_per_group + local], &path)
                    .expect("save bench founder");
                list.push_str(&format!("R1-{0} {0} {1} {path}\n", group.name, arch_of(group)));
            }
            std::fs::write(format!("{dir}/founders.list"), list).expect("founders list");
            founders
        } else {
            self.population.iter().map(|e| e.genome.clone()).collect()
        };
        crate::school_batch::expand_replicas(&founders, self.k)
    }

    /// "sem líquido" slots of this generation (τ upload happens before the spawns are
    /// decided, so this depends only on the stage groups or the exam batch).
    pub fn bypass_mask(&self, generation_idx: usize) -> Option<Vec<bool>> {
        if let Some(eval) = self.eval.as_ref() {
            return Some(
                bench_exam::batch(&eval.cars, generation_idx, self.n_seres)
                    .into_iter()
                    .map(|car| car.is_some_and(|c| self.population[c.entry].arch.no_liquid))
                    .collect(),
            );
        }
        self.stage.as_ref().map(|s| s.bypass_mask(self.k))
    }

    /// Replace the ghost start pool before the per-generation manifest is written:
    /// training with an exam uses the 160 S200 training scenarios in rotation order.
    pub fn override_pool(&self, ghost: &mut GhostWorld, depot: [f32; 2]) {
        if self.eval.is_some() {
            ghost.pool_source = "unused: the exam assigns every slot explicitly (bench_table_genNNNN.json slot_map)";
        } else if let Some(exam) = self.exam.as_ref() {
            ghost.pool = exam.train_order.iter().map(|&s| exam.spawn(s, depot)).collect();
            ghost.pool_source = "S200 train_order (exam file, sha256 locked)";
        }
    }

    /// Decide spawns, bodies, parked and bypass rows of this generation and remember
    /// what every slot holds for the table.
    pub fn setup_generation(
        &mut self,
        generation_idx: usize,
        gen_abs: usize,
        cfg: &GhostBenchConfig,
        ghost: &GhostWorld,
        genomes: &[Genome],
        depot: [f32; 2],
    ) -> GenerationSetup {
        let n = self.n_seres;
        let mut setup = GenerationSetup {
            spawns: None,
            initial_bodies: vec![None; n],
            parked: None,
            straight: None,
        };
        let shas: Vec<String> = genomes.iter().map(sha16).collect();
        if let (Some(eval), Some(exam)) = (self.eval.as_ref(), self.exam.as_ref()) {
            let cars = bench_exam::batch(&eval.cars, generation_idx, n);
            let mut spawns = Vec::with_capacity(n);
            let mut parked = vec![false; n];
            let mut straight = vec![false; n];
            self.slots = cars
                .iter()
                .enumerate()
                .map(|(slot, car)| {
                    let car = car.unwrap_or(ExamCar { entry: 0, scenario: 0 });
                    let entry = &self.population[car.entry];
                    spawns.push(exam.spawn(car.scenario, depot));
                    setup.initial_bodies[slot] = Some(exam.initial_body(car.scenario));
                    // Padding slots are parked and never written to the table.
                    parked[slot] = entry.arch.parked || cars[slot].is_none();
                    straight[slot] = entry.arch.straight && cars[slot].is_some();
                    let scenario = &exam.scenarios[car.scenario];
                    SlotInfo {
                        group: entry.group.clone(),
                        genome: entry.label.clone(),
                        genome_sha16: shas[slot].clone(),
                        arch: entry.arch.name(),
                        scenario: car.scenario,
                        start: scenario.start,
                        body: Some(scenario.body),
                        split: if scenario.split == "test" { "test" } else { "train" },
                        include: cars[slot].is_some(),
                    }
                })
                .collect();
            setup.spawns = Some(spawns);
            setup.parked = Some(parked);
            setup.straight = Some(straight);
            return setup;
        }
        let pool = ghost.pool.len();
        self.slots = (0..n)
            .map(|slot| {
                let index = cfg.start_index(slot, generation_idx, pool);
                let (scenario, start, body) = match self.exam.as_ref() {
                    Some(exam) => {
                        let id = exam.train_order[index];
                        setup.initial_bodies[slot] = Some(exam.initial_body(id));
                        (id, exam.scenarios[id].start, Some(exam.scenarios[id].body))
                    }
                    None => (index, index, None),
                };
                let gi = slot / self.k;
                let (group, arch) = match self.stage.as_ref() {
                    Some(stage) => {
                        let g = &stage.groups[stage.group_of_genome(gi)];
                        (g.name.clone(), arch_of(g).to_string())
                    }
                    None => match self.population.get(gi) {
                        Some(e) => (e.group.clone(), e.arch.name()),
                        None => ("-".into(), "default".into()),
                    },
                };
                let genome = match (self.stage.is_some(), self.population.get(gi)) {
                    (false, Some(e)) => e.label.clone(),
                    _ => format!("gen{gen_abs:04}-{gi:04}"),
                };
                SlotInfo {
                    group,
                    genome,
                    genome_sha16: shas[slot].clone(),
                    arch,
                    scenario,
                    start,
                    body,
                    split: "train",
                    include: true,
                }
            })
            .collect();
        setup
    }

    /// Write this generation's table; keep the selection scores (stage) and the exam
    /// rows (exam). Returns the table sha256.
    pub fn after_generation(
        &mut self,
        gen_abs: usize,
        counters: &[[f32; COUNTER_STRIDE]],
        bodies: &[universe::gpu::organism::OrganismState],
        dt: f32,
        out_dir: &str,
    ) -> String {
        assert_eq!(counters.len(), self.slots.len(), "bench counters / slots");
        let mut rows: Vec<Row> = Vec::new();
        let mut per_slot_u = Vec::with_capacity(self.slots.len());
        for ((info, c), body) in self.slots.iter().zip(counters).zip(bodies) {
            let row = bench_table::row(info, c, &body.values, dt);
            per_slot_u.push(row.u_m);
            if info.include {
                rows.push(row);
            }
        }
        if self.stage.is_some() {
            self.scores = Some(bench_stage::mean_over_replicas(&per_slot_u, self.k));
        }
        if self.eval.is_some() {
            self.exam_rows.extend(rows.iter().cloned());
        }
        let (text, sha) = bench_table::table(&mut rows);
        std::fs::write(format!("{out_dir}/bench_table_gen{gen_abs:04}.csv"), &text)
            .expect("write bench table");
        let slot_map: Vec<_> = self
            .slots
            .iter()
            .enumerate()
            .map(|(slot, s)| serde_json::json!([slot, s.group, s.genome, s.scenario, s.include]))
            .collect();
        let manifest = serde_json::json!({
            "schema": bench_table::TABLE_SCHEMA, "generation": gen_abs,
            "table": format!("bench_table_gen{gen_abs:04}.csv"), "table_sha256": sha,
            "rows": rows.len(), "columns": bench_table::HEADER.split(',').collect::<Vec<_>>(),
            "u_definition": "15 m x 15 m street cells entered for the first time in this life while alive; birth cell excluded",
            "stage_sha256": self.stage_sha, "exam_sha256": self.exam_sha,
            "mode": if self.eval.is_some() { "exam" } else if self.stage.is_some() { "stage" } else { "plain" },
            "slot_map_columns": ["slot", "group", "genome", "scenario", "in_table"],
            "slot_map": slot_map,
        });
        std::fs::write(
            format!("{out_dir}/bench_table_gen{gen_abs:04}.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .expect("write bench table manifest");
        println!("  [bench] gen {gen_abs:4} table rows={} sha256={sha}", rows.len());
        sha
    }

    /// Stage mode: per-genome selection score (mean U over K), consumed once.
    pub fn take_scores(&mut self) -> Option<Vec<f64>> {
        self.scores.take()
    }

    /// Champion of every group (saved as a population list for the exam) and the τ
    /// summary of every group. Call once per generation, before reproduction.
    pub fn record_groups(&self, gen_abs: usize, genomes: &[Genome], scores: &[f64], out_dir: &str) {
        let Some(stage) = self.stage.as_ref() else {
            return;
        };
        let reps = crate::school_batch::representatives(genomes, self.k);
        let g = stage.genomes_per_group;
        let dir = format!("{out_dir}/bench_champions");
        std::fs::create_dir_all(&dir).expect("bench champions directory");
        let mut list = String::new();
        let mut groups = Vec::new();
        for (j, group) in stage.groups.iter().enumerate() {
            let range = j * g..(j + 1) * g;
            let local = bench_stage::champion(&scores[range.clone()]);
            let path = format!("{dir}/gen{gen_abs:04}-{}.bin", group.name);
            crate::save_genome(&reps[j * g + local], &path).expect("save group champion");
            list.push_str(&format!(
                "{0}-gen{gen_abs:04} {0} {1} {path}\n",
                group.name,
                arch_of(group)
            ));
            let mut sorted: Vec<f64> = scores[range.clone()].to_vec();
            sorted.sort_by(f64::total_cmp);
            groups.push(serde_json::json!({
                "name": group.name, "liquid": format!("{:?}", group.liquid).to_lowercase(),
                "tau": group.tau.map(|t| t.bounds_s()), "tau_locked": group.tau_locked,
                "genomes": [range.start, range.end], "slots": [range.start * self.k, range.end * self.k],
                "champion_local_index": local, "champion_score_u_m": scores[j * g + local],
                "champion_sha16": sha16(&reps[j * g + local]),
                "score_median_u_m": sorted[sorted.len() / 2],
                "tau_s": bench_stage::tau_summary(&reps[range.clone()]),
                "tau_all_in_band": group.tau.map(|spec| reps[range.clone()].iter().all(|r| bench_stage::tau_in_band(r, spec))),
            }));
        }
        std::fs::write(format!("{dir}/gen{gen_abs:04}.list"), list).expect("champion list");
        std::fs::write(
            format!("{out_dir}/bench_groups_gen{gen_abs:04}.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": "carro-vivo-bench-groups-v1", "generation": gen_abs, "stage": stage.stage,
                "stage_sha256": self.stage_sha, "replicas_k": self.k, "selection": stage.selection,
                "groups": groups,
            }))
            .unwrap(),
        )
        .expect("write bench groups");
    }

    /// Next GPU population (stage: per-group evolution then K replicas; exam: next batch).
    pub fn next_generation(
        &self,
        generation_idx: usize,
        gen_abs: usize,
        genomes: &[Genome],
        scores: &[f64],
        params: &EvoParams,
        pop_seed: u64,
        mutate_body: bool,
    ) -> Vec<Genome> {
        if self.eval.is_some() {
            return self.eval_genomes(generation_idx + 1);
        }
        let stage = self.stage.as_ref().expect("bench reproduction without a stage");
        let reps = crate::school_batch::representatives(genomes, self.k);
        let next = bench_stage::evolve_groups(stage, &reps, scores, params, gen_abs, pop_seed, mutate_body);
        crate::school_batch::expand_replicas(&next, self.k)
    }

    /// Exam mode: one merged, sorted table over every batch and its sha256.
    pub fn finish(&mut self, out_dir: &str) {
        let Some(eval) = self.eval.as_ref() else {
            return;
        };
        let (text, sha) = bench_table::table(&mut self.exam_rows);
        std::fs::write(format!("{out_dir}/exam_table.csv"), &text).expect("write exam table");
        let entries: Vec<_> = self
            .population
            .iter()
            .map(|e| serde_json::json!({"label": e.label, "group": e.group, "arch": e.arch.name(),
                "path": e.path, "file_sha256": e.file_sha256, "genome_sha16": sha16(&e.genome)}))
            .collect();
        std::fs::write(
            format!("{out_dir}/exam_table.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": bench_table::TABLE_SCHEMA, "table": "exam_table.csv", "table_sha256": sha,
                "rows": self.exam_rows.len(), "split": eval.split, "exam_sha256": self.exam_sha,
                "cars": eval.cars.len(), "batch_size": self.n_seres, "population": entries,
            }))
            .unwrap(),
        )
        .expect("write exam manifest");
        println!("  [bench] exam table rows={} sha256={sha}", self.exam_rows.len());
    }
}

/// Labels of `selection_genNNNN.json` (review M-1): `(objective, genome_count,
/// replicas_per_genome)`. `bench` = `(is_stage, K)` when the bench owns the scores; the
/// stage writes one mean-U score per genome over its K replicas, the exam selects nothing.
/// Without the bench the caller's labels pass through unchanged (default byte-identical).
pub fn selection_labels(
    bench: Option<(bool, usize)>,
    default: (&'static str, usize, usize),
    n_scores: usize,
) -> (&'static str, usize, usize) {
    match bench {
        None => default,
        Some((true, k)) => ("carro_vivo_stage_mean_u_over_k_replicas", n_scores, k),
        Some((false, _)) => ("carro_vivo_exam_no_selection", n_scores, 1),
    }
}

impl Bench {
    /// `(is_stage, K)` for [`selection_labels`].
    pub fn selection_mode(&self) -> Option<(bool, usize)> {
        if self.eval.is_some() {
            Some((false, self.k))
        } else if self.stage.is_some() {
            Some((true, self.k))
        } else {
            None
        }
    }
}

fn arch_of(group: &bench_stage::GroupSpec) -> &'static str {
    match group.liquid {
        bench_stage::Liquid::Bypass => "no-liquid",
        bench_stage::Liquid::Filter => "default",
    }
}

/// `--bench-exam-write PATH`: generate S200 from this run's bench world, write it and
/// print its sha256 (the lock). No GPU work.
pub fn write_exam(
    path: &str,
    world: &universe::world::VoxelWorld,
    stations: &[[f32; 8]],
    cfg: &GhostBenchConfig,
) -> Result<String, String> {
    let ghost = cfg.prepare(world, stations)?;
    let pool = crate::ghost_bench::auto_start_pool(world, stations, ghost.home, bench_exam::STARTS)?;
    let exam = bench_exam::generate(bench_exam::exam_world(world, stations, ghost.home), &pool)?;
    let bytes = serde_json::to_vec_pretty(&exam).map_err(|e| e.to_string())?;
    if std::path::Path::new(path).exists() {
        return Err(format!("{path} exists; S200 is generated once"));
    }
    std::fs::write(path, &bytes).map_err(|e| format!("{path}: {e}"))?;
    let sha = bench_stage::sha256_hex(&bytes);
    std::fs::write(format!("{path}.sha256"), format!("{sha}  {path}\n")).map_err(|e| e.to_string())?;
    Ok(sha)
}

/// Exam world identity check, once the bench world is built.
pub fn check_exam_world(
    exam: &ExamSet,
    world: &universe::world::VoxelWorld,
    stations: &[[f32; 8]],
    cfg: &GhostBenchConfig,
) -> Result<(), String> {
    let ghost = cfg.prepare(world, stations)?;
    exam.check_world(&bench_exam::exam_world(world, stations, ghost.home))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review M-1: stage evidence said `taxi_production`, 192 genomes, 1 replica while
    /// holding 48 mean-U scores (one per genome, K = 4).
    #[test]
    fn selection_evidence_labels_say_what_the_scores_are() {
        let default = ("taxi_production", 192, 1);
        assert_eq!(selection_labels(None, default, 192), default, "bench off: unchanged");
        assert_eq!(
            selection_labels(Some((true, 4)), default, 48),
            ("carro_vivo_stage_mean_u_over_k_replicas", 48, 4)
        );
        assert_eq!(
            selection_labels(Some((false, 1)), default, 960),
            ("carro_vivo_exam_no_selection", 960, 1)
        );
    }
}
