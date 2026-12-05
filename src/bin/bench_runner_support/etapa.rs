//! The declarative stage file of the carro-vivo bench (schema [`SCHEMA`]).
//!
//! One file says everything about a stage: the one question, the groups (embedded as a
//! `carro-vivo-stage-v1` object that `gpu_evolve --bench-stage` reads), what is frozen,
//! the world, the exam, life length, sizes, seeds, the selection score, the references,
//! the replay choice and the closing rule. A new stage is a new file, not new code.
//!
//! JSON, not TOML: the crate has `serde_json` and the task forbids new crates.
use serde::Deserialize;
use serde_json::Value;

pub const SCHEMA: &str = "carro-vivo-etapa-v1";

/// Arguments the runner owns; `frozen.args` / `world.args` may not set them.
pub const RUNNER_ARGS: [&str; 17] = [
    "--out", "--gens", "--seed", "--beings", "--ticks", "--ghost-bench", "--bench-stage",
    "--bench-exam", "--bench-exam-sha256", "--bench-eval", "--bench-population",
    "--bench-checkpoint", "--bench-resume", "--replay-gens", "--replay-every", "--resume",
    "--resume-state",
];

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gpu {
    pub lock: String,
    pub lock_wait_s: u64,
    /// `timeout` for one process holding the lock (task rule: < 5 min).
    pub hold_cap_s: u64,
    /// Stage generations per process (one lock hold).
    pub generations_per_lock: usize,
    /// Exam cars per process (one lock hold); `cars_per_batch` cars run at once.
    pub exam_cars_per_lock: usize,
    pub cars_per_batch: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
// `note`/`text` fields document the stage file for its reader; no code reads them.
#[allow(dead_code)]
pub struct World {
    pub scenario: String,
    pub observation: String,
    /// Extra world arguments (city seed, family, ...), identical for every process.
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frozen {
    pub args: Vec<String>,
    #[serde(default)]
    pub description: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exam {
    pub file: String,
    pub sha256: String,
    /// Split read as the answer: never seen in training.
    pub never_seen_split: String,
    /// Splits reported separately (e.g. the training scenarios).
    #[serde(default)]
    pub also_report: Vec<String>,
    /// Top-k elites of the final population per group (the "champions").
    pub champions_per_group: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
// `note`/`text` fields document the stage file for its reader; no code reads them.
#[allow(dead_code)]
pub struct GenomeRef {
    pub genome: String,
    pub arch: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
// `note`/`text` fields document the stage file for its reader; no code reads them.
#[allow(dead_code)]
pub struct R4 {
    pub head_binary: String,
    pub args: Vec<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct References {
    #[serde(rename = "R0")]
    pub r0: GenomeRef,
    /// `"founders"`: the first generation-0 genome of each group.
    #[serde(rename = "R1")]
    pub r1: String,
    #[serde(rename = "R2")]
    pub r2: GenomeRef,
    /// Review HIGH-1: brainless straight reference (`arch` must be `straight`); when set,
    /// the gate E1a also asks U(group) > U(R-reto).
    #[serde(rename = "R_reto", default)]
    pub r_straight: Option<GenomeRef>,
    #[serde(rename = "R4")]
    pub r4: R4,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replay {
    /// Exam scenario ids replayed for every chosen car (champion of each group, R0, R1).
    pub scenarios: Vec<usize>,
    /// Review MEDIUM-4: stage generations whose group champions are replayed on the
    /// same scenarios ("ver a evolução": first, middle, last).
    #[serde(default)]
    pub generations: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
// `note`/`text` fields document the stage file for its reader; no code reads them.
#[allow(dead_code)]
pub struct Closing {
    /// Canary: R0 mean U >= this fraction of the best group's mean U -> STOP.
    pub canary_r0_fraction: f64,
    /// Gate E1a: champion >= this multiple of R1.
    pub gate_champion_over_r1: f64,
    /// Winner: paired effect > max(2 x between-seed SD, this fraction).
    pub winner_min_effect: f64,
    /// Review MEDIUM-3: new seeds of the re-run of the winner and the second.
    #[serde(default)]
    pub confirm_seeds: Vec<u64>,
    #[serde(default)]
    pub text: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Etapa {
    pub schema: String,
    pub stage: String,
    pub question: String,
    pub prereg: String,
    pub binary: String,
    pub gpu: Gpu,
    pub world: World,
    pub frozen: Frozen,
    pub ticks_per_life: usize,
    pub scenarios_per_generation: usize,
    pub generations: usize,
    pub seeds: Vec<u64>,
    pub selection: String,
    pub exam: Exam,
    pub references: References,
    pub replay: Replay,
    pub closing_rule: Closing,
    /// `carro-vivo-stage-v1` object, written verbatim for `gpu_evolve --bench-stage`.
    pub groups: Value,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub name: String,
    pub arch: &'static str,
}

impl Etapa {
    pub fn load(path: &str) -> Result<(Self, String), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let sha = sha256_hex(&bytes);
        let e: Etapa = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
        e.validate()?;
        Ok((e, sha))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA {
            return Err(format!("schema `{}` (expected {SCHEMA})", self.schema));
        }
        if self.selection != "U" || self.groups["selection"] != "U" {
            return Err("selection: only \"U\" exists (gpu_evolve bench_stage.rs)".into());
        }
        for a in self.frozen.args.iter().chain(&self.world.args) {
            if RUNNER_ARGS.contains(&a.as_str()) {
                return Err(format!("`{a}` belongs to the runner, not to frozen/world args"));
            }
        }
        let g = &self.gpu;
        if g.hold_cap_s == 0 || g.hold_cap_s >= 300 {
            return Err("gpu.hold_cap_s must be in 1..299 (one lock hold < 5 min)".into());
        }
        if g.generations_per_lock == 0 || g.cars_per_batch == 0 || g.exam_cars_per_lock < g.cars_per_batch {
            return Err("gpu: generations_per_lock, cars_per_batch > 0 and exam_cars_per_lock >= cars_per_batch".into());
        }
        if self.generations == 0 || self.seeds.is_empty() || self.ticks_per_life == 0 {
            return Err("generations, seeds and ticks_per_life must be non-empty".into());
        }
        if self.scenarios_per_generation == 0 {
            return Err("scenarios_per_generation must be > 0".into());
        }
        if self.replay.scenarios.is_empty() {
            return Err("replay.scenarios must name at least one exam scenario".into());
        }
        if self.references.r1 != "founders" {
            return Err("references.R1: only \"founders\" exists".into());
        }
        let groups = self.groups()?;
        let straight = usize::from(self.references.r_straight.is_some());
        let replay_cars = (2 * groups.len() + 1 + straight) * self.replay.scenarios.len();
        if replay_cars > 255 {
            return Err(format!("replay would record {replay_cars} cars (> 255)"));
        }
        let generation_cars = (groups.len() * self.replay.generations.len() + 1 + straight) * self.replay.scenarios.len();
        if generation_cars > 255 {
            return Err(format!("generation replay would record {generation_cars} cars (> 255)"));
        }
        if self.replay.generations.iter().any(|g| *g >= self.generations) {
            return Err(format!("replay.generations must be < generations ({})", self.generations));
        }
        if self.references.r_straight.as_ref().is_some_and(|r| r.arch != "straight") {
            return Err("references.R_reto: arch must be \"straight\"".into());
        }
        if self.closing_rule.confirm_seeds.iter().any(|s| self.seeds.contains(s)) {
            return Err("closing_rule.confirm_seeds must be new seeds (not in seeds)".into());
        }
        if self.exam.champions_per_group == 0 || self.exam.champions_per_group > self.genomes_per_group() {
            return Err("exam.champions_per_group must be in 1..=genomes_per_group".into());
        }
        if self.beings() > g.cars_per_batch.max(1080) {
            return Err(format!("{} cars per generation exceeds the measured 1080 ceiling", self.beings()));
        }
        Ok(())
    }

    pub fn genomes_per_group(&self) -> usize {
        self.groups["genomes_per_group"].as_u64().unwrap_or(0) as usize
    }

    /// Group names and architecture lines, in stage order.
    pub fn groups(&self) -> Result<Vec<Group>, String> {
        let list = self.groups["groups"].as_array().ok_or("groups.groups must be a list")?;
        if self.groups["schema"] != "carro-vivo-stage-v1" || list.is_empty() || self.genomes_per_group() == 0 {
            return Err("groups must be a carro-vivo-stage-v1 object with genomes_per_group > 0".into());
        }
        list.iter()
            .map(|g| {
                let name = g["name"].as_str().ok_or("group without name")?.to_string();
                let arch = match g["liquid"].as_str() {
                    Some("bypass") => "no-liquid",
                    Some("filter") => "default",
                    other => return Err(format!("group `{name}`: liquid {other:?}")),
                };
                Ok(Group { name, arch })
            })
            .collect()
    }

    pub fn beings(&self) -> usize {
        self.groups().map_or(0, |g| g.len()) * self.genomes_per_group() * self.scenarios_per_generation
    }

    /// Arguments every process of this stage shares (world, observation, frozen, life).
    pub fn common_args(&self) -> Vec<String> {
        let mut a = vec![
            "--scenario".into(),
            self.world.scenario.clone(),
            "--navigation-observation".into(),
            self.world.observation.clone(),
        ];
        a.extend(self.world.args.iter().cloned());
        a.extend(self.frozen.args.iter().cloned());
        a.extend(["--ticks".into(), self.ticks_per_life.to_string()]);
        a.extend(["--bench-exam".into(), self.exam.file.clone()]);
        a.extend(["--bench-exam-sha256".into(), self.exam.sha256.clone()]);
        a
    }
}

/// Stage file of the re-run (review MEDIUM-3, closing rule 3): the same file with only
/// the winner and the second as groups, the new `confirm_seeds` as seeds, and no further
/// re-run. Everything else (world, frozen, life, exam, references) stays byte-for-byte.
pub fn derive_confirm(raw: &Value, winner: &str, second: &str) -> Result<Value, String> {
    let mut v = raw.clone();
    let seeds = v["closing_rule"]["confirm_seeds"].clone();
    if seeds.as_array().is_none_or(|a| a.is_empty()) {
        return Err("closing_rule.confirm_seeds is empty: no re-run declared".into());
    }
    let list = v["groups"]["groups"].as_array().ok_or("groups.groups")?;
    let kept: Vec<Value> = list.iter().filter(|g| g["name"] == winner || g["name"] == second).cloned().collect();
    if kept.len() != 2 {
        return Err(format!("winner `{winner}` and second `{second}` must both be stage groups"));
    }
    v["groups"]["groups"] = Value::Array(kept);
    v["seeds"] = seeds;
    v["closing_rule"]["confirm_seeds"] = Value::Array(vec![]);
    v["stage"] = Value::String(format!("{}-confirma", raw["stage"].as_str().unwrap_or("?")));
    Ok(v)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn sample() -> String {
        r#"{"schema":"carro-vivo-etapa-v1","stage":"T","question":"q","prereg":"p","binary":"b",
          "gpu":{"lock":"l","lock_wait_s":7200,"hold_cap_s":290,"generations_per_lock":6,
                 "exam_cars_per_lock":3840,"cars_per_batch":960},
          "world":{"scenario":"organism-taxi-v1","observation":"v6"},
          "frozen":{"args":["--frozen-life"]},
          "ticks_per_life":640,"scenarios_per_generation":4,"generations":5,"seeds":[1],
          "selection":"U",
          "exam":{"file":"f","sha256":"s","never_seen_split":"test","champions_per_group":3},
          "references":{"R0":{"genome":"g","arch":"parked"},"R1":"founders",
                        "R2":{"genome":"g","arch":"default"},"R4":{"head_binary":"h","args":[]}},
          "replay":{"scenarios":[16,37,58,79]},
          "closing_rule":{"canary_r0_fraction":0.05,"gate_champion_over_r1":2.0,"winner_min_effect":0.05},
          "groups":{"schema":"carro-vivo-stage-v1","stage":"T","genomes_per_group":8,"selection":"U",
            "groups":[{"name":"A","liquid":"bypass","tau_locked":true},
                      {"name":"B","liquid":"filter","tau":{"kind":"band","centre_s":0.15,"factor":1.5},"tau_locked":true}]}}"#
            .to_string()
    }

    fn parse(text: &str) -> Result<Etapa, String> {
        let e: Etapa = serde_json::from_str(text).map_err(|e| e.to_string())?;
        e.validate().map(|_| e)
    }

    #[test]
    fn stage_file_parses_and_derives_sizes() {
        let e = parse(&sample()).unwrap();
        assert_eq!(e.beings(), 2 * 8 * 4);
        let g = e.groups().unwrap();
        assert_eq!((g[0].arch, g[1].arch), ("no-liquid", "default"));
        let a = e.common_args();
        assert!(a.windows(2).any(|w| w == ["--ticks", "640"]));
    }

    #[test]
    fn stage_file_refuses_typos_and_runner_owned_flags() {
        assert!(parse(&sample().replace("\"seeds\"", "\"sedes\"")).is_err(), "unknown field");
        assert!(parse(&sample().replace("[\"--frozen-life\"]", "[\"--seed\",\"3\"]")).is_err());
        assert!(parse(&sample().replace("\"hold_cap_s\":290", "\"hold_cap_s\":600")).is_err());
        assert!(parse(&sample().replace("\"R1\":\"founders\"", "\"R1\":\"x\"")).is_err());
        assert!(parse(&sample().replace("\"champions_per_group\":3", "\"champions_per_group\":9")).is_err());
    }

    #[test]
    fn new_fields_are_validated() {
        let with_gens = sample().replace("\"replay\":{\"scenarios\":[16,37,58,79]}", "\"replay\":{\"scenarios\":[16,37,58,79],\"generations\":[0,2,4]}");
        assert!(parse(&with_gens).is_ok());
        assert!(parse(&with_gens.replace("[0,2,4]", "[0,5]")).is_err(), "generation 5 of 5 does not exist");
        let straight = sample().replace("\"R4\":", "\"R_reto\":{\"genome\":\"g\",\"arch\":\"straight\"},\"R4\":");
        assert!(parse(&straight).unwrap().references.r_straight.is_some());
        assert!(parse(&straight.replace("\"arch\":\"straight\"", "\"arch\":\"default\"")).is_err());
        let confirm = sample().replace("\"winner_min_effect\":0.05", "\"winner_min_effect\":0.05,\"confirm_seeds\":[4,5]");
        assert!(parse(&confirm).is_ok());
        assert!(parse(&confirm.replace("[4,5]", "[1,5]")).is_err(), "seed 1 is not new");
    }

    /// Review MEDIUM-3: the re-run is derived from the stage file, nothing else changes.
    #[test]
    fn confirm_stage_keeps_everything_but_groups_and_seeds() {
        let raw: Value = serde_json::from_str(
            &sample().replace("\"winner_min_effect\":0.05", "\"winner_min_effect\":0.05,\"confirm_seeds\":[4,5]"),
        )
        .unwrap();
        let c = derive_confirm(&raw, "B", "A").unwrap();
        let e: Etapa = serde_json::from_value(c.clone()).unwrap();
        e.validate().unwrap();
        assert_eq!(e.seeds, vec![4, 5]);
        assert!(e.closing_rule.confirm_seeds.is_empty());
        assert_eq!(e.groups().unwrap().len(), 2);
        assert_eq!(c["world"], raw["world"]);
        assert_eq!(c["frozen"], raw["frozen"]);
        assert_eq!(c["exam"], raw["exam"]);
        assert!(derive_confirm(&raw, "B", "Z").is_err());
        assert!(derive_confirm(&serde_json::from_str(&sample()).unwrap(), "A", "B").is_err(), "no seeds declared");
    }

    /// Review H-1 / HIGH-2: the PREREG freezes "cérebro lento desligado, hipocampo
    /// desligado"; the stage file the lead runs must pass `--no-slow` to every process.
    /// Reads the real stage file (skips, loudly, when the data partition is absent).
    #[test]
    fn e1_stage_file_matches_the_prereg_freeze() {
        // `CARRO_VIVO_ETAPA_E1` points the test at another copy (e.g. the pre-fix v1 file).
        let path = std::env::var("CARRO_VIVO_ETAPA_E1")
            .unwrap_or_else(|_| "/media/llm-data/universe-runs/carro-vivo/e1/etapa-e1.json".into());
        let Ok(text) = std::fs::read_to_string(&path) else {
            eprintln!("NOT RUN: {path} absent (this is not a pass)");
            return;
        };
        let e: Etapa = serde_json::from_str(&text).unwrap();
        e.validate().unwrap();
        let args = e.common_args();
        assert!(args.iter().any(|a| a == "--no-slow"), "slow brain must be off: {args:?}");
        assert!(!args.iter().any(|a| a.starts_with("--hippocampus") || a.starts_with("--hipocampo")));
        assert_eq!(e.references.r_straight.as_ref().map(|r| r.arch.as_str()), Some("straight"));
        assert_eq!(e.replay.generations, vec![0, 30, 59]);
        assert_eq!(e.closing_rule.confirm_seeds, vec![4, 5]);
    }
}
