//! carro-vivo bench groups (#274, META/CARRO-BANCADA-DE-TESTES.md §7 M4).
//!
//! Owner's words: "modelos diferentes, com parâmetros diferentes [...] neurônio líquido
//! um pouco mais rápido, um pouco mais devagar [...] E vários modelos ao mesmo tempo
//! [...] Sempre o campeão ia para frente e isso melhorava mais o grupo dos modelos."
//!
//! A stage file (JSON, schema [`STAGE_SCHEMA`]) is DATA: the list of groups, each one way
//! of brain. A new stage is a new file, not new code. One run holds every group at once
//! in the same world; selection, elitism and tournament run SEPARATELY inside each group,
//! so a champion never changes group and the champion of each group passes intact.
//!
//! Slot layout (`K` = `--ghost-bench`, `G` = genomes per group):
//! genome `gi` belongs to group `gi / G`; its K replicas sit on slots `gi*K .. gi*K+K-1`.
use serde::Deserialize;
use universe::gpu::evolution::{EvoParams, Genome, N_CFC_CHANNELS};

pub const STAGE_SCHEMA: &str = "carro-vivo-stage-v1";

/// How a group's fast liquid stage runs.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Liquid {
    /// Today's per-channel low-pass filter with the genome's τ bank.
    Filter,
    /// "sem líquido": filter output = input, state untouched (`--liquid-bypass-rows`).
    Bypass,
}

/// How a group's τ bank is seeded at birth.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TauSpec {
    /// log-uniform per channel in [centre/factor, centre*factor] seconds.
    Band { centre_s: f32, factor: f32 },
    /// log-uniform per channel in [min_s, max_s] seconds.
    Range { min_s: f32, max_s: f32 },
}

impl TauSpec {
    /// Seconds, inclusive.
    pub fn bounds_s(&self) -> (f32, f32) {
        match *self {
            TauSpec::Band { centre_s, factor } => (centre_s / factor, centre_s * factor),
            TauSpec::Range { min_s, max_s } => (min_s, max_s),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GroupSpec {
    pub name: String,
    pub liquid: Liquid,
    /// Required for `filter`; optional for `bypass` (the τ bank is not read there).
    #[serde(default)]
    pub tau: Option<TauSpec>,
    /// `true`: τ never mutates in this group (`EvoParams::freeze_tau`).
    pub tau_locked: bool,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub schema: String,
    pub stage: String,
    #[serde(default)]
    pub question: String,
    pub genomes_per_group: usize,
    /// Selection score. Only `"U"` (useful metres, mean over the K replicas) exists.
    pub selection: String,
    pub groups: Vec<GroupSpec>,
}

impl Stage {
    pub fn parse(text: &str) -> Result<Self, String> {
        let stage: Stage = serde_json::from_str(text).map_err(|e| format!("stage file: {e}"))?;
        stage.validate()?;
        Ok(stage)
    }

    pub fn load(path: &str) -> Result<(Self, String), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("stage file {path}: {e}"))?;
        let sha = sha256_hex(&bytes);
        let text = String::from_utf8(bytes).map_err(|_| format!("stage file {path}: not UTF-8"))?;
        Ok((Self::parse(&text)?, sha))
    }

    fn validate(&self) -> Result<(), String> {
        if self.schema != STAGE_SCHEMA {
            return Err(format!("stage schema `{}` (expected {STAGE_SCHEMA})", self.schema));
        }
        if self.selection != "U" {
            return Err(format!("stage selection `{}`: only \"U\" exists", self.selection));
        }
        if self.groups.is_empty() || self.genomes_per_group == 0 {
            return Err("stage needs at least one group and one genome per group".into());
        }
        let (lo, hi) = (universe::cfc::TAU_MIN_S, universe::cfc::TAU_MAX_S);
        for (i, group) in self.groups.iter().enumerate() {
            if group.name.is_empty() || group.name.contains(char::is_whitespace) {
                return Err(format!("group {i}: name must be non-empty without spaces"));
            }
            if self.groups[..i].iter().any(|g| g.name == group.name) {
                return Err(format!("duplicate group name `{}`", group.name));
            }
            match (group.liquid, group.tau) {
                (Liquid::Filter, None) => {
                    return Err(format!("group `{}`: a filter group needs `tau`", group.name));
                }
                (_, Some(tau)) => {
                    if let TauSpec::Band { factor, .. } = tau {
                        if !(factor.is_finite() && factor >= 1.0) {
                            return Err(format!("group `{}`: band factor must be >= 1", group.name));
                        }
                    }
                    let (a, b) = tau.bounds_s();
                    // Never clamp silently: a band outside the kernel range is a typo.
                    if !(a.is_finite() && b.is_finite() && a <= b && a >= lo && b <= hi) {
                        return Err(format!(
                            "group `{}`: τ band [{a}, {b}] s outside [{lo}, {hi}] s",
                            group.name
                        ));
                    }
                }
                (Liquid::Bypass, None) => {}
            }
        }
        Ok(())
    }

    pub fn genome_count(&self) -> usize {
        self.groups.len() * self.genomes_per_group
    }

    pub fn group_of_genome(&self, genome: usize) -> usize {
        genome / self.genomes_per_group
    }

    /// Slot mask of the `bypass` groups (`K` replicas per genome).
    pub fn bypass_mask(&self, replicas: usize) -> Vec<bool> {
        (0..self.genome_count() * replicas)
            .map(|slot| self.groups[self.group_of_genome(slot / replicas)].liquid == Liquid::Bypass)
            .collect()
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// Mutation stream of group `j`: groups never share tournament or mutation draws.
pub fn group_seed(pop_seed: u64, group: usize) -> u64 {
    pop_seed ^ (group as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407)
}

/// Paired founders (review MEDIUM-1): every group starts from the SAME `genomes_per_group`
/// random genomes, so groups differ only in what the stage file says (τ band, bypass).
/// Genome `gi` (global) is `random[gi % genomes_per_group]`.
pub fn paired_founders(stage: &Stage, random: &[Genome]) -> Vec<Genome> {
    let g = stage.genomes_per_group;
    assert!(random.len() >= g, "need {g} random founders, got {}", random.len());
    (0..stage.genome_count()).map(|gi| random[gi % g].clone()).collect()
}

/// Local index of group `j`'s R1 founder (review HIGH-3): founder `j mod G`, so the six
/// R1 rows are six different random genomes (each with its own group's τ/bypass) and
/// their pooled median is a real "random driver" floor instead of one genome.
pub fn r1_local_index(stage: &Stage, group: usize) -> usize {
    group % stage.genomes_per_group
}

/// Seed every τ of the founders from their group's spec (log-uniform per channel).
/// `bypass` groups without a spec keep the genome's τ untouched.
pub fn seed_group_taus(stage: &Stage, founders: &mut [Genome], pop_seed: u64) {
    assert_eq!(founders.len(), stage.genome_count(), "founders / stage size");
    for (gi, genome) in founders.iter_mut().enumerate() {
        let Some(spec) = stage.groups[stage.group_of_genome(gi)].tau else {
            continue;
        };
        let (lo, hi) = spec.bounds_s();
        let seed = crate::population_seed_for(pop_seed, gi).wrapping_add(0x4234_7A55_0000);
        let mut rng = universe::rng::Lcg::new(seed);
        for d in genome.tau.iter_mut() {
            let tau_s = lo * (hi / lo).powf(rng.uniform());
            *d = 1.0 / tau_s;
        }
        debug_assert_eq!(genome.tau.len(), N_CFC_CHANNELS);
    }
}

/// Every τ of `genome` lies inside `spec` (relative slack 1e-5 for the 1/τ round trip).
pub fn tau_in_band(genome: &Genome, spec: TauSpec) -> bool {
    let (lo, hi) = spec.bounds_s();
    genome
        .tau
        .iter()
        .all(|d| (lo * (1.0 - 1e-5)..=hi * (1.0 + 1e-5)).contains(&(1.0 / d)))
}

/// First index of the highest score: the genome `evolve` keeps as elite #1 (its sort
/// is stable and descending).
pub fn champion(scores: &[f64]) -> usize {
    let mut best = 0;
    for (i, s) in scores.iter().enumerate() {
        if *s > scores[best] {
            best = i;
        }
    }
    best
}

/// Selection + mutation inside each group, never across. Returns the next generation
/// of `genome_count` genomes (representatives, not replicas). `mutate_body` mirrors the
/// organism body-gene mutation that the ordinary organism path runs after `evolve`.
pub fn evolve_groups(
    stage: &Stage,
    genomes: &[Genome],
    scores: &[f64],
    params: &EvoParams,
    generation: usize,
    pop_seed: u64,
    mutate_body: bool,
) -> Vec<Genome> {
    let g = stage.genomes_per_group;
    assert_eq!(genomes.len(), stage.genome_count(), "genomes / stage size");
    assert_eq!(scores.len(), genomes.len(), "scores / genomes");
    let mut next = Vec::with_capacity(genomes.len());
    for (j, group) in stage.groups.iter().enumerate() {
        let range = j * g..(j + 1) * g;
        let mut group_params = params.clone();
        group_params.freeze_tau = group.tau_locked;
        let seed = group_seed(pop_seed, j);
        let mut children = universe::gpu::evolution::evolve(
            &genomes[range.clone()],
            &scores[range],
            &group_params,
            generation,
            seed,
        );
        if mutate_body {
            universe::gpu::body::mutate_organism_population(
                &mut children,
                params.n_elite,
                generation,
                seed,
            );
        }
        next.extend(children);
    }
    next
}

/// Per-genome selection score: mean U (metres) over the genome's K replicas.
pub fn mean_over_replicas(per_slot: &[f64], replicas: usize) -> Vec<f64> {
    assert!(replicas > 0 && per_slot.len() % replicas == 0, "replica blocks");
    per_slot
        .chunks_exact(replicas)
        .map(|block| block.iter().sum::<f64>() / replicas as f64)
        .collect()
}

/// τ summary of one group for the per-generation manifest (seconds).
pub fn tau_summary(genomes: &[Genome]) -> serde_json::Value {
    let mut taus: Vec<f32> = genomes.iter().flat_map(|g| g.tau.iter().map(|d| 1.0 / d)).collect();
    taus.sort_by(f32::total_cmp);
    if taus.is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::json!({
        "min_s": taus[0], "median_s": taus[taus.len() / 2], "max_s": taus[taus.len() - 1],
    })
}

#[cfg(test)]
#[path = "bench_stage_tests.rs"]
mod tests;
