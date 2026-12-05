use super::*;

const E1: &str = r#"{
  "schema": "carro-vivo-stage-v1", "stage": "E1", "genomes_per_group": 6, "selection": "U",
  "groups": [
    {"name": "G0-no-liquid", "liquid": "bypass", "tau_locked": true},
    {"name": "G1-tau-50ms", "liquid": "filter", "tau": {"kind": "band", "centre_s": 0.05, "factor": 1.5}, "tau_locked": true},
    {"name": "G2-tau-150ms", "liquid": "filter", "tau": {"kind": "band", "centre_s": 0.15, "factor": 1.5}, "tau_locked": true},
    {"name": "G3-tau-500ms", "liquid": "filter", "tau": {"kind": "band", "centre_s": 0.5, "factor": 1.5}, "tau_locked": true},
    {"name": "G4-tau-1500ms", "liquid": "filter", "tau": {"kind": "band", "centre_s": 1.5, "factor": 1.5}, "tau_locked": true},
    {"name": "G5-tau-free", "liquid": "filter", "tau": {"kind": "range", "min_s": 0.025, "max_s": 4.0}, "tau_locked": false}
  ]
}"#;

fn founders(stage: &Stage, seed: u64) -> Vec<Genome> {
    let mut genomes: Vec<Genome> = (0..stage.genome_count())
        .map(|i| Genome::random(crate::population_seed_for(seed, i)))
        .collect();
    seed_group_taus(stage, &mut genomes, seed);
    genomes
}

#[test]
fn stage_file_parses_and_rejects_typos() {
    let stage = Stage::parse(E1).unwrap();
    assert_eq!(stage.groups.len(), 6);
    assert_eq!(stage.genome_count(), 36);
    let mask = stage.bypass_mask(4);
    assert_eq!(mask.len(), 144);
    assert!(mask[..24].iter().all(|b| *b) && !mask[24..].iter().any(|b| *b));
    assert!(Stage::parse(&E1.replace("\"selection\": \"U\"", "\"selection\": \"dist\"")).is_err());
    assert!(Stage::parse(&E1.replace("tau_locked\": false", "tau_lockd\": false")).is_err());
    assert!(Stage::parse(&E1.replace("\"centre_s\": 1.5", "\"centre_s\": 3.5")).is_err());
    assert!(Stage::parse(&E1.replace("G2-tau-150ms", "G1-tau-50ms")).is_err());
    let no_tau = E1.replace(
        r#""tau": {"kind": "band", "centre_s": 0.5, "factor": 1.5}, "#,
        "",
    );
    assert!(Stage::parse(&no_tau).is_err(), "a filter group needs a τ spec");
}

#[test]
fn founders_are_seeded_inside_their_band() {
    let stage = Stage::parse(E1).unwrap();
    let genomes = founders(&stage, 1);
    for (gi, genome) in genomes.iter().enumerate() {
        if let Some(spec) = stage.groups[stage.group_of_genome(gi)].tau {
            assert!(tau_in_band(genome, spec), "genome {gi}");
        }
    }
    // Heterogeneous inside the band, not one value repeated.
    let g1 = &genomes[6];
    assert!(g1.tau.iter().any(|d| *d != g1.tau[0]));
}

/// 60 generations of the group operator with arbitrary scores: τ of the locked groups
/// stays in band; the free group drifts; the same run with the lock OFF leaves the band
/// (so the assertion is sensitive: it fails without the lock).
#[test]
fn tau_lock_holds_the_band_for_sixty_generations() {
    let stage = Stage::parse(E1).unwrap();
    let run = |locked: bool| {
        let mut stage = stage.clone();
        if !locked {
            for g in stage.groups.iter_mut() {
                g.tau_locked = false;
            }
        }
        let mut genomes = founders(&stage, 3);
        let start = genomes.clone();
        let params = EvoParams::default();
        for generation in 0..60 {
            let scores: Vec<f64> = (0..genomes.len())
                .map(|i| ((i * 7919 + generation * 104_729) % 1000) as f64)
                .collect();
            genomes = evolve_groups(&stage, &genomes, &scores, &params, generation, 3, true);
        }
        (stage, start, genomes)
    };
    let (stage_on, start, locked) = run(true);
    for (gi, genome) in locked.iter().enumerate() {
        let group = &stage_on.groups[stage_on.group_of_genome(gi)];
        if group.tau_locked {
            if let Some(spec) = group.tau {
                assert!(tau_in_band(genome, spec), "locked genome {gi} left its band");
            }
        }
    }
    let free_changed =
        (30..36).any(|gi| !start[30..36].iter().any(|founder| founder.tau == locked[gi].tau));
    assert!(free_changed, "the free group must keep mutating τ");
    let (stage_off, _, unlocked) = run(false);
    let escaped = (6..30).filter(|gi| {
        let spec = stage_off.groups[stage_off.group_of_genome(*gi)].tau.unwrap();
        !tau_in_band(&unlocked[*gi], spec)
    });
    assert!(escaped.count() > 0, "without the lock τ must leave the band (test sensitivity)");
}

/// `kan_knots` is never mutated by `evolve`, so it carries a group marker. After one
/// generation every child carries its own group's marker, and position 0 of each group
/// is that group's champion, byte-identical.
#[test]
fn champion_never_changes_group_and_passes_intact() {
    let stage = Stage::parse(E1).unwrap();
    let mut genomes = founders(&stage, 5);
    for (gi, genome) in genomes.iter_mut().enumerate() {
        genome.kan_knots[0][0] = stage.group_of_genome(gi) as f32;
    }
    // Global best sits in group 3; every group has its own local best.
    let scores: Vec<f64> = (0..genomes.len())
        .map(|i| if i == 20 { 1e6 } else { ((i * 37) % 11) as f64 })
        .collect();
    let next = evolve_groups(&stage, &genomes, &scores, &EvoParams::default(), 4, 5, true);
    let g = stage.genomes_per_group;
    for (gi, child) in next.iter().enumerate() {
        assert_eq!(child.kan_knots[0][0], stage.group_of_genome(gi) as f32, "child {gi}");
    }
    for j in 0..stage.groups.len() {
        let best = j * g + champion(&scores[j * g..(j + 1) * g]);
        let sha = universe::gpu::evolution::immutable_genome_sha256;
        assert_eq!(sha(&next[j * g]), sha(&genomes[best]), "group {j} champion");
        assert_eq!(next[j * g].organism, genomes[best].organism);
        assert_eq!(next[j * g].tau, genomes[best].tau);
    }
}

#[test]
fn frozen_tau_changes_nothing_but_tau() {
    let parent = Genome::random(9);
    let free = EvoParams { n_elite: 0, tournament_k: 1, p_mutate: 0.5, ..EvoParams::default() };
    let frozen = EvoParams { freeze_tau: true, ..free.clone() };
    let a = universe::gpu::evolution::evolve(std::slice::from_ref(&parent), &[1.0], &free, 2, 7);
    let b = universe::gpu::evolution::evolve(std::slice::from_ref(&parent), &[1.0], &frozen, 2, 7);
    assert_ne!(a[0].tau, parent.tau);
    assert_eq!(b[0].tau, parent.tau);
    assert_eq!(a[0].l1, b[0].l1);
    assert_eq!(a[0].l2, b[0].l2);
    assert_eq!(a[0].slow, b[0].slow);
}

#[test]
fn replica_mean_and_champion() {
    assert_eq!(mean_over_replicas(&[1.0, 3.0, 10.0, 20.0], 2), vec![2.0, 15.0]);
    assert_eq!(champion(&[1.0, 5.0, 5.0, 2.0]), 1);
}

/// R1 of the exam reloads `bench_founders/<group>.bin`: the file must be the genome
/// that ran, or the exam measures a different car than the stage did.
#[test]
fn a_saved_founder_reloads_as_the_genome_that_ran() {
    let stage = Stage::parse(E1).unwrap();
    let genomes = founders(&stage, 1);
    let dir = "/media/llm-data/universe-runs/carro-vivo/e1/scratch";
    if !std::path::Path::new(dir).is_dir() {
        eprintln!("SKIP: {dir} not mounted (this is not a PASS)");
        return;
    }
    let sha = universe::gpu::evolution::immutable_genome_sha256;
    for j in [0usize, 2] {
        let g = &genomes[j * stage.genomes_per_group];
        let path = format!("{dir}/founder-roundtrip-{j}.bin");
        crate::save_genome(g, &path).unwrap();
        let back = crate::load_genome(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let fields: [(&str, bool); 14] = [
            ("l1", back.l1 == g.l1),
            ("l2", back.l2 == g.l2),
            ("kan_knots", back.kan_knots == g.kan_knots),
            ("slow", back.slow == g.slow),
            ("tau", back.tau == g.tau),
            ("sensors", back.sensors == g.sensors),
            ("neuron_alpha", back.neuron_alpha == g.neuron_alpha),
            ("neuron_period_l1", back.neuron_period_l1 == g.neuron_period_l1),
            ("neuron_threshold_l1", back.neuron_threshold_l1 == g.neuron_threshold_l1),
            ("neuron_activation", back.neuron_activation == g.neuron_activation),
            ("gates_w", back.gates_w == g.gates_w),
            ("hip", back.hip == g.hip),
            ("fly", back.fly == g.fly),
            ("organism", back.organism == g.organism),
        ];
        let differ: Vec<&str> = fields.iter().filter(|(_, same)| !same).map(|(n, _)| *n).collect();
        assert!(differ.is_empty() && sha(&back) == sha(g), "group {j}: fields differ {differ:?}");
    }
}

/// Review MEDIUM-1: groups start from the same random genomes; after τ seeding they
/// differ only in τ (and bypass, a row flag outside the genome). Review HIGH-3: the
/// six R1 founders are six different base genomes.
#[test]
fn founders_are_paired_across_groups_and_r1_rows_are_distinct() {
    let stage = Stage::parse(E1).unwrap();
    let g = stage.genomes_per_group;
    let random: Vec<Genome> = (0..stage.genome_count())
        .map(|i| Genome::random(crate::population_seed_for(5, i)))
        .collect();
    let mut paired = paired_founders(&stage, &random);
    seed_group_taus(&stage, &mut paired, 5);
    let without_tau = |x: &Genome| {
        let mut y = x.clone();
        y.tau.iter_mut().for_each(|d| *d = 1.0);
        universe::gpu::evolution::immutable_genome_sha256(&y)
    };
    for j in 1..stage.groups.len() {
        for local in 0..g {
            assert_eq!(
                without_tau(&paired[local]),
                without_tau(&paired[j * g + local]),
                "group {j} genome {local} differs from group 0 beyond τ"
            );
        }
    }
    // τ really differs between two filter groups (G1 50 ms vs G4 1.5 s).
    assert_ne!(paired[g].tau, paired[4 * g].tau);
    let r1: Vec<_> = (0..stage.groups.len())
        .map(|j| without_tau(&paired[j * g + r1_local_index(&stage, j)]))
        .collect();
    let mut unique = r1.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), stage.groups.len(), "six different R1 base genomes");
}
