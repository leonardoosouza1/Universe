//! Selection + mutation: bench groups (with the stage checkpoint) or the ordinary operator over the
//! selection score. Moved verbatim (modsplit step 8).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::generation::*;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::tick::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// Selection + mutation of the generation (bench groups with stage checkpoint, or the ordinary
/// operator over the selection score).
pub(crate) fn select_and_mutate(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_gate: &mut TrackGate, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_sel: &mut SelectionOfGen, generation_idx: usize) {
    let Cli { bench_checkpoint, evolve_learning, evolving_body, lifetime_flags, n_gens, organism_taxi, ref out_dir, pop_seed, ref research_body, research_mutation, research_retention, school_eval_starts, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { .. } = *su_school;
    let TrackGate { research_head_only, .. } = *su_gate;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref bench_fingerprint, ref evo_params, .. } = *su_ident;
    let LoopState { ref mut skill_archive, .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let SelectionOfGen { ref selection_fitness, .. } = *g_sel;
    // ── Evolução (seleção + mutação) ───────────────────────────────────────
    let bench_reproduces = bench.as_ref().is_some_and(|b| b.reproduces());
    // Stage checkpoint (task B3): reproduce after the LAST generation of this process
    // too, so the next chunk starts from exactly the population an uninterrupted run
    // would have used.
    let bench_checkpoint_due = bench_checkpoint && bench_reproduces;
    if (generation_idx + 1 < n_gens || bench_checkpoint_due) && bench_reproduces {
        // carro-vivo: selection and mutation inside each group (stage), or the next
        // exam batch (no selection). The ordinary operator below is skipped.
        let b = bench.as_ref().unwrap();
        let next = b.next_generation(
            generation_idx,
            gen_abs,
            &genomes,
            &selection_fitness,
            &evo_params,
            pop_seed,
            organism_taxi && research_body.is_none(),
        );
        if bench_checkpoint_due {
            let reps = school_batch::representatives(&next, b.k);
            let ids = b.checkpoint_ids(&bench_fingerprint);
            let path = bench_checkpoint::write(&out_dir, gen_abs + 1, &reps, &ids)
                .unwrap_or_else(|e| panic!("bench checkpoint: {e}"));
            println!("  [bench] checkpoint gen {:4} -> {path}", gen_abs + 1);
        }
        if generation_idx + 1 < n_gens {
            *genomes = next;
        }
    }
    if generation_idx + 1 < n_gens && !bench_reproduces {
        // SELEÇÃO sobre a fitness escolhida, não sobre o hodômetro.
        //
        // Aqui estava `&dist_acum` fixo: eu tinha trocado só o que o relatório EXIBE
        // e deixado a seleção premiando hodômetro. As duas condições `--fitness dist`
        // e `--fitness prog` saíam idênticas ao dígito — e eu quase registrei isso
        // como "a fitness não importa". Ela nunca tinha mudado.
        let selection_genomes = school_batch::representatives(&genomes, school_eval_starts);
        *genomes = if research_head_only {
            universe::gpu::evolution::evolve_with_profile(
                &selection_genomes,
                &selection_fitness,
                &evo_params,
                gen_abs,
                pop_seed,
                research_mutation,
            )
        } else {
            universe::gpu::evolution::evolve(
                &selection_genomes,
                &selection_fitness,
                &evo_params,
                gen_abs,
                pop_seed,
            )
        };
        if research_head_only {
            use universe::gpu::evolution::{
                SERVICE_HEAD_ROWS, mutation_hash_hex, prove_mutation_ancestry,
            };
            let proof = prove_mutation_ancestry(&selection_genomes, &genomes);
            assert!(
                proof.all_offspring_match(),
                "head-only mutation changed immutable genes"
            );
            let rows: Vec<_> = proof.parent_indices.iter().enumerate().map(|(i,parent)| {
                let parent = parent.unwrap();
                let changed = SERVICE_HEAD_ROWS.iter().flat_map(|r| r*96..(r+1)*96)
                    .filter(|&k| genomes[i].l2[k].to_bits()!=selection_genomes[parent].l2[k].to_bits()).count();
                serde_json::json!({"offspring":i,"matching_parent":parent,"immutable_sha256":mutation_hash_hex(&proof.offspring_hashes[i]),"service_weights_different_from_matching_parent":changed})
            }).collect();
            std::fs::write(format!("{out_dir}/mutation_proof_gen{gen_abs:04}.json"),
                serde_json::to_vec_pretty(&serde_json::json!({"schema_version":1,"all_match":true,
                    "parent_hashes":proof.parent_hashes.iter().map(mutation_hash_hex).collect::<Vec<_>>(),
                    "motor_behavior_frozen":false,"reason":"shared L2 normalization couples service and motor outputs", "offspring":rows})).unwrap()).expect("mutation proof artifact");
        }
        if organism_taxi && research_body.is_none() && !research_head_only {
            universe::gpu::body::mutate_organism_population(
                &mut *genomes,
                evo_params.n_elite,
                gen_abs,
                pop_seed,
            );
        }
        if evolving_body && research_body.as_deref() != Some("random") && !research_head_only {
            universe::gpu::body::mutate_population(
                &mut *genomes,
                evo_params.n_elite,
                gen_abs,
                pop_seed,
            );
        }
        let mutation_flags = (if evolve_learning { 1 } else { 0 }) | (lifetime_flags & 6);
        if mutation_flags != 0 && !research_head_only {
            for (i, genome) in genomes.iter_mut().enumerate().skip(evo_params.n_elite) {
                let seed = pop_seed
                    ^ (gen_abs as u64).wrapping_mul(0x9e3779b97f4a7c15)
                    ^ (i as u64).wrapping_mul(0xbf58476d1ce4e5b9);
                genome.lifetime = genome.lifetime.mutated(seed, mutation_flags);
            }
        }
        if let Some(archive) = skill_archive.as_ref() {
            let tail = genomes.len() - research_retention;
            let contexts: std::collections::BTreeSet<_> =
                archive.entries().map(|e| e.context()).collect();
            let chosen = contexts
                .iter()
                .nth(gen_abs % contexts.len().max(1))
                .copied();
            let provenance = match chosen {
                Some(context) => archive
                    .reinject_best(
                        &mut *genomes,
                        tail,
                        competence_archive::SourceFilter::Context { context },
                    )
                    .expect("skill reinjection contract"),
                None => Vec::new(),
            };
            let rows: Vec<_> = provenance.iter().map(|p| {
                let copied = format!("{out_dir}/skills/reinjected-gen{gen_abs:04}-slot{:04}.bin",p.destination_index);
                save_genome(&genomes[p.destination_index], &copied).expect("reinjected genotype evidence");
                serde_json::json!({"destination":p.destination_index,"file":copied,
                "genome_sha256":format!("{:x}",Sha256::digest(std::fs::read(&copied).expect("reinjected genotype identity"))),
                "context":p.source_context,"lesson":p.source_lesson,"generation":p.source_generation,
                "score":p.source_score,"successes":p.source_successes,"starts":p.source_starts})}).collect();
            std::fs::write(
                format!("{out_dir}/skill_reinjection_gen{gen_abs:04}.json"),
                serde_json::to_vec_pretty(
                    &serde_json::json!({"schema_version":1,"sources":rows}),
                )
                .unwrap(),
            )
            .expect("skill provenance");
        }
        if school_eval_starts > 1 {
            *genomes = school_batch::expand_replicas(&genomes, school_eval_starts);
        }
    }
}

