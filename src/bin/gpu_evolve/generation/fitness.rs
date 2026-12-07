//! Fitness of a generation: the episode end (n_ticks of this generation, recorders flushed), wall
//! fraction, fitness by `--fitness` mode, the organism / school / bench scores, impact and wall
//! costs with the cost gate, the multitrack score and the selection score. Moved verbatim from the
//! generation loop (modsplit step 8).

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

/// What `base_fitness` hands to the rest of the run.
pub(crate) struct FitnessOfGen {
    pub(crate) fitness: Vec<f64>,
    pub(crate) n_ticks: usize,
    pub(crate) wall_frac: f64,
}

/// End of the episode (n_ticks of this generation, path line, sense report, organism episode json,
/// diagnostics and replay flushed), the wall fraction, and the fitness of every being by `--fitness`.
pub(crate) fn base_fitness(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, g_track: &mut TrackOfGen, g_replay: &mut ReplayOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, g_ticks: &mut TickLoopOut) -> FitnessOfGen {
    let Cli { ref modo_fitness, n_seres, organism_taxi, ref out_dir, .. } = *cli;
    let FirstWorld { ref mut lap_dist, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let ReplayOfGen { ref replay_path, ref mut replay_writer, .. } = *g_replay;
    let StatesOfGen { ref states, .. } = *g_states;
    let Accumulators { ref checkpoint, ref dist_acum, ref portais, ref prog_acum, .. } = *g_acc;
    let TickLoopOut { episode_end_reason, executed_ticks, .. } = *g_ticks;
    let n_ticks = executed_ticks;
    println!("  [gputick] gen {gen_abs} {}", ctx.path_line());
    if sense_compare() {
        ctx.sense_compare_report(&format!("gen {gen_abs}"));
    }
    if organism_taxi {
        std::fs::write(format!("{out_dir}/organism_episode_gen{gen_abs:04}.json"),
            serde_json::json!({"schema_version":1,"end_reason":episode_end_reason,"ticks_executed":executed_ticks,
                "tick_rate":64,"scope":"mechanical execution; learning requires multi-seed evaluation"}).to_string()).expect("episode outcome write");
    }

    if let Some(diagnostics) = ctx.driving_diagnostics.as_mut() {
        diagnostics
            .flush_window(n_ticks, &states)
            .expect("flush driving evidence");
    }
    if let Some(mut writer) = replay_writer.take() {
        if let Err(error) = writer.flush() {
            eprintln!("ERROR --replay {}: {error}", replay_path.display());
            crate::batch::exit(1);
        }
    }

    // ── Custo de parede ────────────────────────────────────────────────────
    // Subtrai da fitness o tempo colado na parede, convertido em metros. Com
    // `--wall-cost 0` nada muda e a linha vira só telemetria: é a condição de controle
    // do experimento pareado, no MESMO binário, sem recompilar entre condições.
    let wall_frac: f64 = {
        let total: u64 = states
            .iter()
            .take(n_seres)
            .map(|s| s.wall_ticks as u64)
            .sum();
        total as f64 / (n_seres as f64 * n_ticks as f64)
    };

    // ── Estatísticas da geração ────────────────────────────────────────────
    // A fitness que a evolução enxerga. Progresso por padrão; `--fitness dist`
    // reproduz o hodômetro antigo, para comparar em vez de assumir.
    let fitness: Vec<f64> = match modo_fitness.as_str() {
        // Hodômetro: o comportamento antigo, mantido como controle.
        "dist" => dist_acum.clone(),
        // Progresso puro: avanço no traçado, sem exigir ordem.
        "prog" => prog_acum.iter().map(|p| p.max(0.0)).collect(),
        // Checkpoints (padrão): setores cruzados EM ORDEM, convertidos em metros para
        // ficar na mesma escala das outras, mais o avanço parcial dentro do setor.
        // Girar em círculo não rende setor novo, então não rende fitness.
        // Checkpoints (padrão): setor cruzado EM ORDEM como parte inteira DOMINANTE,
        // progresso contínuo dentro do setor como desempate FINO.
        //
        // A versão anterior somava `prog_acum × 0.01` — 3,7 m contra degraus de 122 m,
        // 33× menor. O desempate sumia no ruído e 48 seres davam só 5 notas distintas:
        // seleção cega, torneio virava sorteio. Medido nesta sessão.
        //
        // Agora cada checkpoint vale LAP inteiro (garante que quem cruzou mais setores
        // em ordem SEMPRE vence), e o progresso monotônico — que já é contínuo e
        // distinto por ser — ordena dentro do setor. Girar em círculo não rende setor
        // nem progresso monotônico, então continua valendo zero.
        // Centralização (--fitness centro): setor cruzado EM ORDEM (domina) +
        // avanço PONDERADO por proximidade do eixo. Cravar deriva → centro baixo →
        // perde para quem modula e segue o traçado. Não recompensa parar
        // (avanço zero → center_prog zero).
        "centro" => (0..n_seres)
            .map(|i| {
                let sector_count = if PORTAL_CURVA.load(Ordering::Relaxed) {
                    portais.len()
                } else {
                    N_CHECKPOINTS as usize
                };
                let ordered = objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    *lap_dist,
                    sector_count,
                );
                objective_cost::centered_progress_metres(ordered, states[i].center_prog)
            })
            .collect(),
        "checkpoint" => (0..n_seres)
            .map(|i| {
                let sector_count = if PORTAL_CURVA.load(Ordering::Relaxed) {
                    portais.len()
                } else {
                    N_CHECKPOINTS as usize
                };
                objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    *lap_dist,
                    sector_count,
                )
            })
            .collect(),
        "checkpoint-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * *lap_dist + prog_acum[i].max(0.0))
            .collect(),
        "centro-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * *lap_dist + states[i].center_prog.max(0.0))
            .collect(),
        _ => unreachable!("fitness mode validated before GPU setup"),
    };

    FitnessOfGen { fitness, n_ticks, wall_frac }
}

/// Organism-taxi scores: final organism sample, episode rows, the resident fitness, bench measures,
/// the school lesson scores and the organism summary.
pub(crate) fn organism_scores(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, g_taxi: &mut TaxiSetup, g_ticks: &mut TickLoopOut, g_fit: &mut FitnessOfGen, generation_idx: usize) {
    let Cli { organism_taxi, .. } = *cli;
    let BenchPlan { .. } = *su_bench;
    let SchoolPlan { .. } = *su_school;
    let FirstWorld { .. } = *su_world;
    let GpuSetup { .. } = *su_ctx;
    let Population { .. } = *su_pop;
    let CheckpointIdentity { .. } = *su_ident;
    let LoopState { .. } = *su_loop;
    let TrackOfGen { .. } = *g_track;
    let StartOfGen { .. } = *g_start;
    let StatesOfGen { .. } = *g_states;
    let TaxiSetup { .. } = *g_taxi;
    let TickLoopOut { .. } = *g_ticks;
    let FitnessOfGen { .. } = *g_fit;
    if organism_taxi {
        organism_fitness(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_ident, su_loop, g_track, g_start, g_states, g_taxi, g_ticks, g_fit, generation_idx);
    }

    // Safety discounts useful progress instead of subtracting into a zero floor.
    // A subtract-and-clamp objective made both failure modes optimal in sequence:
    // first crashing was free, then standing still beat every negative score.
    // The relative form keeps motion necessary while letting clean motion win.
    // The curriculum gate, when armed, holds the costs at zero until the population's
    // MEDIAN uncosted fitness reaches the threshold. While the gate is shut `fitness`
    // is untouched, so the median read below is the uncosted one by construction.
    // The reading is taken BEFORE the gate is allowed to open and the costs are applied
    // BEFORE it is re-read, in that order, so the generation that crosses the threshold
    // is still scored without the cost and the pressure starts on the next one. Writing
    // it the other way round -- opening the gate first -- charged the crossing
    // generation too, which the six-generation smoke caught by comparing champion
    // genomes against the no-cost arm.
}

/// What `selection_scores` hands to the rest of the run.
pub(crate) struct SelectionOfGen {
    pub(crate) multitrack_eval: Option<(Vec<u64>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>)>,
    pub(crate) selection_fitness: Vec<f64>,
}

/// Impact / wall costs with the cost gate, the `--tracks-per-gen` multitrack score and the
/// selection score (school aggregate, bench, multitrack), plus bench group records.
pub(crate) fn selection_scores(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_taxi: &mut TaxiSetup, g_fit: &mut FitnessOfGen, generation_idx: usize) -> SelectionOfGen {
    let Cli { auditar_visao, centro_simetrico, ref mut cost_gate_open, cost_gate_progress, evolving_body, impact_cost, ref modo_fitness, n_seres, organism_taxi, ref out_dir, ref pistas, same_start, school_bench, school_eval_starts, track_width, tracks_per_gen, wall_cost, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { genome_count, .. } = *su_school;
    let FirstWorld { ref mut lap_dist, ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let LoopState { kan_knots_global, ref mut multitrack_worlds, .. } = *su_loop;
    let TrackOfGen { gen_abs, rotation_idx, .. } = *g_track;
    let StatesOfGen { ref states, .. } = *g_states;
    let TaxiSetup { ref school_aggregates, .. } = *g_taxi;
    let FitnessOfGen { ref mut fitness, n_ticks, .. } = *g_fit;
    let costs_apply = cost_gate_progress.is_none() || *cost_gate_open;
    let uncosted_median = cost_gate_progress
        .filter(|_| !*cost_gate_open)
        .map(|_| objective_cost::population_median(&fitness[..n_seres]));
    if !organism_taxi && costs_apply && (wall_cost > 0.0 || impact_cost > 0.0) {
        let sector_metres = *lap_dist / N_CHECKPOINTS as f64;
        for (score, state) in fitness.iter_mut().zip(&*states) {
            *score = objective_cost::safety_adjusted_score(
                *score,
                state.wall_ticks,
                wall_cost,
                state.collision_energy_j,
                impact_cost,
                sector_metres,
            );
        }
    }
    if let (Some(threshold), Some(median)) = (cost_gate_progress, uncosted_median) {
        if median >= threshold {
            *cost_gate_open = true;
            println!(
                "[cost-gate] gen {generation_idx} median {median:.1} m >= {threshold:.1} m: \
                 wall/impact cost applies from the next generation"
            );
        }
    }
    // ── --tracks-per-gen: the selection score over several tracks (multitrack.rs) ──
    // Every car again on each of the generation's K tracks, canonical start, state
    // reset, own tank, training refuel and life rules. Score = min over tracks of
    // fitness/lap. The training pass above keeps its own logs untouched.
    let multitrack_eval: Option<(Vec<u64>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>)> =
        if let Some(k) = tracks_per_gen {
            let seeds = multitrack::tracks_for_generation(&pistas, rotation_idx, k);
            AUDITAR.store(false, Ordering::Relaxed);
            let (vel_pico, marcha_pico) = (
                VEL_PICO.load(Ordering::Relaxed),
                MARCHA_PICO.load(Ordering::Relaxed),
            );
            let rules = EvalRules {
                own_tank_and_refuel: true,
                earned_life: true,
                preserve_samples: true,
                reset_decision_cache: true,
                training_tick: true,
                centro_simetrico,
            };
            let (cost_w, cost_i) = if costs_apply {
                (wall_cost, impact_cost)
            } else {
                (0.0, 0.0)
            };
            let mut per_track: Vec<Vec<f64>> = Vec::new();
            let mut laps_m: Vec<f64> = Vec::new();
            for &s in &seeds {
                let w = multitrack_worlds.entry(s).or_insert_with(|| {
                    let _q = universe::world::silence_map_diag();
                    VoxelWorld::new(s, track_width)
                });
                let ev = evaluate_on_world(
                    &mut *ctx,
                    &genomes,
                    evolving_body,
                    n_seres,
                    n_ticks,
                    track_width,
                    same_start,
                    &modo_fitness,
                    cost_w,
                    cost_i,
                    w,
                    &kan_knots_global,
                    rules,
                );
                let laps: Vec<f64> = ev.fitness.iter().map(|f| f / ev.lap_m).collect();
                println!(
                    "  [multitrack] gen {gen_abs:4} seed {s} (lap {:.0} m, tank {:.4}): \
                     median {:.0} m ({:.3} laps) max {:.0} m ({:.3} laps) · alive {}/{} \
                     · closed >=1 lap {}",
                    ev.lap_m,
                    ev.tank,
                    multitrack::median(&ev.fitness),
                    multitrack::median(&laps),
                    multitrack::max(&ev.fitness),
                    multitrack::max(&laps),
                    ev.alive.iter().filter(|a| **a).count(),
                    n_seres,
                    ev.laps_closed.iter().filter(|l| **l >= 1).count()
                );
                per_track.push(ev.fitness);
                laps_m.push(ev.lap_m);
            }
            AUDITAR.store(auditar_visao, Ordering::Relaxed);
            VEL_PICO.store(vel_pico, Ordering::Relaxed);
            MARCHA_PICO.store(marcha_pico, Ordering::Relaxed);
            ctx.reload_world(&world);
            let score = multitrack::min_laps_score(&per_track, &laps_m);
            println!(
                "  [multitrack] gen {gen_abs:4} score = min over {} tracks of laps: \
                 median {:.3} max {:.3}",
                seeds.len(),
                multitrack::median(&score),
                multitrack::max(&score)
            );
            Some((seeds, per_track, laps_m, score))
        } else {
            None
        };
    let selection_fitness =
        school_batch::selection_scores(&fitness, school_aggregates.as_deref(), school_bench);
    // carro-vivo stage: one score per genome (mean U over its K replicas).
    let selection_fitness = bench
        .as_mut()
        .and_then(|b| b.take_scores())
        .unwrap_or(selection_fitness);
    // `--tracks-per-gen`: selection, elite and saved champion all use the min-laps score.
    let selection_fitness = match multitrack_eval.as_ref() {
        Some((_, _, _, score)) => score.clone(),
        None => selection_fitness,
    };
    if let Some(b) = bench.as_ref() {
        b.record_groups(gen_abs, &genomes, &selection_fitness, &out_dir);
    }
    if organism_taxi {
        let (objective, evidence_genomes, evidence_replicas) = bench_run::selection_labels(
            bench.as_ref().and_then(|b| b.selection_mode()),
            (
                if school_bench && school_aggregates.is_some() {
                    "school_bench"
                } else { "taxi_production" },
                genome_count,
                school_eval_starts,
            ),
            selection_fitness.len(),
        );
        std::fs::write(
            format!("{out_dir}/selection_gen{gen_abs:04}.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema_version": 1,
                "objective": objective,
                "scores": selection_fitness,
                "genome_count": evidence_genomes,
                "replicas_per_genome": evidence_replicas,
            }))
            .expect("serialize selection evidence"),
        )
        .expect("write selection evidence");
    }

    SelectionOfGen { multitrack_eval, selection_fitness }
}

/// Organism-taxi scores of the generation (the body of `if organism_taxi` in `organism_scores`).
pub(crate) fn organism_fitness(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, g_taxi: &mut TaxiSetup, g_ticks: &mut TickLoopOut, g_fit: &mut FitnessOfGen, generation_idx: usize) {
    let Cli { n_seres, ref out_dir, ref mut school_lesson, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { .. } = *su_school;
    let FirstWorld { .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { .. } = *su_pop;
    let CheckpointIdentity { .. } = *su_ident;
    let LoopState { .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StartOfGen { .. } = *g_start;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let TaxiSetup { .. } = *g_taxi;
    let TickLoopOut { executed_ticks, .. } = *g_ticks;
    let FitnessOfGen { ref mut fitness, .. } = *g_fit;
    ctx.sample_organism(&mut *states)
        .expect("organism final state invalid");
    let rows: Vec<_> = ctx
        .organism_samples
        .iter()
        .enumerate()
        .map(|(slot, body)| {
            let v = &body.values;
            serde_json::json!({"slot":slot,"tick":executed_ticks,"traffic":ctx.traffic_samples.get(slot),"age_seconds":v[3],"alive":v[29],
            "energy_j":v[0],"water_kg":v[1],"material_kg":v[2],"engine_temp_c":v[9]-273.15,
            "engine_wear":v[6],"tire_wear":v[7],"integrity":v[8],"maturity":v[4],
            "fatigue":v[5],"distance_m":v[98],"collision_energy_j":v[100],"impact_ticks":v[101],
            "brake_ticks":v[102],"task_progress_score":v[127],
            "money":v[64],"deliveries":v[68],"paid_repair_j":v[11],"paid_growth_j":v[12],
            "task_key":v[31],"task_best_remaining_m":v[61],"task_initial_remaining_m":v[62],
            "fitness_components":{"events":1000.0*v[68],"task_progress":v[127],"money":v[64],
                "age":0.001*v[3],"alive_bonus":10.0*v[29],"integrity_penalty":-100.0*(1.0-v[8]),
                "death_penalty":-100.0*(1.0-v[29]),"total":universe::organism_scenario::fitness(body)}})
        })
        .collect();
    std::fs::write(
        format!("{out_dir}/organism_result_gen{gen_abs:04}.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .expect("organism results write");
    *fitness = ctx
        .organism_samples
        .iter()
        .map(universe::organism_scenario::fitness)
        .collect();
    if let (Some(b), Some(measures)) = (bench.as_mut(), ctx.bench_measures.as_ref()) {
        let counters = measures
            .read(&ctx.device, &ctx.queue, n_seres)
            .expect("bench measures readback");
        b.after_generation(gen_abs, &counters, &ctx.organism_samples, 1.0 / 64.0, &out_dir);
    }
    if let (Some(lesson), Some(school)) = (*school_lesson, su_ctx.ctx.school.as_ref()) {
        school_scores(cli, su_school, su_world, su_ctx, su_pop, su_ident, su_loop, g_track, g_start, g_states, g_taxi, g_fit, generation_idx, lesson, school);
    }
    let sample_count = su_ctx.ctx.organism_samples.len().max(1) as f64;
    println!(
        "{}",
        driving_diagnostics::taxi_generation_summary(
            gen_abs,
            su_ctx.ctx.organism_samples
                .iter()
                .filter(|b| b.values[29] > 0.5)
                .count(),
            n_seres,
            su_ctx.ctx.organism_samples
                .iter()
                .filter(|b| b.values[90] > 0.5)
                .count(),
            su_ctx.ctx.organism_samples
                .iter()
                .filter(|b| b.values[65] > 0.5)
                .count(),
            su_ctx.ctx.organism_samples
                .iter()
                .map(|b| b.values[68] as u64)
                .sum::<u64>(),
            su_ctx.ctx.organism_samples
                .iter()
                .filter(|b| b.values[69] > 0.5)
                .count(),
            su_ctx.ctx.organism_samples
                .iter()
                .map(|b| b.values[101].max(0.0) as u64)
                .sum(),
            su_ctx.ctx.organism_samples
                .iter()
                .map(|b| b.values[127] as f64)
                .sum::<f64>()
                / sample_count,
            su_ctx.ctx.organism_samples
                .iter()
                .map(|b| b.values[0] as f64)
                .sum::<f64>()
                / sample_count,
            su_ctx.ctx.organism_samples
                .iter()
                .map(|b| b.values[1] as f64)
                .sum::<f64>()
                / sample_count,
        )
    );
}

/// School lesson scores of the generation (the body of `if let (Some(lesson), Some(school))` in
/// `organism_fitness`).
pub(crate) fn school_scores(cli: &mut Cli, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &GpuSetup, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, g_taxi: &mut TaxiSetup, g_fit: &mut FitnessOfGen, generation_idx: usize, lesson: universe::gpu::school::Lesson, school: &universe::gpu::school::SchoolGpu) {
    let Cli { driving_diagnostics_on, n_seres, ref out_dir, research_linear, research_retention, ref mut research_start_distance, ruido_drop, ruido_sigma, school_bench, school_cross_city, school_curriculum, school_eval_starts, school_select, school_service_legacy, ref mut school_shared_pick, school_shared_start, school_start_fold, taxi_reference_witness, .. } = *cli;
    let SchoolPlan { genome_count, school_horizon_ticks, .. } = *su_school;
    let FirstWorld { ref service_course, .. } = *su_world;
    let GpuSetup { ref ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref checkpoint_config, .. } = *su_ident;
    let LoopState { ref mut research_distance_index, ref mut school_coverage, ref mut school_last_p_hat, ref mut school_lesson_index, ref mut skill_archive, .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StartOfGen { ref research_context, ref school_starts, .. } = *g_start;
    let StatesOfGen { spawn_rotation, .. } = *g_states;
    let TaxiSetup { ref mut school_aggregates, .. } = *g_taxi;
    let FitnessOfGen { ref mut fitness, .. } = *g_fit;
    use universe::gpu::school::*;
    let records = school
        .download(&ctx.device, &ctx.queue, n_seres)
        .expect("school records");
    let rows: Vec<_> = records
        .iter()
        .enumerate()
        .map(|(slot, r)| {
            let v = &ctx.organism_samples[slot].values;
            let mut row = record_json(r, v[0], v[98]);
            row["slot"] = serde_json::json!(slot);
            row["genome"] = serde_json::json!(slot / school_eval_starts);
            row["replica_start"] = serde_json::json!(slot % school_eval_starts);
            row["alive"] = serde_json::json!(v[29] > 0.5);
            row["integrity"] = serde_json::json!(v[8]);
            row["impacts_lifetime"] = serde_json::json!(v[101]);
            row["collision_energy_lifetime_j"] = serde_json::json!(v[100]);
            row["refusal_code"] = serde_json::json!(v[69]);
            row["contact_ticks_lifetime"] = serde_json::json!(v[99]);
            row["elite_same_genome"] =
                serde_json::json!(slot == 0 && generation_idx > 0);
            if let Some(starts) = school_starts.as_ref() {
                let start_index = if school_eval_starts > 1 {
                    school_batch::start_index(
                        slot,
                        school_eval_starts,
                        starts.len(),
                        generation_idx * school_eval_starts,
                    )
                } else {
                    (slot + spawn_rotation) % starts.len()
                };
                let g = &starts[start_index];
                row["start_index"] = serde_json::json!(start_index);
                row["start"] = serde_json::json!([g.start[0], g.start[1]]);
                row["forward"] = serde_json::json!([g.forward[0], g.forward[1]]);
            }
            row
        })
        .collect();
    if driving_diagnostics_on {
        diagnostic_candidates::save(
            std::path::Path::new(&out_dir),
            gen_abs,
            &genomes,
            &records,
            &rows,
        )
        .expect("diagnostic candidate checkpoints");
    }
    let record_vectors: Vec<Vec<f32>> =
        records.iter().map(|record| record.to_vec()).collect();
    let aggregates = school_batch::aggregate_school_batch(
        &record_vectors,
        genome_count,
        school_eval_starts,
        school_select,
    );
    let aggregate_rows: Vec<_> = aggregates
        .iter()
        .map(|aggregate| serde_json::json!({
            "genome": aggregate.genome,
            "selection_score": if school_bench { aggregate.score } else { fitness[aggregate.genome] },
            "selection_objective": if school_bench { "school_bench" } else { "taxi_production" },
            "school_score": aggregate.score,
            "mean_score": aggregate.mean_score,
            "worst_score": aggregate.worst_score,
            "worst_failure_penalty": aggregate.worst_failure_penalty,
            "successes": aggregate.successes,
            "failures": aggregate.failures,
            "deaths": aggregate.deaths,
            "starts": aggregate.starts,
        }))
        .collect();
    let count = |status: u32| {
        records
            .iter()
            .filter(|r| r[R_STATUS] as u32 == status)
            .count()
    };
    let attempts = n_seres;
    let successes = count(STATUS_SUCCESS);
    let mut by_code = serde_json::Map::new();
    for code in 1..=18u32 {
        let k = records
            .iter()
            .filter(|r| {
                r[R_STATUS] as u32 == STATUS_FAILED && r[R_FAIL_CODE] as u32 == code
            })
            .count();
        if k > 0 {
            by_code.insert(fail_code_name(code).to_string(), serde_json::json!(k));
        }
    }
    let mut progress: Vec<f32> = records.iter().map(|r| r[R_PROGRESS]).collect();
    progress.sort_by(|a, b| a.total_cmp(b));
    let mut scores: Vec<f32> = records.iter().map(|r| r[R_SCORE]).collect();
    scores.sort_by(|a, b| a.total_cmp(b));
    let deaths = ctx
        .organism_samples
        .iter()
        .filter(|b| b.values[29] <= 0.5)
        .count();
    let mut summary = serde_json::json!({
        "generation": gen_abs, "lesson": lesson.name(), "horizon_ticks": school_horizon_ticks,
        "attempts": attempts, "successes": successes, "failures": count(STATUS_FAILED),
        "truncated": count(STATUS_TRUNCATED), "running": count(STATUS_RUNNING),
        "failures_by_code": by_code, "deaths": deaths,
        "competence_p_hat": (successes as f64 + 1.0) / (attempts as f64 + 2.0),
        "progress_median": progress[progress.len() / 2], "progress_mean": progress.iter().sum::<f32>() / progress.len() as f32,
        "score_median": scores[scores.len() / 2], "score_max": scores[scores.len() - 1],
        "energy_spent_mean_j": rows.iter().map(|r| r["energy_spent_j"].as_f64().unwrap_or(0.0)).sum::<f64>() / attempts as f64,
        "contact_ticks_total": records.iter().map(|r| r[R_CONTACT_TICKS]).sum::<f32>(),
        "elite_same_genome": generation_idx > 0,
        "elite_status": status_name(records[0][R_STATUS] as u32), "elite_progress": records[0][R_PROGRESS],
        "mode": if school_bench { "bench" } else { "life" },
        "curriculum": school_curriculum.unwrap_or("fixed"), "curriculum_index": school_lesson_index,
        "start_fold": school_start_fold.name(),
        "start_assignment": school_shared_start.map_or("per_slot_rotated_by_hash", |m| m.name()),
        "shared_start": school_shared_pick.map(|(index, count)| serde_json::json!({"index": index, "count": count})),
        "genome_count": genome_count, "eval_starts_per_genome": school_eval_starts,
        "aggregates": aggregate_rows,
        "beings": rows,
    });
    *school_last_p_hat = if school_service_legacy {
        Some((successes as f64 + 1.0) / (attempts as f64 + 2.0))
    } else if school_shared_start.is_none() {
        let evidence: Vec<_> = summary["beings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["start_index"].as_u64().expect("recorded start index") as usize,
                    row["success"].as_bool().unwrap_or(false),
                )
            })
            .collect();
        school_coverage.observe(school_starts.as_ref().unwrap().len(), &evidence)
    } else {
        None
    };
    let mut per_start = std::collections::BTreeMap::<u64, (usize, usize)>::new();
    for row in summary["beings"].as_array().unwrap() {
        if let Some(index) = row["start_index"].as_u64() {
            let count = per_start.entry(index).or_default();
            count.0 += usize::from(row["success"].as_bool().unwrap_or(false));
            count.1 += 1;
        }
    }
    summary["per_start_outcomes"] = serde_json::json!(per_start.iter().map(|(index, (passed, total))|
        serde_json::json!({"start_index": index, "successes": passed, "attempts": total})).collect::<Vec<_>>());
    summary["research"] = research_contract::configuration(
        *research_start_distance,
        research_linear,
        research_retention,
        taxi_reference_witness,
        motor_head_linear(),
    );
    summary["cross_city"] = serde_json::json!(school_cross_city);
    summary["powertrain_penalty_active"] =
        serde_json::json!(statics::organism_powertrain_v2() && !school_service_legacy);
    summary["event_span"] = serde_json::json!("judged_attempt_frozen_at_outcome_v1");
    summary["judge_revision"] = serde_json::json!(if school_service_legacy {
        "legacy-with-frozen-evidence-v1"
    } else {
        if school_cross_city {
            "service-v2-cross-city-v1"
        } else if statics::organism_powertrain_v2() {
            "service-v2-powertrain-v2"
        } else {
            "service-v2-banked-pickup-frozen-evidence-v1"
        }
    });
    summary["research"]["service_course"] =
        serde_json::json!(service_course.as_ref().map(|c| &c.metadata));
    summary["research"]["blocked_policy"] = serde_json::json!(
        "no-route-or-service-progress-v2; limit_s=max(20,min(180,0.5*budget_ticks/64))"
    );
    summary["research"]["noise_sigma_i8"] = serde_json::json!(ruido_sigma);
    summary["research"]["dropout_probability"] = serde_json::json!(ruido_drop);
    summary["research"]["curriculum_stage"] =
        serde_json::json!(research_distance_index);
    summary["research"]["prepared_delivery_starts_onboard"] = serde_json::json!(
        research_start_distance.is_some() && lesson == Lesson::Delivery
    );
    summary["promotion_window_min_success_rate"] = serde_json::json!(school_last_p_hat);
    summary["promotion_basis"] = serde_json::json!(if school_service_legacy {
        "legacy_population_mean"
    } else {
        "minimum_per_start_over_complete_population_window"
    });
    std::fs::write(
        format!("{out_dir}/school_result_gen{gen_abs:04}.json"),
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .expect("school results write");
    if school_bench {
        *fitness = records.iter().map(|r| r[R_SCORE] as f64).collect();
    }
    if let Some(archive) = skill_archive.as_mut() {
        let candidates = school_batch::representatives(&genomes, school_eval_starts);
        let scores: Vec<_> = aggregates.iter().map(|a| a.score).collect();
        let passed: Vec<_> = aggregates.iter().map(|a| a.successes).collect();
        archive
            .observe(
                &research_context,
                lesson.name(),
                &candidates,
                &scores,
                &passed,
                school_eval_starts,
                gen_abs,
            )
            .expect("competence archive contract");
        let dir = std::path::Path::new(&out_dir).join("skills");
        std::fs::create_dir_all(&dir).expect("skill checkpoint directory");
        let entries: Vec<_> = archive.entries().enumerate().map(|(index, entry)| {
            let path = dir.join(format!("gen{gen_abs:04}-skill{index:02}.bin"));
            save_genome(entry.genome(), path.to_str().expect("UTF-8 skill path")).expect("skill checkpoint");
            serde_json::json!({"file":path,"genome_sha256":format!("{:x}",Sha256::digest(std::fs::read(&path).expect("skill identity"))),"context":entry.context(),"lesson":entry.lesson(),
                "generation":entry.generation(),"score":entry.score(),"successes":entry.successes(),"starts":entry.starts()})
        }).collect();
        std::fs::write(dir.join(format!("archive_gen{gen_abs:04}.json")),
            serde_json::to_vec_pretty(&serde_json::json!({"schema_version":1,"entries":entries,"implementation_sha256":checkpoint_config["implementation_sha256"],"configuration_sha256":format!("{:x}",Sha256::digest(serde_json::to_vec(&checkpoint_config).unwrap())),
                "claim":"complete success on this batch; not frozen-policy generalization"})).unwrap()).expect("archive manifest");
    }
    *school_aggregates = Some(aggregates);
    let pickup_requests = records
        .iter()
        .map(|r| r[R_PICKUP_REQUESTS] as u64)
        .sum::<u64>();
    let dropoff_requests = records
        .iter()
        .map(|r| r[R_DROPOFF_REQUESTS] as u64)
        .sum::<u64>();
    let refusals = records.iter().filter(|r| r[R_REFUSAL_CODE] > 0.5).count();
    println!(
        "  [school] generation={gen_abs} lesson={} success={successes}/{attempts} failed={} truncated={} deaths={deaths} pickup_requests={pickup_requests} dropoff_requests={dropoff_requests} refusals={refusals} p_hat={:.3} progress_median={:.3} score_median={:.1} score_max={:.1} codes={}",
        lesson.name(),
        count(STATUS_FAILED),
        count(STATUS_TRUNCATED),
        (successes as f64 + 1.0) / (attempts as f64 + 2.0),
        progress[progress.len() / 2],
        scores[scores.len() / 2],
        scores[scores.len() - 1],
        serde_json::Value::Object(by_code.clone())
    );
}

