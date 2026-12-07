//! Per-generation writers: the leader replay (all beings, 16 Hz), body record, hippocampus
//! rows, and the replay capacity normalisation. Moved verbatim (modsplit step 6).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::generation::*;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `open_writers` hands to the rest of the run.
pub(crate) struct ReplayOfGen {
    pub(crate) n_grav: usize,
    pub(crate) replay_life_capacity: f64,
    pub(crate) replay_path: std::path::PathBuf,
    pub(crate) replay_writer: Option<universe::replay::ReplayWriter>,
    pub(crate) t_gen: Instant,
}

/// Leader replay writer (every being up to 255, 16 Hz), body record, hippocampus rows writer and
/// the replay life capacity of this generation.
pub(crate) fn open_writers(cli: &mut Cli, su_fly: &mut FlyPlan, su_bench: &mut BenchPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, g_track: &mut TrackOfGen, generation_idx: usize) -> ReplayOfGen {
    let Cli { adaptive_curriculum_on, brain_control_direct, driving_diagnostics_on, ecology_on, erase_fast_memory, evolve_learning, evolving_body, ref fly_spiking_trace_path, impact_cost, lifetime_flags, ref modo_fitness, n_gens, n_seres, n_ticks, navigation_observation, organism_taxi, ref out_dir, piece_stats_on, piloto, piloto_sensor, pop_seed, replay_every, ref replay_gens, ref research_body, research_linear, research_retention, ref mut research_start_distance, retomar_mix, ruido_drop, ruido_sigma, ref mut school_lesson, silence_channels, start_formation, tau_hetero, tau_semeado, taxi_reference_witness, track_width, wall_cost, .. } = *cli;
    let FlyPlan { ref ablation_plan, .. } = *su_fly;
    let BenchPlan { ref mut bench, driving_reflex_birth, .. } = *su_bench;
    let FirstWorld { ref service_course, ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { elite_carregado_do_checkpoint, ref mut genomes, .. } = *su_pop;
    let TrackOfGen { gen_abs, seed_gen, .. } = *g_track;
    // ── REPLAY do líder ────────────────────────────────────────────────────
    // O `gpu_evolve` não gravava replay nenhum: `grep ReplayWriter` devolvia zero.
    // Sem isso não há como o Leonardo VER o que os seres fazem — só médias. Grava a
    // 16 Hz (1 quadro a cada 4 ticks) o ser que está na frente.
    let replay_path = std::path::PathBuf::from(&out_dir)
        .join(format!("gen{gen_num:04}.replay", gen_num = gen_abs));
    let _ = std::fs::create_dir_all(&out_dir);
    body_evolution::record_with_control(
        &out_dir,
        gen_abs,
        &genomes,
        evolving_body,
        research_body.as_deref(),
    )
    .expect("write body population provenance");
    // C1 — `hip_gen<N>.f32`: being 0's memory and bias, one row per tick. Opened here
    // so it lands in `--out` with the replay, never next to the source (rule 5 of this
    // project's CLAUDE.md). Small: 13 f32 × ticks ≈ 1 MB at 20 000 ticks.
    ctx.hip_writer = if hippocampus_on() {
        let hip_path = std::path::PathBuf::from(&out_dir)
            .join(format!("hip_gen{gen_num:04}.f32", gen_num = gen_abs));
        match std::fs::File::create(&hip_path) {
            Ok(f) => Some(std::io::BufWriter::new(f)),
            Err(e) => {
                eprintln!("[hipocampo] could not open {}: {e}", hip_path.display());
                None
            }
        }
    } else {
        None
    };
    // TODOS os seres, não só o líder.
    //
    // Gravar só quem está na frente esconde exatamente o que interessa: por que os
    // OUTROS 47 pararam, onde cada um travou, se falham no mesmo ponto ou em pontos
    // diferentes. Com um ser por replay a resposta para "por que só 2 de 60 passam" é
    // inalcançável por construção.
    let n_grav = n_seres.min(255);
    // `seed_gen` (não mais 9001 hardcoded): com rotação ligada, gravar sempre
    // 9001 faria o replay MENTIR sobre qual pista produziu aquele arquivo —
    // risco item do mapa P1. Sem `--pistas`, `seed_gen == 9001` sempre, e este
    // campo do arquivo fica idêntico ao que já era.
    let replay_this_gen = match replay_gens.as_ref() {
        Some(list) => list.contains(&gen_abs),
        None => generation_idx % replay_every == 0 || generation_idx + 1 == n_gens,
    };
    // Normalize against this mode's actual resource capacity, not the life-earn
    // cap when a fixed-horizon run starts with a different budget.
    let replay_life_capacity = if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
        life_cap().max(1) as f64
    } else {
        n_ticks.max(1) as f64
    };
    let replay_writer = if replay_this_gen {
        let writer = universe::replay::ReplayWriter::create(
            &replay_path,
            universe::replay::SOURCE_CORTEX,
            n_grav as u8,
            64.0,
            seed_gen,
        )
        .unwrap_or_else(|error| {
            eprintln!("ERROR --replay {}: {error}", replay_path.display());
            crate::batch::exit(1);
        });
        let metadata_path = replay_path.with_extension("meta.json");
        // organism-taxi-v1: context.rs::sample_organism maps body[29] alive to 1/0;
        // the legacy tick budget never exists there, so the replay says so.
        let (replay_life_capacity_meta, life_semantics_meta, life_model_meta) = if organism_taxi
        {
            (
                1.0,
                "alive_flag",
                "organism-alive-flag: body[29]>0.5 -> 1 else 0",
            )
        } else {
            (
                replay_life_capacity,
                "remaining_tick_budget",
                "legacy-remaining-tick-budget",
            )
        };
        let navigation_observation_meta = organism_taxi.then_some(navigation_observation);
        let mut metadata = serde_json::json!({
            "schema_version": 1,
            "source": "gpu_evolve",
            "tick_rate": 64.0,
            "sample_every": 4,
            "world_seed": seed_gen,
            "generation": gen_abs,
            "wall_cost_per_second": wall_cost,
            "wall_cost_objective_version": 2,
            "retina_road_view_m": universe::visao::road_view_range(),
            "road_view_calibration_version": 2,
            "no_holes": universe::world::NO_HOLES.load(Ordering::Relaxed),
            "terrain": universe::replay::terrain::snapshot(&world),
            "terrain_provenance": "recorded_world_grid",
            "track_width": track_width,
            "frame_phase": "post_physics",
            "sensor_phase": "pre_physics",
            "sensor_source": "captured_cpu_queries",
            "wall_probes_recorded": true,
            "driving_diagnostics": driving_diagnostics_on,
            "fast_memory_erased_each_decision": erase_fast_memory,
            "frame_tick_semantics": "tick4_post_physics_brain64_to_body64",
            "brain_model": if research_linear { "linear-wave-v2" } else if fly_spiking() { "fly_spiking" } else if fly_brain() { "fly_rate" } else { "native" },
            "brain_control": if brain_control_direct { "direct" } else { "legacy" },
            "controller_kind": if taxi_reference_witness { "diagnostic_pilot" } else if piloto != 0.0 || piloto_sensor != 0.0 || ctx.piloto_formula.is_some() || ctx.piloto_forja.is_some() { "diagnostic_pilot" } else if research_linear { "learned_linear_wave_with_spline_motor" } else { "neural" },
            "planned_ticks": n_ticks,
            "population_seed": pop_seed,
            "checkpoint_loaded": elite_carregado_do_checkpoint,
            "checkpoint_mix": if elite_carregado_do_checkpoint { Some(retomar_mix) } else { None },
            // The replay records being zero. On resume that slot is the exact
            // checkpoint and both tau initialisers deliberately preserve it. The
            // old metadata reported the CLI default (`tau_semeado`) instead of the
            // mutation that actually happened, causing exact champion exports to
            // reject valid checkpoints.
            "tau_reseeded": bench.is_none() && !elite_carregado_do_checkpoint && (tau_semeado || tau_hetero),
            "start_formation": start_formation,
            "brain_trace_path": fly_spiking_trace_path.as_ref().and_then(|path| std::fs::canonicalize(path).ok()).map(|path| path.to_string_lossy().into_owned()),
            "fuel_enabled": FUEL_ON.load(Ordering::Relaxed),
            "fuel_capacity": FUEL_TANK.load(Ordering::Relaxed),
            "life_capacity": replay_life_capacity_meta,
            "life_semantics": life_semantics_meta,
            "life_frame_field": "hp_norm",
            "arc_semantics": "odometer_m",
            "retina_recorded": false,
            "neural_summary_recorded": false,
            "laps_recorded": true,
            "raw_intents_recorded": replay_this_gen,
        });
        metadata["retina_geometry"] =
            serde_json::json!(universe::visao::retina_geometry_name());
        metadata["wheel_integration"] =
            serde_json::json!(if statics::organism_stable_wheels() {
                "implicit-2stage-v2-tcs-gain-100ms"
            } else {
                "explicit-v1-instant-tcs"
            });
        metadata["silence_channels"] = serde_json::json!(
            silence_channels
                .iter()
                .filter(|(lo, hi)| hi > lo)
                .map(|(lo, hi)| format!("{lo}-{hi}"))
                .collect::<Vec<_>>()
        );
        metadata["research"] = research_contract::configuration(
            *research_start_distance,
            research_linear,
            research_retention,
            taxi_reference_witness,
            motor_head_linear(),
        );
        metadata["research"]["noise_sigma_i8"] = serde_json::json!(ruido_sigma);
        metadata["research"]["dropout_probability"] = serde_json::json!(ruido_drop);
        metadata["research"]["prepared_delivery_starts_onboard"] = serde_json::json!(
            research_start_distance.is_some()
                && *school_lesson == Some(universe::gpu::school::Lesson::Delivery)
        );
        metadata["research"]["service_course"] =
            serde_json::json!(service_course.as_ref().map(|c| &c.metadata));
        metadata["body_evolution_enabled"] = serde_json::json!(evolving_body);
        metadata["life_model"] = serde_json::json!(life_model_meta);
        metadata["navigation_observation"] = serde_json::json!(navigation_observation_meta);
        metadata["lifetime_flags"] = serde_json::json!(lifetime_flags);
        metadata["evolve_learning"] = serde_json::json!(evolve_learning);
        metadata["adaptive_curriculum"] = serde_json::json!(adaptive_curriculum_on);
        metadata["ecology"] = serde_json::json!(ecology_on);
        metadata["ecology_lineage_scope"] = serde_json::json!(
            "generation; resumed genomes become fresh founders, acquired state is not resumed"
        );
        metadata["body_model"] = serde_json::json!("capacity_mass_tradeoff_v1");
        metadata["body_population_file"] =
            serde_json::json!(format!("body_gen{gen_abs:04}.json"));
        metadata["counterfactual_ablation"] = ablation_plan
            .as_ref()
            .map(|plan| {
                serde_json::json!({
                    "being": plan.being(),
                    "targets": plan.canonical_spec(),
                    "requested_world_tick": plan.from_tick(),
                    "effective_tick_semantics": "first neural dispatch at or after requested_world_tick"
                })
            })
            .unwrap_or(serde_json::Value::Null);
        metadata["population_tau_reseeded"] =
            serde_json::json!(if elite_carregado_do_checkpoint {
                tau_hetero && n_seres > 1
            } else {
                // The carro-vivo bench skips the sensory τ prior (stage groups or loaded genomes own τ).
                bench.is_none() && (tau_semeado || tau_hetero)
            });
        metadata["motor_head"] =
            serde_json::json!(if motor_head_linear() || taxi_reference_witness {
                "linear"
            } else {
                "spline"
            });
        metadata["slow_kinematics"] = serde_json::json!(if slow_canonical_kinematics() {
            "canonical"
        } else {
            "legacy"
        });
        metadata["wall_probes"] = serde_json::json!(if continuous_wall_probes() {
            "continuous"
        } else {
            "legacy"
        });
        metadata["throttle_arbitration"] =
            serde_json::json!(if throttle_arbitration_signed() {
                "signed"
            } else {
                "legacy"
            });
        metadata["reverse_controller"] = serde_json::json!(if reverse_controller_v2() {
            "v2"
        } else {
            "legacy"
        });
        metadata["motor_trace_source"] = serde_json::json!("native_action_mapper_v1");
        metadata["driving_reflex_birth"] = serde_json::json!(driving_reflex_birth);
        metadata["impact_cost_metres_per_kilojoule"] = serde_json::json!(impact_cost);
        metadata["impact_cost_objective_version"] = serde_json::json!(1);
        metadata["damage_scale"] = serde_json::json!(DANO_ESCALA.load(Ordering::Relaxed));
        metadata["impact_energy_to_failure_j"] =
            serde_json::json!(survival::IMPACT_ENERGY_TO_FAILURE_J);
        metadata["life_earn_ticks_per_new_progress_metre"] = if organism_taxi {
            serde_json::Value::Null
        } else {
            serde_json::json!(LIFE_EARN.load(Ordering::Relaxed))
        };
        metadata["fitness_mode"] = serde_json::json!(modo_fitness);
        metadata["refuel_each_sector"] = serde_json::json!(SETOR_PAGA.load(Ordering::Relaxed));
        metadata["refuel_laps"] = serde_json::json!(REFUEL_LAPS.load(Ordering::Relaxed));
        metadata["hole_damage_fraction"] = serde_json::json!(survival::HOLE_DAMAGE_FRACTION);
        // `--piece-stats` (#292): which lap interval is which piece (absent without it,
        // so the metadata of every other run keeps its bytes).
        if piece_stats_on {
            if let Some((_, table)) = piece_table_for(seed_gen, &world) {
                metadata["piece_table"] = table;
            }
        }
        let data = serde_json::to_vec_pretty(&metadata).unwrap_or_else(|error| {
            eprintln!(
                "ERROR --replay metadata {}: {error}",
                metadata_path.display()
            );
            crate::batch::exit(1);
        });
        std::fs::write(&metadata_path, data).unwrap_or_else(|error| {
            eprintln!(
                "ERROR --replay metadata {}: {error}",
                metadata_path.display()
            );
            crate::batch::exit(1);
        });
        Some(writer)
    } else {
        None
    };
    ctx.replay_capture = replay_this_gen;
    ctx.replay_raw_motor.clear();
    let t_gen = Instant::now();

    ReplayOfGen { n_grav, replay_life_capacity, replay_path, replay_writer, t_gen }
}

