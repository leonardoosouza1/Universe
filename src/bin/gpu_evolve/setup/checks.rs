//! Cross-flag refusals and the values derived from the flags before any world or GPU
//! exists: ablation plan, fly map, bench, school contract, mutation rates of the motor
//! rows. Prints the run banner. Moved verbatim from `run()` (modsplit step 2).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `school_and_organism` hands to the rest of the run.
pub(crate) struct SchoolPlan {
    pub(crate) genome_count: usize,
    pub(crate) motor_p_mutate: f32,
    pub(crate) motor_sigma: f32,
    pub(crate) provenance: serde_json::Value,
    pub(crate) school_contract: universe::gpu::school::LessonContract,
    pub(crate) school_horizon_ticks: u32,
}

/// Refusals for school / organism-taxi / libm flags, run provenance, school contract, the
/// P1.7 banner and the motor-row mutation rates.
pub(crate) fn school_and_organism(cli: &mut Cli, argv: &Vec<String>) -> SchoolPlan {
    let Cli { ref args, ecology_on, ref mut ecology_progress, evo_hip_p, evo_hip_sigma, evo_motor_p_mutate, evo_motor_sigma, evo_n_elite, evo_p_mutate, evo_sigma, evo_tourney, evolving_body, fuel_on, impact_cost, lifetime_flags, ref modo_fitness, n_gens, ref mut n_seres, n_ticks, navigation_observation, organism_taxi, plasticity_freeze_after, pop_seed, research_linear, ref resume_state, school_bench, school_eval_starts, school_horizon, school_lesson, ref school_lessons, school_shared_start, school_stop_envelope, school_stop_zone_entry_min_mps, sem_ativacao_heterogenea, sem_limiar_neuronal, sem_memoria_neuronal, sem_periodo_neuronal, snapshot_every, taxi_reference_witness, wall_cost, .. } = *cli;
    if statics::organism_legacy_tire_frame() && !organism_taxi {
        eprintln!("--organism-legacy-tire-frame requires the organism-taxi-v1 scenario");
        crate::batch::exit(2);
    }
    if statics::organism_powertrain_v2()
        && (!organism_taxi
            || research_linear
            || taxi_reference_witness
            || fly_brain()
            || fly_spiking())
    {
        eprintln!(
            "--organism-powertrain-v2 requires the native organism-taxi-v1 controller (10 active intents)"
        );
        crate::batch::exit(2);
    }
    if statics::organism_stable_wheels()
        && (!organism_taxi || statics::organism_legacy_tire_frame())
    {
        eprintln!(
            "--organism-stable-wheels requires organism-taxi-v1 with the corrected tire frame"
        );
        crate::batch::exit(2);
    }
    if statics::organism_legacy_pedals() && !organism_taxi {
        eprintln!("--organism-legacy-pedals requires the organism-taxi-v1 scenario");
        crate::batch::exit(2);
    }
    if statics::organism_signed_brake() && !organism_taxi {
        eprintln!("--organism-signed-brake requires the organism-taxi-v1 scenario");
        crate::batch::exit(2);
    }
    if statics::organism_brake_priority()
        && (!organism_taxi
            || statics::organism_legacy_pedals()
            || statics::organism_signed_brake()
            || taxi_reference_witness)
    {
        eprintln!(
            "--organism-brake-priority requires native taxi exclusive unsigned pedals; no witness"
        );
        crate::batch::exit(2);
    }
    if statics::organism_signed_brake() && statics::organism_legacy_pedals() {
        eprintln!("--organism-signed-brake needs the exclusive net; drop --organism-legacy-pedals");
        crate::batch::exit(2);
    }
    if shadow_inject().is_some() && !shadow_host_check() {
        eprintln!("ERROR --shadow-inject is a test of the shadow check and needs --shadow-host-check");
        crate::batch::exit(2);
    }
    // gputick S5d (review M2): the GPU sensors copy glibc 2.39; refuse them on another libm.
    if !host_sensors() && !libm_probe::get().ok {
        if shadow_host_check() {
            eprintln!(
                "ERROR [gputick] host libm does not match the glibc 2.39 results the GPU sensors reproduce ({}); --shadow-host-check refuses the run",
                libm_probe::summary()
            );
            crate::batch::exit(1);
        }
        eprintln!(
            "WARNING [gputick] host libm does not match glibc 2.39 ({}); using --host-sensors",
            libm_probe::summary()
        );
        HOST_SENSORS.store(true, Ordering::Relaxed);
    }
    // Written into every per-generation manifest (docs/GAP-SWEEP-20260924.md P1-10).
    let provenance = serde_json::json!({
        "git_commit": option_env!("UNIVERSE_GIT_COMMIT").unwrap_or("unknown"),
        "git_dirty": option_env!("UNIVERSE_GIT_DIRTY").unwrap_or("unknown"),
        "source_sha256": option_env!("UNIVERSE_SOURCE_SHA256").unwrap_or("unknown"),
        "argv": argv.clone(),
        "seed": pop_seed,
        "legacy_pedals": statics::organism_legacy_pedals(),
        "legacy_tire_frame": statics::organism_legacy_tire_frame(),
        "powertrain_v2": statics::organism_powertrain_v2(),
        "stable_wheels": statics::organism_stable_wheels(),
        "signed_brake": statics::organism_signed_brake(),
        "brake_priority": statics::organism_brake_priority(),
    });
    if school_stop_envelope && school_lesson.is_none() {
        eprintln!("--school-stop-envelope requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_stop_zone_entry_min_mps.is_some() && school_lesson.is_none() {
        eprintln!("--school-stop-zone-entry-min-mps requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_shared_start.is_some() && school_lesson.is_none() {
        eprintln!("--school-shared-start requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_eval_starts > 1 && school_lesson.is_none() {
        eprintln!("--school-eval-starts greater than 1 requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_eval_starts > 1 && school_shared_start.is_some() {
        eprintln!(
            "--school-eval-starts greater than 1 conflicts with --school-shared-start; a batch must contain distinct starts"
        );
        crate::batch::exit(2);
    }
    if school_eval_starts > 1 && !school_bench {
        eprintln!(
            "--school-eval-starts greater than 1 requires --school-mode bench so the aggregate has one declared objective"
        );
        crate::batch::exit(2);
    }
    if let Some(freeze_at) = plasticity_freeze_after {
        if lifetime_flags & 1 == 0 {
            eprintln!("--plasticity-freeze-after requires --plasticity");
            crate::batch::exit(2);
        }
        if freeze_at >= n_ticks {
            eprintln!("--plasticity-freeze-after {freeze_at} must be below --ticks {n_ticks}");
            crate::batch::exit(2);
        }
    }
    // v4 distance fields are station-indexed. Motor lessons publish arbitrary
    // subgoals, which v4 would silently overwrite with the missing-route vector.
    if matches!(navigation_observation, 4 | 5)
        && (school_lesson.is_some_and(|lesson| !lesson.is_service())
            || school_lessons.iter().any(|lesson| !lesson.is_service()))
    {
        eprintln!(
            "navigation v4/v5 requires station-based service lessons; use --navigation-observation v3 for motor lessons and the full school curriculum"
        );
        crate::batch::exit(2);
    }
    let school_contract = universe::gpu::school::LessonContract::default();
    let school_horizon_ticks = school_horizon.unwrap_or(n_ticks as u32);
    if school_lesson.is_some() && school_horizon_ticks as usize > n_ticks {
        eprintln!(
            "--school-horizon {} exceeds --ticks {n_ticks}",
            school_horizon_ticks
        );
        crate::batch::exit(2);
    }
    let genome_count = *n_seres;
    if school_eval_starts > 1 {
        *n_seres = genome_count
            .checked_mul(school_eval_starts)
            .unwrap_or_else(|| {
                eprintln!("school replica population overflows usize");
                crate::batch::exit(2);
            });
        println!(
            "  [school-batch] {genome_count} genomes × {school_eval_starts} starts = {n_seres} GPU slots"
        );
    }
    if organism_taxi && !args.iter().any(|a| a == "--ecology-min-progress") {
        *ecology_progress = 1.0;
    }
    if organism_taxi && ecology_on && n_gens != 1 {
        eprintln!(
            "ERROR continuous organism ecology requires --gens 1; use --ticks for the lifetime horizon"
        );
        crate::batch::exit(2);
    }
    if (snapshot_every > 0 || resume_state.is_some()) && !organism_taxi {
        eprintln!("runtime checkpoints require --scenario organism-taxi-v1");
        crate::batch::exit(2);
    }
    if evolving_body && !fuel_on && !organism_taxi {
        eprintln!("ERROR --evolving-body requires --fuel to express engine resource costs");
        crate::batch::exit(2);
    }
    println!(
        "  Body evolution: {} (capacity_mass_tradeoff_v1)",
        if evolving_body {
            "enabled; inherited engine/brake capacity"
        } else {
            "fixed historical body"
        }
    );
    let sensors_evolve_on = universe::gpu::evolution::SENSORS_EVOLVE_ON.load(Ordering::Relaxed);
    println!(
        "  Sensores (FASE SENSORES, degrau 1): {}",
        if sensors_evolve_on {
            "EVOLUINDO (--sensores-evolutivos) — FOV/alcance-parede/alcance-lateral/curvatura heterogêneos e mutáveis"
        } else {
            "FIXOS (padrão / --sensores-fixos) — todo genoma em SENSOR_DEFAULTS, os hardcodes de hoje"
        }
    );
    // P1.7 — cérebro assíncrono: relatório de quais dos três mecanismos estão
    // mutando nesta corrida. Genoma sempre nasce neutro (gen 0 idêntica ao
    // cérebro de hoje); o que muda entre "ligado"/"--sem-*" é se a mutação afasta
    // o campo do neutro ao longo das gerações.
    println!("  Cérebro assíncrono (P1.7):");
    println!(
        "    memória por neurônio:  {}",
        if sem_memoria_neuronal {
            "CONGELADA (--sem-memoria-neuronal) — alfa preso em 0.0, braço de controle"
        } else {
            "mutando (padrão) — h[n]=h[n-1]·α+x[n]·(1-α), α∈[0,0.95] a partir de 0.0"
        }
    );
    println!(
        "    período/limiar (L1):   {}{}",
        if sem_periodo_neuronal {
            "período CONGELADO (--sem-periodo-neuronal) "
        } else {
            "período mutando (padrão) "
        },
        if sem_limiar_neuronal {
            "· limiar CONGELADO (--no-neuron-threshold)"
        } else {
            "· limiar mutando (padrão)"
        }
    );
    println!(
        "    ativação heterogênea:  {}",
        if sem_ativacao_heterogenea {
            "CONGELADA (--sem-ativacao-heterogenea) — todos em tanh, braço de controle"
        } else {
            "mutando (padrão) — tanh/ReLU/linear/leaky-ReLU, taxa 0,2%/neurônio/geração"
        }
    );
    let motor_p_mutate = evo_motor_p_mutate.unwrap_or(evo_p_mutate);
    let motor_sigma = evo_motor_sigma.unwrap_or(evo_sigma);
    if !motor_p_mutate.is_finite()
        || !(0.0..=1.0).contains(&motor_p_mutate)
        || !motor_sigma.is_finite()
        || motor_sigma < 0.0
    {
        eprintln!("[ERROR] motor mutation requires p in [0,1] and finite sigma >= 0");
        crate::batch::exit(1);
    }
    println!(
        "  Evolution: sigma={:.3}  p_mutate={:.3}  motor_sigma={:.3}  motor_p={:.3}  n_elite={}  tourney={}  hip_p={:.2}  hip_sigma={:.2}",
        evo_sigma,
        evo_p_mutate,
        motor_sigma,
        motor_p_mutate,
        evo_n_elite,
        evo_tourney,
        evo_hip_p,
        evo_hip_sigma
    );
    println!(
        "  [tau] bank: --tau-bank {} — {}",
        tau_bank_mode().as_flag(),
        tau_bank_mode().describe()
    );
    println!("  SEM muletas motoras (escape_ticks, curvature_governor)");
    println!(
        "  Fitness: {} · wall_cost={:.3} m/s · impact_cost={:.3} m/kJ",
        modo_fitness, wall_cost, impact_cost
    );
    println!();
    SchoolPlan { genome_count, motor_p_mutate, motor_sigma, provenance, school_contract, school_horizon_ticks }
}

/// What `banner_and_bench` hands to the rest of the run.
pub(crate) struct BenchPlan {
    pub(crate) bench: Option<bench_run::Bench>,
    pub(crate) driving_reflex_birth: bool,
    pub(crate) liquid_bypass_mask: Option<Vec<bool>>,
    pub(crate) parked_mask: Option<Vec<bool>>,
    pub(crate) school_stop_envelope_clamp_m: f32,
}

/// Start banner, ghost bench layout, bypass/parked masks, bench preparation and the
/// school flag refusals.
pub(crate) fn banner_and_bench(cli: &mut Cli) -> BenchPlan {
    let Cli { ref bench_args, bench_checkpoint, ref bench_resume, driving_diagnostics_on, ecology_on, evolve_learning, evolving_body, frozen_life, ref mut ghost_bench, ghost_home, ghost_start_pool, ref mut ghost_starts, ghost_station_rotation, lifetime_flags, ref liquid_bypass_rows, ref mut n_gens, n_seres, n_ticks, navigation_observation, organism_taxi, ref parked_rows, pista_held_out, ref resume_state, retomar, ruido_drop, ruido_sigma, school_curriculum, school_deadline_frac, school_eval_starts, ref mut school_lesson, ref mut school_lessons, school_select, school_service_legacy, school_shared_start, school_start_fold, school_start_pool, school_stop_envelope, school_stop_envelope_clamp_m, school_stop_shaping, school_stop_shaping_ref_mps, snapshot_every, tau_hetero, taxi_reference_witness, .. } = *cli;
    let inicio = if retomar {
        "retomando de checkpoint"
    } else {
        "pesos ALEATÓRIOS (σ=0.30, N(0,σ))"
    };
    let spectral_init_on = universe::gpu::evolution::SPECTRAL_INIT_ON.load(Ordering::Relaxed);
    println!(
        "=== gpu_evolve: {} seres · {} ticks/gen · {} gens ===",
        n_seres, n_ticks, n_gens
    );
    println!("  Inicio: {}", inicio);
    println!(
        "  Init espectral L1 (P0.5): {}",
        if spectral_init_on {
            "LIGADA — L1 nasce com ganho espectral ≈ 1.0 (alvo em thresholds::SPECTRAL_INIT_TARGET)"
        } else {
            "DESLIGADA (--sem-init-espectral) — L1 nasce cru, σ=0.30 i.i.d. sem correção (braço de controle)"
        }
    );
    let driving_reflex_birth =
        universe::gpu::evolution::DRIVING_REFLEX_BIRTH_ON.load(Ordering::Relaxed);
    println!(
        "  Motor birth wiring: {}",
        if driving_reflex_birth {
            "sparse evolvable reflexes (alignment/curve risk/clearance -> 3 motor pathways)"
        } else {
            "fully random motor pathways (control arm)"
        }
    );
    if let Some(cfg) = ghost_bench.as_mut() {
        cfg.start_pool = ghost_start_pool;
        cfg.explicit_starts = std::mem::take(&mut *ghost_starts);
        cfg.home = ghost_home;
        cfg.station_rotation = ghost_station_rotation;
        // A ghost car must not sense, touch or deplete another car, and its noise must
        // not depend on its slot (brain.wgsl hashes the slot index into sensor noise).
        let conflict = if !organism_taxi {
            Some("requires --scenario organism-taxi-v1")
        } else if school_lesson.is_some() || !school_lessons.is_empty() {
            Some("conflicts with --school (the school judge owns the task slots)")
        } else if ecology_on {
            Some("conflicts with --ecology (births share one population)")
        } else if taxi_reference_witness {
            Some("conflicts with --taxi-reference-witness")
        } else if pista_held_out.is_some() {
            Some("conflicts with held-out evaluation (it uses the ordinary spawn slots)")
        } else if universe::gpu::taxi::NAVIGATION_OBSERVATION_V6 != navigation_observation
            && !matches!(navigation_observation, 2 | 3)
        {
            Some("supports navigation v2, v3 or v6 (v4/v5 need a station task)")
        } else if RETINA_BEINGS_ON.load(Ordering::Relaxed) || social_sensors_on() {
            Some("conflicts with --retina-beings/--social-sensors (cars would see each other)")
        } else if ruido_sigma != 0.0 || ruido_drop != 0.0 {
            Some("requires zero sensor noise/dropout (the noise hash is keyed by slot, not scenario)")
        } else if n_seres % cfg.starts_per_generation != 0 {
            Some("needs --beings to be a multiple of the shared start count K")
        } else if !cfg.explicit_starts.is_empty() && ghost_start_pool != 0 {
            Some("--ghost-start and --ghost-start-pool are exclusive")
        } else if cfg.pool_size() < cfg.starts_per_generation {
            Some("needs at least K starts in the pool")
        } else {
            None
        };
        if let Some(reason) = conflict {
            eprintln!("--ghost-bench {reason}");
            crate::batch::exit(2);
        }
    } else if ghost_start_pool != 0
        || !ghost_starts.is_empty()
        || ghost_home.is_some()
        || ghost_station_rotation != 0
    {
        eprintln!("--ghost-start-pool/--ghost-start/--ghost-home/--ghost-station-rotation require --ghost-bench");
        crate::batch::exit(2);
    }
    if navigation_observation == universe::gpu::taxi::NAVIGATION_OBSERVATION_V6
        && ghost_bench.is_none()
    {
        eprintln!("--navigation-observation v6 requires --ghost-bench (motor bench, no task targets)");
        crate::batch::exit(2);
    }
    if frozen_life && !organism_taxi {
        eprintln!("--frozen-life requires --scenario organism-taxi-v1");
        crate::batch::exit(2);
    }
    let liquid_bypass_mask = liquid_bypass_rows.as_ref().map(|rows| {
        ghost_bench::row_mask(rows, n_seres).unwrap_or_else(|e| {
            eprintln!("--liquid-bypass-rows: {e}");
            crate::batch::exit(2);
        })
    });
    let parked_mask = parked_rows.as_ref().map(|rows| {
        if !organism_taxi {
            eprintln!("--parked-rows requires --scenario organism-taxi-v1");
            crate::batch::exit(2);
        }
        ghost_bench::row_mask(rows, n_seres).unwrap_or_else(|e| {
            eprintln!("--parked-rows: {e}");
            crate::batch::exit(2);
        })
    });
    if liquid_bypass_mask.is_some() && ecology_on {
        eprintln!("--liquid-bypass-rows conflicts with --ecology (slots are reborn)");
        crate::batch::exit(2);
    }
    // carro-vivo groups/exam (M4/M8). The bench owns the population, τ and row flags.
    let bench = bench_run::Bench::prepare(&bench_args, ghost_bench.as_ref(), n_seres, &mut *n_gens)
        .unwrap_or_else(|e| {
            eprintln!("--bench: {e}");
            crate::batch::exit(2);
        });
    if let Some(b) = bench.as_ref() {
        let conflict = if retomar || resume_state.is_some() {
            Some("load genomes with --bench-population, not --resume/--resume-state")
        } else if tau_hetero {
            Some("--tau-hetero conflicts: the stage file (or the loaded genome) owns τ")
        } else if liquid_bypass_rows.is_some() || (b.is_eval() && parked_rows.is_some()) {
            Some("row flags come from the stage groups / population arch lines")
        } else if b.stage.is_some()
            && (evolve_learning || lifetime_flags & 6 != 0 || evolving_body)
        {
            Some("lifetime/body-gene mutation is not split by group yet")
        } else {
            None
        };
        if let Some(reason) = conflict {
            eprintln!("--bench: {reason}");
            crate::batch::exit(2);
        }
    }
    if (bench_checkpoint || bench_resume.is_some())
        && !bench.as_ref().is_some_and(|b| b.stage.is_some())
    {
        eprintln!("--bench-checkpoint/--bench-resume require --bench-stage (stage mode only)");
        crate::batch::exit(2);
    }
    if taxi_reference_witness
        && (!organism_taxi
            || *n_gens != 1
            || n_seres != 1
            || ecology_on
            || resume_state.is_some()
            || snapshot_every > 0
            || !driving_diagnostics_on)
    {
        eprintln!(
            "--taxi-reference-witness requires organism-taxi-v1, one being, one generation, --driving-diagnostics, no ecology/resume/snapshots; never an evolution arm"
        );
        crate::batch::exit(2);
    }
    if school_lesson.is_some() && (!organism_taxi || ecology_on || resume_state.is_some()) {
        eprintln!(
            "--school requires --scenario organism-taxi-v1 and no ecology or --resume-state (population --resume is allowed)"
        );
        crate::batch::exit(2);
    }
    if school_curriculum.is_some() {
        if school_lessons.is_empty() {
            *school_lessons = match *school_lesson {
                Some(lesson) => vec![lesson],
                None => universe::gpu::school::Lesson::ALL.to_vec(),
            };
        }
        if school_lesson.is_none() {
            *school_lesson = Some(school_lessons[0]);
        }
    } else if !school_lessons.is_empty() {
        eprintln!("--school-lessons requires --school-curriculum adaptive|uniform");
        crate::batch::exit(2);
    }
    if school_curriculum.is_some() && (!organism_taxi || ecology_on || resume_state.is_some()) {
        eprintln!(
            "--school-curriculum requires --scenario organism-taxi-v1 and no ecology or --resume-state (population --resume is allowed)"
        );
        crate::batch::exit(2);
    }
    if school_start_fold != universe::organism_school::LessonFold::All && school_lesson.is_none() {
        eprintln!("--school-start-fold requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_service_legacy && school_lesson.is_none() {
        eprintln!("--school-service-legacy requires a school lesson or curriculum");
        crate::batch::exit(2);
    }
    if !school_service_legacy
        && school_curriculum == Some("adaptive")
        && school_shared_start.is_some()
    {
        eprintln!(
            "adaptive coverage requires --school-eval-starts and a start pool, not --school-shared-start"
        );
        crate::batch::exit(2);
    }
    if school_stop_shaping && school_lesson.is_none() {
        eprintln!("--school-stop-shaping requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_stop_envelope_clamp_m.is_some() && !school_stop_envelope {
        eprintln!("--school-stop-envelope-clamp-m requires --school-stop-envelope");
        crate::batch::exit(2);
    }
    if school_stop_shaping_ref_mps.is_some() && !school_stop_shaping {
        eprintln!("--school-stop-shaping-ref-mps requires --school-stop-shaping");
        crate::batch::exit(2);
    }
    let school_stop_envelope_clamp_m =
        school_stop_envelope_clamp_m.unwrap_or(universe::gpu::school::STOP_ENVELOPE_EXCESS_CLAMP_M);
    if school_deadline_frac.is_some() && school_lesson.is_none() {
        eprintln!("--school-deadline-frac requires --school or --school-curriculum");
        crate::batch::exit(2);
    }
    if school_select != school_batch::SchoolSelection::Mean && school_eval_starts < 2 {
        eprintln!("--school-select worst requires --school-eval-starts >= 2");
        crate::batch::exit(2);
    }
    if school_start_pool > 0 && school_eval_starts < 2 {
        eprintln!("--school-start-pool requires --school-eval-starts >= 2");
        crate::batch::exit(2);
    }
    if school_start_pool > 0 && school_start_pool < school_eval_starts {
        eprintln!("--school-start-pool must be >= --school-eval-starts");
        crate::batch::exit(2);
    }
    BenchPlan { bench, driving_reflex_birth, liquid_bypass_mask, parked_mask, school_stop_envelope_clamp_m }
}

/// What `ablation_and_fly` hands to the rest of the run.
pub(crate) struct FlyPlan {
    pub(crate) ablation_plan: Option<universe::gpu::brain::AblationPlan>,
    pub(crate) fly_map: Option<universe::fly_map::FlyMap>,
}

/// Start-formation and ablation refusals, fitness-mode check, --record-wave refusal and the
/// fly map (load, layout, driver flags, eye/reflex statics).
pub(crate) fn ablation_and_fly(cli: &mut Cli) -> FlyPlan {
    let Cli { ablate_being, ablate_from_tick, ref ablate_spec, ativacao_on, brain_control_direct, brain_skip, fly_cruise_throttle_v, ref fly_map_path, fly_reflex_alpha_v, fly_reflex_gain_v, fly_reflex_sign_v, fly_spiking_on, fly_spiking_trace_being, ref fly_spiking_trace_path, fuel_auto_k, ref gravar_onda_path, largada_aleatoria, ref modo_fitness, n_gens, n_seres, ref observar_path, piloto, ref piloto_forja_path, ref piloto_formula_path, piloto_sensor, piloto_thr, start_formation, steer_escala, steer_fixo, thr_fixo, .. } = *cli;

    if start_formation && largada_aleatoria {
        eprintln!(
            "[ERROR] --start-formation uses a fixed grid and cannot be combined with --largada-aleatoria."
        );
        crate::batch::exit(2);
    }

    let ablation_plan = match (ablate_spec.as_deref(), ablate_from_tick) {
        (None, None) => None,
        (Some(_), None) => {
            eprintln!("ERROR --ablate requires --ablate-from-tick");
            crate::batch::exit(2)
        }
        (None, Some(_)) => {
            eprintln!("ERROR --ablate-from-tick requires --ablate");
            crate::batch::exit(2)
        }
        (Some(spec), Some(from_tick)) => Some(
            universe::gpu::brain::AblationPlan::parse(spec, ablate_being, from_tick, n_seres)
                .unwrap_or_else(|error| {
                    eprintln!("ERROR --ablate: {error}");
                    crate::batch::exit(2)
                }),
        ),
    };
    if brain_control_direct && ablation_plan.is_some() {
        eprintln!(
            "[ERROR] --ablate targets the native fast brain and cannot be combined with direct fly brain control."
        );
        crate::batch::exit(2);
    }

    if !matches!(
        modo_fitness.as_str(),
        "dist" | "prog" | "checkpoint" | "centro" | "checkpoint-legacy" | "centro-legacy"
    ) {
        eprintln!(
            "[ERROR] --fitness '{}' is invalid; expected dist, prog, checkpoint, centro, checkpoint-legacy, or centro-legacy",
            modo_fitness
        );
        crate::batch::exit(2);
    }
    FUEL_AUTO_K.store(fuel_auto_k.unwrap_or(0.0), Ordering::Relaxed);

    // `--record-wave` writes the UWAV header once, before the generation loop
    // (`ctx.wave_writer` setup, below) — but the loop itself resets CfC state and runs a
    // fresh JIT warm-up tick every generation (`ctx.reset_cfc` and the warm-up `ctx.tick`
    // call further down). With `--gens > 1` that makes an N-generation recording N
    // independent episodes concatenated with no boundary marker: `WaveConfig` has no
    // `gens` field, and `screen.rs` treats only row 0 as warm-up and replays everything
    // after it as one continuous episode. Every row past generation 1 would then be
    // scored against a `ScreenBrain` whose state never reset — wrong numbers, no error.
    // Refusing here is cheaper than a format bump and does not touch the existing
    // calibration recording, which was always made with `--gens 1`.
    if gravar_onda_path.is_some() && n_gens > 1 {
        eprintln!(
            "ERROR --record-wave requires --gens 1: the recording format has no generation \
             boundary marker, so a multi-generation run would concatenate N independent \
             episodes into one file that screen.rs would replay as a single continuous \
             episode (CfC/period-counter state never resets across generations in the \
             recording, but it does reset in every generation of the run that produced it). \
             Pass --gens 1, or record each generation into its own file."
        );
        crate::batch::exit(2);
    }

    // ── FLY MAP (docs/FLY-MAP-BRAIN.md §1) ────────────────────────────────────
    //
    // Loaded HERE, before the first genome exists: the `fly` block is `200 + n_types`
    // floats long and `Genome::random` reads that shape from the layout this publishes.
    // Without `--fly-map` nothing in this block runs, no genome carries the block, and no
    // buffer is created.
    //
    // A map that was asked for and did not load is a hard error, never a fallback: the
    // run would otherwise report plausible numbers for a brain nobody asked for — the
    // same rule `--resume` already follows two hundred lines below.
    let fly_map: Option<universe::fly_map::FlyMap> = match fly_map_path.as_deref() {
        None => None,
        Some(path) => match universe::fly_map::FlyMap::load(path) {
            Ok(m) => {
                println!(
                    "  [fly-map] n={} m={} k_in={} k_out={} n_types={} · {:.1} MB · {}",
                    m.n(),
                    m.m(),
                    m.k_in,
                    m.k_out(),
                    m.n_types,
                    m.resident_bytes() as f64 / (1024.0 * 1024.0),
                    path
                );
                universe::fly_map::set_layout(m.fly_layout());
                Some(m)
            }
            Err(e) => {
                eprintln!("[ERROR] --fly-map {path}: {e}");
                crate::batch::exit(1);
            }
        },
    };
    if fly_map.is_none() && (fly_brain() || fly_spiking()) {
        eprintln!(
            "[ERROR] --fly-brain/--fly-spiking without --fly-map: there is no map to read commands from.\n\
             [ERROR] Pass --fly-map <flymap v2 file>, or drop the fly driver flag."
        );
        crate::batch::exit(1);
    }
    if brain_control_direct && !(fly_brain() || fly_spiking()) {
        eprintln!("[ERROR] --brain-control requires --fly-brain or --fly-spiking.");
        crate::batch::exit(2);
    }
    if brain_control_direct
        && (piloto != 0.0
            || piloto_thr != 0.0
            || piloto_sensor != 0.0
            || piloto_formula_path.is_some()
            || piloto_forja_path.is_some()
            || ativacao_on
            || observar_path.is_some()
            || brain_skip != 1
            || steer_fixo != 0.0
            || steer_escala != 0.0
            || thr_fixo != 0.0
            || hippocampus_on())
    {
        eprintln!(
            "[ERROR] direct brain control cannot combine pilots, fixed motor overrides, hippocampus, native observation/activation, or native brain skipping."
        );
        crate::batch::exit(2);
    }
    if fly_brain() && fly_spiking() {
        eprintln!(
            "[ERROR] --fly-brain and --fly-spiking select different fly numerical models; choose one."
        );
        crate::batch::exit(1);
    }
    if fly_spiking_on
        && fly_map
            .as_ref()
            .map(|m| m.pre_csr.is_none())
            .unwrap_or(false)
    {
        eprintln!(
            "[ERROR] --fly-spiking requires a flymap v2 file with the presynaptic CSR (flags bit 0)."
        );
        crate::batch::exit(1);
    }
    if fly_spiking_trace_path.is_some() && !fly_spiking_on {
        eprintln!(
            "[ERROR] --fly-spiking-trace requires --fly-spiking: the trace reads the LIF state, not the rate model."
        );
        crate::batch::exit(1);
    }
    if fly_spiking_trace_being >= n_seres {
        eprintln!(
            "[ERROR] --fly-spiking-trace-being={} is outside the population of {} beings.",
            fly_spiking_trace_being, n_seres
        );
        crate::batch::exit(1);
    }
    // --fly-eye requires a v2 map that carries the pixel-binding block (docs/FLY-MAP-
    // BRAIN.md "Eye binding") — checked here, not inside `FlyMapGpu`, so a run that asked
    // for the eye and cannot have it fails before a single tick runs rather than silently
    // reporting a fast brain nobody asked for (same rule as `--fly-brain`/`--resume`
    // above and below).
    if universe::fly_map::eye_on() {
        match &fly_map {
            None => {
                eprintln!(
                    "[ERROR] --fly-eye without --fly-map: there is no map to bind pixels \
                     on.\n\
                     [ERROR] Pass --fly-map <flymap v2 file with the pixel-binding block>, \
                     or drop --fly-eye."
                );
                crate::batch::exit(1);
            }
            Some(m) if !m.has_pixel_binding() => {
                eprintln!(
                    "[ERROR] --fly-eye requires a flymap v2 file with the pixel-binding \
                     block (flags bit 1).\n\
                     [ERROR] The loaded map carries none — re-export with the Python \
                     side's pixel-binding pass, or drop --fly-eye."
                );
                crate::batch::exit(1);
            }
            Some(_) => {}
        }
    }
    // --fly-readout reflex requires a v3 map carrying the reflex-readout block
    // (docs/FLY-MAP-BRAIN.md "Reflex readout") — checked here, before a single tick
    // runs, mirroring the --fly-eye check above and the --fly-brain check further up.
    // `FLY_REFLEX_THROTTLE_IS_NONE` is decided HERE, once, from the CPU-side `FlyMap`
    // (`context.rs::tick()` only ever sees `FlyMapGpu`, which does not carry
    // `reflex_out`) — the same "publish the fact once, at load, through a static"
    // pattern `tau_bank::MODE` and `FLY_BRAIN` already use.
    if universe::fly_map::readout_reflex_on() {
        if let Err(msg) = universe::fly_map::readout_reflex_requires_the_block(fly_map.as_ref()) {
            eprintln!("[ERROR] {msg}\n[ERROR] Pass a v3 map, or drop --fly-readout reflex.");
            crate::batch::exit(1);
        }
        let reflex_out = fly_map
            .as_ref()
            .and_then(|m| m.reflex_out)
            .expect("readout_reflex_requires_the_block already confirmed the block");
        FLY_REFLEX_THROTTLE_IS_NONE.store(
            universe::fly_map::reflex_throttle_is_none(reflex_out),
            Ordering::Relaxed,
        );
    }
    FLY_CRUISE_THROTTLE.store(fly_cruise_throttle_v, Ordering::Relaxed);
    FLY_REFLEX_SIGN.store(fly_reflex_sign_v, Ordering::Relaxed);
    FLY_REFLEX_ALPHA.store(fly_reflex_alpha_v, Ordering::Relaxed);
    FLY_REFLEX_GAIN.store(fly_reflex_gain_v, Ordering::Relaxed);
    FlyPlan { ablation_plan, fly_map }
}

