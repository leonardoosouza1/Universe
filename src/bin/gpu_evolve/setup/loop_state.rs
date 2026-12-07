//! State carried across generations: median/max/lap histories, the KAN knots, lifetime and
//! ecology banners, the adaptive / school / research curricula, the skill archive, the
//! multitrack plan, held-out rules and the world cache. Moved verbatim from `run()`
//! (modsplit step 4).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `build` hands to the rest of the run.
pub(crate) struct LoopState {
    pub(crate) adaptive: Option<universe::adaptive_curriculum::AdaptiveCurriculum>,
    pub(crate) held_out_rules: EvalRules,
    pub(crate) hist_lap: Vec<f64>,
    pub(crate) hist_max: Vec<f64>,
    pub(crate) hist_med: Vec<f64>,
    pub(crate) hist_results: Vec<GenResult>,
    pub(crate) kan_knots_global: [[f32; 12]; 3],
    pub(crate) multitrack_worlds: std::collections::HashMap<u64, VoxelWorld>,
    pub(crate) research_distance_index: usize,
    pub(crate) research_distance_streak: usize,
    pub(crate) school_coverage: school_batch::CoverageWindow,
    pub(crate) school_last_p_hat: Option<f64>,
    pub(crate) school_lesson_index: usize,
    pub(crate) school_streak: usize,
    pub(crate) skill_archive: Option<competence_archive::Archive>,
    pub(crate) t_total: Instant,
}

/// Histories, KAN knots, lifetime/ecology banners, curricula, skill archive, multitrack plan,
/// held-out rules and the world cache.
pub(crate) fn build(cli: &mut Cli, su_bench: &mut BenchPlan, su_ctx: &mut GpuSetup) -> LoopState {
    let Cli { adaptive_curriculum_on, centro_simetrico, ecology_founders, ecology_on, ecology_progress, fantasma_on, fuel_on, held_out_own_tank, lifetime_flags, ref mundos, n_gens, n_seres, organism_taxi, piece_stats_on, piloto, pista_held_out, ref pistas, plasticity_freeze_after, research_retention, school_lesson, ref school_lessons, steer_fixo, thr_fixo, tracks_per_gen, trocar_ao_completar, .. } = *cli;
    let BenchPlan { ref bench, .. } = *su_bench;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    // ── Histórico de medianas (para inclinação ao final) ──────────────────────
    let hist_med: Vec<f64> = Vec::with_capacity(n_gens);
    // Volta da pista em que CADA geração rodou — a tabela final normalizava tudo pela
    // última pista carregada e imprimia V errada em bateria com rotação de currículo
    // (medido: gen28 rodou 9001/2928m, tabela dividiu por 3691m e mostrou 1.256V).
    let hist_lap: Vec<f64> = Vec::with_capacity(n_gens);
    let hist_max: Vec<f64> = Vec::with_capacity(n_gens);
    let hist_results: Vec<GenResult> = Vec::with_capacity(n_gens);

    // Historical runs retain the shared spline. Experimental body/lifetime/ecology
    // runs install per-being inherited heads below, including after reproduction.
    let kan_knots_global = default_kan_knots();

    // ── LAÇO PRINCIPAL ────────────────────────────────────────────────────────
    let t_total = Instant::now();
    if lifetime_flags != 0
        && (ctx.brain_control_direct || ctx.fly.is_some() || ctx.fly_spiking.is_some())
    {
        eprintln!("ERROR lifetime development/plasticity currently requires the native brain");
        crate::batch::exit(2);
    }
    if ecology_on
        && ((!fuel_on && !organism_taxi)
            || ctx.brain_control_direct
            || ctx.fly_spiking.is_some()
            || ctx.fly.is_some()
            || piloto != 0.0
            || PILOTO_SENSOR.load(Ordering::Relaxed) != 0.0
            || ctx.piloto_formula.is_some()
            || ctx.piloto_forja.is_some()
            || thr_fixo != 0.0
            || steer_fixo != 0.0
            || CUSTO_FIACAO.load(Ordering::Relaxed) > 0.0
            || SENSOR_COST.load(Ordering::Relaxed) > 0.0
            || !ecology_progress.is_finite()
            || ecology_progress < 0.0
            || ecology_founders.is_some_and(|n| n == 0 || n > n_seres))
    {
        eprintln!(
            "ERROR ecology requires fuel, native brain without pilot overrides, disabled wiring/sensor subscription costs, finite nonnegative progress, and 1..population founders"
        );
        crate::batch::exit(2);
    }
    let adaptive = if adaptive_curriculum_on {
        if !mundos.is_empty() || pistas.is_empty() || trocar_ao_completar != 0 {
            eprintln!(
                "ERROR --adaptive-curriculum needs explicit --tracks and cannot combine with --worlds or the legacy curriculum"
            );
            crate::batch::exit(2);
        }
        Some(
            universe::adaptive_curriculum::AdaptiveCurriculum::new(
                pistas.clone(),
                pista_held_out.into_iter(),
                universe::adaptive_curriculum::CurriculumConfig::default(),
            )
            .unwrap_or_else(|e| {
                eprintln!("ERROR adaptive curriculum: {e:?}");
                crate::batch::exit(2)
            }),
        )
    } else {
        None
    };
    // School curriculum state (Stage 3): the adaptive arm advances to the next lesson
    // after `school_advance_gens` complete competent coverage windows (legacy: generations);
    // the uniform arm cycles the lesson list. Both see the same generation budget.
    let research_distance_index = 0usize;
    let research_distance_streak = 0usize;
    let school_lesson_index = 0usize;
    let school_streak = 0usize;
    let school_last_p_hat: Option<f64> = None;
    let school_coverage = school_batch::CoverageWindow::default();
    let skill_archive = (research_retention > 0)
        .then(|| competence_archive::Archive::new(research_retention).expect("archive capacity"));
    // `--tracks-per-gen` (multitrack.rs): refused where a generation is not "one race
    // per car on a seed track" — its evaluator only knows that race.
    if tracks_per_gen.is_some()
        && (pistas.is_empty()
            || !mundos.is_empty()
            || organism_taxi
            || adaptive.is_some()
            || trocar_ao_completar != 0
            || ecology_on
            || school_lesson.is_some()
            || !school_lessons.is_empty()
            || bench.is_some())
    {
        eprintln!(
            "ERROR --tracks-per-gen needs --tracks (seeds) and cannot combine with --world, \
             organism/taxi, ecology, school, bench, the adaptive or the legacy curriculum"
        );
        crate::batch::exit(2);
    }
    // `--piece-stats` reads one track per generation: a mid-generation track switch or the
    // taxi city would mix two piece tables.
    if piece_stats_on && (organism_taxi || trocar_ao_completar != 0 || !mundos.is_empty()) {
        eprintln!(
            "ERROR --piece-stats needs one --tracks seed per generation; it cannot combine with \
             --world, organism/taxi or the switch-on-completion curriculum"
        );
        crate::batch::exit(2);
    }
    // Held-out fuel: legacy = training track's tank, no refuel. `--held-out-own-tank`
    // (implied by `--tracks-per-gen`) sizes it for the held-out track and refuels.
    let held_out_rules = if held_out_own_tank || tracks_per_gen.is_some() {
        EvalRules {
            own_tank_and_refuel: true,
            earned_life: false,
            preserve_samples: false,
            reset_decision_cache: true,
            training_tick: true,
            centro_simetrico,
        }
    } else {
        EvalRules::HELD_OUT_LEGACY
    };
    if let Some(k) = tracks_per_gen {
        println!(
            "  [multitrack] {k:?} of {:?} per generation; selection score = min over those \
             tracks of fitness/lap (laps); each from the canonical start, state reset, own \
             tank and the training refuel and life rules",
            pistas
        );
        // #292 review H3: what the evaluator still does NOT replicate from the training
        // pass. Said once, so a run with any of these knows its selection inputs differ.
        let not_replicated: Vec<&str> = [
            (fantasma_on, "--fantasma (ghost life bonus)"),
            (PORTAL_CURVA.load(Ordering::Relaxed), "--portal-curva (sectors on curves)"),
            (ecology_on, "ecology births"),
            (hippocampus_on(), "the hippocampus organ (suspended in the evaluator)"),
            (STATIONS_N.load(Ordering::Relaxed) > 0, "stations/predator/thermal (suspended)"),
            (plasticity_freeze_after.is_some(), "--plasticity-freeze-after (flags as left by the training pass)"),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, name)| *name)
        .collect();
        if !not_replicated.is_empty() {
            eprintln!(
                "WARNING --tracks-per-gen: the per-track evaluator does not replicate {}; its \
                 scores are not the training pass's numbers for those mechanisms",
                not_replicated.join(", ")
            );
        }
    }
    let multitrack_worlds: std::collections::HashMap<u64, VoxelWorld> =
        std::collections::HashMap::new();
    LoopState { adaptive, held_out_rules, hist_lap, hist_max, hist_med, hist_results, kan_knots_global, multitrack_worlds, research_distance_index, research_distance_streak, school_coverage, school_last_p_hat, school_lesson_index, school_streak, skill_archive, t_total }
}

