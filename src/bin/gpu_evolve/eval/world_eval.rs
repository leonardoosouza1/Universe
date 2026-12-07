//! Evaluation of the current population on another world without selection: the held-out
//! track (`avaliar_held_out`) and the multitrack worlds (`evaluate_on_world`), with their rules
//! (`EvalRules`), result (`TrackEval`), piece table and the dopamine sensor update. Moved verbatim
//! from `main.rs` (modsplit step 9).

#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

pub(crate) fn avaliar_held_out(
    ctx: &mut GpuCtx,
    genomes: &[Genome],
    evolving_body: bool,
    n_seres: usize,
    n_ticks: usize,
    track_width: f32,
    same_start: bool,
    modo_fitness: &str,
    wall_cost: f32,
    impact_cost: f32,
    held_out_seed: u64,
    kan_knots: &[[f32; universe::kan::KAN_OUT_KNOTS]; 3],
    rules: EvalRules,
) -> f64 {
    let mut world_ho = VoxelWorld::new(held_out_seed, track_width);
    let ev = evaluate_on_world(
        ctx,
        genomes,
        evolving_body,
        n_seres,
        n_ticks,
        track_width,
        same_start,
        modo_fitness,
        wall_cost,
        impact_cost,
        &mut world_ho,
        kan_knots,
        rules,
    );
    let mediana = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let vivos: Vec<f64> = (0..n_seres)
        .filter(|&i| ev.alive[i])
        .map(|i| ev.fitness[i])
        .collect();
    if vivos.is_empty() {
        eprintln!(
            "[held-out] ninguém sobreviveu na pista reservada — mediana calculada \
                    sobre TODOS os seres (não só vivos), número menos confiável."
        );
        mediana(ev.fitness)
    } else {
        mediana(vivos)
    }
}

/// How `evaluate_on_world` treats fuel, life and the activation samples.
///
/// `HELD_OUT_LEGACY` (all off) is the held-out contract as it always was: full life,
/// the TRAINING track's tank (`FUEL_TANK` as left by the last `--fuel-auto` resize) and
/// no refuel, samples cleared at the end. The other switches exist for
/// `--tracks-per-gen` and `--held-out-own-tank`, which are opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EvalRules {
    /// Tank sized for THIS track (`automatic_fuel_tank` of its lap, when `--fuel-auto`
    /// is on) and refilled exactly as in training: every ordered sector when
    /// `SETOR_PAGA`, and every `REFUEL_LAPS` closed laps.
    pub(crate) own_tank_and_refuel: bool,
    /// Training life budget: start at `LIFE_START` and earn life by new ordered progress
    /// (`--life-earn`), capped at `life_cap()`. Off = full life (`n_ticks`).
    pub(crate) earned_life: bool,
    /// Called mid-generation: save and restore the activation sample buffers instead
    /// of clearing them (the training generation has not reported them yet).
    pub(crate) preserve_samples: bool,
    /// Clear the cached last decision and the brain tick counter, as the training loop
    /// does at every generation start. Legacy held-out does not (it inherits the
    /// training pass's last decisions, the P1.9 class of leak).
    pub(crate) reset_decision_cache: bool,
    /// #292 review H3: run the SAME per-tick host update as the training pass
    /// (`training_tick_host`: dopamine channels 126/127 and the hole contact that resets
    /// the streak), and clear the lifetime-plasticity state like the per-generation
    /// upload does. Off = legacy held-out (channels 126/127 stay 0, bit-identical to
    /// before).
    pub(crate) training_tick: bool,
    /// `--centro-simetrico` of the training pass (only read with `training_tick`).
    pub(crate) centro_simetrico: bool,
}

impl EvalRules {
    pub(crate) const HELD_OUT_LEGACY: EvalRules = EvalRules {
        own_tank_and_refuel: false,
        earned_life: false,
        preserve_samples: false,
        reset_decision_cache: false,
        training_tick: false,
        centro_simetrico: false,
    };
}

/// Per-being result of one evaluation on one track.
pub(crate) struct TrackEval {
    /// Score in the run's `--fitness` unit (metres for every race mode), after the
    /// wall/impact discount when those costs are on.
    pub(crate) fitness: Vec<f64>,
    pub(crate) alive: Vec<bool>,
    pub(crate) laps_closed: Vec<u32>,
    pub(crate) lap_m: f64,
    pub(crate) tank: f32,
}

/// `--piece-stats` (#292): the piece table of a challenge / drill world in progress
/// coordinates, with a JSON description; `None` off the challenge band.
pub(crate) fn piece_table_for(
    seed: u64,
    world: &VoxelWorld,
) -> Option<(Vec<universe::challenge_track::pieces::Interval>, serde_json::Value)> {
    if !universe::challenge_track::in_band(seed) {
        return None;
    }
    let t = universe::world::challenge_track_for_seed(seed).ok()?;
    if t.wps_cells.len() != world.waypoints_world.len() {
        return None;
    }
    let ivs = universe::challenge_track::pieces::intervals(&t, &world.waypoint_arcs, world.start_progress);
    let (drilled_m, share) = universe::challenge_track::drill::drilled_share(&t);
    let json = serde_json::json!({
        "schema_version": 2,
        "seed": seed,
        "drill": t.drill.map(|d| serde_json::json!({"type": d.kind.label(), "count": universe::challenge_track::drill::copies(&t), "generator": "drill-v2 (separation >= 2 x width after every copy)",
            "width_m": d.width_m, "lap_target_m": d.lap_m, "variant": d.variant})),
        "width_m": t.seed.width_m,
        "attempt": t.attempt,
        "lap_m": world.lap_distance,
        "start_progress_m": world.start_progress,
        "drilled_m": drilled_m,
        "drilled_share_of_lap": share,
        "coordinates": "VoxelWorld::get_track_progress (metres from the start line)",
        "intervals": ivs,
    });
    Some((ivs, json))
}

/// DOPAMINE — channels 126 (`joy_tick`) and 127 (`joy_streak`), the per-tick host update
/// of one alive being. Shared by the training pass and `evaluate_on_world` (#292 review
/// H3: the evaluator used to leave both at 0, so cars were selected on inputs they never
/// drive with). Body moved verbatim from the training loop (same arithmetic, same
/// order): replicating motor.rs:1666-1677, `joy_tick = progress_speed * surface_factor`,
/// `joy_streak` accumulates over 5 s of flow and decays twice as fast; progress_speed =
/// aligned speed / 30 m/s; surface_factor from the voxel under the being (road 1, grass
/// 0.2, wall -0.5, hole -1). Returns `(voxel, speed)` for the hole contact and the
/// hippocampus that follow it in the training loop.
pub(crate) fn joy_update(ctx: &GpuCtx, state: &mut BeingState) -> (u32, f32) {
    let p = &state.phys;
    let spd = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
    let vel_dot = p.vel[0] * p.fwd[0] + p.vel[2] * p.fwd[2];
    let align = if spd > 0.1 {
        (vel_dot / spd).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let progress_speed = (spd * align.max(0.0) / 30.0).clamp(0.0, 1.0);
    // Voxel under the being from the CPU grid (the same grid proprioception uses).
    let gs = ctx.grid_size_cpu as usize;
    let cs = ctx.cell_size_cpu;
    let xi = (p.pos[0] / cs).round() as i32;
    let zi = (p.pos[2] / cs).round() as i32;
    let vox = if xi >= 0 && xi < gs as i32 && zi >= 0 && zi < gs as i32 {
        ctx.grid_cpu[(zi as usize) * gs + xi as usize]
    } else {
        2u32
    };
    // 0=grass, 1=road, 2=wall, 3=hole (VoxelType order in world.rs)
    let surface_factor: f32 = match vox {
        1 => 1.0,  // Road
        0 => 0.2,  // Grass
        2 => -0.5, // Wall
        _ => -1.0, // Hole (3) and anything else
    };
    let joy_tick = progress_speed * surface_factor;
    // Streak: grows while flowing, decays twice as fast otherwise.
    let dt = 1.0_f32 / 64.0;
    if joy_tick > 0.5 {
        state.joy_streak = (state.joy_streak + dt).min(5.0);
    } else {
        state.joy_streak = (state.joy_streak - dt * 2.0).max(0.0);
    }
    state.joy_tick = joy_tick;
    (vox, spd)
}

/// Runs every being on `world_ho` from the canonical start (or spread on the
/// waypoints without `--same-start`), recurrent state reset, hostile world, ghost and
/// hippocampus suspended. Body of the former `avaliar_held_out`, unchanged under
/// `EvalRules::HELD_OUT_LEGACY`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_on_world(
    ctx: &mut GpuCtx,
    genomes: &[Genome],
    evolving_body: bool,
    n_seres: usize,
    n_ticks: usize,
    track_width: f32,
    same_start: bool,
    modo_fitness: &str,
    wall_cost: f32,
    impact_cost: f32,
    world_ho: &mut VoxelWorld,
    kan_knots: &[[f32; universe::kan::KAN_OUT_KNOTS]; 3],
    rules: EvalRules,
) -> TrackEval {
    let mut ev_prep = eval::world_eval::eval_prepare(ctx, n_seres, same_start, world_ho, rules);
    let ev_states = eval::world_eval::eval_states(&mut ev_prep, ctx, genomes, evolving_body, n_seres, n_ticks, world_ho, kan_knots);
    let eval::world_eval::EvalPrepared { earned_life, eval_tank, hip_saved, hostile_saved, lap_dist, organism_saved, organism_taxi, samples_saved, saved_diagnostics, telemetry_saved, .. } = ev_prep;
    let eval::world_eval::EvalStates { mut checkpoint, mut dist_acum, mut laps_closed, mut life_progress_max, mut pos_prev, mut prog_acum, mut prog_prev, mut states, .. } = ev_states;
    let dt = 1.0_f32 / 64.0;
    for tick_i in 0..n_ticks {
        ctx.force_organism_sample = tick_i + 1 == n_ticks;
        if !ctx.tick(&mut states, n_seres, dt, tick_i + 1, kan_knots) {
            panic!("held-out failed at tick {tick_i}; partial results are invalid");
        }
        if organism_taxi {
            continue;
        }
        // `ctx.tick()` já decrementa `life_left`/incrementa `ticks_alive` por conta
        // própria (mesmo caminho usado no treino) — este laço só ACUMULA fitness,
        // não mexe em vida.
        for i in 0..n_seres {
            let p1 = pos_of(&states[i].phys);
            if states[i].life_left > 0.0 {
                let dx = (p1[0] - pos_prev[i][0]) as f64;
                let dz = (p1[2] - pos_prev[i][2]) as f64;
                dist_acum[i] += (dx * dx + dz * dz).sqrt();
                // #292 review H3: with `training_tick` the dopamine channels move exactly
                // as in the training pass (same function), and the hole contact reads the
                // same voxel and resets the streak like the training loop does. Without it
                // (legacy held-out) the channels stay 0, as before.
                let on_hole = if rules.training_tick {
                    joy_update(ctx, &mut states[i]).0 == 3
                } else {
                    world_ho.get_voxel_at(p1[0], p1[2]) == universe::world::VoxelType::Hole
                };
                let state = &mut states[i];
                if survival::apply_hole_contact(
                    &mut state.life_left,
                    &mut state.hole_cooldown_ticks,
                    on_hole,
                    if earned_life {
                        life_cap().max(1) as f64
                    } else {
                        n_ticks.max(1) as f64
                    },
                ) {
                    state.hole_hits = state.hole_hits.saturating_add(1);
                    if rules.training_tick {
                        state.joy_streak = 0.0;
                    }
                }

                let cur = world_ho.get_track_progress(p1[0], p1[2]);
                let ld = lap_dist as f32;
                let mut d = cur - prog_prev[i];
                if d < -ld * 0.5 {
                    d += ld;
                } else if d > ld * 0.5 {
                    d -= ld;
                }
                let avanco = d.clamp(-ld * 0.1, ld * 0.1) as f64;
                prog_acum[i] += avanco;
                states[i].learning_reward = (avanco * 64.0 / 30.0).clamp(-1.0, 1.0) as f32;
                prog_prev[i] = cur;

                // Centralização — só usada por `--fitness centro`; custo (9
                // comparações/ser/tick) é desprezível perto do resto do tick.
                let wps = &world_ho.waypoints_world;
                let nwp = wps.len();
                let mut melhor = states[i].wp_near;
                let mut best_d = f32::MAX;
                for off in 0..9 {
                    let idx = (states[i].wp_near + nwp + off - 4) % nwp;
                    let dxx = wps[idx].x - p1[0];
                    let dzz = wps[idx].y - p1[2];
                    let dd = dxx * dxx + dzz * dzz;
                    if dd < best_d {
                        best_d = dd;
                        melhor = idx;
                    }
                }
                states[i].wp_near = melhor;
                let dist_eixo = best_d.sqrt();
                let half = (track_width * 0.5).max(1.0);
                let prox = (1.0 - dist_eixo / half).clamp(0.0, 1.0) as f64;
                if rules.training_tick && rules.centro_simetrico {
                    // same as the training pass with `--centro-simetrico`
                    states[i].center_prog += avanco * prox;
                } else if avanco > 0.0 {
                    states[i].center_prog += avanco * prox;
                }

                // Setor SEMPRE uniforme (ver doc da função — held-out ignora
                // `--portal-curva` de propósito, pra manter a contagem de setores
                // comparável entre treino e held-out).
                let setor = sector_of(cur, ld);
                let esperado = checkpoint[i] % N_CHECKPOINTS.max(1);
                if setor == esperado {
                    checkpoint[i] += 1;
                    // Same refuel points as the training loop (sector, then lap).
                    if rules.own_tank_and_refuel
                        && FUEL_ON.load(Ordering::Relaxed)
                        && SETOR_PAGA.load(Ordering::Relaxed)
                    {
                        states[i].fuel = states[i].fuel_capacity;
                    }
                    if checkpoint[i] % N_CHECKPOINTS.max(1) == 0 {
                        laps_closed[i] += 1;
                        if rules.own_tank_and_refuel
                            && laps_closed[i] % REFUEL_LAPS.load(Ordering::Relaxed) == 0
                        {
                            states[i].fuel = states[i].fuel_capacity;
                        }
                    }
                }
                if earned_life {
                    let earned = survival::life_gain_from_new_progress(
                        prog_acum[i],
                        &mut life_progress_max[i],
                        LIFE_EARN.load(Ordering::Relaxed) as f64,
                    );
                    states[i].life_left = (states[i].life_left + earned).min(life_cap() as f64);
                }
            }
            pos_prev[i] = p1;
        }
    }

    let mut fitness_ho: Vec<f64> = match modo_fitness {
        "dist" => dist_acum,
        "prog" => prog_acum.iter().map(|p| p.max(0.0)).collect(),
        "centro" => (0..n_seres)
            .map(|i| {
                let ordered = objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    lap_dist,
                    N_CHECKPOINTS as usize,
                );
                objective_cost::centered_progress_metres(ordered, states[i].center_prog)
            })
            .collect(),
        "checkpoint" => (0..n_seres)
            .map(|i| {
                objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    lap_dist,
                    N_CHECKPOINTS as usize,
                )
            })
            .collect(),
        "checkpoint-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * lap_dist + prog_acum[i].max(0.0))
            .collect(),
        "centro-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * lap_dist + states[i].center_prog.max(0.0))
            .collect(),
        _ => unreachable!("fitness mode validated before GPU setup"),
    };

    if organism_taxi {
        ctx.sample_organism(&mut states)
            .expect("held-out final state");
        fitness_ho = ctx
            .organism_samples
            .iter()
            .map(universe::organism_scenario::fitness)
            .collect();
    }
    ctx.organism = organism_saved.0;
    ctx.taxi = organism_saved.1;
    ctx.organism_feedback = organism_saved.2;
    ctx.organism_samples = organism_saved.3;
    ctx.traffic = organism_saved.4;
    ctx.traffic_samples = organism_saved.5;
    ctx.driving_diagnostics = saved_diagnostics;
    if !organism_taxi && (wall_cost > 0.0 || impact_cost > 0.0) {
        let sector_metres = lap_dist / N_CHECKPOINTS as f64;
        for (score, state) in fitness_ho.iter_mut().zip(&states) {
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

    // Não deixa nenhuma amostra desta corrida vazar pro relatório de ativação da
    // PRÓXIMA geração de treino — `ctx.tick()` alimenta `l1_samples`/`l2_samples`/
    // `slow_samples`/`policy_samples`/`nan_seres` incondicionalmente quando
    // `--ativacao` está ligado, sem saber que esta corrida é held-out. Sem este
    // `clear()`, o relatório `[ativacao]`/`[lento]` da geração de treino seguinte
    // misturaria amostras da pista reservada com amostras da pista de treino.
    ctx.l1_samples.clear();
    ctx.l2_samples.clear();
    ctx.slow_samples.clear();
    ctx.policy_samples.clear();
    ctx.nan_seres.clear();
    // `regiao_l1`/`regiao_l2` (`--regions`, src/analysis/regioes.rs) andam em lockstep
    // com `l1_samples`/`l2_samples` — mesmo risco de contaminação, mesmo conserto.
    ctx.regiao_l1.clear();
    ctx.regiao_l2.clear();
    // Hostile world back exactly as the training generation left it, including the
    // per-generation telemetry counters: the held-out ticks ran with the mechanisms
    // suspended, so anything they added to those counters would be a number attributed
    // to a generation that did not produce it.
    ctx.stations = hostile_saved.0;
    ctx.predator = hostile_saved.1;
    ctx.thermal = hostile_saved.2;
    ctx.sensor_cost = hostile_saved.3;
    ctx.tel_dry_beings = telemetry_saved.0;
    ctx.tel_predator_ticks = telemetry_saved.1;
    ctx.tel_predator_life = telemetry_saved.2;
    ctx.tel_station_fuel = telemetry_saved.3;
    ctx.tel_tire_temp_sum = telemetry_saved.4;
    ctx.tel_tire_temp_n = telemetry_saved.5;
    ctx.hip_mem = hip_saved.0;
    ctx.hip_genes = hip_saved.1;
    ctx.hip_writer = hip_saved.2;

    if let Some(s) = samples_saved {
        // mid-generation call: the training generation's own samples go back untouched
        ctx.l1_samples = s.0;
        ctx.l2_samples = s.1;
        ctx.slow_samples = s.2;
        ctx.policy_samples = s.3;
        ctx.nan_seres = s.4;
        ctx.regiao_l1 = s.5;
        ctx.regiao_l2 = s.6;
    }

    TrackEval {
        alive: states.iter().map(|s| s.life_left > 0.0).collect(),
        fitness: fitness_ho,
        laps_closed,
        lap_m: lap_dist,
        tank: eval_tank,
    }
}

/// What `eval_prepare` hands to the rest of the run.
pub(crate) struct EvalPrepared {
    pub(crate) city_spawns: Option<Vec<universe::organism_city::CitySpawn>>,
    pub(crate) earned_life: bool,
    pub(crate) eval_tank: f32,
    pub(crate) held_city: Option<universe::organism_city::CityPlan>,
    pub(crate) held_out_start: Option<crate::starting_grid::StartingSlot>,
    pub(crate) held_stations: Vec<[f32; 8]>,
    pub(crate) hip_saved: (Vec<universe::gpu::hippocampus::SectorMemory>, Vec<f32>, Option<std::io::BufWriter<std::fs::File>>),
    pub(crate) hostile_saved: (Vec<universe::resources::EnergyStation>, Option<universe::predator::Predator>, Vec<universe::tire_thermal::ThermalParams>, Vec<f32>),
    pub(crate) lap_dist: f64,
    pub(crate) n_wp: usize,
    pub(crate) organism_saved: (Option<universe::gpu::organism::OrganismGpu>, Option<universe::gpu::taxi::TaxiGpu>, Option<universe::gpu::organism_feedback::OrganismFeedback>, Vec<universe::gpu::organism::OrganismState>, Option<universe::gpu::traffic::TrafficGpu>, Vec<[f32; 16]>),
    pub(crate) organism_taxi: bool,
    pub(crate) samples_saved: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<[f32; 3]>, std::collections::HashSet<usize>, Vec<universe::analysis::regioes::ContextoAmostra>, Vec<universe::analysis::regioes::ContextoAmostra>)>,
    pub(crate) saved_diagnostics: Option<crate::driving_diagnostics::DrivingDiagnostics>,
    pub(crate) telemetry_saved: (u32, u64, f64, f64, f64, u64),
}

/// Saves the training state the evaluation must not disturb (diagnostics, organism, samples,
/// hostile world, hippocampus, telemetry), loads the evaluation world and resets the recurrent
/// state; tank, start pose and city spawns of the evaluation.
pub(crate) fn eval_prepare(ctx: &mut GpuCtx, n_seres: usize, same_start: bool, world_ho: &mut VoxelWorld, rules: EvalRules) -> EvalPrepared {
    // Held-out ticks must never enter the training replay observation stream.
    let saved_diagnostics = ctx.driving_diagnostics.take();
    let organism_taxi = ctx.organism.is_some();
    let organism_saved = (
        ctx.organism.take(),
        ctx.taxi.take(),
        ctx.organism_feedback.take(),
        std::mem::take(&mut ctx.organism_samples),
        ctx.traffic.take(),
        std::mem::take(&mut ctx.traffic_samples),
    );
    let samples_saved = rules.preserve_samples.then(|| {
        (
            std::mem::take(&mut ctx.l1_samples),
            std::mem::take(&mut ctx.l2_samples),
            std::mem::take(&mut ctx.slow_samples),
            std::mem::take(&mut ctx.policy_samples),
            std::mem::take(&mut ctx.nan_seres),
            std::mem::take(&mut ctx.regiao_l1),
            std::mem::take(&mut ctx.regiao_l2),
        )
    });
    let held_city = organism_taxi.then(|| universe::organism_city::build_city(world_ho));
    let held_stations = if organism_taxi {
        let stations = held_city.as_ref().unwrap().stations.clone();
        universe::organism_scenario::validate_city(&world_ho, &stations)
            .expect("held-out taxi topology");
        stations
    } else {
        Vec::new()
    };
    // Troca a geometria na GPU (grade/fluxo/alturas/heightmap) sem recriar device
    // nem pipeline — ver `GpuCtx::reload_world`. Reseta o estado recorrente (CfC)
    // para que os seres cheguem na pista reservada sem memória da pista de treino
    // desta geração — mesmo contrato de "reset entre gerações" que já existe no
    // laço principal (main(), bloco "Reseta CfC entre gerações").
    ctx.reload_world(&world_ho);
    if rules.reset_decision_cache {
        ctx.last_intents.clear();
        ctx.brain_tick = 0;
    }
    ctx.reset_cfc(n_seres);
    for i in 0..n_seres {
        ctx.brain.reset_cfc(i);
        // #292 review H3: the training pass starts every generation with the lifetime
        // state cleared (`upload_lifetime` rewrites the whole buffer); without this the
        // evaluator would start from what the training pass left in it (feedback,
        // plasticity, eligibility, counters); the config genes are kept.
        if organism_taxi || rules.training_tick {
            ctx.brain.reset_lifetime(i);
        }
    }
    // ── HOSTILE WORLD: suspended for the held-out run (BODY PHASE) ────────────
    //
    // Same contamination the `l1_samples.clear()` below already fixes, one layer
    // deeper: `ctx` is shared with the training loop, so without this the D7 stations
    // would still be sitting at the coordinates of the TRAINING track — placed from
    // `world.waypoints_world` a moment ago, now floating over a different geometry —
    // and the predator would be hunting on the reserved track too. Both would move the
    // held-out number for reasons that have nothing to do with the route generalising,
    // which is the only question this function asks.
    //
    // It is also the choice already recorded for `--fuel` in this function's header:
    // held-out measures whether the ROUTE generalises, not whether tank management
    // does. Scarce stations, a predator and a tyre thermal are three more survival
    // budgets, and they belong on the same side of that line.
    //
    // Saved and restored rather than rebuilt: the station charges are mid-generation
    // state, and rebuilding them would silently refill the field the training
    // generation had already drained.
    let hostile_saved = (
        std::mem::take(&mut ctx.stations),
        ctx.predator.take(),
        std::mem::take(&mut ctx.thermal),
        std::mem::take(&mut ctx.sensor_cost),
    );
    // C1 — the hippocampus is suspended for the held-out run, on the same side of the
    // same line as fuel, the stations and the predator above.
    //
    // Suspended and not merely paused: this loop never calls `accumulate` or `cross`, so
    // leaving the bank in place would have every being reading, tick after tick, the
    // memory of the TRAINING track's sectors while driving a different geometry — sector
    // 7 of one track is not sector 7 of another. Held-out asks whether the ROUTE
    // generalises; a frozen memory of the wrong track moves that number for a reason that
    // has nothing to do with the question. The writer goes with it so the generation's
    // `hip_gen<N>.f32` does not gain rows from a track it does not describe.
    //
    // Taken and restored, not rebuilt: the 24 slots are mid-generation state that the
    // training loop is still accumulating into.
    let hip_saved = (
        std::mem::take(&mut ctx.hip_mem),
        std::mem::take(&mut ctx.hip_genes),
        ctx.hip_writer.take(),
    );
    let telemetry_saved = (
        ctx.tel_dry_beings,
        ctx.tel_predator_ticks,
        ctx.tel_predator_life,
        ctx.tel_station_fuel,
        ctx.tel_tire_temp_sum,
        ctx.tel_tire_temp_n,
    );

    let lap_dist = world_ho.lap_distance as f64;
    let n_wp = world_ho.waypoints_world.len();
    // Tank: legacy held-out reuses the TRAINING track's `FUEL_TANK` (and never refuels);
    // `own_tank_and_refuel` sizes it for this track like the training loop does on a
    // track change (`automatic_fuel_tank`), when `--fuel-auto` is on.
    let eval_tank = {
        let k = FUEL_AUTO_K.load(Ordering::Relaxed);
        if rules.own_tank_and_refuel && k > 0.0 {
            automatic_fuel_tank(lap_dist, k, SETOR_PAGA.load(Ordering::Relaxed))
        } else {
            FUEL_TANK.load(Ordering::Relaxed)
        }
    };
    let earned_life = rules.earned_life && LIFE_EARN.load(Ordering::Relaxed) > 0.0;
    let held_out_start = if same_start && !organism_taxi {
        Some(canonical_start(&world_ho).unwrap_or_else(|error| {
            panic!("invalid held-out canonical start: {error}");
        }))
    } else {
        None
    };
    // Held-out evaluation keeps the slot map fixed (rotation 0): it compares genomes
    // on one identical layout, and the layout itself is recorded by the manifest.
    let city_spawns = organism_taxi.then(|| {
        universe::organism_city::spawn_slots(&world_ho, &held_stations, n_seres)
            .expect("held-out city spawn capacity")
    });
    EvalPrepared { city_spawns, earned_life, eval_tank, held_city, held_out_start, held_stations, hip_saved, hostile_saved, lap_dist, n_wp, organism_saved, organism_taxi, samples_saved, saved_diagnostics, telemetry_saved }
}

/// What `eval_states` hands to the rest of the run.
pub(crate) struct EvalStates {
    pub(crate) checkpoint: Vec<u32>,
    pub(crate) dist_acum: Vec<f64>,
    pub(crate) laps_closed: Vec<u32>,
    pub(crate) life_progress_max: Vec<f64>,
    pub(crate) pos_prev: Vec<[f32; 3]>,
    pub(crate) prog_acum: Vec<f64>,
    pub(crate) prog_prev: Vec<f32>,
    pub(crate) states: Vec<BeingState>,
}

/// BeingState of every car on the evaluation world, the per-being accumulators and the organism
/// start of the evaluation.
pub(crate) fn eval_states(ev_prep: &mut EvalPrepared, ctx: &mut GpuCtx, genomes: &[Genome], evolving_body: bool, n_seres: usize, n_ticks: usize, world_ho: &mut VoxelWorld, kan_knots: &[[f32; universe::kan::KAN_OUT_KNOTS]; 3]) -> EvalStates {
    let EvalPrepared { ref city_spawns, earned_life, eval_tank, ref held_city, ref held_out_start, ref held_stations, n_wp, organism_taxi, .. } = *ev_prep;
    let mut states: Vec<BeingState> = (0..n_seres)
        .map(|i| {
            let (pos, fwd) = if let Some(spawns) = &city_spawns {
                (spawns[i].position, spawns[i].forward)
            } else if let Some(slot) = held_out_start {
                (
                    [slot.position.x, 0.0, slot.position.y],
                    [slot.forward.x, 0.0, slot.forward.y],
                )
            } else {
                let wi = (i * n_wp / n_seres).min(n_wp - 1);
                let wp = world_ho.waypoints_world[wi];
                (
                    [wp.x, 0.0, wp.y],
                    frente_do_waypoint(&world_ho.waypoints_world, wi),
                )
            };
            BeingState {
                phys: body_evolution::at_birth(&genomes[i], evolving_body, pos, fwd),
                prev_steer: 0.0,
                stagnation_ticks: 0,
                wall_ticks: 0,
                collision_energy_j: 0.0,
                impact_count: 0,
                hole_hits: 0,
                hole_cooldown_ticks: 0,
                center_prog: 0.0,
                sensor_steer: 0.0,
                sensor_thr: 0.0,
                sensor_brk: 0.0,
                wp_near: 0,
                fuel: body_evolution::tank_capacity(&genomes[i], evolving_body, eval_tank),
                fuel_capacity: body_evolution::tank_capacity(&genomes[i], evolving_body, eval_tank),
                ticks_alive: 0,
                // Vida CHEIA (ver doc da função: held-out mede rota, não orçamento de fôlego),
                // unless the training life budget was asked for (`EvalRules::earned_life`).
                life_left: if earned_life {
                    LIFE_START as f64
                } else {
                    n_ticks as f64
                },
                reverse_timer: 0.0,
                post_reverse_lockout: 0.0,
                shift_cooldown: 0.0,
                shift_up_prev: 0.0,
                shift_down_prev: 0.0,
                nm_reserva: [1.0; 4],
                tire_temp: universe::tire_thermal::DEFAULT_AMBIENT,
                re_falhas: 0,
                re_desde_saida: 999.0,
                dano: 0.0,
                joy_tick: 0.0,
                learning_reward: 0.0,
                joy_streak: 0.0,
                edge_row6: 0.0,
                edge_row7: 0.0,
                phantom_d_min: 30.0,
                dist_wall_l: 40.0,
                dist_wall_r: 40.0,
                dist_wall_f: 50.0,
            }
        })
        .collect();

    let dist_acum: Vec<f64> = vec![0.0; n_seres];
    let prog_acum: Vec<f64> = vec![0.0; n_seres];
    let checkpoint: Vec<u32> = vec![0; n_seres];
    let laps_closed: Vec<u32> = vec![0; n_seres];
    let life_progress_max: Vec<f64> = vec![0.0; n_seres];
    let prog_prev: Vec<f32> = (0..n_seres)
        .map(|i| world_ho.get_track_progress(states[i].phys.pos[0], states[i].phys.pos[2]))
        .collect();
    let pos_prev: Vec<[f32; 3]> = states.iter().map(|s| pos_of(&s.phys)).collect();

    // Tick de aquecimento — mesmo contrato do laço de treino (JIT/compilação
    // descartada, não entra na fitness).
    if organism_taxi {
        ctx.start_organism(
            genomes,
            &held_stations,
            &held_city.as_ref().unwrap().traffic_lights(),
            n_seres,
            TaxiMode::Production,
        )
        .expect("held-out organism birth");
        ctx.taxi
            .as_mut()
            .unwrap()
            .configure_routes(&ctx.device, &world_ho, &held_stations)
            .expect("held-out road routes");
        ctx.sample_organism(&mut states)
            .expect("held-out initial state");
    } else {
        assert!(
            ctx.tick(&mut states, n_seres, 1.0 / 64.0, 0, kan_knots),
            "held-out warmup failed"
        );
    }

    EvalStates { checkpoint, dist_acum, laps_closed, life_progress_max, pos_prev, prog_acum, prog_prev, states }
}

