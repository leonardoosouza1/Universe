//! Per-generation accumulators (odometer, progress, sectors, portals, laps, piece stats) and the
//! organism-taxi episode setup, warm-up tick and resume of a mid-episode snapshot. Moved verbatim
//! (modsplit step 6).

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

/// What `accumulators` hands to the rest of the run.
pub(crate) struct Accumulators {
    pub(crate) checkpoint: Vec<u32>,
    pub(crate) cruzamentos: Vec<Vec<(u32, u32)>>,
    pub(crate) dist_acum: Vec<f64>,
    pub(crate) lap_tracker: crate::laps::LapTracker,
    pub(crate) life_progress_max: Vec<f64>,
    pub(crate) piece_stats: Option<crate::piece_stats::PieceStats>,
    pub(crate) portais: Vec<f32>,
    pub(crate) pos_prev: Vec<[f32; 3]>,
    pub(crate) prog_acum: Vec<f64>,
    pub(crate) prog_prev: Vec<f32>,
    pub(crate) voltas_reais: Vec<u32>,
}

/// Per-generation accumulators of every being: odometer, track progress, survival high-water
/// mark, ordered sectors, sector crossings (ghost), curve portals, real laps, lap ledger,
/// previous progress/position and the piece-stats ledger.
pub(crate) fn accumulators(cli: &mut Cli, su_world: &mut FirstWorld, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, generation_idx: usize) -> Accumulators {
    let Cli { n_seres, organism_taxi, ref out_dir, piece_stats_on, .. } = *cli;
    let FirstWorld { ref mut world, .. } = *su_world;
    let TrackOfGen { seed_gen, .. } = *g_track;
    let StatesOfGen { ref states, .. } = *g_states;
    // ── Odômetro ───────────────────────────────────────────────────────────
    let dist_acum: Vec<f64> = vec![0.0; n_seres];
    // Progresso AO LONGO DA PISTA, monotônico e com tratamento de cruzamento de linha.
    //
    // A fitness era o hodômetro puro (`dist_acum`), que conta qualquer deslocamento:
    // fora da pista, em círculo, indo e voltando. Seguir o circuito nunca deu vantagem
    // nenhuma — e o replay mostrou o campeão indo RETO e saindo da pista na primeira
    // curva. Ele não errava a curva; fazer a curva não valia nada.
    let prog_acum: Vec<f64> = vec![0.0; n_seres];
    // Survival uses a separate high-water mark. It pays a newly conquered track
    // metre once, never odometer motion or repeated forward/backward oscillation.
    let life_progress_max: Vec<f64> = vec![0.0; n_seres];
    // Checkpoint alcançado por cada ser, EM ORDEM. É o que dá motivo para terminar
    // a volta.
    //
    // Antes a fitness premiava "andar e ficar vivo": um ser parado aos 265 m tinha a
    // mesma nota de um que tentasse ir além, então não havia gradiente que levasse ao
    // fim do circuito. E rodar em círculo dentro da pista não custava nada.
    //
    // O checkpoint só conta se for o PRÓXIMO da sequência. Voltar não desconta, mas
    // também não adianta: repetir um trecho não rende checkpoint nenhum. Assim o único
    // caminho para subir na fitness é AVANÇAR no traçado.
    let checkpoint: Vec<u32> = vec![0; n_seres];
    // D6: cruzamentos (setor, tick) por ser — vira o fantasma da próxima gen.
    let cruzamentos: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_seres];
    // Portais de recompensa NAS CURVAS, não em intervalos iguais.
    //
    // Leonardo: *"cada curva dá combustível, logo eles vão aprender fazer curva"*.
    //
    // Setor uniforme paga por andar; portal na curva paga por CURVAR. Como a coisa
    // que eles não sabem fazer é exatamente sair da curva, o pagamento vai onde a
    // competência falta. E os trechos retos deixam de render nada, então acelerar em
    // linha reta para de ser estratégia.
    //
    // Um portal por vértice com curva acima de 8°, mais a linha de chegada.
    let portais: Vec<f32> = {
        let wps = &world.waypoints_world;
        let mut acc = 0.0f32;
        let mut v: Vec<f32> = vec![0.0];
        for i in 1..wps.len().saturating_sub(1) {
            acc += wps[i].distance(wps[i - 1]);
            let a = (wps[i] - wps[i - 1]).normalize_or_zero();
            let b = (wps[i + 1] - wps[i]).normalize_or_zero();
            let ang = a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
            if ang > 8.0 {
                v.push(acc);
            }
        }
        v
    };
    if generation_idx == 0 && !organism_taxi {
        println!(
            "  [portais] {} portais em curvas > 8° (uniforme seriam {})",
            portais.len(),
            N_CHECKPOINTS
        );
    }
    let voltas_reais: Vec<u32> = vec![0; n_seres];
    // C0 (`laps.rs`): per-lap ledger of THIS generation. `voltas_reais` counts laps;
    // this records what each one cost — ticks per sector, metres, grass, damage.
    let lap_tracker = laps::LapTracker::new(n_seres);
    let prog_prev: Vec<f32> = (0..n_seres)
        .map(|i| world.get_track_progress(states[i].phys.pos[0], states[i].phys.pos[2]))
        .collect();
    let pos_prev: Vec<[f32; 3]> = states.iter().map(|s| pos_of(&s.phys)).collect();
    // `--piece-stats` (#292): per piece type of this generation's training track.
    let piece_stats: Option<piece_stats::PieceStats> = if piece_stats_on {
        match piece_table_for(seed_gen, &world) {
            Some((ivs, table)) => {
                let path = format!("{out_dir}/pieces_{seed_gen}.json");
                if !std::path::Path::new(&path).exists() {
                    std::fs::write(&path, serde_json::to_vec_pretty(&table).expect("piece table"))
                        .unwrap_or_else(|e| eprintln!("WARNING could not write {path}: {e}"));
                }
                Some(piece_stats::PieceStats::new(
                    seed_gen,
                    world.lap_distance as f64,
                    ivs,
                    world.waypoints_world.iter().map(|p| [p.x, p.y]).collect(),
                    &states.iter().map(|s| [s.phys.pos[0], s.phys.pos[2]]).collect::<Vec<_>>(),
                ))
            }
            None => {
                if generation_idx == 0 {
                    eprintln!(
                        "[pieces] seed {seed_gen} is not a challenge/drill track: no piece table"
                    );
                }
                None
            }
        }
    } else {
        None
    };

    // Warm-up tick (JIT compilation). Its side effects (CfC state, the
    // P1.7 period counters, `--observe`'s and
    // `--record-wave`'s row 0) are not, and reach every recording this run produces.
    // Before Task 5 this line was merely misleading; it is now load-bearing: the
    // open-loop screen's bit-exact parity (`screen.rs`) depends on row 0 being
    // recorded here and replayed there, because the P1.7 per-neuron recompute
    // counter only advances once per brain dispatch. `--observe`/`--record-wave`
    // record this tick deliberately — do not "fix" it to discard its side effects
    // without re-deriving screen.rs's warm-up replay, or parity breaks silently.
    Accumulators { checkpoint, cruzamentos, dist_acum, lap_tracker, life_progress_max, piece_stats, portais, pos_prev, prog_acum, prog_prev, voltas_reais }
}

/// What `taxi_setup` hands to the rest of the run.
pub(crate) struct TaxiSetup {
    pub(crate) school_aggregates: Option<Vec<crate::school_batch::SchoolAggregate>>,
}

/// Organism-taxi episode setup (school aggregates, start of the organism run, resume of a
/// mid-episode snapshot).
pub(crate) fn taxi_setup(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, generation_idx: usize) -> TaxiSetup {
    let Cli { organism_taxi, .. } = *cli;
    let BenchPlan { .. } = *su_bench;
    let SchoolPlan { .. } = *su_school;
    let FirstWorld { .. } = *su_world;
    let GpuSetup { .. } = *su_ctx;
    let Population { .. } = *su_pop;
    let LoopState { .. } = *su_loop;
    let TrackOfGen { .. } = *g_track;
    let StartOfGen { .. } = *g_start;
    let StatesOfGen { .. } = *g_states;
    let school_aggregates: Option<Vec<school_batch::SchoolAggregate>> = None;
    if organism_taxi {
        taxi_start(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_loop, g_track, g_start, g_states, generation_idx);
    }
    TaxiSetup { school_aggregates }
}

/// What `warm_up` hands to the rest of the run.
pub(crate) struct WarmUp {
    pub(crate) first_tick: usize,
}

/// JIT warm-up tick (load-bearing: its side effects are part of the reference trajectory) and the
/// first tick of a resumed generation.
pub(crate) fn warm_up(cli: &mut Cli, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_eco: &mut EcologyOfGen, g_acc: &mut Accumulators, generation_idx: usize) -> WarmUp {
    let Cli { n_seres, n_ticks, organism_taxi, ref resume_state, .. } = *cli;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref checkpoint_config, .. } = *su_ident;
    let LoopState { kan_knots_global, .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let EcologyOfGen { ref mut ecology, .. } = *g_eco;
    let Accumulators { ref mut checkpoint, ref mut cruzamentos, ref mut dist_acum, ref mut lap_tracker, ref mut life_progress_max, ref mut pos_prev, ref mut prog_acum, ref mut prog_prev, ref mut voltas_reais, .. } = *g_acc;
    if !organism_taxi && !ctx.tick(&mut *states, n_seres, 1.0 / 64.0, 0, &kan_knots_global) {
        eprintln!("[ERROR] warmup failed; no valid generation result can be reported");
        crate::batch::exit(1);
    }

    let mut first_tick = 0;
    if generation_idx == 0 {
        if let Some(path) = resume_state.as_ref() {
            let (tick, generation, aux) = organism_checkpoint::load(
                &mut *ctx,
                &mut *states,
                std::path::Path::new(path),
                &checkpoint_config,
            )
            .expect("checkpoint restore failed");
            assert_eq!(generation, gen_abs);
            assert!(tick <= n_ticks, "checkpoint beyond requested horizon");
            first_tick = tick;
            macro_rules! restore_vector {
                ($name:ident) => {
                    *$name = serde_json::from_value(aux[stringify!($name)].clone())
                        .expect("checkpoint episode vector");
                    assert_eq!($name.len(), n_seres, "checkpoint episode length");
                };
            }
            restore_vector!(dist_acum);
            restore_vector!(prog_acum);
            restore_vector!(prog_prev);
            restore_vector!(pos_prev);
            restore_vector!(checkpoint);
            restore_vector!(voltas_reais);
            restore_vector!(life_progress_max);
            restore_vector!(cruzamentos);
            *lap_tracker = serde_json::from_value(aux["lap_tracker"].clone())
                .expect("checkpoint lap tracker");
            if let Some(runtime) = ecology.as_mut() {
                runtime
                    .restore_checkpoint(
                        serde_json::from_value(aux["ecology"].clone())
                            .expect("checkpoint ecology"),
                    )
                    .expect("invalid ecology state");
            }
            ctx.sample_organism(&mut *states)
                .expect("restored organism invalid");
            if let Some(diagnostics) = ctx.driving_diagnostics.as_mut() {
                let ids: Vec<u64> = ecology
                    .as_ref()
                    .map(|e| e.lineage_ids().to_vec())
                    .unwrap_or_else(|| (1..=n_seres as u64).collect());
                let positions: Vec<_> = states.iter().map(|s| s.phys.pos).collect();
                diagnostics
                    .resume_identity(tick, &ids, &genomes, &positions)
                    .expect("resume trace identity");
            }
        }
    }
    WarmUp { first_tick }
}

/// Organism-taxi start of the generation (the body of `if organism_taxi` in `taxi_setup`).
pub(crate) fn taxi_start(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, generation_idx: usize) {
    generation::episode::organism_start(cli, su_bench, su_school, su_world, su_ctx, su_pop, g_start, g_states, generation_idx);
    let Cli { feedback_mode, fixed_spawn_slots, lifetime_flags, n_seres, navigation_observation, ref out_dir, plasticity_freeze_after, pop_seed, ref research_body, research_city_family, research_city_seed, ref research_distance_stages, research_linear, research_mutation, research_retention, ref mut research_start_distance, ruido_drop, ruido_sigma, school_advance_gens, school_advance_p, school_bench, school_cross_city, school_curriculum, school_deadline_frac, school_eval_starts, ref mut school_lesson, ref school_lessons, school_select, school_service_legacy, ref mut school_shared_pick, school_shared_start, school_start_fold, school_start_pool, school_stop_envelope, school_stop_shaping, school_stop_shaping_ref_mps, school_stop_zone_entry_min_mps, taxi_reference_witness, .. } = *cli;
    let BenchPlan { school_stop_envelope_clamp_m, .. } = *su_bench;
    let SchoolPlan { genome_count, ref provenance, school_contract, school_horizon_ticks, .. } = *su_school;
    let FirstWorld { ref mut organism_city, ref mut organism_stations, ref service_course, ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { .. } = *su_pop;
    let LoopState { ref mut research_distance_index, ref mut school_lesson_index, .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StartOfGen { ref school_starts, .. } = *g_start;
    let StatesOfGen { ref city_spawns, spawn_rotation, ref mut states, .. } = *g_states;
    ctx.sample_organism(&mut *states)
        .expect("invalid organism genesis");
    let spawn_slots_json = city_spawns.as_ref().map(|slots| {
        slots
            .iter()
            .enumerate()
            .map(|(k, slot)| {
                serde_json::json!({"slot": k, "x_m": slot.position[0], "z_m": slot.position[2],
                    "forward": [slot.forward[0], slot.forward[2]], "depot_distance_m": slot.depot_distance_m})
            })
            .collect::<Vec<_>>()
    });
    let spawn_assignment_json = serde_json::json!({
        "mode": if fixed_spawn_slots { "fixed" } else { "rotated_by_hash_generation_seed" },
        "rotation": spawn_rotation,
        "being_to_slot": "(being + rotation) % n",
        "contract": "lane centre, flow heading, >=18 m from stations, >=8 m apart, 4.5 m from walls",
    });
    let manifest = serde_json::json!({
        "scenario": universe::organism_scenario::SCENARIO_ID,
        "observation": universe::organism_scenario::observation_id_with_powertrain(navigation_observation,statics::organism_powertrain_v2()),
        "navigation_observation": navigation_observation,
        "spawn_slots": spawn_slots_json,
        "spawn_assignment": spawn_assignment_json,
        "action": if statics::organism_powertrain_v2() {"vehicle-taxi-intent96-active10-powertrain-v2"} else {universe::organism_scenario::ACTION_ID},
        "task_potential": universe::gpu::taxi_routes::ROAD_POTENTIAL_VERSION,
        "controller": if taxi_reference_witness {universe::gpu::taxi_witness::TAXI_WITNESS_ID} else if research_linear {"evolved-linear-wave-v2"} else {"evolved-native"},
        "learning_evidence": !taxi_reference_witness,
        "generation": gen_abs, "tick_rate": 64, "stations": organism_stations,
        "geometry": universe::organism_scenario::export_world_geometry(&world),
        "city": organism_city.as_ref().unwrap().metadata(),
        "sensory_channels": universe::organism_channels::channel_manifest_with_powertrain(navigation_observation,statics::organism_powertrain_v2()),
        "traffic_observation": {"schema":universe::gpu::traffic::TRAFFIC_OBSERVATION_ID,"wave_channels":{"present":172,"distance_fraction_100m":173,"phase":182,"time_remaining_fraction":191}},
        "body_state_owner": "GPU", "body_sample_stride": 64,
        "sensor_extras": "organism-resident-extras-v1",
        "action_channels": ["throttle", "steer", "brake", "gear_up", "gear_down", "service", "pickup", "dropoff", "reverse"],
        "action_stride": 96, "active_action_channels": 9,
        "pedal_arbitration": if statics::organism_brake_priority() { "exclusive_brake_priority_v1_epsilon_1e-6" } else if statics::organism_legacy_pedals() { "legacy_signed_net_no_exclusive_no_low_speed_brake" } else if statics::organism_signed_brake() { "exclusive_signed_net_v1_signed_brake" } else { "exclusive_signed_net_v1" },
        "static_rest": if statics::organism_legacy_pedals() { "off" } else { "bounded_contact_v1" },
        "tire_force_frame": if statics::organism_legacy_tire_frame() { "legacy_v1" } else { "power_conjugate_v2" },
        "simulation_transfer": "resident GPU; host observation on sampling boundaries",
        "fitness": "1000*deliveries + bounded_task_progress + money + 0.001*age_seconds + 10*alive - 100*(1-integrity) - 100*(1-alive)",
        "motor_controller": if taxi_reference_witness {"reference GPU controller"} else {"evolved policy"}, "resource_units": "joules,kilograms",
        "sensory_remap": if navigation_observation == 5 {"160..175 interoception;176..191 taxi v5: road preview bearing in body frame + compressed route distance; no steering override"} else if navigation_observation == 4 {"160..175 interoception;176..191 taxi v4: legal-road route direction in body frame + compressed route distance; no steering override"} else if navigation_observation == 3 {"160..175 interoception;176..191 taxi v3: body-frame direction cos/sin + d/(d+100) for task and service"} else {"160..175 interoception;176..191 taxi;explicit GPS destination"}});
    let mut manifest = manifest;
    manifest["retina_geometry"] =
        serde_json::json!(universe::visao::retina_geometry_name());
    manifest["powertrain_score"] = serde_json::json!(
        if statics::organism_powertrain_v2() {
            Some(
                "service-v2 subtracts 5 per engine running->off event and starter_paid_j/1500; ecology fitness unchanged",
            )
        } else {
            None
        }
    );
    manifest["powertrain"] = serde_json::json!(if statics::organism_powertrain_v2() {
        "paid-start-load-stall-v2"
    } else {
        "legacy-v1"
    });
    if statics::organism_powertrain_v2() {
        manifest["action_channels"] = serde_json::json!([
            "throttle",
            "steer",
            "brake",
            "gear_up",
            "gear_down",
            "service",
            "pickup",
            "dropoff",
            "reverse",
            "start"
        ]);
        manifest["active_action_channels"] = serde_json::json!(10);
    }
    manifest["wheel_integration"] =
        serde_json::json!(if statics::organism_stable_wheels() {
            "implicit-2stage-v2-tcs-gain-100ms"
        } else {
            "explicit-v1-instant-tcs"
        });
    manifest["feedback_mode"] = serde_json::json!(match feedback_mode {
        1 => "symmetric",
        2 => "progress",
        _ => "legacy",
    });
    manifest["online_reward"] = serde_json::json!(match feedback_mode {
        1 =>
            "clamp(delivered - 2*damage + 0.01*energy_change + 0.01*min(0, money_change/25), -1, 1)",
        2 =>
            "clamp(delivered - 2*damage + 0.01*energy_change + 0.01*min(0, money_change/25) + 0.01*max(0, same-key task progress gain), -1, 1)",
        _ =>
            "clamp(delivered - 2*damage + 0.2*max(0,energy_change) + 0.01*min(0,energy_change), -1, 1)",
    });
    manifest["research"] = research_contract::configuration(
        *research_start_distance,
        research_linear,
        research_retention,
        taxi_reference_witness,
        motor_head_linear(),
    );
    manifest["research"]["noise_sigma_i8"] = serde_json::json!(ruido_sigma);
    manifest["research"]["dropout_probability"] = serde_json::json!(ruido_drop);
    manifest["research"]["curriculum_stage"] = serde_json::json!(research_distance_index);
    manifest["research"]["curriculum_distances_m"] = serde_json::json!(
        research_distance_stages
            .iter()
            .map(|s| s.map(|d| d.get()))
            .collect::<Vec<_>>()
    );
    manifest["research"]["prepared_delivery_starts_onboard"] = serde_json::json!(
        research_start_distance.is_some()
            && *school_lesson == Some(universe::gpu::school::Lesson::Delivery)
    );
    manifest["research"]["mutation_profile"] = serde_json::json!({"scope":format!("{:?}",research_mutation.scope()),
        "service_rows":research_mutation.metadata().service_head_rows,
        "p_mutate":research_mutation.service_head_dose().p_mutate,"sigma":research_mutation.service_head_dose().sigma});
    manifest["research"]["body_control"] = serde_json::json!(research_body);
    manifest["research"]["service_course"] =
        serde_json::json!(service_course.as_ref().map(|c| &c.metadata));
    manifest["research"]["environment_seed"] = serde_json::json!(research_city_seed);
    manifest["research"]["city_family"] =
        serde_json::json!(research_city_family.map(|v| v.name()));
    manifest["plasticity_flags"] = serde_json::json!(lifetime_flags);
    manifest["plasticity_freeze_after"] = serde_json::json!(plasticity_freeze_after);
    manifest["task_progress"] = serde_json::json!(
        "phase-aware: approach 0..100 on best road distance closed toward the nearest waiting passenger (key=id*2), carrying 100 + 0..100 toward the destination (key=id*2+1); memory in body 31/61/62"
    );
    if let (Some(lesson), Some(starts)) = (*school_lesson, school_starts.as_ref()) {
        let rotated: Vec<_> = (0..n_seres)
            .map(|slot| {
                let index = if school_eval_starts > 1 {
                    school_batch::start_index(
                        slot,
                        school_eval_starts,
                        starts.len(),
                        generation_idx * school_eval_starts,
                    )
                } else {
                    (slot + spawn_rotation) % starts.len()
                };
                starts[index].to_json()
            })
            .collect();
        manifest["school"] = serde_json::json!({
            "id": universe::gpu::school::SCHOOL_ID, "task_id": lesson.name(), "lesson_id": lesson.id(), "version": universe::gpu::school::SCHOOL_SCHEMA_VERSION,
            "mode": if school_bench { "bench" } else { "life" }, "env_seed": pop_seed, "start_tick": 0,
            "horizon_ticks": school_horizon_ticks, "tick_rate": 64,
            "observable_objective": "sub-goal direction cos/sin (178/179), d/(d+100) (183), has_task (180); v2: dx/dz per 100 m (178/179)",
            "initial_condition": "lane centre before a junction, heading along the flow, one approach per being",
            "assistance": "none", "body_version": universe::organism_scenario::SCENARIO_ID,
            "isolation": if school_bench { "taxi-taxi contacts off; passengers off; retina unchanged" } else { "none" },
            "tolerances": school_contract.to_json(),
            "success": {"move": "dist(pos,target)<=goal_radius and propelled_ticks>=propelled_min", "stop": "speed>=v_min before the area, then speed<=v_stop inside for hold_ticks while alive", "turn": "entered the junction box, then dist(pos,exit)<=gate_radius with dot(heading,exit_dir)>=align_min"},
            "failure_codes": {"1": "contact", "2": "death", "3": "corridor", "4": "born_inside_target", "5": "overshoot", "6": "drove_through_junction", "7": "wrong_exit", "8": "no_approach_speed"},
            "truncation": if lesson.is_service() && !school_service_legacy { "unfinished service-v2 attempts fail at deadline or horizon (code16, or more specific no-movement/stop code)" } else if school_deadline_frac.is_some() { "status 2 code 16 at the deadline, progress kept" } else { "status 3 at horizon, progress kept" },
            "deadline_ticks": school_deadline_frac.map(|f| (f * school_horizon_ticks as f32).round().max(1.0) as u32),
            "selection": school_select.name(),
            "score": format!("1000*success + 500*progress - 200*failed - 100*(1-integrity) - 100*(1-alive){}{}",
                if school_stop_shaping { " + stop: 300*clamp(1 - min_speed_inside/stop_shaping_ref_mps) + 200*clamp(max_near_stop_dwell/hold_ticks), near-stop=2*v_stop; success remains v_stop" } else { "" },
                if school_stop_envelope { " + stop: 200*clamp(envelope_conform_ticks/envelope_zone_ticks) - 100*clamp(envelope_excess_integral_m/stop_envelope_excess_clamp_m), v_allow(d)=sqrt(v_stop^2+2*a_ref*(d-r_goal)); success remains v_stop" } else { "" }),
        });
        let school_options = serde_json::json!({
            "stop_shaping": school_stop_shaping,
            "stop_shaping_ref_mps": school_stop_shaping_ref_mps.unwrap_or(school_contract.v_min_mps),
            "stop_envelope": school_stop_envelope,
            "stop_envelope_a_ref_mps2": universe::gpu::school::STOP_ENVELOPE_A_REF_MPS2,
            "stop_envelope_excess_clamp_m": school_stop_envelope_clamp_m,
            "stop_zone_entry_min_mps": school_stop_zone_entry_min_mps.unwrap_or(0.0),
            "stop_zone_entry_gate": school_stop_zone_entry_min_mps.map(|v| format!("failure 17 when the speed at the first braking-zone entry is below {v} m/s")),
            "fitness": if school_bench { "score" } else { "taxi fitness (life mode)" }, "lessons": rotated,
            "curriculum": school_curriculum.unwrap_or("fixed"),
            "curriculum_lessons": school_lessons.iter().map(|l| l.name()).collect::<Vec<_>>(),
            "curriculum_index": school_lesson_index, "advance_p": school_advance_p, "advance_gens": school_advance_gens,
            "start_fold": school_start_fold.name(),
            "start_assignment": if school_eval_starts > 1 { if school_start_pool > school_eval_starts { "rotating_batch_per_genome" } else { "same_deterministic_batch_per_genome" } } else { school_shared_start.map_or("per_slot_rotated_by_hash", |m| m.name()) },
            "shared_start": school_shared_pick.map(|(index, count)| serde_json::json!({"index": index, "count": count})),
            "eval_starts_per_genome": school_eval_starts,
            "genome_count": genome_count,
            "physical_slots": n_seres,
            "start_candidates": service_course.as_ref().map_or_else(|| universe::organism_school::lesson_start_candidates(&world, &organism_stations, lesson, &school_contract).len(), |c| c.starts.len()),
        });
        manifest["school"]
            .as_object_mut()
            .unwrap()
            .extend(school_options.as_object().unwrap().clone());
        manifest["school"]["start_pool"] =
            serde_json::json!(school_starts.as_ref().map_or(0, |starts| starts.len()));
        manifest["school"]["service_contract_version"] =
            serde_json::json!(if school_service_legacy { 1 } else { 2 });
        manifest["school"]["judge_revision"] =
            serde_json::json!(if school_service_legacy {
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
        manifest["school"]["service_score_v2"] = serde_json::json!(
            "progress + 1000*success*clamp(delivery_delta,0,1) + 200*(best_readiness + accepted_pickup_in_full_delivery) + 500*success - 200*failed - 100*damage - 100*dead - charged_seconds - min(collision_j/1000,200)"
        );
        manifest["school"]["cross_city"] = serde_json::json!(school_cross_city);
        manifest["school"]["powertrain_penalty_active"] =
            serde_json::json!(statics::organism_powertrain_v2() && !school_service_legacy);
        if statics::organism_powertrain_v2() {
            let formula = manifest["school"]["service_score_v2"]
                .as_str()
                .unwrap()
                .to_owned();
            manifest["school"]["service_score_v2"] = serde_json::json!(format!(
                "{formula} - 5*engine_off_events - starter_paid_j/1500"
            ));
        }
        manifest["school"]["start_pool_requested"] =
            serde_json::json!(school_start_pool.max(school_eval_starts));
        if lesson.is_service() {
            manifest["school"]["score"] = if school_service_legacy {
                serde_json::json!(
                    "progress + 1000*delivery_delta - 200*failed - 100*damage - 100*dead"
                )
            } else {
                manifest["school"]["service_score_v2"].clone()
            };
        }
        manifest["school"]["failure_codes"] = serde_json::Value::Object(
            (1..=18)
                .map(|code| {
                    (
                        code.to_string(),
                        serde_json::json!(universe::gpu::school::fail_code_name(code)),
                    )
                })
                .collect(),
        );
        if school_bench {
            manifest["fitness"] =
                serde_json::Value::String("school score (see school)".to_string());
        }
        manifest["provenance"] = provenance.clone();
    }
    std::fs::write(
        format!("{out_dir}/organism_gen{gen_abs:04}.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .expect("organism manifest write");
}

/// Taxi mode, bench setup, `GpuCtx::start_organism`, reference witness, ghost world and the
/// school starts of the organism episode.
pub(crate) fn organism_start(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, g_start: &mut StartOfGen, g_states: &mut StatesOfGen, generation_idx: usize) {
    let Cli { ecology_founders, ecology_on, ref ghost_bench, n_seres, ref mut research_start_distance, school_bench, school_cross_city, school_deadline_frac, school_eval_starts, ref mut school_lesson, school_service_legacy, school_stop_envelope, school_stop_shaping, school_stop_shaping_ref_mps, school_stop_zone_entry_min_mps, taxi_reference_witness, .. } = *cli;
    let BenchPlan { school_stop_envelope_clamp_m, .. } = *su_bench;
    let SchoolPlan { school_contract, school_horizon_ticks, .. } = *su_school;
    let FirstWorld { ref mut organism_city, ref mut organism_stations, ref service_course, ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let StartOfGen { ref ghost_world, ref school_starts, .. } = *g_start;
    let StatesOfGen { ref bench_setup, spawn_rotation, .. } = *g_states;
    // `school_bench` is the default mode *when a school lesson exists*.
    // Passing it unconditionally makes the ordinary taxi world look like
    // a bench and disables passenger issuance in `taxi.wgsl`.
    let taxi_mode = if ghost_bench.is_some() {
        // Ghost bench: isolated motor bench, no passengers, no shared stock use.
        TaxiMode::MotorBench
    } else if school_bench && school_lesson.is_some_and(|lesson| lesson.is_service()) {
            TaxiMode::ServiceBench
        } else if school_lesson.is_some() && school_bench {
            TaxiMode::MotorBench
        } else {
            TaxiMode::Production
        };
    if let Some(setup) = bench_setup.as_ref() {
        ctx.bench_initial_bodies = setup.initial_bodies.clone();
        if let Some(parked) = setup.parked.as_ref() {
            ctx.bench_parked = parked.clone();
        }
        if let Some(straight) = setup.straight.as_ref() {
            ctx.bench_straight = straight.clone();
        }
    }
    ctx.start_organism(
        &genomes,
        &organism_stations,
        &organism_city.as_ref().unwrap().traffic_lights(),
        if ecology_on {
            ecology_founders.unwrap_or(n_seres)
        } else {
            n_seres
        },
        taxi_mode,
    )
    .expect("organism initialization failed");
    if taxi_reference_witness {
        ctx.taxi_witness = Some(universe::gpu::taxi_witness::TaxiWitnessGpu::new(
            &ctx.device,
            ctx.capacity,
            school_lesson.map_or(0, |lesson| lesson.id()),
        ));
    }
    ctx.taxi
        .as_mut()
        .unwrap()
        .configure_routes(&ctx.device, &world, &organism_stations)
        .expect("organism road routes");
    if let Some(ghost) = ghost_world.as_ref() {
        ctx.taxi.as_mut().unwrap().set_home(Some(ghost.home));
    }
    if let Some(starts) = school_starts.as_ref() {
        // Bench: passengers off (the judge owns the task slots). Life: passengers on.
        ctx.taxi.as_mut().unwrap().set_mode(
            if school_bench && school_lesson.is_some_and(|lesson| lesson.is_service()) {
                TaxiMode::ServiceBench
            } else if school_bench {
                TaxiMode::MotorBench
            } else {
                TaxiMode::Production
            },
        );
        if ctx.school.is_none() {
            ctx.school = Some(universe::gpu::school::SchoolGpu::new(
                &ctx.device,
                ctx.capacity,
                school_contract,
                school_horizon_ticks,
                school_bench,
                school_stop_shaping,
                school_stop_envelope,
            ));
            if let Some(school) = ctx.school.as_mut() {
                school.stop_envelope_excess_clamp_m = school_stop_envelope_clamp_m;
                school.service_v2 = !school_service_legacy;
                school.prepared_delivery = research_start_distance.is_some()
                    && *school_lesson == Some(universe::gpu::school::Lesson::Delivery);
                if let Some(reference) = school_stop_shaping_ref_mps {
                    if reference < school.contract.v_min_mps {
                        eprintln!(
                            "--school-stop-shaping-ref-mps must not be below the contract's v_min ({})",
                            school.contract.v_min_mps
                        );
                        crate::batch::exit(2);
                    }
                    school.stop_shaping_ref_mps = reference;
                }
                if let Some(gate) = school_stop_zone_entry_min_mps {
                    school.stop_zone_entry_min_mps = gate;
                }
                school.deadline_ticks = school_deadline_frac.map_or(0, |f| {
                    (f * school.horizon_ticks as f32).round().max(1.0) as u32
                });
            }
        }
        ctx.school.as_mut().unwrap().prepared_start = research_start_distance.is_some()
            || service_course.is_some() && !school_cross_city;
        ctx.school.as_mut().unwrap().cross_city = school_cross_city;
        ctx.school.as_mut().unwrap().prepared_delivery = research_start_distance.is_some()
            && *school_lesson == Some(universe::gpu::school::Lesson::Delivery);
        let rotated: Vec<_> = (0..n_seres)
            .map(|slot| {
                let index = if school_eval_starts > 1 {
                    school_batch::start_index(
                        slot,
                        school_eval_starts,
                        starts.len(),
                        generation_idx * school_eval_starts,
                    )
                } else {
                    (slot + spawn_rotation) % starts.len()
                };
                starts[index]
            })
            .collect();
        ctx.school
            .as_ref()
            .unwrap()
            .reset(&ctx.queue, &rotated)
            .expect("school lesson reset");
    }
}

