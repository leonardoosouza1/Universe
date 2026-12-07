//! Initial being state of a generation: start waypoint, formation, random start, school
//! starts, research context, ghost bench, city spawns, the per-generation hostile world and
//! the ecology. Moved verbatim (modsplit step 6).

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

/// What `start_states` hands to the rest of the run.
pub(crate) struct StartOfGen {
    pub(crate) canonical: Option<crate::starting_grid::StartingSlot>,
    pub(crate) formation: Option<Vec<crate::starting_grid::StartingSlot>>,
    pub(crate) ghost_world: Option<crate::ghost_bench::GhostWorld>,
    pub(crate) n_wp: usize,
    pub(crate) research_context: String,
    pub(crate) school_starts: Option<Vec<universe::gpu::school::LessonGeometry>>,
    pub(crate) wi_gen: usize,
}

/// Start waypoint of the generation, formation / random start, school starts (shared start,
/// service course, start distance), research context and the ghost-bench world.
pub(crate) fn start_states(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_world: &mut FirstWorld, su_ident: &mut CheckpointIdentity, g_track: &mut TrackOfGen, generation_idx: usize) -> StartOfGen {
    let Cli { frozen_life, ref ghost_bench, largada_aleatoria, ref liquid_bypass_rows, n_seres, navigation_observation, organism_taxi, ref out_dir, ref parked_rows, pop_seed, research_linear, research_retention, research_service_course, ref mut research_start_distance, same_start, school_cross_city, school_eval_starts, ref mut school_lesson, school_service_legacy, ref mut school_shared_pick, school_shared_start, school_start_fold, school_start_pool, start_formation, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { school_contract, school_horizon_ticks, .. } = *su_school;
    let FirstWorld { ref mut lap_dist, ref mut organism_city, ref mut organism_stations, ref service_course, ref mut world, .. } = *su_world;
    let CheckpointIdentity { bench_rotation_offset, .. } = *su_ident;
    let TrackOfGen { gen_abs, .. } = *g_track;
    // ── Estado inicial dos seres ────────────────────────────────────────────
    // Distribui ao longo dos waypoints (diversidade de posição inicial).
    let n_wp = world.waypoints_world.len();
    // D2: waypoint da GERAÇÃO (mesmo para todos os seres — comparável). Calculado
    // FORA do laço para poder ir ao log: sem ele no log, a geração morta de
    // 2026-08-16 exigiu uma sonda dedicada para descobrir que a largada era o
    // waypoint duplicado do fechamento (ver `frente_do_waypoint`).
    let wi_gen = {
        let h = (gen_abs as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(pop_seed)
            .wrapping_mul(0xFF51AFD7ED558CCD);
        ((h >> 17) as usize) % n_wp
    };
    let formation = if start_formation && !organism_taxi {
        Some(formation_slots(&world, n_seres).unwrap_or_else(|error| {
            panic!("invalid starting formation: {error}");
        }))
    } else {
        None
    };
    let canonical = if !organism_taxi && same_start && formation.is_none() && !largada_aleatoria
    {
        Some(canonical_start(&world).unwrap_or_else(|error| {
            panic!("invalid canonical start: {error}");
        }))
    } else {
        None
    };
    if let Some(slots) = formation.as_ref() {
        let progress: Vec<String> = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| format!("{i}:{:.2}m", slot.progress_m))
            .collect();
        println!(
            "  [formation] initial progress per being: {}",
            progress.join(" ")
        );
    }
    if largada_aleatoria {
        let wp = world.waypoints_world[wi_gen];
        println!(
            "  [largada] gen {gen_abs:4} nasce no wp {wi_gen}/{n_wp} \
                  (arco ≈ {:.0} m) em ({:.0},{:.0})",
            wi_gen as f64 * *lap_dist / n_wp as f64,
            wp.x,
            wp.y
        );
    }
    // School: each being starts on its own junction approach; the lesson geometry
    // is rotated with the same rule as the taxi spawn slots.
    *school_shared_pick = None;
    let mut school_starts = school_lesson.map(|lesson| if let Some(course) = &service_course {
        course.starts.clone()
    } else { match school_shared_start {
        Some(mode) => {
            let (starts, index, count) = universe::organism_school::lesson_shared_start_fold(
                &world,
                &organism_stations,
                lesson,
                &school_contract,
                n_seres,
                school_start_fold,
                mode.pick(gen_abs),
            )
            .expect("city lesson approach for the shared start");
            *school_shared_pick = Some((index, count));
            if let Some(g) = starts.first() {
                println!(
                    "  [school-start] gen {gen_abs:4} shared start {index}/{count} ({}) at ({:.0},{:.0}) target ({:.0},{:.0})",
                    mode.name(),
                    g.start[0],
                    g.start[1],
                    g.target[0],
                    g.target[1]
                );
            }
            starts
        }
        None if school_eval_starts > 1 && !school_service_legacy => universe::organism_school::lesson_start_pool(
            &world, &organism_stations, lesson, &school_contract,
            school_batch::required_start_pool(n_seres, school_eval_starts, school_start_pool),
            school_start_fold,
        ).expect("distinct school start pool"),
        None => universe::organism_school::lesson_starts_fold(
            &world,
            &organism_stations,
            lesson,
            &school_contract,
            school_batch::required_start_pool(n_seres, school_eval_starts, school_start_pool),
            school_start_fold,
        )
            .expect("city lesson approach capacity"),
    }});
    if let (Some(distance), Some(starts)) = (*research_start_distance, school_starts.as_mut()) {
        research_contract::prepare_starts(&world, starts, distance).unwrap_or_else(|e| {
            eprintln!("ERROR: {e}");
            crate::batch::exit(2)
        });
    }
    if !school_service_legacy
        && school_shared_start.is_none()
        && school_starts
            .as_ref()
            .is_some_and(|starts| school_eval_starts > starts.len())
    {
        eprintln!(
            "--school-eval-starts exceeds the distinct pool; reduce K to avoid duplicate exam weighting"
        );
        crate::batch::exit(2);
    }
    let research_context = if research_retention > 0 {
        let shape = serde_json::json!({"service":if school_service_legacy {1}else{2},
        "horizon":school_horizon_ticks,"controller":research_linear,"start_distance":research_start_distance.map(|d|d.get()),
        "city":organism_city.as_ref().map(|c|c.metadata()),"fold":school_start_fold.name(),
        "batch":if school_eval_starts>1 {(generation_idx*school_eval_starts)%school_starts.as_ref().unwrap().len()} else {gen_abs},
        "lesson":school_lesson.unwrap().name(), "service_course":if school_cross_city {
            serde_json::json!(service_course.as_ref().map(|course| &course.metadata))
        } else {
            serde_json::json!(research_service_course)
        }});
        // Stable FNV identity within this run; source/config SHA is recorded separately.
        let hash = shape
            .to_string()
            .bytes()
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        format!("school-context-v1-{hash:016x}")
    } else {
        String::new()
    };
    // Ghost bench (M1): one shared start pool; slot s uses start (s % K + gen*K) % pool.
    let ghost_world = ghost_bench.as_ref().map(|cfg| {
        let mut ghost = cfg.prepare(&world, &organism_stations).unwrap_or_else(|e| {
            eprintln!("--ghost-bench: {e}");
            crate::batch::exit(2);
        });
        if let Some(b) = bench.as_ref() {
            b.override_pool(&mut ghost, [world.start_pos.x, world.start_pos.z]);
        }
        let k = cfg.starts_per_generation;
        let batch: Vec<usize> = (0..k)
            .map(|r| cfg.start_index(r, generation_idx + bench_rotation_offset, ghost.pool.len()))
            .collect();
        println!(
            "  [ghost] gen {gen_abs:4} K={k} pool={} batch={batch:?} home=({:.1},{:.1}) [{}] stations={:?}",
            ghost.pool.len(),
            ghost.home[0],
            ghost.home[1],
            ghost.home_source,
            organism_stations.iter().map(|s| (s[0], s[1])).collect::<Vec<_>>()
        );
        let pool_json: Vec<_> = ghost
            .pool
            .iter()
            .map(|p| serde_json::json!({"x_m":p.position[0],"z_m":p.position[2],
                "forward":[p.forward[0],p.forward[2]],"depot_distance_m":p.depot_distance_m}))
            .collect();
        let manifest = serde_json::json!({
            "schema": "carro-vivo-ghost-bench-v1", "generation": gen_abs,
            "starts_per_generation": k, "pool_source": ghost.pool_source, "pool": pool_json,
            "slot_start_rule": "start_index = (slot % K + generation_idx * K) % pool_len",
            "batch_start_indices": batch,
            "home": {"x_m": ghost.home[0], "z_m": ghost.home[1], "source": ghost.home_source,
                "contact_radius_m": universe::gpu::taxi::HOME_CONTACT_RADIUS_M,
                "observed_by": "navigation v6 channel 190 only"},
            "station_rotation": cfg.station_rotation,
            "stations": organism_stations.iter().map(|s| [s[0], s[1]]).collect::<Vec<_>>(),
            "isolation": "taxi mode 1 (no passengers, no shared stock use); car-to-car contact pass skipped; retina-beings/social sensors/sensor noise rejected",
            "frozen_life": frozen_life,
            "navigation_observation": navigation_observation,
            "liquid_bypass_rows": liquid_bypass_rows, "parked_rows": parked_rows,
        });
        std::fs::create_dir_all(&out_dir).expect("create ghost bench output directory");
        std::fs::write(
            format!("{out_dir}/ghost_bench_gen{gen_abs:04}.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .expect("write ghost bench manifest");
        ghost
    });
    // carro-vivo bench: what every slot holds this generation (spawn, body, parked).
    StartOfGen { canonical, formation, ghost_world, n_wp, research_context, school_starts, wi_gen }
}

/// What `being_states` hands to the rest of the run.
pub(crate) struct StatesOfGen {
    pub(crate) bench_setup: Option<crate::bench_run::GenerationSetup>,
    pub(crate) city_spawns: Option<Vec<universe::organism_city::CitySpawn>>,
    pub(crate) spawn_rotation: usize,
    pub(crate) states: Vec<BeingState>,
}

/// Bench setup, city spawns and slot rotation, and the BeingState of every car (pose, life,
/// fuel, tyres, body) for this generation.
pub(crate) fn being_states(cli: &mut Cli, su_bench: &mut BenchPlan, su_world: &mut FirstWorld, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, generation_idx: usize) -> StatesOfGen {
    let Cli { evolving_body, fixed_spawn_slots, ref ghost_bench, largada_aleatoria, n_seres, n_ticks, organism_taxi, pop_seed, school_eval_starts, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let FirstWorld { ref mut organism_stations, ref mut world, .. } = *su_world;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { bench_rotation_offset, .. } = *su_ident;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StartOfGen { ref canonical, ref formation, ref ghost_world, n_wp, ref school_starts, wi_gen, .. } = *g_start;
    let bench_setup = match (bench.as_mut(), ghost_bench.as_ref(), ghost_world.as_ref()) {
        (Some(b), Some(cfg), Some(ghost)) => Some(b.setup_generation(
            generation_idx + bench_rotation_offset,
            gen_abs,
            cfg,
            ghost,
            &genomes,
            [world.start_pos.x, world.start_pos.z],
        )),
        _ => None,
    };
    let city_spawns = organism_taxi.then(|| {
        if let Some(spawns) = bench_setup.as_ref().and_then(|s| s.spawns.clone()) {
            spawns
        } else             if let (Some(cfg), Some(ghost)) = (ghost_bench.as_ref(), ghost_world.as_ref()) {
            (0..n_seres)
                .map(|slot| ghost.pool[cfg.start_index(slot, generation_idx + bench_rotation_offset, ghost.pool.len())])
                .collect::<Vec<_>>()
        } else if let Some(starts) = school_starts.as_ref() {
            (0..n_seres)
                .map(|slot| {
                    let start_index = if school_eval_starts > 1 {
                        school_batch::start_index(
                            slot,
                            school_eval_starts,
                            starts.len(),
                            generation_idx * school_eval_starts,
                        )
                    } else {
                        slot % starts.len()
                    };
                    let g = &starts[start_index];
                    universe::organism_city::CitySpawn {
                        position: [g.start[0], 0.5, g.start[1]],
                        forward: [g.forward[0], 0.0, g.forward[1]],
                        depot_distance_m: g.depot_distance_m,
                    }
                })
                .collect::<Vec<_>>()
        } else {
            universe::organism_city::spawn_slots(&world, &organism_stations, n_seres)
                .expect("city spawn capacity")
        }
    });
    // Rotate the being -> slot map each generation unless explicitly fixed, so no
    // lineage inherits the slot nearest the waiting passenger.
    let spawn_rotation = if ghost_bench.is_some() {
        // The ghost map above already assigns every slot; never rotate it again.
        0
    } else if school_eval_starts > 1 {
        // Batch start rotation is already encoded by start_index above. A second
        // slot rotation would break the contiguous genome×start assignment.
        0
    } else if organism_taxi && !fixed_spawn_slots {
        universe::organism_city::slot_rotation(gen_abs as u64, pop_seed, n_seres)
    } else {
        0
    };
    if let Some(spawns) = city_spawns.as_ref() {
        println!(
            "  [spawn] gen {gen_abs:4} rotation {spawn_rotation}: {}",
            (0..n_seres.min(4))
                .map(|i| {
                    let slot = &spawns[(i + spawn_rotation) % spawns.len()];
                    format!(
                        "{i}->({:.0},{:.0}) {:.0}m",
                        slot.position[0], slot.position[2], slot.depot_distance_m
                    )
                })
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let states: Vec<BeingState> = (0..n_seres)
        .map(|i| {
            // Onde cada ser nasce.
            //
            // Espalhar a população pelos waypoints parecia razoável — mais trechos vistos,
            // menos colisão na largada. Só que a fitness é distância percorrida, e trechos
            // de pista NÃO são igualmente difíceis: quem nasce numa reta longa acumula
            // muito, quem nasce antes de uma curva fechada trava.
            //
            // Consequência medida: o MESMO genoma, reavaliado na geração seguinte (o elite
            // passa sem mutação), rendia em média 72% do anterior — e quanto MAIOR o feito,
            // mais perdia (536 m → 287 m, 54%). Isso é regressão à média, a assinatura de
            // seleção sobre RUÍDO: o campeão não sabia dar volta, tinha nascido no lugar
            // certo. Como na geração seguinte ele nasce noutro ponto, não há nada a herdar,
            // e por isso o número de completadores nunca cresce.
            // D2: com --largada-aleatoria, o waypoint da GERAÇÃO vem de hash(gen,seed)
            // — todos os seres da gen largam do mesmo lugar (comparável), mas o lugar
            // muda a cada geração: decorar o traçado a partir da largada deixa de pagar.
            let (pos, fwd) = if let Some(spawns) = &city_spawns {
                let slot = &spawns[(i + spawn_rotation) % spawns.len()];
                (slot.position, slot.forward)
            } else if let Some(slots) = formation.as_ref() {
                let slot = slots[i];
                (
                    [slot.position.x, 0.0, slot.position.y],
                    [slot.forward.x, 0.0, slot.forward.y],
                )
            } else if let Some(slot) = canonical {
                (
                    [slot.position.x, 0.0, slot.position.y],
                    [slot.forward.x, 0.0, slot.forward.y],
                )
            } else {
                let wi = if largada_aleatoria {
                    wi_gen
                } else {
                    (i * n_wp / n_seres).min(n_wp - 1)
                };
                let wp = world.waypoints_world[wi];
                // The final waypoint repeats the first; skip coincident points so
                // a valid start never receives a zero-length heading.
                let fwd = frente_do_waypoint(&world.waypoints_world, wi);
                ([wp.x, 0.0, wp.y], fwd)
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
                fuel: body_evolution::tank_capacity(
                    &genomes[i],
                    evolving_body,
                    FUEL_TANK.load(Ordering::Relaxed),
                ),
                fuel_capacity: body_evolution::tank_capacity(
                    &genomes[i],
                    evolving_body,
                    FUEL_TANK.load(Ordering::Relaxed),
                ),
                ticks_alive: 0,
                // Earned-life runs start with a finite 30-second exploration budget.
                // New ordered progress must buy every additional second.
                life_left: if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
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
                re_falhas: 0,
                re_desde_saida: 999.0,
                dano: 0.0,
                // Ambient, not zero: `step_temp` clamps to `[ambient, 1.0]`, so a
                // tyre born at 0 would jump to ambient on its first tick and the
                // first tick of every generation would read as a transient that is
                // not there. Unused while `--tire-thermal` is off.
                tire_temp: universe::tire_thermal::DEFAULT_AMBIENT,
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

    StatesOfGen { bench_setup, city_spawns, spawn_rotation, states }
}

/// What `hostile_and_ecology` hands to the rest of the run.
pub(crate) struct EcologyOfGen {
    pub(crate) birth_positions: Vec<([f32; 3], [f32; 3], usize)>,
    pub(crate) ecology: Option<crate::ecology_runtime::EcologyRuntime>,
}

/// Per-generation hostile world (stations, predator, thermal spread, sensor cost), birth
/// positions and the ecology runtime.
pub(crate) fn hostile_and_ecology(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, g_track: &mut TrackOfGen, g_start: &mut StartOfGen, g_states: &mut StatesOfGen) -> EcologyOfGen {
    let Cli { ecology_founders, ecology_maturity, ecology_on, ecology_progress, largada_aleatoria, n_seres, organism_taxi, ref out_dir, pop_seed, ref resume_state, track_width, .. } = *cli;
    let FirstWorld { ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let TrackOfGen { gen_abs, seed_gen, .. } = *g_track;
    let StartOfGen { wi_gen, .. } = *g_start;
    let StatesOfGen { ref mut states, .. } = *g_states;
    // ── HOSTILE WORLD: per-generation setup (BODY PHASE, 2026-08-17) ───────
    //
    // Everything here is rebuilt every generation, for the same reason the
    // recurrent brain state is reset a few lines above: state that survives the
    // generation boundary makes the champion's re-evaluation non-deterministic. A
    // half-drained station field or a predator still standing where it caught
    // someone last generation is exactly that, and it is invisible in every
    // aggregate the report prints.
    //
    // Determinism: the station seed and the predator pose are functions of
    // `(gen_abs, pop_seed, seed_gen)` only, so every being of a generation meets
    // the SAME world, and two runs with the same seeds meet the same world too —
    // the comparability contract the shared start (D2) already relies on.
    {
        ctx.reset_hostile_telemetry();

        // D7 — stations.
        let m_postos = STATIONS_N.load(Ordering::Relaxed) as usize;
        ctx.station_cfg = universe::resources::StationConfig {
            capacity: STATION_CAPACITY.load(Ordering::Relaxed),
            recharge_per_tick: STATION_REGEN.load(Ordering::Relaxed),
            radius_m: STATION_RADIUS_M.load(Ordering::Relaxed),
            transfer_per_tick: STATION_TRANSFER.load(Ordering::Relaxed),
        };
        ctx.stations = if m_postos > 0 {
            let seed_postos = (gen_abs as u64)
                .wrapping_mul(0x9E3779B97F4A7C15)
                .wrapping_add(pop_seed)
                ^ seed_gen;
            universe::resources::place_stations(
                seed_postos,
                m_postos,
                &world.waypoints_world,
                &world.waypoint_arcs,
                track_width,
                ctx.station_cfg.capacity,
            )
        } else {
            Vec::new()
        };

        // PREDATOR — spawned on the track axis, `--predator-spawn` metres of ARC
        // behind where the generation starts.
        //
        // Behind, and on the axis, and not on a seed-derived circle around the
        // start: with `--random-start` the start moves every generation, and a
        // predator placed by a raw circle would sometimes land in front of the
        // pack. "In front" is not a harder dose, it is a different mechanism (a
        // head-on obstacle), and mixing the two makes the dose curve unreadable.
        let pred_frac = PREDATOR_SPEED_FRAC.load(Ordering::Relaxed);
        ctx.predator_params = universe::predator::PredatorParams {
            speed_cap: pred_frac * TYPICAL_SPEED_MS,
            catch_radius_m: PREDATOR_RADIUS_M.load(Ordering::Relaxed),
            ..Default::default()
        };
        ctx.predator_grace_ticks = PREDATOR_GRACE_TICKS.load(Ordering::Relaxed) as usize;
        ctx.predator = if pred_frac > 0.0 {
            let arcs = &world.waypoint_arcs;
            let lap = arcs.last().copied().unwrap_or(1.0).max(1e-3);
            let wi_start = if largada_aleatoria { wi_gen } else { 0 };
            let arc_start = arcs.get(wi_start).copied().unwrap_or(0.0);
            let back = PREDATOR_SPAWN_BACK_M.load(Ordering::Relaxed);
            let s = (arc_start - back).rem_euclid(lap);
            let (pos, tangent) =
                universe::resources::point_at_arc(&world.waypoints_world, arcs, s);
            Some(universe::predator::Predator {
                pos,
                vel: bevy::math::Vec2::ZERO,
                // Facing along the track, i.e. toward the start line it is behind.
                heading: tangent,
            })
        } else {
            None
        };

        // TYRE THERMAL — one parameter set per being, each DC-normalised on its own.
        //
        // Heterogenising a parameter WITHOUT re-normalising its DC gain is a mistake
        // already paid for here: a being whose optimum sits away from the band the
        // track visits is simply slower on average, so selection picks the PARAMETER
        // instead of the behaviour and the knob becomes a handicap wearing a
        // diversity costume. `heterogeneous_normalized` does both in one call.
        let thermal_gain = TIRE_THERMAL_GAIN.load(Ordering::Relaxed);
        ctx.thermal = if thermal_gain > 0.0 {
            let base = thermal_base_params(thermal_gain);
            let band = universe::tire_thermal::reference_band();
            (0..n_seres)
                .map(|i| {
                    universe::tire_thermal::ThermalParams::heterogeneous_normalized(
                        pop_seed,
                        i,
                        universe::tire_thermal::DEFAULT_OPTIMAL_SPREAD,
                        &base,
                        &band,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
    }

    let birth_positions: Vec<_> = states
        .iter()
        .map(|s| (s.phys.pos, s.phys.fwd, s.wp_near))
        .collect();
    let ecology = if ecology_on {
        let base_tank = if organism_taxi {
            5_000_000.0
        } else {
            FUEL_TANK.load(Ordering::Relaxed) as f64
        };
        for state in states.iter_mut().skip(ecology_founders.unwrap_or(n_seres)) {
            state.life_left = 0.0;
            state.fuel = 0.0;
        }
        let runtime = ecology_runtime::EcologyRuntime::new(
            universe::ecology::EcologyConfig {
                capacity: n_seres,
                maturity_ticks: ecology_maturity,
                reproduction_cooldown_ticks: ecology_maturity.max(64),
                reproduction_cost: 0.05 * base_tank,
                child_energy: 0.2 * base_tank,
                parent_energy_reserve: 0.1 * base_tank,
                minimum_progress: ecology_progress,
                seed: pop_seed ^ gen_abs as u64,
                max_events: n_seres * 4,
            },
            n_seres,
        )
        .expect("valid ecology configuration");
        let observer_factory = if resume_state.is_some() {
            ecology_runtime::GenotypeBirthObserver::resume
        } else {
            ecology_runtime::GenotypeBirthObserver::create
        };
        let observer = observer_factory(
            format!("{out_dir}/lineage_gen{gen_abs:04}.jsonl"),
            format!("{out_dir}/births_gen{gen_abs:04}"),
        )
        .expect("create lineage observer");
        Some(runtime.with_observer(Box::new(observer)))
    } else {
        None
    };

    EcologyOfGen { birth_positions, ecology }
}

