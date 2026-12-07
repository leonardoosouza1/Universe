//! One generation of the evolution loop (the former body of `for generation_idx in 0..n_gens`
//! in `run()`), moved verbatim (modsplit step 5); later steps split it into the phase modules.

#[allow(unused_imports)]
use crate::cli::Cli;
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

pub(crate) mod episode;
pub(crate) mod replay;
pub(crate) mod spawn;
pub(crate) mod track;
pub(crate) mod upload;
#[allow(unused_imports)]
pub(crate) use episode::*;
#[allow(unused_imports)]
pub(crate) use replay::*;
#[allow(unused_imports)]
pub(crate) use spawn::*;
#[allow(unused_imports)]
pub(crate) use track::*;
#[allow(unused_imports)]
pub(crate) use upload::*;

/// One generation: track rotation, replay, genomes to GPU, spawn, the tick loop, fitness,
/// reports, save, held-out and selection + mutation — in the original order.
pub(crate) fn run_generation(cli: &mut Cli, su_fly: &mut FlyPlan, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_gate: &mut TrackGate, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, generation_idx: usize) {
    let mut g_track = generation::track::begin(cli, su_bench, su_world, su_ctx, su_pop, su_loop, generation_idx);
    let g_replay = generation::replay::open_writers(cli, su_fly, su_bench, su_world, su_ctx, su_pop, &mut g_track, generation_idx);
    let mut g_engines = generation::upload::engines_and_costs(cli, su_ctx, su_rec, su_pop, &mut g_track);
    generation::upload::to_gpu(cli, su_fly, su_bench, su_ctx, su_pop, &mut g_track, &mut g_engines, generation_idx);
    let mut g_start = generation::spawn::start_states(cli, su_bench, su_school, su_world, su_ident, &mut g_track, generation_idx);
    let mut g_states = generation::spawn::being_states(cli, su_bench, su_world, su_pop, su_ident, &mut g_track, &mut g_start, generation_idx);
    let mut g_eco = generation::spawn::hostile_and_ecology(cli, su_world, su_ctx, &mut g_track, &mut g_start, &mut g_states);
    let mut g_acc = generation::episode::accumulators(cli, su_world, &mut g_track, &mut g_states, generation_idx);
    let g_taxi = generation::episode::taxi_setup(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_loop, &mut g_track, &mut g_start, &mut g_states, generation_idx);
    let g_warm = generation::episode::warm_up(cli, su_ctx, su_pop, su_ident, su_loop, &mut g_track, &mut g_states, &mut g_eco, &mut g_acc, generation_idx);
    // ── modsplit: the not-yet-extracted rest of run_generation reads plain locals ──
    let Cli { auditar_visao, bench_checkpoint, centro_simetrico, ref mut cost_gate_open, cost_gate_progress, curriculo_veloc_min, driving_diagnostics_on, evolve_learning, evolving_body, ref mut fantasma_on, held_out_cada, impact_cost, lifetime_flags, ref modo_fitness, n_gens, n_seres, n_ticks, organism_taxi, ref out_dir, pista_held_out, ref pistas, plasticity_freeze_after, pop_seed, regioes_on, ref research_body, research_linear, research_mutation, research_retention, ref mut research_start_distance, ruido_drop, ruido_sigma, same_start, school_bench, school_cross_city, school_curriculum, school_eval_starts, ref mut school_lesson, school_select, school_service_legacy, ref mut school_shared_pick, school_shared_start, school_start_fold, snapshot_every, taxi_reference_witness, track_width, tracks_per_gen, trocar_ao_completar, wall_cost, .. } = *cli;
    let FlyPlan { .. } = *su_fly;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { genome_count, school_horizon_ticks, .. } = *su_school;
    let TrackGate { research_head_only, .. } = *su_gate;
    let FirstWorld { ref mut idx_curriculo, ref mut lap_dist, ref service_course, ref mut world, ref mut world_seed_atual, .. } = *su_world;
    let GpuSetup { ref mut ctx, ref painel, .. } = *su_ctx;
    let LadderAndRecorders { ref mut elite_fitness_anterior, ref mut elite_fitness_anterior_pista, ref mut elite_reprod, ref mut escada_ctl, ref mut fantasma_atual, ref mut hist_med_escada, .. } = *su_rec;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref bench_fingerprint, ref checkpoint_config, ref evo_params, .. } = *su_ident;
    let LoopState { ref mut adaptive, held_out_rules, ref mut hist_lap, ref mut hist_max, ref mut hist_med, ref mut hist_results, kan_knots_global, ref mut multitrack_worlds, ref mut research_distance_index, ref mut school_coverage, ref mut school_last_p_hat, ref mut school_lesson_index, ref mut skill_archive, .. } = *su_loop;
    let generation::track::TrackOfGen { gen_abs, rotation_idx, seed_gen, .. } = g_track;
    let generation::replay::ReplayOfGen { n_grav, replay_life_capacity, replay_path, mut replay_writer, t_gen, .. } = g_replay;
    let generation::upload::EnginesOfGen { mut engines, .. } = g_engines;
    let generation::spawn::StartOfGen { research_context, school_starts, .. } = g_start;
    let generation::spawn::StatesOfGen { spawn_rotation, mut states, .. } = g_states;
    let generation::spawn::EcologyOfGen { birth_positions, mut ecology, .. } = g_eco;
    let generation::episode::Accumulators { mut checkpoint, mut cruzamentos, mut dist_acum, mut lap_tracker, mut life_progress_max, mut piece_stats, portais, mut pos_prev, mut prog_acum, mut prog_prev, mut voltas_reais, .. } = g_acc;
    let generation::episode::TaxiSetup { mut school_aggregates, .. } = g_taxi;
    let generation::episode::WarmUp { first_tick, .. } = g_warm;
    // ── N ticks de simulação ───────────────────────────────────────────────
    let dt = 1.0_f32 / 64.0;
    let mut executed_ticks = first_tick;
    // gputick S4: the post-tick chain (progress, hole contact, sectors, laps, refuel,
    // life gain) runs on the GPU when nothing host-only takes part in it.
    let gpu_chain_ok = !organism_taxi && !*fantasma_on && !hippocampus_on();
    if gpu_chain_ok {
        ctx.set_chain_track(&world, &portais);
    }
    let mut episode_end_reason = "horizon";
    batch::set_tick_loop(true);
    for tick_i in first_tick..n_ticks {
        ctx.force_organism_sample =
            tick_i + 1 == n_ticks || (snapshot_every > 0 && (tick_i + 1) % snapshot_every == 0);
        if plasticity_freeze_after == Some(tick_i) {
            // From this dispatch on the residual P is applied but never updated;
            // `upload_lifetime` at the next generation restores the learning flags.
            ctx.brain.set_lifetime_flags(lifetime_flags | 8);
            println!(
                "  [plasticity] gen {gen_abs} frozen at tick {tick_i}: flags {}",
                ctx.brain.lifetime_flags()
            );
        }
        if gpu_chain_ok {
            // Sector-pays refuel is unreachable in this tree (`setor_paga` is only ever
            // assigned false) and the GPU chain does not implement it (S4b).
            assert!(
                !SETOR_PAGA.load(Ordering::Relaxed),
                "sector-pays refuel is not supported by the GPU chain"
            );
            let life_capacity = if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
                life_cap().max(1) as f64
            } else {
                n_ticks.max(1) as f64
            };
            ctx.chain_request = Some(context::ChainRequest {
                prog_prev: prog_prev[..n_seres].to_vec(),
                prog_acum: prog_acum[..n_seres].to_vec(),
                best: life_progress_max[..n_seres].to_vec(),
                checkpoint: checkpoint[..n_seres].to_vec(),
                voltas: voltas_reais[..n_seres].to_vec(),
                lap_dist: *lap_dist as f32,
                portal_mode: PORTAL_CURVA.load(Ordering::Relaxed),
                life_cap: life_cap() as f64,
                hole_drain: life_capacity.max(1.0) * survival::HOLE_DAMAGE_FRACTION,
                ganho: LIFE_EARN.load(Ordering::Relaxed) as f64,
                pos_prev: pos_prev[..n_seres].iter().map(|p| [p[0], p[2]]).collect(),
                dist_acum: dist_acum[..n_seres].to_vec(),
                centro_simetrico,
                half_track: (track_width * 0.5).max(1.0),
                tick_token: tick_i as u64,
            });
        }
        let ok = ctx.tick(&mut states, n_seres, dt, tick_i + 1, &kan_knots_global);
        ctx.chain_request = None;
        let chain = ctx.chain_out.take();
        if let Some(c) = chain.as_ref() {
            assert_eq!(c.tick_token, tick_i as u64, "GPU chain result of another tick");
        }
        if !ok {
            eprintln!(
                "[gen {:4}] ERROR at tick {}; invalidating the run.",
                gen_abs, tick_i
            );
            crate::batch::exit(1);
        }
        // Odômetro: distância euclidiana entre pos[t-1] e pos[t].
        // Com dt=1/64s e v≤60m/s, passo ≤0.94m → erro ≈ arclength < 0.1%.
        // Quadro de replay do líder, a 16 Hz.
        if (tick_i + 1) % 4 == 0 {
            if let Some(ref mut rw) = replay_writer {
                for lider in 0..n_grav {
                    let ph = &states[lider].phys;
                    let vel = (ph.vel[0].powi(2) + ph.vel[2].powi(2)).sqrt();
                    let raw = ctx
                        .replay_raw_motor
                        .get(lider)
                        .copied()
                        .unwrap_or([f32::NAN; 3]);
                    if raw.iter().any(|v| !v.is_finite()) {
                        eprintln!(
                            "ERROR --replay: missing/nonfinite raw motor command for being {lider} at tick {}",
                            tick_i + 1
                        );
                        crate::batch::exit(1);
                    }
                    let fuel_norm = if FUEL_ON.load(Ordering::Relaxed) {
                        let tank = (states[lider].fuel_capacity as f32).max(0.01);
                        ((states[lider].fuel as f32 / tank).clamp(0.0, 1.0) * 127.0) as u8
                    } else {
                        0
                    };
                    let rf = universe::replay::ReplayFrame {
                        pos: ph.pos,
                        fwd: [ph.fwd[0], ph.fwd[2]],
                        speed: vel,
                        yaw_rate: ph.av_y,
                        arc_prog: dist_acum[lider] as f32,
                        laps: voltas_reais[lider].min(u16::MAX as u32) as u16,
                        gear: ph.current_gear as u8,
                        // Vida restante no lugar do HP: é o recurso que este caminho
                        // realmente consome, e é o que explica o ser parar.
                        hp_norm: ((states[lider].life_left.max(0.0) as f32
                            / replay_life_capacity as f32)
                            .min(1.0)
                            * 127.0) as u8,
                        fuel_norm,
                        tick: (tick_i + 1) as u32,
                        // COMANDOS: sem eles não dá para separar "o cérebro não manda
                        // virar" de "o carro não consegue virar" — e é exatamente essa a
                        // pergunta agora que sabemos que todos param na primeira curva.
                        // `intent_*` é a decisão neural crua; `final_*` é o que a física
                        // recebeu depois do KAN, da modulação lenta e do trecho de ré.
                        final_thr: ph.throttle,
                        final_str: ph.steer,
                        final_brk: ph.brake_cmd,
                        // Distâncias às paredes: agora gravadas de verdade (Conserto 4, 2026-08-12).
                        // Antes chegavam zeradas via ..Default::default(). Com estes valores é
                        // possível saber exatamente o que o cérebro via ao parar na curva.
                        dist_wall_l: states[lider].dist_wall_l,
                        dist_wall_r: states[lider].dist_wall_r,
                        dist_wall_f: states[lider].dist_wall_f,
                        intent_thr: raw[0],
                        intent_str: raw[1],
                        intent_brk: raw[2],
                        ..Default::default()
                    };
                    if let Err(error) = rw.write_frame(lider as u8, &rf) {
                        eprintln!("ERROR --replay {}: {error}", replay_path.display());
                        crate::batch::exit(1);
                    }
                }
            }
        }

        for i in 0..n_seres {
            // Organism state and odometry are advanced exclusively by resident
            // kernels. Legacy lap rewards/host body feedback do not apply to a city.
            if organism_taxi {
                if let Some(body) = ctx.organism_samples.get(i) {
                    dist_acum[i] = body.values[98] as f64;
                }
                pos_prev[i] = states[i].phys.pos;
                continue;
            }
            let p1 = pos_of(&states[i].phys);
            let dx = (p1[0] - pos_prev[i][0]) as f64;
            let dz = (p1[2] - pos_prev[i][2]) as f64;
            if states[i].life_left > 0.0 {
                // gputick S5: the odometer ran on the GPU (`race_post`, f64).
                let s5c = chain.as_ref().filter(|c| c.s5);
                let passo = if let Some(c) = s5c {
                    if sense_compare() || shadow_host_check() {
                        let hp = (dx * dx + dz * dz).sqrt();
                        if shadow_host_check() {
                            // gputick S5c (review M3): odometer bits in the shadow check.
                            context::shadow_eq(tick_i, i, "odometer_step", c.passo[i].to_bits(), hp.to_bits());
                            context::shadow_eq(tick_i, i, "odometer_total", c.dist_acum[i].to_bits(), (dist_acum[i] + hp).to_bits());
                        }
                        ctx.sense_compare_add64("odometer", c.passo[i], hp, i);
                        ctx.sense_compare_add64("odometer.dist_acum", c.dist_acum[i], dist_acum[i] + hp, i);
                    }
                    dist_acum[i] = c.dist_acum[i];
                    c.passo[i]
                } else {
                    let passo = (dx * dx + dz * dz).sqrt();
                    dist_acum[i] += passo;
                    passo
                };
                // C0: one tick charged to the sector this being is in. Inside the
                // `life_left > 0` guard on purpose — a corpse is pinned to
                // `throttle=0, brake=1` and its ticks are not lap time. It follows
                // the odometer step so `dist_acum` is the SAME reading `on_lap` below
                // gets at a crossing; that pair (tick, odometer) is where the partial
                // lap `LapTracker::finish` writes ends, and a corpse never files one
                // past its own last tick.
                lap_tracker.on_tick(
                    i,
                    tick_i as u32,
                    dist_acum[i] as f32,
                    ctx.lap_grass[i],
                    ctx.lap_damage[i],
                    ctx.lap_dry[i],
                );

                // Avanço na pista desde o tick anterior, com o salto da linha de
                // chegada tratado nos dois sentidos. O clamp a 10% da volta descarta
                // teleporte numérico sem descartar avanço legítimo.
                // gputick S4: with `chain` the progress ran on the GPU (`race_post`).
                let gpu = chain.as_ref().map(|c| (c, c.body[i]));
                if let Some((_, b)) = gpu {
                    if b.flags & universe::gpu::race_action::BODY_CHAIN == 0 {
                        eprintln!("[race-chain] being {i} alive on the host but not on the GPU");
                        crate::batch::exit(1);
                    }
                }
                if let Some((c, _)) = gpu {
                    if shadow_host_check() {
                        let life_capacity = if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
                            life_cap().max(1) as f64
                        } else {
                            n_ticks.max(1) as f64
                        };
                        shadow_chain(
                            &ctx,
                            &world,
                            &portais,
                            c,
                            i,
                            tick_i,
                            *lap_dist as f32,
                            prog_prev[i],
                            prog_acum[i],
                            life_progress_max[i],
                            checkpoint[i],
                            voltas_reais[i],
                            &states[i],
                            life_capacity,
                        );
                    }
                }
                let ld = *lap_dist as f32;
                let (cur, avanco) = if let Some((c, b)) = gpu {
                    prog_acum[i] = c.prog_acum[i];
                    (b.cur, b.avanco as f64)
                } else {
                    let cur = world.get_track_progress(p1[0], p1[2]);
                    let mut d = cur - prog_prev[i];
                    if d < -ld * 0.5 {
                        d += ld;
                    } else if d > ld * 0.5 {
                        d -= ld;
                    }
                    let avanco = d.clamp(-ld * 0.1, ld * 0.1) as f64;
                    prog_acum[i] += avanco;
                    (cur, avanco)
                };
                states[i].learning_reward = (avanco * 64.0 / 30.0).clamp(-1.0, 1.0) as f32;
                prog_prev[i] = cur;
                if let Some(ps) = piece_stats.as_mut() {
                    ps.on_tick(i, [p1[0], p1[2]], passo, tick_i as u32);
                }

                // DOPAMINA — canais 126 (joy_tick) e 127 (joy_streak).
                //
                // Replicando motor.rs:1666-1677: joy_tick = progress_speed *
                // surface_factor, joy_streak acumula em 5 s de flow e decai 2× rápido.
                // progress_speed = speed alinhada / 30 m/s; surface_factor depende do
                // voxel (estrada=1, grama=0.2, parede=-0.5). O ser deve SENTIR quando
                // está indo bem para que o cérebro lento (System 2) possa modular.
                {
                    // #292 review H3: one function for the training pass and the
                    // `--tracks-per-gen` / own-tank held-out evaluator.
                    // gputick S5: joy ran on the GPU (after the GPU yaw).
                    let (vox, spd) = if let Some(c) = s5c {
                        let b = c.body[i];
                        if sense_compare() || shadow_host_check() {
                            let mut probe = states[i].clone();
                            joy_update(&ctx, &mut probe);
                            ctx.sense_compare_add("joy_tick", b.joy_tick, probe.joy_tick);
                            // A hole hit zeroes the streak after `joy_update` (GPU does both).
                            let host_streak = if b.flags & universe::gpu::race_action::BODY_HOLE != 0 {
                                0.0
                            } else {
                                probe.joy_streak
                            };
                            ctx.sense_compare_add("joy_streak", b.joy_streak, host_streak);
                            if shadow_host_check() {
                                context::shadow_eq(tick_i, i, "joy_tick", u64::from(b.joy_tick.to_bits()), u64::from(probe.joy_tick.to_bits()));
                                context::shadow_eq(tick_i, i, "joy_streak", u64::from(b.joy_streak.to_bits()), u64::from(host_streak.to_bits()));
                            }
                        }
                        states[i].joy_tick = b.joy_tick;
                        states[i].joy_streak = b.joy_streak;
                        (0u32, 0.0f32)
                    } else {
                        joy_update(&ctx, &mut states[i])
                    };
                    let life_capacity = if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
                        life_cap().max(1) as f64
                    } else {
                        n_ticks.max(1) as f64
                    };
                    let state = &mut states[i];
                    // gputick S4: with `chain` the contact itself ran on the GPU; life and
                    // cooldown are committed at the end of this being's chain.
                    let hole_hit = if let Some((_, b)) = gpu {
                        b.flags & universe::gpu::race_action::BODY_HOLE != 0
                    } else {
                        !organism_taxi
                            && survival::apply_hole_contact(
                                &mut state.life_left,
                                &mut state.hole_cooldown_ticks,
                                vox == 3,
                                life_capacity,
                            )
                    };
                    if hole_hit {
                        state.hole_hits = state.hole_hits.saturating_add(1);
                        state.joy_streak = 0.0;
                    }
                    // C1 — hippocampus: one tick of evidence about the sector being
                    // traversed. Written HERE and not at the crossing because this is
                    // where `vox` and `spd` already exist; a second copy of the
                    // voxel lookup would be a second thing to keep in sync
                    // (`docs/STYLE.md` §4), and there is no extra cost.
                    //
                    // All three inputs are REAL, none is a placeholder: `spd` is the
                    // speed this tick, `vox == 0` is grass (VoxelType order in
                    // `world.rs`, the same table `surface_factor` reads above), and
                    // `states[i].dano` is D4's hidden damage, already normalised to
                    // [0, 1] — `SectorMemory::accumulate` stores the DIFFERENCE
                    // across the sector, so the slot says "this corner hurt" instead
                    // of "I am an old car". With `--damage 0` (the default) the component is
                    // a constant 0, which is the truth for that run, not an invention.
                    // gputick S5c (review L1): the fused path has no host speed/voxel here;
                    // it only runs with the hippocampus off, so nothing is accumulated.
                    if let Some(m) = ctx.hip_mem.get_mut(i).filter(|_| s5c.is_none()) {
                        m.accumulate(spd, vox == 0, states[i].dano);
                    }
                }

                // CENTRALIZAÇÃO: distância ao eixo pelo waypoint mais próximo,
                // com busca LOCAL (±4) a partir do índice cacheado — o progresso é
                // monotônico, então o waypoint mais próximo também avança.
                // gputick S5: centering ran on the GPU; host formula only to compare.
                let center_before = states[i].center_prog;
                let wp_before = states[i].wp_near;
                if s5c.is_none() || sense_compare() || shadow_host_check() {
                let wps = &world.waypoints_world;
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
                // Proximidade em [0,1]: 1 no eixo, 0 na meia-largura ou além.
                let half = (track_width * 0.5).max(1.0);
                let prox = (1.0 - dist_eixo / half).clamp(0.0, 1.0) as f64;
                // CATRACA vs SIMÉTRICO.
                //
                // A forma original só somava avanço positivo. Recuar não custava nada,
                // então oscilar no lugar rendia fitness: cada meio-ciclo para frente
                // somava `avanco*prox` (e `prox≈1` em cima do eixo), cada meio-ciclo
                // para trás era de graça. "Parar no centro tremendo" vira política
                // vencedora sem sair do lugar — mesma família do hodômetro que contava
                // rodar em círculo como volta.
                //
                // Simétrico cobra a volta: o saldo passa a ser deslocamento líquido
                // ponderado. `--centro-simetrico` liga; sem a flag fica a catraca, para
                // que a comparação seja pareada contra o comportamento medido até aqui.
                if centro_simetrico {
                    states[i].center_prog += avanco * prox;
                } else if avanco > 0.0 {
                    states[i].center_prog += avanco * prox;
                }
                }
                if let Some(c) = s5c {
                    let b = c.body[i];
                    if shadow_host_check() {
                        context::shadow_eq(tick_i, i, "center_prog", c.center_prog[i].to_bits(), states[i].center_prog.to_bits());
                        context::shadow_eq(tick_i, i, "wp_near", u64::from(b.wp_near), states[i].wp_near as u64);
                    }
                    if sense_compare() {
                        ctx.sense_compare_add64("centering", c.center_prog[i], states[i].center_prog, i);
                        ctx.sense_compare_add("centering_wp", b.wp_near as f32, states[i].wp_near as f32);
                    }
                    let _ = (center_before, wp_before);
                    states[i].wp_near = b.wp_near as usize;
                    states[i].center_prog = c.center_prog[i];
                }

                if let Some((c, b)) = gpu {
                    // gputick S4: sector, checkpoint ratchet, laps, refuel and life gain
                    // ran on the GPU; the host keeps the ledgers and the ghost record.
                    use universe::gpu::race_action::{BODY_LAP, BODY_SECTOR};
                    if b.flags & BODY_SECTOR != 0 {
                        checkpoint[i] = b.checkpoint;
                        cruzamentos[i].push((checkpoint[i] % N_CHECKPOINTS.max(1), tick_i as u32));
                        lap_tracker.on_sector(i, b.setor, tick_i as u32);
                        if b.flags & BODY_LAP != 0 {
                            voltas_reais[i] = b.voltas;
                            if let Some(ps) = piece_stats.as_mut() {
                                ps.on_lap(i, tick_i as u32, voltas_reais[i]);
                            }
                            lap_tracker.on_lap(i, tick_i as u32, dist_acum[i] as f32);
                        }
                    }
                    debug_assert_eq!(checkpoint[i], b.checkpoint);
                    debug_assert_eq!(voltas_reais[i], b.voltas);
                    life_progress_max[i] = c.best[i];
                    states[i].life_left = c.life[i];
                    states[i].fuel = c.fuel[i];
                    states[i].hole_cooldown_ticks = b.hole_cooldown;
                    pos_prev[i] = p1;
                    continue;
                }
                // Setor atual no circuito, 0..N_CHECKPOINTS-1.
                // Índice do portal atual: quantos portais já ficaram para trás.
                let n_port = portais.len() as u32;
                let setor = if PORTAL_CURVA.load(Ordering::Relaxed) {
                    portais
                        .iter()
                        .filter(|&&p| cur >= p)
                        .count()
                        .saturating_sub(1) as u32
                } else {
                    sector_of(cur, ld)
                };
                let total = if PORTAL_CURVA.load(Ordering::Relaxed) {
                    n_port
                } else {
                    N_CHECKPOINTS
                };
                // C1 — hippocampus READ index: the GEOMETRIC sector, updated every
                // tick. Not `checkpoint[i]`: the ratchet only advances on the next
                // sector in sequence, so a being that went backwards or skipped one
                // would be handed the memory of a sector it is not in. The write side
                // does follow the ratchet — see `SectorMemory::read_sector`.
                if let Some(m) = ctx.hip_mem.get_mut(i) {
                    m.set_read_sector(setor);
                }
                let esperado = checkpoint[i] % total.max(1);
                if setor == esperado {
                    checkpoint[i] += 1;
                    // D6: registra o cruzamento p/ virar fantasma da próxima gen; e
                    // se há fantasma ativo, paga o bônus de estar à frente (moeda
                    // cruzada: VIDA; assimétrico — atrás não perde, ver fantasma.rs).
                    cruzamentos[i].push((checkpoint[i] % N_CHECKPOINTS.max(1), tick_i as u32));
                    // C0: same event. `setor` is the sector the being actually
                    // entered, not the `checkpoint + 1` index the ghost stores.
                    lap_tracker.on_sector(i, setor, tick_i as u32);
                    // C1 — hippocampus WRITE: close the sector just traversed, open
                    // the one just entered. `cross` writes the sector the being is
                    // LEAVING, never `setor`, because the accumulated evidence
                    // describes the stretch already driven and `read` expects
                    // `mem[s]` to mean "what happened while I was in s".
                    //
                    // DISCREPANCY WITH THE PRD, recorded not resolved:
                    // docs/PRD-CEREBRO-NEUROMOD.md §C1 describes this site as
                    // "`cruzamentos[i]` receives `(setor, tick)`". It does not — the
                    // line above pushes `checkpoint[i] % 24` AFTER the increment,
                    // which is `(setor + 1) % 24`, the NEXT expected sector. That is
                    // the ghost's own convention (`fantasma.rs:94-99`) and is left
                    // alone; the hippocampus takes `setor` directly and does not read
                    // `cruzamentos`, so the two are independent.
                    //
                    // α comes from the genome (`sigmoid(genes[27])`, 0.5 at birth),
                    // per being — with the organ off the bank is empty and this is a
                    // `None` match that costs one bounds check.
                    if hippocampus_on() {
                        let alpha = ctx
                            .hip_genes
                            .get(
                                i * universe::gpu::hippocampus::N_HIP_GENES
                                    ..(i + 1) * universe::gpu::hippocampus::N_HIP_GENES,
                            )
                            .map(universe::gpu::hippocampus::write_rate)
                            .unwrap_or(0.5);
                        if let Some(m) = ctx.hip_mem.get_mut(i) {
                            m.cross(setor, alpha);
                        }
                    }
                    if !organism_taxi && *fantasma_on {
                        let v = fantasma_atual
                            .vantagem(checkpoint[i] % N_CHECKPOINTS.max(1), tick_i as u32);
                        states[i].life_left = (states[i].life_left
                            + fantasma_atual.bonus_vida(v) as f64)
                            .min(life_cap() as f64);
                    }
                    // REABASTECE A CADA SETOR, não só ao fechar volta.
                    //
                    // Reabastecer por volta é recompensa esparsa com ZERO acertos: só
                    // premia quem já sabe dar volta, e ninguém sabe. Medido: tanques
                    // de 0,15 a 2,0 deram resultado idêntico (246 m, 2/24 setores),
                    // porque o combustível matava DEPOIS que o ser já tinha parado —
                    // e matar quem já parou não é pressão seletiva.
                    //
                    // Na `f1-world` isso funcionava porque os seres já navegavam desde
                    // a geração 0 (26 axiomas de direção, removidos no commit 59d0594);
                    // lá o combustível cobrava VELOCIDADE, nunca ensinou a dirigir.
                    //
                    // Um setor a cada ~122 m está sempre ao alcance de quem avança:
                    // a pista passa a PAGAR o avanço, que é o que dá gradiente onde
                    // antes havia só um degrau inalcançável.
                    if !organism_taxi
                        && FUEL_ON.load(Ordering::Relaxed)
                        && SETOR_PAGA.load(Ordering::Relaxed)
                    {
                        states[i].fuel = states[i].fuel_capacity;
                    }
                    if checkpoint[i] % total.max(1) == 0 {
                        voltas_reais[i] += 1;
                        if let Some(ps) = piece_stats.as_mut() {
                            // K1 (#292): the game's own lap count, per car
                            ps.on_lap(i, tick_i as u32, voltas_reais[i]);
                        }
                        // C0: a lap closes where `voltas_reais` says it closes —
                        // one definition of a lap in this binary, not two.
                        lap_tracker.on_lap(i, tick_i as u32, dist_acum[i] as f32);
                        // FECHAR VOLTA REABASTECE — o incentivo que faltava.
                        // Na f1-world era a cada 3 voltas; aqui a cada volta, porque
                        // partindo de ZERO voltas exigir três seria um degrau que a
                        // evolução nunca sobe. O intervalo é `--refuel-laps`.
                        if !organism_taxi
                            && voltas_reais[i] % REFUEL_LAPS.load(Ordering::Relaxed) == 0
                        {
                            states[i].fuel = states[i].fuel_capacity;
                        }
                    }
                }
                let ganho = LIFE_EARN.load(Ordering::Relaxed);
                if !organism_taxi && ganho > 0.0 {
                    let earned = survival::life_gain_from_new_progress(
                        prog_acum[i],
                        &mut life_progress_max[i],
                        ganho as f64,
                    );
                    // The cap prevents one fast straight from buying unlimited future.
                    states[i].life_left = (states[i].life_left + earned).min(life_cap() as f64);
                }
            } else if let Some(ps) = piece_stats.as_mut() {
                // life ran out (this tick or earlier): counted once, where it was
                ps.mark_dead(i);
            }
            pos_prev[i] = p1;
        }

        if let Some(ecology) = ecology.as_mut() {
            let birth_life = if LIFE_EARN.load(Ordering::Relaxed) > 0.0 {
                LIFE_START as f64
            } else {
                n_ticks.max(1) as f64
            };
            let mutation_flags = (if evolve_learning { 1 } else { 0 }) | (lifetime_flags & 6);
            let births = if organism_taxi {
                if (tick_i + 1) % 64 == 0 {
                    let poses: Vec<_> = states
                        .iter()
                        .map(|s| (s.phys.pos, s.phys.fwd, s.wp_near))
                        .collect();
                    let task_progress: Vec<_> = ctx
                        .organism_samples
                        .iter()
                        .map(|s| s.values[68] as f64)
                        .collect();
                    ecology
                        .step_organism(
                            &mut *ctx,
                            &mut states,
                            &mut *genomes,
                            &mut engines,
                            &task_progress,
                            &evo_params,
                            evolving_body,
                            mutation_flags,
                            (tick_i + 1) as u64,
                            |_slot, parent, genome| {
                                let (pos, fwd, wp_near) = poses[parent];
                                ecology_runtime::SpawnState {
                                    physics: body_evolution::at_birth(
                                        genome,
                                        evolving_body,
                                        pos,
                                        fwd,
                                    ),
                                    fuel_capacity: 5_000_000.0,
                                    life_ticks: 1.0,
                                    wp_near,
                                }
                            },
                        )
                        .unwrap_or_else(|e| panic!("organism ecological birth: {e:?}"))
                } else {
                    Vec::new()
                }
            } else {
                ecology
                    .step(
                        &mut *ctx,
                        &mut states,
                        &mut *genomes,
                        &mut engines,
                        &prog_acum,
                        &evo_params,
                        evolving_body,
                        mutation_flags,
                        |slot, genome| {
                            let (pos, fwd, wp_near) = birth_positions[slot];
                            ecology_runtime::SpawnState {
                                physics: body_evolution::at_birth(
                                    genome,
                                    evolving_body,
                                    pos,
                                    fwd,
                                ),
                                fuel_capacity: body_evolution::tank_capacity(
                                    genome,
                                    evolving_body,
                                    FUEL_TANK.load(Ordering::Relaxed),
                                ),
                                life_ticks: birth_life,
                                wp_near,
                            }
                        },
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("ERROR ecological birth: {e:?}");
                        crate::batch::exit(1)
                    })
            };
            for birth in births {
                let slot = birth.slot;
                dist_acum[slot] = 0.0;
                prog_acum[slot] = 0.0;
                life_progress_max[slot] = 0.0;
                checkpoint[slot] = 0;
                cruzamentos[slot].clear();
                voltas_reais[slot] = 0;
                prog_prev[slot] = world
                    .get_track_progress(states[slot].phys.pos[0], states[slot].phys.pos[2]);
                pos_prev[slot] = states[slot].phys.pos;
                lap_tracker.reset_slot(slot, tick_i as u32 + 1);
                if let Some(ps) = piece_stats.as_mut() {
                    ps.reset_car(slot, [states[slot].phys.pos[0], states[slot].phys.pos[2]]);
                }
                if let Some(diagnostics) = ctx.driving_diagnostics.as_mut() {
                    diagnostics
                        .on_birth(
                            slot,
                            birth.child_lineage_id,
                            &genomes[slot],
                            states[slot].phys.pos,
                        )
                        .expect("record newborn observation provenance");
                }
                println!(
                    "  [birth] tick={} slot={} parent={} lineage={} fuel={:.6}",
                    tick_i + 1,
                    slot,
                    birth.parent_slot,
                    birth.child_lineage_id,
                    states[slot].fuel
                );
            }
        }

        // ── Painel: snapshot de tick (E5, a cada 64 ticks) ────────────────────
        // Fica DEPOIS do laço por-ser de cima de propósito: states[i].life_left/fuel
        // já refletem este tick (vida ganha, combustível reabastecido no setor, etc.).
        if let Some(p) = &painel {
            if tick_i % 64 == 0 {
                let snaps: Vec<painel::BeingSnapshot> = (0..n_seres)
                    .map(|i| {
                        let ph = &states[i].phys;
                        let vel = (ph.vel[0].powi(2) + ph.vel[2].powi(2)).sqrt();
                        painel::BeingSnapshot {
                            id: i,
                            x: ph.pos[0],
                            z: ph.pos[2],
                            vel,
                            life: (states[i].life_left.max(0.0) as f32 / life_cap() as f32)
                                .min(1.0),
                            vivo: states[i].life_left > 0.0,
                        }
                    })
                    .collect();
                let fuel_mediana = {
                    let mut fv: Vec<f64> = states
                        .iter()
                        .take(n_seres)
                        .map(|s| s.fuel.max(0.0))
                        .collect();
                    fv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    fv[fv.len() / 2] as f32
                };
                p.update_tick(tick_i as u64, snaps, fuel_mediana);
            }
        }
        if organism_taxi && snapshot_every > 0 && (tick_i + 1) % snapshot_every == 0 {
            let path = std::path::PathBuf::from(format!(
                "{out_dir}/state-gen{gen_abs:04}-tick{:08}",
                tick_i + 1
            ));
            let aux = serde_json::json!({"dist_acum":dist_acum,"prog_acum":prog_acum,"prog_prev":prog_prev,
                "pos_prev":pos_prev,"checkpoint":checkpoint,"voltas_reais":voltas_reais,"life_progress_max":life_progress_max,
                "cruzamentos":cruzamentos,"lap_tracker":lap_tracker,"ecology":ecology.as_ref().map(|e| e.checkpoint())});
            organism_checkpoint::save(
                &ctx,
                &states,
                &genomes,
                &path,
                tick_i + 1,
                gen_abs,
                checkpoint_config.clone(),
                aux,
            )
            .expect("runtime checkpoint save failed");
        }
        executed_ticks = tick_i + 1;
        if organism_taxi
            && executed_ticks % 64 == 0
            && ctx.organism_samples.iter().all(|s| s.values[29] == 0.0)
        {
            episode_end_reason = "extinction";
            break;
        }
    }
    batch::set_tick_loop(false);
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
    let mut fitness: Vec<f64> = match modo_fitness.as_str() {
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

    if organism_taxi {
        ctx.sample_organism(&mut states)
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
        fitness = ctx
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
        if let (Some(lesson), Some(school)) = (*school_lesson, ctx.school.as_ref()) {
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
                fitness = records.iter().map(|r| r[R_SCORE] as f64).collect();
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
            school_aggregates = Some(aggregates);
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
        let sample_count = ctx.organism_samples.len().max(1) as f64;
        println!(
            "{}",
            driving_diagnostics::taxi_generation_summary(
                gen_abs,
                ctx.organism_samples
                    .iter()
                    .filter(|b| b.values[29] > 0.5)
                    .count(),
                n_seres,
                ctx.organism_samples
                    .iter()
                    .filter(|b| b.values[90] > 0.5)
                    .count(),
                ctx.organism_samples
                    .iter()
                    .filter(|b| b.values[65] > 0.5)
                    .count(),
                ctx.organism_samples
                    .iter()
                    .map(|b| b.values[68] as u64)
                    .sum::<u64>(),
                ctx.organism_samples
                    .iter()
                    .filter(|b| b.values[69] > 0.5)
                    .count(),
                ctx.organism_samples
                    .iter()
                    .map(|b| b.values[101].max(0.0) as u64)
                    .sum(),
                ctx.organism_samples
                    .iter()
                    .map(|b| b.values[127] as f64)
                    .sum::<f64>()
                    / sample_count,
                ctx.organism_samples
                    .iter()
                    .map(|b| b.values[0] as f64)
                    .sum::<f64>()
                    / sample_count,
                ctx.organism_samples
                    .iter()
                    .map(|b| b.values[1] as f64)
                    .sum::<f64>()
                    / sample_count,
            )
        );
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
    let costs_apply = cost_gate_progress.is_none() || *cost_gate_open;
    let uncosted_median = cost_gate_progress
        .filter(|_| !*cost_gate_open)
        .map(|_| objective_cost::population_median(&fitness[..n_seres]));
    if !organism_taxi && costs_apply && (wall_cost > 0.0 || impact_cost > 0.0) {
        let sector_metres = *lap_dist / N_CHECKPOINTS as f64;
        for (score, state) in fitness.iter_mut().zip(&states) {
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

    // ── O campeão se REPRODUZ? ─────────────────────────────────────────────
    //
    // `evolve()` passa os `n_elite` melhores SEM MUTAÇÃO. Logo `genomes[0]` desta
    // geração é literalmente o mesmo genoma que foi o melhor da anterior. Comparar a
    // fitness dele agora com a de então mede uma coisa só, e sem custo nenhum:
    // quanto do "campeão" era genoma e quanto era SORTE.
    //
    // CORREÇÃO (2026-08-11): antes usava `dist_acum[0]` (hodômetro, ~250 m) para
    // comparar com `fitness.max` da geração anterior (checkpoints × lap_dist, ~8800 m).
    // Grandezas diferentes → razão 3%, que não significa nada. Agora ambos os lados
    // são calculados com a mesma fórmula de fitness (seja checkpoints, prog ou dist).
    // O slot 0 de `fitness` corresponde a `genomes[0]` = elite da geração anterior.
    if let Some(anterior) = *elite_fitness_anterior {
        if *elite_fitness_anterior_pista == Some(seed_gen) {
            let agora = selection_fitness[0];
            let razao = if anterior > 1.0 {
                agora / anterior
            } else {
                f64::NAN
            };
            println!(
                "  [elite] mesmo genoma: {:.0} → {:.0} (fitness, {:.0}% do anterior) · hodômetro={:.0}m",
                anterior,
                agora,
                100.0 * razao,
                dist_acum[0]
            );
            elite_reprod.push(razao);
        } else {
            println!(
                "  [elite] pista mudou desde a última reavaliação (seed {} → {}) — razão \
                 não comparável, pulando",
                elite_fitness_anterior_pista.unwrap_or(0),
                seed_gen
            );
        }
    }

    // DISPERSÃO DA FITNESS — se for zero, a seleção é cega.
    //
    // `med=369m max=369m` no log significa mediana igual ao máximo: todos os 48 seres
    // com a MESMA nota. Torneio entre iguais é sorteio, elitismo entre iguais é
    // arbitrário, e a evolução vira passeio aleatório por mais gerações que se rode.
    // Nenhum incentivo, percepção ou física conserta isso — não há o que ordenar.
    {
        let mut f = selection_fitness.clone();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (lo, hi) = (f[0], f[f.len() - 1]);
        let m = f.iter().sum::<f64>() / f.len() as f64;
        let sd = (f.iter().map(|v| (v - m).powi(2)).sum::<f64>() / f.len() as f64).sqrt();
        let distintos = {
            let mut u = f.clone();
            u.dedup_by(|a, b| (*a - *b).abs() < 0.5);
            u.len()
        };
        println!(
            "  [seleção] fitness {:.0}..{:.0} · desvio {:.2} · valores distintos {}/{}",
            lo,
            hi,
            sd,
            distintos,
            f.len()
        );
        if distintos <= 2 {
            println!("            ⇒ SELEÇÃO CEGA: quase todos com a mesma nota.");
        }
    }

    // gen_stats conta "voltas" como fitness/lap_dist. Com a fitness de checkpoint
    // valendo lap_dist por setor, isso vira número inflado (3 setores = "3 voltas").
    // As VOLTAS mostradas têm de vir do progresso real na pista, não da fitness.
    let mut r = gen_stats(
        gen_abs,
        &if organism_taxi {
            dist_acum.clone()
        } else {
            prog_acum.iter().map(|p| p.max(0.0)).collect::<Vec<_>>()
        },
        *lap_dist,
    );
    let t_gen_s = t_gen.elapsed().as_secs_f64();

    // Record every being, separating physical death from low track progress.
    let population: Vec<_> = (0..n_seres)
        .map(|i| {
            serde_json::json!({
                "being": i, "progress_m": if organism_taxi {None} else {Some(prog_acum[i])}, "distance_m": dist_acum[i],
                "scenario": if organism_taxi {"organism-taxi-v1"} else {"race-v1"},
                "deliveries": if organism_taxi {Some(ctx.organism_samples[i].values[68])} else {None},
                "fitness": fitness[i], "alive_ticks": states[i].ticks_alive,
                "impact_count": if organism_taxi {ctx.organism_samples[i].values[101] as u32} else {states[i].impact_count},
                "collision_energy_j": if organism_taxi {ctx.organism_samples[i].values[100] as f64} else {states[i].collision_energy_j},
                "hole_hits": if organism_taxi {None} else {Some(states[i].hole_hits)},
                "fuel_remaining": states[i].fuel,
                "life_remaining_ticks": if organism_taxi {None} else {Some(states[i].life_left)},
                "low_progress": if organism_taxi {dist_acum[i] < 10.0} else {prog_acum[i].max(0.0) < 10.0},
                "life_exhausted": states[i].life_left <= 0.0,
                "x": states[i].phys.pos[0], "z": states[i].phys.pos[2],
            })
        })
        .collect();
    let population_path = format!("{out_dir}/population_gen{gen_abs:04}.json");
    std::fs::write(
        &population_path,
        serde_json::to_vec_pretty(&population).unwrap(),
    )
    .expect("write population measurement artifact");
    println!(
        "  [population] low_progress={}/{} life_exhausted={}/{} (independent endpoints)",
        population
            .iter()
            .filter(|p| p["low_progress"] == true)
            .count(),
        n_seres,
        population
            .iter()
            .filter(|p| p["life_exhausted"] == true)
            .count(),
        n_seres
    );

    hist_med.push(r.dist_med);
    // D6: o melhor da geração vira o fantasma da próxima.
    if *fantasma_on || escada_ctl.is_some() {
        let best_i = fitness
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        *fantasma_atual = fantasma::Fantasma::gravar(&cruzamentos[best_i]);
    }
    // ESCADA: avalia a dose do mundo e sobe/segura/recua degraus (escada.rs).
    if let Some(ctl) = escada_ctl.as_mut() {
        hist_med_escada.push(r.dist_med);
        let promo_pct = r.n_ge1v as f32 / n_seres as f32;
        let recuperou = hist_med_escada.len() >= 15
            && r.dist_med >= hist_med_escada[hist_med_escada.len() - 15] * 0.8;
        let veredito = ctl.avaliar(promo_pct, r.mortality, recuperou);
        match &veredito {
            escada::Veredito::Sobe(d) | escada::Veredito::Rece(d) => match d {
                escada::Degrau::FuelK(k) => {
                    FUEL_AUTO_K.store(*k, Ordering::Relaxed);
                }
                escada::Degrau::Ruido(sig) => {
                    ctx.brain.set_noise(*sig, 0.02);
                }
                escada::Degrau::Dano(e) => {
                    DANO_ESCALA.store(*e, Ordering::Relaxed);
                }
                escada::Degrau::Clima(mu) => {
                    ctx.phys_gpu.set_clima(*mu, 0.0, 0.0, 0.03);
                }
                escada::Degrau::Fantasma => {
                    *fantasma_on = true;
                }
                // D7 — the ladder turning the scarce resource on/tighter.
                //
                // It takes the sector refill away at the same moment, exactly as
                // the CLI path does: D7 REPLACES the refill, and leaving both on
                // would put an infinite fuel source next to a scarce one, which is
                // a pressure that reads as on and behaves as off. Done here rather
                // than once at start-up because the ladder can reach D7 in the
                // middle of a battery that began with the refill enabled.
                escada::Degrau::Resource(m) => {
                    STATIONS_N.store(*m, Ordering::Relaxed);
                    if SETOR_PAGA.load(Ordering::Relaxed) {
                        SETOR_PAGA.store(false, Ordering::Relaxed);
                        REFUEL_LAPS.store(u32::MAX, Ordering::Relaxed);
                        println!(
                            "  [recurso] D7 turned on by the ladder: per-sector refill \
                             DISABLED, {m} stations become the only source."
                        );
                    }
                    // The being cannot learn a pressure it cannot sense. The ladder
                    // is autonomous, so it turns the body block on rather than
                    // leaving a silent unsensed degree running for 200 generations.
                    if !universe::gpu::perception::BODY_CHANNELS_ON.load(Ordering::Relaxed) {
                        universe::gpu::perception::BODY_CHANNELS_ON
                            .store(true, Ordering::Relaxed);
                        println!(
                            "  [interocepcao] turned on by the ladder together with D7 — \
                             without the station channels (ch114-116) the rung would be a \
                             pressure the being cannot feel."
                        );
                    }
                }
                // D8 — the ladder tightening the sensory subscription. The frozen
                // reference `ref_familias` is computed on the first generation the
                // dose is non-zero (see the block next to the wiring cost).
                escada::Degrau::SensorCost(dose) => {
                    SENSOR_COST.store(*dose, Ordering::Relaxed);
                }
            },
            escada::Veredito::Mantem => {}
        }
        println!("{}", ctl.descrever());
    }
    // ── HOSTILE WORLD: telemetry, one line per mechanism per generation ────
    //
    // These lines are the dose canary's readout. The rule they exist to serve:
    // different doses must produce DIFFERENT numbers, including the arm with the
    // mechanism off — a dose that does not differentiate is not weak pressure, it
    // is pressure that is switched off (ESCADA_DIFICULDADE.md, permanent canary).
    // Two silent bugs were caught by exactly this before, and neither showed up in
    // the fitness.
    if !ctx.stations.is_empty() {
        let cap = ctx.station_cfg.capacity.max(1e-6);
        let carga_med: f32 =
            ctx.stations.iter().map(|s| s.charge).sum::<f32>() / ctx.stations.len() as f32;
        // Spread of fuel among the LIVING. Competition should OPEN the spread;
        // an unchanged spread with the stations on says nobody actually lost the
        // dispute. Corpses are excluded — a dead being's tank is frozen at whatever
        // killed it, and averaging that in is the "say who the statistic is about"
        // rule (CLAUDE.md rule 1).
        let vivos: Vec<f64> = states
            .iter()
            .filter(|s| s.life_left > 0.0)
            .map(|s| s.fuel)
            .collect();
        let (med_f, dp_f) = if vivos.is_empty() {
            (0.0, 0.0)
        } else {
            let m = vivos.iter().sum::<f64>() / vivos.len() as f64;
            let v = vivos.iter().map(|f| (f - m) * (f - m)).sum::<f64>() / vivos.len() as f64;
            (m, v.sqrt())
        };
        println!(
            "  [recurso] stations {} (exhausted {}), mean charge {carga_med:.3}/{cap:.2}, \
             fuel transferred {:.3} u, beings that ran dry {}/{n_seres}, \
             fuel of the LIVING mean {med_f:.4} sd {dp_f:.4} (n={})",
            ctx.stations.len(),
            ctx.stations_exhausted(),
            ctx.tel_station_fuel,
            ctx.tel_dry_beings,
            vivos.len(),
        );
    }
    if ctx.predator.is_some() {
        // Being-ticks under the drain, not "beings caught": the drain is a ramp, so
        // there is no moment of capture to count, and a threshold invented for the
        // log would report a number the mechanism does not have.
        println!(
            "  [predador] v_cap {:.2} m/s, being-ticks under drain {} ({:.2}% of the {} \
             being-ticks of the generation), life drained {:.0} ticks (mean {:.1}/being)",
            ctx.predator_params.speed_cap,
            ctx.tel_predator_ticks,
            100.0 * ctx.tel_predator_ticks as f64 / (n_ticks as f64 * n_seres as f64).max(1.0),
            n_ticks * n_seres,
            ctx.tel_predator_life,
            ctx.tel_predator_life / n_seres as f64,
        );
    }
    if !ctx.thermal.is_empty() && ctx.tel_tire_temp_n > 0 {
        let med = ctx.tel_tire_temp_sum / ctx.tel_tire_temp_n as f64;
        // The SWING is the dose canary, not the mean — see `tel_tire_temp_sq`.
        let dp = (ctx.tel_tire_temp_sq / ctx.tel_tire_temp_n as f64 - med * med)
            .max(0.0)
            .sqrt();
        println!(
            "  [pneu] temperature swing sd {dp:.4} ({:.1} C) — THIS is the dose canary; \
             an sd that does not move with the dose means the model is not integrating.",
            dp * universe::tire_thermal::T_SCALE_CELSIUS as f64,
        );
        println!(
            "  [pneu] mean normalised temperature {med:.3} ({:.0} C) over {} being-ticks; \
             population mean optimum {:.3}",
            universe::tire_thermal::celsius(med as f32),
            ctx.tel_tire_temp_n,
            ctx.thermal.iter().map(|p| p.optimal).sum::<f32>() / ctx.thermal.len() as f32,
        );
    }
    if !ctx.sensor_cost.is_empty() {
        let m = ctx.sensor_cost.iter().sum::<f32>() / ctx.sensor_cost.len() as f32;
        let lo = ctx.sensor_cost.iter().copied().fold(f32::MAX, f32::min);
        let hi = ctx.sensor_cost.iter().copied().fold(f32::MIN, f32::max);
        println!(
            "  [sensor] tax life/tick: mean {m:.4} min {lo:.4} max {hi:.4} \
             (spread {:.4} — if it is ~0 the tax became a constant and does not select, \
             which is how E-REG1 failed)",
            hi - lo,
        );
    }
    hist_lap.push(*lap_dist);
    hist_max.push(r.dist_max);

    // ── Salva melhor genoma ────────────────────────────────────────────────
    // Usa gen_abs no nome do arquivo — continua sequência do checkpoint.
    // Melhor pela MESMA grandeza que a seleção usa — senão o genoma salvo e o
    // relatório de reprodutibilidade falam de um campeão que a evolução não escolheu.
    let best_idx = selection_fitness
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let save_path = format!("{}/evolve_best_gen{:04}.bin", out_dir, gen_abs);
    let bench_replicas = bench.as_ref().filter(|b| b.stage.is_some()).map_or(1, |b| b.k);
    let best_physical_slot = best_idx * school_eval_starts * bench_replicas;
    if let Err(e) = save_genome(&genomes[best_physical_slot], &save_path) {
        eprintln!("[gen {:4}] AVISO: falha ao salvar genoma: {}", gen_abs, e);
    }
    // `--tracks-per-gen`: every car's per-track metres and laps, and the saved
    // champion's, so its score can be re-derived from the file by hand.
    if let Some((seeds, per_track, laps_m, score)) = multitrack_eval.as_ref() {
        let laps_of = |i: usize| -> Vec<f64> {
            per_track.iter().zip(laps_m).map(|(f, l)| f[i] / l).collect()
        };
        let metres_of = |i: usize| -> Vec<f64> { per_track.iter().map(|f| f[i]).collect() };
        let beings: Vec<serde_json::Value> = (0..n_seres)
            .map(|i| {
                serde_json::json!({"slot": i, "metres": metres_of(i), "laps": laps_of(i),
                    "score": score[i]})
            })
            .collect();
        let tracks: Vec<serde_json::Value> = seeds
            .iter()
            .zip(per_track.iter().zip(laps_m))
            .map(|(s, (f, l))| {
                let laps: Vec<f64> = f.iter().map(|x| x / l).collect();
                serde_json::json!({"seed": s, "lap_m": l,
                    "median_m": multitrack::median(f), "max_m": multitrack::max(f),
                    "median_laps": multitrack::median(&laps), "max_laps": multitrack::max(&laps)})
            })
            .collect();
        let record = serde_json::json!({
            "schema_version": 1,
            "generation": gen_abs,
            "formula": "score_i = min over tracks t of fitness_i(t) / lap_m(t); fitness = --fitness metres after the wall/impact discount",
            "fitness_mode": modo_fitness,
            "tracks": tracks,
            "beings": beings,
            "champion": {"slot": best_idx, "saved_as": save_path, "score": selection_fitness[best_idx],
                "metres": metres_of(best_idx), "laps": laps_of(best_idx)},
        });
        let path = format!("{out_dir}/multitrack_gen{gen_abs:04}.json");
        if let Err(e) = std::fs::write(&path, serde_json::to_vec_pretty(&record).unwrap()) {
            eprintln!("ERROR writing {path}: {e}");
            crate::batch::exit(1);
        }
        let laps_txt: Vec<String> = seeds
            .iter()
            .zip(laps_of(best_idx))
            .map(|(s, l)| format!("{s}={l:.4}"))
            .collect();
        println!(
            "  [multitrack] gen {gen_abs:4} saved champion slot {best_idx}: score {:.4} laps \
             = min of [{}] -> {save_path}",
            selection_fitness[best_idx],
            laps_txt.join(", ")
        );
    }

    // ── Relatório por geração ──────────────────────────────────────────────
    // Voltas REAIS: setores cruzados em ordem fechando o circuito. O contador antigo
    // (`≥1V` = hodômetro ≥ 2928 m) chamava de volta qualquer ser que acumulasse a
    // distância, inclusive girando em círculo na mesma curva.
    let v1 = voltas_reais.iter().filter(|&&v| v >= 1).count();
    let v2 = voltas_reais.iter().filter(|&&v| v >= 2).count();
    // Validação cruzada 2026-08-15: o ≥1V/≥2V da linha oficial vinha de
    // prog_acum (projeção de arco, que PERDE metros em quinas de projeção) e
    // divergia do contador de setores em ordem (13 vs 22 ≥2V nas mesmas gens
    // de rpm-evolucao-s31). Setor em ordem é incheatável e é o mesmo critério
    // do currículo — a linha oficial agora reporta ELE. dist_med/max seguem
    // de prog_acum (metros contínuos são a métrica certa pra distância).
    r.n_ge1v = v1;
    r.n_ge2v = v2;
    if let Some(curriculum) = adaptive.as_mut() {
        let score = if organism_taxi {
            ctx.organism_samples
                .iter()
                .filter(|s| s.values[68] >= 1.0 && s.values[29] > 0.5)
                .count() as f64
                / n_seres.max(1) as f64
        } else {
            v1 as f64 / n_seres.max(1) as f64
        };
        let event = curriculum
            .observe(score)
            .expect("valid training success fraction");
        let record = serde_json::json!({"schema_version":1,"generation":gen_abs,
            "training_seed":seed_gen,"success_fraction":score,
            "frontier_index":curriculum.frontier_index(),"mastered":curriculum.mastered(),
            "event":event.map(|e| format!("{:?}",e.kind)),"source":if organism_taxi { "taxi_delivery_and_survival_training_only" } else { "ordered_lap_crossings_training_only" }});
        std::fs::write(
            format!("{out_dir}/curriculum_gen{gen_abs:04}.json"),
            record.to_string(),
        )
        .expect("write curriculum provenance");
    }
    let cp_med = {
        let mut c: Vec<u32> = checkpoint.clone();
        c.sort_unstable();
        c[c.len() / 2]
    };
    let cp_max = checkpoint.iter().copied().max().unwrap_or(0);
    // O denominador MUDA com `--portal-curva` (43 portais em curvas contra 24 setores
    // uniformes). Imprimir `N_CHECKPOINTS` fixo nos dois casos faz "4/24" parecer melhor
    // que "3/24" quando na verdade são 4/43 (9,3% da volta) contra 3/24 (12,5%) — a
    // condição pior aparecendo como melhor. Por isso a FRAÇÃO vai junto: ela é a única
    // grandeza comparável entre os dois modos.
    let n_portais = if PORTAL_CURVA.load(Ordering::Relaxed) {
        portais.len() as u32
    } else {
        N_CHECKPOINTS
    };
    if !organism_taxi {
        println!(
            "  [setores] mediana {}/{} ({:.1}% da volta) · melhor {}/{} ({:.1}%) · voltas reais: {} seres ≥1, {} ≥2",
            cp_med,
            n_portais,
            100.0 * cp_med as f32 / n_portais.max(1) as f32,
            cp_max,
            n_portais,
            100.0 * cp_max as f32 / n_portais.max(1) as f32,
            v1,
            v2
        );
        let lap_records = lap_tracker.finish();
        let lap_summary = laps::summary(&lap_records);
        println!("  {}", lap_summary.log_line(n_seres));
        let lap_seeds: Vec<u64> = (0..n_seres)
            .map(|i| population_seed_for(pop_seed, i))
            .collect();
        let lap_path = format!("{}/laps_gen{:04}.jsonl", out_dir, gen_abs);
        if let Err(e) = laps::write_jsonl(&lap_path, &lap_records, &lap_seeds) {
            eprintln!(
                "[gen {:4}] WARNING: could not write {}: {}",
                gen_abs, lap_path, e
            );
        }
    }
    // `--piece-stats` (#292): champion = the slot saved as evolve_best (argmax of the
    // selection score, which is the multitrack score under --tracks-per-gen).
    if let Some(ps) = piece_stats.take() {
        let (json, line) = ps.report(gen_abs, best_physical_slot);
        println!("  {line}");
        let path = format!("{out_dir}/piece_stats_gen{gen_abs:04}.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&json).expect("piece stats"))
            .unwrap_or_else(|e| eprintln!("[gen {gen_abs:4}] WARNING: could not write {path}: {e}"));
    }

    // ── Painel: fim de geração (E5) ─────────────────────────────────────────
    // Fica AQUI (não logo após `hist_med.push`, mais acima) porque é onde `checkpoint`
    // e `n_portais` (para `setores`) já estão prontos — e `hist_med` já recebeu o push
    // desta geração, então `linear_slope` já enxerga o ponto atual.
    if let Some(p) = &painel {
        let setores_frac: Vec<f32> = (0..n_portais)
            .map(|s| {
                checkpoint.iter().filter(|&&c| c > s).count() as f32 / n_seres.max(1) as f32
            })
            .collect();
        let slope = if hist_med.len() >= 2 {
            linear_slope(&hist_med).0
        } else {
            0.0
        };
        p.update_gen(
            gen_abs as u32,
            r.dist_med,
            r.dist_max,
            r.mortality * 100.0,
            0.0, // obediência: não calculada neste laço — ver doc de `PainelState::obediencia_pct`.
            setores_frac,
            slope,
        );
    }

    // Velocidade mediana da população (m/s) — hoisted pra cima do bloco de relatório
    // de baixo (que a usa de novo) porque o gate do currículo (abaixo) também precisa
    // dela ANTES daquele bloco rodar. Mesma fórmula: distância acumulada / tempo vivo.
    let vmed: f64 = {
        let mut v: Vec<f64> = (0..n_seres)
            .map(|i| {
                let seg = (states[i].ticks_alive.max(1) as f64) / 64.0;
                dist_acum[i] / seg
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };

    // Circuito dominado? Então a próxima geração corre numa pista nova.
    //
    // P1.8, achado "currículo promove com métrica DIFERENTE da que o log mostra
    // como voltas reais": usa `v1` (voltas_reais ORDENADO, setor a setor) em vez
    // de `r.n_ge1v` (hodômetro/prog_acum ≥ lap_dist, que faz aliasing de posição
    // — `get_track_progress` busca o segmento mais PRÓXIMO, sem exigir ordem de
    // visita) — os dois calculam a mesma pergunta por caminhos genuinamente
    // diferentes, e só `v1` bate com o texto que o log já imprime como "voltas
    // reais" (bloco `[setores]`, logo acima).
    //
    // Achado "UM ser rastejando promove a turma inteira" (`--switch-on-complete 1`):
    // a promoção agora exige UMA das duas rotas, não só o `N` cru do usuário:
    //   (a) `v1` cobre pelo menos 25% da população (amplitude — não foi 1 sortudo), OU
    //   (b) `v1` já bate o `N` configurado E a mediana de velocidade da geração supera
    //       `curriculo_veloc_min` (ritmo — quem completou não estava rastejando).
    // Isso reforça, nunca afrouxa, o `N` que o usuário pediu: o piso populacional só
    // AUMENTA o `N` efetivo quando 25% da população é maior que ele.
    let piso_populacional = (((n_seres as f64) * 0.25).ceil() as usize).max(1);
    let limiar_efetivo = trocar_ao_completar.max(piso_populacional);
    let cond_populacao = v1 >= limiar_efetivo;
    let cond_veloc = v1 >= trocar_ao_completar && vmed >= curriculo_veloc_min;
    if !organism_taxi && trocar_ao_completar > 0 && (cond_populacao || cond_veloc) {
        // Currículo de TETO DE MARCHA: a promoção sobe o corpo ANTES de rodar a
        // pista — um degrau por vez. Só quando o teto está no máximo a promoção
        // volta a rodar a pista.
        let teto_atual = CAMBIO_TETO.load(Ordering::Relaxed);
        let teto_max = CAMBIO_TETO_MAX.load(Ordering::Relaxed);
        if CAMBIO_CURRICULO.load(Ordering::Relaxed)
            && CAMBIO_MODO.load(Ordering::Relaxed) > 0
            && teto_atual < teto_max
        {
            CAMBIO_TETO.store(teto_atual + 1, Ordering::Relaxed);
            println!(
                "  [cambio] população completou a volta ({v1} seres) — teto de marcha {} → {} (pista continua {})",
                teto_atual,
                teto_atual + 1,
                world_seed_atual
            );
        } else {
            *idx_curriculo += 1;
            let proxima = pista_da_gen(&pistas, *idx_curriculo);
            let via = if cond_populacao {
                format!(
                    "população (v1={} ≥ {} = max(N={}, 25%={}))",
                    v1, limiar_efetivo, trocar_ao_completar, piso_populacional
                )
            } else {
                format!(
                    "velocidade (v1={} ≥ N={} · mediana {:.2}m/s ≥ piso {:.2}m/s)",
                    v1, trocar_ao_completar, vmed, curriculo_veloc_min
                )
            };
            println!(
                "  [curriculo] {} seres completaram a volta via {} — pista {} → {}",
                v1, via, world_seed_atual, proxima
            );
        }
    } else if !organism_taxi && trocar_ao_completar > 0 && v1 > 0 {
        // Visível mesmo quando NÃO promove: sem isto, "por que não trocou" exige
        // reler o código toda vez que alguém completa a volta e a pista não muda.
        println!(
            "  [curriculo] {} seres completaram a volta, mas nem população (precisa {}) \
             nem velocidade (mediana {:.2}m/s, precisa {:.2}m/s com N={}) bateram o piso \
             — pista continua {}",
            v1,
            limiar_efetivo,
            vmed,
            curriculo_veloc_min,
            trocar_ao_completar,
            world_seed_atual
        );
    }

    if organism_taxi {
        println!("  [taxi-runtime] generation={gen_abs} elapsed_seconds={t_gen_s:.1}");
    } else {
        println!(
            "gen {:4} | med={:7.0}m ({:.2}V) max={:7.0}m ({:.2}V) | ≥1V={} ≥2V={} low_progress={:.0}% | {:.1}s",
            gen_abs,
            r.dist_med,
            r.dist_med / *lap_dist,
            r.dist_max,
            r.dist_max / *lap_dist,
            r.n_ge1v,
            r.n_ge2v,
            r.mortality * 100.0,
            t_gen_s,
        );
    }

    let lifeless = states
        .iter()
        .take(n_seres)
        .filter(|s| s.life_left <= 0.0)
        .count();
    if !organism_taxi && FUEL_ON.load(Ordering::Relaxed) {
        let secos = states
            .iter()
            .take(n_seres)
            .filter(|s| s.fuel <= 0.0)
            .count();
        let mut f: Vec<f64> = states
            .iter()
            .take(n_seres)
            .map(|s| s.fuel.max(0.0))
            .collect();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  [combustível] secos {}/{} · tanque restante mediano {:.2} · tanque inicial {:.2}",
            secos,
            n_seres,
            f[f.len() / 2],
            FUEL_TANK.load(Ordering::Relaxed)
        );
    }
    // Velocidade média da população. É a grandeza que a vida-ganha ataca: a distância
    // pode subir só por ter mais tempo, mas a velocidade não mente.
    // (`vmed` já foi calculada acima, antes do gate do currículo — reusa aqui.)
    if !organism_taxi {
        let vida_med = states
            .iter()
            .take(n_seres)
            .map(|s| s.ticks_alive as f64)
            .sum::<f64>()
            / n_seres as f64;
        {
            // Hodômetro contra progresso: a lacuna entre os dois É o quanto o ser anda sem
            // avançar na pista. Com fitness de hodômetro essa lacuna era invisível e ele
            // podia ir reto para fora do circuito sem perder nada.
            let mut od: Vec<f64> = dist_acum.clone();
            od.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut pr: Vec<f64> = prog_acum.clone();
            pr.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (odm, prm) = (od[od.len() / 2], pr[pr.len() / 2]);
            println!(
                "  [pista] hodômetro {:.0} m · progresso {:.0} m · aproveitamento {:.0}%",
                odm,
                prm,
                if odm > 1.0 { 100.0 * prm / odm } else { 0.0 }
            );
        }
        // Telemetria do portão do piloto: quanto da corrida o CÉREBRO reassumiu.
        // É a medida direta de "onde a fórmula não sabe" — e o número que diz se o
        // domínio destilado cobre a pista nova (ver E-PIL1 em docs/DESTILABILIDADE.md).
        if let Some(pl) = ctx.piloto_formula.as_ref() {
            let tot = pl.decisoes + pl.abstencoes;
            if tot > 0 {
                println!(
                    "  [piloto] fórmula decidiu {} ticks · cérebro reassumiu {} ({:.1}%)",
                    pl.decisoes,
                    pl.abstencoes,
                    100.0 * pl.abstencoes as f64 / tot as f64
                );
                let (med, mx, q) = pl.estat_seqs();
                println!(
                    "  [piloto] sequências de abstenção: {q} blocos · mediana {med:.0} ticks · maior {mx}"
                );
            }
        }
        if NEUROMOD_REGIOES.load(Ordering::Relaxed) {
            println!(
                "  [neuromod] gates ser0 [visão,parede,corpo,assoc] = [{:.2},{:.2},{:.2},{:.2}] · reserva [{:.2},{:.2},{:.2},{:.2}]",
                ctx.ultimo_gate[0],
                ctx.ultimo_gate[1],
                ctx.ultimo_gate[2],
                ctx.ultimo_gate[3],
                states[0].nm_reserva[0],
                states[0].nm_reserva[1],
                states[0].nm_reserva[2],
                states[0].nm_reserva[3]
            );
        }
        println!(
            "  [veloc] mediana {:.2} m/s ({:.1} km/h) | pico {:.1} m/s | marcha máx {} | vida média {:.0}% da geração",
            vmed,
            vmed * 3.6,
            VEL_PICO.load(Ordering::Relaxed),
            MARCHA_PICO.load(Ordering::Relaxed),
            100.0 * vida_med / n_ticks as f64
        );
        VEL_PICO.store(0.0, Ordering::Relaxed);
        MARCHA_PICO.store(0, Ordering::Relaxed);
    }
    if organism_taxi {
        println!(
            "  [organism-contact] energy_j={:.3} impact_ticks={} dead={}/{}",
            ctx.organism_samples
                .iter()
                .map(|s| s.values[100] as f64)
                .sum::<f64>(),
            ctx.organism_samples
                .iter()
                .map(|s| s.values[101] as u64)
                .sum::<u64>(),
            lifeless,
            n_seres
        );
    } else {
        println!(
            "  [wall] {:.1}% of ticks glued (<{:.0} m) | lifeless: {}/{} | cost={:.0} m/s",
            100.0 * wall_frac,
            WALL_NEAR_M,
            lifeless,
            n_seres,
            wall_cost
        );
        if impact_cost > 0.0 {
            let total_energy_j: f64 = states.iter().map(|state| state.collision_energy_j).sum();
            let total_impacts: u64 = states
                .iter()
                .map(|state| u64::from(state.impact_count))
                .sum();
            println!(
                "  [impact] {:.1} kJ/being · {} impact steps · cost={:.3} m/kJ",
                total_energy_j / 1000.0 / n_seres as f64,
                total_impacts,
                impact_cost,
            );
        }
        let hole_hits: u64 = states.iter().map(|state| u64::from(state.hole_hits)).sum();
        println!(
            "  [survival] hole contact episodes={} · fuel dry beings={}",
            hole_hits, ctx.tel_dry_beings
        );
    }

    // ── O lento merece existir? ────────────────────────────────────────────
    // Razão de participação das três saídas: perto de 3 = três decisões distintas;
    // perto de 1 = um canal usando três nomes, e crescer o órgão seria só espaço.
    if !ctx.slow_samples.is_empty() {
        let samples = std::mem::take(&mut ctx.slow_samples);
        let pr = universe::math::linalg::participation_ratio(&samples);
        let amp: Vec<f32> = (0..3)
            .map(|k| {
                let mx = samples.iter().map(|r| r[k]).fold(f32::MIN, f32::max);
                let mn = samples.iter().map(|r| r[k]).fold(f32::MAX, f32::min);
                mx - mn
            })
            .collect();
        match pr {
            Some(v) => println!(
                "  [lento] PR={:.2}/3 ({:.0}% da capacidade) | amplitude {:.3} {:.3} {:.3} | n={}",
                v,
                100.0 * v / 3.0,
                amp[0],
                amp[1],
                amp[2],
                samples.len()
            ),
            None => println!("  [lento] samples insuficientes (n={})", samples.len()),
        }
    }

    // ── Ativação L1/L2 + guardas de runtime (E4, `--ativacao`) ─────────────
    //
    // `std::mem::take` limpa `ctx.l1_samples`/`l2_samples`/`policy_samples`/
    // `nan_seres` no ato de consumir — mesmo padrão de `slow_samples` acima:
    // sem isso as amostras se acumulariam sem limite numa bateria longa
    // (risco R6 do REFACTOR_PLAN.md), e o relatório passaria a misturar
    // gerações diferentes em vez de mostrar só a que acabou de rodar.
    if ATIVACAO_ON.load(Ordering::Relaxed) {
        let l1 = std::mem::take(&mut ctx.l1_samples);
        let l2 = std::mem::take(&mut ctx.l2_samples);
        let policy = std::mem::take(&mut ctx.policy_samples);
        let nan_seres = std::mem::take(&mut ctx.nan_seres);
        // Contexto físico alinhado 1:1 a `l1`/`l2` (`--regioes`) — ver doc de
        // `regiao_l1`/`regiao_l2` em context.rs. Sempre tomado aqui (mesmo sem
        // `--regioes`) para não vazar amostra entre gerações, mesmo raciocínio
        // do `mem::take` das linhas acima.
        let regiao_l1 = std::mem::take(&mut ctx.regiao_l1);
        let regiao_l2 = std::mem::take(&mut ctx.regiao_l2);

        // Pesos de L1 do CAMPEÃO desta geração (`best_idx`, calculado acima a
        // partir da fitness) — mesma fonte que o bloco `[tau]` logo abaixo usa
        // para `campeao.tau`. Só CPU: `Genome::l1` já está em memória, sem
        // readback de GPU nenhum.
        let l1_w = &genomes[best_idx].l1;

        use universe::analysis::activation::collect_activation_stats;
        use universe::config::iara::brain::{L1_NEURONS, L2_NEURONS};

        let (l1_stats, l1_alarms) =
            collect_activation_stats("L1", &l1, Some(l1_w), L1_NEURONS, None);
        let (l2_stats, l2_alarms) =
            collect_activation_stats("L2", &l2, None, L2_NEURONS, Some(&policy));

        // ── ESPARSIDADE CONTEXTUAL (E1-E4 do protocolo) ────────────────────
        //
        // Pergunta diferente da de cima: `[ativacao]` mede a SAÚDE da camada (morto,
        // saturado, ganho); isto mede QUEM dispara para QUAL situação. A distinção
        // importa porque a esparsidade ESTÁTICA (quais neurônios são globalmente
        // importantes) esta refutada — com os 8 "mais importantes" de 128 o
        // desempenho fica pior que o baseline, e a nossa atencao por canal ja media
        // uniforme (0,52-0,66%). O que existe e a esparsidade CONTEXTUAL.
        //
        // Limiar sempre impresso: `tanh` nao zera exatamente, entao o numero depende
        // da escolha, e escolha que muda resultado tem de aparecer no relatorio.
        {
            use universe::analysis::contextual as ctx;
            const LIMIAR: f32 = 0.05;
            // Entradas da Lei do Garimpo. `ganho` = quanto o melhor da geracao
            // superou o melhor da anterior; `disp` = desvio da fitness na populacao,
            // que e a escala do ruido contra a qual o ganho e comparado.
            let ganho_fitness_geracao: Option<f32> =
                elite_fitness_anterior.map(|ant| (selection_fitness[0] - ant).max(0.0) as f32);
            let disp_fitness: f32 = {
                let vals: Vec<f32> = fitness.iter().map(|f| *f as f32).collect();
                universe::math::stats::std_dev(&vals)
            };
            for (nome, amostras) in [("L1", &l1), ("L2", &l2)] {
                if amostras.len() < 2 {
                    continue;
                }
                let e = ctx::esparsidade(nome, amostras, LIMIAR);
                let p = ctx::persistencia(nome, amostras, LIMIAR, 37);
                let q = ctx::quente_frio(nome, amostras, LIMIAR);
                println!(
                    "  [contextual:{}] limiar={:.2} · ativos {:.1}%±{:.1} · saturado {:.1}%",
                    nome,
                    LIMIAR,
                    e.fracao_ativa_media * 100.0,
                    e.fracao_ativa_sigma * 100.0,
                    e.saturacao_media * 100.0
                );
                println!(
                    "  [contextual:{}] persistencia {:.1}% · baseline {:.1}% · ganho {:+.1} pts · churn {:.1}%",
                    nome,
                    p.persistencia * 100.0,
                    p.baseline_aleatorio * 100.0,
                    p.ganho_temporal * 100.0,
                    p.churn * 100.0
                );
                println!(
                    "  [contextual:{}] {} neuronios cobrem 80% das ativacoes · {} nunca · {} sempre",
                    nome, q.neuronios_para_80pct, q.nunca_ativos, q.sempre_ativos
                );
                // Armadilha nº 1 do protocolo: `tanh` nao zera, entao "ativo" e uma
                // escolha de limiar. A curva mostra se a conclusao sobrevive a ela.
                let sens = ctx::sensibilidade_ao_limiar(amostras, &[0.01, 0.05, 0.2, 0.5, 0.9]);
                let curva: Vec<String> = sens
                    .iter()
                    .map(|(l, f)| format!("{l:.2}→{:.0}%", f * 100.0))
                    .collect();
                println!(
                    "  [contextual:{}] sensibilidade ao limiar: {}",
                    nome,
                    curva.join(" · ")
                );

                // E3 — co-ativacao. E a base EMPIRICA para dividir o cerebro em
                // regioes: os grupos tem de sair de neuronios que disparam juntos,
                // nao de caixas desenhadas a priori. Excesso ~0 significa que cada
                // neuronio decide sozinho — sem estrutura de grupo, nao ha regiao a
                // separar (foi o que pesos aleatorios deram no protocolo: -0,1%).
                let co = ctx::coativacao(nome, amostras, LIMIAR, 5);
                println!(
                    "  [contextual:{}] co-ativacao {:.3} vs independente {:.3} · excesso {:+.3}",
                    nome, co.coativacao_media, co.esperado_independente, co.excesso
                );
                if !co.pares_fortes.is_empty() {
                    let ps: Vec<String> = co
                        .pares_fortes
                        .iter()
                        .map(|(i, j, e)| format!("({i},{j}){e:+.2}"))
                        .collect();
                    println!(
                        "  [contextual:{}] pares mais acoplados: {}",
                        nome,
                        ps.join(" ")
                    );
                }

                // CAPACIDADE — quanto espaco este cerebro realmente USA.
                //
                // Leonardo: "podemos avaliar o quanto de espaco eles realmente
                // precisam, e se o modelo ficar com pouco espaco a gente vai
                // aumentando". `participation_ratio` responde isso a partir das
                // ativacoes reais: PR = (Σλ)²/Σλ² sobre o espectro da covariancia.
                // PR perto de N = usa todas as dimensoes (saturado, pede crescer);
                // PR << N = ha capacidade ociosa, crescer nao ajudaria.
                let n_neur = amostras[0].len();
                if let Some(pr) = universe::math::linalg::participation_ratio(amostras) {
                    println!(
                        "  [contextual:{}] capacidade: PR {:.1}/{} ({:.0}% das dimensoes em uso)",
                        nome,
                        pr,
                        n_neur,
                        100.0 * pr / n_neur as f32
                    );

                    // LEI DO GARIMPO — crescer o cerebro se justifica AGORA?
                    //
                    // Leonardo: "o modelo vai chegar em um maximo e vamos precisar
                    // dessa evolucao". O veredito precisa de DUAS condicoes, e por
                    // isso a funcao existia mas nunca foi chamada — faltava plugar:
                    //
                    //  (A) capacidade SATURADA (PR encostando na largura): se ha
                    //      dimensao ociosa, crescer so adiciona peso morto;
                    //  (B) o ganho de fitness exceder o limiar de ruido de busca,
                    //      sigma*sqrt(2*ln M) com M = numero de alternativas testadas
                    //      (a populacao). Sem isso, "melhorou" e o melhor de M sorteios,
                    //      nao competencia — o mesmo erro que o Deflated Sharpe corrige
                    //      em financas.
                    //
                    // Um veredito por camada, porque cada uma satura no seu tempo.
                    let ganho = ganho_fitness_geracao.unwrap_or(0.0);
                    let v = universe::brain_capacity::growth_verdict(
                        amostras,
                        n_neur,
                        0.80,
                        ganho,
                        disp_fitness,
                        n_seres,
                    );
                    let (rotulo, acao) = match v {
                        universe::brain_capacity::Verdict::Grow => (
                            "CRESCER",
                            "capacidade saturada e ganho acima do ruido de busca",
                        ),
                        universe::brain_capacity::Verdict::WastedSpace => (
                            "nao crescer",
                            "ha dimensoes ociosas — crescer desperdicaria",
                        ),
                        universe::brain_capacity::Verdict::GainNotReal => (
                            "nao crescer",
                            "saturada, mas o ganho nao passa do limiar do Garimpo",
                        ),
                        universe::brain_capacity::Verdict::InsufficientData => (
                            "indefinido",
                            "amostras insuficientes para estimar a covariancia",
                        ),
                    };
                    println!("  [garimpo:{}] {} — {}", nome, rotulo, acao);
                }
            }
        }

        // ── REGIÕES DA PISTA × ATIVAÇÃO (`--regioes`, src/analysis/regioes.rs) ──
        //
        // Leonardo: "o cérebro vai trabalhar em dimensões, neurônios e partes
        // diferentes conforme ele está na pista, e isso precisa ser medido."
        // Nunca cruzamos ativação com POSIÇÃO — isto cruza as MESMAS amostras
        // `l1`/`l2` de cima com o contexto físico que `ctx.tick()` grava em
        // lockstep (`regiao_l1`/`regiao_l2`): curvatura local, velocidade,
        // distância à parede.
        if regioes_on {
            use universe::analysis::regioes;
            // Limiares SEMPRE reportados (armadilha nº1 do protocolo de
            // `contextual.rs`: nada aqui zera exatamente, o número depende da
            // escolha). `LIMIAR_ATIVACAO_COESAO` reusa o mesmo valor do bloco
            // `[contextual]` acima para a coesão ser comparável ao E3 geral.
            const LIMIAR_CURVA: f32 = 0.02; // 1/m — raio < 50 m conta como "curva"
            const LIMIAR_ESPECIALIZACAO: f32 = 0.30;
            const LIMIAR_ATIVACAO_COESAO: f32 = 0.05;

            for (nome, amostras, contexto) in [("L1", &l1, &regiao_l1), ("L2", &l2, &regiao_l2)]
            {
                match regioes::analisar(
                    nome,
                    amostras,
                    contexto,
                    LIMIAR_CURVA,
                    LIMIAR_ESPECIALIZACAO,
                    LIMIAR_ATIVACAO_COESAO,
                ) {
                    Some(r) => {
                        println!(
                            "  [regioes:{}] limiar_curva={:.3} 1/m · amostras reta={} curva={}",
                            nome, r.limiar_curva, r.n_reta, r.n_curva
                        );
                        println!(
                            "  [regioes:{}] especializacao >= {:.2}: {}/{} neuronios · idx {:?}",
                            nome,
                            r.limiar_especializacao,
                            r.indices_especializados.len(),
                            r.por_neuronio.len(),
                            r.indices_especializados
                        );
                        let mut ord = r.por_neuronio.clone();
                        ord.sort_by(|a, b| {
                            b.indice_especializacao
                                .partial_cmp(&a.indice_especializacao)
                                .unwrap()
                        });
                        let top: Vec<String> = ord.iter().take(5).map(|e| format!(
                            "#{}(idx={:.2} corr_curva={:+.2} corr_vel={:+.2} corr_parede={:+.2})",
                            e.indice, e.indice_especializacao, e.correlacao_curvatura,
                            e.correlacao_velocidade, e.correlacao_dist_parede)).collect();
                        println!("  [regioes:{}] top especializados: {}", nome, top.join(" "));
                        match &r.coesao {
                            Some(co) => println!(
                                "  [regioes:{}] coesao dos especializados: co-ativacao {:.3} vs independente {:.3} · excesso {:+.3}",
                                nome, co.coativacao_media, co.esperado_independente, co.excesso
                            ),
                            None => println!(
                                "  [regioes:{}] coesao: N/A (menos de 2 especializados ou menos de 2 amostras de curva)",
                                nome
                            ),
                        }
                    }
                    None => println!(
                        "  [regioes:{}] sem dados (amostras={} contexto={} — desalinhado ou vazio)",
                        nome,
                        amostras.len(),
                        contexto.len()
                    ),
                }
            }
        }

        // Acumula para o painel (E5, `--painel`) enquanto imprime — mesmos números,
        // um destino a mais. `painel_layers`/`painel_alarms` só são consumidos se
        // `painel` for `Some`; construir sempre é barato (poucas dezenas de floats).
        let mut painel_layers: Vec<painel::LayerSnapshot> = Vec::with_capacity(2);
        let mut painel_alarms: Vec<String> = Vec::new();

        // Ultimo instante de cada camada: `l1`/`l2` sao [amostra][neuronio] achatados,
        // entao a ultima fatia de tamanho N e o estado no fim da geracao. E o "agora"
        // que o painel anima; os agregados ao lado contam a historia.
        let mut ultima_amostra_camada: std::collections::HashMap<String, Vec<f32>> =
            std::collections::HashMap::new();
        // `l1`/`l2` sao Vec<Vec<f32>>: uma linha por amostra, uma coluna por neuronio.
        for (nome, buf) in [("L1", &l1), ("L2", &l2)] {
            if let Some(ultima) = buf.last() {
                ultima_amostra_camada.insert(nome.to_string(), ultima.clone());
            }
        }

        for (stats, alarms) in [(&l1_stats, &l1_alarms), (&l2_stats, &l2_alarms)] {
            universe::analysis::activation::print_stats_report(stats, alarms);
            let n_neurons = stats.neurons.len().max(1);
            let dead_pct: f32 =
                stats.neurons.iter().map(|s| s.dead_pct).sum::<f32>() / n_neurons as f32;
            let saturad_pct: f32 =
                stats.neurons.iter().map(|s| s.saturated_pct).sum::<f32>() / n_neurons as f32;
            let snr_pct: f32 =
                stats.neurons.iter().map(|s| s.snr_i8).sum::<f32>() / n_neurons as f32;
            println!(
                "  [ativacao:{}] amostras={} dead_pct={:.1}% saturad_pct={:.1}% \
                 raio_espectral={} rank_efetivo={} alarmes={}",
                stats.layer_name,
                stats.n_samples,
                dead_pct,
                saturad_pct,
                stats
                    .spectral_radius
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "n/a".into()),
                stats
                    .effective_rank
                    .map(|k| format!("{k}/{n_neurons}"))
                    .unwrap_or_else(|| "n/a (pesos nao entregues)".into()),
                alarms.len(),
            );
            if painel.is_some() {
                painel_layers.push(painel::LayerSnapshot {
                    name: stats.layer_name.clone(),
                    dead_pct,
                    saturated_pct: saturad_pct,
                    // Painel usa 0/0 como sentinela de "nao medido"; o rotulo textual
                    // fica no relatorio de texto, que e onde a leitura humana acontece.
                    spectral_radius: stats.spectral_radius.unwrap_or(0.0),
                    effective_rank: stats.effective_rank.unwrap_or(0),
                    snr_i8: snr_pct,
                    histogram: stats.histogram.clone(),
                    // Ativacao viva: `live` e o ultimo valor amostrado de cada
                    // neuronio (o "agora" da camada); `mean_per_neuron` e a media da
                    // geracao (o "sempre"). Ver os dois lado a lado distingue neuronio
                    // que RESPONDE a pista de neuronio que so tem vies alto.
                    live: ultima_amostra_camada
                        .get(&stats.layer_name)
                        .cloned()
                        .unwrap_or_default(),
                    mean_per_neuron: stats.neurons.iter().map(|n| n.mean).collect(),
                });
                for a in alarms {
                    painel_alarms.push(format!(
                        "{}: {:?} valor={:.2} limiar={:.2}",
                        a.layer, a.kind, a.value, a.threshold
                    ));
                }
            }
        }
        if let Some(pe) = l2_stats.policy_entropy {
            println!(
                "  [ativacao:L2] entropia_politica={:.3} nats (limiar {:.2}) · ser 0 = campeão herdado",
                pe,
                universe::math::thresholds::POLICY_ENTROPY_MIN,
            );
        }
        if !nan_seres.is_empty() {
            println!(
                "  [ativacao] ALARME: NaN/Inf detectado no estado L1 de {} ser(es) nesta geração",
                nan_seres.len(),
            );
            if painel.is_some() {
                painel_alarms.push(format!(
                    "NaN/Inf detectado no estado L1 de {} ser(es) nesta geração",
                    nan_seres.len()
                ));
            }
        }
        if let Some(p) = &painel {
            p.update_activation(painel_layers, painel_alarms);
        }
    }

    // ── Banco de τ ────────────────────────────────────────────────────────
    //
    // A pergunta que esta linha responde não é "τ está ligado?", é "a SELEÇÃO quer
    // τ variado?". Se a dispersão do campeão encolher geração após geração, a
    // população está convergindo para um τ só e a heterogeneidade não paga aqui —
    // resultado negativo legítimo, e barato de ver. Se crescer, paga.
    //
    // Reporta em SEGUNDOS (τ = 1/d) porque é a grandeza com significado físico:
    // dá para comparar direto com o tempo que o ser leva para atravessar a curva.
    //
    // Reads `effective_tau()`, not `tau`: under `--tau-bank log-fixed`/`spectral`
    // the raw genes are no longer what the GPU sees, and printing them would answer
    // a question nobody asked — the dispersion that matters is the one the CfC runs
    // with. Under `livre` the two are the same vector, so the line is unchanged.
    {
        let campeao = &genomes[best_idx];
        let mut taus: Vec<f32> = campeao.effective_tau().iter().map(|&d| 1.0 / d).collect();
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p10 = taus[taus.len() / 10];
        let p50 = taus[taus.len() / 2];
        let p90 = taus[taus.len() * 9 / 10];
        // Dispersão da população inteira, não só do campeão: um elite com τ espalhado
        // dentro de uma população uniforme seria sorte, não seleção.
        let disp_pop: f32 = genomes
            .iter()
            .map(|g| {
                let mut t: Vec<f32> = g.effective_tau().iter().map(|&d| 1.0 / d).collect();
                t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                t[t.len() * 9 / 10] / t[t.len() / 10].max(1e-6)
            })
            .sum::<f32>()
            / genomes.len() as f32;
        println!(
            "  [tau] campeão τ p10 {:.3}s · mediana {:.3}s · p90 {:.3}s (espalha {:.1}×) | população {:.1}×",
            p10,
            p50,
            p90,
            p90 / p10.max(1e-6),
            disp_pop
        );
        // The mode goes on its own line instead of into the format string above, so
        // `free` prints byte-identically to every run that predates `--tau-bank`
        // (the exact format quoted in docs/CHAMPION_RELOAD.md:50-51 included).
        let bank_mode = tau_bank_mode();
        if bank_mode != universe::tau_bank::TauBankMode::Free {
            println!(
                "  [tau] the numbers above are the EFFECTIVE bank of --tau-bank {} — {}",
                bank_mode.as_flag(),
                bank_mode.describe()
            );
        }
    }

    // ── Held-out (P1) ───────────────────────────────────────────────────────
    //
    // Roda DEPOIS de todo relatório desta geração que consome
    // `ctx.l1_samples`/`l2_samples`/`slow_samples`/`policy_samples`/`nan_seres`
    // (blocos `[lento]` e `[ativacao:*]` acima, que já fizeram `mem::take`) —
    // colocar antes contaminaria o relatório de ativação DESTA geração com
    // ticks da pista reservada. E roda ANTES de `evolve()` logo abaixo — item 4
    // da TAREFA: a seleção nunca vê este número (ver doc de `avaliar_held_out`
    // para o porquê).
    if let Some(ho_seed) = pista_held_out {
        if gen_abs % held_out_cada == 0 {
            // P1.8, achado "avaliar_held_out contamina AUDIT_ACUM": `ctx.tick()`
            // acumula em AUDIT_ACUM (context.rs, gate `AUDITAR`) sempre que a flag
            // está ligada — sem distinguir se o tick veio do laço de treino ou
            // daqui. Desliga a flag SÓ durante os ticks do held-out (pista
            // diferente da de treino) e restaura logo depois — mesmo padrão que
            // `avaliar_held_out` já usa pra `l1_samples`/`l2_samples`/etc (limpos
            // antes, main.rs ~linha 266-280), mas resolvido pelo toggle que já
            // existe (`AUDITAR`, statics.rs) em vez de clonar o `AuditAcum` inteiro.
            // Bônus: held-out para de pagar o readback de visão que nunca usa.
            AUDITAR.store(false, Ordering::Relaxed);
            let held_med = avaliar_held_out(
                &mut *ctx,
                &genomes,
                evolving_body,
                n_seres,
                n_ticks,
                track_width,
                same_start,
                &modo_fitness,
                wall_cost,
                impact_cost,
                ho_seed,
                &kan_knots_global,
                held_out_rules,
            );
            AUDITAR.store(auditar_visao, Ordering::Relaxed);
            // Mesma classe do toggle AUDITAR acima: o held-out roda ctx.tick()
            // com os MESMOS statics de telemetria — sem este reset, o pico de
            // velocidade/marcha da pista RESERVADA vazava pro [veloc] da
            // geração de treino seguinte (achado da bateria de validação P1.9).
            VEL_PICO.store(0.0, Ordering::Relaxed);
            MARCHA_PICO.store(0, Ordering::Relaxed);
            // `avaliar_held_out` trocou a pista na GPU para `ho_seed` — a
            // próxima geração detecta isso (`seed_gen != world_seed_atual`,
            // topo do laço) e recarrega a pista de treino sozinha, sem
            // precisar de nenhum código de "restaurar" aqui.
            ctx.reload_world(&world);

            // MEDIAN of the living (task item 3) — the same "alive" criterion
            // (`life_left > 0.0`) used in the rest of this generation's report
            // (e.g. the `lifeless` block right below).
            let treino_vivos: Vec<f64> = (0..n_seres)
                .filter(|&i| states[i].life_left > 0.0)
                .map(|i| fitness[i])
                .collect();
            let treino_med = if treino_vivos.is_empty() {
                // Ninguém vivo no treino: cai para todos, mesmo critério de
                // `avaliar_held_out` — mantém as duas médias no mesmo padrão.
                let mut f = fitness.clone();
                f.sort_by(|a, b| a.partial_cmp(b).unwrap());
                f[f.len() / 2]
            } else {
                let mut v = treino_vivos;
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let razao = if treino_med > 1.0 {
                held_med / treino_med
            } else {
                f64::NAN
            };
            println!(
                "  [generalizacao] gen={:4} treino={:.3}{} held={:.3}{} razao={:.3}  \
                 (pista treino=seed {} · held-out=seed {})",
                gen_abs,
                treino_med,
                if organism_taxi { " score" } else { "m" },
                held_med,
                if organism_taxi { " score" } else { "m" },
                razao,
                seed_gen,
                ho_seed,
            );
        }
    }

    // O genoma que vai para o slot 0 da próxima geração é o melhor DESTA.
    *elite_fitness_anterior = Some(selection_fitness.iter().cloned().fold(f64::MIN, f64::max));
    *elite_fitness_anterior_pista = Some(seed_gen);

    hist_results.push(r);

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

