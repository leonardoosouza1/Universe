//! The per-being host tail of one tick (the former `for i in 0..n_seres` loop of the tick):
//! odometer, track progress, sectors / curve portals, laps, life and fuel, wall/stagnation
//! drains, death. With the GPU post-tick chain (`ChainOut`) most of it is consumed from the GPU
//! result instead of recomputed. Moved verbatim (modsplit step 7).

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
use std::sync::atomic::Ordering;

/// Per-being host tail of this tick, for every being.
pub(crate) fn all_beings(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, tk_gpu: &mut GpuTick, tick_i: usize) {
    for i in 0..cli.n_seres {
        being_step(cli, su_world, su_ctx, su_rec, g_states, g_acc, tk_gpu, tick_i, i);
    }
}

/// Host tail of being `i` for this tick (the body of the former per-being loop; its two
/// `continue`s are `return`s here).
pub(crate) fn being_step(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, tk_gpu: &mut GpuTick, tick_i: usize, i: usize) {
    let Cli { organism_taxi, .. } = *cli;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let Accumulators { ref mut dist_acum, ref mut pos_prev, .. } = *g_acc;
    // Organism state and odometry are advanced exclusively by resident
    // kernels. Legacy lap rewards/host body feedback do not apply to a city.
    if organism_taxi {
        if let Some(body) = ctx.organism_samples.get(i) {
            dist_acum[i] = body.values[98] as f64;
        }
        pos_prev[i] = states[i].phys.pos;
        return;
    }
    let p1 = pos_of(&states[i].phys);
    let dx = (p1[0] - pos_prev[i][0]) as f64;
    let dz = (p1[2] - pos_prev[i][2]) as f64;
    if states[i].life_left > 0.0 {
        if alive_step(cli, su_world, su_ctx, su_rec, g_states, g_acc, tk_gpu, tick_i, i, p1, dx, dz) {
            return;
        }
    } else if let Some(ps) = g_acc.piece_stats.as_mut() {
        // life ran out (this tick or earlier): counted once, where it was
        ps.mark_dead(i);
    }
    g_acc.pos_prev[i] = p1;
}

/// Being `i` is alive: odometer, track progress, lap ledger, piece stats, centring, the GPU
/// chain hand-off or the host sector / portal / lap / life computation. Returns `true` when the
/// GPU chain result was consumed (the caller then skips the host tail, as the former `continue`).
pub(crate) fn alive_step(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, tk_gpu: &mut GpuTick, tick_i: usize, i: usize, p1: [f32; 3], dx: f64, dz: f64) -> bool {
    let tk_prog = tick::being::progress(cli, su_world, su_ctx, g_states, g_acc, tk_gpu, tick_i, i, p1, dx, dz);
    // ── modsplit: the not-yet-extracted rest of alive_step reads plain locals ──
    let Cli { ref mut fantasma_on, organism_taxi, .. } = *cli;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref mut fantasma_atual, .. } = *su_rec;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let Accumulators { ref mut checkpoint, ref mut cruzamentos, ref mut dist_acum, ref mut lap_tracker, ref mut life_progress_max, ref mut piece_stats, ref portais, ref mut pos_prev, ref mut prog_acum, ref mut voltas_reais, .. } = *g_acc;
    let tick::being::Progress { cur, gpu, ld, .. } = tk_prog;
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
        return true;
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
    false
}

/// What `progress` hands to the rest of the run.
pub(crate) struct Progress<'a> {
    pub(crate) cur: f32,
    pub(crate) gpu: Option<(&'a crate::context::ChainOut, universe::gpu::race_action::BodyOut)>,
    pub(crate) ld: f32,
}

/// Odometer, track progress, lap ledger, learning reward, piece stats and centring of being `i`
/// for this tick (S5 sensor compare of the centre progress under the shadow check).
pub(crate) fn progress<'a>(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, tk_gpu: &'a GpuTick, tick_i: usize, i: usize, p1: [f32; 3], dx: f64, dz: f64) -> Progress<'a> {
    let Cli { centro_simetrico, n_ticks, organism_taxi, track_width, .. } = *cli;
    let FirstWorld { ref mut lap_dist, ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let Accumulators { ref mut checkpoint, ref mut dist_acum, ref mut lap_tracker, ref mut life_progress_max, ref mut piece_stats, ref portais, ref mut prog_acum, ref mut prog_prev, ref mut voltas_reais, .. } = *g_acc;
    let GpuTick { ref chain, .. } = *tk_gpu;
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

    Progress { cur, gpu, ld }
}

