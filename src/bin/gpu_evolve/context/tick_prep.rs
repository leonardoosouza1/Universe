//! Host preparation of one tick (`tick_body`, first half): fused/S5 eligibility and profiling, the
//! hostile-world body channels, retina and perception poses, lateral/frontal distances, racing line,
//! proprioception, the reverse timer and the CfC perception rows. Moved verbatim (modsplit step 11).

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use universe::gpu::physics::PhysicsStateGpu;

/// What `GpuCtx::tick_start` hands to the rest of the tick.
pub(crate) struct TickStart {
    pub(crate) cpu_phases: Vec<(&'static str, f32)>,
    pub(crate) diagnostic_alive: Vec<bool>,
    pub(crate) fused: bool,
    pub(crate) n_prep: usize,
    pub(crate) physics_ms: f32,
    pub(crate) prints_this_tick: bool,
    pub(crate) s5: bool,
    pub(crate) t_prep_body: Option<std::time::Instant>,
    pub(crate) tick_t0: Option<std::time::Instant>,
    pub(crate) total_gpu_ms: f32,
    pub(crate) trace_sample: bool,
}

impl GpuCtx {
    /// Fused / S5 eligibility, the sense-compare tick, chain reset, diagnostic alive mask and the
    /// per-tick profiling clocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tick_start(&mut self, states: &mut Vec<BeingState>, n: usize, dt: f32, tick_idx: usize, kan_knots: &[[f32; KAN_OUT_KNOTS]; 3]) -> TickStart {

        // gputick S3: one submission + one readback when nothing on the host needs the
        // command between the brain and the physics (see `fused_tick_eligible`).
        // Subnormal guard (review L2): the GPU may flush f32 subnormals to zero while the
        // host keeps them. A tick whose host-side action inputs contain one runs on the
        // two-submission path, which is the host arithmetic itself, so the guard can only
        // select the reference path and never changes a result.
        let base_ok = self.fused_tick_eligible() && self.f64_ok;
        let normal = !base_ok || action_inputs_are_normal(&states[..n], kan_knots, &self.per_being_heads, dt);
        let fused = base_ok && normal;
        // gputick S4b: path counters (warm-up tick 0 included).
        if fused {
            self.path_fused += 1;
        } else {
            self.path_old += 1;
            if base_ok && !normal {
                self.path_denormal += 1;
            }
        }
        self.shadow_tick = tick_idx;
        // gputick S5: host sensors, yaw, odometer, joy and centering on the GPU, unless
        // `--host-sensors` or a host-only sensor feature is on. `n_prep` is the number of
        // beings the host prep loops still run for (all of them when comparing).
        let s5 = fused && !host_sensors() && self.s5_sensors_eligible();
        // gputick S5d (review M3): full sensor comparison this tick? Always with
        // `--sense-compare`; every `--shadow-sense-every` ticks (and at an inject tick) with
        // `--shadow-host-check`.
        self.cmp_tick = sense_compare()
            || (shadow_host_check()
                && (tick_idx % shadow_sense_every() == 0 || shadow_inject_tick() == Some(tick_idx)));
        let n_prep = if !s5 || self.cmp_tick { n } else { 0 };
        if s5 {
            self.path_sensors += 1;
        }
        // gputick S4: a chain request is only honoured by a fused tick; otherwise `main`
        // runs its host chain (it sees `chain_out == None`).
        self.chain_out = None;
        if !fused {
            self.chain_request = None;
        }

        let diagnostic_alive: Vec<bool> = if self.driving_diagnostics.is_some() {
            states.iter().map(|state| state.life_left > 0.0).collect()
        } else {
            Vec::new()
        };

        // `--kernel-profile <N>`: this single check gates EVERY instrumentation side
        // effect in this function -- `begin_frame`, every `mark_begin`/`resolve` call,
        // this CPU `Instant` (which wraps the WHOLE function body, so `gaps` at the end
        // means what it says), and physics's own CPU-wall measurement further down. A
        // run with the flag off (`n_tick == 0`, the default) never calls
        // `write_timestamp`, never resolves the query set, and never starts a stray
        // `Instant` -- so a baseline taken with the flag off is not contaminated by
        // having the capability, only by actually using it. `mark_end` no-ops on
        // `None` by construction, so it does not need its own gate.
        let n_tick = perfil_kernel();
        // `tick_idx == 0` is the JIT warm-up tick (`main.rs`'s `let _ = ctx.tick(..., 0,
        // ...)`, before the scored loop starts at `tick_idx == 1`). Modulo alone would
        // always match it (`0 % n_tick == 0` for any `n_tick`), making the FIRST sample
        // of every profiling run the warm-up tick rather than a steady-state one —
        // exactly how a retired 4-sample figure went wrong once already (5.9x spread,
        // one of the four being an outlier this large). Excluded explicitly.
        let prints_this_tick = n_tick > 0 && tick_idx > 0 && (tick_idx as u32) % n_tick == 0;
        let trace_sample = self.fly_spiking.is_some()
            && self.spiking_trace_writer.is_some()
            && tick_idx > 0
            && tick_idx % self.spiking_trace_every.max(1) == 0;
        let tick_t0 = prints_this_tick.then(std::time::Instant::now);
        // CPU-side phase breakdown, only when profiling. The GPU kernels reconstruct
        // ~8.5% of the tick at 768 beings; the other ~84% is this side, and until now
        // it was one opaque `gaps` number. Optimising it without this split is the same
        // guess that made an ablation report the brain at 21% when the kernel timer
        // measures 1.9%.
        let cpu_phases: Vec<(&'static str, f32)> = Vec::new();
        let total_gpu_ms: f32 = 0.0;
        let physics_ms: f32 = 0.0;

        // Sub-profile of `rec.cpu_prep` (Task 1, 2026-08-27-tick-cpu-cost): eight
        // timers partition the WHOLE prep region contiguously, from here to the
        // `rec.cpu_prep` push right before the first GPU call, so nothing in between
        // is left unbracketed. `prep.*` rows are children of `rec.cpu_prep`, not
        // siblings -- the printing code below excludes `rec.cpu_prep` from the leaf
        // sum for the same reason it already excludes `cpu.record`.
        let t_prep_body = prints_this_tick.then(std::time::Instant::now);

        // Guarda de runtime (E4, REFACTOR_PLAN.md §E4 "NaN-check"): detecta posição
        // não-finita ANTES de submeter à GPU. Só em debug — em release (`cfg!` avaliado
        // em compile-time, custo zero no binário de produção) o guard real fica nas
        // amostras de ativação abaixo, que rodam mesmo com `--release` mas só quando
        // `--ativacao` está ligado.
        if cfg!(debug_assertions) {
            debug_assert!(
                states[..n]
                    .iter()
                    .flat_map(|s| s.phys.pos.iter())
                    .all(|v| v.is_finite()),
                "NaN/Inf detectado em posições antes do submit GPU (tick {tick_idx})"
            );
        }

        TickStart { cpu_phases, diagnostic_alive, fused, n_prep, physics_ms, prints_this_tick, s5, t_prep_body, tick_t0, total_gpu_ms, trace_sample }
    }
}

/// What `GpuCtx::body_channels` hands to the rest of the tick.
pub(crate) struct BodyChannels {
    pub(crate) body_on: bool,
    pub(crate) body_vals: Vec<[f32; 8]>,
}

impl GpuCtx {
    /// HOSTILE WORLD body channels of every being (stations, predator, thermal, damage) for the
    /// perception rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn body_channels(&mut self, cx_start: &mut TickStart, states: &mut Vec<BeingState>, n: usize, dt: f32, tick_idx: usize) -> BodyChannels {
        let TickStart { ref mut cpu_phases, n_prep, t_prep_body, .. } = *cx_start;
        // ── HOSTILE WORLD (BODY PHASE, 2026-08-17) ────────────────────────────
        //
        // Tyre thermal, D7 stations and the predator, all CPU-side, all default-off.
        // They run HERE, at the top of the tick, for one reason: everything below —
        // perception, brain, physics — has to see the same world this block produced,
        // and the body block that carries these signals to the brain is packed a few
        // dozen lines down. Running them after the physics would feed the brain a
        // world one tick older than the one it is driving in, which is the class of
        // ordering bug the pilot-override marker test exists to prevent.
        //
        // The inputs they read (`wheels[..]` slip, positions) are the OUTPUT of last
        // tick's physics, so there is exactly one tick of lag and it is the same lag
        // the retina and the proprioception already carry.
        //
        // Every branch is gated on state that is empty/`None` at its default, so with
        // no new flag this block compiles to three predictable-not-taken tests: flag
        // off is bit-for-bit the old tick (CLAUDE.md rule 3).
        let body_on = body_channels_on();
        // The compact body buffer is always refreshed. Its fuel slot feeds the dedicated
        // native ch20 even when the optional hostile-world channel remap is disabled.
        // This is 8*f32 per being, not a sensory readback.
        let mut body_vals = vec![[0.0; universe::perception::channels::BODY_K]; n];
        {
            use bevy::math::Vec2;
            let pos2 = |p: &PhysicsStateGpu| Vec2::new(p.pos[0], p.pos[2]);

            // 1. TYRE THERMAL (`--tire-thermal`) — see `universe::tire_thermal`.
            //
            // The grip factor is applied through `phys.env_grip`, which is per being
            // and multiplies `mu_base` in the LIVE kernel (`physics_b.wgsl:141`). The
            // kernel's own temperature stays in its canonical normalised unit. The
            // optional heterogeneous thermal model still uses `env_grip`; copying that
            // state into `wheels[1].x` would apply its grip factor a second time.
            //
            // `mu` fed back is the one actually used (post-factor): friction heating is
            // proportional to friction power, so a tyre that lost grip also makes less
            // heat. That negative feedback plus the floor is what bounds the overheat
            // spiral (`tire_thermal::overheat_feedback_is_bounded_by_the_floor`).
            if self.organism.is_none() && !self.thermal.is_empty() {
                for i in 0..n {
                    let p = &states[i].phys;
                    let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                    // Aggregate slip, averaged over the four wheels. `wheels[j*2]` is
                    // `[omega, slip_ratio, slip_angle, normal_load]`
                    // (`gpu/physics.rs:49`, written back at `physics_c.wgsl:294`).
                    let mut slip = 0.0f32;
                    for j in 0..4 {
                        slip += p.wheels[j * 2][1].abs() + p.wheels[j * 2][2].abs();
                    }
                    slip *= 0.25;
                    let tp = self.thermal[i.min(self.thermal.len() - 1)];
                    let mu_used = p.mu_peak * p.terrain_grip * p.env_grip;
                    let t = universe::tire_thermal::step_temp(
                        states[i].tire_temp,
                        slip,
                        speed,
                        mu_used,
                        dt,
                        &tp,
                    );
                    states[i].tire_temp = t;
                    states[i].phys.env_grip = universe::tire_thermal::grip_factor(t, &tp);
                    self.tel_tire_temp_sum += t as f64;
                    self.tel_tire_temp_sq += (t as f64) * (t as f64);
                    self.tel_tire_temp_n += 1;
                }
            }

            // 2. D7 STATIONS (`--resource-scarce`) — `universe::resources`.
            //
            // One `step` call per tick, never `try_drain` + `recharge_all` separately
            // (the module contract): `step` drains in index order and recharges once,
            // and doing it by hand would double-recharge or reorder the scarcity.
            if self.organism.is_none() && !self.stations.is_empty() {
                let beings: Vec<universe::resources::BeingFuel> = (0..n)
                    .map(|i| universe::resources::BeingFuel {
                        pos: pos2(&states[i].phys),
                        fuel: states[i].fuel as f32,
                        tank: states[i].fuel_capacity as f32,
                        alive: states[i].life_left > 0.0,
                    })
                    .collect();
                let takes =
                    universe::resources::step(&mut self.stations, &beings, &self.station_cfg);
                for i in 0..n {
                    if takes[i] > 0.0 {
                        states[i].fuel =
                            (states[i].fuel + takes[i] as f64).min(states[i].fuel_capacity);
                        self.tel_station_fuel += takes[i] as f64;
                    }
                }
            }

            // 3. PREDATOR (`--predator`) — `universe::predator`.
            //
            // Paid in LIFE, never in fitness: the Crossed-Currency Law, the same choice
            // the ghost already encodes (`fantasma.rs:9-18`). Charging it in distance
            // would teach the population not to move, which is the failure the wall cost
            // already produced and paid for (`types.rs`, `life_left`).
            //
            // The ramp is continuous and quadratic, `D * (1 - d/R)^2`. A step function
            // would turn mortality into a threshold artefact — the dose would look like
            // a coin flip instead of a curve, and the canary could not read it.
            if let Some(pred) = self.predator {
                let targets: Vec<Vec2> = (0..n).map(|i| pos2(&states[i].phys)).collect();
                let alive: Vec<bool> = (0..n).map(|i| states[i].life_left > 0.0).collect();
                let next = pred.step(&targets, &alive, dt, &self.predator_params);
                self.predator = Some(next);
                let r = PREDATOR_RADIUS_M.load(Ordering::Relaxed);
                let d_max = PREDATOR_DRAIN.load(Ordering::Relaxed);
                if tick_idx >= self.predator_grace_ticks && r > 0.0 && d_max > 0.0 {
                    for i in 0..n {
                        if states[i].life_left <= 0.0 {
                            continue;
                        }
                        let d = next.pos.distance(targets[i]);
                        if d < r {
                            let ramp = 1.0 - d / r;
                            let drain = (d_max * ramp * ramp) as f64;
                            states[i].life_left -= drain;
                            self.tel_predator_ticks += 1;
                            self.tel_predator_life += drain;
                        }
                    }
                }
            }

            // 4. BODY BLOCK slots 0-5 (the world half). Slots 6-7 are the body half and
            // are filled in the proprioception loop below, where their values already
            // exist — passing the SAME number keeps ch70/ch71 bit-identical when the
            // thermal model is off, which is what makes this flag's A/B readable.
            //
            // The host normalises and the shader only encodes, so every reference
            // distance here is a host-side dose: changing `--predator-perception` never
            // touches WGSL (`perception/channels.rs`, BODY BLOCK header).
            {
                let cap = self.station_cfg.capacity.max(1e-6);
                let tank = FUEL_TANK.load(Ordering::Relaxed);
                let pred_ref = PREDATOR_PERCEPT_M.load(Ordering::Relaxed).max(1e-3);
                for i in 0..n_prep {
                    let p = &states[i].phys;
                    let me = pos2(p);
                    let fwd = Vec2::new(p.fwd[0], p.fwd[2]);
                    let lat = Vec2::new(p.lat[0], p.lat[2]);
                    let v = &mut body_vals[i];
                    if body_on {
                        if let Some(ns) =
                            universe::resources::nearest_charged(&self.stations, cap, me)
                        {
                            v[0] = signed_bearing(self.stations[ns.index].pos - me, fwd, lat);
                            v[1] = 1.0 - (ns.dist_m / STATION_PROX_REF_M).min(1.0);
                            v[2] = ns.charge_frac;
                        }
                    }
                    // OwnFuel. With `--fuel` off the tank is 0 and there is no fuel
                    // constraint at all, so the honest constant is "full", not "empty":
                    // 0.0 would tell the brain it is about to die every tick of every
                    // run that does not use fuel.
                    v[3] = if tank > 0.0 {
                        (states[i].fuel / states[i].fuel_capacity.max(1e-9)).clamp(0.0, 1.0) as f32
                    } else {
                        1.0
                    };
                    if body_on {
                        if let Some(pred) = self.predator {
                            let rel = pred.pos - me;
                            v[4] = signed_bearing(rel, fwd, lat);
                            v[5] = 1.0 - (rel.length() / pred_ref).min(1.0);
                        }
                    }
                }
            }
        }
        if let Some(t) = t_prep_body {
            cpu_phases.push(("prep.body", t.elapsed().as_secs_f32() * 1000.0));
        }

        BodyChannels { body_on, body_vals }
    }
}

/// What `GpuCtx::poses_and_distances` hands to the rest of the tick.
pub(crate) struct PosesDistances {
    pub(crate) curve_risk: Vec<f32>,
    pub(crate) host_slots: universe::gpu::perception::HostSlotRows,
    pub(crate) pose_raw: Vec<universe::gpu::retina_types::PoseRaw>,
    pub(crate) poses_percept: Vec<universe::gpu::perception::PosePerception>,
    pub(crate) race_fwd_dist: Vec<f32>,
    pub(crate) race_speed: Vec<f32>,
}

impl GpuCtx {
    /// Retina and perception poses, lateral/frontal wall distances (CPU) and the racing-line rows of
    /// this tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn poses_and_distances(&mut self, cx_start: &mut TickStart, states: &mut Vec<BeingState>, n: usize) -> PosesDistances {
        let TickStart { ref mut cpu_phases, n_prep, prints_this_tick, s5, .. } = *cx_start;
        // ── Poses retina ──────────────────────────────────────────────────────
        let t_prep_retina_view = prints_this_tick.then(std::time::Instant::now);
        let pose_raw: Vec<PoseRaw> = (0..n_prep)
            .map(|i| {
                let p = &states[i].phys;
                PoseRaw {
                    pos_gaze: [p.pos[0], p.pos[1], p.pos[2], 0.0],
                    dirs: [p.fwd[0], p.fwd[2], p.lat[0], p.lat[2]],
                }
            })
            .collect();
        if !s5 {
            self.queue
                .write_buffer(&self.buf_poses_retina, 0, bytemuck::cast_slice(&pose_raw));
        }

        // ── Perception poses ──────────────────────────────────────────────────
        let poses_percept: Vec<PosePerception> = (0..n_prep)
            .map(|i| {
                let p = &states[i].phys;
                PosePerception {
                    pos_x: p.pos[0],
                    pos_y: p.pos[1],
                    pos_z: p.pos[2],
                    phase: 0.0,
                    fwd_x: p.fwd[0],
                    fwd_z: p.fwd[2],
                    rgt_x: p.lat[0],
                    rgt_z: p.lat[2],
                }
            })
            .collect();
        if let Some(t) = t_prep_retina_view {
            cpu_phases.push(("prep.retina_view", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Distâncias laterais/frontais (CPU) → buf_temporal[16-18] ─────────
        // 'dists' fica acessível fora do bloco de distâncias para que o bloco de
        // racing_line possa usar dist_l/r/f sem recalcular (conserta ch118/119/123
        // que antes recebiam 0.5/0.8/0.7 hardcoded).
        let t_prep_dists = prints_this_tick.then(std::time::Instant::now);
        // gputick S1: every host-owned temporal slot of this tick is collected here and
        // uploaded with ONE `write_buffer` (`stage_host_slots`), then copied into
        // `buf_temporal` by the scatter pass at the top of the encoder — the same bytes
        // the per-being `update_*_temporal` calls used to write.
        let mut host_slots = universe::gpu::perception::HostSlotRows::new(n_prep);
        // gputick S3: inputs of the GPU reverse step (the probe itself stays on the host).
        let race_fwd_dist: Vec<f32> = Vec::with_capacity(n);
        let race_speed: Vec<f32> = Vec::with_capacity(n);
        let tick_dists: Vec<[f32; 3]> = {
            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            // Expandido de 15m → 40m para paridade com perception.wgsl (BUG 1 fix).
            // Conta: 40 m ÷ 28 m/s = 1.43 s de antecipação lateral.
            let lat_samp = [1.0_f32, 3.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0, 33.0, 40.0];
            let fwd_samp = [3.0_f32, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0];
            let voxel_at = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };
            let mut dists: Vec<[f32; 3]> = Vec::with_capacity(n);
            let continuous = continuous_wall_probes();
            for i in 0..n_prep {
                let p = &states[i].phys;
                let (px, pz) = (p.pos[0], p.pos[2]);
                let (fx, fz) = (p.fwd[0], p.fwd[2]);
                if continuous {
                    dists.push(crate::wall_probes::sample(
                        &self.grid_cpu,
                        gs,
                        cs,
                        [px, pz],
                        [fx, fz],
                    ));
                    continue;
                }
                let (perp_x, perp_z) = (-fz, fx);
                let mut dist_l = 40.0_f32; // default = clear (no wall within 40m)
                for &sd in &lat_samp {
                    if voxel_at(px - perp_x * sd, pz - perp_z * sd) == 2 {
                        dist_l = sd;
                        break;
                    }
                }
                let mut dist_r = 40.0_f32;
                for &sd in &lat_samp {
                    if voxel_at(px + perp_x * sd, pz + perp_z * sd) == 2 {
                        dist_r = sd;
                        break;
                    }
                }
                let mut dist_f = 50.0_f32;
                for &sd in &fwd_samp {
                    let v = voxel_at(px + fx * sd, pz + fz * sd);
                    if v == 2 || v == 3 {
                        dist_f = sd;
                        break;
                    }
                }
                dists.push([dist_l, dist_r, dist_f]);
            }
            dists
        };
        // Grava distâncias no BeingState para o replay writer do laço externo.
        // Conserto 4 (2026-08-12): os campos dist_wall_l/r/f existiam no ReplayFrame
        // mas chegavam zerados porque a escrita usava ..Default::default(). O diagnóstico
        // de "por que o cérebro não freia" é impossível sem saber o que ele enxergava.
        for i in 0..n_prep {
            states[i].dist_wall_l = tick_dists[i][0];
            states[i].dist_wall_r = tick_dists[i][1];
            states[i].dist_wall_f = tick_dists[i][2];
        }
        host_slots.put_dist(&tick_dists[..n_prep]);
        if let Some(t) = t_prep_dists {
            cpu_phases.push(("prep.dists", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Racing line (CPU) → buf_temporal[10-15] ───────────────────────────
        // cpu_fwd_norm / cpu_corridor / cpu_whisker_norm agora são calculados a partir
        // das distâncias reais (tick_dists) em vez de constantes 0.5/0.8/0.7 hardcoded.
        // Isso alimenta ch118 (dist frontal normalizada), ch119 (corredor lateral) e
        // ch123 (whisker = menor lateral) que antes chegavam constantes ao cérebro.
        //
        // rv[i] NÃO é ch=108+i (não é linear): rv[0..3] alimentam ch108,109,110 mas
        // rv[3..6] pulam para ch118,119,123 (perception_temporal.wgsl:271-277).
        // Travado contra o registro único `Channel`.
        const _: () = {
            assert!(
                Channel::LineOffsetRacingLine.index() == 108,
                "rv[0] = off_norm"
            );
            assert!(
                Channel::LineOffsetDeriv.index() == 109,
                "rv[1] = 0.0 (derivative, not implemented yet)"
            );
            assert!(Channel::LineLookAheadRL.index() == 110, "rv[2] = la_norm");
            assert!(Channel::FwdDistNorm.index() == 118, "rv[3] = cpu_fwd_norm");
            assert!(Channel::CorridorNorm.index() == 119, "rv[4] = cpu_corridor");
            assert!(
                Channel::WhiskerNorm.index() == 123,
                "rv[5] = cpu_whisker_norm"
            );
        };
        let t_prep_racing_line = prints_this_tick.then(std::time::Instant::now);
        let mut curve_risk: Vec<f32> = Vec::with_capacity(n);
        {
            let hw = self.racing_line.half_width.max(1.0);
            let mut rv: Vec<[f32; 6]> = Vec::with_capacity(n);
            let mut curve_vals: Vec<[f32; 7]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let pos2d = bevy::math::Vec2::new(p.pos[0], p.pos[2]);
                let Some(projection) = self.racing_line.project_at(pos2d) else {
                    rv.push([0.0; 6]);
                    curve_vals.push([0.0; 7]);
                    curve_risk.push(0.0);
                    continue;
                };
                let off_norm = (self.racing_line.lateral_offset_from(&projection, pos2d) / hw)
                    .clamp(-1.0, 1.0);
                let la_norm = (self
                    .racing_line
                    .lookahead_offset_from(&projection, pos2d, 5.0)
                    / hw)
                    .clamp(-1.0, 1.0);

                // Normalização idêntica à descrita em perception.rs:700-702:
                //   fwd_norm  = dist_f / (hw * 3.0)  — quanto espaço à frente em relação à pista
                //   corridor  = (dist_l + dist_r) / (hw * 4.0) — largura efetiva do corredor
                //   whisker   = min(dist_l, dist_r) / (hw * 1.5) — lado mais apertado
                let dist_l = tick_dists[i][0];
                let dist_r = tick_dists[i][1];
                let dist_f = tick_dists[i][2];
                let cpu_fwd_norm = (dist_f / (hw * 3.0)).clamp(0.0, 1.0);
                let cpu_corridor = ((dist_l + dist_r) / (hw * 4.0)).clamp(0.0, 1.0);
                let cpu_whisker_norm = (dist_l.min(dist_r) / (hw * 1.5)).clamp(0.0, 1.0);

                // Derivada do offset lateral (cpu_d_off, slot [1]): diferença em relação
                // ao tick anterior guardado em temporal[8] (prev_line_offset_norm).
                // Por ora usa 0.0 — o shader temporal lê prev_line_offset_norm do próprio
                // temporal[8] e poderia calcular internamente, mas o campo de leitura seria
                // o valor do TICK ANTERIOR (correto). O valor 0.0 é conservador e correto
                // para o tick 0; a derivada real emerge a partir do tick 1 via temporal[8].
                rv.push([
                    off_norm,
                    0.0,
                    la_norm,
                    cpu_fwd_norm,
                    cpu_corridor,
                    cpu_whisker_norm,
                ]);

                let horizons = self
                    .sensor_curve_ranges
                    .get(i)
                    .copied()
                    .unwrap_or([40.0, 70.0, 120.0]);
                curve_vals.push([
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[0]),
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[1]),
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[2]),
                    self.racing_line.lookahead_curve_from(&projection, 350.0),
                    self.racing_line.lookahead_curve_from(&projection, 200.0),
                    self.racing_line.lookahead_curve_from(&projection, 275.0),
                    self.racing_line.lookahead_curve_from(&projection, 260.0),
                ]);

                // Lateral acceleration demand: a_y = v²|kappa|. Dividing by the
                // approximate dry-grip limit mu*g yields a dimensionless body risk.
                // This replaces the former difference between two retina rows, which
                // was an image feature rather than curvature and could be high on walls.
                let speed_sq = p.vel[0] * p.vel[0] + p.vel[2] * p.vel[2];
                let kappa = self
                    .racing_line
                    .mean_curvature_ahead_from(&projection, 30.0)
                    .abs();
                curve_risk.push((speed_sq * kappa / (0.9 * 9.81)).clamp(0.0, 1.0));
            }
            host_slots.put_racing_line(&rv[..n_prep]);
            host_slots.put_curve(&curve_vals[..n_prep]);
        }
        if let Some(t) = t_prep_racing_line {
            cpu_phases.push(("prep.racing_line", t.elapsed().as_secs_f32() * 1000.0));
        }

        PosesDistances { curve_risk, host_slots, pose_raw, poses_percept, race_fwd_dist, race_speed }
    }
}

impl GpuCtx {
    /// Proprioception rows (speed, gear, rpm, lap grass/damage/dry flags) of every being.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn proprioception(&mut self, cx_start: &mut TickStart, cx_body_channels: &mut BodyChannels, cx_poses_and_distances: &mut PosesDistances, states: &mut Vec<BeingState>, n: usize) {
        let TickStart { ref mut cpu_phases, n_prep, prints_this_tick, .. } = *cx_start;
        let BodyChannels { body_on, ref mut body_vals, .. } = *cx_body_channels;
        let PosesDistances { ref curve_risk, ref mut host_slots, .. } = *cx_poses_and_distances;
        // ── Propriocepção → buf_temporal[20-31] ───────────────────────────────
        // prop[i] alimenta ch(64+i) no shader (perception_temporal.wgsl:324-349).
        // Travado contra o registro único `Channel` — ver nota em "Extra2" abaixo
        // sobre por que isto pega troca de índice mas não reordenação do push.
        const _: () = {
            assert!(Channel::VelAlign.index() == 64, "prop[0] = align");
            assert!(Channel::SpeedFwd.index() == 65, "prop[1] = speed");
            assert!(Channel::VelLat.index() == 66, "prop[2] = lat_vel");
            assert!(Channel::VidaFrac.index() == 67, "prop[3] = vida_frac");
            assert!(Channel::RpmNorm.index() == 68, "prop[4] = rpm_r");
            assert!(Channel::Gear.index() == 69, "prop[5] = current_gear");
            assert!(Channel::TireTemp.index() == 70, "prop[6] = tire_temp");
            assert!(Channel::TempMotor.index() == 71, "prop[7] = temp_motor");
            assert!(
                Channel::RiscoCinetico.index() == 72,
                "prop[8] = risco_cinetico"
            );
            assert!(Channel::OnGrass.index() == 73, "prop[9] = on_grass");
            assert!(Channel::SteerAbs.index() == 74, "prop[10] = |steer|");
            assert!(Channel::Estagnacao.index() == 75, "prop[11] = estagnado");
        };
        let t_prep_prop = prints_this_tick.then(std::time::Instant::now);
        // C0 lap telemetry: cleared here, so a being that is never reached by one of the
        // three sites below reports the neutral value and not last tick's.
        self.lap_grass.clear();
        self.lap_grass.resize(n, false);
        self.lap_damage.clear();
        self.lap_damage.resize(n, 0.0);
        self.lap_dry.clear();
        self.lap_dry.resize(n, false);
        {
            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            let voxel_at_cpu = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };
            let mut prop: Vec<[f32; 12]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                let vel_dot = p.vel[0] * p.fwd[0] + p.vel[2] * p.fwd[2];
                let align = if speed > 0.1 {
                    (vel_dot / speed).clamp(-1.0, 1.0)
                } else {
                    1.0
                };
                let lat_vel = p.vel[0] * p.lat[0] + p.vel[2] * p.lat[2];
                let rpm_r = if p.max_rpm > 0.0 {
                    (p.current_rpm / p.max_rpm).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tt: f32 = (0..4).map(|j| p.wheels[j * 2 + 1][0]).sum::<f32>() / 4.0;
                let voxel = voxel_at_cpu(p.pos[0], p.pos[2]);
                let on_grass = if voxel == 0 { 1.0_f32 } else { 0.0 };
                self.lap_grass[i] = voxel == 0; // C0: same voxel, no second lookup
                // ── PROPRIOCEPTION: four slots used to be CONSTANT ──────────────
                //
                // `prop[3]=1.0` (HP always full), `prop[7]=0`, `prop[8]=0`, `prop[11]=0`
                // pinned channels 67, 71, 72 and 75 — 4 of the 12 proprioceptive channels
                // the vision audit found saturated at 127. A constant channel is dead
                // weight in L1 and, worse, a body state the brain does NOT feel.
                //
                // This matters beyond tidiness: we measured that neuromodulation only has
                // a gain ceiling when there is a COUPLED body — a slow internal state that
                // moves the behavioural optimum. Without coupling the gain is zero. The
                // states below were already computed and simply reached nowhere.
                //
                //   67 ← remaining life   (was HP fixed at 1.0): the being died without knowing
                //   71 ← engine temperature: above 105 °C power drops
                //        (physics.wgsl:402) — shifts the throttle optimum, τ ≈ 500-1000 ticks
                //   72 ← LATERAL ACCELERATION DEMAND: v²|κ|/(mu*g). This combines body speed
                //        with the mean racing-line curvature over the next 30m. It says how
                //        much grip the current trajectory would demand; it never chooses brake.
                //   75 ← stagnation: ticks without forward progress
                // Channel 67 is the remaining survival reserve: the smaller of
                // time/energy life and mechanical integrity. A collision therefore
                // becomes an observable bodily consequence on the next tick.
                let time_life =
                    (states[i].life_left as f32 / life_cap().max(1) as f32).clamp(0.0, 1.0);
                let vida_frac = time_life.min(1.0 - states[i].dano.clamp(0.0, 1.0));
                let temp_motor = ((p.engine_temp - 20.0) / 130.0).clamp(0.0, 1.0);
                let risco_cinetico = curve_risk[i];
                let estagnado = (states[i].stagnation_ticks as f32 / 64.0).clamp(0.0, 1.0);
                prop.push([
                    align,
                    speed,
                    lat_vel,
                    vida_frac,
                    rpm_r,
                    p.current_gear as f32,
                    tt.clamp(0.0, 1.0),
                    temp_motor,
                    risco_cinetico,
                    on_grass,
                    p.steer.abs().clamp(0.0, 1.0),
                    estagnado,
                ]);
                // BODY BLOCK slots 6-7 — the body half, filled HERE because the values
                // exist here and a second copy of a formula is a second thing to keep
                // in sync (`src/CLAUDE.md` rule 1).
                //
                // Both are SOURCE MOVES, not new signals: with the thermal model off,
                // slot 6 carries the exact `tt` that prop[6] carries and slot 7 the
                // exact `temp_motor` that prop[7] carries, so ch70/ch71 are
                // bit-identical with the flag on. That is what lets `--interoception`
                // be A/B-ed as "the four genuinely new signals", instead of as "eight
                // channels changed at once".
                if body_on {
                    let v = &mut body_vals[i];
                    v[6] = if self.thermal.is_empty() {
                        tt.clamp(0.0, 1.0)
                    } else {
                        states[i].tire_temp.clamp(0.0, 1.0)
                    };
                    v[7] = temp_motor;
                }
            }
            host_slots.put_proprioception(&prop[..n_prep]);
            // One upload per tick, AFTER every slot is filled. Skipping a tick is not
            // an error: `buf_temporal` is resident, so the shader would silently re-read
            // the previous tick's values — a working-but-stale signal
            // (`gpu/perception.rs::update_body_channels`, contract).
            host_slots.put_body(&body_vals[..n_prep]);
        }
        if let Some(t) = t_prep_prop {
            cpu_phases.push(("prep.prop", t.elapsed().as_secs_f32() * 1000.0));
        }

    }
}

/// What `GpuCtx::reverse_and_cfc` hands to the rest of the tick.
pub(crate) struct ReverseCfc {
    pub(crate) host_pose_words: Vec<u32>,
    pub(crate) host_race_in_words: Vec<u32>,
    pub(crate) host_slot_words: Vec<u32>,
    pub(crate) t_prep_encoder_setup: Option<std::time::Instant>,
}

impl GpuCtx {
    /// Reverse timer and CfC perception rows (buf_temporal[32-48]) and the encoder-setup host words
    /// (S5 compare rows, poses).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reverse_and_cfc(&mut self, cx_start: &mut TickStart, cx_poses_and_distances: &mut PosesDistances, states: &mut Vec<BeingState>, n: usize, dt: f32) -> ReverseCfc {
        let TickStart { ref mut cpu_phases, fused, n_prep, prints_this_tick, s5, .. } = *cx_start;
        let PosesDistances { ref mut host_slots, ref pose_raw, ref poses_percept, ref mut race_fwd_dist, ref mut race_speed, .. } = *cx_poses_and_distances;
        // ── Reverse timer + CfC percepção → buf_temporal[32-48] ──────────────
        {
            let t_prep_extra = prints_this_tick.then(std::time::Instant::now);
            // Deduplicado (E3, REFACTOR_PLAN.md §2.3) para
            // universe::config::iara::reverse_maneuver — ver doc do módulo: a constante
            // local `REVERSE_TRIGGER_DIST=3.0` daqui era MORTA (nunca lida; o gatilho
            // abaixo usava o literal `4.0` hardcoded), achado ao unificar.
            use universe::config::iara::reverse_maneuver as revcfg;

            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            let voxel_at = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };

            let mut extra: Vec<[f32; 17]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                let (fx, fz) = (p.fwd[0], p.fwd[2]);
                let (px, pz) = (p.pos[0], p.pos[2]);
                let (perp_x, perp_z) = (-fz, fx);
                let mut fwd_dist = 30.0_f32;
                for sd in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] {
                    let v = voxel_at(px + fx * sd, pz + fz * sd);
                    if v == 2 || v == 3 {
                        fwd_dist = sd;
                        break;
                    }
                }

                // ── PILOTO SENSORIAL (pilots.rs) ────────────────────────────────
                //
                // Leonardo: *"roda uma bateria onde não tem cérebro, o carro deve sobreviver
                // por sensores, ver distância das paredes em ambos os lados, sempre tentando
                // centralizar no centro da pista e fazer as curvas de forma correta."*
                //
                // O piloto fantasma usa a racing line — um oráculo que o ser NÃO possui,
                // então ele mede o corpo, não a informação. O sensorial usa só raios de
                // parede, que é exatamente o que a retina do ser enxerga: mede o TETO DA
                // INFORMAÇÃO SENSORIAL. Se um controlador de vinte linhas completa a volta
                // com esses sensores, os dados bastam e a culpa é do cérebro.
                if PILOTO_SENSOR.load(Ordering::Relaxed) != 0.0 {
                    let g = PILOTO_SENSOR.load(Ordering::Relaxed);
                    let (steer, thr, brk) = crate::pilots::piloto_sensorial(
                        g, px, pz, fx, fz, perp_x, perp_z, speed, fwd_dist, &voxel_at,
                    );
                    states[i].sensor_steer = steer;
                    states[i].sensor_thr = thr;
                    states[i].sensor_brk = brk;
                }

                // Fan-ray para o piloto fantasma (pilots.rs): 7 direções
                // (frente + ±15°/30°/45°). Calculado aqui onde `voxel_at` está vivo;
                // consumido no bloco do piloto. A curva aparece como parede diagonal
                // ANTES de aparecer frontalmente — o fan detecta a curva antes do frontal
                // puro.
                if PILOTO_GANHO.load(Ordering::Relaxed) != 0.0 {
                    states[i].phantom_d_min =
                        crate::pilots::fan_ray_d_min(px, pz, fx, fz, &voxel_at);
                }

                race_fwd_dist.push(fwd_dist);
                race_speed.push(speed);
                if fused {
                    // gputick S3: the reverse state machine runs on the GPU (`race_reverse`),
                    // which also writes temporal slot 32; the host state is updated from
                    // the readback before the life loop, as before.
                } else if reverse_controller_v2() {
                    let step = step_v2(
                        ReverseState {
                            remaining_s: states[i].reverse_timer,
                            post_lockout_s: states[i].post_reverse_lockout,
                            failures: states[i].re_falhas as u32,
                            since_exit_s: states[i].re_desde_saida,
                        },
                        ReverseInput {
                            dt_s: dt,
                            forward_distance_m: fwd_dist,
                            speed_mps: speed,
                            stagnation_ticks: states[i].stagnation_ticks,
                        },
                    );
                    states[i].reverse_timer = step.state.remaining_s;
                    states[i].post_reverse_lockout = step.state.post_lockout_s;
                    states[i].re_falhas = step.state.failures.min(u8::MAX as u32) as u8;
                    states[i].re_desde_saida = step.state.since_exit_s;
                    if step.reset_stagnation {
                        states[i].stagnation_ticks = 0;
                    }
                } else {
                    // Historical controller kept byte-for-byte as the default arm.
                    if states[i].post_reverse_lockout > 0.0 {
                        states[i].post_reverse_lockout =
                            (states[i].post_reverse_lockout - dt).max(0.0);
                    }

                    // Reverse trigger: front wall <4m AND low speed AND stagnant AND no lockout.
                    {
                        let rev = states[i].reverse_timer;
                        let stag = states[i].stagnation_ticks;
                        let lockout = states[i].post_reverse_lockout;
                        if rev <= 0.0
                            && lockout <= 0.0
                            && fwd_dist < revcfg::TRIGGER_DIST_M
                            && speed < revcfg::TRIGGER_SPEED_MAX_MS
                            && stag > revcfg::STAGNATION_TICKS
                        {
                            if states[i].re_desde_saida < 5.0 {
                                states[i].re_falhas = states[i].re_falhas.saturating_add(1);
                            } else {
                                states[i].re_falhas = 0;
                            }
                            let escala = 1.0 + (states[i].re_falhas.min(4) as f32) * 0.75;
                            states[i].reverse_timer = revcfg::MIN_DURATION_S * escala;
                            states[i].stagnation_ticks = 0;
                        }
                        states[i].re_desde_saida += dt;
                    }
                    // Decrement and exit from reverse.
                    {
                        let rev = states[i].reverse_timer;
                        if rev > 0.0 {
                            let nr = rev - dt;
                            if fwd_dist > revcfg::EXIT_CLEAR_M || nr > revcfg::MAX_DURATION_S {
                                states[i].reverse_timer = 0.0;
                                states[i].re_desde_saida = 0.0;
                                states[i].post_reverse_lockout = revcfg::POST_LOCKOUT_S;
                            } else {
                                states[i].reverse_timer = nr.max(0.0);
                            }
                        }
                    }
                }

                // Only slot 0 (reverse timer) is populated on this path. The digest
                // maintains its own extra buffer; its recurrent state is NOT part of
                // the 192-channel native input. These zero slots preserve the shared
                // update_extra_temporal API used by other executables.
                let mut val = [0.0f32; 17];
                val[0] = states[i].reverse_timer;
                extra.push(val);
            }
            host_slots.put_extra(&extra[..n_prep]);
            if let Some(t) = t_prep_extra {
                cpu_phases.push(("prep.extra", t.elapsed().as_secs_f32() * 1000.0));
            }

            // ── Extra2: slip, dopamina, dor, stress, edge (slots 49-57) ───────
            //
            // Canais reprovados pela auditoria que têm dado disponível no host:
            //   ch87  = slip angle (cross2D fwd × vel_norm) — calculado aqui da física
            //   ch124 = dor de rodopio (|av_y|>1.5 && speed<2.0) — física
            //   ch125 = estresse de proximidade O(n²) — posições dos seres
            //   ch126 = joy_tick — calculado no odômetro, tick anterior (1 tick de atraso)
            //   ch127 = joy_streak — idem
            //   ch99  = edge density linha 6 — calculado no readback anterior (1 tick atraso)
            //   ch100 = edge density linha 7 — idem
            //   ch121 = steer_mem (phys.steer) — física
            //   ch122 = brake_mem (phys.brake_cmd) — física
            //
            // Os literais acima são travados em tempo de compilação contra o registro
            // único `Channel` (src/perception/channels.rs) — a primeira versão desse
            // registro tinha ch124-127 TROCADOS (Spinning/CompStress/JoyTick/JoyStreak
            // em ordem errada) e só foi pega porque a ordem aqui embaixo (extra2.push)
            // é a fonte real. Se alguém reordenar `extra2.push([...])` sem atualizar os
            // comentários `[N] → chXXX`, esses `assert!` continuam vendo o Channel certo
            // (eles não leem a ordem do array, só travam os literais desta lista de
            // comentários contra o enum) — a defesa real contra reordenar o push está
            // no teste de runtime `--auditar-visao`, que mede variância por índice.
            const _: () = {
                assert!(Channel::SlipAngle.index() == 87, "ch87 = slip_angle");
                assert!(Channel::JoyTick.index() == 126, "ch126 = joy_tick");
                assert!(Channel::JoyStreak.index() == 127, "ch127 = joy_streak");
                assert!(
                    Channel::Spinning.index() == 124,
                    "ch124 = is_spinning (dor de rodopio)"
                );
                assert!(
                    Channel::CompStress.index() == 125,
                    "ch125 = comp_stress (proximidade)"
                );
                assert!(Channel::EdgeRow6.index() == 99, "ch99  = edge_row6");
                assert!(Channel::EdgeRow7.index() == 100, "ch100 = edge_row7");
                assert!(Channel::SteerMem.index() == 121, "ch121 = steer_mem");
                assert!(Channel::BrakeMem.index() == 122, "ch122 = brake_mem");
            };
            let t_prep_extra2 = prints_this_tick.then(std::time::Instant::now);
            {
                // Posições para comp_stress O(n²): 2304 pares para n=48, irrelevante.
                let positions: Vec<[f32; 2]> = (0..n_prep)
                    .map(|i| [states[i].phys.pos[0], states[i].phys.pos[2]])
                    .collect();
                let forwards: Vec<[f32; 2]> = (0..n_prep)
                    .map(|i| [states[i].phys.fwd[0], states[i].phys.fwd[2]])
                    .collect();
                let social_sensors = social_sensors_on();

                let mut extra2: Vec<[f32; 9]> = Vec::with_capacity(n);
                for i in 0..n_prep {
                    let p = &states[i].phys;
                    let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();

                    // slip_signal: cross product 2D entre forward e vel normalize.
                    // Mesma fórmula de motor.rs:1607-1613. Positivo = drift à direita.
                    let slip_signal = if speed > 1.0 {
                        let inv_s = 1.0 / speed;
                        let vx = p.vel[0] * inv_s;
                        let vz = p.vel[2] * inv_s;
                        // f × v: fwd_x*vel_z - fwd_z*vel_x
                        p.fwd[0] * vz - p.fwd[2] * vx
                    } else {
                        0.0
                    };

                    // is_spinning: |av_y| > 1.5 rad/s E speed < 2.0 m/s (motor.rs:1383).
                    let is_spinning = if p.av_y.abs() > 1.5 && speed < 2.0 {
                        1.0f32
                    } else {
                        0.0
                    };

                    // comp_stress O(n²): distância ao ser mais próximo em raio 20 m à frente.
                    // motor.rs:1359-1378: 0=líder (ou ninguém perto), 0.5=meio pelotão, 1.0=alguém <20m.
                    //
                    // BUG encontrado e corrigido (2026-08-14, FASE CANAIS): a versão anterior
                    // usava `if i > 0 {0.5} else {0.0}` como piso — um artefato do ÍNDICE do
                    // ser (o ser 0 sempre partia de 0.0, todos os outros de 0.5), sem relação
                    // com proximidade real. Como a auditoria de visão rastreia UM ser vivo ao
                    // longo do tempo (tipicamente o de índice mais baixo), esse ser lia
                    // comp_stress preso em {0.0, 1.0} — nunca 0.5 — e o canal parecia
                    // CONSTANTE sempre que ninguém chegava a <20m dele (o caso comum numa
                    // população espalhada), mesmo com o dado corretamente "alimentado". Agora
                    // o piso 0.5 depende de proximidade FÍSICA (alguém em até 40m, à frente ou
                    // não) — igual para todos os seres, sem depender de posição no array.
                    // 0.0 by default so every genome is evaluated independently.
                    // 0.5/1.0 proximity levels are available only in a social world.
                    let comp_stress = competitive_stress(&positions, &forwards, i, social_sensors);

                    extra2.push([
                        slip_signal.clamp(-1.0, 1.0), // [0] → ch87
                        states[i].joy_tick,           // [1] → ch126
                        states[i].joy_streak / 5.0,   // [2] → ch127 (normalizado)
                        is_spinning,                  // [3] → ch124
                        comp_stress,                  // [4] → ch125
                        states[i].edge_row6,          // [5] → ch99 (tick anterior)
                        states[i].edge_row7,          // [6] → ch100 (tick anterior)
                        p.steer.clamp(-1.0, 1.0),     // [7] → ch121
                        p.brake_cmd.clamp(0.0, 1.0),  // [8] → ch122
                    ]);
                }
                host_slots.put_extra2(&extra2[..n_prep]);
                if let Some(t) = t_prep_extra2 {
                    cpu_phases.push(("prep.extra2", t.elapsed().as_secs_f32() * 1000.0));
                }
            }
        }

        // ── Encoder único ─────────────────────────────────────────────────────
        // `prep.encoder_setup`: not a per-being pass -- it is the remainder of the
        // prep region (command encoder + retina uniform buffer creation) that runs
        // AFTER the last per-being loop and BEFORE `rec.cpu_prep` closes. Without it
        // the `prep.*` rows would fall short of `rec.cpu_prep` by exactly this much,
        // which is the unmeasured-remainder failure mode this task exists to close.
        let t_prep_encoder_setup = prints_this_tick.then(std::time::Instant::now);
        if !s5 {
            self.percept.stage_host_slots(&self.queue, &host_slots);
        }
        // gputick S5 compare mode keeps the host slot words to compare after the readback.
        let host_slot_words: Vec<u32> = if s5 && self.cmp_tick {
            host_slots.finish().to_vec()
        } else {
            Vec::new()
        };
        // gputick S5c compare mode: host poses (retina then perception, 8 words each).
        let host_pose_words: Vec<u32> = if s5 && self.cmp_tick {
            let mut w: Vec<u32> = bytemuck::cast_slice(&pose_raw[..]).to_vec();
            w.extend_from_slice(bytemuck::cast_slice(&poses_percept[..n_prep]));
            w
        } else {
            Vec::new()
        };
        let host_race_in_words: Vec<u32> = Vec::new();
        // modsplit: `drop(host_slots)` stood here; the rows now live in `PosesDistances` and are freed
        // with it at the end of the tick (plain Vecs, no Drop side effect).
        // ── gputick S3: host inputs of the GPU action stage + physics records ─────
        ReverseCfc { host_pose_words, host_race_in_words, host_slot_words, t_prep_encoder_setup }
    }
}

