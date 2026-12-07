//! The tick's command encoder: host inputs of the GPU action stage and physics records (fused path),
//! retina / perception / digest dispatch, fly map, native or modular brain, slow brain, the single
//! submission and the readback. Moved verbatim (modsplit step 11).

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use universe::gpu::physics::PhysicsStateGpu;

impl GpuCtx {
    /// gputick S4 host inputs of the fused path: life loop (f64 head), impact damage and the post-tick
    /// chain request (body records, track/portal parameters).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_body_inputs(&mut self, s5: bool, states: &mut Vec<BeingState>, n: usize, dt: f32) {
        // modsplit: `off` was defined in the S3 half of this block (now `fused_race_inputs`); the
        // same pure closure, repeated here.
        let off = |field: usize| (field / 4) as u32;
        // ── gputick S4: life loop, impact damage and the post-tick chain ──────
        use universe::gpu::race_action::{
            BodyIn, BodyParams, F64_HEAD, F64_STRIDE, RaceBodyGpu, f64head, f64slot,
        };
        if self.race_body.is_none() {
            self.race_body = Some(RaceBodyGpu::new(
                self.device.clone(),
                self.queue.clone(),
                self.capacity,
            ));
        }
        let chain = self.chain_request.take();
        let mut body_in: Vec<BodyIn> = Vec::with_capacity(n);
        let mut f64s: Vec<f64> = vec![0.0; F64_HEAD + n * F64_STRIDE];
        f64s[f64head::WALL_DRAIN] = WALL_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
        f64s[f64head::STAG_DRAIN] = STAG_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
        if let Some(c) = chain.as_ref() {
            f64s[f64head::LIFE_CAP] = c.life_cap;
            f64s[f64head::HOLE_DRAIN] = c.hole_drain;
            f64s[f64head::GANHO] = c.ganho;
        }
        for i in 0..n {
            let st = &states[i];
            let fiacao = self.fiacao_custo.get(i.min(self.fiacao_custo.len().max(1) - 1));
            let sensor = self.sensor_cost.get(i.min(self.sensor_cost.len().max(1) - 1));
            let mut b = BodyIn {
                flags: (fiacao.is_some() as u32) | ((sensor.is_some() as u32) << 1),
                fiacao: fiacao.copied().unwrap_or(0.0),
                sensor: sensor.copied().unwrap_or(0.0),
                hole_cooldown: st.hole_cooldown_ticks,
                ..Default::default()
            };
            let fb = F64_HEAD + i * F64_STRIDE;
            f64s[fb + f64slot::LIFE] = st.life_left;
            f64s[fb + f64slot::FUEL] = st.fuel;
            f64s[fb + f64slot::ENGINE_COST] = universe::gpu::body::fuel_load_scale(&st.phys);
            f64s[fb + f64slot::COLLISION] = st.collision_energy_j;
            f64s[fb + f64slot::FUEL_CAPACITY] = st.fuel_capacity;
            if let Some(c) = chain.as_ref() {
                b.prog_prev = c.prog_prev[i];
                b.checkpoint = c.checkpoint[i];
                b.voltas = c.voltas[i];
                f64s[fb + f64slot::PROG_ACUM] = c.prog_acum[i];
                f64s[fb + f64slot::BEST] = c.best[i];
                // gputick S5 chain extras (odometer, joy, centering).
                b.pos_prev_x = c.pos_prev[i][0];
                b.pos_prev_z = c.pos_prev[i][1];
                f64s[fb + f64slot::DIST_ACUM] = c.dist_acum[i];
            }
            b.wp_near = st.wp_near as u32;
            b.joy_tick = st.joy_tick;
            b.joy_streak = st.joy_streak;
            f64s[fb + f64slot::CENTER_PROG] = st.center_prog;
            body_in.push(b);
        }
        let out_off = |field: usize| (field / 4) as u32;
        use universe::gpu::physics::PhysicsOutputGpu as Po;
        let (track, nwp, npor, ld, start, portal) = match chain.as_ref() {
            Some(c) => (
                self.chain_track.clone(),
                self.chain_n_waypoints,
                self.chain_n_portals,
                c.lap_dist,
                self.chain_start_progress,
                c.portal_mode,
            ),
            None => (Vec::new(), 0, 0, 1.0, 0.0, false),
        };
        let bparams = BodyParams {
            n_beings: n as u32,
            zero_bits: 0,
            phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
            off_throttle: off(std::mem::offset_of!(PhysicsStateGpu, throttle)),
            out_stride_words: (std::mem::size_of::<Po>() / 4) as u32,
            off_out_pos_x: out_off(std::mem::offset_of!(Po, pos)),
            off_out_pos_z: out_off(std::mem::offset_of!(Po, pos)) + 2,
            off_out_impulse: out_off(std::mem::offset_of!(Po, _pad_lat)),
            off_out_energy: out_off(std::mem::offset_of!(Po, _pad_eng)),
            digest_stride: universe::gpu::retina_digest::EXTRA_OUT_STRIDE as u32,
            fuel_on: FUEL_ON.load(Ordering::Relaxed) as u32,
            contact_metrics: self.collect_contact_metrics as u32,
            chain_on: chain.is_some() as u32,
            portal_mode: portal as u32,
            n_portals: npor,
            n_waypoints: nwp,
            off_arcs: 2 * nwp,
            off_portals: 3 * nwp,
            grid_size: self.grid_size_cpu,
            setor_paga: SETOR_PAGA.load(Ordering::Relaxed) as u32,
            refuel_laps: REFUEL_LAPS.load(Ordering::Relaxed),
            life_earn_on: (LIFE_EARN.load(Ordering::Relaxed) > 0.0) as u32,
            hole_cooldown_ticks: crate::survival::HOLE_DAMAGE_COOLDOWN_TICKS,
            n_checkpoints: N_CHECKPOINTS,
            custo_rpm: CUSTO_RPM.load(Ordering::Relaxed),
            wall_near_m: WALL_NEAR_M,
            damage_scale: DANO_ESCALA.load(Ordering::Relaxed),
            lap_dist: ld,
            start_progress: start,
            cell_size: self.cell_size_cpu,
            s5_yaw: s5 as u32,
            s5_chain: (s5 && chain.is_some()) as u32,
            centro_simetrico: chain.as_ref().is_some_and(|c| c.centro_simetrico) as u32,
            off_out_fwd: out_off(std::mem::offset_of!(Po, fwd)),
            off_out_lat: out_off(std::mem::offset_of!(Po, lat)),
            off_out_av_y: out_off(std::mem::offset_of!(Po, av_y)),
            dt,
            half_track: chain.as_ref().map_or(1.0, |c| c.half_track),
            _pad0: 0,
            _pad1: 0,
        };
        self.race_body
            .as_mut()
            .unwrap()
            .upload(&bparams, &body_in, &f64s, &track);
        self.chain_active = chain;
        if s5 {
            use universe::gpu::race_action::{RaceSenseGpu, SenseIn, SenseParams};
            if self.race_sense.is_none() {
                self.race_sense = Some(RaceSenseGpu::new(
                    self.device.clone(),
                    self.queue.clone(),
                    self.capacity,
                ));
            }
            let sin: Vec<SenseIn> = (0..n)
                .map(|i| {
                    let h = self.sensor_curve_ranges.get(i).copied().unwrap_or([40.0, 70.0, 120.0]);
                    SenseIn {
                        joy_tick: states[i].joy_tick,
                        joy_streak: states[i].joy_streak,
                        edge6: states[i].edge_row6,
                        edge7: states[i].edge_row7,
                        h0: h[0],
                        h1: h[1],
                        h2: h[2],
                        _p0: 0,
                    }
                })
                .collect();
            let rl = &self.racing_line;
            let mut line: Vec<f32> = Vec::with_capacity(rl.points.len() * 5);
            for q in &rl.points {
                line.push(q.x);
                line.push(q.y);
            }
            for q in &rl.tangents {
                line.push(q.x);
                line.push(q.y);
            }
            line.extend_from_slice(&rl.arc);
            let po = |field: usize| (field / 4) as u32;
            use PhysicsStateGpu as Ps;
            let sp = SenseParams {
                n_beings: n as u32,
                phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
                temporal_stride: universe::gpu::perception::TEMPORAL_STRIDE as u32,
                grid_size: self.grid_size_cpu,
                n_points: rl.points.len() as u32,
                life_cap: life_cap().max(1) as u32,
                body_on: body_channels_on() as u32,
                fuel_tank_on: (FUEL_TANK.load(Ordering::Relaxed) > 0.0) as u32,
                continuous: continuous_wall_probes() as u32,
                zero_bits: 0,
                g_mu_bits: (0.9f32 * 9.81f32).to_bits(),
                _q2: 0,
                cell_size: self.cell_size_cpu,
                half_width: rl.half_width.max(1.0),
                total_len: rl.total_len,
                line_half_width: rl.half_width,
                off_pos: po(std::mem::offset_of!(Ps, pos)),
                off_fwd: po(std::mem::offset_of!(Ps, fwd)),
                off_lat: po(std::mem::offset_of!(Ps, lat)),
                off_vel: po(std::mem::offset_of!(Ps, vel)),
                off_av_y: po(std::mem::offset_of!(Ps, av_y)),
                off_wheels: po(std::mem::offset_of!(Ps, wheels)),
                off_rpm: po(std::mem::offset_of!(Ps, current_rpm)),
                off_max_rpm: po(std::mem::offset_of!(Ps, max_rpm)),
                off_gear: po(std::mem::offset_of!(Ps, current_gear)),
                off_steer: po(std::mem::offset_of!(Ps, steer)),
                off_brake: po(std::mem::offset_of!(Ps, brake_cmd)),
                off_engine_temp: po(std::mem::offset_of!(Ps, engine_temp)),
            };
            self.race_sense.as_mut().unwrap().upload(&sp, &sin, &line);
        }
    }
}

impl GpuCtx {
    /// gputick S3 host inputs of the fused path: the GPU action stage inputs (RaceIn, KAN knots,
    /// RaceParams) and the physics input records. `Err(false)` ends the tick (physics write failed).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_race_inputs(&mut self, s5: bool, race_fwd_dist: &mut Vec<f32>, race_speed: &mut Vec<f32>, host_race_in_words: &mut Vec<u32>, states: &mut Vec<BeingState>, n: usize, dt: f32, kan_knots: &[[f32; KAN_OUT_KNOTS]; 3], fused_phys: &mut Vec<PhysicsStateGpu>) -> Result<(), bool> {
        use universe::gpu::race_action::{KNOTS_PER_BEING, RaceActionGpu, RaceIn, RaceParams};
        use universe::config::iara::reverse_maneuver as revcfg;
        if self.race.is_none() {
            let cap = self.capacity;
            let bytes = (cap
                * (std::mem::size_of::<universe::gpu::physics::PhysicsOutputGpu>()
                    + universe::gpu::retina_digest::EXTRA_OUT_STRIDE * 4
                    + std::mem::size_of::<universe::gpu::race_action::RaceOut>()
                    + 3 * 4
                    + 32
                    + std::mem::size_of::<universe::gpu::race_action::BodyOut>()
                    + 16
                    + universe::gpu::race_action::F64_STRIDE * 8)
                + 8
                + universe::gpu::race_action::F64_HEAD * 8) as u64;
            self.race = Some(RaceActionGpu::new(
                self.device.clone(),
                self.queue.clone(),
                cap,
                bytes,
            ));
        }
        let contact = self.driving_diagnostics.is_some()
            || self.collect_contact_metrics
            || self.brain.lifetime_enabled();
        let mut inputs: Vec<RaceIn> = Vec::with_capacity(n);
        let mut knots: Vec<f32> = Vec::with_capacity(n * KNOTS_PER_BEING);
        fused_phys.reserve(n);
        for i in 0..n {
            let st = &states[i];
            // gputick S4: the life loop runs on the GPU (`race_body.wgsl` `race_life`);
            // no speculative alive gate any more.
            let alive_mask = 0u32;
            let rpm_frac = st.phys.current_rpm / st.phys.max_rpm.max(1.0);
            let rpm_high = rpm_frac > 0.9;
            let rpm_excess = if rpm_high {
                ((rpm_frac - 0.9) / 0.1).min(1.5)
            } else {
                0.0
            };
            inputs.push(RaceIn {
                alive_mask,
                prev_steer: st.prev_steer,
                speed: race_speed.get(i).copied().unwrap_or(0.0),
                rpm_excess,
                rpm_high: rpm_high as u32,
                wall_close: (st.dist_wall_f.min(st.dist_wall_l.min(st.dist_wall_r)) < 3.0)
                    as u32,
                dano: st.dano,
                shift_cooldown: st.shift_cooldown,
                shift_up_prev: st.shift_up_prev,
                shift_down_prev: st.shift_down_prev,
                rpm: st.phys.current_rpm,
                max_rpm1: st.phys.max_rpm.max(1.0),
                rev_remaining: st.reverse_timer,
                rev_lockout: st.post_reverse_lockout,
                rev_failures: st.re_falhas as u32,
                rev_since: st.re_desde_saida,
                fwd_dist: race_fwd_dist.get(i).copied().unwrap_or(0.0),
                stagnation: st.stagnation_ticks,
                _p0: 0,
                _p1: 0,
            });
            let head = self.per_being_heads.get(i).unwrap_or(kan_knots);
            for row in head.iter() {
                knots.extend_from_slice(row);
            }
            let mut s = st.phys;
            s.dt = dt;
            if contact {
                s.config_flags |= universe::gpu::physics::CONTACT_DIAGNOSTICS_FLAG;
            }
            fused_phys.push(s);
        }
        let off = |field: usize| (field / 4) as u32;
        let params = RaceParams {
            n_beings: n as u32,
            zero_bits: 0,
            intent_stride: if self.modular.is_some() {
                4
            } else {
                universe::gpu::brain::INTENT_DIM as u32
            },
            intent_has_shift: self.modular.is_none() as u32,
            slow_on: (self.modular.is_none() && !slow_ablated()) as u32,
            head_linear: motor_head_linear() as u32,
            arb_signed: throttle_arbitration_signed() as u32,
            reverse_v2: reverse_controller_v2() as u32,
            gearbox_mode: CAMBIO_MODO.load(Ordering::Relaxed),
            gear_ceiling: CAMBIO_TETO.load(Ordering::Relaxed),
            phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
            off_throttle: off(std::mem::offset_of!(PhysicsStateGpu, throttle)),
            off_brake: off(std::mem::offset_of!(PhysicsStateGpu, brake_cmd)),
            off_steer: off(std::mem::offset_of!(PhysicsStateGpu, steer)),
            off_gear: off(std::mem::offset_of!(PhysicsStateGpu, current_gear)),
            temporal_stride: universe::gpu::perception::TEMPORAL_STRIDE as u32,
            dt,
            steer_alpha: STEER_ALPHA.load(Ordering::Relaxed),
            slow_steer_auth: SLOW_STEER_AUTH.load(Ordering::Relaxed),
            damage_scale: DANO_ESCALA.load(Ordering::Relaxed),
            hip_zero: 0.0,
            wall_near_m: WALL_NEAR_M,
            rev_trigger_dist: revcfg::TRIGGER_DIST_M,
            rev_trigger_speed: revcfg::TRIGGER_SPEED_MAX_MS,
            rev_min_duration: revcfg::MIN_DURATION_S,
            rev_max_duration: revcfg::MAX_DURATION_S,
            rev_exit_clear: revcfg::EXIT_CLEAR_M,
            rev_post_lockout: revcfg::POST_LOCKOUT_S,
            rev_pedal: revcfg::PEDAL,
            rev_stag_ticks: revcfg::STAGNATION_TICKS,
            digest_stride: universe::gpu::retina_digest::EXTRA_OUT_STRIDE as u32,
            _pad0: 0,
        };
        self.race
            .as_mut()
            .unwrap()
            .upload(&params, &inputs, &knots);
        if s5 && self.cmp_tick {
            *host_race_in_words = bytemuck::cast_slice(&inputs[..]).to_vec();
        }
        if !self.phys_gpu.write_input(&fused_phys) {
            return Err(false);
        }
        Ok(())
    }
}

/// What `GpuCtx::encode_vision` hands to the rest of the tick.
pub(crate) struct EncodeVision {
    pub(crate) enc: wgpu::CommandEncoder,
    pub(crate) extra_bytes: u64,
    pub(crate) fused_phys: Vec<universe::gpu::physics::PhysicsStateGpu>,
    pub(crate) t_rec_gpu: Option<std::time::Instant>,
    pub(crate) visual_alive: Vec<bool>,
    pub(crate) visual_sample: Option<u64>,
}

impl GpuCtx {
    /// Fused-path host inputs, the single command encoder, retina parameters and bind group, retina,
    /// perception, visual telemetry and retina-digest dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_vision(&mut self, cx_start: &mut TickStart, cx_poses_and_distances: &mut PosesDistances, cx_reverse_and_cfc: &mut ReverseCfc, states: &mut Vec<BeingState>, n: usize, dt: f32, kan_knots: &[[f32; KAN_OUT_KNOTS]; 3]) -> Result<EncodeVision, bool> {
        let TickStart { ref mut cpu_phases, fused, prints_this_tick, s5, tick_t0, .. } = *cx_start;
        let PosesDistances { ref poses_percept, ref mut race_fwd_dist, ref mut race_speed, .. } = *cx_poses_and_distances;
        let ReverseCfc { ref mut host_race_in_words, t_prep_encoder_setup, .. } = *cx_reverse_and_cfc;
        let mut fused_phys: Vec<PhysicsStateGpu> = Vec::new();
        if fused {
            if let Err(r) = self.fused_race_inputs(s5, &mut *race_fwd_dist, &mut *race_speed, &mut *host_race_in_words, states, n, dt, kan_knots, &mut fused_phys) { return Err(r); }
            self.fused_body_inputs(s5, states, n, dt);
        }
        // gputick S1: the wave copy into the perception staging buffer is only
        // needed on ticks where `read_after_submit` maps it.
        self.percept
            .set_wave_readback(AUDITAR.load(Ordering::Relaxed) || self.wave_writer.is_some());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("evolve-tick"),
            });
        if prints_this_tick {
            if let Some(t) = self.timer.as_mut() {
                t.begin_frame();
            }
        }
        // Host slots → buf_temporal, before any pass that reads the temporal state.
        self.percept
            .encode_host_scatter(&mut enc, &self.device, if s5 { 0 } else { n });
        if s5 {
            let sb = universe::gpu::race_action::SenseBindings {
                phys: self.phys_gpu.input_buffer(),
                grid: &self.buf_grid,
                f64s: &self.race_body.as_ref().unwrap().buf_f64,
                race_in: self.race.as_ref().unwrap().in_buffer(),
                temporal: self.percept.temporal_buffer(),
                poses_retina: &self.buf_poses_retina,
                poses_percept: self.percept.poses_buffer(),
            };
            self.race_sense.as_mut().unwrap().encode(&mut enc, n, &sb);
        }
        if fused {
            // Reverse state machine: after the scatter (it overwrites slot 32), before
            // the temporal perception pass that reads it.
            let bindings = universe::gpu::race_action::RaceBindings {
                intents: if let Some(m) = self.modular.as_ref() {
                    m.out_buffer()
                } else {
                    self.brain.buf_intent()
                },
                slow_out: self.slow.output_buffer(),
                digest: self.retina_digest.extra_out_buffer(),
                phys_in: self.phys_gpu.input_buffer(),
                mem0: self.percept.mem0_buffer(),
                temporal: self.percept.temporal_buffer(),
            };
            self.race
                .as_mut()
                .unwrap()
                .encode_reverse(&mut enc, n, &bindings);
        }

        // Retina.
        let mut pitches_arr = [[0.0f32; 4]; 4];
        for row in 0..RETINA_ROWS {
            pitches_arr[row / 4][row % 4] = pitch(row);
        }
        let retina_params = RetinaParamsGpu {
            grid_size: self.grid_size,
            n_beings: n as u32,
            cell_size: self.cell_size,
            fov_half: (universe::visao::fov_deg() / 2.0).to_radians(),
            pitches: pitches_arr,
            // `--retina-beings` (docs/RETINA-BEINGS.md §2, `statics::RETINA_BEINGS_ON`):
            // off by default, so a run that does not ask for it takes exactly the DDA-only
            // path the kernel had before this field existed.
            beings_on: retina_beings_on() as u32,
            _pad0: universe::visao::road_view_enabled() as u32,
            _pad1: 0,
            _pad2: 0,
        };
        // gputick S1: uniform + bind group rebuilt when the params bytes or any bound
        // buffer change.
        let rp_key: Vec<u8> = bytemuck::bytes_of(&retina_params).to_vec();
        let rp_bufs = [
            self.buf_grid.clone(),
            self.buf_poses_retina.clone(),
            self.buf_retina_out.clone(),
        ];
        let rp_hit =
            matches!(&self.retina_bg_cache, Some((k, b, _)) if *k == rp_key && *b == rp_bufs);
        if let Some(t) = t_prep_encoder_setup {
            cpu_phases.push(("prep.encoder_setup", t.elapsed().as_secs_f32() * 1000.0));
        }
        if let (Some(t0), true) = (tick_t0, prints_this_tick) {
            // Everything before the first GPU call: per-being Rust loops building the
            // sensory extras, plus their uploads. Split out from `cpu.record` because
            // "the CPU spends 7 ms recording commands" and "the CPU spends 7 ms
            // computing per-being inputs" call for opposite fixes.
            cpu_phases.push(("rec.cpu_prep", t0.elapsed().as_secs_f32() * 1000.0));
        }
        let t_rec_gpu = prints_this_tick.then(std::time::Instant::now);
        if !rp_hit {
        let buf_rp = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("evolve-rp"),
                contents: bytemuck::bytes_of(&retina_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout_retina,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf_rp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.buf_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.buf_poses_retina.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.buf_retina_out.as_entire_binding(),
                },
            ],
        });
        self.retina_bg_cache = Some((rp_key, rp_bufs, bg));
        }
        let bg_retina = self.retina_bg_cache.as_ref().unwrap().2.clone();

        // Bracketed with `mark_begin`/`mark_end` rather than `scope`: `write_timestamp`
        // is called from here, where `&mut enc` is already in hand, instead of inside
        // `begin_compute_pass` — see `timing.rs` for why (this label also folds in
        // `copy_retina_prev`'s buffer copy, which runs just before the pass).
        let t_retina = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "retina"))
        } else {
            None
        };
        self.percept
            .copy_retina_prev(&mut enc, &self.buf_retina_out);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("evolve-retina-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_retina);
            pass.set_bind_group(0, &bg_retina, &[]);
            let total = (n * RETINA_TOTAL) as u32;
            pass.dispatch_workgroups(total.div_ceil(64), 1, 1);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_retina);
        }

        let visual_sample = self.visual_telemetry.as_mut().and_then(|t| t.sample_tick());
        let visual_alive: Vec<bool> = if visual_sample.is_some() {
            states.iter().map(|s| s.life_left > 0.0).collect()
        } else {
            Vec::new()
        };
        if visual_sample.is_some() {
            self.visual_telemetry.as_ref().unwrap().gpu.dispatch(
                &self.device,
                &mut enc,
                &self.buf_retina_out,
                &self.buf_poses_retina,
                n,
            );
        }

        // Percepção.
        let t_percept = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "perception"))
        } else {
            None
        };
        if s5 {
            // gputick S5: poses already written by `race_sense`.
            self.percept
                .bind_and_dispatch_gpu_poses(&mut enc, &self.device, n, &self.buf_retina_out);
        } else {
            self.percept.bind_and_dispatch(
                &mut enc,
                &self.device,
                &self.queue,
                &poses_percept[..n],
                &self.buf_retina_out,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_percept);
        }

        // CfC de percepção + min_wall_ahead + edge_row6/7 — TUDO na GPU agora.
        //
        // Roda DEPOIS de `percept.bind_and_dispatch` (que zera `buf_output` antes de
        // escrever os canais espaciais/temporais) porque este kernel escreve ch192-207
        // no MESMO `buf_output` via atomicOr — escrever antes do clear perderia esses
        // canais. Roda ANTES do cérebro, para que `brain.bind_and_dispatch` já veja
        // ch192-207 preenchidos. Substitui o antigo readback de 340 KB/tick (retina
        // inteira) + laço Rust — ver `gpu::retina_digest` para o antes/depois completo.
        let t_digest = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "retina_digest"))
        } else {
            None
        };
        let extra_bytes = self.retina_digest.bind_and_dispatch(
            &mut enc,
            &self.device,
            &self.queue,
            n,
            &self.buf_retina_out,
            self.percept.buf_output(),
        );
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_digest);
        }

        if let (Some(organism), Some(taxi)) = (&self.organism, &self.taxi) {
            taxi.encode_senses(
                &self.device,
                &mut enc,
                &organism.buf_state,
                self.phys_gpu.input_buffer(),
                self.percept.buf_output(),
                n,
            );
        }

        Ok(EncodeVision { enc, extra_bytes, fused_phys, t_rec_gpu, visual_alive, visual_sample })
    }
}

/// What `GpuCtx::encode_brain` hands to the rest of the tick.
pub(crate) struct EncodeBrain {
    pub(crate) brain_fires: bool,
    pub(crate) diagnostic_sample: bool,
    pub(crate) fresh_neural_sample: bool,
    pub(crate) legacy_slow: bool,
    pub(crate) observed_being: Option<usize>,
}

impl GpuCtx {
    /// Fly map (rate / spiking) dispatch, brain tick counter, observed being, lifetime plasticity,
    /// modular or native brain, slow brain gather + dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_brain(&mut self, cx_start: &mut TickStart, cx_encode_vision: &mut EncodeVision, states: &mut Vec<BeingState>, n: usize, dt: f32, tick_idx: usize) -> EncodeBrain {
        let TickStart { prints_this_tick, trace_sample, .. } = *cx_start;
        let EncodeVision { ref mut enc, .. } = *cx_encode_vision;
        // ── FLY MAP (docs/FLY-MAP-BRAIN.md §4) ─────────────────────────────────
        //
        // Runs HERE for the same reason the slow brain's gather does: the sensory wave it
        // reads (`percept.buf_output()`) is only complete after `perception` and
        // `retina_digest` have written it, and it has to be read before this encoder is
        // submitted. It neither reads nor writes anything the fast brain touches, so the
        // two are independent within the encoder; the order between them is not
        // load-bearing, unlike the three orderings listed in `src/gpu/CLAUDE.md`.
        //
        // With `--fly-map` absent this is `None` and nothing at all is recorded.
        let fly_backend = BrainBackend::from_options(self.fly.as_ref(), self.fly_spiking.as_ref());
        if !matches!(fly_backend, BrainBackend::LegacyHybrid) {
            let t_fly = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut *enc, "fly_map"))
            } else {
                None
            };
            if let Some(fly) = self.fly_spiking.as_ref() {
                // The retina is already resident in `buf_retina_out`; K1/K2/K3 remain
                // in this encoder so no CPU round trip occurs between perception and
                // the spiking readout. Motion mode is available to callers that bind
                // temporal contrast; the CLI currently selects photoreceptor mode.
                if trace_sample {
                    fly.set_debug_being(self.spiking_trace_being);
                }
            }
            fly_backend.dispatch(
                &mut *enc,
                n,
                universe::brain_interface::SensorView {
                    perception_wave: self.percept.buf_output(),
                    retina: &self.buf_retina_out,
                },
                universe::fly_map::eye_on(),
                dt,
                tick_idx as u64,
            );
            if trace_sample {
                if let Some(fly) = self.fly_spiking.as_ref() {
                    fly.set_debug_being(self.spiking_trace_being);
                    fly.record_debug_snapshot(&mut *enc, n);
                }
            }
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut *enc, t_fly);
            }
        }

        // Cérebro rápido — só dispara a cada `brain_skip` ticks.
        //
        // A percepção e a física continuam a 64 Hz: o que muda é a frequência de DECISÃO,
        // não a do mundo. Nos ticks pulados o ser age com a última intenção, exatamente
        // como um organismo cuja via motora é mais lenta que a sensorial.
        self.brain_tick = self.brain_tick.wrapping_add(1);
        // Dispara também quando ainda NÃO existe intenção anterior utilizável.
        //
        // Sem esta condição, com skip>1 os primeiros ticks devolviam `intents` vazio, a
        // guarda `intents.len() != n` abortava o tick e a geração inteira morria: medido
        // com skip=4 → 0 m, 100% de mortalidade, 0,0 s. Sem a guarda, teria sido pior —
        // o número sairia bonitinho e eu concluiria que "skip alto faz o modelo morrer",
        // quando o que morre é a execução.
        let brain_fires = !self.brain_control_direct
            && (self.brain_skip <= 1
                || self.last_intents.len() != n
                || (self.brain_tick % self.brain_skip) == 0);
        let diagnostic_sample = self
            .driving_diagnostics
            .as_ref()
            .is_some_and(|diagnostics| diagnostics.sampling(tick_idx));
        let fresh_neural_sample = diagnostic_sample && brain_fires;
        let observed_being =
            fresh_neural_sample.then(|| self.driving_diagnostics.as_ref().unwrap().selected);
        self.brain.set_observed_being(observed_being);
        if self.organism.is_none() && self.brain.lifetime_enabled() {
            self.lifetime_reward_ticks += 1;
            for (i, state) in states[..n].iter().enumerate() {
                let pain = state.phys.contact_diagnostics().energy_loss_j / 10_000.0;
                self.lifetime_reward_sum[i] += (state.learning_reward - pain).clamp(-1.0, 1.0);
            }
        }
        if brain_fires && self.modular.is_some() {
            let t_mod = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut *enc, "modular"))
            } else {
                None
            };
            self.modular
                .as_ref()
                .unwrap()
                .encode(&mut *enc, self.percept.buf_output(), n);
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut *enc, t_mod);
            }
        }
        if brain_fires && self.modular.is_none() {
            // No bracket recorded when `brain_fires` is false — an absent label reads
            // as "did not fire this tick" instead of a misleading 0.000 ms.
            let t_brain = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut *enc, "brain"))
            } else {
                None
            };
            if self.erase_fast_memory {
                self.brain.clear_fast_memory(&mut *enc, n);
            }
            if let (Some(body), Some(feedback)) = (&self.organism, &self.organism_feedback) {
                feedback.encode(
                    &self.device,
                    &mut *enc,
                    &body.buf_state,
                    self.brain.lifetime_buffer(),
                    n,
                    self.feedback_mode,
                );
            } else if self.brain.lifetime_enabled() {
                let feedback: Vec<[f32; 4]> = states[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, state)| {
                        let reward =
                            self.lifetime_reward_sum[i] / self.lifetime_reward_ticks.max(1) as f32;
                        [
                            reward,
                            (state.fuel / state.fuel_capacity.max(1e-9)).clamp(0.0, 1.0) as f32,
                            if state.life_left > 0.0 { 1.0 } else { 0.0 },
                            0.0,
                        ]
                    })
                    .collect();
                self.brain.set_lifetime_feedback(&feedback);
                self.lifetime_reward_sum.fill(0.0);
                self.lifetime_reward_ticks = 0;
            }
            self.brain.set_world_tick(tick_idx as u32);
            // gputick S1: persistent uniform + cached bind group (one brain dispatch
            // per submitted encoder on this path).
            self.brain
                .bind_and_dispatch_persistent(&mut *enc, n, dt, self.percept.buf_output());
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut *enc, t_brain);
            }
        }

        // Cérebro lento — colhe 48 canais da onda que já está na GPU e roda.
        // Encadeado no MESMO encoder: nenhum readback intermediário, nenhuma volta à CPU.
        let legacy_slow = !self.brain_control_direct && self.modular.is_none();
        let t_slow_gather = if legacy_slow && prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "slow.gather"))
        } else {
            None
        };
        if legacy_slow {
            self.slow
                .dispatch_gather(&mut *enc, self.percept.buf_output(), n);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_slow_gather);
        }
        let t_slow = if legacy_slow && prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "slow"))
        } else {
            None
        };
        if legacy_slow {
            self.slow.dispatch(&mut *enc, n, dt);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_slow);
        }

        EncodeBrain { brain_fires, diagnostic_sample, fresh_neural_sample, legacy_slow, observed_being }
    }
}

