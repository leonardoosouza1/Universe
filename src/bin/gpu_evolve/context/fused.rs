//! The fused tick path after the brain: life loop (f64), action stage, physics A/B/C, post-tick
//! chain, ONE readback and the shadow check (`finish_fused_tick`); physics results, eligibility of
//! the fused / S5 paths, the host life tick and `tick()` itself. Moved verbatim (modsplit step 10).

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use universe::gpu::physics::PhysicsOutputGpu;
#[allow(unused_imports)]
use universe::gpu::race_action::{RACE_OUT_ALIVE, RaceBindings, RaceOut};
#[allow(unused_imports)]
use universe::gpu::retina_digest::EXTRA_OUT_STRIDE;

impl GpuCtx {
    /// gputick S3: records the action stage and the physics into the tick encoder,
    /// submits ONCE, maps ONE buffer and applies the results on the host in the same
    /// order as the two-submission path (reverse → life loop → command side effects →
    /// prev_steer/stagnation → physics commit → yaw).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_fused_tick(
        &mut self,
        mut enc: wgpu::CommandEncoder,
        states: &mut Vec<BeingState>,
        mut phys_states: Vec<PhysicsStateGpu>,
        n: usize,
        dt: f32,
        prints_this_tick: bool,
        tick_t0: Option<std::time::Instant>,
        t_rec_gpu: Option<std::time::Instant>,
        mut cpu_phases: Vec<(&'static str, f32)>,
        s5: bool,
        mut cmp_host: (Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>),
    ) -> bool {
        let mut cx_fused_record = match self.fused_record(&mut enc, n, prints_this_tick) { Ok(v) => v, Err(r) => return r };
        let cx_fused_read = match self.fused_submit_and_read(&mut cx_fused_record, enc, n, prints_this_tick, tick_t0, t_rec_gpu, &mut cpu_phases, s5) { Ok(v) => v, Err(r) => return r };
        let cx_fused_apply = self.fused_apply_outputs(&mut cx_fused_record, &cx_fused_read, states, n, prints_this_tick, s5, &mut cmp_host);
        // ── modsplit: the not-yet-extracted rest of finish_fused_tick reads plain locals ──
        let FusedRecord { .. } = cx_fused_record;
        let FusedRead { .. } = cx_fused_read;
        let FusedApply { body_out, digest, f64s, life_bits, outs, race, t_host, total_gpu_ms, .. } = cx_fused_apply;
        let shadow = shadow_host_check();
        let mut shadow_life: Vec<LifeView> = Vec::new();
        if shadow {
            use universe::gpu::race_action::{F64_HEAD, F64_STRIDE, LIFE_DRY, LIFE_TICK, LIFE_WALL, f64slot};
            for i in 0..n {
                let fb = F64_HEAD + i * F64_STRIDE;
                let mut v = LifeView::of(&states[i]);
                let dry = self.life_tick(
                    i,
                    digest[i * EXTRA_OUT_STRIDE] < WALL_NEAR_M,
                    states[i].stagnation_ticks,
                    &states[i].phys,
                    &mut v,
                );
                let bits = life_bits[i];
                let t = self.shadow_tick;
                shadow_eq(t, i, "life_after_loop", f64s[fb + f64slot::LIFE_AFTER_LOOP].to_bits(), v.life_left.to_bits());
                shadow_eq(t, i, "fuel_after_loop", f64s[fb + f64slot::FUEL_AFTER_LOOP].to_bits(), v.fuel.to_bits());
                shadow_eq(t, i, "wall_tick", (bits & LIFE_WALL != 0) as u64, (v.wall_ticks != states[i].wall_ticks) as u64);
                shadow_eq(t, i, "ticks_alive", (bits & LIFE_TICK != 0) as u64, (v.ticks_alive != states[i].ticks_alive) as u64);
                shadow_eq(t, i, "dry", (bits & LIFE_DRY != 0) as u64, dry as u64);
                let alive = !(v.life_left <= 0.0);
                shadow_eq(t, i, "alive_gate", (race[i].flags & RACE_OUT_ALIVE != 0) as u64, alive as u64);
                let d4 = alive && DANO_ESCALA.load(Ordering::Relaxed) > 0.0 && v.life_left > 0.0;
                shadow_eq(t, i, "damage_gate", (race[i].flags & 2 != 0) as u64, d4 as u64);
                shadow_life.push(v);
            }
        }
        // 3. Life loop ran on the GPU (`race_life`): counters and the tank-empty event.
        //    life/fuel themselves are committed after the impact pass (step 6).
        use universe::gpu::race_action::{F64_HEAD, F64_STRIDE, LIFE_DRY, LIFE_TICK, LIFE_WALL, f64slot};
        for i in 0..n {
            let row = &digest[i * EXTRA_OUT_STRIDE..(i + 1) * EXTRA_OUT_STRIDE];
            let bits = life_bits[i];
            if bits & LIFE_WALL != 0 {
                states[i].wall_ticks += 1;
            }
            if bits & LIFE_TICK != 0 {
                states[i].ticks_alive += 1;
            }
            if bits & LIFE_DRY != 0 {
                self.tel_dry_beings += 1;
                self.lap_dry[i] = true;
            }
            states[i].edge_row6 = row[1];
            states[i].edge_row7 = row[2];
        }
        // 4. Command side effects (the GPU alive gate is the life loop's own result).
        for i in 0..n {
            let r = &race[i];
            let alive = r.flags & RACE_OUT_ALIVE != 0;
            let s = &mut phys_states[i];
            s.throttle = r.throttle;
            s.steer = r.steer;
            s.brake_cmd = r.brake;
            s.current_gear = r.gear;
            if let Err(error) = s.validate_contract() {
                eprintln!("[physics] rejected input slot {i}: {error}");
                return false;
            }
            if alive {
                states[i].shift_cooldown = r.shift_cooldown;
                states[i].shift_up_prev = r.shift_up_prev;
                states[i].shift_down_prev = r.shift_down_prev;
                let speed_now = (s.vel[0].powi(2) + s.vel[2].powi(2)).sqrt();
                if speed_now > VEL_PICO.load(Ordering::Relaxed) {
                    VEL_PICO.store(speed_now, Ordering::Relaxed);
                }
                if s.current_gear > MARCHA_PICO.load(Ordering::Relaxed) {
                    MARCHA_PICO.store(s.current_gear, Ordering::Relaxed);
                }
            }
        }
        // 5. prev_steer and stagnation (pre-physics velocity), as on the host path.
        for i in 0..n {
            if states[i].reverse_timer > 0.0 {
                states[i].prev_steer = 0.0;
            } else {
                states[i].prev_steer = phys_states[i].steer;
            }
            let speed = (phys_states[i].vel[0].powi(2) + phys_states[i].vel[2].powi(2)).sqrt();
            if speed < 1.5 {
                states[i].stagnation_ticks += 1;
            } else {
                states[i].stagnation_ticks = 0;
            }
        }
        // 6. Physics output: validate all, then apply (PhysicsGpu::step contract).
        if let Some((slot, error)) = outs[..n]
            .iter()
            .enumerate()
            .find_map(|(slot, o)| o.validate_contract().err().map(|e| (slot, e)))
        {
            eprintln!("[physics] rejected output slot {slot}: {error}");
            return false;
        }
        if s5 && (sense_compare() || shadow_host_check()) {
            // Host yaw on the same pre-yaw heading vs the GPU yaw already in `outs`.
            for i in 0..n {
                // gputick S5d (review L5): the same function the host path uses.
                let (mut f, mut l) = (phys_states[i].fwd, phys_states[i].lat);
                host_yaw_step(&mut f, &mut l, outs[i].av_y * dt);
                let h = [f[0], f[2], l[0], l[2]];
                let g = [outs[i].fwd[0], outs[i].fwd[2], outs[i].lat[0], outs[i].lat[2]];
                for k in 0..4 {
                    self.sense_compare_add_at("yaw", g[k], h[k], i, k);
                    if shadow_host_check() {
                        // gputick S5c (review M3): yaw output bits in the shadow check.
                        shadow_eq(self.shadow_tick, i, "yaw", u64::from(g[k].to_bits()), u64::from(h[k].to_bits()));
                    }
                }
            }
        }
        for i in 0..n {
            universe::gpu::physics::apply_output(&mut phys_states[i], &outs[i]);
        }
        // gputick S4: impact damage, life and fuel as the GPU left them after physics
        // (before the post-tick chain, which `main` applies at its own place).
        let contact = self.collect_contact_metrics;
        if shadow {
            // Host impact block (`apply_physics_results`) on copies.
            for i in 0..n {
                let fb = F64_HEAD + i * F64_STRIDE;
                let b = &body_out[i];
                let t = self.shadow_tick;
                let mut life = shadow_life[i].life_left;
                let mut dano = b.dano_d4;
                let mut lapd = b.lap_damage_d4;
                if contact && self.organism.is_none() {
                    let e = outs[i]._pad_eng;
                    let coll = states[i].collision_energy_j + f64::from(e.max(0.0));
                    shadow_eq(t, i, "collision_energy", f64s[fb + f64slot::COLLISION].to_bits(), coll.to_bits());
                    shadow_eq(t, i, "impact_flag", (b.flags & universe::gpu::race_action::BODY_IMPACT != 0) as u64, (outs[i]._pad_lat > 0.0) as u64);
                    let inc = crate::survival::impact_damage(e, DANO_ESCALA.load(Ordering::Relaxed));
                    if inc > 0.0 {
                        let before = dano;
                        dano = (before + inc).min(1.0);
                        lapd += dano - before;
                        if dano >= 1.0 {
                            life = 0.0;
                        }
                    }
                }
                shadow_eq(t, i, "dano", u64::from(race[i].dano.to_bits()), u64::from(dano.to_bits()));
                shadow_eq(t, i, "lap_damage", u64::from(race[i].lap_damage.to_bits()), u64::from(lapd.to_bits()));
                shadow_eq(t, i, "life_after_tick", f64s[fb + f64slot::LIFE_AFTER_TICK].to_bits(), life.to_bits());
                shadow_eq(t, i, "fuel_after_tick", f64s[fb + f64slot::FUEL_AFTER_TICK].to_bits(), shadow_life[i].fuel.to_bits());
            }
        }
        for i in 0..n {
            let fb = F64_HEAD + i * F64_STRIDE;
            let r = &race[i];
            if contact {
                states[i].collision_energy_j = f64s[fb + f64slot::COLLISION];
                states[i].impact_count = states[i].impact_count.saturating_add(u32::from(
                    body_out[i].flags & universe::gpu::race_action::BODY_IMPACT != 0,
                ));
            }
            states[i].dano = r.dano;
            self.lap_damage[i] = r.lap_damage;
            states[i].life_left = f64s[fb + f64slot::LIFE_AFTER_TICK];
            states[i].fuel = f64s[fb + f64slot::FUEL_AFTER_TICK];
        }
        self.apply_physics_results_inner(states, &phys_states, n, dt, false, !s5);
        if prints_this_tick {
            println!(
                "  [perfil] post-tick chain on the GPU this tick: {}",
                self.chain_active.is_some()
            );
        }
        if let Some(req) = self.chain_active.take() {
            self.path_chain += 1;
            let pick = |slot: usize| -> Vec<f64> {
                (0..n).map(|i| f64s[F64_HEAD + i * F64_STRIDE + slot]).collect()
            };
            self.chain_out = Some(ChainOut {
                body: body_out,
                life: pick(f64slot::LIFE),
                fuel: pick(f64slot::FUEL),
                prog_acum: pick(f64slot::PROG_ACUM),
                best: pick(f64slot::BEST),
                dist_acum: pick(f64slot::DIST_ACUM),
                passo: pick(f64slot::PASSO),
                center_prog: pick(f64slot::CENTER_PROG),
                s5,
                tick_token: req.tick_token,
            });
        }
        // memory0 was written into the slot-7 mirror by the action pass.
        if let Some(t) = t_host {
            cpu_phases.push(("cpu.host_after_readback", t.elapsed().as_secs_f32() * 1000.0));
        }
        if let Some(t0) = tick_t0 {
            let tick_ms = t0.elapsed().as_secs_f32() * 1000.0;
            println!(
                "  [perfil] {:<22} {:8.4} ms (tick wall {tick_ms:.4} - TOTAL; physics is inside TOTAL, one submit)",
                "gaps",
                tick_ms - total_gpu_ms
            );
            let somado: f32 = cpu_phases
                .iter()
                .filter(|(l, _)| *l != "cpu.record" && *l != "rec.cpu_prep")
                .map(|(_, ms)| ms)
                .sum();
            for (label, ms) in &cpu_phases {
                let marca = if *label == "cpu.record" {
                    " (= rec.* above)"
                } else if *label == "rec.cpu_prep" {
                    " (= prep.* above)"
                } else {
                    ""
                };
                println!("  [perfil]   {label:<20} {ms:8.4} ms{marca}");
            }
            println!(
                "  [perfil]   {:<20} {:8.4} ms (wall {tick_ms:.4} - phases; kernels run INSIDE cpu.poll)",
                "cpu.unaccounted",
                tick_ms - somado
            );
        }
        true
    }

    /// Post-physics host step (moved verbatim out of `tick`, gputick S3): contact metrics
    /// and impact damage, commit of the physics state, yaw rotation.
    pub(crate) fn apply_physics_results(
        &mut self,
        states: &mut [BeingState],
        phys_states: &[PhysicsStateGpu],
        n: usize,
        dt: f32,
    ) {
        self.apply_physics_results_inner(states, phys_states, n, dt, true, true);
    }

    /// `host_impact = false`: the impact damage already ran on the GPU (gputick S4).
    pub(crate) fn apply_physics_results_inner(
        &mut self,
        states: &mut [BeingState],
        phys_states: &[PhysicsStateGpu],
        n: usize,
        dt: f32,
        host_impact: bool,
        host_yaw: bool,
    ) {
        for i in 0..n {
            if host_impact && self.collect_contact_metrics && self.organism.is_none() {
                let contact = phys_states[i].contact_diagnostics();
                states[i].collision_energy_j += f64::from(contact.energy_loss_j.max(0.0));
                states[i].impact_count = states[i]
                    .impact_count
                    .saturating_add(u32::from(contact.impulse_ns > 0.0));

                let damage_inc = crate::survival::impact_damage(
                    contact.energy_loss_j,
                    DANO_ESCALA.load(Ordering::Relaxed),
                );
                if damage_inc > 0.0 {
                    let before = states[i].dano;
                    states[i].dano = (before + damage_inc).min(1.0);
                    self.lap_damage[i] += states[i].dano - before;
                    if states[i].dano >= 1.0 {
                        states[i].life_left = 0.0;
                    }
                }
            }
            states[i].phys = phys_states[i];
            // ── Rotação de yaw: aplica av_y * dt à orientação do ser ─────────
            // O kernel de física escreve `out.fwd = fwd` (sem rotacionar — esse
            // passo ficava no ECS Bevy). No modo headless fazemos manualmente:
            //   rotate_y(θ): x' = x·cos(θ) - z·sin(θ),  z' = x·sin(θ) + z·cos(θ)
            // Convenção: av_y > 0 = rotação anti-horária vista de cima (+Y) —
            // igual à CPU (physics.rs:760: transform.rotate_y(body.angular_velocity.y * dt)).
            if host_yaw && self.organism.is_none() {
                let theta = states[i].phys.av_y * dt;
                let p = &mut states[i].phys;
                host_yaw_step(&mut p.fwd, &mut p.lat, theta);
            }
        }
    }

    /// gputick S3: true when this tick can run as ONE submission (action stage and
    /// physics on the GPU). Every feature that reads or overrides the command between
    /// the brain and the physics on the host keeps the original two-submission path,
    /// which is the same arithmetic on the CPU (no third variant exists).
    pub(crate) fn fused_tick_eligible(&self) -> bool {
        self.organism.is_none()
            && !self.brain_control_direct
            && self.fly.is_none()
            && self.fly_spiking.is_none()
            && self.driving_diagnostics.is_none()
            && self.visual_telemetry.is_none()
            && !AUDITAR.load(Ordering::Relaxed)
            && self.piloto_forja.is_none()
            && self.piloto_formula.is_none()
            && self.mod_intent_dump.is_none()
            && self.obs_writer.is_none()
            && self.hip_writer.is_none()
            && !hippocampus_active()
            && self.wave_writer.is_none()
            && !ATIVACAO_ON.load(Ordering::Relaxed)
            && !(NEUROMOD_REGIOES.load(Ordering::Relaxed) && !self.gates_w.is_empty())
            && self.brain_skip <= 1
            && PILOTO_SENSOR.load(Ordering::Relaxed) == 0.0
            && PILOTO_GANHO.load(Ordering::Relaxed) == 0.0
            && !(STEER_ESCALA.load(Ordering::Relaxed) > 0.0)
            && STEER_FIXO.load(Ordering::Relaxed) == 0.0
            && THR_FIXO.load(Ordering::Relaxed) == 0.0
            && self.taxi.is_none()
    }

    /// gputick S5: the GPU sensor port covers the default race-v1 sensors; the hostile
    /// world (thermal, stations, predator) and social sensors stay on the host path. Both
    /// wall-probe modes (continuous DDA and legacy samples) run on the GPU.
    pub(crate) fn s5_sensors_eligible(&self) -> bool {
        self.thermal.is_empty()
            && self.stations.is_empty()
            && self.predator.is_none()
            && !social_sensors_on()
    }

    /// One tick of the race-v1 life loop for being `i` (organism off): wall drain,
    /// high-RPM cost, wiring cost, sensor cost, stagnation drain, fuel, `life -= 1`.
    ///
    /// Moved verbatim out of `tick` (gputick S3) so the same arithmetic serves both the
    /// real update after the readback and the speculative alive gate uploaded to the
    /// GPU action pass. Returns true on a tank-empty crossing (caller does telemetry).
    pub(crate) fn life_tick(
        &self,
        i: usize,
        wall_near: bool,
        stagnation_ticks: u32,
        phys: &PhysicsStateGpu,
        v: &mut LifeView,
    ) -> bool {
        let mut dry = false;
        if wall_near && v.life_left > 0.0 {
            v.wall_ticks += 1;
            // Cost in TIME: each stuck tick consumes extra life. Avoiding the
            // wall buys the opportunity to move, instead of fighting it.
            v.life_left -= WALL_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
        }
        // PHYSICS 1 — high-RPM cost (see CUSTO_RPM doc in statics.rs).
        let custo_rpm = CUSTO_RPM.load(Ordering::Relaxed);
        if custo_rpm > 0.0 && v.life_left > 0.0 {
            let rpm_frac = phys.current_rpm / phys.max_rpm.max(1.0);
            if rpm_frac > 0.9 {
                let excesso = ((rpm_frac - 0.9) / 0.1).min(1.5);
                v.life_left -= (custo_rpm * excesso) as f64;
            }
        }
        // E-REG1 — wiring cost (see CUSTO_FIACAO in statics.rs).
        if !self.fiacao_custo.is_empty() && v.life_left > 0.0 {
            v.life_left -= self.fiacao_custo[i.min(self.fiacao_custo.len() - 1)] as f64;
        }
        // D8 — sensory subscription (`--sensor-cost`, see statics.rs).
        if !self.sensor_cost.is_empty() && v.life_left > 0.0 {
            v.life_left -= self.sensor_cost[i.min(self.sensor_cost.len() - 1)] as f64;
        }
        // Stagnation cost (Fix 1, 2026-08-12): threshold 128 ticks = 2 s.
        if stagnation_ticks > 128 && v.life_left > 0.0 {
            v.life_left -= STAG_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
        }
        // Fuel: consumption proportional to the throttle squared (`--fuel`).
        if FUEL_ON.load(Ordering::Relaxed) && v.fuel > 0.0 {
            let thr = phys.throttle.abs() as f64;
            let engine_cost = universe::gpu::body::fuel_load_scale(phys);
            v.fuel -= (0.002 + thr * thr * 0.004 * engine_cost) / 64.0;
            if v.fuel <= 0.0 {
                v.life_left = 0.0;
                // Tank-empty CROSSING (the `fuel > 0.0` guard above makes it one).
                dry = true;
            }
        }
        if v.life_left > 0.0 {
            v.life_left -= 1.0;
            v.ticks_alive += 1;
        }
        dry
    }

}
/// What `GpuCtx::fused_record` hands to the rest of the tick.
pub(crate) struct FusedRecord {
    pub(crate) legacy_slow: bool,
}

impl GpuCtx {
    /// Records the fused path into the tick's encoder: life loop (f64), action stage, physics A/B/C,
    /// impact damage + post-tick chain, timers. `Err(false)` ends the tick (physics dispatch failed).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_record(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, prints_this_tick: bool) -> Result<FusedRecord, bool> {
        let legacy_slow = self.modular.is_none();

        // ── gputick S4: life loop (f64) on the GPU, before the action stage ──
        let t_life = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "race.life"))
        } else {
            None
        };
        {
            let bb = universe::gpu::race_action::BodyBindings {
                digest: self.retina_digest.extra_out_buffer(),
                phys_in: self.phys_gpu.input_buffer(),
                phys_out: self.phys_gpu.output_buffer(),
                grid: &self.buf_grid,
            };
            self.race_body.as_mut().unwrap().encode_life(
                &mut *enc,
                n,
                self.race.as_ref().unwrap(),
                &bb,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_life);
        }
        // ── action stage (after brain/slow/digest, before physics kernel A) ──
        let t_act = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "race.action"))
        } else {
            None
        };
        {
            let bindings = RaceBindings {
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
                .encode_action(&mut *enc, n, &bindings);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_act);
        }
        // ── physics A/B/C in the same encoder ──
        let t_phys = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "physics"))
        } else {
            None
        };
        if self
            .phys_gpu
            .encode_step(&mut *enc, self.phys_gpu.input_buffer(), n)
            .is_err()
        {
            return Err(false);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_phys);
        }
        // ── gputick S4: impact damage + post-tick chain, after physics kernel C ──
        let t_post = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut *enc, "race.post"))
        } else {
            None
        };
        {
            let bb = universe::gpu::race_action::BodyBindings {
                digest: self.retina_digest.extra_out_buffer(),
                phys_in: self.phys_gpu.input_buffer(),
                phys_out: self.phys_gpu.output_buffer(),
                grid: &self.buf_grid,
            };
            self.race_body.as_mut().unwrap().encode_post(
                &mut *enc,
                n,
                self.race.as_ref().unwrap(),
                &bb,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut *enc, t_post);
        }
        if prints_this_tick {
            if let Some(t) = self.timer.as_mut() {
                t.resolve(&mut *enc);
            }
        }
        Ok(FusedRecord { legacy_slow })
    }
}

/// What `GpuCtx::fused_submit_and_read` hands to the rest of the tick.
pub(crate) struct FusedRead {
    pub(crate) cmp_words: Vec<u32>,
    pub(crate) o_body: u64,
    pub(crate) o_dig: u64,
    pub(crate) o_f64: u64,
    pub(crate) o_out: u64,
    pub(crate) o_sense: u64,
    pub(crate) o_slow: u64,
    pub(crate) o_state: u64,
    pub(crate) sz_body: u64,
    pub(crate) sz_sense: u64,
    pub(crate) total: u64,
    pub(crate) words: Vec<u32>,
}

impl GpuCtx {
    /// Readback layout and copies (physics | digest | action | slow | state | body | f64 | sense), the
    /// S5 compare staging, the tick's submission (or its batch hand-off) and the single readback.
    /// `Err(false)` ends the tick (readback failed).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_submit_and_read(&mut self, cx_fused_record: &mut FusedRecord, mut enc: wgpu::CommandEncoder, n: usize, prints_this_tick: bool, tick_t0: Option<std::time::Instant>, t_rec_gpu: Option<std::time::Instant>, cpu_phases: &mut Vec<(&'static str, f32)>, s5: bool) -> Result<FusedRead, bool> {
        let FusedRecord { legacy_slow, .. } = *cx_fused_record;
        // ── ONE readback: physics output | digest | action results | slow output ──
        let sz_phys = (n * std::mem::size_of::<PhysicsOutputGpu>()) as u64;
        let sz_dig = (n * EXTRA_OUT_STRIDE * 4) as u64;
        let sz_out = (n * std::mem::size_of::<RaceOut>()) as u64;
        let sz_slow = if legacy_slow { (n * 3 * 4) as u64 } else { 0 };
        let (o_dig, o_out, o_slow) = (sz_phys, sz_phys + sz_dig, sz_phys + sz_dig + sz_out);
        // gputick S4: reverse/life state, body results and the f64 block (8-aligned).
        let o_state = o_slow + sz_slow;
        let sz_state = (n * 32) as u64;
        let o_body = o_state + sz_state;
        let sz_body = (n * std::mem::size_of::<universe::gpu::race_action::BodyOut>()) as u64;
        // gputick S5: probe distances and grass flag (16 B per being).
        let o_sense = o_body + sz_body;
        let sz_sense = if s5 { (n * 16) as u64 } else { 0 };
        let o_f64 = (o_sense + sz_sense).div_ceil(8) * 8;
        let sz_f64 = self.race_body.as_ref().unwrap().f64_bytes(n);
        let total = o_f64 + sz_f64;
        {
            let race = self.race.as_ref().unwrap();
            let rb = &race.buf_readback;
            enc.copy_buffer_to_buffer(self.phys_gpu.output_buffer(), 0, rb, 0, sz_phys);
            enc.copy_buffer_to_buffer(self.retina_digest.extra_out_buffer(), 0, rb, o_dig, sz_dig);
            enc.copy_buffer_to_buffer(race.out_buffer(), 0, rb, o_out, sz_out);
            if sz_slow > 0 {
                enc.copy_buffer_to_buffer(self.slow.output_buffer(), 0, rb, o_slow, sz_slow);
            }
            let body = self.race_body.as_ref().unwrap();
            enc.copy_buffer_to_buffer(race.state_buffer(), 0, rb, o_state, sz_state);
            enc.copy_buffer_to_buffer(&body.buf_out, 0, rb, o_body, sz_body);
            enc.copy_buffer_to_buffer(&body.buf_f64, 0, rb, o_f64, sz_f64);
            if s5 {
                let sense = self.race_sense.as_ref().unwrap();
                enc.copy_buffer_to_buffer(&sense.buf_out, 0, rb, o_sense, sz_sense);
            }
        }
        if let Some(t) = t_rec_gpu {
            cpu_phases.push(("rec.gpu_record", t.elapsed().as_secs_f32() * 1000.0));
        }
        // gputick S5 `--sense-compare`: snapshot of the temporal state and race inputs.
        let cmp_t = (n * universe::gpu::perception::TEMPORAL_STRIDE * 4) as u64;
        let cmp_r = (n * std::mem::size_of::<universe::gpu::race_action::RaceIn>()) as u64;
        // gputick S5c (review M3): both pose buffers too (32 B per being each).
        let cmp_p = (n * 64) as u64;
        let cmp_ticket = if s5 && self.cmp_tick {
            if self.cmp_staging.is_none() {
                let cap = self.capacity;
                self.cmp_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sense-compare-staging"),
                    size: (cap
                        * (universe::gpu::perception::TEMPORAL_STRIDE * 4
                            + std::mem::size_of::<universe::gpu::race_action::RaceIn>()
                            + 64))
                        as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            let st = self.cmp_staging.as_ref().unwrap();
            enc.copy_buffer_to_buffer(self.percept.temporal_buffer(), 0, st, 0, cmp_t);
            enc.copy_buffer_to_buffer(self.race.as_ref().unwrap().in_buffer(), 0, st, cmp_t, cmp_r);
            enc.copy_buffer_to_buffer(&self.buf_poses_retina, 0, st, cmp_t + cmp_r, cmp_p / 2);
            enc.copy_buffer_to_buffer(self.percept.poses_buffer(), 0, st, cmp_t + cmp_r + cmp_p / 2, cmp_p / 2);
            true
        } else {
            false
        };
        if let (Some(t0), true) = (tick_t0, prints_this_tick) {
            cpu_phases.push(("cpu.record", t0.elapsed().as_secs_f32() * 1000.0));
        }
        // gputick S6: inside a `--batch` tick loop the command buffer joins this tick's ONE
        // submission of all scenarios (`batch::Batcher::arrive`).
        if let Some((id, b)) = crate::batch::active() {
            b.arrive(id, Some(enc.finish()));
            self.batch_arrived = true;
        } else {
            self.queue.submit(Some(enc.finish()));
        }
        let mut cmp_words: Vec<u32> = Vec::new();
        let words: Vec<u32> = {
            let rb = &self.race.as_ref().unwrap().buf_readback;
            let ticket = universe::gpu::readback::ReadbackTicket::request(rb, total);
            let cticket = cmp_ticket.then(|| {
                universe::gpu::readback::ReadbackTicket::request(
                    self.cmp_staging.as_ref().unwrap(),
                    cmp_t + cmp_r + cmp_p,
                )
            });
            let t_poll = prints_this_tick.then(std::time::Instant::now);
            self.device.poll(wgpu::Maintain::Wait);
            if let Some(t) = t_poll {
                cpu_phases.push(("cpu.poll", t.elapsed().as_secs_f32() * 1000.0));
            }
            if !ticket.is_ready() {
                eprintln!("[race-fused] readback mapping failed; invalidating the run");
                return Err(false);
            }
            let slice = rb.slice(0..total);
            let data = slice.get_mapped_range();
            let v: Vec<u32> = bytemuck::pod_collect_to_vec(&data[..]);
            drop(data);
            rb.unmap();
            if let Some(ct) = cticket {
                if ct.is_ready() {
                    let st = self.cmp_staging.as_ref().unwrap();
                    let d = st.slice(0..cmp_t + cmp_r + cmp_p).get_mapped_range();
                    cmp_words = bytemuck::pod_collect_to_vec(&d[..]);
                    drop(d);
                    st.unmap();
                }
            }
            v
        };
        Ok(FusedRead { cmp_words, o_body, o_dig, o_f64, o_out, o_sense, o_slow, o_state, sz_body, sz_sense, total, words })
    }
}

/// What `GpuCtx::fused_apply_outputs` hands to the rest of the tick.
pub(crate) struct FusedApply<'a> {
    pub(crate) body_out: Vec<universe::gpu::race_action::BodyOut>,
    pub(crate) digest: &'a [f32],
    pub(crate) f64s: Vec<f64>,
    pub(crate) life_bits: Vec<u32>,
    pub(crate) outs: &'a [universe::gpu::physics::PhysicsOutputGpu],
    pub(crate) race: &'a [RaceOut],
    pub(crate) t_host: Option<std::time::Instant>,
    pub(crate) total_gpu_ms: f32,
}

impl GpuCtx {
    /// Host side of the single readback: GPU timers, the S5 sensor compare, physics outputs into the
    /// beings, slow samples, replay motor capture and body outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_apply_outputs<'a>(&mut self, cx_fused_record: &mut FusedRecord, cx_fused_read: &'a FusedRead, states: &mut Vec<BeingState>, n: usize, prints_this_tick: bool, s5: bool, cmp_host: &mut (Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>)) -> FusedApply<'a> {
        let FusedRecord { legacy_slow, .. } = *cx_fused_record;
        let FusedRead { ref cmp_words, o_body, o_dig, o_f64, o_out, o_sense, o_slow, o_state, sz_body, sz_sense, total, ref words, .. } = *cx_fused_read;
        let mut total_gpu_ms: f32 = 0.0;
        if prints_this_tick && self.timer.is_none() {
            println!("  [perfil] no GpuTimer on this device (TIMESTAMP_QUERY not granted)");
        }
        if let Some(t) = self.timer.as_ref() {
            if prints_this_tick {
                let period = self.queue.get_timestamp_period();
                let rows = t.read_ms(&self.device, period);
                if rows.is_empty() {
                    println!("  [perfil] no GPU-timed labels this tick (see stderr for why)");
                } else {
                    let soma: f32 = rows.iter().map(|(_, ms)| ms).sum();
                    for (label, ms) in &rows {
                        println!("  [perfil] {label:<22} {ms:8.4} ms");
                    }
                    println!(
                        "  [perfil] {:<22} {soma:8.4} ms (sum of GPU kernels)",
                        "TOTAL"
                    );
                    total_gpu_ms = soma;
                }
            }
        }
        let t_host = prints_this_tick.then(std::time::Instant::now);
        let w = |b: u64| (b / 4) as usize;
        let outs: &[PhysicsOutputGpu] = bytemuck::cast_slice(&words[..w(o_dig)]);
        let digest: &[f32] = bytemuck::cast_slice(&words[w(o_dig)..w(o_out)]);
        let race: &[RaceOut] = bytemuck::cast_slice(&words[w(o_out)..w(o_slow)]);
        let slow_raw: &[f32] = bytemuck::cast_slice(&words[w(o_slow)..w(o_state)]);
        let life_bits: Vec<u32> = (0..n).map(|i| words[w(o_state) + i * 8 + 5]).collect();
        let body_out: Vec<universe::gpu::race_action::BodyOut> =
            bytemuck::pod_collect_to_vec(bytemuck::cast_slice::<u32, u8>(&words[w(o_body)..w(o_body + sz_body)]));
        let f64s: Vec<f64> =
            bytemuck::pod_collect_to_vec(bytemuck::cast_slice::<u32, u8>(&words[w(o_f64)..w(total)]));
        // gputick S5: probe distances and grass flag from the GPU; compare mode statistics.
        if s5 {
            let sense: Vec<universe::gpu::race_action::SenseOut> = bytemuck::pod_collect_to_vec(
                bytemuck::cast_slice::<u32, u8>(&words[w(o_sense)..w(o_sense + sz_sense)]),
            );
            for i in 0..n {
                states[i].dist_wall_l = sense[i].dist_l;
                states[i].dist_wall_r = sense[i].dist_r;
                states[i].dist_wall_f = sense[i].dist_f;
                self.lap_grass[i] = sense[i].on_grass & 1 != 0;
                if sense[i].on_grass & 2 != 0 {
                    // gputick S5d (review L2): sensor division/sqrt outside its proven range.
                    eprintln!(
                        "[gputick] numeric edge in the GPU sensors car {i} tick {}; aborting",
                        self.shadow_tick
                    );
                    crate::batch::exit(1);
                }
            }
            let cmp_ok = !cmp_words.is_empty()
                && cmp_host.0.len() == n * universe::gpu::perception::HOST_SLOT_COUNT
                && cmp_host.2.len() == n * 20
                && cmp_host.3.len() == n * 16;
            if self.cmp_tick && !cmp_ok {
                // gputick S5c (review M3): a skipped compare tick fails the run at the report.
                self.sense_skipped += 1;
                if shadow_host_check() {
                    eprintln!("[shadow] sensor comparison skipped at tick {} (readback missing or shape mismatch)", self.shadow_tick);
                    crate::batch::exit(1);
                }
            }
            if self.cmp_tick && cmp_ok {
                self.path_sense_cmp += 1;
                let stride = universe::gpu::perception::TEMPORAL_STRIDE;
                let hs = universe::gpu::perception::HOST_SLOT_COUNT;
                for i in 0..n {
                    for k in 0..hs {
                        let slot = 10 + k + usize::from(k >= 9);
                        if slot == 32 {
                            continue; // reverse timer: GPU reverse step, not a sensor
                        }
                        let mut g = f32::from_bits(cmp_words[i * stride + slot]);
                        if k == 0 && shadow_inject_hits(self.shadow_tick, i, "sensor") {
                            g = f32::from_bits(g.to_bits() ^ 1); // positive control (test only)
                        }
                        let h = f32::from_bits(cmp_host.0[i * hs + k]);
                        self.sense_compare_add_at(slot_family(slot), g, h, i, slot);
                    }
                    let rbase = n * stride + i * 20;
                    if let Some(&h) = cmp_host.1.get(i) {
                        self.sense_compare_add_at("reverse_probe", f32::from_bits(cmp_words[rbase + 16]), h, i, 16);
                    }
                    // Race-input fields written by the sense pass (RaceIn word index).
                    for (fam, k) in [
                        ("race_in.speed", 2usize),
                        ("race_in.rpm_excess", 3),
                        ("race_in.rpm_high", 4),
                        ("race_in.wall_close", 5),
                        ("race_in.rpm", 10),
                        ("race_in.max_rpm1", 11),
                    ] {
                        let (g, h) = (cmp_words[rbase + k], cmp_host.2[i * 20 + k]);
                        self.sense_compare_add_at(fam, f32::from_bits(g), f32::from_bits(h), i, k);
                    }
                    // Pose buffers (retina 8 words, perception 8 words per being).
                    let pbase = n * stride + n * 20;
                    for k in 0..8 {
                        let g = cmp_words[pbase + i * 8 + k];
                        let h = cmp_host.3[i * 8 + k];
                        self.sense_compare_add_at("pose.retina", f32::from_bits(g), f32::from_bits(h), i, k);
                        let g = cmp_words[pbase + n * 8 + i * 8 + k];
                        let h = cmp_host.3[n * 8 + i * 8 + k];
                        self.sense_compare_add_at("pose.perception", f32::from_bits(g), f32::from_bits(h), i, k);
                    }
                }
            }
        }

        // 1. Reverse state machine results (ran before the life loop on the host path).
        for i in 0..n {
            let r = &race[i];
            states[i].reverse_timer = r.rev_remaining;
            states[i].post_reverse_lockout = r.rev_lockout;
            states[i].re_falhas = r.rev_failures.min(u8::MAX as u32) as u8;
            states[i].re_desde_saida = r.rev_since;
            if r.rev_reset != 0 {
                states[i].stagnation_ticks = 0;
            }
        }
        // 2. Slow samples and raw motor for the replay (same sources as before).
        if legacy_slow && self.slow_samples.len() < 20_000 {
            for i in 0..n.min(8) {
                self.slow_samples
                    .push(vec![slow_raw[i * 3], slow_raw[i * 3 + 1], slow_raw[i * 3 + 2]]);
            }
        }
        if self.replay_capture {
            self.replay_raw_motor = race[..n].iter().map(|r| [r.raw0, r.raw1, r.raw2]).collect();
        }
        // gputick S4b (review L1): a corrected division/sqrt left its proven range.
        for (i, b) in body_out.iter().enumerate().take(n) {
            if b.flags & universe::gpu::race_action::BODY_EDGE != 0 {
                eprintln!(
                    "[gputick] numeric edge in the GPU chain (division/sqrt outside the proven range or |yaw step| >= 120 rad) car {i} tick {}; aborting",
                    self.shadow_tick
                );
                crate::batch::exit(1);
            }
        }
        // gputick S4b (review M1): host life loop on copies, compared bit for bit.
        FusedApply { body_out, digest, f64s, life_bits, outs, race, t_host, total_gpu_ms }
    }
}

