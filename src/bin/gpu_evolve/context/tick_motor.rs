//! The two-submission tail of `tick_body` (everything after the brain when the fused path is not
//! taken): submit + readback, vision audit, intents, slow output, fly commands, regional maestro,
//! life/wall data, pilots (formula / forge / fly reflex), the `phys_states` assembly, recorders,
//! activation sampling and physics. Moved verbatim (modsplit step 11).

#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use universe::gpu::physics::PhysicsStateGpu;

impl GpuCtx {
    /// Two-submission tail of one tick (see the module doc); returns the tick's result.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn two_pass_tail(&mut self, mut cpu_phases: Vec<(&'static str, f32)>, diagnostic_alive: Vec<bool>, mut physics_ms: f32, prints_this_tick: bool, tick_t0: Option<std::time::Instant>, mut total_gpu_ms: f32, trace_sample: bool, mut pose_raw: Vec<universe::gpu::retina_types::PoseRaw>, enc: wgpu::CommandEncoder, extra_bytes: u64, t_rec_gpu: Option<std::time::Instant>, visual_alive: Vec<bool>, visual_sample: Option<u64>, brain_fires: bool, diagnostic_sample: bool, fresh_neural_sample: bool, legacy_slow: bool, states: &mut Vec<BeingState>, n: usize, dt: f32, tick_idx: usize, kan_knots: &[[f32; KAN_OUT_KNOTS]; 3]) -> bool {
        let mut cx_submit_and_read = self.submit_and_read(&mut cpu_phases, prints_this_tick, tick_t0, &mut total_gpu_ms, &mut pose_raw, enc, extra_bytes, t_rec_gpu, brain_fires, diagnostic_sample, fresh_neural_sample, legacy_slow, n, tick_idx);
        let mut cx_intents_and_commands = match self.intents_and_commands(&mut cx_submit_and_read, &mut cpu_phases, prints_this_tick, trace_sample, brain_fires, states, n) { Ok(v) => v, Err(r) => return r };
        let mut cx_life_data_and_pilots = match self.life_data_and_pilots(&mut cx_submit_and_read, &mut cx_intents_and_commands, &mut cpu_phases, prints_this_tick, extra_bytes, brain_fires, states, n) { Ok(v) => v, Err(r) => return r };
        self.fly_override(&mut cx_intents_and_commands, &mut cx_life_data_and_pilots, &mut cpu_phases, n);
        let mut cx_assemble_phys_states = self.assemble_phys_states(&mut cx_intents_and_commands, prints_this_tick, diagnostic_sample, states, n, dt, kan_knots);
        self.recorders_and_activation(&mut cx_intents_and_commands, &mut cx_assemble_phys_states, brain_fires, states, n, tick_idx);
        // ── modsplit: the not-yet-extracted rest of two_pass_tail reads plain locals ──
        let SubmitRead { .. } = cx_submit_and_read;
        let IntentsCommands { intents, slow_out, .. } = cx_intents_and_commands;
        let LifePilots { .. } = cx_life_data_and_pilots;
        let PhysAssembly { mut phys_states, selected_motor_trace, t_asm, .. } = cx_assemble_phys_states;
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

        // `PhysicsGpu::step` opens its OWN `CommandEncoder`, submits it, and blocks on
        // a synchronous `map_async` → `poll` → `recv` readback before returning — a
        // completely separate submission from the single per-tick encoder timed above,
        // on the same device. No GPU timestamp written from that other encoder can reach in
        // here, so this is measured on the CPU instead: `Instant` is the RIGHT tool
        // exactly because the call is synchronous — the wall time it reports IS the
        // real cost (three kernels' GPU execution plus the driver round-trip for the
        // blocking readback), not an approximation of it. Labelled distinctly in the
        // printout so a reader never mistakes it for a `GpuTimer` measurement. Reuses
        // the SAME `prints_this_tick` computed at the top of this function -- an
        // `Instant` is cheap enough that a second gate is not needed for overhead
        // reasons, but a single source of truth for "is this a printing tick" is what
        // keeps this row and the GPU rows above sampled on the SAME tick.
        let physics_t0 = prints_this_tick.then(std::time::Instant::now);
        if let Some(t) = t_asm {
            cpu_phases.push(("cpu.assemble_phys", t.elapsed().as_secs_f32() * 1000.0));
        }
        if let Some(tick) = visual_sample {
            self.visual_telemetry.as_mut().unwrap().record(
                &self.device,
                tick,
                &visual_alive,
                states,
                &phys_states,
                &intents,
            );
        }
        if self.driving_diagnostics.is_some()
            || self.collect_contact_metrics
            || self.brain.lifetime_enabled()
        {
            for state in &mut phys_states {
                state.config_flags |= universe::gpu::physics::CONTACT_DIAGNOSTICS_FLAG;
            }
        }
        let ok = if let Some(organism) = self.organism.as_ref() {
            self.phys_gpu.step_with_passes(
                &mut phys_states,
                |device, encoder, input| {
                    organism
                        .encode_pre(device, encoder, input, n, dt)
                        .expect("validated organism pre parameters")
                },
                |device, encoder, output| {
                    self.organism_orientation
                        .as_ref()
                        .unwrap()
                        .encode_rotation_gpu(device, encoder, output, n, dt)
                        .expect("organism orientation parameters");
                    organism
                        .encode_post(device, encoder, output, n, dt)
                        .expect("validated organism post parameters");
                    if let Some(taxi) = self.taxi.as_ref() {
                        taxi.encode_post(
                            device,
                            encoder,
                            output,
                            &organism.buf_state,
                            self.brain.buf_intent(),
                            n,
                            dt,
                            tick_idx as u32,
                        );
                    }
                },
            )
        } else {
            self.phys_gpu.step(&mut phys_states)
        };
        if let Some(t0) = physics_t0 {
            physics_ms = t0.elapsed().as_secs_f32() * 1000.0;
            println!(
                "  [perfil] {:<22} {:8.4} ms (CPU wall, blocking submit)",
                "physics.step", physics_ms
            );
        }
        if !ok {
            return false;
        }
        // Body moved into `apply_physics_results` (gputick S3 calls the same code).
        self.apply_physics_results(states, &phys_states, n, dt);

        if self.organism.is_some() && (diagnostic_sample || tick_idx % 64 == 0) {
            if let Err(error) = self.sample_organism(states) {
                eprintln!("organism telemetry failed: {error}");
                return false;
            }
        }
        if let Some(diagnostics) = self.driving_diagnostics.as_mut() {
            if let Err(error) = diagnostics.after_physics(
                tick_idx,
                states,
                &diagnostic_alive,
                &intents,
                &slow_out,
                selected_motor_trace.as_ref(),
                self.organism
                    .as_ref()
                    .map(|_| self.organism_samples.as_slice()),
            ) {
                eprintln!("ERROR driving diagnostics: {error}");
                return false;
            }
        }

        // memory0 → temporal.
        let mem0: Vec<f32> = (0..n).map(|i| intents[i][0].clamp(0.0, 1.0)).collect();
        self.percept.stage_memory0(&self.queue, &mem0[..n]);

        // `--kernel-profile <N>`: the deliverable this instrument exists to produce.
        // `TOTAL` and `physics.step` only cover what got a bracket or an `Instant`;
        // everything else in this function -- buffer/bind-group rebuilds, the
        // per-being Rust loops before and after `phys_gpu.step`, submission and
        // scheduling latency for the two device round trips -- is invisible to both.
        // Wrapping the WHOLE function body in one CPU `Instant` and subtracting what
        // was already measured turns that invisible remainder into a number instead
        // of a guess. Not clamped to zero: a negative value would mean `tick_t0` was
        // started after some of the work it is supposed to cover, which is a bug in
        // this instrument worth seeing, not worth hiding.
        if let Some(t0) = tick_t0 {
            let tick_ms = t0.elapsed().as_secs_f32() * 1000.0;
            let gaps_ms = tick_ms - total_gpu_ms - physics_ms;
            println!(
                "  [perfil] {:<22} {gaps_ms:8.4} ms (tick wall {tick_ms:.4} - TOTAL - physics.step)",
                "gaps"
            );
            // Breakdown of the `gaps` number above. Anything unaccounted for is Rust
            // work outside these five phases; print it explicitly rather than letting
            // the reader assume the phases sum to the gap.
            // `cpu.record` is the PARENT of `rec.cpu_prep` + `rec.gpu_record`; summing it
            // as a sibling double-counts and printed a -6.68 ms residual. Sum the leaves.
            // `rec.cpu_prep` is itself now a PARENT too (Task 1, 2026-08-27-tick-cpu-cost):
            // the `prep.*` rows sub-profile it, so it gets the same exclusion `cpu.record`
            // already has, for the same reason.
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
            // The CPU phases decompose the TICK WALL, not `gaps`. The GPU kernels
            // execute INSIDE `cpu.poll` — that is what the CPU is blocked waiting for —
            // so `gaps = wall - TOTAL - physics` double-subtracts them and the phases
            // legitimately sum to more than it. Measured 2026-08-27: phases 20.96 ms
            // against a gaps of 19.96, the 1.0 ms difference being the kernel time
            // counted on both sides. Report against the wall.
            println!(
                "  [perfil]   {:<20} {:8.4} ms (wall {tick_ms:.4} - phases; kernels run INSIDE cpu.poll)",
                "cpu.unaccounted",
                tick_ms - somado - physics_ms
            );
        }

        true
    }
}
/// What `GpuCtx::submit_and_read` hands to the rest of the tick.
pub(crate) struct SubmitRead {
    pub(crate) digest_read: Option<universe::gpu::readback::ReadbackTicket>,
    pub(crate) intent_read: Option<universe::gpu::readback::ReadbackTicket>,
    pub(crate) mod_read: Option<universe::gpu::readback::ReadbackTicket>,
    pub(crate) slow_read: Option<universe::gpu::readback::ReadbackTicket>,
}

impl GpuCtx {
    /// Profiling marks, the diagnostic copy, the single queue submission, readback requests (intents,
    /// modular, slow, digest, diagnostics), the poll and the GPU timers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_and_read(&mut self, cpu_phases: &mut Vec<(&'static str, f32)>, prints_this_tick: bool, tick_t0: Option<std::time::Instant>, total_gpu_ms: &mut f32, pose_raw: &mut Vec<universe::gpu::retina_types::PoseRaw>, mut enc: wgpu::CommandEncoder, extra_bytes: u64, t_rec_gpu: Option<std::time::Instant>, brain_fires: bool, diagnostic_sample: bool, fresh_neural_sample: bool, legacy_slow: bool, n: usize, tick_idx: usize) -> SubmitRead {

        // Resolve must be on the same encoder as the marks above (`timing.rs`), so it
        // happens right before this encoder's own submit -- gated on `prints_this_tick`
        // like every other instrumentation call above, so a non-printing tick neither
        // resolves stale slots left over from the last printing tick nor pays for the
        // `resolve_query_set` + buffer copy at all.
        if prints_this_tick {
            if let Some(t) = self.timer.as_mut() {
                t.resolve(&mut enc);
            }
        }

        // Submit único.
        if let Some(t) = t_rec_gpu {
            cpu_phases.push(("rec.gpu_record", t.elapsed().as_secs_f32() * 1000.0));
        }
        if let (Some(t0), true) = (tick_t0, prints_this_tick) {
            // Everything before the submit: write_buffer uploads, bind-group creation and
            // command recording. Measured 2026-08-27 because `gaps` had 5.8 ms nobody
            // could name, and an unnamed 23% of the tick is not a diagnosis.
            cpu_phases.push(("cpu.record", t0.elapsed().as_secs_f32() * 1000.0));
        }
        if diagnostic_sample {
            self.driving_diagnostics.as_ref().unwrap().record_sample(
                &mut enc,
                &self.buf_retina_out,
                self.percept.buf_output(),
                (!self.brain_control_direct).then_some(&self.brain),
                fresh_neural_sample,
            );
        }
        self.queue.submit(Some(enc.finish()));

        // Request the three mandatory hot-path staging buffers before polling. A map
        // callback can only be serviced by a poll issued after `map_async`; requesting
        // them together turns three serial GPU/CPU waits into one shared wait while
        // preserving the exact command and decode order below.
        let intent_read = (!self.brain_control_direct && brain_fires && self.modular.is_none())
            .then(|| self.brain.request_intent_read(n))
            .flatten();
        let mod_read = brain_fires
            .then(|| self.modular.as_ref().and_then(|m| m.request_read(n)))
            .flatten();
        let slow_read = legacy_slow
            .then(|| self.slow.request_output_read(n))
            .flatten();
        let digest_read = self.retina_digest.request_read(n, extra_bytes);
        let diagnostic_read = diagnostic_sample.then(|| {
            self.driving_diagnostics
                .as_ref()
                .unwrap()
                .request_sample_read()
        });
        let t_poll = prints_this_tick.then(std::time::Instant::now);
        self.device.poll(wgpu::Maintain::Wait);
        if let Some(t) = t_poll {
            cpu_phases.push(("cpu.poll", t.elapsed().as_secs_f32() * 1000.0));
        }

        if diagnostic_sample {
            let observed_being = self.driving_diagnostics.as_ref().unwrap().selected;
            self.driving_diagnostics.as_mut().unwrap().collect_sample(
                diagnostic_read.expect("diagnostic sample ticket"),
                tick_idx,
                !self.brain_control_direct,
                fresh_neural_sample,
                &pose_raw[observed_being],
            );
        }

        // `--kernel-profile <N>`: print the GPU-kernel table every N ticks. This covers
        // everything recorded into the single encoder above (retina through slow);
        // `physics.step` is NOT here — it opens its own encoder and does its own
        // synchronous submit+readback later in this function, so no timestamp written
        // from this encoder can reach inside it. It is measured separately, on the
        // CPU, right around that call — see the `[perfil] physics.step` print below.
        if prints_this_tick && self.timer.is_none() {
            // `--kernel-profile` was asked for but this device never got a `GpuTimer`
            // (no `Features::TIMESTAMP_QUERY` at construction, see `GpuCtx::new`) — say
            // so explicitly instead of printing nothing, which would look identical to
            // the flag being off.
            println!("  [perfil] no GpuTimer on this device (TIMESTAMP_QUERY not granted)");
        }
        if let Some(t) = self.timer.as_ref() {
            if prints_this_tick {
                let period = self.queue.get_timestamp_period();
                let rows = t.read_ms(&self.device, period);
                if rows.is_empty() {
                    // An empty `Vec` here can mean two different things, and printing
                    // "0.000 ms" for either would hide a real problem (the failure mode
                    // the task brief called out explicitly). Which one it is is NOT
                    // decidable from this branch alone -- `read_ms` already `eprintln!`s
                    // the mapping-failure case itself, so check stderr: a line there means
                    // the buffer map failed (device lost, already mapped, driver hiccup);
                    // no line there means `can_mark_in_encoder` is false (device granted
                    // `TIMESTAMP_QUERY` but not `TIMESTAMP_QUERY_INSIDE_ENCODERS`), so
                    // every `mark_begin` this tick returned `None` and nothing was ever
                    // pushed into `labels`.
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
                    *total_gpu_ms = soma;
                }
            }
        }

        // Leitura do intent.
        SubmitRead { digest_read, intent_read, mod_read, slow_read }
    }
}

/// What `GpuCtx::intents_and_commands` hands to the rest of the tick.
pub(crate) struct IntentsCommands {
    pub(crate) fly_cmd: Vec<[f32; 3]>,
    pub(crate) intents: Vec<[f32; 96]>,
    pub(crate) slow_out: Vec<[f32; 3]>,
}

impl GpuCtx {
    /// Vision audit, intents readback (native / modular / direct fly), slow-brain output, fly commands
    /// (`fly_backend` re-derived, see the note there) and the regional maestro (M4). `Err(false)`
    /// invalidates the tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn intents_and_commands(&mut self, cx_submit_and_read: &mut SubmitRead, cpu_phases: &mut Vec<(&'static str, f32)>, prints_this_tick: bool, trace_sample: bool, brain_fires: bool, states: &mut Vec<BeingState>, n: usize) -> Result<IntentsCommands, bool> {
        let SubmitRead { ref mut intent_read, ref mut mod_read, ref mut slow_read, .. } = *cx_submit_and_read;
        // ── AUDITORIA DA VISÃO ────────────────────────────────────────────────
        // Acumula dados ao longo de TODA a corrida (um tick por chamada) para
        // poder medir variância temporal por canal. Reporta ao final da corrida.
        if AUDITAR.load(Ordering::Relaxed) {
            use universe::gpu::perception::WAVE_U32S;
            let bytes = (n * WAVE_U32S * 4) as u64;
            let ondas = self.percept.read_after_submit(&self.device, n, bytes);
            if ondas.len() == n {
                // Escolhe o primeiro ser VIVO para rastrear temporalmente.
                // Rastrear ser[0] fixo produz σ_temporal=0 se ele morrer cedo.
                let ser_vivo = states[..n]
                    .iter()
                    .position(|s| s.life_left > 0.0)
                    .unwrap_or(0);
                let n_vivos = states[..n].iter().filter(|s| s.life_left > 0.0).count();
                auditoria_acumular(&ondas, n, ser_vivo, n_vivos);
            }
        }

        let t_ri = prints_this_tick.then(std::time::Instant::now);
        let intents = if self.brain_control_direct {
            vec![[0.0f32; 96]; n]
        } else if brain_fires && self.modular.is_some() {
            let cmds = mod_read.take()
                .map(|ticket| self.modular.as_ref().unwrap().collect_read(n, ticket))
                .unwrap_or_default();
            let v: Vec<[f32; 96]> = cmds
                .iter()
                .map(|c| {
                    let mut row = [0.0f32; 96];
                    row[..3].copy_from_slice(c);
                    row
                })
                .collect();
            if v.len() == n {
                self.last_intents = v.clone();
            }
            v
        } else if brain_fires {
            let v = intent_read.take()
                .map(|ticket| self.brain.collect_intent_read(n, ticket))
                .unwrap_or_default();
            if v.len() == n {
                self.last_intents = v.clone();
            }
            v
        } else {
            // Reusa a decisão anterior. Se ainda não houve nenhuma (primeiro tick com
            // skip > 1), cai em zero — que é "não faz nada", não um comando inventado.
            self.last_intents.clone()
        };
        if intents.len() != n {
            eprintln!(
                "[brain] intent readback returned {} of {n} beings; invalidating the run",
                intents.len()
            );
            return Err(false);
        }
        if let Some(t) = t_ri {
            let label = if self.brain_control_direct {
                "cpu.command_buffer"
            } else {
                "cpu.read_intent"
            };
            cpu_phases.push((label, t.elapsed().as_secs_f32() * 1000.0));
        }
        let t_rs = (prints_this_tick && !self.brain_control_direct).then(std::time::Instant::now);
        let slow_out = if self.brain_control_direct {
            Vec::new()
        } else {
            slow_read.take()
                .map(|ticket| self.slow.collect_output_read(n, ticket))
                .unwrap_or_default()
        };
        if let Some(t) = t_rs {
            cpu_phases.push(("cpu.read_slow", t.elapsed().as_secs_f32() * 1000.0));
        }
        // FLY MAP: 3 floats per being, read with the same `map_async` → `poll` → `recv`
        // discipline as the intent above. Empty vector when the map is off, and an empty
        // vector is what the override below tests before touching anything.
        let t_rf = prints_this_tick.then(std::time::Instant::now);
        // modsplit: `fly_backend` re-derived (pure: `self.fly` / `self.fly_spiking` are not reassigned
        // within a tick) because the fly-map dispatch above and this read now live in different methods.
        let fly_backend = BrainBackend::from_options(self.fly.as_ref(), self.fly_spiking.as_ref());
        let fly_cmd = if !matches!(fly_backend, BrainBackend::LegacyHybrid) {
            let commands = fly_backend.read_commands_after_submit(n);
            if let Err(error) = brain_backend::validate_commands(&commands, n) {
                eprintln!("[brain-control] {error}; invalidating the run before physics");
                return Err(false);
            }
            if trace_sample {
                if let Some(fly) = self.fly_spiking.as_ref() {
                    if let Some(mut frame) = fly.read_debug_snapshot_after_submit() {
                        frame.commands = commands
                            .get(self.spiking_trace_being)
                            .copied()
                            .map(MotorCommand::as_array)
                            .unwrap_or([0.0; universe::fly_map::COMMANDS]);
                        if let Some(writer) = self.spiking_trace_writer.as_mut() {
                            if let Err(e) =
                                universe::fly_map::spiking::write_trace_frame(writer, &frame)
                            {
                                eprintln!("[fly-spiking] trace write failed: {e}");
                                self.spiking_trace_writer = None;
                            }
                        }
                    } else {
                        eprintln!("[fly-spiking] trace snapshot readback failed; disabling trace");
                        self.spiking_trace_writer = None;
                    }
                }
            }
            commands.into_iter().map(MotorCommand::as_array).collect()
        } else {
            Vec::new()
        };
        if self.replay_capture {
            self.replay_raw_motor = if (fly_brain() || fly_spiking()) && fly_cmd.len() == n {
                fly_cmd.clone()
            } else {
                intents
                    .iter()
                    .map(|intent| [intent[0], intent[1], intent[2]])
                    .collect()
            };
        }
        if let Some(t) = t_rf {
            cpu_phases.push(("cpu.read_fly", t.elapsed().as_secs_f32() * 1000.0));
        }
        // ── M4: MAESTRO DE REGIÕES (ver REGIOES_CEREBRAIS.md, spec M4) ─────────
        // gate_b = 1 + 0,5·tanh(w·slow_out + b), atenuado pela RESERVA da região;
        // usar o gate longe de 1,0 GASTA reserva (burnout), que repõe com τ=30 s.
        if NEUROMOD_REGIOES.load(Ordering::Relaxed)
            && !self.gates_w.is_empty()
            && slow_out.len() == n
        {
            let dt_nm = 1.0f32 / 64.0;
            let mut flat: Vec<f32> = Vec::with_capacity(n * 4);
            for i in 0..n {
                let so = slow_out[i];
                let w = &self.gates_w[i * 16..(i + 1) * 16];
                for b in 0..4 {
                    let z = w[b * 4] * so[0]
                        + w[b * 4 + 1] * so[1]
                        + w[b * 4 + 2] * so[2]
                        + w[b * 4 + 3];
                    let g_raw = 1.0 + 0.5 * z.tanh();
                    let r = &mut states[i].nm_reserva[b];
                    let uso = (g_raw - 1.0).abs();
                    *r = (*r + ((1.0 - *r) / 30.0 - 0.5 * uso * *r) * dt_nm).clamp(0.0, 1.0);
                    flat.push(1.0 + (g_raw - 1.0) * *r);
                }
            }
            self.ultimo_gate = [flat[0], flat[1], flat[2], flat[3]];
            self.brain.upload_gates(&flat, n);
        }
        // Falha silenciosa é o risco aqui: se `read_outputs` devolver vazio, o consumo
        // cai em `unwrap_or([0;3])` e o lento fica inerte sem nenhum sinal de erro.
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static AVISADO: crate::tl::TlBool = crate::tl::TlBool::new(false);
            if slow_out.len() != n
                && self.modular.is_none()
                && !AVISADO.swap(true, Ordering::Relaxed)
            {
                eprintln!(
                    "[slow] WARNING: read_outputs returned {} of {} beings — organ inert",
                    slow_out.len(),
                    n
                );
            }
        }
        // Amostra esparsa (o lento só recomputa a cada 8 ticks; amostrar mais é redundância
        // que infla artificialmente a razão de participação).
        if !slow_out.is_empty() && self.slow_samples.len() < 20_000 {
            for o in slow_out.iter().take(8) {
                self.slow_samples.push(vec![o[0], o[1], o[2]]);
            }
        }

        Ok(IntentsCommands { fly_cmd, intents, slow_out })
    }
}

/// What `GpuCtx::life_data_and_pilots` hands to the rest of the tick.
pub(crate) struct LifePilots {
    pub(crate) t_dl_outer: Option<std::time::Instant>,
}

impl GpuCtx {
    /// Life / wall / stagnation / fuel data from `retina_digest.wgsl`, the intent count check, and the
    /// formula / forge pilots (the pilot override must stay before the `phys_states` assembly). `Err(false)`
    /// invalidates the tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn life_data_and_pilots(&mut self, cx_submit_and_read: &mut SubmitRead, cx_intents_and_commands: &mut IntentsCommands, cpu_phases: &mut Vec<(&'static str, f32)>, prints_this_tick: bool, extra_bytes: u64, brain_fires: bool, states: &mut Vec<BeingState>, n: usize) -> Result<LifePilots, bool> {
        let SubmitRead { ref mut digest_read, .. } = *cx_submit_and_read;
        let IntentsCommands { ref mut intents, .. } = *cx_intents_and_commands;
        // ── Vida/parede/estagnação/combustível — dados de `retina_digest.wgsl` ────
        //
        // O CfC de percepção (ch192-207), `min_wall_ahead` e `edge_row6/7` agora são
        // calculados NA GPU (retina_digest.wgsl, dispatched acima, no mesmo encoder).
        // Aqui só descem 3 floats/ser (min_wall_ahead, edge_row6, edge_row7) em vez dos
        // 1764 pixels/ser que eram lidos e reprocessados em Rust — a equação em si
        // (legacy_encoding, col-pool, zone-pool, CfC) não muda, só migra de host para
        // kernel (ver `gpu::retina_digest` e `math::cfc_perception`).
        //
        // O laço de vida abaixo (wall_ticks/dreno, estagnação, combustível, -1 tick de
        // life_left) CONTINUA na CPU — só passa a consumir `min_wall_ahead` já pronto
        // em vez de recalculá-lo dos pixels.
        let mut t_dl_outer = None;
        {
            let t_rd = prints_this_tick.then(std::time::Instant::now);
            let extra = digest_read.take()
                .map(|ticket| self.retina_digest.collect_read(n, extra_bytes, ticket))
                .unwrap_or_default();
            if extra.len() != n {
                eprintln!(
                    "[retina-digest] readback returned {} of {n} beings; invalidating the run",
                    extra.len()
                );
                return Err(false);
            }
            if let Some(t) = t_rd {
                cpu_phases.push(("cpu.read_digest", t.elapsed().as_secs_f32() * 1000.0));
            }
            t_dl_outer = prints_this_tick.then(std::time::Instant::now);
            for i in 0..n {
                let min_wall_ahead = extra[i][0];
                // Um tick "colado" é um tick com parede a menos de WALL_NEAR_M à frente.
                // O limiar é maior que o carro (≈2 m) para pegar o encosto, não o roçar.
                // Só conta para quem ainda está vivo. Um ser sem vida congela com freio,
                // muitas vezes ENCOSTADO na parede, e continuaria contando como "colado"
                // até o fim da geração — a métrica mediria o próprio mecanismo de morte
                // em vez do comportamento. Foi o que inverteu o sinal na primeira medição
                // (dreno maior aparecia com MAIS tempo colado).
                if self.organism.is_none() {
                    // Body moved verbatim into `life_tick` (gputick S3 uses the same
                    // function to precompute the alive gate for the GPU action pass).
                    let mut v = LifeView::of(&states[i]);
                    let dry = self.life_tick(
                        i,
                        min_wall_ahead < WALL_NEAR_M,
                        states[i].stagnation_ticks,
                        &states[i].phys,
                        &mut v,
                    );
                    v.store(&mut states[i]);
                    if dry {
                        // `[recurso]` telemetry: tank-empty CROSSINGS (see `life_tick`).
                        self.tel_dry_beings += 1;
                        self.lap_dry[i] = true; // C0: same crossing, per lap
                    }
                } else if states[i].life_left > 0.0 {
                    states[i].ticks_alive += 1;
                }
                // Edge density das linhas 6 e 7 da retina → ch99, ch100.
                // Guardado nos states para ser entregue ao temporal NO PRÓXIMO tick (1 tick
                // de atraso) — mesmo contrato de antes, só que o valor já vem pronto.
                states[i].edge_row6 = extra[i][1];
                states[i].edge_row7 = extra[i][2];
            }
        }

        if intents.len() != n {
            return Err(false);
        }

        // ── PILOTO POR FÓRMULA ────────────────────────────────────────────────
        // Substitui a DECISÃO do ser 0 mantendo percepção+KAN+CfC vivos. Lê pelo
        // mesmo canal do `--observar` (download_debug) → X idêntico ao do solve.
        //
        // ATENÇÃO À POSIÇÃO — este bloco TEM de vir antes da montagem de
        // `phys_states`. Ele estava DEPOIS (logo após o `.collect()`), e nessa
        // ordem o override não chegava ao motor: `phys_states` já tinha sido
        // montado com o intent do CÉREBRO, e a única coisa que a fórmula ainda
        // tocava era `mem0` (canal de percepção 120), no fim do tick. Resultado:
        // as corridas de 2026-08-16 mediram o campeão com UM canal de memória
        // contaminado, não o clone dirigindo — os comandos aplicados eram
        // bit-a-bit iguais aos do campeão nos primeiros 576 ticks enquanto o
        // intent gravado já diferia em 0,60 desde o tick 0. Achado por auditoria
        // adversarial; o teste `piloto_entra_antes_da_fisica` trava a ordem.
        if self.piloto_forja.is_some() && brain_fires && !intents.is_empty() {
            let (_l1_raw, cfc_in, kan_in) = self.brain.download_debug();
            let mut x = [0.0f32; 192];
            x[..96].copy_from_slice(&cfc_in[..96]);
            let n_kan = kan_in.len().min(96);
            x[96..96 + n_kan].copy_from_slice(&kan_in[..n_kan]);
            if let Some(pf) = self.piloto_forja.as_mut() {
                if let Some(y) = pf.agir_com_portao(&x) {
                    let mut v = intents[0];
                    v[0] = y[0];
                    v[1] = y[1];
                    v[2] = y[2];
                    intents[0] = v;
                    self.last_intents[0] = v;
                }
            }
        }

        // MARCA-ORDEM-PILOTO (lida pelo teste piloto_entra_antes_da_fisica)
        if self.piloto_formula.is_some() && brain_fires && !intents.is_empty() {
            let (_l1_raw, cfc_in, kan_in) = self.brain.download_debug();
            let mut x = [0.0f32; 192];
            x[..96].copy_from_slice(&cfc_in[..96]);
            let n_kan = kan_in.len().min(96);
            x[96..96 + n_kan].copy_from_slice(&kan_in[..n_kan]);
            if let Some(pl) = self.piloto_formula.as_mut() {
                // Com portão (piloto_gated.json): fora do domínio conhecido o piloto
                // ABSTÉM-SE e a decisão daquele tick fica com o cérebro, que já rodou.
                // Sem referências no arquivo, `agir_com_portao` nunca abstém — o
                // comportamento do v1 fica idêntico (ver piloto_linear.rs).
                if let Some(y) = pl.agir_com_portao(&x) {
                    let mut v = intents[0];
                    v[0] = y[0];
                    v[1] = y[1];
                    v[2] = y[2];
                    intents[0] = v;
                    self.last_intents[0] = v;
                }
            }
        }

        Ok(LifePilots { t_dl_outer })
    }
}

impl GpuCtx {
    /// Fly-brain override of the intents (`--fly-brain` / reflex readout) and the modular intent dump.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fly_override(&mut self, cx_intents_and_commands: &mut IntentsCommands, cx_life_data_and_pilots: &mut LifePilots, cpu_phases: &mut Vec<(&'static str, f32)>, n: usize) {
        let IntentsCommands { ref fly_cmd, ref mut intents, .. } = *cx_intents_and_commands;
        let LifePilots { t_dl_outer, .. } = *cx_life_data_and_pilots;
        // ── FLY BRAIN OVERRIDE (`--fly-brain`, docs/FLY-MAP-BRAIN.md §2 and "Reflex
        // readout") ─────────────────────────────────────────────────────────────
        //
        // The three commands read out of the connectome REPLACE the fast brain's raw
        // intents, HERE, before `kan_eval` — so everything downstream (KAN, the slow
        // brain's modulation, the hippocampus bias, the steering filter, the clamps, the
        // gearbox) is bit-for-bit the pipeline a normal run uses. That is what makes this
        // an arm and not a second simulator: only the source of the three numbers changes.
        //
        // Same shape as the full override of `PILOTO_GANHO` below, and placed before the
        // assembly of `phys_states` for the same reason the pilot block is: an override
        // recorded after it never reaches the motor, it only contaminates `mem0`.
        //
        // `last_intents` moves with `intents`, or a tick on which the brain does not fire
        // (`--brain-skip > 1`) would replay the fast brain's last decision instead of the
        // map's.
        //
        // `apply_reflex_host_override` is the host half of `--fly-readout reflex`
        // ("Reflex readout"): with `throttle_is_none = false` and `sign = 1.0` (the
        // defaults, or `--fly-readout genome`) it is a bit-exact no-op, so a run that
        // never asks for the reflex arm sees exactly the numbers it always did. It
        // applies to both command sources — the rate map (`--fly-brain`) and Astra's
        // event-driven LIF (`--fly-spiking`), which write into the same `fly_cmd`.
        if (fly_brain() || fly_spiking()) && fly_cmd.len() == n {
            let throttle_is_none =
                universe::fly_map::readout_reflex_on() && fly_reflex_throttle_is_none();
            let cruise = fly_cruise_throttle();
            let sign = fly_reflex_sign();
            let alpha = fly_reflex_alpha();
            let gain = fly_reflex_gain();
            if self.fly_reflex_adapt.len() < n {
                self.fly_reflex_adapt
                    .resize(n, universe::fly_map::ReflexAdaptation::default());
            }
            for i in 0..n {
                let mut v = intents[i];
                let cmd = universe::fly_map::apply_reflex_host_override(
                    fly_cmd[i],
                    throttle_is_none,
                    cruise,
                    sign,
                );
                v[0] = cmd[0];
                // `alpha == 0.0` and `gain == 1.0` (the defaults) make this the identity, so a
                // run that does not ask for adaptation keeps the previous numbers exactly.
                v[1] = self.fly_reflex_adapt[i].step(cmd[1], alpha, gain);
                v[2] = cmd[2];
                intents[i] = v;
                if self.last_intents.len() == n {
                    self.last_intents[i] = v;
                }
            }
        }

        // `--mod-intent-dump`: the raw motor intents that enter the motor mapping below.
        if let Some(w) = self.mod_intent_dump.as_mut() {
            use std::io::Write;
            for row in intents.iter().take(n) {
                for v in &row[..3] {
                    let _ = w.write_all(&v.to_le_bytes());
                }
            }
            let _ = w.flush();
        }
        if let Some(t) = t_dl_outer {
            cpu_phases.push(("cpu.digest_loop", t.elapsed().as_secs_f32() * 1000.0));
        }
    }
}

/// What `GpuCtx::assemble_phys_states` hands to the rest of the tick.
pub(crate) struct PhysAssembly {
    pub(crate) phys_states: Vec<universe::gpu::physics::PhysicsStateGpu>,
    pub(crate) selected_motor_trace: Option<crate::native_action::MotorTrace>,
    pub(crate) t_asm: Option<std::time::Instant>,
}

impl GpuCtx {
    /// Assembly of every being's `PhysicsStateGpu` from the brain intents, KAN, slow modulation, reverse
    /// controller and native action (the two-submission path); the pilot override above must precede it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_phys_states(&mut self, cx_intents_and_commands: &mut IntentsCommands, prints_this_tick: bool, diagnostic_sample: bool, states: &mut Vec<BeingState>, n: usize, dt: f32, kan_knots: &[[f32; KAN_OUT_KNOTS]; 3]) -> PhysAssembly {
        let IntentsCommands { ref intents, ref slow_out, .. } = *cx_intents_and_commands;
        let t_asm = prints_this_tick.then(std::time::Instant::now);
        let diagnostic_being =
            diagnostic_sample.then(|| self.driving_diagnostics.as_ref().unwrap().selected);
        let mut selected_motor_trace: Option<MotorTrace> = None;
        // MARCA-ORDEM-FISICA (lida pelo teste piloto_entra_antes_da_fisica)
        let phys_states: Vec<PhysicsStateGpu> = (0..n)
            .map(|i| {
                let mut s = states[i].phys;
                let intent = &intents[i];
                // ── SLOW half modulation (System 2) ─────────────────────────────
                // Same three roles as `motor.rs`: aggression adds to the throttle, the cap
                // limits the throttle and the bias shifts the steering. The magnitudes (0.5 /
                // 0.8 / 0.20) are the same as there — this isn't a new tweak, it's the same
                // contract.
                //
                // Measured note: `throttle_cap` stayed locked at 1.0 for the whole life of the
                // project because `slow[1]` was never positive (init with 100% negative
                // weights). Only now can it act.
                // No life: the being stops. It isn't a points penalty — it's the end of its time.
                if states[i].life_left <= 0.0 {
                    s.throttle = 0.0;
                    s.brake_cmd = 1.0;
                    s.steer = 0.0;
                    s.dt = dt;
                    return s;
                }

                if self.brain_control_direct {
                    let command = brain_backend::direct_motor_command([
                        intents[i][0],
                        intents[i][1],
                        intents[i][2],
                    ]);
                    s.throttle = command.throttle;
                    s.steer = command.steer;
                    s.brake_cmd = command.brake;
                    s.dt = dt;
                    return s;
                }

                let slow = if slow_ablated() {
                    [0.0; 3]
                } else {
                    slow_out.get(i).copied().unwrap_or([0.0; 3])
                };
                // Slow brain's authority over the steering, parametrizable.
                //
                // It used to be a fixed ±0.20 — too weak for the measured problem: the steering
                // ELECTED by selection locks at +0.63, and ±0.20 doesn't release it. The slow half
                // is the only part of the brain with temporal memory (the state that knows "I'm
                // already in the curve"). If, with real authority, it releases the steering, the
                // cap was the architecture suffocating the memory; if it still doesn't release
                // even with authority, the cap is the small brain.

                // ── C1: SECTOR HIPPOCAMPUS (docs/PRD-CEREBRO-NEUROMOD.md §C1) ────
                //
                // ORDER IS THE CONTRACT: KAN → slow → **hippocampus** → steering
                // smoothing → clamps. The PRD fixes it (§3, "merge") and so does the
                // mechanism: the bias is a COMMAND correction, so it has to land while
                // the command is still a raw number, before `alfa` filters the steering
                // and before the clamps decide what the motor may receive. Applied after
                // the slow brain because the slow half is the modulator of record here —
                // the hippocampus corrects the command the whole brain arrived at, it
                // does not compete with one stage of it.
                //
                // `hip_bias` already carries `HIP_AUTHORITY` (0.5) and is exactly
                // `[0, 0, 0]` when the organ is off, so these three lines are a no-op on
                // the default path — see `hippocampus_bias`.
                let hip_bias = self.hippocampus_bias(i);
                // Steering smoothing: `prev*(1-α) + new*α`.
                //
                // With α=0.50 the command takes ~4 ticks to reach 90% of a new target, which is
                // enough hysteresis to SUSTAIN a locked steering even when the brain is already
                // asking to release it. Measured: the being turns right in 74% of the frames
                // (mean +0.40) and circles inside the track, stalling progress at 265 m. As a
                // parameter it lets us separate the brain's fault from the filter's fault.
                let is_reversing = states[i].reverse_timer > 0.0;
                let in_lockout = states[i].post_reverse_lockout > 0.0;
                let speed_now = (s.vel[0].powi(2) + s.vel[2].powi(2)).sqrt();
                let head = if motor_head_linear() {
                    MotorHead::Linear
                } else {
                    MotorHead::Spline(self.per_being_heads.get(i).unwrap_or(kan_knots))
                };
                let mapped = map_native_action(NativeActionInput {
                    raw_intent: [intent[0], intent[1], intent[2]],
                    slow_output: slow,
                    hip_bias,
                    previous_steer: states[i].prev_steer,
                    speed_mps: speed_now,
                    steering_alpha: STEER_ALPHA.load(Ordering::Relaxed),
                    slow_steering_authority: SLOW_STEER_AUTH.load(Ordering::Relaxed),
                    head,
                    throttle_arbitration: if throttle_arbitration_signed() {
                        ThrottleArbitration::Signed
                    } else {
                        ThrottleArbitration::Legacy
                    },
                });
                let mut motor_trace =
                    (diagnostic_being == Some(i)).then(|| MotorTrace::from_mapping(mapped));
                let mut override_cause = OverrideCause::None;

                if is_reversing {
                    // Reverse active: full override, pedal fixed at 0.75, gear=0.
                    // Steering ALTERNATES side on each re-triggered reverse (re_falhas odd =
                    // left) — exiting straight sent the car back to the SAME corner (measured).
                    s.throttle = universe::config::iara::reverse_maneuver::PEDAL;
                    s.steer = if states[i].re_falhas == 0 {
                        0.0
                    } else if states[i].re_falhas % 2 == 1 {
                        -0.6
                    } else {
                        0.6
                    };
                    s.brake_cmd = 0.0;
                    s.current_gear = 0;
                    override_cause = OverrideCause::Reverse;
                } else if in_lockout {
                    // Post-reverse: throttle capped at 0.8.
                    s.throttle = mapped.command.throttle.min(0.8);
                    s.steer = mapped.command.steer;
                    s.brake_cmd = mapped.command.brake;
                    override_cause = OverrideCause::PostReverseLockout;
                    if s.current_gear <= 1 {
                        s.current_gear = 2;
                    }
                } else {
                    // Normal mode: full neural intent. NO crutches.
                    s.throttle = mapped.command.throttle;
                    s.steer = mapped.command.steer;
                    s.brake_cmd = mapped.command.brake;
                    // PHANTOM PILOT (pilots.rs): overrides everything. It isn't a production crutch
                    // — it's a diagnostic instrument, enabled only by flag, to answer "can the body
                    // do it?".
                    let pg = PILOTO_GANHO.load(Ordering::Relaxed);
                    if pg != 0.0 {
                        let pos2d = bevy::math::Vec2::new(s.pos[0], s.pos[2]);
                        // Pure-pursuit controller: aims at a point L meters ahead on the
                        // racing line and corrects by heading, not by lateral deviation. Avoids the
                        // `lookahead_offset` bug that mixes longitudinal error with lateral error
                        // when the car is behind the lookahead point. Adaptive L: more
                        // distance at high speed to smooth it out.
                        let l_lookahead = (speed_now * 2.5).clamp(20.0, 45.0);
                        let tgt = self.racing_line.lookahead_point(pos2d, l_lookahead);
                        let thr_base = PILOTO_THR.load(Ordering::Relaxed);
                        let (steer, thr, brk) = crate::pilots::piloto_fantasma_comando(
                            pg,
                            thr_base,
                            s.pos[0],
                            s.pos[2],
                            s.fwd[0],
                            s.fwd[2],
                            tgt.x,
                            tgt.y, // Vec2.y = world Z
                            speed_now,
                            states[i].phantom_d_min,
                        );
                        s.steer = steer;
                        s.throttle = thr;
                        s.brake_cmd = brk;
                        override_cause = OverrideCause::PhantomPilot;
                    }
                    if s.current_gear <= 1 {
                        s.current_gear = 2;
                    }
                    if s.current_gear > 2 && speed_now < 3.0 {
                        s.current_gear -= 1;
                    }
                }
                // ── D4: HIDDEN DAMAGE (see DANO_ESCALA in statics.rs) ─────────────
                // Accumulates from high revs and walls; degrades throttle and steering. Applied
                // AFTER the command branches (affects what reaches the physics, including in
                // reverse) and BEFORE the gearbox (the RPM reading doesn't change in the same
                // tick).
                let dano_escala = DANO_ESCALA.load(Ordering::Relaxed);
                if self.organism.is_none() && dano_escala > 0.0 && states[i].life_left > 0.0 {
                    let rpm_frac = states[i].phys.current_rpm / states[i].phys.max_rpm.max(1.0);
                    let mut inc = 0.0f32;
                    if rpm_frac > 0.9 {
                        inc += 0.00015 * ((rpm_frac - 0.9) / 0.1).min(1.5);
                    }
                    if states[i]
                        .dist_wall_f
                        .min(states[i].dist_wall_l.min(states[i].dist_wall_r))
                        < 3.0
                    {
                        inc += 0.0004;
                    }
                    // C0: the increment after the 1.0 clamp, which is the damage the
                    // being actually took — `inc * dano_escala` overstates it at the cap.
                    let damage_before = states[i].dano;
                    states[i].dano = (states[i].dano + inc * dano_escala).min(1.0);
                    self.lap_damage[i] = states[i].dano - damage_before;
                    let d = states[i].dano;
                    s.throttle = s.throttle * (1.0 - 0.5 * d);
                    s.steer = s.steer * (1.0 - 0.3 * d);
                    if d > 0.0 && override_cause == OverrideCause::None {
                        override_cause = OverrideCause::Damage;
                    }
                }
                // ── GEARBOX (parity with motor.rs:2451-2494) ───────────────────────
                // This pipeline's physics ALWAYS had a 6-gear box (gear_ratio in
                // physics_power_*.wgsl moves the force), but nothing here shifted up: only the
                // "≥2" floor and the <3 m/s drop above. Gear 2's physical ceiling:
                // v_max = (8500+250)rpm ÷ (3.8×3.7) × 0.33 m = 21.5 m/s — and the real peak
                // measured from the population was 21.9 m/s, pinned at the limiter. Bevy solves
                // it with RPM auto-shift + neural override; ported here behind
                // `--cambio auto|neural` (default locked until the A/B validates it).
                let modo_cambio = CAMBIO_MODO.load(Ordering::Relaxed);
                if modo_cambio > 0 && !is_reversing {
                    let rpm = states[i].phys.current_rpm;
                    let max_rpm = states[i].phys.max_rpm.max(1.0);
                    // Clutch engaged ≈ gear ≥2 and v > 3.5 m/s. Bevy uses wheel_rpm>1200,
                    // which at gear 2 (ratio 12) is v > 3.33 — same-order approximation.
                    let engaged = s.current_gear >= 2 && speed_now > 3.5;
                    states[i].shift_cooldown = (states[i].shift_cooldown - dt).max(0.0);
                    if states[i].shift_cooldown <= 0.0 {
                        let mut req: i32 = 0;
                        let teto = CAMBIO_TETO.load(Ordering::Relaxed);
                        if engaged && rpm > max_rpm * 0.85 && s.current_gear < teto {
                            req = 1; // auto-upshift (motor.rs:2476)
                        } else if engaged && rpm < max_rpm * 0.30 && s.current_gear > 2 {
                            req = -1; // auto-downshift (motor.rs:2480)
                        } else if modo_cambio == 2 && engaged {
                            // Neural EDGE override (motor.rs:2484-2487): intent[3] rises,
                            // intent[4] falls — the first two blind L2 lines gain a function.
                            if intent[3] > 0.5
                                && states[i].shift_up_prev <= 0.5
                                && s.current_gear < teto
                            {
                                req = 1;
                            } else if intent[4] > 0.5
                                && states[i].shift_down_prev <= 0.5
                                && s.current_gear > 2
                            {
                                req = -1;
                            }
                        }
                        if req != 0 {
                            s.current_gear =
                                (s.current_gear as i32 + req).clamp(2, teto as i32) as u32;
                            states[i].shift_cooldown = 0.35;
                        }
                        // prev ONLY updates when the shift was actually possible (cooldown zeroed,
                        // outside reverse): an edge that rises DURING cooldown/reverse stays
                        // "pending" and fires on the first valid window. Always updating used to
                        // swallow the edge (prev turned 1 before the window opened) — found in the
                        // P1.9 validation battery, two sites (cooldown and post-reverse).
                        states[i].shift_up_prev = intent[3];
                        states[i].shift_down_prev = intent[4];
                    }
                }
                // Peak telemetry (proof of life for the gearbox — see statics.rs).
                if speed_now > VEL_PICO.load(Ordering::Relaxed) {
                    VEL_PICO.store(speed_now, Ordering::Relaxed);
                }
                if s.current_gear > MARCHA_PICO.load(Ordering::Relaxed) {
                    MARCHA_PICO.store(s.current_gear, Ordering::Relaxed);
                }
                // ── RAW OVERRIDE, the last in the chain ───────────────────────
                // Comes after ALL the branches (normal, reverse, lockout, phantom pilot) because
                // the question it answers is about the BODY: given this exact command reaching
                // the physics, does the car turn? Anything between the value and the
                // `PhysicsStateGpu` would be one more variable to suspect.
                // Sensory pilot: overrides the whole brain.
                if PILOTO_SENSOR.load(Ordering::Relaxed) != 0.0 {
                    s.steer = states[i].sensor_steer;
                    s.throttle = states[i].sensor_thr;
                    s.brake_cmd = states[i].sensor_brk;
                    if s.current_gear <= 1 {
                        s.current_gear = 2;
                    }
                    override_cause = OverrideCause::SensorPilot;
                }
                let ke = STEER_ESCALA.load(Ordering::Relaxed);
                if ke > 0.0 {
                    s.steer = (s.steer * ke).clamp(-1.0, 1.0);
                    override_cause = OverrideCause::SteerScale;
                }
                let sf = STEER_FIXO.load(Ordering::Relaxed);
                if sf != 0.0 {
                    s.steer = sf.clamp(-1.0, 1.0);
                    override_cause = OverrideCause::FixedSteer;
                }
                let tf = THR_FIXO.load(Ordering::Relaxed);
                if tf != 0.0 {
                    s.throttle = tf.clamp(0.0, 1.0);
                    s.brake_cmd = 0.0;
                    override_cause = OverrideCause::FixedThrottle;
                }
                if let Some(trace) = motor_trace.take() {
                    let mut trace = trace;
                    if is_reversing {
                        trace.mark_reverse_override();
                    }
                    selected_motor_trace = Some(trace.with_final_command(
                        MotorCommandValue::new(s.throttle, s.steer, s.brake_cmd),
                        override_cause,
                    ));
                }
                s.dt = dt;
                s
            })
            .collect();

        PhysAssembly { phys_states, selected_motor_trace, t_asm }
    }
}

impl GpuCtx {
    /// Observation lab (`--observe`), hippocampus rows, open-loop wave recording (`--record-wave`) and
    /// the activation sampling (`--activation`) of this tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recorders_and_activation(&mut self, cx_intents_and_commands: &mut IntentsCommands, cx_assemble_phys_states: &mut PhysAssembly, brain_fires: bool, states: &mut Vec<BeingState>, n: usize, tick_idx: usize) {
        let IntentsCommands { ref intents, .. } = *cx_intents_and_commands;
        let PhysAssembly { ref phys_states, .. } = *cx_assemble_phys_states;
        // ── LABORATÓRIO DE OBSERVAÇÃO (`--observar`) ──────────────────────────
        // Grava a cadeia neural COMPLETA do ser 0 neste tick, em f32 cru:
        //   [tick, speed, rpm, gear, engine_temp, throttle, steer, brake, life, joy,
        //    onda_cfc(96) canais 0..96 pós-KAN+CfC (i8 como f32),
        //    onda_kan(96) canais 96..192 pós-KAN,
        //    l1_raw(96)   acumulador L1 pré-tanh,
        //    intent(96)   final_intent pós-tanh (0..48=L2, 48..96=bypass)] = 394 f32.
        // Só quando o cérebro disparou (senão a linha repetiria a decisão anterior).
        // O bloco do PILOTO POR FÓRMULA já rodou lá em cima (antes de `phys_states`),
        // então `intents[0]` aqui já é a decisão da fórmula — o obs.f32 grava o que
        // de fato foi ao motor.
        if self.obs_writer.is_some() && brain_fires {
            let (l1_raw, cfc_in, kan_in) = self.brain.download_debug();
            let p = &phys_states[0];
            let st = &states[0];
            let mut row: Vec<f32> = Vec::with_capacity(394);
            row.extend_from_slice(&[
                tick_idx as f32,
                (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt(),
                p.current_rpm,
                p.current_gear as f32,
                p.engine_temp,
                p.throttle,
                p.steer,
                p.brake_cmd,
                st.life_left as f32,
                st.joy_tick,
            ]);
            row.extend_from_slice(&cfc_in); // 96
            row.extend_from_slice(&kan_in[..96.min(kan_in.len())]); // 96
            row.extend_from_slice(&l1_raw); // 96
            row.extend_from_slice(&intents[0]); // 96
            debug_assert_eq!(row.len(), 394);
            use std::io::Write as _;
            if let Some(w) = self.obs_writer.as_mut() {
                let _ = w.write_all(bytemuck::cast_slice(&row));
            }
        }

        // ── C1: HIPPOCAMPUS OBSERVATION (`hip_gen<N>.f32`) ─────────────────────
        //
        // Being 0 only, every tick, `HIP_OBS_COLS` f32 per row:
        //   [tick, sector, mem[s](4), mem[s+1](4), bias(3)]
        // `obs.f32` is deliberately NOT touched: it is 394 fixed columns and tools index
        // into it by offset, so a 395th column would silently shift every one of them.
        //
        // Written EVERY tick, not only when the brain fires (unlike `obs.f32` above): the
        // memory and the bias exist on every tick regardless of `brain_skip`, and a file
        // sampled on the brain's schedule could not be read against a per-tick lap trace.
        //
        // The bias here is recomputed rather than carried out of the command closure —
        // 27 multiply-adds against the borrow gymnastics of threading a value out of a
        // `map()` that already borrows `self`. It is the same function, so the row cannot
        // drift from what the commands actually received — which also means the three
        // bias columns are POST-authority (already × `HIP_AUTHORITY` = 0.5), i.e. the
        // number that was added to the command, not the raw `tanh` output. Divide by 0.5
        // to recover the organ's own output.
        if self.hip_writer.is_some() && !self.hip_mem.is_empty() {
            use universe::gpu::hippocampus as hip;
            let sector = self.hip_mem[0].read_sector();
            let here = self.hip_mem[0].slot(sector);
            let next = self.hip_mem[0].slot(sector + 1);
            let b = self.hippocampus_bias(0);
            let mut row: Vec<f32> = Vec::with_capacity(hip::HIP_OBS_COLS);
            row.push(tick_idx as f32);
            row.push(sector as f32);
            row.extend_from_slice(&here);
            row.extend_from_slice(&next);
            row.extend_from_slice(&b);
            debug_assert_eq!(row.len(), hip::HIP_OBS_COLS);
            use std::io::Write as _;
            if let Some(w) = self.hip_writer.as_mut() {
                let _ = w.write_all(bytemuck::cast_slice(&row));
            }
        }

        // ── OPEN-LOOP WAVE RECORDING (`--record-wave`) ──────────────────────────
        // Records the raw 192-channel sensory wave for being 0, plus the three
        // commands the recording being actually issued (`intents[0][0..3]`, the same
        // raw pre-KAN values `obs.f32` stores at columns 298..301). Gated on
        // `brain_fires` for the same reason `--observe` is: on a skipped tick
        // `intents` is a copy of the last decision, not a fresh one, and recording it
        // again would duplicate a row instead of adding information — this also keeps
        // `wave.f32` in row-for-row lockstep with `obs.f32`, which is what lets Task 5
        // cross-check one against the other.
        //
        // Reuses `percept.read_after_submit` exactly as `--audit-vision` does above
        // (same function, same `map_async` → `poll` → `recv` path) rather than adding a
        // second readback route for the same buffer.
        if self.wave_writer.is_some() && brain_fires {
            use universe::gpu::perception::WAVE_U32S;
            let bytes = (n * WAVE_U32S * 4) as u64;
            let ondas = self.percept.read_after_submit(&self.device, n, bytes);
            if let Some(wave0) = ondas.first() {
                let wave_f32: Vec<f32> = wave0.iter().map(|&v| v as f32).collect();
                let intent = [intents[0][0], intents[0][1], intents[0][2]];
                if let Some(w) = self.wave_writer.as_mut() {
                    let _ = universe::gpu::wave_record::write_row(w, &wave_f32, &intent);
                }
            }
        }

        // ── AMOSTRAGEM DE MÉTRICAS DE ATIVAÇÃO (E4, `--ativacao`) ───────────────
        //
        // Só roda quando `ATIVACAO_ON` está ligado E o cérebro disparou neste tick
        // (senão `intents` é uma cópia da última decisão — amostrar de novo seria
        // amostra duplicada, não amostra nova) E o tick bate no período configurado
        // (`ATIVACAO_N`, padrão 64). Custo real quando ligado:
        //   - L2 (`intents[0..48]`): ZERO round-trip extra — `intents` já foi lido de
        //     volta da GPU alguns parágrafos acima, todo tick em que o cérebro dispara,
        //     independente desta flag. Só reaproveita o `Vec` que já existe em CPU.
        //   - L1 (`buf_cfc`): round-trip extra de verdade (`download_cfc_state` monta
        //     encoder+staging+map própria) — é o único custo real desta seção, e só
        //     ocorre 1 vez a cada `ATIVACAO_N` ticks.
        // Custo quando DESLIGADO (padrão): zero — nem o `if` de dentro roda.
        if ATIVACAO_ON.load(Ordering::Relaxed) && brain_fires {
            let stride = ATIVACAO_N.load(Ordering::Relaxed).max(1);
            if (tick_idx as u32) % stride == 0 {
                // Distância à parede mais próxima (min dos 3 raios já calculados no topo
                // do tick, gravados em `states[i].dist_wall_*`) — mesmo dado que alimenta
                // ch118/119/123, reaproveitado aqui sem raio novo.
                let dist_parede = |i: usize| {
                    states[i]
                        .dist_wall_l
                        .min(states[i].dist_wall_r)
                        .min(states[i].dist_wall_f)
                };
                if intents.len() == n {
                    for (i, row) in intents.iter().enumerate() {
                        self.l2_samples.push(row[0..48].to_vec());
                        // L2 nunca pula por NaN (só L1 tem essa guarda) — lockstep
                        // garantido: um push de contexto por push de amostra.
                        self.regiao_l2.push(contexto_regiao(
                            &self.track_curvatura,
                            &states[i].phys,
                            dist_parede(i),
                        ));
                    }
                }
                // Estado CfC de L1 — único readback extra desta seção.
                let cfc = self.brain.download_cfc_state(n);
                for (i, row) in cfc.iter().enumerate() {
                    if row.iter().any(|v| !v.is_finite()) {
                        eprintln!(
                            "[ativacao] ERRO: NaN/Inf no estado L1 (CfC) do ser {i} no tick {tick_idx} — amostra descartada."
                        );
                        self.nan_seres.insert(i);
                        continue;
                    }
                    self.l1_samples.push(row.clone());
                    // Mesmo `continue` acima pula ESTE push também — l1_samples e
                    // regiao_l1 crescem sempre juntos, nunca desalinham.
                    self.regiao_l1.push(contexto_regiao(
                        &self.track_curvatura,
                        &states[i].phys,
                        dist_parede(i),
                    ));
                }
                // Comandos motores do "campeão" (ser 0) — para entropia de política.
                // `phys_states[0]` já tem o comando FINAL (pós axiom_policy/piloto/
                // override), antes da física consumi-lo — é o que realmente foi
                // mandado ao corpo neste tick.
                if n > 0 {
                    let p = &phys_states[0];
                    self.policy_samples.push([p.throttle, p.steer, p.brake_cmd]);
                }
            }
        }

        // Atualiza steer e stagnation.
    }
}

