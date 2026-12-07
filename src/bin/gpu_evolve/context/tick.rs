//! `tick()` and `tick_body`: one tick of the GPU context — host prep, the encoder (retina, perception,
//! digest, fly map, brain, slow brain), readback of intents, pilots, `phys_states` assembly,
//! recorders and physics. Moved verbatim (modsplit step 10).

#[allow(unused_imports)]
use super::*;

impl GpuCtx {
    /// Executa um tick do laço GPU.
    /// SEM muletas: sem escape_ticks, sem throttle forçado, sem curvature governor.
    /// O cérebro decide tudo.
    pub fn tick(
        &mut self,
        states: &mut Vec<BeingState>,
        n: usize,
        dt: f32,
        tick_idx: usize,
        kan_knots: &[[f32; KAN_OUT_KNOTS]; 3],
    ) -> bool {
        // gputick S6: every tick of a scenario inside a `--batch` tick loop takes part in
        // exactly one round; a tick that did not hand its work to the round (two-submission
        // path, organism, early return) still checks in, with nothing to submit.
        crate::batch::note_tick(tick_idx);
        // gputick S6c test hook (`--test-panic-tick`, batch only): panic mid tick loop.
        if TEST_PANIC_TICK.load(Ordering::Relaxed) == tick_idx as i64 {
            panic!("--test-panic-tick {tick_idx}: test panic inside the tick loop");
        }
        self.batch_arrived = false;
        let ok = self.tick_body(states, n, dt, tick_idx, kan_knots);
        if !self.batch_arrived {
            if let Some((id, b)) = crate::batch::active() {
                b.arrive(id, None);
            }
        }
        ok
    }

    pub(crate) fn tick_body(
        &mut self,
        states: &mut Vec<BeingState>,
        n: usize,
        dt: f32,
        tick_idx: usize,
        kan_knots: &[[f32; KAN_OUT_KNOTS]; 3],
    ) -> bool {
        if n == 0 || n > self.capacity {
            return false;
        }
        if self.organism.is_some() {
            return self
                .tick_organism(states, n, dt, tick_idx)
                .map_err(|error| eprintln!("resident tick {tick_idx}: {error}"))
                .is_ok();
        }
        let mut cx_start = self.tick_start(states, n, dt, tick_idx, kan_knots);
        let mut cx_body_channels = self.body_channels(&mut cx_start, states, n, dt, tick_idx);
        let mut cx_poses_and_distances = self.poses_and_distances(&mut cx_start, states, n);
        self.proprioception(&mut cx_start, &mut cx_body_channels, &mut cx_poses_and_distances, states, n);
        let mut cx_reverse_and_cfc = self.reverse_and_cfc(&mut cx_start, &mut cx_poses_and_distances, states, n, dt);
        let mut cx_encode_vision = match self.encode_vision(&mut cx_start, &mut cx_poses_and_distances, &mut cx_reverse_and_cfc, states, n, dt, kan_knots) { Ok(v) => v, Err(r) => return r };
        let cx_encode_brain = self.encode_brain(&mut cx_start, &mut cx_encode_vision, states, n, dt, tick_idx);
        // ── modsplit: the not-yet-extracted rest of tick_body reads plain locals ──
        let TickStart { cpu_phases, diagnostic_alive, fused, physics_ms, prints_this_tick, s5, tick_t0, total_gpu_ms, trace_sample, .. } = cx_start;
        let BodyChannels { .. } = cx_body_channels;
        let PosesDistances { pose_raw, race_fwd_dist, .. } = cx_poses_and_distances;
        let ReverseCfc { host_pose_words, host_race_in_words, host_slot_words, .. } = cx_reverse_and_cfc;
        let EncodeVision { enc, extra_bytes, fused_phys, t_rec_gpu, visual_alive, visual_sample, .. } = cx_encode_vision;
        let EncodeBrain { brain_fires, diagnostic_sample, fresh_neural_sample, legacy_slow, .. } = cx_encode_brain;
        if fused {
            return self.finish_fused_tick(
                enc,
                states,
                fused_phys,
                n,
                dt,
                prints_this_tick,
                tick_t0,
                t_rec_gpu,
                cpu_phases,
                s5,
                (host_slot_words, race_fwd_dist, host_race_in_words, host_pose_words),
            );
        }
        self.two_pass_tail(cpu_phases, diagnostic_alive, physics_ms, prints_this_tick, tick_t0, total_gpu_ms, trace_sample, pose_raw, enc, extra_bytes, t_rec_gpu, visual_alive, visual_sample, brain_fires, diagnostic_sample, fresh_neural_sample, legacy_slow, states, n, dt, tick_idx, kan_knots)
    }

}
