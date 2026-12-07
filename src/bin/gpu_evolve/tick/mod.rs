//! The tick loop of one generation, host side. Each tick: plasticity freeze, the GPU post-tick
//! chain request, `GpuCtx::tick` (all GPU kernels, see `context.rs`), the leader replay frame,
//! the per-being host tail (`being.rs`), the ecology step, the panel snapshot and organism
//! snapshots. Moved verbatim from the generation loop (modsplit step 7).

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

pub(crate) mod being;
pub(crate) mod chain;
pub(crate) mod ecology_step;
pub(crate) mod gpu_step;
pub(crate) mod replay_frame;
#[allow(unused_imports)]
pub(crate) use being::*;
#[allow(unused_imports)]
pub(crate) use ecology_step::*;
#[allow(unused_imports)]
pub(crate) use gpu_step::*;
#[allow(unused_imports)]
pub(crate) use replay_frame::*;

/// What `run_ticks` hands to the rest of the run.
pub(crate) struct TickLoopOut {
    pub(crate) episode_end_reason: &'static str,
    pub(crate) executed_ticks: usize,
}

/// The N ticks of a generation (from the first tick of a resumed run): returns the executed
/// tick count and why the episode ended.
pub(crate) fn run_ticks(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_replay: &mut ReplayOfGen, g_engines: &mut EnginesOfGen, g_states: &mut StatesOfGen, g_eco: &mut EcologyOfGen, g_acc: &mut Accumulators, g_warm: &mut WarmUp) -> TickLoopOut {
    let mut g_tl = loop_header(cli, su_world, su_ctx, g_acc, g_warm);
    batch::set_tick_loop(true);
    for tick_i in g_warm.first_tick..cli.n_ticks {
        if tick_once(cli, su_world, su_ctx, su_rec, su_pop, su_ident, su_loop, g_track, g_replay, g_engines, g_states, g_eco, g_acc, &mut g_tl, tick_i) {
            break;
        }
    }
    batch::set_tick_loop(false);
    TickLoopOut { episode_end_reason: g_tl.episode_end_reason, executed_ticks: g_tl.executed_ticks }
}

/// What `loop_header` hands to the rest of the tick.
pub(crate) struct TickLoop {
    pub(crate) dt: f32,
    pub(crate) executed_ticks: usize,
    pub(crate) gpu_chain_ok: bool,
    pub(crate) episode_end_reason: &'static str,
}

/// Per-generation tick-loop values: dt, the executed-tick counter, whether the GPU post-tick chain
/// runs this generation (and its track upload), and the end reason.
pub(crate) fn loop_header(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, g_acc: &mut Accumulators, g_warm: &mut WarmUp) -> TickLoop {
    let Cli { ref mut fantasma_on, organism_taxi, .. } = *cli;
    let FirstWorld { ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Accumulators { ref portais, .. } = *g_acc;
    let WarmUp { first_tick, .. } = *g_warm;
    let dt = 1.0_f32 / 64.0;
    let executed_ticks = first_tick;
    // gputick S4: the post-tick chain (progress, hole contact, sectors, laps, refuel,
    // life gain) runs on the GPU when nothing host-only takes part in it.
    let gpu_chain_ok = !organism_taxi && !*fantasma_on && !hippocampus_on();
    if gpu_chain_ok {
        ctx.set_chain_track(&world, &portais);
    }
    let episode_end_reason = "horizon";
    TickLoop { dt, executed_ticks, gpu_chain_ok, episode_end_reason }
}

/// One tick of one generation, host side, in the original order. Returns `true` when the
/// episode ends early (organism-taxi extinction), which breaks the tick loop.
pub(crate) fn tick_once(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_replay: &mut ReplayOfGen, g_engines: &mut EnginesOfGen, g_states: &mut StatesOfGen, g_eco: &mut EcologyOfGen, g_acc: &mut Accumulators, g_tl: &mut TickLoop, tick_i: usize) -> bool {
    let mut tk_gpu = tick::gpu_step::gpu_tick(cli, su_world, su_ctx, su_loop, g_track, g_states, g_acc, g_tl, tick_i);
    tick::replay_frame::record(su_ctx, g_replay, g_states, g_acc, tick_i);
    tick::being::all_beings(cli, su_world, su_ctx, su_rec, g_states, g_acc, &mut tk_gpu, tick_i);
    tick::ecology_step::step(cli, su_world, su_ctx, su_pop, su_ident, g_engines, g_states, g_eco, g_acc, tick_i);
    // ── modsplit: the not-yet-extracted rest of tick_once reads plain locals ──
    let Cli { n_seres, organism_taxi, ref out_dir, snapshot_every, .. } = *cli;
    let GpuSetup { ref mut ctx, ref painel, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref checkpoint_config, .. } = *su_ident;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let EcologyOfGen { ref mut ecology, .. } = *g_eco;
    let Accumulators { ref mut checkpoint, ref mut cruzamentos, ref mut dist_acum, ref mut lap_tracker, ref mut life_progress_max, ref mut pos_prev, ref mut prog_acum, ref mut prog_prev, ref mut voltas_reais, .. } = *g_acc;
    let TickLoop { ref mut episode_end_reason, ref mut executed_ticks, .. } = *g_tl;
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
    *executed_ticks = tick_i + 1;
    if organism_taxi
        && *executed_ticks % 64 == 0
        && ctx.organism_samples.iter().all(|s| s.values[29] == 0.0)
    {
        *episode_end_reason = "extinction";
        return true;
    }
    false
}

