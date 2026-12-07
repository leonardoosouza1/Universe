//! Start of one tick: organism sample request, plasticity freeze, the GPU post-tick chain request,
//! `GpuCtx::tick` (every kernel of the tick runs inside it, see `context.rs`) and the hand-off of
//! the chain result. Moved verbatim (modsplit step 7).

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

/// What `gpu_tick` hands to the rest of the run.
pub(crate) struct GpuTick {
    pub(crate) chain: Option<crate::context::ChainOut>,
}

/// Requests the organism sample / plasticity freeze, builds the GPU chain request, runs
/// `GpuCtx::tick` and takes the chain result of this tick.
pub(crate) fn gpu_tick(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, g_tl: &mut TickLoop, tick_i: usize) -> GpuTick {
    let Cli { centro_simetrico, lifetime_flags, n_seres, n_ticks, plasticity_freeze_after, snapshot_every, track_width, .. } = *cli;
    let FirstWorld { ref mut lap_dist, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LoopState { kan_knots_global, .. } = *su_loop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let Accumulators { ref mut checkpoint, ref mut dist_acum, ref mut life_progress_max, ref mut pos_prev, ref mut prog_acum, ref mut prog_prev, ref mut voltas_reais, .. } = *g_acc;
    let TickLoop { dt, gpu_chain_ok, .. } = *g_tl;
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
    let ok = ctx.tick(&mut *states, n_seres, dt, tick_i + 1, &kan_knots_global);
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
    GpuTick { chain }
}

