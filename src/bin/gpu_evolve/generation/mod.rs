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
pub(crate) mod save;
pub(crate) mod report;
pub(crate) mod held_out;
pub(crate) mod fitness;
pub(crate) mod evolve;
pub(crate) mod activation;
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
#[allow(unused_imports)]
pub(crate) use save::*;
#[allow(unused_imports)]
pub(crate) use report::*;
#[allow(unused_imports)]
pub(crate) use held_out::*;
#[allow(unused_imports)]
pub(crate) use fitness::*;
#[allow(unused_imports)]
pub(crate) use evolve::*;
#[allow(unused_imports)]
pub(crate) use activation::*;

/// One generation: track rotation, replay, genomes to GPU, spawn, the tick loop, fitness,
/// reports, save, held-out and selection + mutation — in the original order.
pub(crate) fn run_generation(cli: &mut Cli, su_fly: &mut FlyPlan, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_gate: &mut TrackGate, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, su_loop: &mut LoopState, generation_idx: usize) {
    let mut g_track = generation::track::begin(cli, su_bench, su_world, su_ctx, su_pop, su_loop, generation_idx);
    let mut g_replay = generation::replay::open_writers(cli, su_fly, su_bench, su_world, su_ctx, su_pop, &mut g_track, generation_idx);
    let mut g_engines = generation::upload::engines_and_costs(cli, su_ctx, su_rec, su_pop, &mut g_track);
    generation::upload::to_gpu(cli, su_fly, su_bench, su_ctx, su_pop, &mut g_track, &mut g_engines, generation_idx);
    let mut g_start = generation::spawn::start_states(cli, su_bench, su_school, su_world, su_ident, &mut g_track, generation_idx);
    let mut g_states = generation::spawn::being_states(cli, su_bench, su_world, su_pop, su_ident, &mut g_track, &mut g_start, generation_idx);
    let mut g_eco = generation::spawn::hostile_and_ecology(cli, su_world, su_ctx, &mut g_track, &mut g_start, &mut g_states);
    let mut g_acc = generation::episode::accumulators(cli, su_world, &mut g_track, &mut g_states, generation_idx);
    let mut g_taxi = generation::episode::taxi_setup(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_loop, &mut g_track, &mut g_start, &mut g_states, generation_idx);
    let mut g_warm = generation::episode::warm_up(cli, su_ctx, su_pop, su_ident, su_loop, &mut g_track, &mut g_states, &mut g_eco, &mut g_acc, generation_idx);
    let mut g_ticks = tick::run_ticks(cli, su_world, su_ctx, su_rec, su_pop, su_ident, su_loop, &mut g_track, &mut g_replay, &mut g_engines, &mut g_states, &mut g_eco, &mut g_acc, &mut g_warm);
    let mut g_fit = generation::fitness::base_fitness(cli, su_world, su_ctx, &mut g_track, &mut g_replay, &mut g_states, &mut g_acc, &mut g_ticks);
    generation::fitness::organism_scores(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_ident, su_loop, &mut g_track, &mut g_start, &mut g_states, &mut g_taxi, &mut g_ticks, &mut g_fit, generation_idx);
    let mut g_sel = generation::fitness::selection_scores(cli, su_bench, su_school, su_world, su_ctx, su_pop, su_loop, &mut g_track, &mut g_states, &mut g_taxi, &mut g_fit, generation_idx);
    let mut g_stats = generation::report::stats_and_population(cli, su_world, su_ctx, su_rec, su_loop, &mut g_track, &mut g_replay, &mut g_states, &mut g_acc, &mut g_fit, &mut g_sel);
    generation::report::hostile_telemetry(cli, su_world, su_ctx, su_loop, &mut g_states, &mut g_fit, &mut g_stats);
    let mut g_best = generation::save::save_best(cli, su_bench, su_pop, &mut g_track, &mut g_sel);
    let mut g_rep = generation::report::generation_report(cli, su_world, su_ctx, su_loop, &mut g_track, &mut g_states, &mut g_acc, &mut g_stats, &mut g_best);
    generation::report::survival_report(cli, su_world, su_ctx, &mut g_track, &mut g_states, &mut g_acc, &mut g_fit, &mut g_stats, &mut g_rep);
    generation::activation::slow_report(su_ctx, &mut g_stats);
    generation::activation::activation_report(cli, su_ctx, su_rec, su_pop, &mut g_fit, &mut g_sel, &mut g_stats, &mut g_best);
    generation::held_out::tau_and_held_out(cli, su_world, su_ctx, su_rec, su_pop, su_loop, &mut g_track, &mut g_states, &mut g_fit, &mut g_sel, g_stats, &mut g_best);
    generation::evolve::select_and_mutate(cli, su_bench, su_school, su_gate, su_pop, su_ident, su_loop, &mut g_track, &mut g_sel, generation_idx);
}

