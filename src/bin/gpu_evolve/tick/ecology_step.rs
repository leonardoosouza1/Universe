//! Ecology step of one tick: births and deaths of the ecology runtime. Moved verbatim (modsplit
//! step 7).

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

/// Ecology runtime step of this tick.
pub(crate) fn step(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_ident: &mut CheckpointIdentity, g_engines: &mut EnginesOfGen, g_states: &mut StatesOfGen, g_eco: &mut EcologyOfGen, g_acc: &mut Accumulators, tick_i: usize) {
    let Cli { evolve_learning, evolving_body, lifetime_flags, n_ticks, organism_taxi, .. } = *cli;
    let FirstWorld { ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let CheckpointIdentity { ref evo_params, .. } = *su_ident;
    let EnginesOfGen { ref mut engines, .. } = *g_engines;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let EcologyOfGen { ref birth_positions, ref mut ecology, .. } = *g_eco;
    let Accumulators { ref mut checkpoint, ref mut cruzamentos, ref mut dist_acum, ref mut lap_tracker, ref mut life_progress_max, ref mut piece_stats, ref mut pos_prev, ref mut prog_acum, ref mut prog_prev, ref mut voltas_reais, .. } = *g_acc;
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
                        &mut *states,
                        &mut *genomes,
                        &mut *engines,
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
                    &mut *states,
                    &mut *genomes,
                    &mut *engines,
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

}

