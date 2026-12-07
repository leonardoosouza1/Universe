//! Evolução genética de verdade dentro do laço todo-GPU.
//!
//! # O que este binário faz
//!
//! Roda ciclos de: N ticks (GPU) → avalia → seleciona → muta → repete.
//! A avaliação lê a posição final da física (CPU side) para calcular
//! distância acumulada com odômetro contínuo.
//!
//! # Fitness SEM DEGRAU
//!
//! Usa distância CONTÍNUA em metros (integral de |vel|×dt por tick).
//! NÃO usa contagem inteira de voltas — medido no passado: ir de 3,01 para
//! 3,99 voltas rendia fitness idêntica, cegando a seleção na faixa crítica.
//!
//! # População inicial
//!
//! Aleatória, gerada por `Genome::random(seed=índice)` com pesos N(0, σ=0.30).
//! Pesos zerados (BitLinear::new padrão) → rede nula → nenhum movimento.
//! σ=0.30 garante pelo menos ~30% de pesos com magnitude suficiente pra acionar
//! o cérebro. NÃO carrega CHAMPION.dna.
//!
//! # Persistência
//!
//! A cada geração salva o melhor genoma em `EVOLVE_BEST_GEN<N>.bin`.
//! Ao iniciar com `--retomar`, tenta carregar `EVOLVE_BEST_GEN*.bin` mais
//! recente e re-semente a população a partir dele.
//!
//! # Relatório
//!
//! Por geração: ≥1V, ≥2V, mediana, máximo, mortalidade.
//! Ao final: inclinação (OLS) com σ e teste de janela encolhida
//! (remove últimas 1, 2, 3 gens — se inclinação some, era artefato de janela).
//!
//! # Uso
//!
//!   cd ~/projects/LLM/Universe
//!   env -u DISPLAY nice -n 19 ./target/release/gpu_evolve \
//!       --beings 60 --ticks 20000 --gens 100
//!
//!   # Para retomar de onde parou:
//!   env -u DISPLAY nice -n 19 ./target/release/gpu_evolve \
//!       --beings 60 --ticks 20000 --gens 100 --resume

// gputick S6: in a `--batch` run every scenario thread writes its own stdout.log; these
// shadow the std print macros for this binary crate (`out_sink` routes to the thread's
// file when one is set, to stdout/stderr otherwise — unchanged for a solo run).
macro_rules! println {
    () => { $crate::out_sink::write(false, format_args!("\n")) };
    ($($a:tt)*) => { $crate::out_sink::write(false, format_args!("{}\n", format_args!($($a)*))) };
}
macro_rules! eprintln {
    () => { $crate::out_sink::write(true, format_args!("\n")) };
    ($($a:tt)*) => { $crate::out_sink::write(true, format_args!("{}\n", format_args!($($a)*))) };
}

use std::sync::atomic::Ordering;

mod audit;
mod body_evolution;
mod brain_backend;
mod cli;
mod cli_flags;
mod setup;
mod generation;
mod tick;
mod output;
#[cfg(test)]
mod cli_flags_tests;
mod competence_archive;
mod context;
mod cross_city_course;
mod diagnostic_candidates;
mod driving_diagnostics;
mod ecology_runtime;
mod escada;
mod fantasma;
mod genome_diagnostics;
mod bench_checkpoint;
mod bench_exam;
mod bench_run;
mod bench_stage;
mod bench_table;
mod ghost_bench;
mod genome_io;
mod eval;
mod helpers;
mod laps;
#[cfg(test)]
mod laps_tests;
mod multitrack;
mod piece_stats;
mod native_action;
mod objective_cost;
mod organism_checkpoint;
mod painel;
mod piloto_forja;
mod piloto_linear;
mod pilots;
mod pistas;
mod research_contract;
mod reverse_controller;
mod school_batch;
mod service_course;
mod starting_grid;
mod libm_probe;
mod statics;
mod survival;
#[cfg(test)]
mod tests;
mod batch;
mod out_sink;
mod tl;
mod types;
mod visual_telemetry;
mod wall_probes;

use context::GpuCtx;
use genome_io::{load_genome, population_seed_for, save_genome};
use pistas::{parse_pistas, pista_da_gen, spec_da_gen};
use starting_grid::{canonical_start, formation_slots};
use statics::*;
use types::BeingState;
#[allow(unused_imports)]
use eval::*;
#[allow(unused_imports)]
use helpers::*;
#[allow(unused_imports)]
use tick::chain::shadow_chain;

use universe::engine::SovereignEngine;
use universe::evolution::dna_genesis::default_kan_knots;
use universe::gpu::evolution::{EvoParams, GenResult, Genome, gen_stats, linear_slope};
use universe::gpu::taxi::TaxiMode;
use universe::world::VoxelWorld;

// ── Tipos locais (espelhando gpu_loop.rs) ────────────────────────────────────
//
// RetinaParamsGpu/PoseRaw, uniform_entry/storage_entry, pos_of e make_physics_state
// eram cópias LOCAIS idênticas às de gpu_loop.rs e cortex_evolve.rs — deduplicadas
// em E3 (REFACTOR_PLAN.md §2.3) para src/gpu/retina_types.rs, src/gpu/core.rs e
// src/gpu/physics.rs. Os três bins agora leem da mesma fonte. `BeingState` moveu
// para types.rs (usada por main.rs e context.rs); GpuCtx moveu para context.rs.
// Os demais imports antigos (SENSORY_WAVE_SIZE, RETINA_*, Pose, RetinaGpu, BrainGpu,
// SlowBrainGpu, PerceptionGpu, PhysicsGpu/PhysicsStateGpu/WheelGpu, RacingLine, pitch,
// RetinaPerception, Channel/channel_source_for/channel_name_for, KAN_OUT_KNOTS) só
// eram usados dentro de `GpuCtx` — ficaram em context.rs/audit.rs, não aqui.
use universe::gpu::physics::pos_of;

// ── Persistência de genomas ───────────────────────────────────────────────────
//
// save_genome/load_genome/population_seed_for moveram para genome_io.rs (E3), com
// cabeçalho versionado v2 (magic "UGEN"+versão) — ver `use genome_io::{..}` no topo.
// VOXEL_WALL, WALL_NEAR_M, todos os statics de flag (FUEL_ON..PILOTO_SENSOR),
// AtomicF32 e life_cap() moveram para statics.rs (E3) — ver `use statics::*;` no
// topo do arquivo, com tabela de "quem lê / quem escreve" no doc do módulo.

fn main() {
    // This read-only query must stay before GPU/scene setup so experiment tools
    // can reject a stale executable without allocating a simulation device.
    if std::env::args().nth(1).as_deref() == Some("--build-provenance") {
        println!(
            "{}",
            serde_json::json!({
                "schema_version":1,
                "source_sha256":option_env!("UNIVERSE_SOURCE_SHA256").unwrap_or("unknown"),
                "git_commit":env!("UNIVERSE_GIT_COMMIT"),
                "git_dirty":env!("UNIVERSE_GIT_DIRTY")
            })
        );
        return;
    }
    // Força ICD Vulkan da Radeon (evita SIGSEGV com múltiplos ICDs). Single-threaded here.
    let icd_radeon = "/usr/share/vulkan/icd.d/radeon_icd.json";
    if std::path::Path::new(icd_radeon).exists() && std::env::var("VK_ICD_FILENAMES").is_err() {
        unsafe {
            std::env::set_var("VK_ICD_FILENAMES", icd_radeon);
        }
    }
    // gputick S6: several scenarios in one process (one thread each, one GPU submission
    // per tick for all of them). See `batch.rs`.
    if std::env::args().nth(1).as_deref() == Some("--batch") {
        let file = std::env::args().nth(2).unwrap_or_default();
        crate::batch::exit(batch::run_batch(&file));
    }
    run(std::env::args().collect());
}

/// One scenario: the whole former `main` body, with its own argument vector.
pub(crate) fn run(argv: Vec<String>) {
    // Production body defaults. Raw code3 is SECOND forward gear (0=R,1=N).
    // The automatic gearbox is limited to second gear until
    // the curriculum proves that perception/control can safely use a higher ceiling.
    CAMBIO_MODO.store(1, Ordering::Relaxed);
    CAMBIO_TETO.store(3, Ordering::Relaxed);
    // Regional neuromodulation is useful only once slow body state changes the best
    // policy. Its earlier paired experiment tied without that regime, so keep it an
    // explicit mechanism instead of adding an inert layer to every controller.
    NEUROMOD_REGIOES.store(false, Ordering::Relaxed);
    // Collisions have a physical consequence by default. This is a body property,
    // not a driving policy: evolution remains free to discover how to avoid damage.
    DANO_ESCALA.store(1.0, Ordering::Relaxed);
    // (gputick S6c review L1: the Radeon ICD default is set once in `main`, before threads.)

    // ── Parsing de args ────────────────────────────────────────────────────────
    let Some(mut cli) = cli::parse(&argv) else {
        return;
    };
    let mut su_fly = setup::checks::ablation_and_fly(&mut cli);

    let mut su_bench = setup::checks::banner_and_bench(&mut cli);
    let mut su_school = setup::checks::school_and_organism(&mut cli, &argv);
    let mut su_gate = setup::world::track_gate(&mut cli, &mut su_fly);
    let mut su_world = setup::world::first_world(&mut cli, &mut su_bench);
    let mut su_ctx = setup::gpu::context(&mut cli, &mut su_fly, &mut su_bench, &mut su_world);
    let mut su_rec = setup::gpu::ladder_and_recorders(&mut cli, &mut su_world, &mut su_ctx);
    setup::gpu::hostile_world(&mut cli);
    setup::gpu::brain_flags(&mut cli, &mut su_fly, &mut su_ctx);
    let mut su_pop = setup::population::initial_genomes(&mut cli, &mut su_bench, &mut su_school);
    setup::population::brain_blocks(&mut cli, &mut su_bench, &mut su_ctx, &mut su_pop);
    let mut su_ident = setup::population::checkpoint_identity(&mut cli, &mut su_bench, &mut su_school, &mut su_pop);
    let mut su_loop = setup::loop_state::build(&mut cli, &mut su_bench, &mut su_ctx);
    for generation_idx in 0..cli.n_gens {
        generation::run_generation(&mut cli, &mut su_fly, &mut su_bench, &mut su_school, &mut su_gate, &mut su_world, &mut su_ctx, &mut su_rec, &mut su_pop, &mut su_ident, &mut su_loop, generation_idx);
    }

    output::final_report::print_final(&mut cli, &mut su_bench, &mut su_world, &mut su_ctx, &mut su_rec, &mut su_loop);
}
