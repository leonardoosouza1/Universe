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

// ── Avaliação held-out (P1, docs/PLANO_EVOLUCAO.md §P1) ───────────────────────

/// Avalia a POPULAÇÃO ATUAL (mesmos genomas já upados na GPU — pesos não mudam
/// entre pistas, só a geometria muda) na pista RESERVADA, por `n_ticks` (mesmo N
/// do treino). NÃO muta `genomes` e não participa de `evolve()` — é medição pura.
///
/// # Por que a seleção nunca vê este número (item 4 da TAREFA)
///
/// `evolve()` só recebe a `fitness` de treino (chamado depois deste bloco no laço
/// principal, com o vetor calculado ANTES da avaliação held-out rodar). Se a
/// seleção enxergasse também a fitness held-out, o campeão passaria a ser
/// escolhido (também) pelo desempenho na pista reservada — e ela deixaria de medir
/// generalização, porque o próprio processo de seleção teria decorado ela também.
/// Held-out só serve para alguma coisa enquanto continuar sendo a pista que a
/// seleção NUNCA otimiza contra; por isso esta função devolve só um `f64` de
/// relatório, sem tocar em `genomes`/`EvoParams`/`evolve`.
///
/// # Simplificações deliberadas (documentadas, não esquecidas)
///
/// Reimplementa (não reusa) o núcleo de acumulação de fitness do laço principal —
/// odômetro, progresso monotônico, checkpoints em ordem, centralização — em vez de
/// extrair uma função compartilhada, porque o laço principal está entrelaçado com
/// replay/painel/dopamina/combustível/ativação, e tocar naquele bloco aumentaria o
/// risco de mudar o comportamento do A/B em andamento por acidente. Ficam de fora
/// de propósito (e não afetam a fórmula de nenhum `--fitness`):
/// - `--curve-portal`: held-out sempre usa setor UNIFORME. Comparar `razao` exige
///   a mesma contagem de setores nos dois lados; misturar contagens (43 portais no
///   treino, 24 setores no held-out) tornaria a razão incomparável.
/// - `--fuel`: held-out mede se a ROTA generaliza, não se a gestão de tanque
///   generaliza — os dois são perguntas diferentes.
/// - dopamina (`joy_tick`/`joy_streak`): não alimenta NENHUMA fórmula de fitness
///   (`dist`/`prog`/`checkpoint`/`centro`), só um canal sensorial.
/// - `--wall-cost` e vida "ganha por metro" (`--life-earn`): held-out dá vida
///   CHEIA (`n_ticks`) para medir se o corpo/cérebro navega a pista reservada, não
///   se a população sobrevive com o orçamento de fôlego calibrado para o TREINO.
///
/// Direção de largada em um waypoint, à prova do FECHAMENTO DO LAÇO.
///
/// A lista de waypoints repete o primeiro ponto no fim para fechar o circuito
/// (`world.rs`, `waypoints.push(waypoints[0])`). Nascer nesse último índice dava
/// `wp == wp_next` → `dx = dz = 0` → com o antigo `.max(1e-6)` o versor saía
/// `[0,0,0]`: orientação DEGENERADA. Efeito medido em 2026-08-16 (pista 8200,
/// `--random-start` sorteou wi=105/106): velocidade EXATAMENTE 0,00 a
/// corrida inteira com acelerador 0,4-0,6 aplicado e RPM girando, hodômetro 0 m,
/// 48/48 mortos e `fitness 2377..2377 · valores distintos 1/48` — uma geração
/// inteira de SELEÇÃO CEGA. Reproduzido em 10 s com `--seed 405` (wi=105) contra
/// `--seed 285` (wi=50, normal: 19/48 notas distintas, mortalidade 0%).
///
/// Conserto: procurar adiante (com wrap) o primeiro waypoint REALMENTE distinto.
/// Nunca devolve versor nulo em pista válida; se a pista inteira for um ponto só,
/// devolve [1,0,0] e avisa — melhor um ser andando em linha reta que 48 pinos.
/// Fuel capacity is sized from the actual refill interval.
///
/// Dois bugs foram pagos aqui em 2026-08-16, e os dois eram invisíveis no log:
/// 1. a conta usava a VOLTA (`L/18,75 × 0,003 × k`) enquanto o reabastecimento
///    acontece a cada setor (24 por volta) — tanque ~12× maior que o intervalo em
///    que é recarregado, logo NUNCA prendia;
/// 2. a conta só rodava na TROCA de pista, então em corrida de pista única (e na
///    primeira geração de qualquer bateria) `--fuel-auto k` não fazia nada: k=2,0,
///    1,0 e 0,7 davam resultado IDÊNTICO (1923 m, mortalidade 0%) — o canário de
///    números iguais pegou.
/// Juntos explicam por que a bateria-escada teve 34 de 35 gerações com mortalidade
/// 0% mesmo com combustível, ruído, dano e clima ligados.
///
/// `k = 1` is the fuel needed to cover that interval at 18.75 m/s under full
/// throttle consumption (0.006 units/s). Sector refill uses L/24; lap-only refill
/// uses L. The same function therefore cannot silently grant a lap-sized tank to a
/// sector-refill run or a sector-sized tank to a lap-refill run.
fn automatic_fuel_tank(lap_dist: f64, k: f32, refill_each_sector: bool) -> f32 {
    let refill_distance_m = if refill_each_sector {
        lap_dist as f32 / N_CHECKPOINTS as f32
    } else {
        lap_dist as f32
    };
    (refill_distance_m / 18.75) * 0.006 * k
}

/// Base tyre-thermal parameters for a dose, DC-normalised — the population's shared
/// shape, before the per-being spread.
///
/// The dose scales the DEPTH of the grip curve: `floor = 1 - gain * (1 - 0.70)`, so
/// gain 0 gives floor 1.0 (`grip_factor` is identically 1: the mechanism is exactly
/// off, not approximately off) and gain 1 gives the legacy floor 0.70.
///
/// `max_factor` is DERIVED, not chosen. `normalize_dc` finds the trim that makes mean
/// applied grip exactly 1.0 over the reference band, and that trim grows as the floor
/// drops (deeper bell, lower raw mean). A fixed cap of 1.20 is enough for gain 1 but
/// BINDS at gain 2 — the trim would be clamped, the mean would land below 1.0, and the
/// "ON" arm would silently be "less grip everywhere". That is the DC-gain confound this
/// project already paid for, reappearing one dose later. So the cap is set just above
/// the trim the band requires (5% slack) and can never bind inside the band.
///
/// Concretely: raw mean over the band is `g0`; the trim converges to `1/g0`; the peak
/// applied factor is `1 * (1/g0)`, which is `< 1.05/g0 = max_factor`.
fn thermal_base_params(gain: f32) -> universe::tire_thermal::ThermalParams {
    use universe::tire_thermal as th;
    let floor = (1.0 - gain * (1.0 - th::DEFAULT_FLOOR)).clamp(0.0, 1.0);
    let band = th::reference_band();
    let mut p = th::ThermalParams {
        floor,
        max_factor: f32::INFINITY,
        ..Default::default()
    };
    let g0 = th::dc_gain(&band, &p).max(1e-6);
    p.max_factor = 1.05 / g0;
    th::normalize_dc(&p, &band)
}

fn frente_do_waypoint(wps: &[bevy::math::Vec2], wi: usize) -> [f32; 3] {
    let n = wps.len();
    let wp = wps[wi];
    for passo in 1..n {
        let cand = wps[(wi + passo) % n];
        let dx = cand.x - wp.x;
        let dz = cand.y - wp.y;
        let len = (dx * dx + dz * dz).sqrt();
        if len > 1e-3 {
            return [dx / len, 0.0, dz / len];
        }
    }
    eprintln!("[AVISO] largada degenerada: todos os {n} waypoints coincidem com o índice {wi}");
    [1.0, 0.0, 0.0]
}

/// Retorna a MEDIANA da fitness held-out entre os seres que terminaram VIVOS
/// (`life_left > 0`) — item 3 da TAREFA ("razão usa mediana dos vivos"). Se
/// ninguém sobreviver, cai para a mediana de TODOS (avisado via `eprintln!`) em
/// vez de indexar um vetor vazio.
fn avaliar_held_out(
    ctx: &mut GpuCtx,
    genomes: &[Genome],
    evolving_body: bool,
    n_seres: usize,
    n_ticks: usize,
    track_width: f32,
    same_start: bool,
    modo_fitness: &str,
    wall_cost: f32,
    impact_cost: f32,
    held_out_seed: u64,
    kan_knots: &[[f32; universe::kan::KAN_OUT_KNOTS]; 3],
    rules: EvalRules,
) -> f64 {
    let mut world_ho = VoxelWorld::new(held_out_seed, track_width);
    let ev = evaluate_on_world(
        ctx,
        genomes,
        evolving_body,
        n_seres,
        n_ticks,
        track_width,
        same_start,
        modo_fitness,
        wall_cost,
        impact_cost,
        &mut world_ho,
        kan_knots,
        rules,
    );
    let mediana = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let vivos: Vec<f64> = (0..n_seres)
        .filter(|&i| ev.alive[i])
        .map(|i| ev.fitness[i])
        .collect();
    if vivos.is_empty() {
        eprintln!(
            "[held-out] ninguém sobreviveu na pista reservada — mediana calculada \
                    sobre TODOS os seres (não só vivos), número menos confiável."
        );
        mediana(ev.fitness)
    } else {
        mediana(vivos)
    }
}

/// How `evaluate_on_world` treats fuel, life and the activation samples.
///
/// `HELD_OUT_LEGACY` (all off) is the held-out contract as it always was: full life,
/// the TRAINING track's tank (`FUEL_TANK` as left by the last `--fuel-auto` resize) and
/// no refuel, samples cleared at the end. The other switches exist for
/// `--tracks-per-gen` and `--held-out-own-tank`, which are opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EvalRules {
    /// Tank sized for THIS track (`automatic_fuel_tank` of its lap, when `--fuel-auto`
    /// is on) and refilled exactly as in training: every ordered sector when
    /// `SETOR_PAGA`, and every `REFUEL_LAPS` closed laps.
    own_tank_and_refuel: bool,
    /// Training life budget: start at `LIFE_START` and earn life by new ordered progress
    /// (`--life-earn`), capped at `life_cap()`. Off = full life (`n_ticks`).
    earned_life: bool,
    /// Called mid-generation: save and restore the activation sample buffers instead
    /// of clearing them (the training generation has not reported them yet).
    preserve_samples: bool,
    /// Clear the cached last decision and the brain tick counter, as the training loop
    /// does at every generation start. Legacy held-out does not (it inherits the
    /// training pass's last decisions, the P1.9 class of leak).
    reset_decision_cache: bool,
    /// #292 review H3: run the SAME per-tick host update as the training pass
    /// (`training_tick_host`: dopamine channels 126/127 and the hole contact that resets
    /// the streak), and clear the lifetime-plasticity state like the per-generation
    /// upload does. Off = legacy held-out (channels 126/127 stay 0, bit-identical to
    /// before).
    training_tick: bool,
    /// `--centro-simetrico` of the training pass (only read with `training_tick`).
    centro_simetrico: bool,
}

impl EvalRules {
    const HELD_OUT_LEGACY: EvalRules = EvalRules {
        own_tank_and_refuel: false,
        earned_life: false,
        preserve_samples: false,
        reset_decision_cache: false,
        training_tick: false,
        centro_simetrico: false,
    };
}

/// Per-being result of one evaluation on one track.
struct TrackEval {
    /// Score in the run's `--fitness` unit (metres for every race mode), after the
    /// wall/impact discount when those costs are on.
    fitness: Vec<f64>,
    alive: Vec<bool>,
    laps_closed: Vec<u32>,
    lap_m: f64,
    tank: f32,
}

/// `--piece-stats` (#292): the piece table of a challenge / drill world in progress
/// coordinates, with a JSON description; `None` off the challenge band.
fn piece_table_for(
    seed: u64,
    world: &VoxelWorld,
) -> Option<(Vec<universe::challenge_track::pieces::Interval>, serde_json::Value)> {
    if !universe::challenge_track::in_band(seed) {
        return None;
    }
    let t = universe::world::challenge_track_for_seed(seed).ok()?;
    if t.wps_cells.len() != world.waypoints_world.len() {
        return None;
    }
    let ivs = universe::challenge_track::pieces::intervals(&t, &world.waypoint_arcs, world.start_progress);
    let (drilled_m, share) = universe::challenge_track::drill::drilled_share(&t);
    let json = serde_json::json!({
        "schema_version": 2,
        "seed": seed,
        "drill": t.drill.map(|d| serde_json::json!({"type": d.kind.label(), "count": universe::challenge_track::drill::copies(&t), "generator": "drill-v2 (separation >= 2 x width after every copy)",
            "width_m": d.width_m, "lap_target_m": d.lap_m, "variant": d.variant})),
        "width_m": t.seed.width_m,
        "attempt": t.attempt,
        "lap_m": world.lap_distance,
        "start_progress_m": world.start_progress,
        "drilled_m": drilled_m,
        "drilled_share_of_lap": share,
        "coordinates": "VoxelWorld::get_track_progress (metres from the start line)",
        "intervals": ivs,
    });
    Some((ivs, json))
}

/// DOPAMINE — channels 126 (`joy_tick`) and 127 (`joy_streak`), the per-tick host update
/// of one alive being. Shared by the training pass and `evaluate_on_world` (#292 review
/// H3: the evaluator used to leave both at 0, so cars were selected on inputs they never
/// drive with). Body moved verbatim from the training loop (same arithmetic, same
/// order): replicating motor.rs:1666-1677, `joy_tick = progress_speed * surface_factor`,
/// `joy_streak` accumulates over 5 s of flow and decays twice as fast; progress_speed =
/// aligned speed / 30 m/s; surface_factor from the voxel under the being (road 1, grass
/// 0.2, wall -0.5, hole -1). Returns `(voxel, speed)` for the hole contact and the
/// hippocampus that follow it in the training loop.
fn joy_update(ctx: &GpuCtx, state: &mut BeingState) -> (u32, f32) {
    let p = &state.phys;
    let spd = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
    let vel_dot = p.vel[0] * p.fwd[0] + p.vel[2] * p.fwd[2];
    let align = if spd > 0.1 {
        (vel_dot / spd).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let progress_speed = (spd * align.max(0.0) / 30.0).clamp(0.0, 1.0);
    // Voxel under the being from the CPU grid (the same grid proprioception uses).
    let gs = ctx.grid_size_cpu as usize;
    let cs = ctx.cell_size_cpu;
    let xi = (p.pos[0] / cs).round() as i32;
    let zi = (p.pos[2] / cs).round() as i32;
    let vox = if xi >= 0 && xi < gs as i32 && zi >= 0 && zi < gs as i32 {
        ctx.grid_cpu[(zi as usize) * gs + xi as usize]
    } else {
        2u32
    };
    // 0=grass, 1=road, 2=wall, 3=hole (VoxelType order in world.rs)
    let surface_factor: f32 = match vox {
        1 => 1.0,  // Road
        0 => 0.2,  // Grass
        2 => -0.5, // Wall
        _ => -1.0, // Hole (3) and anything else
    };
    let joy_tick = progress_speed * surface_factor;
    // Streak: grows while flowing, decays twice as fast otherwise.
    let dt = 1.0_f32 / 64.0;
    if joy_tick > 0.5 {
        state.joy_streak = (state.joy_streak + dt).min(5.0);
    } else {
        state.joy_streak = (state.joy_streak - dt * 2.0).max(0.0);
    }
    state.joy_tick = joy_tick;
    (vox, spd)
}

/// Runs every being on `world_ho` from the canonical start (or spread on the
/// waypoints without `--same-start`), recurrent state reset, hostile world, ghost and
/// hippocampus suspended. Body of the former `avaliar_held_out`, unchanged under
/// `EvalRules::HELD_OUT_LEGACY`.
#[allow(clippy::too_many_arguments)]
fn evaluate_on_world(
    ctx: &mut GpuCtx,
    genomes: &[Genome],
    evolving_body: bool,
    n_seres: usize,
    n_ticks: usize,
    track_width: f32,
    same_start: bool,
    modo_fitness: &str,
    wall_cost: f32,
    impact_cost: f32,
    world_ho: &mut VoxelWorld,
    kan_knots: &[[f32; universe::kan::KAN_OUT_KNOTS]; 3],
    rules: EvalRules,
) -> TrackEval {
    // Held-out ticks must never enter the training replay observation stream.
    let saved_diagnostics = ctx.driving_diagnostics.take();
    let organism_taxi = ctx.organism.is_some();
    let organism_saved = (
        ctx.organism.take(),
        ctx.taxi.take(),
        ctx.organism_feedback.take(),
        std::mem::take(&mut ctx.organism_samples),
        ctx.traffic.take(),
        std::mem::take(&mut ctx.traffic_samples),
    );
    let samples_saved = rules.preserve_samples.then(|| {
        (
            std::mem::take(&mut ctx.l1_samples),
            std::mem::take(&mut ctx.l2_samples),
            std::mem::take(&mut ctx.slow_samples),
            std::mem::take(&mut ctx.policy_samples),
            std::mem::take(&mut ctx.nan_seres),
            std::mem::take(&mut ctx.regiao_l1),
            std::mem::take(&mut ctx.regiao_l2),
        )
    });
    let held_city = organism_taxi.then(|| universe::organism_city::build_city(world_ho));
    let held_stations = if organism_taxi {
        let stations = held_city.as_ref().unwrap().stations.clone();
        universe::organism_scenario::validate_city(&world_ho, &stations)
            .expect("held-out taxi topology");
        stations
    } else {
        Vec::new()
    };
    // Troca a geometria na GPU (grade/fluxo/alturas/heightmap) sem recriar device
    // nem pipeline — ver `GpuCtx::reload_world`. Reseta o estado recorrente (CfC)
    // para que os seres cheguem na pista reservada sem memória da pista de treino
    // desta geração — mesmo contrato de "reset entre gerações" que já existe no
    // laço principal (main(), bloco "Reseta CfC entre gerações").
    ctx.reload_world(&world_ho);
    if rules.reset_decision_cache {
        ctx.last_intents.clear();
        ctx.brain_tick = 0;
    }
    ctx.reset_cfc(n_seres);
    for i in 0..n_seres {
        ctx.brain.reset_cfc(i);
        // #292 review H3: the training pass starts every generation with the lifetime
        // state cleared (`upload_lifetime` rewrites the whole buffer); without this the
        // evaluator would start from what the training pass left in it (feedback,
        // plasticity, eligibility, counters); the config genes are kept.
        if organism_taxi || rules.training_tick {
            ctx.brain.reset_lifetime(i);
        }
    }
    // ── HOSTILE WORLD: suspended for the held-out run (BODY PHASE) ────────────
    //
    // Same contamination the `l1_samples.clear()` below already fixes, one layer
    // deeper: `ctx` is shared with the training loop, so without this the D7 stations
    // would still be sitting at the coordinates of the TRAINING track — placed from
    // `world.waypoints_world` a moment ago, now floating over a different geometry —
    // and the predator would be hunting on the reserved track too. Both would move the
    // held-out number for reasons that have nothing to do with the route generalising,
    // which is the only question this function asks.
    //
    // It is also the choice already recorded for `--fuel` in this function's header:
    // held-out measures whether the ROUTE generalises, not whether tank management
    // does. Scarce stations, a predator and a tyre thermal are three more survival
    // budgets, and they belong on the same side of that line.
    //
    // Saved and restored rather than rebuilt: the station charges are mid-generation
    // state, and rebuilding them would silently refill the field the training
    // generation had already drained.
    let hostile_saved = (
        std::mem::take(&mut ctx.stations),
        ctx.predator.take(),
        std::mem::take(&mut ctx.thermal),
        std::mem::take(&mut ctx.sensor_cost),
    );
    // C1 — the hippocampus is suspended for the held-out run, on the same side of the
    // same line as fuel, the stations and the predator above.
    //
    // Suspended and not merely paused: this loop never calls `accumulate` or `cross`, so
    // leaving the bank in place would have every being reading, tick after tick, the
    // memory of the TRAINING track's sectors while driving a different geometry — sector
    // 7 of one track is not sector 7 of another. Held-out asks whether the ROUTE
    // generalises; a frozen memory of the wrong track moves that number for a reason that
    // has nothing to do with the question. The writer goes with it so the generation's
    // `hip_gen<N>.f32` does not gain rows from a track it does not describe.
    //
    // Taken and restored, not rebuilt: the 24 slots are mid-generation state that the
    // training loop is still accumulating into.
    let hip_saved = (
        std::mem::take(&mut ctx.hip_mem),
        std::mem::take(&mut ctx.hip_genes),
        ctx.hip_writer.take(),
    );
    let telemetry_saved = (
        ctx.tel_dry_beings,
        ctx.tel_predator_ticks,
        ctx.tel_predator_life,
        ctx.tel_station_fuel,
        ctx.tel_tire_temp_sum,
        ctx.tel_tire_temp_n,
    );

    let lap_dist = world_ho.lap_distance as f64;
    let n_wp = world_ho.waypoints_world.len();
    // Tank: legacy held-out reuses the TRAINING track's `FUEL_TANK` (and never refuels);
    // `own_tank_and_refuel` sizes it for this track like the training loop does on a
    // track change (`automatic_fuel_tank`), when `--fuel-auto` is on.
    let eval_tank = {
        let k = FUEL_AUTO_K.load(Ordering::Relaxed);
        if rules.own_tank_and_refuel && k > 0.0 {
            automatic_fuel_tank(lap_dist, k, SETOR_PAGA.load(Ordering::Relaxed))
        } else {
            FUEL_TANK.load(Ordering::Relaxed)
        }
    };
    let earned_life = rules.earned_life && LIFE_EARN.load(Ordering::Relaxed) > 0.0;
    let held_out_start = if same_start && !organism_taxi {
        Some(canonical_start(&world_ho).unwrap_or_else(|error| {
            panic!("invalid held-out canonical start: {error}");
        }))
    } else {
        None
    };
    // Held-out evaluation keeps the slot map fixed (rotation 0): it compares genomes
    // on one identical layout, and the layout itself is recorded by the manifest.
    let city_spawns = organism_taxi.then(|| {
        universe::organism_city::spawn_slots(&world_ho, &held_stations, n_seres)
            .expect("held-out city spawn capacity")
    });
    let mut states: Vec<BeingState> = (0..n_seres)
        .map(|i| {
            let (pos, fwd) = if let Some(spawns) = &city_spawns {
                (spawns[i].position, spawns[i].forward)
            } else if let Some(slot) = held_out_start {
                (
                    [slot.position.x, 0.0, slot.position.y],
                    [slot.forward.x, 0.0, slot.forward.y],
                )
            } else {
                let wi = (i * n_wp / n_seres).min(n_wp - 1);
                let wp = world_ho.waypoints_world[wi];
                (
                    [wp.x, 0.0, wp.y],
                    frente_do_waypoint(&world_ho.waypoints_world, wi),
                )
            };
            BeingState {
                phys: body_evolution::at_birth(&genomes[i], evolving_body, pos, fwd),
                prev_steer: 0.0,
                stagnation_ticks: 0,
                wall_ticks: 0,
                collision_energy_j: 0.0,
                impact_count: 0,
                hole_hits: 0,
                hole_cooldown_ticks: 0,
                center_prog: 0.0,
                sensor_steer: 0.0,
                sensor_thr: 0.0,
                sensor_brk: 0.0,
                wp_near: 0,
                fuel: body_evolution::tank_capacity(&genomes[i], evolving_body, eval_tank),
                fuel_capacity: body_evolution::tank_capacity(&genomes[i], evolving_body, eval_tank),
                ticks_alive: 0,
                // Vida CHEIA (ver doc da função: held-out mede rota, não orçamento de fôlego),
                // unless the training life budget was asked for (`EvalRules::earned_life`).
                life_left: if earned_life {
                    LIFE_START as f64
                } else {
                    n_ticks as f64
                },
                reverse_timer: 0.0,
                post_reverse_lockout: 0.0,
                shift_cooldown: 0.0,
                shift_up_prev: 0.0,
                shift_down_prev: 0.0,
                nm_reserva: [1.0; 4],
                tire_temp: universe::tire_thermal::DEFAULT_AMBIENT,
                re_falhas: 0,
                re_desde_saida: 999.0,
                dano: 0.0,
                joy_tick: 0.0,
                learning_reward: 0.0,
                joy_streak: 0.0,
                edge_row6: 0.0,
                edge_row7: 0.0,
                phantom_d_min: 30.0,
                dist_wall_l: 40.0,
                dist_wall_r: 40.0,
                dist_wall_f: 50.0,
            }
        })
        .collect();

    let mut dist_acum: Vec<f64> = vec![0.0; n_seres];
    let mut prog_acum: Vec<f64> = vec![0.0; n_seres];
    let mut checkpoint: Vec<u32> = vec![0; n_seres];
    let mut laps_closed: Vec<u32> = vec![0; n_seres];
    let mut life_progress_max: Vec<f64> = vec![0.0; n_seres];
    let mut prog_prev: Vec<f32> = (0..n_seres)
        .map(|i| world_ho.get_track_progress(states[i].phys.pos[0], states[i].phys.pos[2]))
        .collect();
    let mut pos_prev: Vec<[f32; 3]> = states.iter().map(|s| pos_of(&s.phys)).collect();

    // Tick de aquecimento — mesmo contrato do laço de treino (JIT/compilação
    // descartada, não entra na fitness).
    if organism_taxi {
        ctx.start_organism(
            genomes,
            &held_stations,
            &held_city.as_ref().unwrap().traffic_lights(),
            n_seres,
            TaxiMode::Production,
        )
        .expect("held-out organism birth");
        ctx.taxi
            .as_mut()
            .unwrap()
            .configure_routes(&ctx.device, &world_ho, &held_stations)
            .expect("held-out road routes");
        ctx.sample_organism(&mut states)
            .expect("held-out initial state");
    } else {
        assert!(
            ctx.tick(&mut states, n_seres, 1.0 / 64.0, 0, kan_knots),
            "held-out warmup failed"
        );
    }

    let dt = 1.0_f32 / 64.0;
    for tick_i in 0..n_ticks {
        ctx.force_organism_sample = tick_i + 1 == n_ticks;
        if !ctx.tick(&mut states, n_seres, dt, tick_i + 1, kan_knots) {
            panic!("held-out failed at tick {tick_i}; partial results are invalid");
        }
        if organism_taxi {
            continue;
        }
        // `ctx.tick()` já decrementa `life_left`/incrementa `ticks_alive` por conta
        // própria (mesmo caminho usado no treino) — este laço só ACUMULA fitness,
        // não mexe em vida.
        for i in 0..n_seres {
            let p1 = pos_of(&states[i].phys);
            if states[i].life_left > 0.0 {
                let dx = (p1[0] - pos_prev[i][0]) as f64;
                let dz = (p1[2] - pos_prev[i][2]) as f64;
                dist_acum[i] += (dx * dx + dz * dz).sqrt();
                // #292 review H3: with `training_tick` the dopamine channels move exactly
                // as in the training pass (same function), and the hole contact reads the
                // same voxel and resets the streak like the training loop does. Without it
                // (legacy held-out) the channels stay 0, as before.
                let on_hole = if rules.training_tick {
                    joy_update(ctx, &mut states[i]).0 == 3
                } else {
                    world_ho.get_voxel_at(p1[0], p1[2]) == universe::world::VoxelType::Hole
                };
                let state = &mut states[i];
                if survival::apply_hole_contact(
                    &mut state.life_left,
                    &mut state.hole_cooldown_ticks,
                    on_hole,
                    if earned_life {
                        life_cap().max(1) as f64
                    } else {
                        n_ticks.max(1) as f64
                    },
                ) {
                    state.hole_hits = state.hole_hits.saturating_add(1);
                    if rules.training_tick {
                        state.joy_streak = 0.0;
                    }
                }

                let cur = world_ho.get_track_progress(p1[0], p1[2]);
                let ld = lap_dist as f32;
                let mut d = cur - prog_prev[i];
                if d < -ld * 0.5 {
                    d += ld;
                } else if d > ld * 0.5 {
                    d -= ld;
                }
                let avanco = d.clamp(-ld * 0.1, ld * 0.1) as f64;
                prog_acum[i] += avanco;
                states[i].learning_reward = (avanco * 64.0 / 30.0).clamp(-1.0, 1.0) as f32;
                prog_prev[i] = cur;

                // Centralização — só usada por `--fitness centro`; custo (9
                // comparações/ser/tick) é desprezível perto do resto do tick.
                let wps = &world_ho.waypoints_world;
                let nwp = wps.len();
                let mut melhor = states[i].wp_near;
                let mut best_d = f32::MAX;
                for off in 0..9 {
                    let idx = (states[i].wp_near + nwp + off - 4) % nwp;
                    let dxx = wps[idx].x - p1[0];
                    let dzz = wps[idx].y - p1[2];
                    let dd = dxx * dxx + dzz * dzz;
                    if dd < best_d {
                        best_d = dd;
                        melhor = idx;
                    }
                }
                states[i].wp_near = melhor;
                let dist_eixo = best_d.sqrt();
                let half = (track_width * 0.5).max(1.0);
                let prox = (1.0 - dist_eixo / half).clamp(0.0, 1.0) as f64;
                if rules.training_tick && rules.centro_simetrico {
                    // same as the training pass with `--centro-simetrico`
                    states[i].center_prog += avanco * prox;
                } else if avanco > 0.0 {
                    states[i].center_prog += avanco * prox;
                }

                // Setor SEMPRE uniforme (ver doc da função — held-out ignora
                // `--portal-curva` de propósito, pra manter a contagem de setores
                // comparável entre treino e held-out).
                let setor = sector_of(cur, ld);
                let esperado = checkpoint[i] % N_CHECKPOINTS.max(1);
                if setor == esperado {
                    checkpoint[i] += 1;
                    // Same refuel points as the training loop (sector, then lap).
                    if rules.own_tank_and_refuel
                        && FUEL_ON.load(Ordering::Relaxed)
                        && SETOR_PAGA.load(Ordering::Relaxed)
                    {
                        states[i].fuel = states[i].fuel_capacity;
                    }
                    if checkpoint[i] % N_CHECKPOINTS.max(1) == 0 {
                        laps_closed[i] += 1;
                        if rules.own_tank_and_refuel
                            && laps_closed[i] % REFUEL_LAPS.load(Ordering::Relaxed) == 0
                        {
                            states[i].fuel = states[i].fuel_capacity;
                        }
                    }
                }
                if earned_life {
                    let earned = survival::life_gain_from_new_progress(
                        prog_acum[i],
                        &mut life_progress_max[i],
                        LIFE_EARN.load(Ordering::Relaxed) as f64,
                    );
                    states[i].life_left = (states[i].life_left + earned).min(life_cap() as f64);
                }
            }
            pos_prev[i] = p1;
        }
    }

    let mut fitness_ho: Vec<f64> = match modo_fitness {
        "dist" => dist_acum,
        "prog" => prog_acum.iter().map(|p| p.max(0.0)).collect(),
        "centro" => (0..n_seres)
            .map(|i| {
                let ordered = objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    lap_dist,
                    N_CHECKPOINTS as usize,
                );
                objective_cost::centered_progress_metres(ordered, states[i].center_prog)
            })
            .collect(),
        "checkpoint" => (0..n_seres)
            .map(|i| {
                objective_cost::ordered_progress_metres(
                    checkpoint[i],
                    prog_acum[i],
                    lap_dist,
                    N_CHECKPOINTS as usize,
                )
            })
            .collect(),
        "checkpoint-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * lap_dist + prog_acum[i].max(0.0))
            .collect(),
        "centro-legacy" => (0..n_seres)
            .map(|i| checkpoint[i] as f64 * lap_dist + states[i].center_prog.max(0.0))
            .collect(),
        _ => unreachable!("fitness mode validated before GPU setup"),
    };

    if organism_taxi {
        ctx.sample_organism(&mut states)
            .expect("held-out final state");
        fitness_ho = ctx
            .organism_samples
            .iter()
            .map(universe::organism_scenario::fitness)
            .collect();
    }
    ctx.organism = organism_saved.0;
    ctx.taxi = organism_saved.1;
    ctx.organism_feedback = organism_saved.2;
    ctx.organism_samples = organism_saved.3;
    ctx.traffic = organism_saved.4;
    ctx.traffic_samples = organism_saved.5;
    ctx.driving_diagnostics = saved_diagnostics;
    if !organism_taxi && (wall_cost > 0.0 || impact_cost > 0.0) {
        let sector_metres = lap_dist / N_CHECKPOINTS as f64;
        for (score, state) in fitness_ho.iter_mut().zip(&states) {
            *score = objective_cost::safety_adjusted_score(
                *score,
                state.wall_ticks,
                wall_cost,
                state.collision_energy_j,
                impact_cost,
                sector_metres,
            );
        }
    }

    // Não deixa nenhuma amostra desta corrida vazar pro relatório de ativação da
    // PRÓXIMA geração de treino — `ctx.tick()` alimenta `l1_samples`/`l2_samples`/
    // `slow_samples`/`policy_samples`/`nan_seres` incondicionalmente quando
    // `--ativacao` está ligado, sem saber que esta corrida é held-out. Sem este
    // `clear()`, o relatório `[ativacao]`/`[lento]` da geração de treino seguinte
    // misturaria amostras da pista reservada com amostras da pista de treino.
    ctx.l1_samples.clear();
    ctx.l2_samples.clear();
    ctx.slow_samples.clear();
    ctx.policy_samples.clear();
    ctx.nan_seres.clear();
    // `regiao_l1`/`regiao_l2` (`--regions`, src/analysis/regioes.rs) andam em lockstep
    // com `l1_samples`/`l2_samples` — mesmo risco de contaminação, mesmo conserto.
    ctx.regiao_l1.clear();
    ctx.regiao_l2.clear();
    // Hostile world back exactly as the training generation left it, including the
    // per-generation telemetry counters: the held-out ticks ran with the mechanisms
    // suspended, so anything they added to those counters would be a number attributed
    // to a generation that did not produce it.
    ctx.stations = hostile_saved.0;
    ctx.predator = hostile_saved.1;
    ctx.thermal = hostile_saved.2;
    ctx.sensor_cost = hostile_saved.3;
    ctx.tel_dry_beings = telemetry_saved.0;
    ctx.tel_predator_ticks = telemetry_saved.1;
    ctx.tel_predator_life = telemetry_saved.2;
    ctx.tel_station_fuel = telemetry_saved.3;
    ctx.tel_tire_temp_sum = telemetry_saved.4;
    ctx.tel_tire_temp_n = telemetry_saved.5;
    ctx.hip_mem = hip_saved.0;
    ctx.hip_genes = hip_saved.1;
    ctx.hip_writer = hip_saved.2;

    if let Some(s) = samples_saved {
        // mid-generation call: the training generation's own samples go back untouched
        ctx.l1_samples = s.0;
        ctx.l2_samples = s.1;
        ctx.slow_samples = s.2;
        ctx.policy_samples = s.3;
        ctx.nan_seres = s.4;
        ctx.regiao_l1 = s.5;
        ctx.regiao_l2 = s.6;
    }

    TrackEval {
        alive: states.iter().map(|s| s.life_left > 0.0).collect(),
        fitness: fitness_ho,
        laps_closed,
        lap_m: lap_dist,
        tank: eval_tank,
    }
}

// ── Ponto de entrada ──────────────────────────────────────────────────────────

/// Finds the highest-numbered `evolve_best_gen*.bin` in `dir`, or `None`.
///
/// This used to be written inline as `for g in 0..n_gens`, bounding the search by the
/// number of generations about to run instead of by what is on disk. With `--gens 1` it
/// only ever looked for `evolve_best_gen0000.bin`, so `--resume` on a directory holding
/// `evolve_best_gen0043.bin` found nothing and fell through to a RANDOM population — while
/// the header had already printed "resuming from checkpoint". Measured 2026-08-25: a day
/// of "champion" analysis ran on default genomes and only the τ telemetry gave it away
/// (p10 = median = p90 = 2.000 s, which is `DECAY_DEFAULT`, not an evolved bank).
///
/// Read the directory. Never bound this by `n_gens`.
fn latest_checkpoint(dir: &str) -> Option<(usize, String)> {
    let mut latest: Option<(usize, String)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("evolve_best_gen") else {
            continue;
        };
        let Some(digits) = rest.strip_suffix(".bin") else {
            continue;
        };
        let Ok(gen_id) = digits.parse::<usize>() else {
            continue;
        };
        if latest.as_ref().is_none_or(|(best, _)| gen_id > *best) {
            latest = Some((gen_id, entry.path().to_string_lossy().into_owned()));
        }
    }
    latest
}

#[cfg(test)]
mod checkpoint_tests {
    use super::{N_CHECKPOINTS, automatic_fuel_tank, latest_checkpoint};

    /// The regression: a checkpoint numbered far above `--gens` must still be found.
    #[test]
    fn finds_a_checkpoint_numbered_above_gens() {
        let dir = std::env::temp_dir().join(format!("uni_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy().into_owned();

        assert!(latest_checkpoint(&d).is_none(), "empty dir must give None");

        for nome in ["evolve_best_gen0043.bin", "evolve_best_gen0007.bin"] {
            std::fs::write(dir.join(nome), b"x").unwrap();
        }
        // Files that must NOT be picked up.
        for nome in [
            "evolve_best_gen.bin",
            "evolve_best_genABCD.bin",
            "outra.bin",
        ] {
            std::fs::write(dir.join(nome), b"x").unwrap();
        }

        let (gen_id, path) = latest_checkpoint(&d).expect("must find gen 43");
        assert_eq!(
            gen_id, 43,
            "must take the HIGHEST generation, not the first listed"
        );
        assert!(
            path.ends_with("evolve_best_gen0043.bin"),
            "wrong path: {path}"
        );

        // The bug in one line: the old code searched `0..n_gens`, so with n_gens = 1 it
        // looked only at gen 0000 and missed this file entirely.
        assert!(gen_id >= 1, "43 is far above any plausible --gens 1");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_directory_gives_none() {
        assert!(latest_checkpoint("/definitely/not/a/directory/1234").is_none());
    }

    #[test]
    fn automatic_fuel_matches_the_actual_refill_interval() {
        let lap = 2_400.0;
        let sector_tank = automatic_fuel_tank(lap, 1.0, true);
        let lap_tank = automatic_fuel_tank(lap, 1.0, false);
        assert!((lap_tank / sector_tank - N_CHECKPOINTS as f32).abs() < 1e-5);
        assert!((lap_tank - (2_400.0 / 18.75) * 0.006).abs() < 1e-6);
    }
}

/// One line describing what the elite SELECTED on top of the fly map (`--fly-log-every`).
///
/// Prints what evolution can actually change — the bindings, the command pairs, the mask
/// density and the two gains — and nothing about the map itself, which is fixed. The first
/// bindings are listed as `channel->group`; a full list of up to 192 pairs would be a wall
/// of text, and the count plus the head is what a reader compares between generations.
fn log_fly_elite(gen_abs: usize, block: &[f32], layout: universe::fly_map::FlyLayout) {
    use universe::fly_map::{OFF_GAIN, OFF_OUT_PAIR, OFF_SCALE, bound_channels, mask_density};
    if block.len() != layout.block_len() {
        println!("  [fly-map] gen {gen_abs} elite: no fly block for this map");
        return;
    }
    let bound = bound_channels(block, layout);
    let head: Vec<String> = bound
        .iter()
        .take(8)
        .map(|(ch, g)| format!("{ch}->{g}"))
        .collect();
    let slot = |s: usize| -> String {
        let v = block[OFF_OUT_PAIR + s];
        if v < 0.0 {
            "none".to_string()
        } else {
            format!("{}", v as u32)
        }
    };
    println!(
        "  [fly-map] gen {gen_abs} elite: {} bound channels [{}{}] · out thr={}/{} str={}/{} \
         brk={}/{} · mask {:.1}% on · gain {:.3} · scale {:.3}",
        bound.len(),
        head.join(" "),
        if bound.len() > head.len() { " ..." } else { "" },
        slot(0),
        slot(1),
        slot(2),
        slot(3),
        slot(4),
        slot(5),
        mask_density(block, layout) * 100.0,
        block[OFF_GAIN],
        block[OFF_SCALE],
    );
}

/// Cheap lookup (no `VoxelWorld` build) of what index `idx` (either `gen_abs` or
/// `idx_curriculo`, same convention `pista_da_gen` uses) would train on: returns
/// `(display_seed, change_key)`. `mundos` (`--world`/`--world-file`) wins over
/// `pistas` (`--tracks`) when both are given — composes with `--switch-on-complete`
/// exactly like `--tracks` did, via the same rotation index.
///
/// `change_key` is what the caller compares against its previous value to decide
/// whether to reload (`world_seed_atual`/`world_key_atual`): plain `seed` for the
/// `--tracks` path, or `WorldSpec::fingerprint()` for `--world` — a raw seed
/// comparison would miss a change between two specs that share a `seed` but differ in,
/// say, `width`. Kept separate from `build_world` (below) so a generation whose track
/// did not change never pays for rebuilding the 320x320 voxel grid.
fn peek_world(
    pistas: &[u64],
    mundos: &[universe::world_spec::WorldSpec],
    idx: usize,
) -> (u64, u64) {
    if !mundos.is_empty() {
        let spec = spec_da_gen(mundos, idx);
        (spec.seed, spec.fingerprint())
    } else {
        let seed = pista_da_gen(pistas, idx);
        (seed, seed)
    }
}

/// Builds the `VoxelWorld` for training index `idx` — see `peek_world` for the
/// (cheap) rotation rule this follows. Returns `(world, display_seed, change_key)`.
fn resolve_world(
    pistas: &[u64],
    mundos: &[universe::world_spec::WorldSpec],
    idx: usize,
    track_width: f32,
) -> (VoxelWorld, u64, u64) {
    if !mundos.is_empty() {
        let spec = spec_da_gen(mundos, idx);
        (
            VoxelWorld::new_from_spec(&spec),
            spec.seed,
            spec.fingerprint(),
        )
    } else {
        let seed = pista_da_gen(pistas, idx);
        (VoxelWorld::new(seed, track_width), seed, seed)
    }
}

/// Value of a `--bench-*` flag; a missing value is an error, never a default.
fn bench_value(args: &[String], i: usize, flag: &str) -> String {
    args.get(i).cloned().unwrap_or_else(|| {
        eprintln!("{flag} requires a value");
        crate::batch::exit(2);
    })
}

/// Ghost-bench station layout (`ghost_bench::relayout_stations`), validated as a city.
fn ghost_layout(
    world: &universe::world::VoxelWorld,
    stations: &[[f32; 8]],
    cfg: &ghost_bench::GhostBenchConfig,
) -> Vec<[f32; 8]> {
    let stations = ghost_bench::relayout_stations(world, stations, cfg.station_rotation)
        .unwrap_or_else(|e| {
            eprintln!("--ghost-bench station layout: {e}");
            crate::batch::exit(2);
        });
    universe::organism_scenario::validate_city(world, &stations)
        .expect("ghost bench stations must sit on connected roads");
    stations
}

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

/// gputick S4b (review M1): the main.rs post-tick chain recomputed on the host, on copies,
/// for one car of one fused tick, compared bit for bit with the GPU result (`c`).
#[allow(clippy::too_many_arguments)]
fn shadow_chain(
    ctx: &GpuCtx,
    world: &universe::world::VoxelWorld,
    portais: &[f32],
    c: &context::ChainOut,
    i: usize,
    tick: usize,
    ld: f32,
    prog_prev: f32,
    prog_acum: f64,
    best: f64,
    checkpoint: u32,
    voltas: u32,
    state: &types::BeingState,
    life_capacity: f64,
) {
    use context::shadow_eq;
    use universe::gpu::race_action::{BODY_HOLE, BODY_LAP, BODY_SECTOR};
    let b = c.body[i];
    let p1 = state.phys.pos;
    let cur = world.get_track_progress(p1[0], p1[2]);
    let mut d = cur - prog_prev;
    if d < -ld * 0.5 {
        d += ld;
    } else if d > ld * 0.5 {
        d -= ld;
    }
    let avanco = d.clamp(-ld * 0.1, ld * 0.1);
    let pa = prog_acum + avanco as f64;
    shadow_eq(tick, i, "progress", u64::from(b.cur.to_bits()), u64::from(cur.to_bits()));
    shadow_eq(tick, i, "avanco", u64::from(b.avanco.to_bits()), u64::from(avanco.to_bits()));
    shadow_eq(tick, i, "prog_acum", c.prog_acum[i].to_bits(), pa.to_bits());
    let mut life = state.life_left;
    let mut cd = state.hole_cooldown_ticks;
    let mut probe = state.clone();
    let (vox, _) = joy_update(ctx, &mut probe);
    let hole = survival::apply_hole_contact(&mut life, &mut cd, vox == 3, life_capacity);
    shadow_eq(tick, i, "hole_hit", u64::from(b.flags & BODY_HOLE != 0), u64::from(hole));
    shadow_eq(tick, i, "hole_cooldown", u64::from(b.hole_cooldown), u64::from(cd));
    let (setor, total) = if PORTAL_CURVA.load(Ordering::Relaxed) {
        (
            portais.iter().filter(|&&p| cur >= p).count().saturating_sub(1) as u32,
            portais.len() as u32,
        )
    } else {
        (sector_of(cur, ld), N_CHECKPOINTS)
    };
    let mut cp = checkpoint;
    let mut v = voltas;
    let mut fuel = state.fuel;
    let (mut sector, mut lap) = (false, false);
    if setor == cp % total.max(1) {
        cp += 1;
        sector = true;
        if cp % total.max(1) == 0 {
            v += 1;
            lap = true;
            if v % REFUEL_LAPS.load(Ordering::Relaxed) == 0 {
                fuel = state.fuel_capacity;
            }
        }
    }
    shadow_eq(tick, i, "sector_event", u64::from(b.flags & BODY_SECTOR != 0), u64::from(sector));
    if sector {
        shadow_eq(tick, i, "sector_index", u64::from(b.setor), u64::from(setor));
    }
    shadow_eq(tick, i, "lap_event", u64::from(b.flags & BODY_LAP != 0), u64::from(lap));
    shadow_eq(tick, i, "checkpoint", u64::from(b.checkpoint), u64::from(cp));
    shadow_eq(tick, i, "laps", u64::from(b.voltas), u64::from(v));
    let mut best2 = best;
    let ganho = LIFE_EARN.load(Ordering::Relaxed);
    if ganho > 0.0 {
        let earned = survival::life_gain_from_new_progress(pa, &mut best2, ganho as f64);
        life = (life + earned).min(life_cap() as f64);
    }
    shadow_eq(tick, i, "best_progress", c.best[i].to_bits(), best2.to_bits());
    shadow_eq(tick, i, "life_after_chain", c.life[i].to_bits(), life.to_bits());
    shadow_eq(tick, i, "fuel_after_chain", c.fuel[i].to_bits(), fuel.to_bits());
}
