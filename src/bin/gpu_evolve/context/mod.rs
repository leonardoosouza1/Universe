//! GpuCtx: contexto GPU do laço de evolução — retina + percepção + cérebro rápido +
//! cérebro lento + física, tudo num único device wgpu compartilhado.
//!
//! Espelha (estrutura, não código compartilhado) o `GpuLoop` de gpu_loop.rs — a
//! diferença real está em `tick()`: SEM muletas motoras (escape_ticks, curvature
//! governor). O cérebro decide tudo; o piloto fantasma/sensorial (pilots.rs) só entra
//! por flag de diagnóstico.

use crate::brain_backend::BrainBackend;
use crate::{brain_backend, driving_diagnostics, visual_telemetry};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use wgpu::util::DeviceExt;

use universe::analysis::regioes::{ContextoAmostra, CurvaturaPista};
use universe::config::iara::vision::{RETINA_ROWS, RETINA_TOTAL};
use universe::engine::SovereignEngine;
use universe::gpu::brain::BrainGpu;
use universe::gpu::core::{storage_entry, uniform_entry};
use universe::gpu::fly_map::{FlyMapGpu, FlySpikingGpu};
use universe::gpu::perception::{PerceptionGpu, PosePerception};
use universe::gpu::physics::{PhysicsGpu, PhysicsStateGpu};
use universe::gpu::retina_digest::RetinaDigestGpu;
use universe::gpu::retina_types::{PoseRaw, RetinaParamsGpu};
use universe::gpu::slow_brain::SlowBrainGpu;
use universe::gpu::timing::GpuTimer;
use universe::kan::KAN_OUT_KNOTS;
use universe::perception::channels::Channel;
use universe::simulation::racing_line::RacingLine;
use universe::visao::pitch;
use universe::world::VoxelWorld;

use crate::audit::auditoria_acumular;
use crate::native_action::{
    MotorCommandValue, MotorHead, MotorTrace, NativeActionInput, OverrideCause,
    ThrottleArbitration, map_native_action,
};
use crate::reverse_controller::{ReverseInput, ReverseState, step_v2};
use crate::statics::*;
use crate::types::BeingState;
use universe::brain_interface::MotorCommand;

mod fused;
mod new;
#[path = "../organism_tick.rs"]
mod organism_tick;
mod sense;
mod tick;
mod tick_encode;
mod tick_motor;
mod tick_prep;
#[allow(unused_imports)]
pub(crate) use tick_encode::*;
#[allow(unused_imports)]
pub(crate) use tick_motor::*;
#[allow(unused_imports)]
pub(crate) use tick_prep::*;
#[allow(unused_imports)]
pub(crate) use sense::*;

pub struct GpuCtx {
    pub traffic: Option<universe::gpu::traffic::TrafficGpu>,
    pub traffic_samples: Vec<[f32; 16]>,
    pub organism_action: Option<universe::gpu::organism_action::OrganismActionGpu>,
    pub organism_sensors: Option<universe::gpu::organism_sensors::OrganismSensorsGpu>,
    pub organism_telemetry: Option<universe::gpu::organism_telemetry::OrganismTelemetryGpu>,
    pub organism_resident_ready: bool,
    pub force_organism_sample: bool,
    pub organism: Option<universe::gpu::organism::OrganismGpu>,
    pub organism_feedback: Option<universe::gpu::organism_feedback::OrganismFeedback>,
    /// Online reward composition for `organism_feedback.wgsl`: 0 legacy asymmetric
    /// energy term, 1 symmetric energy plus paid-money cost, 2 = 1 plus same-key task
    /// progress (`--feedback-mode`).
    pub feedback_mode: u32,
    /// carro-vivo ghost bench (`--ghost-bench`): no car-to-car contact pass.
    pub ghost_bench: bool,
    /// `--frozen-life`: organism body kernel runs with `LIFE_FROZEN`.
    pub frozen_life: bool,
    /// `--parked-rows`: per-slot parked reference R0 (physics `BENCH_PARKED_FLAG`).
    pub bench_parked: Vec<bool>,
    /// carro-vivo bench R-reto rows: brainless full throttle, wheel centred.
    pub bench_straight: Vec<bool>,
    /// carro-vivo bench measures (M7): per-car U bitmap + counters; `None` = off.
    pub bench_measures: Option<universe::gpu::bench_measures::BenchMeasuresGpu>,
    /// Per-slot scenario body `[fuel, fatigue, integrity, tyre_wear]` applied at birth (S200).
    pub bench_initial_bodies: Vec<Option<[f32; 4]>>,
    pub organism_orientation: Option<universe::gpu::organism_orientation::OrganismOrientationGpu>,
    pub taxi: Option<universe::gpu::taxi::TaxiGpu>,
    pub taxi_witness: Option<universe::gpu::taxi_witness::TaxiWitnessGpu>,
    pub school: Option<universe::gpu::school::SchoolGpu>,
    pub organism_samples: Vec<universe::gpu::organism::OrganismState>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub pipeline_retina: wgpu::ComputePipeline,
    pub layout_retina: wgpu::BindGroupLayout,
    pub buf_grid: wgpu::Buffer,
    pub buf_poses_retina: wgpu::Buffer,
    pub buf_retina_out: wgpu::Buffer,
    /// gputick S1: (retina params bytes, bind group) reused while the params repeat.
    /// gputick S1: (params bytes, [grid, poses, retina-out] buffers) → bind group, reused while all repeat.
    pub retina_bg_cache: Option<(Vec<u8>, [wgpu::Buffer; 3], wgpu::BindGroup)>,
    /// gputick S3: GPU action stage of the fused legacy tick (created on first use).
    pub race: Option<universe::gpu::race_action::RaceActionGpu>,
    /// gputick S4: life loop, impact damage and post-tick chain (needs SHADER_F64+INT64).
    pub race_body: Option<universe::gpu::race_action::RaceBodyGpu>,
    /// gputick S5: host sensors on the GPU.
    pub race_sense: Option<universe::gpu::race_action::RaceSenseGpu>,
    cmp_staging: Option<wgpu::Buffer>,
    /// gputick S5 `--sense-compare` statistics per sensor family.
    pub sense_cmp: std::collections::BTreeMap<&'static str, SenseStat>,
    sense_first_seen: std::collections::BTreeSet<&'static str>,
    /// gputick S5c: compare ticks skipped (readback missing or shape mismatch).
    pub sense_skipped: u64,
    /// gputick S5d: the full sensor comparison runs this tick.
    cmp_tick: bool,
    pub f64_ok: bool,
    /// Set by `main` right before a training tick to run its post-tick chain on the GPU.
    pub chain_request: Option<ChainRequest>,
    chain_active: Option<ChainRequest>,
    /// Results of the GPU post-tick chain of the last tick (consumed by `main`).
    pub chain_out: Option<ChainOut>,
    /// Track data of the chain: waypoints (x,z pairs), arcs, portals (set per world).
    pub chain_track: Vec<f32>,
    pub chain_n_waypoints: u32,
    pub chain_n_portals: u32,
    pub chain_start_progress: f32,
    /// gputick S4b (review M2): which path each tick took (cumulative over the run).
    pub path_fused: u64,
    pub path_chain: u64,
    pub path_old: u64,
    pub path_denormal: u64,
    /// gputick S6c: ticks on which the full GPU-vs-host sensor comparison ran.
    pub path_sense_cmp: u64,
    /// gputick S5: ticks whose sensors, yaw, odometer, joy and centering ran on the GPU.
    pub path_sensors: u64,
    /// gputick S6: set when this tick's work joined the batch round.
    batch_arrived: bool,
    /// Current tick index (for shadow-check messages).
    shadow_tick: usize,
    pub grid_size: u32,
    pub cell_size: f32,
    pub percept: PerceptionGpu,
    pub brain: BrainGpu,
    /// LABORATÓRIO DE OBSERVAÇÃO (`--observar`): destino da gravação por tick do
    /// ser 0 — ver o bloco de captura em `tick()` para o layout (394 f32/linha).
    pub obs_writer: Option<std::io::BufWriter<std::fs::File>>,
    /// `--record-wave <path>`: raw 192-channel sensory-wave recording for being 0, one
    /// row per tick (`gpu::wave_record`, 195 f32/row). Records the SAME being
    /// `--observe` does, so the two files line up tick for tick — that alignment is
    /// what the Task 5 open-loop screen cross-checks against. Forces a per-tick
    /// readback of the whole wave buffer (`percept.read_after_submit`), so it must stay
    /// off by default; once Phase 1 (the open-loop brain-kernel screen) exists, using
    /// this flag together with it must force `K = 1` (one candidate replayed per pass,
    /// not a batch), because a batched replay could not also afford this readback.
    pub wave_writer: Option<std::io::BufWriter<std::fs::File>>,
    /// Optional compact per-neuron spiking trace (`--fly-spiking-trace`). The writer is
    /// deliberately owned by the context so the GPU snapshot is mapped and persisted at
    /// the same tick boundary as the command readback.
    pub spiking_trace_writer: Option<std::io::BufWriter<std::fs::File>>,
    pub spiking_trace_every: usize,
    pub spiking_trace_being: usize,
    /// E-REG1: custo de fiação por ser (constante durante a geração — pesos não
    /// mudam no meio). Preenchido pelo main a cada aplicação de genomas; drenado
    /// da vida por tick quando CUSTO_FIACAO > 0. Vazio = sem custo.
    pub fiacao_custo: Vec<f32>,
    /// PILOTO POR FÓRMULA: quando presente, o ser 0 é dirigido pelo controlador
    /// ridge (X = debug do cérebro pós-KAN/CfC, mesma fonte do --observar).
    pub piloto_formula: Option<crate::piloto_linear::PilotoLinear>,
    /// PILOTO v2 (não-linear). Mesma posição no tick, mesmo X.
    pub piloto_forja: Option<crate::piloto_forja::PilotoForja>,
    /// M4: pesos do maestro por ser (n×16), preenchidos pelo main por geração.
    pub gates_w: Vec<f32>,
    /// M4: último gate aplicado ao ser 0 (telemetria [neuromod] do main).
    pub ultimo_gate: [f32; 4],
    /// Metade LENTA do cérebro (System 2): CfC-64 → Dense → Dense, 1 tick a cada 8.
    /// Estava ausente de todo o caminho GPU — `grep slow src/gpu/` voltava vazio — o que
    /// significa que "portar o cérebro para a GPU" tinha na verdade portado só a metade
    /// rápida. As três saídas modulam agressão, teto de acelerador e viés de volante.
    pub slow: SlowBrainGpu,
    /// Amostras da saída do lento ao longo da geração, para MEDIR se ele merece existir.
    /// Uma linha por amostra, três colunas — alimenta `brain_capacity::participation_ratio`.
    pub slow_samples: Vec<Vec<f32>>,
    /// Última intenção neural, reusada nos ticks em que o cérebro não dispara.
    pub last_intents: Vec<[f32; 96]>,
    /// Ticks de física por decisão neural. 1 = decide todo tick (64 Hz).
    ///
    /// É a "velocidade de simulação" pelo lado do cérebro. O `motor.rs` tinha esse
    /// mecanismo adaptativo pelo cortisol e ele foi DESLIGADO com a justificativa
    /// registrada em motor.rs:1717 — "skip_n=2 em gen>=10 reduzia brain freq pra 30Hz e
    /// degradava DNA reload". Ou seja: já se sabia que existe um ótimo interior, e a
    /// resposta foi travar em 1 em vez de medir onde ele fica. Aqui vira parâmetro.
    pub brain_skip: u32,
    /// When enabled, a Fly backend is the direct command source and native brain stages
    /// are not dispatched or read back. Default false preserves LegacyHybrid behavior.
    pub brain_control_direct: bool,
    /// Modular brain (#290). When set it replaces the fast and slow brains on the
    /// race path: neither is dispatched and `intents[0..3]` come from it.
    pub modular: Option<universe::gpu::modular::ModularGpu>,
    /// `--mod-intent-dump`: raw `intents[0..3]` of every car, every tick (f32 LE).
    pub mod_intent_dump: Option<std::io::BufWriter<std::fs::File>>,
    pub brain_tick: u32,
    /// Raw three-channel source command captured before Fly readout adaptation or
    /// native motor transforms. Empty unless the outer loop is writing a replay.
    pub replay_raw_motor: Vec<[f32; 3]>,
    pub replay_capture: bool,
    pub racing_line: RacingLine,
    /// Host mirror of the three heritable curvature horizons. The spatial GPU
    /// receives the complete sensor bank; this compact copy lets the existing
    /// racing-line projection compute geometrically correct arc lookaheads in the
    /// same CPU pass, without reading sensor genes back from VRAM every tick.
    pub(crate) sensor_curve_ranges: Vec<[f32; 3]>,
    pub grid_cpu: Vec<u32>,
    pub grid_size_cpu: u32,
    pub cell_size_cpu: f32,
    pub phys_gpu: PhysicsGpu,
    /// CfC de percepção + min_wall_ahead + edge_row6/7 — kernel `retina_digest.wgsl`.
    /// Substitui o antigo readback de 340 KB/tick (retina inteira) + laço Rust
    /// (`percept_cfc: Vec<RetinaPerception>` rodando na CPU); ver doc do módulo
    /// `gpu::retina_digest` para o antes/depois completo.
    pub retina_digest: RetinaDigestGpu,
    pub capacity: usize,
    /// Per-kernel GPU timing (`--kernel-profile`, gated by `statics::perfil_kernel()`).
    /// `None` when the device lacks `TIMESTAMP_QUERY` (checked once at construction).
    /// Lives here rather than in `statics.rs` because it owns a `QuerySet` and two
    /// buffers — device-backed state, not a CLI knob (see the ownership table in
    /// `statics.rs` for why state and dose are kept apart).
    pub timer: Option<GpuTimer>,

    // ── Amostras de ativação (E4, `--ativacao`) ─────────────────────────────
    // Todas bounded por geração: `main.rs` faz `std::mem::take` no relatório de
    // fim-de-geração (mesmo padrão de `slow_samples`) — sem isso acumulariam sem
    // limite numa bateria longa (risco R6 do REFACTOR_PLAN.md).
    /// Estado CfC de L1 (96 valores), uma linha por (ser, tick amostrado).
    pub l1_samples: Vec<Vec<f32>>,
    /// `final_intent[0..48]` (saída pós-L2), uma linha por (ser, tick amostrado).
    /// Reaproveita o readback de `intents` que já acontece todo tick — custo extra
    /// zero além do `l1_samples` (ver comentário no ponto de amostragem em `tick()`).
    pub l2_samples: Vec<Vec<f32>>,
    /// (throttle, steer, brake) do "campeão" (ser 0 = elite herdado da geração
    /// anterior sem mutação — mesmo raciocínio do bloco `[elite]` em main.rs),
    /// amostrado no mesmo passo — usado para entropia de política.
    pub policy_samples: Vec<[f32; 3]>,
    /// Índices de ser com NaN/Inf detectado no estado L1 nesta geração (guarda de
    /// runtime, item 5 do E4). Populado em `tick()`, consumido/relatado em `main.rs`.
    pub nan_seres: std::collections::HashSet<usize>,

    // ── Regiões da pista × ativação (`--regioes`, src/analysis/regioes.rs) ─────
    // Nunca cruzávamos ativação com POSIÇÃO. Estes dois vetores andam em LOCKSTEP
    // com `l1_samples`/`l2_samples` — empilhados na MESMA iteração do mesmo loop,
    // então `regiao_l1[i]` é o contexto físico (curvatura/velocidade/dist_parede)
    // exato do (ser, tick) que produziu `l1_samples[i]`. É o que garante o
    // alinhamento por índice que `analysis::regioes::analisar` exige sem precisar
    // carregar tick/ser junto — mais barato e sem acoplar os dois módulos.
    /// Contexto alinhado a `l1_samples` (mesmo tamanho sempre, mesmo `continue` em NaN).
    pub regiao_l1: Vec<ContextoAmostra>,
    /// Contexto alinhado a `l2_samples` (mesmo tamanho sempre — L2 nunca pula por NaN).
    pub regiao_l2: Vec<ContextoAmostra>,
    /// κ(x,z) da pista atual — recalculado em `new()` e em `reload_world()` (rotação
    /// de pistas, `--pistas`/`--pista-held-out`) para nunca medir curvatura da pista
    /// errada depois de uma troca.
    track_curvatura: CurvaturaPista,

    // ── HOSTILE WORLD (BODY PHASE, 2026-08-17) ──────────────────────────────
    //
    // STATE, not dose. The dose knobs are in `statics.rs` and its ownership table
    // says why: a static is a knob the CLI turns once, and simulation state in a
    // process global is how one run contaminates the next inside the same process.
    // All four are inert at their defaults (empty vector / `None` / 0), so a run
    // without the new flags takes exactly the old code path.
    /// D7 energy stations of the CURRENT generation. Empty = `--resource-scarce` off.
    /// Placed by `main()` once per generation (same seed ⇒ same field for every being
    /// of the generation, the D2 comparability contract); drained and recharged here.
    pub stations: Vec<universe::resources::EnergyStation>,
    /// Dose of the station field, rebuilt by `main()` from the `--recurso-*` statics.
    pub station_cfg: universe::resources::StationConfig,
    /// Scripted predator of the CURRENT generation. `None` = `--predator` off.
    pub predator: Option<universe::predator::Predator>,
    /// Dose of the predator, rebuilt by `main()` from the `--predator*` statics.
    pub predator_params: universe::predator::PredatorParams,
    /// Tick index below which the predator does not drain — `--predator-grace`.
    pub predator_grace_ticks: usize,
    /// Per-being tyre-thermal parameters. Empty = `--tire-thermal` off. One entry per
    /// being because the optimum is heterogeneous; each entry is DC-normalised
    /// separately, so selection sees the behaviour and not the parameter.
    pub thermal: Vec<universe::tire_thermal::ThermalParams>,
    /// D8 per-being sensory subscription, life/tick. Same shape and lifetime as
    /// `fiacao_custo`: constant during a generation because the weights are. Empty = off.
    pub sensor_cost: Vec<f32>,

    // ── Telemetry of the hostile world, accumulated over one generation ──────
    // `main()` zeroes these at the start of every generation and prints them in the
    // `[recurso]` / `[predador]` / `[pneu]` lines. They are counters, not decisions:
    // nothing in the tick reads them back.
    /// Beings whose fuel reached zero this generation (each being counted once).
    pub tel_dry_beings: u32,
    /// Being-ticks spent inside the predator's drain radius.
    pub tel_predator_ticks: u64,
    /// Total life ticks the predator took this generation.
    pub tel_predator_life: f64,
    /// Fuel actually transferred by the stations this generation, fuel units.
    pub tel_station_fuel: f64,
    /// Sum over sampled being-ticks of the normalised tyre temperature, and the count —
    /// the mean is the honest way to report a per-tick state in one number.
    pub tel_tire_temp_sum: f64,
    /// Sum of SQUARED normalised temperature, for the standard deviation.
    ///
    /// The mean is the wrong canary for this mechanism and the sweep of 2026-08-26 showed
    /// why: `normalize_dc` exists precisely to hold the MEAN grip fixed across doses, so
    /// asking the mean temperature to move is asking the DC normaliser to fail. Measured,
    /// the mean barely budges (0.531 at g=0.5 against 0.488 at g=2.0) while the dose is a
    /// factor of four. What the dose controls is the SWING, so that is what has to be
    /// printed, or the canary passes a mechanism that is not integrating.
    pub tel_tire_temp_sq: f64,
    pub tel_tire_temp_n: u64,

    // ── C0 per-tick lap telemetry (PRD `docs/PRD-CEREBRO-NEUROMOD.md` §C0) ──
    // Three per-being vectors rewritten from scratch every `tick()`, which `main()`
    // reads right after the call and hands to `laps::LapTracker::on_tick`. They live
    // here, and not in `main()`, because the three values are produced at three
    // different points INSIDE this function (grass in the proprioception block, dry in
    // the fuel drain, damage in the hidden-damage block); recomputing them outside
    // would be a second copy of three formulas. Length `n` after every `tick()`.
    // Nothing in the tick reads them back — they are telemetry, not state.
    /// Being standing on a grass voxel this tick (the value behind `prop[9]`).
    pub lap_grass: Vec<bool>,
    /// Hidden damage actually added to the being this tick, after the 1.0 clamp.
    pub lap_damage: Vec<f32>,
    /// The being's tank reached zero this tick (the `tel_dry_beings` event).
    pub lap_dry: Vec<bool>,
    // ── C1 — SECTOR HIPPOCAMPUS (docs/PRD-CEREBRO-NEUROMOD.md §C1) ──────────
    //
    // STATE, not dose — same reasoning as the hostile-world block above, and the same
    // consequence: the three CLI knobs live in `statics.rs`, the 24 memory slots per
    // being live here. All three fields are inert at their defaults (empty vectors,
    // `None`), so a run without `--hippocampus-sector` takes exactly the old code path.
    /// One hippocampus per being, index-aligned with `states`. Empty = the organ was
    /// never switched on this run. Rebuilt (not carried) at the start of every
    /// generation by `main()`: memory that survives a generation boundary would make the
    /// champion's re-evaluation non-deterministic.
    pub hip_mem: Vec<universe::gpu::hippocampus::SectorMemory>,
    /// `n × N_HIP_GENES` hippocampus weights, filled once per generation by `main()` from
    /// the genomes — the same lifetime and the same reason as `gates_w`: the genes do not
    /// change inside a generation, so flattening them once per generation beats reaching
    /// into the genome on every tick.
    pub hip_genes: Vec<f32>,
    /// `--hippocampus-sector`: per-generation `hip_gen<N>.f32` recording of being 0, one row
    /// of `HIP_OBS_COLS` f32 per tick. A SEPARATE file from `obs.f32` on purpose —
    /// `obs.f32` is 394 fixed columns and several tools index into it by offset.
    pub hip_writer: Option<std::io::BufWriter<std::fs::File>>,
    /// FLY MAP (docs/FLY-MAP-BRAIN.md) — the Drosophila connectome, resident on this same
    /// device, stepped once per tick. `None` unless `--fly-map` was given, and `None` is
    /// the whole flag-off contract: no buffer is created, no kernel is recorded, no
    /// readback happens and the tick is byte-for-byte the one that predates this field.
    ///
    /// State, not dose: it owns seventeen device buffers, so it lives here and not in
    /// `statics.rs` — the same line the ownership table there draws for `GpuTimer`.
    pub fly: Option<FlyMapGpu>,
    /// Per-being steering adaptation for `--fly-readout reflex` (F4v). Empty and untouched
    /// unless `--fly-reflex-alpha`/`--fly-reflex-gain` are asked for.
    fly_reflex_adapt: Vec<universe::fly_map::ReflexAdaptation>,
    visual_telemetry: Option<visual_telemetry::VisualTelemetry>,
    pub driving_diagnostics: Option<driving_diagnostics::DrivingDiagnostics>,
    pub lifetime_reward_sum: Vec<f32>,
    pub per_being_heads: Vec<[[f32; KAN_OUT_KNOTS]; 3]>,
    pub lifetime_reward_ticks: u32,
    /// Requests exact contact telemetry from the physics kernel for the evolutionary
    /// objective even when the heavier selected-being diagnostics are disabled.
    pub collect_contact_metrics: bool,
    pub erase_fast_memory: bool,
    /// Event-driven LIF fly map. Mutually exclusive with `fly`: both models would
    /// otherwise consume the same connectome while only one command stream is applied.
    pub fly_spiking: Option<FlySpikingGpu>,
}

/// Contexto físico (curvatura/velocidade/dist_parede) de UM ser neste tick, para
/// pareamento 1:1 com uma amostra de ativação (`--regioes`). Função livre (não método,
/// não closure) de propósito: evita qualquer disputa de borrow com `self` no ponto de
/// chamada, que já mistura leitura de `states`/`phys_states` com `self.l1_samples.push`
/// no mesmo bloco — ver `tick()`.
/// Signed bearing of `rel` in the being's own basis, normalised to `[-1, 1]`.
///
/// `atan2(rel · lat, rel · fwd) / PI`, with `fwd`/`lat` the unit basis vectors the
/// physics state carries (`lat = [fwd.z, 0, -fwd.x]`, `gpu/physics.rs:105`). Positive
/// means "toward `+lat`" — stated as a basis rather than as "right", because no
/// `file:line` in this repository fixes the world's handedness, and a word that is
/// wrong reads exactly like a word that is right.
///
/// A zero vector answers 0.0, the same code the block uses for "no target". That
/// collision is deliberate and matches the wall probes: a target sitting exactly on
/// the being is not distinguishable from no target, and the paired proximity channel
/// is what separates them (`perception/channels.rs`, BODY_SLOTS doc).
///
/// Pinned by `bearing_sign_follows_the_lat_basis` — the sign of a bearing is invisible
/// to every aggregate statistic this project prints, so it gets a test, not a comment.
fn signed_bearing(rel: bevy::math::Vec2, fwd: bevy::math::Vec2, lat: bevy::math::Vec2) -> f32 {
    let f = rel.dot(fwd);
    let l = rel.dot(lat);
    if f == 0.0 && l == 0.0 {
        return 0.0;
    }
    l.atan2(f) / std::f32::consts::PI
}

fn contexto_regiao(
    track: &CurvaturaPista,
    p: &PhysicsStateGpu,
    dist_parede: f32,
) -> ContextoAmostra {
    let curvatura = track.curvatura_em(p.pos[0], p.pos[2]);
    let velocidade = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
    ContextoAmostra {
        curvatura,
        velocidade,
        dist_parede,
    }
}

/// Population-relative proximity input used only in explicitly social worlds.
///
/// Evolution evaluates each genome on an independent copy of the same driving task.
/// Therefore the default must be zero: an elite's observation cannot depend on what
/// unrelated candidate genomes happen to do beside it. Racing and traffic experiments
/// can enable the signal with `--social-sensors`.
fn competitive_stress(
    positions: &[[f32; 2]],
    forwards: &[[f32; 2]],
    being: usize,
    enabled: bool,
) -> f32 {
    if !enabled || being >= positions.len() || being >= forwards.len() {
        return 0.0;
    }
    let [px, pz] = positions[being];
    let [fx, fz] = forwards[being];
    let mut has_near_ahead = false;
    let mut min_dist_any = f32::MAX;
    for (other, &[ox, oz]) in positions.iter().enumerate() {
        if other == being {
            continue;
        }
        let dx = ox - px;
        let dz = oz - pz;
        let dist = (dx * dx + dz * dz).sqrt();
        min_dist_any = min_dist_any.min(dist);
        if dist < 20.0 && (dx * fx + dz * fz) / dist.max(0.01) > 0.3 {
            has_near_ahead = true;
        }
    }
    if has_near_ahead {
        1.0
    } else if min_dist_any < 40.0 {
        0.5
    } else {
        0.0
    }
}

impl GpuCtx {
    /// Instantiate the new scenario at a generation boundary, never over a live body.
    pub fn start_organism(
        &mut self,
        genomes: &[universe::gpu::evolution::Genome],
        stations: &[[f32; 8]],
        traffic_lights: &[universe::gpu::traffic::TrafficLight],
        founders: usize,
        taxi_mode: universe::gpu::taxi::TaxiMode,
    ) -> Result<(), &'static str> {
        if self.fly.is_some() || self.fly_spiking.is_some() || self.brain_control_direct {
            return Err("organism-taxi-v1 requires the native 96-intent action interface");
        }
        if hippocampus_active()
            || self.obs_writer.is_some()
            || self.wave_writer.is_some()
            || self.visual_telemetry.is_some()
        {
            return Err(
                "organism resident scenario requires native recurrent memory and driving-diagnostics; legacy hippocampus/raw capture are unsupported",
            );
        }
        if PILOTO_GANHO.load(Ordering::Relaxed) != 0.0
            || PILOTO_SENSOR.load(Ordering::Relaxed) != 0.0
        {
            return Err("organism resident scenario does not permit host pilot overrides");
        }
        if self.piloto_formula.is_some() || self.piloto_forja.is_some() {
            return Err("organism-taxi-v1 does not permit pilot overrides");
        }
        let mut body =
            universe::gpu::organism::OrganismGpu::new(&self.device, &self.queue, self.capacity);
        body.set_config_flags(
            universe::gpu::organism::CONFIG_DISABLE_OLD_THERMAL
                | universe::gpu::organism::CONFIG_STATIC_REST,
        )?;
        if self.frozen_life {
            body.set_life_flags(universe::gpu::organism::LIFE_FROZEN)?;
        }
        body.reset_with_initial(
            &self.queue,
            &genomes.iter().map(|g| g.organism).collect::<Vec<_>>(),
            &self.bench_initial_bodies,
        )?;
        let mut taxi =
            universe::gpu::taxi::TaxiGpu::new(&self.device, &self.queue, self.capacity, stations);
        taxi.set_observation_version(NAVIGATION_OBSERVATION.load(Ordering::Relaxed));
        // Must be selected before `encode_birth`: the school bench supplies isolated
        // reserves, while the production taxi world transfers them from station stock.
        taxi.set_mode(taxi_mode);
        self.taxi = Some(taxi);
        if founders > genomes.len() {
            return Err("founder count exceeds population");
        }
        // Dead capacity slots must not receive genesis resources or money.
        for slot in founders..genomes.len() {
            self.queue.write_buffer(
                &body.buf_state,
                ((slot * 128 + 29) * 4) as u64,
                bytemuck::bytes_of(&0.0f32),
            );
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.taxi.as_ref().unwrap().encode_birth(
            &self.device,
            &mut encoder,
            &body.buf_state,
            genomes.len(),
        );
        self.queue.submit(Some(encoder.finish()));
        self.organism_feedback = Some(universe::gpu::organism_feedback::OrganismFeedback::new(
            &self.device,
        ));
        self.organism_orientation =
            Some(universe::gpu::organism_orientation::OrganismOrientationGpu::new(&self.device));
        let action =
            universe::gpu::organism_action::OrganismActionGpu::new(&self.device, self.capacity);
        action.upload_heads(&self.queue, &self.per_being_heads)?;
        self.organism_action = Some(action);
        self.organism_sensors = Some(universe::gpu::organism_sensors::OrganismSensorsGpu::new(
            &self.device,
            &self.grid_cpu,
            self.grid_size_cpu as usize,
            self.cell_size_cpu,
            &self.racing_line,
            &self.sensor_curve_ranges[..genomes.len()],
            social_sensors_on(),
            continuous_wall_probes(),
        )?);
        self.organism_telemetry = Some(
            universe::gpu::organism_telemetry::OrganismTelemetryGpu::new(
                &self.device,
                self.capacity,
            ),
        );
        self.traffic = Some(universe::gpu::traffic::TrafficGpu::new(
            &self.device,
            self.capacity,
            traffic_lights,
        )?);
        self.traffic_samples.clear();
        self.organism_resident_ready = false;
        self.organism = Some(body);
        self.organism_samples.clear();
        self.lap_grass = vec![false; genomes.len()];
        self.lap_damage = vec![0.0; genomes.len()];
        self.lap_dry = vec![false; genomes.len()];
        self.lifetime_reward_sum = vec![0.0; genomes.len()];
        self.lifetime_reward_ticks = 0;
        Ok(())
    }

    /// Read state only at declared telemetry/generation boundaries.
    pub fn sample_organism(&mut self, states: &mut [BeingState]) -> Result<(), &'static str> {
        let body = self
            .organism
            .as_ref()
            .ok_or("organism scenario is disabled")?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        body.encode_snapshot(&mut encoder, states.len())?;
        self.queue.submit(Some(encoder.finish()));
        let sample = body.read_snapshot(&self.device, states.len())?;
        for (host, resident) in states.iter_mut().zip(&sample) {
            let v = &resident.values;
            if v.iter().any(|value| !value.is_finite()) {
                return Err("nonfinite organism state");
            }
            host.fuel = f64::from(v[0]);
            host.fuel_capacity = f64::from(v[18]);
            host.life_left = if v[29] > 0.5 { 1.0 } else { 0.0 };
            host.dano = 1.0 - v[8];
            host.collision_energy_j = v[100] as f64;
            host.impact_count = v[101] as u32;
            if v[60] > 0.5 {
                host.phys.throttle = v[57];
                host.phys.steer = v[58];
                host.phys.brake_cmd = v[59];
            }
            if v[47] > 0.0 {
                host.phys.max_torque = v[53];
                host.phys.brake_torque_max = v[54];
                host.phys.mass = v[55];
            }
        }
        self.organism_samples = sample;
        Ok(())
    }

    /// Enables the opt-in fly activation trace. The header is written once and each
    /// sampled record is appended only after the corresponding GPU readback completed.
    pub fn enable_spiking_trace(
        &mut self,
        path: &str,
        every: usize,
        being: usize,
    ) -> std::io::Result<()> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        let n = self
            .fly_spiking
            .as_ref()
            .map(|fly| fly.neurons())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "spiking trace requires an active FlySpikingGpu",
                )
            })?;
        if being >= self.capacity {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("trace being {being} is outside capacity {}", self.capacity),
            ));
        }
        universe::fly_map::spiking::write_trace_header(&mut writer, n, being)?;
        self.spiking_trace_writer = Some(writer);
        self.spiking_trace_every = every.max(1);
        self.spiking_trace_being = being;
        Ok(())
    }

    /// Zeroes the hostile-world telemetry counters. Called by `main()` at the start of
    /// every generation, for the same reason `audit::nova_geracao()` exists: a counter
    /// that accumulates across generations reports the run, and the question is always
    /// about THIS generation.
    pub fn reset_hostile_telemetry(&mut self) {
        self.tel_dry_beings = 0;
        self.tel_predator_ticks = 0;
        self.tel_predator_life = 0.0;
        self.tel_station_fuel = 0.0;
        self.tel_tire_temp_sum = 0.0;
        self.tel_tire_temp_sq = 0.0;
        self.tel_tire_temp_n = 0;
    }

    /// Stations that are drained below the useful threshold — the `[recurso]` number
    /// that says whether the field was actually contested.
    pub fn stations_exhausted(&self) -> usize {
        let floor = universe::resources::MIN_USEFUL_CHARGE_FRAC * self.station_cfg.capacity;
        self.stations.iter().filter(|s| s.charge < floor).count()
    }

    /// Carrega pesos dos engines na GPU.
    pub fn upload_engines(&self, engines: &[SovereignEngine]) {
        let refs: Vec<&SovereignEngine> = engines.iter().take(self.capacity).collect();
        self.brain.upload_weights(&refs);
        // Pesos do lento na mesma ordem de `SlowBrain::all_weights()`, para que a
        // evolução mute um vetor só e o kernel leia o layout que já espera.
        let mut slow_w: Vec<f32> = Vec::with_capacity(refs.len() * 1091);
        for e in &refs {
            slow_w.extend_from_slice(&e.slow_brain.all_weights());
        }
        self.slow.upload_weights(&slow_w, refs.len());
    }

    /// Upload the full sensory genome and retain only its curvature horizons on
    /// the host. The host copy is generation state, never a CPU/GPU tick transfer.
    pub fn upload_sensors(&mut self, sensors: &[f32], n: usize) {
        use universe::gpu::evolution::{N_SENSOR_GENES, sensor_idx};
        self.percept.upload_sensors(&self.queue, sensors, n);
        assert_eq!(sensors.len(), n * N_SENSOR_GENES);
        self.sensor_curve_ranges.resize(n, [0.0; 3]);
        for (being, genes) in sensors.chunks_exact(N_SENSOR_GENES).enumerate() {
            self.sensor_curve_ranges[being] = [
                genes[sensor_idx::CURV_NEAR_M],
                genes[sensor_idx::CURV_MID_M],
                genes[sensor_idx::CURV_FAR_M],
            ];
        }
    }

    /// C1 — the hippocampus bias for being `i`, ALREADY multiplied by `HIP_AUTHORITY`.
    ///
    /// Returns `[0.0, 0.0, 0.0]` — bit for bit, not approximately — whenever the organ is
    /// not active for this run, when the bank has not been sized, or when the genes are
    /// all zero (`gpu::hippocampus::bias`, identity contract). Adding an exact `+0.0` to a
    /// finite command leaves its bits untouched, which is what keeps a run without
    /// `--hippocampus-sector` identical to a run of the binary that predates C1.
    ///
    /// (The one IEEE exception, recorded rather than hidden: `-0.0 + 0.0` is `+0.0`. To
    /// reach it, `kan_eval` and the slow brain's bias would both have to be exactly
    /// `-0.0` on the same tick, and the result would still compare equal and propagate
    /// identically through every later operation — the physics never divides by a command.)
    pub(crate) fn hippocampus_bias(&self, i: usize) -> [f32; universe::gpu::hippocampus::HIP_OUTPUTS] {
        use universe::gpu::hippocampus as hip;
        if !hippocampus_active() || i >= self.hip_mem.len() {
            return [0.0; hip::HIP_OUTPUTS];
        }
        let genes = match self
            .hip_genes
            .get(i * hip::N_HIP_GENES..(i + 1) * hip::N_HIP_GENES)
        {
            Some(g) => g,
            None => return [0.0; hip::HIP_OUTPUTS],
        };
        let mem = &self.hip_mem[i];
        let x = mem.read_gated(mem.read_sector(), hippocampus_erase());
        let mut b = hip::bias(genes, &x);
        for v in b.iter_mut() {
            *v *= hip::HIP_AUTHORITY;
        }
        b
    }

    /// Clear the physical image which is copied into temporal vision next tick.
    pub fn clear_physical_retina_slot(&self, being: usize) {
        assert!(being < self.capacity);
        let bytes = (universe::config::iara::vision::RETINA_TOTAL * 4) as u64;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buf_retina_out, being as u64 * bytes, Some(bytes));
        self.queue.submit(Some(encoder.finish()));
    }

    /// Resets every recurrent state owned by this context for the active beings.
    /// Called between generations so offspring start without inherited memory.
    pub fn reset_cfc(&mut self, n: usize) {
        if let Some(m) = self.modular.as_ref() {
            m.reset_state(n);
        }
        self.lifetime_reward_sum.fill(0.0);
        self.lifetime_reward_ticks = 0;
        self.retina_digest.reset(&self.queue, n);
        self.percept.reset_temporal(&self.device, &self.queue, n);

        // `PerceptionGpu::reset_temporal` clears its private `buf_retina_prev`, but the
        // next tick starts by copying THIS physical-retina output into that buffer before
        // rendering the newborn's first frame. If the output still contains the final
        // frame of the previous generation, the clear is immediately undone and motion
        // channels describe another being's last view. A recurrent controller can amplify
        // that one-frame pulse for the whole episode, which made an unchanged elite score
        // 2,101 m in one generation and 401 m in the next. Clear both sides of the visual
        // history at the life boundary.
        let retina_bytes = (n.min(self.capacity)
            * universe::config::iara::vision::RETINA_TOTAL
            * std::mem::size_of::<u32>()) as u64;
        if retina_bytes > 0 {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physical-retina-generation-reset"),
                });
            encoder.clear_buffer(&self.buf_retina_out, 0, Some(retina_bytes));
            self.queue.submit(Some(encoder.finish()));
        }
        for being_idx in 0..n {
            self.slow.reset_being(being_idx);
        }
        self.fly_reflex_adapt.clear();
        if self.brain_control_direct {
            if let Some(fly) = self.fly.as_ref() {
                fly.reset_state();
            }
            if let Some(fly) = self.fly_spiking.as_ref() {
                fly.reset_state();
            }
        }
        if let Some(telemetry) = self.visual_telemetry.as_mut() {
            telemetry.reset();
        }
    }

    /// Troca a pista sem recriar device/pipelines/bind-groups — só reescreve os
    /// buffers estáticos (grade/fluxo/alturas/heightmap) via `write_buffer` (P1:
    /// rotação de pistas por geração + avaliação held-out, ver
    /// docs/PLANO_EVOLUCAO.md §P1).
    ///
    /// NÃO chamado em nenhum caminho quando `--pistas`/`--pista-held-out` estão
    /// ausentes — o binário sem essas flags nunca invoca este método, então o
    /// comportamento (e o A/B em andamento) fica bit-a-bit idêntico ao de antes
    /// desta mudança.
    ///
    /// Só é seguro porque `VoxelWorld::new` usa `size=320`/`cell_size=3.0`
    /// CONSTANTES independentes da seed (world.rs) — nenhum buffer estático muda de
    /// tamanho entre pistas, então dá pra sobrescrever em vez de realocar. Custo:
    /// ~400 KB de upload total (grid×3 + heights + hmap), sub-milissegundo — ver a
    /// estimativa em docs/PLANO_EVOLUCAO.md §P1 (irrelevante perto dos ~19,2 s/gen
    /// medidos no P0).
    pub fn reload_world(&mut self, world: &VoxelWorld) {
        debug_assert_eq!(
            world.size as u32, self.grid_size,
            "reload_world: new track has a grid of a different size — buffer does not reallocate"
        );
        debug_assert!(
            (world.cell_size - self.cell_size).abs() < 1e-6,
            "reload_world: new track has a different cell_size — buffer does not reallocate"
        );

        let grid_u32: Vec<u32> = world.grid.iter().map(|v| *v as u32).collect();
        self.queue
            .write_buffer(&self.buf_grid, 0, bytemuck::cast_slice(&grid_u32));

        self.percept.reload_world(&self.queue, world);

        let grid_u8: Vec<u8> = world.grid.iter().map(|v| *v as u8).collect();
        self.phys_gpu.reload_world(&grid_u8, &world.height_map);

        // Cópias CPU que ficariam presas na pista antiga se esquecidas aqui — ver
        // risco correspondente em docs/PLANO_EVOLUCAO.md §P1: `racing_line`
        // alimenta os canais sensoriais 108-110 (linha ideal), `grid_cpu` alimenta
        // o voxel-sob-o-ser (dopamina/joy_tick, colisão CPU-side dos raios de
        // parede em `tick()`).
        self.racing_line = world.racing_line.clone();
        self.grid_cpu = grid_u32;

        // κ(x,z) da pista NOVA — sem isto, depois de uma troca de pista (`--pistas`/
        // `--track-held-out`), `--regions` continuaria medindo curvatura da pista
        // ANTERIOR contra amostras de ativação da pista atual: números com aparência
        // válida, silenciosamente errados.
        let wps: Vec<(f32, f32)> = world.waypoints_world.iter().map(|p| (p.x, p.y)).collect();
        self.track_curvatura = CurvaturaPista::medir(&wps);
    }
}

#[cfg(test)]
mod testes_ordem {
    /// TRAVA DE ORDEM: o override do piloto TEM de acontecer antes da montagem de
    /// `phys_states`, senão o comando da fórmula não chega ao motor — ele fica só
    /// no `intents`, que depois disso só alimenta `mem0` (canal de percepção 120).
    ///
    /// Esse foi um erro REAL (2026-08-16): o bloco estava depois do `.collect()` e
    /// a bateria inteira mediu o campeão com um canal de memória contaminado,
    /// acreditando estar medindo o clone dirigindo. Achado por auditoria
    /// adversarial; a evidência que matou foi "comandos aplicados bit-a-bit
    /// idênticos aos do campeão nos 576 primeiros ticks enquanto o intent gravado
    /// já diferia em 0,60 desde o tick 0".
    ///
    /// O teste lê o PRÓPRIO fonte: é a única forma de travar ordem entre dois
    /// trechos do mesmo tick sem montar uma GPU no teste.
    #[test]
    fn piloto_entra_antes_da_fisica() {
        // modsplit: both markers now live in context/tick_motor.rs (pilot method first).
        let fonte = include_str!("tick_motor.rs");
        // The markers are assembled at RUNTIME: written literally here, the
        // test's own `include_str!` would match itself (the test started
        // counting 3 occurrences of itself on the first attempt).
        let m_piloto = format!("MARCA-{}-PILOTO", "ORDEM");
        let m_phys = format!("MARCA-{}-FISICA", "ORDEM");
        let i_piloto = fonte.find(&m_piloto).expect("pilot marker missing");
        let i_phys = fonte.find(&m_phys).expect("physics marker missing");
        assert!(
            i_piloto < i_phys,
            "REGRESSION: the pilot override (byte {i_piloto}) is AFTER the \
             phys_states assembly (byte {i_phys}) — the formula doesn't reach the motor."
        );
        // And there can only be ONE override block (there were two during the fix).
        assert_eq!(
            fonte.matches(&m_piloto).count(),
            1,
            "pilot marker duplicated in the code"
        );
    }
}

#[cfg(test)]
mod social_sensor_tests {
    use super::competitive_stress;

    #[test]
    fn independent_evaluation_ignores_the_other_genomes_positions() {
        let forwards = [[1.0, 0.0], [1.0, 0.0]];
        let close_ahead = [[0.0, 0.0], [5.0, 0.0]];
        let far_away = [[0.0, 0.0], [500.0, 0.0]];

        assert_eq!(competitive_stress(&close_ahead, &forwards, 0, false), 0.0);
        assert_eq!(competitive_stress(&far_away, &forwards, 0, false), 0.0);
    }

    #[test]
    fn social_world_distinguishes_ahead_nearby_and_empty_space() {
        let forwards = [[1.0, 0.0], [1.0, 0.0]];
        assert_eq!(
            competitive_stress(&[[0.0, 0.0], [5.0, 0.0]], &forwards, 0, true),
            1.0
        );
        assert_eq!(
            competitive_stress(&[[0.0, 0.0], [-5.0, 0.0]], &forwards, 0, true),
            0.5
        );
        assert_eq!(
            competitive_stress(&[[0.0, 0.0], [500.0, 0.0]], &forwards, 0, true),
            0.0
        );
    }
}

#[cfg(test)]
mod hostile_world_tests {
    use super::signed_bearing;
    use bevy::math::Vec2;

    /// `fwd`/`lat` exactly as `gpu::physics::make_physics_state` builds them:
    /// `lat = [fwd.z, 0, -fwd.x]`, projected onto the XZ plane.
    fn basis(fwd: Vec2) -> (Vec2, Vec2) {
        (fwd, Vec2::new(fwd.y, -fwd.x))
    }

    /// The bearing's sign follows the `lat` basis vector, and nothing else.
    ///
    /// Why a test and not a comment: a flipped bearing is invisible to every aggregate
    /// this binary prints. The being would steer away from the station it should reach
    /// and into the predator it should flee, the fitness would just be lower, and the
    /// conclusion on the page would be "the pressure does not select", which is exactly
    /// the sentence the whole BODY PHASE exists to test. The `-0.5` case is the load
    /// bearing one: `-lat` is where the doc's word "left" is either right or wrong, and
    /// the basis is the only thing checkable.
    #[test]
    fn bearing_sign_follows_the_lat_basis() {
        for fwd in [
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.7071, 0.7071),
        ] {
            let (f, l) = basis(fwd);
            assert!(
                (f.length() - 1.0).abs() < 1e-4 && (l.length() - 1.0).abs() < 1e-4,
                "basis must stay unit-length"
            );
            assert!(f.dot(l).abs() < 1e-4, "basis must stay orthogonal");
            assert!(
                signed_bearing(f * 10.0, f, l).abs() < 1e-5,
                "straight ahead is 0"
            );
            assert!(
                (signed_bearing(l * 10.0, f, l) - 0.5).abs() < 1e-5,
                "toward +lat is +0.5 (a quarter turn = pi/2, over pi)"
            );
            assert!(
                (signed_bearing(-l * 10.0, f, l) + 0.5).abs() < 1e-5,
                "toward -lat is -0.5"
            );
            assert!(
                (signed_bearing(-f * 10.0, f, l).abs() - 1.0).abs() < 1e-5,
                "directly behind saturates at |1|"
            );
        }
    }

    /// The encoded range never leaves `[-1, 1]`, at any distance and any direction.
    ///
    /// The shader clamps, so an out-of-range host value does not error — it pins the
    /// channel at 127, which reads as a working sensor stuck on maximum. That failure
    /// mode is why the range is asserted on the host side, where it is still a bug.
    #[test]
    fn bearing_stays_inside_the_encodable_range() {
        let (f, l) = basis(Vec2::new(0.0, 1.0));
        for step in 0..360 {
            let a = (step as f32).to_radians();
            for d in [0.001f32, 1.0, 350.0] {
                let b = signed_bearing(Vec2::new(a.cos(), a.sin()) * d, f, l);
                assert!(b >= -1.0 && b <= 1.0, "bearing {b} outside [-1,1]");
            }
        }
        // A target exactly on top of the being answers the same 0.0 as "no target".
        // Deliberate, documented, and paired with a proximity channel that separates
        // the two — asserted so nobody "fixes" it into a NaN.
        assert_eq!(signed_bearing(Vec2::ZERO, f, l), 0.0);
    }

    /// `--tire-thermal 0` must be EXACTLY off, not approximately off.
    ///
    /// The dose scales the depth of the grip curve, so gain 0 puts the floor at 1.0 and
    /// the whole curve collapses onto the constant 1.0 — `env_grip` is then the same
    /// 1.0 the physics state is born with. A dose whose "off" is 0.999 would make the
    /// off arm of the A/B a different world from the no-flag run, and the paired
    /// comparison would be measuring the difference between two ON arms.
    #[test]
    fn thermal_gain_zero_is_exactly_neutral() {
        let p = crate::thermal_base_params(0.0);
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let g = universe::tire_thermal::grip_factor(t, &p);
            assert!(
                (g - 1.0).abs() < 1e-5,
                "gain 0 must give grip 1.0 at every temperature, got {g} at {t}"
            );
        }
    }

    /// Every dose keeps the DC gain at 1.0, so the arms differ in WHEN grip is
    /// available and never in how much of it there is on average.
    ///
    /// This is the confound the project already paid for: a curve whose mean is 0.879
    /// makes "thermal on" also mean "12% less grip everywhere", and the A/B then cannot
    /// tell the dynamic from the offset. The deep doses are the ones at risk, because
    /// the trim they need grows past a fixed cap — which is why `thermal_base_params`
    /// derives `max_factor` from the band instead of hardcoding it.
    #[test]
    fn every_thermal_dose_keeps_unit_dc_gain() {
        let band = universe::tire_thermal::reference_band();
        for gain in [0.5f32, 1.0, 1.5, 2.0, 3.0] {
            let p = crate::thermal_base_params(gain);
            let dc = universe::tire_thermal::dc_gain(&band, &p);
            assert!(
                (dc - 1.0).abs() < 1e-3,
                "dose {gain}: DC gain {dc} != 1.0 — the ON arm would be a grip nerf"
            );
            assert!(
                p.max_factor > p.gain_trim,
                "dose {gain}: cap {} would clamp the trim {} and the mean could not \
                 reach 1.0",
                p.max_factor,
                p.gain_trim
            );
        }
    }

    /// A deeper dose must be a WIDER SWING, not a lower average — the property that
    /// makes the dose sweep readable at all.
    #[test]
    fn deeper_thermal_dose_widens_the_swing() {
        let band = universe::tire_thermal::reference_band();
        let mut prev = 0.0f32;
        for gain in [0.5f32, 1.0, 1.5, 2.0] {
            let p = crate::thermal_base_params(gain);
            let lo = band
                .iter()
                .map(|&t| universe::tire_thermal::grip_factor(t, &p))
                .fold(f32::MAX, f32::min);
            let hi = band
                .iter()
                .map(|&t| universe::tire_thermal::grip_factor(t, &p))
                .fold(f32::MIN, f32::max);
            let swing = hi - lo;
            assert!(
                swing > prev,
                "dose {gain} swing {swing} is not wider than the previous {prev}"
            );
            prev = swing;
        }
    }
}

/// The four `BeingState` fields the life loop writes (gputick S3: lets the alive gate be
/// computed speculatively without touching the real state).
#[derive(Clone, Copy)]
pub(crate) struct LifeView {
    life_left: f64,
    fuel: f64,
    wall_ticks: u32,
    ticks_alive: u32,
}

impl LifeView {
    fn of(s: &BeingState) -> Self {
        Self {
            life_left: s.life_left,
            fuel: s.fuel,
            wall_ticks: s.wall_ticks,
            ticks_alive: s.ticks_alive,
        }
    }
    fn store(self, s: &mut BeingState) {
        s.life_left = self.life_left;
        s.fuel = self.fuel;
        s.wall_ticks = self.wall_ticks;
        s.ticks_alive = self.ticks_alive;
    }
}

/// Nonzero and below `f32::MIN_POSITIVE`.
fn is_subnormal(x: f32) -> bool {
    x != 0.0 && x.abs() < f32::MIN_POSITIVE
}

/// gputick S3 (review L2): true when no f32 the host uploads to the GPU action stage is
/// subnormal. Covers the per-being values, the derived speed and rpm excess, the KAN knots
/// and the scalar params; GPU-produced inputs (intents, slow output) are not visible here.
fn action_inputs_are_normal(
    states: &[BeingState],
    kan_knots: &[[f32; KAN_OUT_KNOTS]; 3],
    per_being_heads: &[[[f32; KAN_OUT_KNOTS]; 3]],
    dt: f32,
) -> bool {
    let scalars = [
        dt,
        STEER_ALPHA.load(Ordering::Relaxed),
        SLOW_STEER_AUTH.load(Ordering::Relaxed),
        DANO_ESCALA.load(Ordering::Relaxed),
    ];
    if scalars.iter().any(|&x| is_subnormal(x)) {
        return false;
    }
    let knots_ok = |k: &[[f32; KAN_OUT_KNOTS]; 3]| k.iter().flatten().all(|&x| !is_subnormal(x));
    if !knots_ok(kan_knots) || !per_being_heads.iter().all(knots_ok) {
        return false;
    }
    states.iter().all(|st| {
        let p = &st.phys;
        let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
        let rpm_frac = p.current_rpm / p.max_rpm.max(1.0);
        let excess = if rpm_frac > 0.9 {
            ((rpm_frac - 0.9) / 0.1).min(1.5)
        } else {
            0.0
        };
        [
            st.prev_steer,
            st.dano,
            st.shift_cooldown,
            st.shift_up_prev,
            st.shift_down_prev,
            st.reverse_timer,
            st.post_reverse_lockout,
            st.re_desde_saida,
            speed,
            excess,
            p.current_rpm,
            p.max_rpm,
        ]
        .iter()
        .all(|&x| !is_subnormal(x))
    })
}

/// gputick S4: per-tick state of `main`'s post-tick chain, handed to the GPU.
pub struct ChainRequest {
    pub prog_prev: Vec<f32>,
    pub prog_acum: Vec<f64>,
    pub best: Vec<f64>,
    pub checkpoint: Vec<u32>,
    pub voltas: Vec<u32>,
    pub lap_dist: f32,
    pub portal_mode: bool,
    /// `life_cap() as f64`.
    pub life_cap: f64,
    /// `life_capacity.max(1.0) * HOLE_DAMAGE_FRACTION`, exactly as `apply_hole_contact`.
    pub hole_drain: f64,
    /// `LIFE_EARN as f64`.
    pub ganho: f64,
    /// gputick S5 chain extras: odometer state, centering mode and half track width.
    pub pos_prev: Vec<[f32; 2]>,
    pub dist_acum: Vec<f64>,
    pub centro_simetrico: bool,
    pub half_track: f32,
    /// Identifies the tick the request belongs to (checked by `main`).
    pub tick_token: u64,
}

/// gputick S4: GPU results of the post-tick chain for every being of one tick.
pub struct ChainOut {
    pub body: Vec<universe::gpu::race_action::BodyOut>,
    /// gputick S5: odometer (`dist_acum`, last step), centering, and whether the S5 extras ran.
    pub dist_acum: Vec<f64>,
    pub passo: Vec<f64>,
    pub center_prog: Vec<f64>,
    pub s5: bool,
    pub life: Vec<f64>,
    pub fuel: Vec<f64>,
    pub prog_acum: Vec<f64>,
    pub best: Vec<f64>,
    pub tick_token: u64,
}

impl GpuCtx {
    /// gputick S4: track data the GPU chain needs (call when the world changes).
    pub fn set_chain_track(&mut self, world: &VoxelWorld, portals: &[f32]) {
        let mut t: Vec<f32> = Vec::with_capacity(world.waypoints_world.len() * 3 + portals.len());
        for w in &world.waypoints_world {
            t.push(w.x);
            t.push(w.y);
        }
        t.extend_from_slice(&world.waypoint_arcs);
        t.extend_from_slice(portals);
        assert_eq!(world.waypoint_arcs.len(), world.waypoints_world.len());
        self.chain_track = t;
        self.chain_n_waypoints = world.waypoints_world.len() as u32;
        self.chain_n_portals = portals.len() as u32;
        self.chain_start_progress = world.start_progress;
    }
}

