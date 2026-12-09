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

#[path = "organism_tick.rs"]
mod organism_tick;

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
    pub retina_bg_cache: Option<(Vec<u8>, [wgpu::Buffer; 4], wgpu::BindGroup)>,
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
    /// gpuloop `--kernel-profile`: timer slot of the whole-command-buffer span.
    prof_span: Option<usize>,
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
    /// visao: vision rows + channel publisher (`--forward-fan` / `--manual-reverse`).
    pub vision: Option<universe::gpu::vision::VisionGpu>,
    vision_cmp_staging: Option<wgpu::Buffer>,
    /// visao: host vision rows of this tick (compare ticks and non-GPU-sensor ticks).
    vision_host_rows: Vec<f32>,
    /// visao: vision values compared bit for bit with the host (fan rays only).
    pub vision_fan_compared: u64,
    /// visao: compared fan values the obstacle box set (step B; 0 without obstacles).
    pub vision_box_compared: u64,
    /// visao step B: GPU box contacts checked against the host geometry (shadow).
    pub obstacle_contacts_checked: u64,
    /// visao A2: published wave bytes compared with the host codes (compare ticks).
    pub vision_bytes_compared: u64,
    wave_cmp_staging: Option<wgpu::Buffer>,
    /// visao: manual-reverse gear decisions compared with the host rule.
    pub manual_gear_compared: u64,
    /// carro: spline knots uploaded this tick (shadow recomputation of the command).
    honest_knots: Vec<f32>,
    /// carro: commands / actuator outputs / life-capacity values compared bit for bit.
    pub honest_cmd_compared: u64,
    pub honest_act_compared: u64,
    pub honest_cap_compared: u64,
    /// visao `--vision-dump N`: CSV of the host vision rows (bit-identical to the GPU rows
    /// under the shadow check) of every car every N ticks; host-only, changes nothing.
    pub vision_dump: Option<(std::io::BufWriter<std::fs::File>, usize)>,
    /// visao step B: per-car surprise obstacle box (`--obstacles`).
    pub obstacles: Option<crate::obstacles::Obstacles>,
    /// junto-fix #317 `--idle-timeout`: one stuck clock per car of the current pass.
    pub idle: Vec<crate::idle::IdleClock>,
    pub idle_retired_total: u64,
    /// junto-fix H2: the no-progress clock of every car (`--no-progress-timeout`).
    pub noprog: Vec<crate::idle::IdleClock>,
    pub noprog_retired_total: u64,
    /// junto7 `--abuse-kill-s` / `--overheat-kill-s`: one account per car of the current pass.
    pub abuse: Vec<crate::abuse::AbuseClock>,
    /// junto7 round 2: commanded (throttle, brake) of the last tick (after the head, before the
    /// actuator lag); empty = not recorded this tick (the applied pedals are the command).
    pub abuse_cmd: Vec<[f32; 2]>,
    /// junto9 (review finding 4): life capacity of the abuse ceiling in the current pass;
    /// None = `life_cap()` (training and earned-life passes).
    pub abuse_capacity: Option<f64>,
    /// junto-fix #317 T2: kind and track seed of the current evaluation pass, and the ticks
    /// simulated by every pass (written to gputick.meta.json when T1/T2 are on).
    pub pass_label: (&'static str, u64),
    pub pass_ticks: Vec<serde_json::Value>,
    /// junto-fix G2: dynamic hole layouts (`--holes-per-lap`, `--holes-redraw-every-m`).
    pub dyn_holes: Option<crate::dyn_holes::DynHoles>,
    /// Absolute generation of the pass being run (labels for G2 records).
    pub cur_gen: u64,
    /// visao step B: host flag "the box set the front distance" of this tick (compare).
    obst_host_front: Vec<bool>,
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

    pub fn new(world: &VoxelWorld, capacity: usize) -> Option<Self> {
        let icd_radeon = "/usr/share/vulkan/icd.d/radeon_icd.json";
        if std::path::Path::new(icd_radeon).exists() && std::env::var("VK_ICD_FILENAMES").is_err() {
            unsafe {
                std::env::set_var("VK_ICD_FILENAMES", icd_radeon);
            }
        }

        // gputick S6: in a `--batch` run every scenario shares ONE device and queue.
        let (device, queue, name) = crate::batch::device_or(|| {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let info = adapter.get_info();
        let name = info.name.clone();
        if info.device_type == wgpu::DeviceType::Cpu
            || name.to_lowercase().contains("llvmpipe")
            || name.to_lowercase().contains("lavapipe")
        {
            eprintln!("A real GPU is required; software adapter rejected: {name}");
            return None;
        }
        let mut limits = wgpu::Limits::downlevel_defaults();
        // The brain uses 16 storage buffers (bindings 1..=16), including lifetime state.
        //
        // O teto é de configuração, não de silício — `downlevel_defaults()` pede 4 para
        // caber em GL antigo, e a RX 6750 XT anuncia bem mais. Pedir 12 dá folga para os
        // próximos dois buffers sem voltar aqui a cada binding novo; se algum adaptador
        // não suportar, `request_device` falha na abertura em vez de corromper dado.
        // M4 (buf_gates, binding 13) estourou os 12 — subido para 16 (RX 6750 XT
        // anuncia bem mais; medido: 12 era teto de config, não de silício).
        limits.max_storage_buffers_per_shader_stage = 16;
        let (raw_device, raw_queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("iara-evolve"),
                // TIMESTAMP_QUERY and TIMESTAMP_QUERY_INSIDE_ENCODERS are requested only when
                // the adapter offers them: asking for a feature the adapter lacks makes
                // request_device return None, and losing the whole device to gain a profiler
                // is a bad trade. `src/gpu/timing.rs`'s `GpuTimer::new` gates on the first bit
                // and returns None (silently, no timings) when it was not granted; the second
                // bit is checked separately inside `GpuTimer` (`can_mark_in_encoder`) because
                // `scope` does not need it but `mark_begin`/`mark_end` do — those call
                // `CommandEncoder::write_timestamp` directly, which is a different wgpu
                // feature from the pass-level `ComputePassTimestampWrites` `scope` uses.
                // Confirmed present on this adapter (RADV/RX 6750 XT) 2026-08-26: both bits
                // set in `adapter.features()`. This is the device `gpu_evolve` actually runs
                // the tick on; `src/gpu/mod.rs`'s `RetinaGpu` is a separate device used by the
                // Bevy/`gpu_validate` path only.
                // gputick S4: SHADER_F64 + SHADER_INT64 (life/fuel f64 and the f64 FMA barrier)
                // when the adapter offers them; without them the fused tick is not used.
                required_features: adapter.features()
                    & (wgpu::Features::TIMESTAMP_QUERY
                        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                        | wgpu::Features::SHADER_F64
                        | wgpu::Features::SHADER_INT64),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;
        let device = Arc::new(raw_device);
        let queue = Arc::new(raw_queue);
        Some((device, queue, name))
        })?;
        let f64_ok = device
            .features()
            .contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64);
        if !f64_ok {
            eprintln!("[gputick] SHADER_F64/SHADER_INT64 not granted: every tick uses the two-submission path");
        }
        // 16 label slots: `tick()` uses at most 7 this session (retina, perception,
        // retina_digest, fly, brain, slow.gather, slow) plus headroom for the next kernel
        // someone adds without having to revisit this constant.
        let timer = GpuTimer::new(&device, 16);
        let cap = capacity.max(1);

        // COPY_DST: permite `reload_world()` trocar de pista via `write_buffer` sem
        // recriar buffer/bind-group/pipeline (P1, rotação de pistas — ver o mesmo
        // raciocínio em `gpu::perception::PerceptionGpu::reload_world`).
        let grid_u32: Vec<u32> = world.grid.iter().map(|v| *v as u32).collect();
        let buf_grid = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("evolve-grid"),
            contents: bytemuck::cast_slice(&grid_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });

        let buf_poses_retina = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("evolve-poses-retina"),
            size: (cap * std::mem::size_of::<PoseRaw>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_retina_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("evolve-retina-out"),
            size: (cap * RETINA_TOTAL * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader_retina = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("evolve-retina"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(universe::gpu::RETINA_SHADER_OBST)),
        });
        let layout_retina = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("evolve-retina-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true), // visao step B: obstacle boxes
            ],
        });
        let pl_retina = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout_retina],
            push_constant_ranges: &[],
        });
        let pipeline_retina = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("evolve-retina-pipeline"),
            layout: Some(&pl_retina),
            module: &shader_retina,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let percept = PerceptionGpu::new(&device, &queue, world, cap)?;

        let brain = BrainGpu::new(Arc::clone(&device), Arc::clone(&queue), name.clone(), cap);
        let mut slow = SlowBrainGpu::new_shared(Arc::clone(&device), Arc::clone(&queue), cap);
        slow.set_canonical_kinematics(slow_canonical_kinematics());

        let grid_u8: Vec<u8> = world.grid.iter().map(|v| *v as u8).collect();
        let phys_gpu = PhysicsGpu::new_shared(
            Arc::clone(&device),
            Arc::clone(&queue),
            name.clone(),
            &grid_u8,
            &world.height_map,
            world.size,
            world.cell_size,
            cap,
        )?;

        let retina_digest = RetinaDigestGpu::new(&device, &queue, cap);

        // κ(x,z) da pista inicial — mesma fonte que `reload_world` usa depois.
        let track_curvatura = {
            let wps: Vec<(f32, f32)> = world.waypoints_world.iter().map(|p| (p.x, p.y)).collect();
            CurvaturaPista::medir(&wps)
        };

        eprintln!("[gpu_evolve] Adapter: {} · cap={}", name, cap);

        Some(Self {
            organism: None,
            taxi: None,
            taxi_witness: None,
            school: None,
            organism_action: None,
            organism_sensors: None,
            organism_telemetry: None,
            organism_resident_ready: false,
            force_organism_sample: false,
            organism_feedback: None,
            feedback_mode: 0,
            ghost_bench: false,
            frozen_life: false,
            bench_parked: Vec::new(),
            bench_straight: Vec::new(),
            bench_measures: None,
            bench_initial_bodies: Vec::new(),
            organism_orientation: None,
            organism_samples: Vec::new(),
            traffic: None,
            traffic_samples: Vec::new(),
            visual_telemetry: visual_telemetry::VisualTelemetry::from_env(&device, cap),
            driving_diagnostics: None,
            lifetime_reward_sum: vec![0.0; capacity],
            per_being_heads: Vec::new(),
            lifetime_reward_ticks: 0,
            collect_contact_metrics: false,
            erase_fast_memory: false,
            device,
            queue,
            pipeline_retina,
            layout_retina,
            buf_grid,
            buf_poses_retina,
            buf_retina_out,
            grid_size: world.size as u32,
            cell_size: world.cell_size,
            percept,
            brain,
            slow,
            obs_writer: None,
            wave_writer: None,
            spiking_trace_writer: None,
            spiking_trace_every: 64,
            spiking_trace_being: 0,
            fiacao_custo: Vec::new(),
            piloto_formula: None,
            piloto_forja: None,
            gates_w: Vec::new(),
            ultimo_gate: [1.0; 4],
            slow_samples: Vec::new(),
            last_intents: Vec::new(),
            retina_bg_cache: None,
            race: None,
            race_body: None,
            race_sense: None,
            cmp_staging: None,
            sense_cmp: Default::default(),
            sense_first_seen: Default::default(),
            sense_skipped: 0,
            cmp_tick: false,
            f64_ok,
            chain_request: None,
            prof_span: None,
            chain_active: None,
            chain_out: None,
            chain_track: Vec::new(),
            chain_n_waypoints: 0,
            chain_n_portals: 0,
            chain_start_progress: 0.0,
            path_fused: 0,
            path_chain: 0,
            path_old: 0,
            path_denormal: 0,
            path_sense_cmp: 0,
            path_sensors: 0,
            batch_arrived: false,
            shadow_tick: 0,
            vision: None,
            vision_cmp_staging: None,
            vision_host_rows: Vec::new(),
            vision_fan_compared: 0,
            vision_box_compared: 0,
            obstacle_contacts_checked: 0,
            vision_bytes_compared: 0,
            wave_cmp_staging: None,
            manual_gear_compared: 0,
            honest_knots: Vec::new(),
            honest_cmd_compared: 0,
            honest_act_compared: 0,
            honest_cap_compared: 0,
            vision_dump: None,
            obstacles: None,
            idle: Vec::new(),
            idle_retired_total: 0,
            noprog: Vec::new(),
            noprog_retired_total: 0,
            abuse: Vec::new(),
            abuse_cmd: Vec::new(),
            abuse_capacity: None,
            pass_label: ("train", 0),
            pass_ticks: Vec::new(),
            dyn_holes: None,
            cur_gen: 0,
            obst_host_front: Vec::new(),
            brain_skip: 1,
            brain_control_direct: false,
            modular: None,
            mod_intent_dump: None,
            brain_tick: 0,
            replay_raw_motor: Vec::new(),
            replay_capture: false,
            racing_line: world.racing_line.clone(),
            sensor_curve_ranges: vec![
                [
                    universe::gpu::evolution::SENSOR_DEFAULTS[3],
                    universe::gpu::evolution::SENSOR_DEFAULTS[4],
                    universe::gpu::evolution::SENSOR_DEFAULTS[5],
                ];
                cap
            ],
            grid_cpu: grid_u32,
            grid_size_cpu: world.size as u32,
            cell_size_cpu: world.cell_size,
            phys_gpu,
            retina_digest,
            capacity: cap,
            timer,
            l1_samples: Vec::new(),
            l2_samples: Vec::new(),
            policy_samples: Vec::new(),
            nan_seres: std::collections::HashSet::new(),
            regiao_l1: Vec::new(),
            regiao_l2: Vec::new(),
            track_curvatura,
            stations: Vec::new(),
            station_cfg: universe::resources::StationConfig::default(),
            predator: None,
            predator_params: universe::predator::PredatorParams::default(),
            predator_grace_ticks: 0,
            thermal: Vec::new(),
            sensor_cost: Vec::new(),
            tel_dry_beings: 0,
            tel_predator_ticks: 0,
            tel_predator_life: 0.0,
            tel_station_fuel: 0.0,
            tel_tire_temp_sum: 0.0,
            tel_tire_temp_sq: 0.0,
            tel_tire_temp_n: 0,
            lap_grass: Vec::new(),
            lap_damage: Vec::new(),
            lap_dry: Vec::new(),
            // C1: inert until `main()` sizes them, which it only does with
            // `--hippocampus-sector`. `hippocampus_bias` returns [0, 0, 0] on an empty bank.
            hip_mem: Vec::new(),
            hip_genes: Vec::new(),
            hip_writer: None,
            // FLY MAP: `main()` fills this only when `--fly-map` was passed.
            fly: None,
            fly_reflex_adapt: Vec::new(),
            fly_spiking: None,
        })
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
    fn hippocampus_bias(&self, i: usize) -> [f32; universe::gpu::hippocampus::HIP_OUTPUTS] {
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

    /// gputick S3: records the action stage and the physics into the tick encoder,
    /// submits ONCE, maps ONE buffer and applies the results on the host in the same
    /// order as the two-submission path (reverse → life loop → command side effects →
    /// prev_steer/stagnation → physics commit → yaw).
    #[allow(clippy::too_many_arguments)]
    fn finish_fused_tick(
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
        cmp_host: (Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>),
    ) -> bool {
        use universe::gpu::physics::PhysicsOutputGpu;
        use universe::gpu::race_action::{RACE_OUT_ALIVE, RaceBindings, RaceOut};
        use universe::gpu::retina_digest::EXTRA_OUT_STRIDE;
        let legacy_slow = self.modular.is_none();

        // ── gputick S4: life loop (f64) on the GPU, before the action stage ──
        let t_life = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "race.life"))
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
                &mut enc,
                n,
                self.race.as_ref().unwrap(),
                &bb,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_life);
        }
        // ── action stage (after brain/slow/digest, before physics kernel A) ──
        let t_act = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "race.action"))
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
                .encode_action(&mut enc, n, &bindings);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_act);
        }
        // ── physics A/B/C in the same encoder ──
        let t_phys = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "physics"))
        } else {
            None
        };
        if self
            .phys_gpu
            .encode_step(&mut enc, self.phys_gpu.input_buffer(), n)
            .is_err()
        {
            return false;
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_phys);
        }
        // ── gputick S4: impact damage + post-tick chain, after physics kernel C ──
        let t_post = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "race.post"))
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
                &mut enc,
                n,
                self.race.as_ref().unwrap(),
                &bb,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_post);
        }
        if let Some(t) = self.timer.as_mut() {
            let s = self.prof_span.take();
            t.mark_end(&mut enc, s);
        }
        if prints_this_tick {
            if let Some(t) = self.timer.as_mut() {
                t.resolve(&mut enc);
            }
        }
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
        // visao: GPU vision rows of a compare tick (checked against the host rows below).
        let vision_cmp = s5 && self.cmp_tick && vision_flags() != 0 && self.vision.is_some();
        let cmp_v = (n * universe::gpu::vision::VISION_STRIDE * 4) as u64;
        if vision_cmp {
            if self.vision_cmp_staging.is_none() {
                self.vision_cmp_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vision-compare-staging"),
                    size: (self.capacity * universe::gpu::vision::VISION_STRIDE * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            enc.copy_buffer_to_buffer(
                &self.vision.as_ref().unwrap().buf_vision,
                0,
                self.vision_cmp_staging.as_ref().unwrap(),
                0,
                cmp_v,
            );
            // A2: the published wave (what the brain reads), for the byte compare.
            let ww = universe::gpu::perception::WAVE_U32S * 4;
            if self.wave_cmp_staging.is_none() {
                self.wave_cmp_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vision-wave-compare-staging"),
                    size: (self.capacity * ww) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            enc.copy_buffer_to_buffer(
                self.percept.buf_output(),
                0,
                self.wave_cmp_staging.as_ref().unwrap(),
                0,
                (n * ww) as u64,
            );
        }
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
        let mut vision_words: Vec<u32> = Vec::new();
        let mut wave_cmp: Vec<u8> = Vec::new();
        let words: Vec<u32> = {
            let rb = &self.race.as_ref().unwrap().buf_readback;
            let ticket = universe::gpu::readback::ReadbackTicket::request(rb, total);
            let cticket = cmp_ticket.then(|| {
                universe::gpu::readback::ReadbackTicket::request(
                    self.cmp_staging.as_ref().unwrap(),
                    cmp_t + cmp_r + cmp_p,
                )
            });
            let vticket = vision_cmp.then(|| {
                universe::gpu::readback::ReadbackTicket::request(
                    self.vision_cmp_staging.as_ref().unwrap(),
                    cmp_v,
                )
            });
            let wave_bytes = (n * universe::gpu::perception::WAVE_U32S * 4) as u64;
            let wticket = vision_cmp.then(|| {
                universe::gpu::readback::ReadbackTicket::request(
                    self.wave_cmp_staging.as_ref().unwrap(),
                    wave_bytes,
                )
            });
            let t_poll = prints_this_tick.then(std::time::Instant::now);
            self.device.poll(wgpu::Maintain::Wait);
            if let Some(t) = t_poll {
                cpu_phases.push(("cpu.poll", t.elapsed().as_secs_f32() * 1000.0));
            }
            if !ticket.is_ready() {
                eprintln!("[race-fused] readback mapping failed; invalidating the run");
                return false;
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
            if let Some(vt) = vticket {
                if vt.is_ready() {
                    let st = self.vision_cmp_staging.as_ref().unwrap();
                    let d = st.slice(0..cmp_v).get_mapped_range();
                    vision_words = bytemuck::pod_collect_to_vec(&d[..]);
                    drop(d);
                    st.unmap();
                }
            }
            if let Some(wt) = wticket {
                if wt.is_ready() {
                    let st = self.wave_cmp_staging.as_ref().unwrap();
                    let d = st.slice(0..wave_bytes).get_mapped_range();
                    wave_cmp = d.to_vec();
                    drop(d);
                    st.unmap();
                }
            }
            v
        };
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
                    // gpuloop: `span.*` labels enclose other labels (whole command buffer); not summed.
                    let soma: f32 = rows.iter().filter(|(l, _)| !l.starts_with("span")).map(|(_, ms)| ms).sum();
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
        if crate::abuse::on() {
            // junto7 round 2: the command of this tick, for the abuse rule of the next one.
            self.abuse_cmd = race[..n].iter().map(|r| [r.cmd_thr, r.cmd_brake]).collect();
        }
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
                if let Some(o) = self.obstacles.as_mut() {
                    if let Some(f) = o.feedback.get_mut(i) {
                        f.box_front = sense[i].on_grass & 4 != 0;
                    }
                }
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
                        // carro #313: positive controls of the damage (slot 26, ch70) and strain
                        // (slot 30, ch74) senses.
                        if (slot == 26 && shadow_inject_hits(self.shadow_tick, i, "damage_sense"))
                            || (slot == 30 && shadow_inject_hits(self.shadow_tick, i, "strain_sense"))
                        {
                            g = f32::from_bits(g.to_bits() ^ 1);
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
            // visao step B: "the box set the front distance" flag, GPU vs host.
            if self.cmp_tick && cmp_ok && self.obstacles.is_some() && self.obst_host_front.len() == n {
                for i in 0..n {
                    let mut g = sense[i].on_grass & 4 != 0;
                    if shadow_inject_hits(self.shadow_tick, i, "obstacle") {
                        g = !g; // positive control (test only)
                    }
                    let h = self.obst_host_front[i];
                    self.sense_compare_add_at("obstacle.front_flag", g as u32 as f32, h as u32 as f32, i, 2);
                    if g && h {
                        self.vision_box_compared += 1;
                    }
                }
            }
            // visao: vision rows (fan, rear, side, v_long, reverse flag) bit for bit.
            if vision_cmp {
                use universe::gpu::vision::{DIR_SLOT, VISION_STRIDE};
                let vs = VISION_STRIDE;
                let host = std::mem::take(&mut self.vision_host_rows);
                if vision_words.len() != n * vs || host.len() != n * vs {
                    self.sense_skipped += 1;
                    if shadow_host_check() {
                        eprintln!("[shadow] vision comparison skipped at tick {} (readback missing or shape mismatch)", self.shadow_tick);
                        crate::batch::exit(1);
                    }
                } else {
                    use universe::gpu::vision as uv;
                    let vfl = vision_flags();
                    let rays = vfl & uv::FLAGS_RAYS != 0;
                    for i in 0..n {
                        for k in 0..=uv::LAST_SLOT {
                            // junto-fix: each slot only where its flag makes the GPU write it.
                            let written = match k {
                                0..=DIR_SLOT => rays,
                                uv::WHEEL_SLIP_SLOT => vfl & uv::FLAG_WHEEL_SLIP != 0,
                                uv::STEER_LIMIT_SLOT => vfl & uv::FLAG_STEER_LIMIT != 0,
                                uv::IDLE_SLOT => vfl & uv::FLAG_IDLE != 0,
                                uv::NOPROG_SLOT => vfl & uv::FLAG_NOPROG != 0,
                                _ => false,
                            };
                            if !written {
                                continue;
                            }
                            let fam = match k {
                                0..=15 => "vision.fan",
                                16..=18 => "vision.rear",
                                19..=20 => "vision.side",
                                21 => "vision.fan_centre",
                                22 => "vision.v_long",
                                uv::WHEEL_SLIP_SLOT => "vision.wheel_slip",
                                uv::STEER_LIMIT_SLOT => "vision.steer_limit",
                                uv::IDLE_SLOT => "vision.idle",
                                uv::NOPROG_SLOT => "vision.no_progress",
                                _ => "vision.direction",
                            };
                            let mut g = f32::from_bits(vision_words[i * vs + k]);
                            if (k == 0 && shadow_inject_hits(self.shadow_tick, i, "fan"))
                                || (k == uv::WHEEL_SLIP_SLOT && shadow_inject_hits(self.shadow_tick, i, "wheel_slip"))
                                || (k == uv::STEER_LIMIT_SLOT && shadow_inject_hits(self.shadow_tick, i, "steer_limit"))
                                || (k == uv::IDLE_SLOT && shadow_inject_hits(self.shadow_tick, i, "idle"))
                                || (k == uv::NOPROG_SLOT && shadow_inject_hits(self.shadow_tick, i, "no_progress"))
                            {
                                g = f32::from_bits(g.to_bits() ^ 1); // positive control (test only)
                            }
                            self.sense_compare_add_at(fam, g, host[i * vs + k], i, k);
                            if k < 16 || k == 21 {
                                self.vision_fan_compared += 1;
                            }
                        }
                    }
                    // A2: the published bytes (the brain's input) against the host codes of
                    // the host rows (exact threshold tables).
                    let wb = universe::gpu::perception::WAVE_U32S * 4;
                    if wave_cmp.len() != n * wb {
                        self.sense_skipped += 1;
                        if shadow_host_check() {
                            eprintln!("[shadow] wave byte comparison skipped at tick {}", self.shadow_tick);
                            crate::batch::exit(1);
                        }
                    } else {
                        let vf = vision_flags();
                        for i in 0..n {
                            for (ch, code) in universe::gpu::vision::owned_codes(vf, &host[i * vs..(i + 1) * vs]) {
                                let mut g = wave_cmp[i * wb + ch] as i8 as i32;
                                if ch == 89 && shadow_inject_hits(self.shadow_tick, i, "wave") {
                                    g ^= 1; // positive control (test only)
                                }
                                self.sense_compare_add_at("vision.wave_code", g as f32, code as f32, i, ch);
                                self.vision_bytes_compared += 1;
                            }
                        }
                    }
                }
            }
        }

        // 1. Reverse state machine results (ran before the life loop on the host path).
        let manual = manual_reverse();
        for i in 0..n {
            let r = &race[i];
            // visao A2: `--manual-reverse` direction state against the host rule (the input
            // gear/shift state are the ones uploaded this tick; the command is the GPU
            // brain's raw output). The gearbox never moves gears 0/1 in this mode, so the
            // comparison is exact on (gear 0?, gear 1?, timer bits, target).
            if manual && shadow_host_check() {
                let alive = r.flags & RACE_OUT_ALIVE != 0;
                let ps = &phys_states[i];
                let speed = (ps.vel[0].powi(2) + ps.vel[2].powi(2)).sqrt();
                let (st0, tg0) = (states[i].shift_timer_s, states[i].shift_target_rev);
                let (g, t, tg) = if alive && crate::drive::reverse_by_throttle() {
                    // junto-fix R1: raw_rev_bits carries the signed throttle (checked against the
                    // host mapping in `honest_shadow`, family rbt_signed).
                    crate::drive::rbt_step(ps.current_gear, st0, tg0, speed, f32::from_bits(r.raw_rev_bits), crate::drive::deadzone(), reverse_shift_time(), dt)
                } else if alive {
                    manual_reverse_step(
                        ps.current_gear,
                        st0,
                        tg0,
                        speed,
                        f32::from_bits(r.raw_rev_bits),
                        reverse_shift_time(),
                        dt,
                    )
                } else {
                    (ps.current_gear, st0, tg0)
                };
                let class = |g: u32| u64::from(g.min(2));
                let pack = |c: u64, t: f32, tg: u32| (c << 40) | (u64::from(tg) << 32) | u64::from(t.to_bits());
                shadow_eq(
                    self.shadow_tick,
                    i,
                    "manual_gear",
                    pack(class(r.gear), r.rev_lockout, r.rev_failures),
                    pack(class(g), t, tg),
                );
                self.manual_gear_compared += 1;
                // junto-fix R2: the forward gear the road box chose, against the host rule.
                if crate::drive::gearbox_road() && alive {
                    let mut ge = g;
                    if g == 2 && ps.current_gear <= 1 {
                        ge = crate::drive::engage_gear(crate::drive::engage_speed(ps.vel, ps.fwd, speed), CAMBIO_TETO.load(Ordering::Relaxed)); // F3 + K4
                    }
                    if CAMBIO_MODO.load(Ordering::Relaxed) > 0 && ge >= 2 {
                        let cd = (states[i].shift_cooldown - dt).max(0.0);
                        if cd <= 0.0 {
                            let teto = CAMBIO_TETO.load(Ordering::Relaxed);
                            let req = crate::drive::road_request(ge, speed, teto);
                            if req != 0 {
                                ge = (ge as i32 + req).clamp(2, teto as i32) as u32;
                            }
                        }
                    }
                    // `shadow_eq` itself flips the GPU bit under `--shadow-inject road_gear`.
                    shadow_eq(self.shadow_tick, i, "road_gear", u64::from(r.gear), u64::from(ge));
                }
            }
            states[i].reverse_timer = r.rev_remaining;
            if manual {
                // visao A2: the shift state rides in these two fields in this mode.
                states[i].shift_timer_s = r.rev_lockout;
                states[i].shift_target_rev = r.rev_failures;
                states[i].post_reverse_lockout = 0.0;
                states[i].re_falhas = 0;
            } else {
                states[i].post_reverse_lockout = r.rev_lockout;
                states[i].re_falhas = r.rev_failures.min(u8::MAX as u32) as u8;
            }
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
                let d4 = alive
                    && DANO_ESCALA.load(Ordering::Relaxed) > 0.0
                    && v.life_left > 0.0
                    && !crate::honest_car::no_control_damage();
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
        // carro: the command (head, modulation, branches, D4) and the actuator stage
        // (single pedal, rate limits) recomputed on the host from the same raw outputs,
        // slow outputs, knots and previous actuator positions; bit for bit.
        if crate::honest_car::actuators_on() && shadow_host_check() {
            self.honest_shadow(race, &phys_states, states, &body_out, slow_raw, n, dt);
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
        // visao step B: last tick's command and box contact for the obstacle metrics.
        if let Some(o) = self.obstacles.as_mut() {
            for i in 0..n.min(o.feedback.len()) {
                o.feedback[i].cmd = [race[i].throttle, race[i].steer, race[i].brake];
                o.feedback[i].box_contact = (outs[i]._pad_pos.max(0.0) as u32) & 16 != 0;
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
                let mut cap = states[i].life_cap_loss;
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
                    crate::honest_car::impact_life(e, &mut life, &mut cap);
                }
                crate::honest_car::apply_strain(&mut dano, &mut lapd, &mut life, outs[i].drive_torque_out, race[i].brake, states[i].phys.brake_torque_max, dt);
                if crate::honest_car::no_life_regen() || crate::honest_car::impact_life_per_j() > 0.0 {
                    shadow_eq(t, i, "cap_loss", f64s[fb + f64slot::CAP_LOSS_AFTER_IMPACT].to_bits(), cap.to_bits());
                    self.honest_cap_compared += 1;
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
            states[i].life_cap_loss = f64s[fb + f64slot::CAP_LOSS_AFTER_IMPACT];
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
                cap_loss: pick(f64slot::CAP_LOSS),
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

    /// carro: host reference of `race_action.wgsl` for one tick (fused path, shadow check).
    #[allow(clippy::too_many_arguments)]
    fn honest_shadow(
        &mut self,
        race: &[universe::gpu::race_action::RaceOut],
        phys_states: &[PhysicsStateGpu],
        states: &[BeingState],
        body_out: &[universe::gpu::race_action::BodyOut],
        slow_raw: &[f32],
        n: usize,
        dt: f32,
    ) {
        use universe::gpu::race_action::{RACE_OUT_ALIVE, RACE_OUT_DAMAGE};
        let step = crate::honest_car::steps(dt);
        let single = crate::honest_car::single_pedal();
        let slow_on = self.modular.is_none() && !slow_ablated();
        let t = self.shadow_tick;
        for i in 0..n {
            let r = &race[i];
            let ps = &phys_states[i];
            let alive = r.flags & RACE_OUT_ALIVE != 0;
            let speed = (ps.vel[0].powi(2) + ps.vel[2].powi(2)).sqrt();
            let (mut thr, mut steer, mut brk) = (0.0f32, 0.0f32, 1.0f32);
            if alive {
                let mut kn = [[0.0f32; KAN_OUT_KNOTS]; 3];
                if !motor_head_linear() {
                    let base = i * universe::gpu::race_action::KNOTS_PER_BEING;
                    for (o, row) in kn.iter_mut().enumerate() {
                        row.copy_from_slice(&self.honest_knots[base + o * KAN_OUT_KNOTS..base + (o + 1) * KAN_OUT_KNOTS]);
                    }
                }
                let head = if motor_head_linear() { MotorHead::Linear } else { MotorHead::Spline(&kn) };
                let slow = if slow_on { [slow_raw[i * 3], slow_raw[i * 3 + 1], slow_raw[i * 3 + 2]] } else { [0.0; 3] };
                let mapped = map_native_action(NativeActionInput {
                    raw_intent: [r.raw0, r.raw1, r.raw2],
                    slow_output: slow,
                    hip_bias: [0.0; 3],
                    previous_steer: states[i].prev_steer,
                    speed_mps: speed,
                    steering_alpha: STEER_ALPHA.load(Ordering::Relaxed),
                    slow_steering_authority: SLOW_STEER_AUTH.load(Ordering::Relaxed),
                    head,
                    throttle_arbitration: if throttle_arbitration_signed() {
                        ThrottleArbitration::Signed
                    } else {
                        ThrottleArbitration::Legacy
                    },
                });
                // C3 (#312): the brake is the negative half of the signed pedal (row 0),
                // at every speed; row 2 is not read.
                let m_brake = if single {
                    crate::honest_car::signed_pedal(mapped.after_head[0]).1
                } else if crate::honest_car::brake_to_zero() {
                    // #313: no low-speed gate; a nonpositive brake is still "foot off".
                    let bb = mapped.after_modulation[2];
                    if bb <= 0.0 { 0.0 } else { bb }
                } else {
                    mapped.command.brake
                };
                (thr, steer, brk) = (mapped.command.throttle, mapped.command.steer, m_brake);
                // junto-fix R1: the signed throttle the GPU used (raw_rev_bits) is the host
                // mapping's, and in reverse the drive is its negative half.
                if crate::drive::reverse_by_throttle() {
                    let sp = mapped.after_head[0] + mapped.slow_output[0] * 0.5 + mapped.hip_bias[0];
                    let mut gb = r.raw_rev_bits;
                    if shadow_inject_hits(t, i, "rbt") {
                        gb ^= 1; // positive control (test only)
                    }
                    shadow_eq(t, i, "rbt_signed", u64::from(gb), u64::from(sp.to_bits()));
                    if r.gear == 0 {
                        let cap = 1.0 - mapped.slow_output[1].max(0.0) * 0.8;
                        thr = crate::drive::throttle(sp, 0, cap);
                    }
                }
                if !manual_reverse() {
                    if r.rev_remaining > 0.0 {
                        thr = universe::config::iara::reverse_maneuver::PEDAL;
                        steer = if r.rev_failures == 0 { 0.0 } else if r.rev_failures % 2 == 1 { -0.6 } else { 0.6 };
                        brk = 0.0;
                    } else if r.rev_lockout > 0.0 {
                        thr = thr.min(0.8);
                    }
                }
                // D4 ran iff its gate bit is set (the gate itself is the `damage_gate` check).
                if r.flags & RACE_OUT_DAMAGE != 0 {
                    let d = body_out[i].dano_d4;
                    thr *= 1.0 - 0.5 * d;
                    steer *= 1.0 - 0.3 * d;
                }
            } else {
                steer = 0.0;
                thr = 0.0;
            }
            shadow_eq(t, i, "command", u64::from(r.cmd_thr.to_bits()), u64::from(thr.to_bits()));
            shadow_eq(t, i, "command", u64::from(r.cmd_steer.to_bits()), u64::from(steer.to_bits()));
            shadow_eq(t, i, "command", u64::from(r.cmd_brake.to_bits()), u64::from(brk.to_bits()));
            self.honest_cmd_compared += 1;
            let (tt, tb) = if single { crate::honest_car::single_pedal_targets(thr, brk) } else { (thr, brk) };
            let out = crate::honest_car::actuate([ps.throttle, ps.steer, ps.brake_cmd], [tt, steer, tb], step, single);
            if [r.throttle, r.steer, r.brake].iter().zip(out.iter()).any(|(g, h)| g.to_bits() != h.to_bits()) {
                eprintln!(
                    "[shadow] actuator detail tick {t} car {i}: prev {:?} cmd {:?} target {:?} step {:?} gpu {:?} host {:?}",
                    [ps.throttle, ps.steer, ps.brake_cmd], [thr, steer, brk], [tt, steer, tb], step,
                    [r.throttle, r.steer, r.brake], out
                );
            }
            shadow_eq(t, i, "actuator", u64::from(r.throttle.to_bits()), u64::from(out[0].to_bits()));
            shadow_eq(t, i, "actuator", u64::from(r.steer.to_bits()), u64::from(out[1].to_bits()));
            shadow_eq(t, i, "actuator", u64::from(r.brake.to_bits()), u64::from(out[2].to_bits()));
            // ch120 (memory0) = applied throttle under the actuator stage.
            shadow_eq(t, i, "pedal_sense", u64::from(r.mem0.to_bits()), u64::from(out[0].clamp(0.0, 1.0).to_bits()));
            self.honest_act_compared += 1;
        }
    }

    /// Post-physics host step (moved verbatim out of `tick`, gputick S3): contact metrics
    /// and impact damage, commit of the physics state, yaw rotation.
    fn apply_physics_results(
        &mut self,
        states: &mut [BeingState],
        phys_states: &[PhysicsStateGpu],
        n: usize,
        dt: f32,
    ) {
        self.apply_physics_results_inner(states, phys_states, n, dt, true, true);
    }

    /// `host_impact = false`: the impact damage already ran on the GPU (gputick S4).
    fn apply_physics_results_inner(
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
                let st = &mut states[i];
                crate::honest_car::impact_life(contact.energy_loss_j, &mut st.life_left, &mut st.life_cap_loss);
            }
            if host_impact && self.organism.is_none() {
                let p = phys_states[i];
                let mut lap = self.lap_damage[i];
                let st = &mut states[i];
                crate::honest_car::apply_strain(&mut st.dano, &mut lap, &mut st.life_left, p.drive_torque_out, p.brake_cmd, p.brake_torque_max, dt);
                self.lap_damage[i] = lap;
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
    fn fused_tick_eligible(&self) -> bool {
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
    fn s5_sensors_eligible(&self) -> bool {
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
    fn life_tick(
        &self,
        i: usize,
        wall_near: bool,
        stagnation_ticks: u32,
        phys: &PhysicsStateGpu,
        v: &mut LifeView,
    ) -> bool {
        let mut dry = false;
        // carro `--damage-kills`: a body with damage >= 1 is dead (race_body.wgsl race_life).
        if crate::honest_car::damage_kills() && v.dano >= 1.0 {
            v.life_left = 0.0;
        }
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
            v.fuel -= crate::honest_car::fuel_use((0.002 + thr * thr * 0.004 * engine_cost) / 64.0);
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
        // #313 `--brake-torque`: the brakes of every car (a physical body constant, applied
        // before any path reads the state; host and GPU see the same value).
        let bt = crate::honest_car::BRAKE_TORQUE.load(Ordering::Relaxed);
        if bt > 0.0 && self.organism.is_none() {
            for st in states.iter_mut() {
                st.phys.brake_torque_max = bt;
            }
        }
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

    fn tick_body(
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

        // junto-fix #317 `--idle-timeout`: the stuck clock (idle.rs), before anything reads
        // this tick's life: a retired car enters the tick with life 0 on every path.
        if crate::idle::idle_on() {
            if tick_idx == 0 || self.idle.len() != n {
                self.idle = vec![crate::idle::IdleClock::default(); n];
            }
            let total = f64::from(self.racing_line.total_len.max(1e-3));
            let (min_m, window) = (crate::idle::min_progress_m(), crate::idle::window_ticks());
            for i in 0..n {
                if self.idle[i].retired {
                    states[i].life_left = 0.0; // retired for the rest of the pass
                    continue;
                }
                if !(states[i].life_left > 0.0) {
                    continue;
                }
                let p = &states[i].phys;
                let retired = if crate::idle::mode_progress() {
                    let Some(s) = crate::idle::arc_of(&self.racing_line, p.pos[0], p.pos[2]) else { continue };
                    self.idle[i].step(s, total, min_m, window)
                } else {
                    // junto-fix F1/K1: doing nothing = net displacement < 0.5 m over the last 2 s.
                    self.idle[i].step_still(p.pos[0], p.pos[2], window)
                };
                if retired {
                    states[i].life_left = 0.0;
                    self.idle_retired_total += 1;
                }
            }
        }
        // junto-fix H2 `--no-progress-timeout`: no new best progress for S seconds, moving or not.
        if crate::idle::noprog_on() {
            if tick_idx == 0 || self.noprog.len() != n {
                self.noprog = vec![crate::idle::IdleClock::default(); n];
            }
            let total = f64::from(self.racing_line.total_len.max(1e-3));
            let (min_m, window) = (crate::idle::min_progress_m(), crate::idle::noprog_window_ticks());
            for i in 0..n {
                if self.noprog[i].retired {
                    states[i].life_left = 0.0;
                    continue;
                }
                if !(states[i].life_left > 0.0) {
                    continue;
                }
                let p = &states[i].phys;
                let Some(s) = crate::idle::arc_of(&self.racing_line, p.pos[0], p.pos[2]) else { continue };
                if self.noprog[i].step(s, total, min_m, window) {
                    states[i].life_left = 0.0;
                    self.noprog_retired_total += 1;
                }
            }
        }
        // junto7 `--abuse-kill-s` / `--overheat-kill-s` (abuse.rs): life cost of the state the
        // previous tick left (applied pedals, engine temperature), before any path reads life.
        if crate::abuse::on() {
            if tick_idx == 0 || self.abuse.len() != n {
                self.abuse = vec![crate::abuse::AbuseClock::default(); n];
            }
            let cap = self.abuse_capacity.unwrap_or_else(|| life_cap().max(1) as f64);
            let (sa, so) = (
                crate::abuse::ABUSE_KILL_S.load(Ordering::Relaxed),
                crate::abuse::OVERHEAT_KILL_S.load(Ordering::Relaxed),
            );
            let use_cmd = self.abuse_cmd.len() == n && crate::honest_car::actuators_on();
            for i in 0..n {
                let p = &states[i].phys;
                let app = [p.throttle, p.brake_cmd];
                // without actuators the command reaches the physics unchanged
                let cmd = if use_cmd { self.abuse_cmd[i] } else { app };
                self.abuse[i].step(cmd, app, p.engine_temp, cap, sa, so, &mut states[i].life_left, tick_idx);
            }
        }
        self.abuse_cmd.clear();
        // gputick S3: one submission + one readback when nothing on the host needs the
        // command between the brain and the physics (see `fused_tick_eligible`).
        // Subnormal guard (review L2): the GPU may flush f32 subnormals to zero while the
        // host keeps them. A tick whose host-side action inputs contain one runs on the
        // two-submission path, which is the host arithmetic itself, so the guard can only
        // select the reference path and never changes a result.
        let base_ok = self.fused_tick_eligible() && self.f64_ok;
        let normal = !base_ok || action_inputs_are_normal(&states[..n], kan_knots, &self.per_being_heads, dt);
        let fused = base_ok && normal;
        // gputick S4b: path counters (warm-up tick 0 included).
        if fused {
            self.path_fused += 1;
        } else {
            self.path_old += 1;
            if base_ok && !normal {
                self.path_denormal += 1;
            }
        }
        self.shadow_tick = tick_idx;
        // gputick S5: host sensors, yaw, odometer, joy and centering on the GPU, unless
        // `--host-sensors` or a host-only sensor feature is on. `n_prep` is the number of
        // beings the host prep loops still run for (all of them when comparing).
        let s5 = fused && !host_sensors() && self.s5_sensors_eligible();
        // gputick S5d (review M3): full sensor comparison this tick? Always with
        // `--sense-compare`; every `--shadow-sense-every` ticks (and at an inject tick) with
        // `--shadow-host-check`.
        self.cmp_tick = sense_compare()
            || (shadow_host_check()
                && (tick_idx % shadow_sense_every() == 0 || shadow_inject_tick() == Some(tick_idx)));
        let n_prep = if !s5 || self.cmp_tick { n } else { 0 };
        // visao step B: obstacle boxes of this tick (pre-physics pose), uploaded to the
        // physics (collision) and perception (grid samplers) buffers; the sense pass and the
        // retina bind the physics one.
        let mut obst_contact_checks: Vec<(usize, f32)> = Vec::new();
        if let Some(obst) = self.obstacles.as_mut() {
            let ins: Vec<crate::obstacles::CarIn> = states
                .iter()
                .take(n)
                .map(|st| {
                    let p = &st.phys;
                    crate::obstacles::CarIn {
                        pos: [p.pos[0], p.pos[2]],
                        fwd: [p.fwd[0], p.fwd[2]],
                        yaw_rate: p.av_y,
                        speed: (p.vel[0] * p.vel[0] + p.vel[2] * p.vel[2]).sqrt(),
                        alive: st.life_left > 0.0,
                    }
                })
                .collect();
            obst.brake_decel = if motor_head_linear() { 9.0 } else { 6.4 };
            let track = crate::obstacles::Track {
                line: &self.racing_line,
                grid: &self.grid_cpu,
                size: self.grid_size_cpu as usize,
                cell: self.cell_size_cpu,
            };
            obst.step(tick_idx, &ins, &track);
            obst_contact_checks = std::mem::take(&mut obst.contact_checks);
            let words: Vec<i32> = obst.boxes.iter().flatten().copied().collect();
            self.queue
                .write_buffer(self.phys_gpu.obstacle_buffer(), 0, bytemuck::cast_slice(&words));
            self.queue
                .write_buffer(self.percept.obstacle_buffer(), 0, bytemuck::cast_slice(&words));
            self.phys_gpu.obstacles_on = true;
            self.percept.obstacles_on = !obst.cfg.blind;
        }
        // Collision is not mirrored on the host (no physics mirror): every GPU box contact of
        // the last tick must at least be geometrically possible for the 4 body probe points.
        if shadow_host_check() {
            for (i, dist) in obst_contact_checks {
                let mut g = 1.0f32;
                if shadow_inject_hits(tick_idx, i, "obstacle_contact") {
                    g = 0.0; // positive control (test only)
                }
                let h = if dist <= crate::obstacles::CONTACT_TOL_M { 1.0 } else { 0.0 };
                self.obstacle_contacts_checked += 1;
                self.sense_compare_add_at("obstacle.contact_geom", g, h, i, 0);
            }
        }
        // Box of car i as the sensors see it (None when off or `--obstacle-blind`).
        let sensed_box = |obs: &Option<crate::obstacles::Obstacles>, i: usize| -> Option<[i32; 4]> {
            obs.as_ref().filter(|o| !o.cfg.blind).and_then(|o| o.box_of(i))
        };
        self.obst_host_front.clear();
        if s5 {
            self.path_sensors += 1;
        }
        // gputick S4: a chain request is only honoured by a fused tick; otherwise `main`
        // runs its host chain (it sees `chain_out == None`).
        self.chain_out = None;
        if !fused {
            self.chain_request = None;
        }

        let diagnostic_alive: Vec<bool> = if self.driving_diagnostics.is_some() {
            states.iter().map(|state| state.life_left > 0.0).collect()
        } else {
            Vec::new()
        };

        // `--kernel-profile <N>`: this single check gates EVERY instrumentation side
        // effect in this function -- `begin_frame`, every `mark_begin`/`resolve` call,
        // this CPU `Instant` (which wraps the WHOLE function body, so `gaps` at the end
        // means what it says), and physics's own CPU-wall measurement further down. A
        // run with the flag off (`n_tick == 0`, the default) never calls
        // `write_timestamp`, never resolves the query set, and never starts a stray
        // `Instant` -- so a baseline taken with the flag off is not contaminated by
        // having the capability, only by actually using it. `mark_end` no-ops on
        // `None` by construction, so it does not need its own gate.
        let n_tick = perfil_kernel();
        // `tick_idx == 0` is the JIT warm-up tick (`main.rs`'s `let _ = ctx.tick(..., 0,
        // ...)`, before the scored loop starts at `tick_idx == 1`). Modulo alone would
        // always match it (`0 % n_tick == 0` for any `n_tick`), making the FIRST sample
        // of every profiling run the warm-up tick rather than a steady-state one —
        // exactly how a retired 4-sample figure went wrong once already (5.9x spread,
        // one of the four being an outlier this large). Excluded explicitly.
        let prints_this_tick = n_tick > 0 && tick_idx > 0 && (tick_idx as u32) % n_tick == 0;
        let trace_sample = self.fly_spiking.is_some()
            && self.spiking_trace_writer.is_some()
            && tick_idx > 0
            && tick_idx % self.spiking_trace_every.max(1) == 0;
        let tick_t0 = prints_this_tick.then(std::time::Instant::now);
        // CPU-side phase breakdown, only when profiling. The GPU kernels reconstruct
        // ~8.5% of the tick at 768 beings; the other ~84% is this side, and until now
        // it was one opaque `gaps` number. Optimising it without this split is the same
        // guess that made an ablation report the brain at 21% when the kernel timer
        // measures 1.9%.
        let mut cpu_phases: Vec<(&'static str, f32)> = Vec::new();
        let mut total_gpu_ms: f32 = 0.0;
        let mut physics_ms: f32 = 0.0;

        // Sub-profile of `rec.cpu_prep` (Task 1, 2026-08-27-tick-cpu-cost): eight
        // timers partition the WHOLE prep region contiguously, from here to the
        // `rec.cpu_prep` push right before the first GPU call, so nothing in between
        // is left unbracketed. `prep.*` rows are children of `rec.cpu_prep`, not
        // siblings -- the printing code below excludes `rec.cpu_prep` from the leaf
        // sum for the same reason it already excludes `cpu.record`.
        let t_prep_body = prints_this_tick.then(std::time::Instant::now);

        // Guarda de runtime (E4, REFACTOR_PLAN.md §E4 "NaN-check"): detecta posição
        // não-finita ANTES de submeter à GPU. Só em debug — em release (`cfg!` avaliado
        // em compile-time, custo zero no binário de produção) o guard real fica nas
        // amostras de ativação abaixo, que rodam mesmo com `--release` mas só quando
        // `--ativacao` está ligado.
        if cfg!(debug_assertions) {
            debug_assert!(
                states[..n]
                    .iter()
                    .flat_map(|s| s.phys.pos.iter())
                    .all(|v| v.is_finite()),
                "NaN/Inf detectado em posições antes do submit GPU (tick {tick_idx})"
            );
        }

        // ── HOSTILE WORLD (BODY PHASE, 2026-08-17) ────────────────────────────
        //
        // Tyre thermal, D7 stations and the predator, all CPU-side, all default-off.
        // They run HERE, at the top of the tick, for one reason: everything below —
        // perception, brain, physics — has to see the same world this block produced,
        // and the body block that carries these signals to the brain is packed a few
        // dozen lines down. Running them after the physics would feed the brain a
        // world one tick older than the one it is driving in, which is the class of
        // ordering bug the pilot-override marker test exists to prevent.
        //
        // The inputs they read (`wheels[..]` slip, positions) are the OUTPUT of last
        // tick's physics, so there is exactly one tick of lag and it is the same lag
        // the retina and the proprioception already carry.
        //
        // Every branch is gated on state that is empty/`None` at its default, so with
        // no new flag this block compiles to three predictable-not-taken tests: flag
        // off is bit-for-bit the old tick (CLAUDE.md rule 3).
        let body_on = body_channels_on();
        // The compact body buffer is always refreshed. Its fuel slot feeds the dedicated
        // native ch20 even when the optional hostile-world channel remap is disabled.
        // This is 8*f32 per being, not a sensory readback.
        let mut body_vals = vec![[0.0; universe::perception::channels::BODY_K]; n];
        {
            use bevy::math::Vec2;
            let pos2 = |p: &PhysicsStateGpu| Vec2::new(p.pos[0], p.pos[2]);

            // 1. TYRE THERMAL (`--tire-thermal`) — see `universe::tire_thermal`.
            //
            // The grip factor is applied through `phys.env_grip`, which is per being
            // and multiplies `mu_base` in the LIVE kernel (`physics_b.wgsl:141`). The
            // kernel's own temperature stays in its canonical normalised unit. The
            // optional heterogeneous thermal model still uses `env_grip`; copying that
            // state into `wheels[1].x` would apply its grip factor a second time.
            //
            // `mu` fed back is the one actually used (post-factor): friction heating is
            // proportional to friction power, so a tyre that lost grip also makes less
            // heat. That negative feedback plus the floor is what bounds the overheat
            // spiral (`tire_thermal::overheat_feedback_is_bounded_by_the_floor`).
            if self.organism.is_none() && !self.thermal.is_empty() {
                for i in 0..n {
                    let p = &states[i].phys;
                    let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                    // Aggregate slip, averaged over the four wheels. `wheels[j*2]` is
                    // `[omega, slip_ratio, slip_angle, normal_load]`
                    // (`gpu/physics.rs:49`, written back at `physics_c.wgsl:294`).
                    let mut slip = 0.0f32;
                    for j in 0..4 {
                        slip += p.wheels[j * 2][1].abs() + p.wheels[j * 2][2].abs();
                    }
                    slip *= 0.25;
                    let tp = self.thermal[i.min(self.thermal.len() - 1)];
                    let mu_used = p.mu_peak * p.terrain_grip * p.env_grip;
                    let t = universe::tire_thermal::step_temp(
                        states[i].tire_temp,
                        slip,
                        speed,
                        mu_used,
                        dt,
                        &tp,
                    );
                    states[i].tire_temp = t;
                    states[i].phys.env_grip = universe::tire_thermal::grip_factor(t, &tp);
                    self.tel_tire_temp_sum += t as f64;
                    self.tel_tire_temp_sq += (t as f64) * (t as f64);
                    self.tel_tire_temp_n += 1;
                }
            }

            // 2. D7 STATIONS (`--resource-scarce`) — `universe::resources`.
            //
            // One `step` call per tick, never `try_drain` + `recharge_all` separately
            // (the module contract): `step` drains in index order and recharges once,
            // and doing it by hand would double-recharge or reorder the scarcity.
            if self.organism.is_none() && !self.stations.is_empty() {
                let beings: Vec<universe::resources::BeingFuel> = (0..n)
                    .map(|i| universe::resources::BeingFuel {
                        pos: pos2(&states[i].phys),
                        fuel: states[i].fuel as f32,
                        tank: states[i].fuel_capacity as f32,
                        alive: states[i].life_left > 0.0,
                    })
                    .collect();
                let takes =
                    universe::resources::step(&mut self.stations, &beings, &self.station_cfg);
                for i in 0..n {
                    if takes[i] > 0.0 {
                        states[i].fuel =
                            (states[i].fuel + takes[i] as f64).min(states[i].fuel_capacity);
                        self.tel_station_fuel += takes[i] as f64;
                    }
                }
            }

            // 3. PREDATOR (`--predator`) — `universe::predator`.
            //
            // Paid in LIFE, never in fitness: the Crossed-Currency Law, the same choice
            // the ghost already encodes (`fantasma.rs:9-18`). Charging it in distance
            // would teach the population not to move, which is the failure the wall cost
            // already produced and paid for (`types.rs`, `life_left`).
            //
            // The ramp is continuous and quadratic, `D * (1 - d/R)^2`. A step function
            // would turn mortality into a threshold artefact — the dose would look like
            // a coin flip instead of a curve, and the canary could not read it.
            if let Some(pred) = self.predator {
                let targets: Vec<Vec2> = (0..n).map(|i| pos2(&states[i].phys)).collect();
                let alive: Vec<bool> = (0..n).map(|i| states[i].life_left > 0.0).collect();
                let next = pred.step(&targets, &alive, dt, &self.predator_params);
                self.predator = Some(next);
                let r = PREDATOR_RADIUS_M.load(Ordering::Relaxed);
                let d_max = PREDATOR_DRAIN.load(Ordering::Relaxed);
                if tick_idx >= self.predator_grace_ticks && r > 0.0 && d_max > 0.0 {
                    for i in 0..n {
                        if states[i].life_left <= 0.0 {
                            continue;
                        }
                        let d = next.pos.distance(targets[i]);
                        if d < r {
                            let ramp = 1.0 - d / r;
                            let drain = (d_max * ramp * ramp) as f64;
                            states[i].life_left -= drain;
                            self.tel_predator_ticks += 1;
                            self.tel_predator_life += drain;
                        }
                    }
                }
            }

            // 4. BODY BLOCK slots 0-5 (the world half). Slots 6-7 are the body half and
            // are filled in the proprioception loop below, where their values already
            // exist — passing the SAME number keeps ch70/ch71 bit-identical when the
            // thermal model is off, which is what makes this flag's A/B readable.
            //
            // The host normalises and the shader only encodes, so every reference
            // distance here is a host-side dose: changing `--predator-perception` never
            // touches WGSL (`perception/channels.rs`, BODY BLOCK header).
            {
                let cap = self.station_cfg.capacity.max(1e-6);
                let tank = FUEL_TANK.load(Ordering::Relaxed);
                let pred_ref = PREDATOR_PERCEPT_M.load(Ordering::Relaxed).max(1e-3);
                for i in 0..n_prep {
                    let p = &states[i].phys;
                    let me = pos2(p);
                    let fwd = Vec2::new(p.fwd[0], p.fwd[2]);
                    let lat = Vec2::new(p.lat[0], p.lat[2]);
                    let v = &mut body_vals[i];
                    if body_on {
                        if let Some(ns) =
                            universe::resources::nearest_charged(&self.stations, cap, me)
                        {
                            v[0] = signed_bearing(self.stations[ns.index].pos - me, fwd, lat);
                            v[1] = 1.0 - (ns.dist_m / STATION_PROX_REF_M).min(1.0);
                            v[2] = ns.charge_frac;
                        }
                    }
                    // OwnFuel. With `--fuel` off the tank is 0 and there is no fuel
                    // constraint at all, so the honest constant is "full", not "empty":
                    // 0.0 would tell the brain it is about to die every tick of every
                    // run that does not use fuel.
                    v[3] = if tank > 0.0 {
                        (states[i].fuel / states[i].fuel_capacity.max(1e-9)).clamp(0.0, 1.0) as f32
                    } else {
                        1.0
                    };
                    if body_on {
                        if let Some(pred) = self.predator {
                            let rel = pred.pos - me;
                            v[4] = signed_bearing(rel, fwd, lat);
                            v[5] = 1.0 - (rel.length() / pred_ref).min(1.0);
                        }
                    }
                }
            }
        }
        if let Some(t) = t_prep_body {
            cpu_phases.push(("prep.body", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Poses retina ──────────────────────────────────────────────────────
        let t_prep_retina_view = prints_this_tick.then(std::time::Instant::now);
        let pose_raw: Vec<PoseRaw> = (0..n_prep)
            .map(|i| {
                let p = &states[i].phys;
                PoseRaw {
                    pos_gaze: [p.pos[0], p.pos[1], p.pos[2], 0.0],
                    dirs: [p.fwd[0], p.fwd[2], p.lat[0], p.lat[2]],
                }
            })
            .collect();
        if !s5 {
            self.queue
                .write_buffer(&self.buf_poses_retina, 0, bytemuck::cast_slice(&pose_raw));
        }

        // ── Perception poses ──────────────────────────────────────────────────
        let poses_percept: Vec<PosePerception> = (0..n_prep)
            .map(|i| {
                let p = &states[i].phys;
                PosePerception {
                    pos_x: p.pos[0],
                    pos_y: p.pos[1],
                    pos_z: p.pos[2],
                    phase: 0.0,
                    fwd_x: p.fwd[0],
                    fwd_z: p.fwd[2],
                    rgt_x: p.lat[0],
                    rgt_z: p.lat[2],
                }
            })
            .collect();
        if let Some(t) = t_prep_retina_view {
            cpu_phases.push(("prep.retina_view", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Distâncias laterais/frontais (CPU) → buf_temporal[16-18] ─────────
        // 'dists' fica acessível fora do bloco de distâncias para que o bloco de
        // racing_line possa usar dist_l/r/f sem recalcular (conserta ch118/119/123
        // que antes recebiam 0.5/0.8/0.7 hardcoded).
        let t_prep_dists = prints_this_tick.then(std::time::Instant::now);
        // gputick S1: every host-owned temporal slot of this tick is collected here and
        // uploaded with ONE `write_buffer` (`stage_host_slots`), then copied into
        // `buf_temporal` by the scatter pass at the top of the encoder — the same bytes
        // the per-being `update_*_temporal` calls used to write.
        let mut host_slots = universe::gpu::perception::HostSlotRows::new(n_prep);
        // gputick S3: inputs of the GPU reverse step (the probe itself stays on the host).
        let mut race_fwd_dist: Vec<f32> = Vec::with_capacity(n);
        let mut race_speed: Vec<f32> = Vec::with_capacity(n);
        let tick_dists: Vec<[f32; 3]> = {
            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            // Expandido de 15m → 40m para paridade com perception.wgsl (BUG 1 fix).
            // Conta: 40 m ÷ 28 m/s = 1.43 s de antecipação lateral.
            let lat_samp = [1.0_f32, 3.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0, 33.0, 40.0];
            let fwd_samp = [3.0_f32, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0];
            let voxel_at = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };
            let mut dists: Vec<[f32; 3]> = Vec::with_capacity(n);
            let continuous = continuous_wall_probes();
            for i in 0..n_prep {
                let p = &states[i].phys;
                let (px, pz) = (p.pos[0], p.pos[2]);
                let (fx, fz) = (p.fwd[0], p.fwd[2]);
                if continuous {
                    let (d, front_box) = crate::wall_probes::sample_box(
                        &self.grid_cpu,
                        gs,
                        cs,
                        [px, pz],
                        [fx, fz],
                        sensed_box(&self.obstacles, i),
                    );
                    dists.push(d);
                    self.obst_host_front.push(front_box);
                    // Host-sensor tick: the host flag is the one the brain's sensors used
                    // (an S5 tick overwrites it from the GPU readback).
                    if !s5 {
                        if let Some(f) = self.obstacles.as_mut().and_then(|o| o.feedback.get_mut(i)) {
                            f.box_front = front_box;
                        }
                    }
                    continue;
                }
                let (perp_x, perp_z) = (-fz, fx);
                let mut dist_l = 40.0_f32; // default = clear (no wall within 40m)
                for &sd in &lat_samp {
                    if voxel_at(px - perp_x * sd, pz - perp_z * sd) == 2 {
                        dist_l = sd;
                        break;
                    }
                }
                let mut dist_r = 40.0_f32;
                for &sd in &lat_samp {
                    if voxel_at(px + perp_x * sd, pz + perp_z * sd) == 2 {
                        dist_r = sd;
                        break;
                    }
                }
                let mut dist_f = 50.0_f32;
                for &sd in &fwd_samp {
                    let v = voxel_at(px + fx * sd, pz + fz * sd);
                    if v == 2 || v == 3 {
                        dist_f = sd;
                        break;
                    }
                }
                dists.push([dist_l, dist_r, dist_f]);
            }
            dists
        };
        // Grava distâncias no BeingState para o replay writer do laço externo.
        // Conserto 4 (2026-08-12): os campos dist_wall_l/r/f existiam no ReplayFrame
        // mas chegavam zerados porque a escrita usava ..Default::default(). O diagnóstico
        // de "por que o cérebro não freia" é impossível sem saber o que ele enxergava.
        for i in 0..n_prep {
            states[i].dist_wall_l = tick_dists[i][0];
            states[i].dist_wall_r = tick_dists[i][1];
            states[i].dist_wall_f = tick_dists[i][2];
        }
        host_slots.put_dist(&tick_dists[..n_prep]);
        if let Some(t) = t_prep_dists {
            cpu_phases.push(("prep.dists", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Racing line (CPU) → buf_temporal[10-15] ───────────────────────────
        // cpu_fwd_norm / cpu_corridor / cpu_whisker_norm agora são calculados a partir
        // das distâncias reais (tick_dists) em vez de constantes 0.5/0.8/0.7 hardcoded.
        // Isso alimenta ch118 (dist frontal normalizada), ch119 (corredor lateral) e
        // ch123 (whisker = menor lateral) que antes chegavam constantes ao cérebro.
        //
        // rv[i] NÃO é ch=108+i (não é linear): rv[0..3] alimentam ch108,109,110 mas
        // rv[3..6] pulam para ch118,119,123 (perception_temporal.wgsl:271-277).
        // Travado contra o registro único `Channel`.
        const _: () = {
            assert!(
                Channel::LineOffsetRacingLine.index() == 108,
                "rv[0] = off_norm"
            );
            assert!(
                Channel::LineOffsetDeriv.index() == 109,
                "rv[1] = 0.0 (derivative, not implemented yet)"
            );
            assert!(Channel::LineLookAheadRL.index() == 110, "rv[2] = la_norm");
            assert!(Channel::FwdDistNorm.index() == 118, "rv[3] = cpu_fwd_norm");
            assert!(Channel::CorridorNorm.index() == 119, "rv[4] = cpu_corridor");
            assert!(
                Channel::WhiskerNorm.index() == 123,
                "rv[5] = cpu_whisker_norm"
            );
        };
        let t_prep_racing_line = prints_this_tick.then(std::time::Instant::now);
        let mut curve_risk: Vec<f32> = Vec::with_capacity(n);
        {
            let hw = self.racing_line.half_width.max(1.0);
            let mut rv: Vec<[f32; 6]> = Vec::with_capacity(n);
            let mut curve_vals: Vec<[f32; 7]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let pos2d = bevy::math::Vec2::new(p.pos[0], p.pos[2]);
                let Some(projection) = self.racing_line.project_at(pos2d) else {
                    rv.push([0.0; 6]);
                    curve_vals.push([0.0; 7]);
                    curve_risk.push(0.0);
                    continue;
                };
                let off_norm = (self.racing_line.lateral_offset_from(&projection, pos2d) / hw)
                    .clamp(-1.0, 1.0);
                let la_norm = (self
                    .racing_line
                    .lookahead_offset_from(&projection, pos2d, 5.0)
                    / hw)
                    .clamp(-1.0, 1.0);

                // Normalização idêntica à descrita em perception.rs:700-702:
                //   fwd_norm  = dist_f / (hw * 3.0)  — quanto espaço à frente em relação à pista
                //   corridor  = (dist_l + dist_r) / (hw * 4.0) — largura efetiva do corredor
                //   whisker   = min(dist_l, dist_r) / (hw * 1.5) — lado mais apertado
                let dist_l = tick_dists[i][0];
                let dist_r = tick_dists[i][1];
                let dist_f = tick_dists[i][2];
                let cpu_fwd_norm = (dist_f / (hw * 3.0)).clamp(0.0, 1.0);
                let cpu_corridor = ((dist_l + dist_r) / (hw * 4.0)).clamp(0.0, 1.0);
                let cpu_whisker_norm = (dist_l.min(dist_r) / (hw * 1.5)).clamp(0.0, 1.0);

                // Derivada do offset lateral (cpu_d_off, slot [1]): diferença em relação
                // ao tick anterior guardado em temporal[8] (prev_line_offset_norm).
                // Por ora usa 0.0 — o shader temporal lê prev_line_offset_norm do próprio
                // temporal[8] e poderia calcular internamente, mas o campo de leitura seria
                // o valor do TICK ANTERIOR (correto). O valor 0.0 é conservador e correto
                // para o tick 0; a derivada real emerge a partir do tick 1 via temporal[8].
                rv.push([
                    off_norm,
                    0.0,
                    la_norm,
                    cpu_fwd_norm,
                    cpu_corridor,
                    cpu_whisker_norm,
                ]);

                let horizons = self
                    .sensor_curve_ranges
                    .get(i)
                    .copied()
                    .unwrap_or([40.0, 70.0, 120.0]);
                curve_vals.push([
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[0]),
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[1]),
                    self.racing_line
                        .lookahead_curve_from(&projection, horizons[2]),
                    self.racing_line.lookahead_curve_from(&projection, 350.0),
                    self.racing_line.lookahead_curve_from(&projection, 200.0),
                    self.racing_line.lookahead_curve_from(&projection, 275.0),
                    self.racing_line.lookahead_curve_from(&projection, 260.0),
                ]);

                // Lateral acceleration demand: a_y = v²|kappa|. Dividing by the
                // approximate dry-grip limit mu*g yields a dimensionless body risk.
                // This replaces the former difference between two retina rows, which
                // was an image feature rather than curvature and could be high on walls.
                let speed_sq = p.vel[0] * p.vel[0] + p.vel[2] * p.vel[2];
                let kappa = self
                    .racing_line
                    .mean_curvature_ahead_from(&projection, 30.0)
                    .abs();
                curve_risk.push((speed_sq * kappa / (0.9 * 9.81)).clamp(0.0, 1.0));
            }
            host_slots.put_racing_line(&rv[..n_prep]);
            host_slots.put_curve(&curve_vals[..n_prep]);
        }
        if let Some(t) = t_prep_racing_line {
            cpu_phases.push(("prep.racing_line", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Propriocepção → buf_temporal[20-31] ───────────────────────────────
        // prop[i] alimenta ch(64+i) no shader (perception_temporal.wgsl:324-349).
        // Travado contra o registro único `Channel` — ver nota em "Extra2" abaixo
        // sobre por que isto pega troca de índice mas não reordenação do push.
        const _: () = {
            assert!(Channel::VelAlign.index() == 64, "prop[0] = align");
            assert!(Channel::SpeedFwd.index() == 65, "prop[1] = speed");
            assert!(Channel::VelLat.index() == 66, "prop[2] = lat_vel");
            assert!(Channel::VidaFrac.index() == 67, "prop[3] = vida_frac");
            assert!(Channel::RpmNorm.index() == 68, "prop[4] = rpm_r");
            assert!(Channel::Gear.index() == 69, "prop[5] = current_gear");
            assert!(Channel::TireTempOrDamage.index() == 70, "prop[6] = tire_temp");
            assert!(Channel::TempMotor.index() == 71, "prop[7] = temp_motor");
            assert!(
                Channel::RiscoCinetico.index() == 72,
                "prop[8] = risco_cinetico"
            );
            assert!(Channel::OnGrassOrWheelSlip.index() == 73, "prop[9] = on_grass");
            assert!(Channel::SteerAbsOrStrain.index() == 74, "prop[10] = |steer|");
            assert!(Channel::Estagnacao.index() == 75, "prop[11] = estagnado");
        };
        let t_prep_prop = prints_this_tick.then(std::time::Instant::now);
        // C0 lap telemetry: cleared here, so a being that is never reached by one of the
        // three sites below reports the neutral value and not last tick's.
        self.lap_grass.clear();
        self.lap_grass.resize(n, false);
        self.lap_damage.clear();
        self.lap_damage.resize(n, 0.0);
        self.lap_dry.clear();
        self.lap_dry.resize(n, false);
        {
            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            let voxel_at_cpu = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };
            let mut prop: Vec<[f32; 12]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                let vel_dot = p.vel[0] * p.fwd[0] + p.vel[2] * p.fwd[2];
                let align = if speed > 0.1 {
                    (vel_dot / speed).clamp(-1.0, 1.0)
                } else {
                    1.0
                };
                let lat_vel = p.vel[0] * p.lat[0] + p.vel[2] * p.lat[2];
                let rpm_r = if p.max_rpm > 0.0 {
                    (p.current_rpm / p.max_rpm).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tt: f32 = (0..4).map(|j| p.wheels[j * 2 + 1][0]).sum::<f32>() / 4.0;
                let voxel = voxel_at_cpu(p.pos[0], p.pos[2]);
                let on_grass = if voxel == 0 { 1.0_f32 } else { 0.0 };
                self.lap_grass[i] = voxel == 0; // C0: same voxel, no second lookup
                // ── PROPRIOCEPTION: four slots used to be CONSTANT ──────────────
                //
                // `prop[3]=1.0` (HP always full), `prop[7]=0`, `prop[8]=0`, `prop[11]=0`
                // pinned channels 67, 71, 72 and 75 — 4 of the 12 proprioceptive channels
                // the vision audit found saturated at 127. A constant channel is dead
                // weight in L1 and, worse, a body state the brain does NOT feel.
                //
                // This matters beyond tidiness: we measured that neuromodulation only has
                // a gain ceiling when there is a COUPLED body — a slow internal state that
                // moves the behavioural optimum. Without coupling the gain is zero. The
                // states below were already computed and simply reached nowhere.
                //
                //   67 ← remaining life   (was HP fixed at 1.0): the being died without knowing
                //   71 ← engine temperature: above 105 °C power drops
                //        (physics.wgsl:402) — shifts the throttle optimum, τ ≈ 500-1000 ticks
                //   72 ← LATERAL ACCELERATION DEMAND: v²|κ|/(mu*g). This combines body speed
                //        with the mean racing-line curvature over the next 30m. It says how
                //        much grip the current trajectory would demand; it never chooses brake.
                //   75 ← stagnation: ticks without forward progress
                // Channel 67 is the remaining survival reserve: the smaller of
                // time/energy life and mechanical integrity. A collision therefore
                // becomes an observable bodily consequence on the next tick.
                let time_life =
                    (states[i].life_left as f32 / life_cap().max(1) as f32).clamp(0.0, 1.0);
                let vida_frac = time_life.min(1.0 - states[i].dano.clamp(0.0, 1.0));
                let temp_motor = ((p.engine_temp - 20.0) / 130.0).clamp(0.0, 1.0);
                let risco_cinetico = curve_risk[i];
                let estagnado = (states[i].stagnation_ticks as f32 / 64.0).clamp(0.0, 1.0);
                prop.push([
                    align,
                    speed,
                    lat_vel,
                    vida_frac,
                    rpm_r,
                    p.current_gear as f32,
                    // #313 --engine-strain: ch70 = damage, ch74 = engine strain
                    // (race_sense.wgsl, same values).
                    if crate::honest_car::engine_strain_on() {
                        states[i].dano.clamp(0.0, 1.0)
                    } else {
                        tt.clamp(0.0, 1.0)
                    },
                    temp_motor,
                    risco_cinetico,
                    on_grass,
                    if crate::honest_car::engine_strain_on() {
                        crate::honest_car::engine_strain(p.drive_torque_out, p.brake_cmd, p.brake_torque_max)
                            .clamp(0.0, 1.0)
                    } else {
                        p.steer.abs().clamp(0.0, 1.0)
                    },
                    estagnado,
                ]);
                // BODY BLOCK slots 6-7 — the body half, filled HERE because the values
                // exist here and a second copy of a formula is a second thing to keep
                // in sync (`src/CLAUDE.md` rule 1).
                //
                // Both are SOURCE MOVES, not new signals: with the thermal model off,
                // slot 6 carries the exact `tt` that prop[6] carries and slot 7 the
                // exact `temp_motor` that prop[7] carries, so ch70/ch71 are
                // bit-identical with the flag on. That is what lets `--interoception`
                // be A/B-ed as "the four genuinely new signals", instead of as "eight
                // channels changed at once".
                if body_on {
                    let v = &mut body_vals[i];
                    v[6] = if self.thermal.is_empty() {
                        tt.clamp(0.0, 1.0)
                    } else {
                        states[i].tire_temp.clamp(0.0, 1.0)
                    };
                    v[7] = temp_motor;
                }
            }
            host_slots.put_proprioception(&prop[..n_prep]);
            // One upload per tick, AFTER every slot is filled. Skipping a tick is not
            // an error: `buf_temporal` is resident, so the shader would silently re-read
            // the previous tick's values — a working-but-stale signal
            // (`gpu/perception.rs::update_body_channels`, contract).
            host_slots.put_body(&body_vals[..n_prep]);
        }
        if let Some(t) = t_prep_prop {
            cpu_phases.push(("prep.prop", t.elapsed().as_secs_f32() * 1000.0));
        }

        // ── Reverse timer + CfC percepção → buf_temporal[32-48] ──────────────
        {
            let t_prep_extra = prints_this_tick.then(std::time::Instant::now);
            // Deduplicado (E3, REFACTOR_PLAN.md §2.3) para
            // universe::config::iara::reverse_maneuver — ver doc do módulo: a constante
            // local `REVERSE_TRIGGER_DIST=3.0` daqui era MORTA (nunca lida; o gatilho
            // abaixo usava o literal `4.0` hardcoded), achado ao unificar.
            use universe::config::iara::reverse_maneuver as revcfg;

            let gs = self.grid_size_cpu as usize;
            let cs = self.cell_size_cpu;
            let voxel_at = |wx: f32, wz: f32| -> u32 {
                let xi = (wx / cs).round() as i32;
                let yi = (wz / cs).round() as i32;
                let ng = gs as i32;
                if xi >= 0 && xi < ng && yi >= 0 && yi < ng {
                    self.grid_cpu[(yi as usize) * gs + (xi as usize)]
                } else {
                    2u32
                }
            };

            let mut extra: Vec<[f32; 17]> = Vec::with_capacity(n);
            for i in 0..n_prep {
                let p = &states[i].phys;
                let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();
                let (fx, fz) = (p.fwd[0], p.fwd[2]);
                let (px, pz) = (p.pos[0], p.pos[2]);
                let (perp_x, perp_z) = (-fz, fx);
                let mut fwd_dist = 30.0_f32;
                let bx = sensed_box(&self.obstacles, i);
                for sd in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] {
                    let (wx, wz) = (px + fx * sd, pz + fz * sd);
                    let v = voxel_at(wx, wz);
                    let in_box = crate::wall_probes::in_box(bx, [(wx / cs).round() as i32, (wz / cs).round() as i32]);
                    if v == 2 || v == 3 || in_box {
                        fwd_dist = sd;
                        break;
                    }
                }

                // ── PILOTO SENSORIAL (pilots.rs) ────────────────────────────────
                //
                // Leonardo: *"roda uma bateria onde não tem cérebro, o carro deve sobreviver
                // por sensores, ver distância das paredes em ambos os lados, sempre tentando
                // centralizar no centro da pista e fazer as curvas de forma correta."*
                //
                // O piloto fantasma usa a racing line — um oráculo que o ser NÃO possui,
                // então ele mede o corpo, não a informação. O sensorial usa só raios de
                // parede, que é exatamente o que a retina do ser enxerga: mede o TETO DA
                // INFORMAÇÃO SENSORIAL. Se um controlador de vinte linhas completa a volta
                // com esses sensores, os dados bastam e a culpa é do cérebro.
                if PILOTO_SENSOR.load(Ordering::Relaxed) != 0.0 {
                    let g = PILOTO_SENSOR.load(Ordering::Relaxed);
                    let (steer, thr, brk) = crate::pilots::piloto_sensorial(
                        g, px, pz, fx, fz, perp_x, perp_z, speed, fwd_dist, &voxel_at,
                    );
                    states[i].sensor_steer = steer;
                    states[i].sensor_thr = thr;
                    states[i].sensor_brk = brk;
                }

                // Fan-ray para o piloto fantasma (pilots.rs): 7 direções
                // (frente + ±15°/30°/45°). Calculado aqui onde `voxel_at` está vivo;
                // consumido no bloco do piloto. A curva aparece como parede diagonal
                // ANTES de aparecer frontalmente — o fan detecta a curva antes do frontal
                // puro.
                if PILOTO_GANHO.load(Ordering::Relaxed) != 0.0 {
                    states[i].phantom_d_min =
                        crate::pilots::fan_ray_d_min(px, pz, fx, fz, &voxel_at);
                }

                race_fwd_dist.push(fwd_dist);
                race_speed.push(speed);
                if fused {
                    // gputick S3: the reverse state machine runs on the GPU (`race_reverse`),
                    // which also writes temporal slot 32; the host state is updated from
                    // the readback before the life loop, as before.
                } else if manual_reverse() {
                    // visao: no automatic reverse (same idle state as `race_reverse`).
                    states[i].reverse_timer = 0.0;
                    states[i].post_reverse_lockout = 0.0;
                    states[i].re_falhas = 0;
                    states[i].re_desde_saida += dt;
                } else if reverse_controller_v2() {
                    let step = step_v2(
                        ReverseState {
                            remaining_s: states[i].reverse_timer,
                            post_lockout_s: states[i].post_reverse_lockout,
                            failures: states[i].re_falhas as u32,
                            since_exit_s: states[i].re_desde_saida,
                        },
                        ReverseInput {
                            dt_s: dt,
                            forward_distance_m: fwd_dist,
                            speed_mps: speed,
                            stagnation_ticks: states[i].stagnation_ticks,
                        },
                    );
                    states[i].reverse_timer = step.state.remaining_s;
                    states[i].post_reverse_lockout = step.state.post_lockout_s;
                    states[i].re_falhas = step.state.failures.min(u8::MAX as u32) as u8;
                    states[i].re_desde_saida = step.state.since_exit_s;
                    if step.reset_stagnation {
                        states[i].stagnation_ticks = 0;
                    }
                } else {
                    // Historical controller kept byte-for-byte as the default arm.
                    if states[i].post_reverse_lockout > 0.0 {
                        states[i].post_reverse_lockout =
                            (states[i].post_reverse_lockout - dt).max(0.0);
                    }

                    // Reverse trigger: front wall <4m AND low speed AND stagnant AND no lockout.
                    {
                        let rev = states[i].reverse_timer;
                        let stag = states[i].stagnation_ticks;
                        let lockout = states[i].post_reverse_lockout;
                        if rev <= 0.0
                            && lockout <= 0.0
                            && fwd_dist < revcfg::TRIGGER_DIST_M
                            && speed < revcfg::TRIGGER_SPEED_MAX_MS
                            && stag > revcfg::STAGNATION_TICKS
                        {
                            if states[i].re_desde_saida < 5.0 {
                                states[i].re_falhas = states[i].re_falhas.saturating_add(1);
                            } else {
                                states[i].re_falhas = 0;
                            }
                            let escala = 1.0 + (states[i].re_falhas.min(4) as f32) * 0.75;
                            states[i].reverse_timer = revcfg::MIN_DURATION_S * escala;
                            states[i].stagnation_ticks = 0;
                        }
                        states[i].re_desde_saida += dt;
                    }
                    // Decrement and exit from reverse.
                    {
                        let rev = states[i].reverse_timer;
                        if rev > 0.0 {
                            let nr = rev - dt;
                            if fwd_dist > revcfg::EXIT_CLEAR_M || nr > revcfg::MAX_DURATION_S {
                                states[i].reverse_timer = 0.0;
                                states[i].re_desde_saida = 0.0;
                                states[i].post_reverse_lockout = revcfg::POST_LOCKOUT_S;
                            } else {
                                states[i].reverse_timer = nr.max(0.0);
                            }
                        }
                    }
                }

                // Only slot 0 (reverse timer) is populated on this path. The digest
                // maintains its own extra buffer; its recurrent state is NOT part of
                // the 192-channel native input. These zero slots preserve the shared
                // update_extra_temporal API used by other executables.
                let mut val = [0.0f32; 17];
                val[0] = states[i].reverse_timer;
                extra.push(val);
            }
            host_slots.put_extra(&extra[..n_prep]);
            if let Some(t) = t_prep_extra {
                cpu_phases.push(("prep.extra", t.elapsed().as_secs_f32() * 1000.0));
            }

            // ── Extra2: slip, dopamina, dor, stress, edge (slots 49-57) ───────
            //
            // Canais reprovados pela auditoria que têm dado disponível no host:
            //   ch87  = slip angle (cross2D fwd × vel_norm) — calculado aqui da física
            //   ch124 = dor de rodopio (|av_y|>1.5 && speed<2.0) — física
            //   ch125 = estresse de proximidade O(n²) — posições dos seres
            //   ch126 = joy_tick — calculado no odômetro, tick anterior (1 tick de atraso)
            //   ch127 = joy_streak — idem
            //   ch99  = edge density linha 6 — calculado no readback anterior (1 tick atraso)
            //   ch100 = edge density linha 7 — idem
            //   ch121 = steer_mem (phys.steer) — física
            //   ch122 = brake_mem (phys.brake_cmd) — física
            //
            // Os literais acima são travados em tempo de compilação contra o registro
            // único `Channel` (src/perception/channels.rs) — a primeira versão desse
            // registro tinha ch124-127 TROCADOS (Spinning/CompStress/JoyTick/JoyStreak
            // em ordem errada) e só foi pega porque a ordem aqui embaixo (extra2.push)
            // é a fonte real. Se alguém reordenar `extra2.push([...])` sem atualizar os
            // comentários `[N] → chXXX`, esses `assert!` continuam vendo o Channel certo
            // (eles não leem a ordem do array, só travam os literais desta lista de
            // comentários contra o enum) — a defesa real contra reordenar o push está
            // no teste de runtime `--auditar-visao`, que mede variância por índice.
            const _: () = {
                assert!(Channel::SlipAngle.index() == 87, "ch87 = slip_angle");
                assert!(Channel::JoyTick.index() == 126, "ch126 = joy_tick");
                assert!(Channel::JoyStreak.index() == 127, "ch127 = joy_streak");
                assert!(
                    Channel::SpinningOrSteerLimit.index() == 124,
                    "ch124 = is_spinning (dor de rodopio)"
                );
                assert!(
                    Channel::CompStress.index() == 125,
                    "ch125 = comp_stress (proximidade)"
                );
                assert!(Channel::EdgeRow6.index() == 99, "ch99  = edge_row6");
                assert!(Channel::EdgeRow7.index() == 100, "ch100 = edge_row7");
                assert!(Channel::SteerMem.index() == 121, "ch121 = steer_mem");
                assert!(Channel::BrakeMem.index() == 122, "ch122 = brake_mem");
            };
            let t_prep_extra2 = prints_this_tick.then(std::time::Instant::now);
            {
                // Posições para comp_stress O(n²): 2304 pares para n=48, irrelevante.
                let positions: Vec<[f32; 2]> = (0..n_prep)
                    .map(|i| [states[i].phys.pos[0], states[i].phys.pos[2]])
                    .collect();
                let forwards: Vec<[f32; 2]> = (0..n_prep)
                    .map(|i| [states[i].phys.fwd[0], states[i].phys.fwd[2]])
                    .collect();
                let social_sensors = social_sensors_on();

                let mut extra2: Vec<[f32; 9]> = Vec::with_capacity(n);
                for i in 0..n_prep {
                    let p = &states[i].phys;
                    let speed = (p.vel[0].powi(2) + p.vel[2].powi(2)).sqrt();

                    // slip_signal: cross product 2D entre forward e vel normalize.
                    // Mesma fórmula de motor.rs:1607-1613. Positivo = drift à direita.
                    let slip_signal = if speed > 1.0 {
                        let inv_s = 1.0 / speed;
                        let vx = p.vel[0] * inv_s;
                        let vz = p.vel[2] * inv_s;
                        // f × v: fwd_x*vel_z - fwd_z*vel_x
                        p.fwd[0] * vz - p.fwd[2] * vx
                    } else {
                        0.0
                    };

                    // is_spinning: |av_y| > 1.5 rad/s E speed < 2.0 m/s (motor.rs:1383).
                    let is_spinning = if p.av_y.abs() > 1.5 && speed < 2.0 {
                        1.0f32
                    } else {
                        0.0
                    };

                    // comp_stress O(n²): distância ao ser mais próximo em raio 20 m à frente.
                    // motor.rs:1359-1378: 0=líder (ou ninguém perto), 0.5=meio pelotão, 1.0=alguém <20m.
                    //
                    // BUG encontrado e corrigido (2026-08-14, FASE CANAIS): a versão anterior
                    // usava `if i > 0 {0.5} else {0.0}` como piso — um artefato do ÍNDICE do
                    // ser (o ser 0 sempre partia de 0.0, todos os outros de 0.5), sem relação
                    // com proximidade real. Como a auditoria de visão rastreia UM ser vivo ao
                    // longo do tempo (tipicamente o de índice mais baixo), esse ser lia
                    // comp_stress preso em {0.0, 1.0} — nunca 0.5 — e o canal parecia
                    // CONSTANTE sempre que ninguém chegava a <20m dele (o caso comum numa
                    // população espalhada), mesmo com o dado corretamente "alimentado". Agora
                    // o piso 0.5 depende de proximidade FÍSICA (alguém em até 40m, à frente ou
                    // não) — igual para todos os seres, sem depender de posição no array.
                    // 0.0 by default so every genome is evaluated independently.
                    // 0.5/1.0 proximity levels are available only in a social world.
                    let comp_stress = competitive_stress(&positions, &forwards, i, social_sensors);

                    extra2.push([
                        slip_signal.clamp(-1.0, 1.0), // [0] → ch87
                        states[i].joy_tick,           // [1] → ch126
                        states[i].joy_streak / 5.0,   // [2] → ch127 (normalizado)
                        is_spinning,                  // [3] → ch124
                        comp_stress,                  // [4] → ch125
                        states[i].edge_row6,          // [5] → ch99 (tick anterior)
                        states[i].edge_row7,          // [6] → ch100 (tick anterior)
                        p.steer.clamp(-1.0, 1.0),     // [7] → ch121
                        p.brake_cmd.clamp(0.0, 1.0),  // [8] → ch122
                    ]);
                }
                host_slots.put_extra2(&extra2[..n_prep]);
                if let Some(t) = t_prep_extra2 {
                    cpu_phases.push(("prep.extra2", t.elapsed().as_secs_f32() * 1000.0));
                }
            }
        }

        // ── Encoder único ─────────────────────────────────────────────────────
        // `prep.encoder_setup`: not a per-being pass -- it is the remainder of the
        // prep region (command encoder + retina uniform buffer creation) that runs
        // AFTER the last per-being loop and BEFORE `rec.cpu_prep` closes. Without it
        // the `prep.*` rows would fall short of `rec.cpu_prep` by exactly this much,
        // which is the unmeasured-remainder failure mode this task exists to close.
        let t_prep_encoder_setup = prints_this_tick.then(std::time::Instant::now);
        if !s5 {
            self.percept.stage_host_slots(&self.queue, &host_slots);
        }
        // gputick S5 compare mode keeps the host slot words to compare after the readback.
        let host_slot_words: Vec<u32> = if s5 && self.cmp_tick {
            host_slots.finish().to_vec()
        } else {
            Vec::new()
        };
        // gputick S5c compare mode: host poses (retina then perception, 8 words each).
        let host_pose_words: Vec<u32> = if s5 && self.cmp_tick {
            let mut w: Vec<u32> = bytemuck::cast_slice(&pose_raw[..]).to_vec();
            w.extend_from_slice(bytemuck::cast_slice(&poses_percept[..n_prep]));
            w
        } else {
            Vec::new()
        };
        let mut host_race_in_words: Vec<u32> = Vec::new();
        drop(host_slots);
        // ── gputick S3: host inputs of the GPU action stage + physics records ─────
        let mut fused_phys: Vec<PhysicsStateGpu> = Vec::new();
        if fused {
            use universe::gpu::race_action::{KNOTS_PER_BEING, RaceActionGpu, RaceIn, RaceParams};
            use universe::config::iara::reverse_maneuver as revcfg;
            if self.race.is_none() {
                let cap = self.capacity;
                let bytes = (cap
                    * (std::mem::size_of::<universe::gpu::physics::PhysicsOutputGpu>()
                        + universe::gpu::retina_digest::EXTRA_OUT_STRIDE * 4
                        + std::mem::size_of::<universe::gpu::race_action::RaceOut>()
                        + 3 * 4
                        + 32
                        + std::mem::size_of::<universe::gpu::race_action::BodyOut>()
                        + 16
                        + universe::gpu::race_action::F64_STRIDE * 8)
                    + 8
                    + universe::gpu::race_action::F64_HEAD * 8) as u64;
                self.race = Some(RaceActionGpu::new(
                    self.device.clone(),
                    self.queue.clone(),
                    cap,
                    bytes,
                ));
            }
            // visao step B: the box hit bit (contact mask 16) needs the diagnostics outputs
            // of kernel C; they change no physics (energy/damage use `contact_metrics`).
            let contact = self.driving_diagnostics.is_some()
                || self.collect_contact_metrics
                || self.brain.lifetime_enabled()
                || self.obstacles.is_some();
            let mut inputs: Vec<RaceIn> = Vec::with_capacity(n);
            let mut knots: Vec<f32> = Vec::with_capacity(n * KNOTS_PER_BEING);
            fused_phys.reserve(n);
            for i in 0..n {
                let st = &states[i];
                // gputick S4: the life loop runs on the GPU (`race_body.wgsl` `race_life`);
                // no speculative alive gate any more.
                let alive_mask = 0u32;
                let rpm_frac = st.phys.current_rpm / st.phys.max_rpm.max(1.0);
                let rpm_high = rpm_frac > 0.9;
                let rpm_excess = if rpm_high {
                    ((rpm_frac - 0.9) / 0.1).min(1.5)
                } else {
                    0.0
                };
                inputs.push(RaceIn {
                    alive_mask,
                    prev_steer: st.prev_steer,
                    speed: race_speed.get(i).copied().unwrap_or(0.0),
                    rpm_excess,
                    rpm_high: rpm_high as u32,
                    wall_close: (st.dist_wall_f.min(st.dist_wall_l.min(st.dist_wall_r)) < 3.0)
                        as u32,
                    dano: st.dano,
                    shift_cooldown: st.shift_cooldown,
                    shift_up_prev: st.shift_up_prev,
                    shift_down_prev: st.shift_down_prev,
                    rpm: st.phys.current_rpm,
                    max_rpm1: st.phys.max_rpm.max(1.0),
                    rev_remaining: st.reverse_timer,
                    rev_lockout: st.post_reverse_lockout,
                    rev_failures: st.re_falhas as u32,
                    rev_since: st.re_desde_saida,
                    fwd_dist: race_fwd_dist.get(i).copied().unwrap_or(0.0),
                    stagnation: st.stagnation_ticks,
                    shift_timer: st.shift_timer_s,
                    shift_target: st.shift_target_rev,
                });
                let head = self.per_being_heads.get(i).unwrap_or(kan_knots);
                for row in head.iter() {
                    knots.extend_from_slice(row);
                }
                let mut s = st.phys;
                s.dt = dt;
                if contact {
                    s.config_flags |= universe::gpu::physics::CONTACT_DIAGNOSTICS_FLAG;
                }
                crate::honest_car::apply_physics_bits(&mut s.config_flags);
                fused_phys.push(s);
            }
            let off = |field: usize| (field / 4) as u32;
            let params = RaceParams {
                n_beings: n as u32,
                zero_bits: 0,
                intent_stride: if self.modular.is_some() {
                    4
                } else {
                    universe::gpu::brain::INTENT_DIM as u32
                },
                intent_has_shift: self.modular.is_none() as u32,
                slow_on: (self.modular.is_none() && !slow_ablated()) as u32,
                head_linear: motor_head_linear() as u32,
                arb_signed: throttle_arbitration_signed() as u32,
                reverse_v2: reverse_controller_v2() as u32,
                gearbox_mode: CAMBIO_MODO.load(Ordering::Relaxed),
                gear_ceiling: CAMBIO_TETO.load(Ordering::Relaxed),
                phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
                off_throttle: off(std::mem::offset_of!(PhysicsStateGpu, throttle)),
                off_brake: off(std::mem::offset_of!(PhysicsStateGpu, brake_cmd)),
                off_steer: off(std::mem::offset_of!(PhysicsStateGpu, steer)),
                off_gear: off(std::mem::offset_of!(PhysicsStateGpu, current_gear)),
                temporal_stride: universe::gpu::perception::TEMPORAL_STRIDE as u32,
                dt,
                steer_alpha: STEER_ALPHA.load(Ordering::Relaxed),
                slow_steer_auth: SLOW_STEER_AUTH.load(Ordering::Relaxed),
                damage_scale: DANO_ESCALA.load(Ordering::Relaxed),
                hip_zero: 0.0,
                wall_near_m: WALL_NEAR_M,
                rev_trigger_dist: revcfg::TRIGGER_DIST_M,
                rev_trigger_speed: revcfg::TRIGGER_SPEED_MAX_MS,
                // visao A2: in --manual-reverse mode this field carries the shift time.
                rev_min_duration: if manual_reverse() { reverse_shift_time() } else { revcfg::MIN_DURATION_S },
                rev_max_duration: revcfg::MAX_DURATION_S,
                rev_exit_clear: revcfg::EXIT_CLEAR_M,
                rev_post_lockout: revcfg::POST_LOCKOUT_S,
                // junto-fix R1: in this mode the automatic maneuver never runs; the field carries the
                // --reverse-deadzone (default 0) to the rbt branch of race_action.wgsl.
                rev_pedal: if crate::drive::reverse_by_throttle() { crate::drive::deadzone() } else { revcfg::PEDAL },
                rev_stag_ticks: revcfg::STAGNATION_TICKS,
                digest_stride: universe::gpu::retina_digest::EXTRA_OUT_STRIDE as u32,
                // visao: brain A reads its free L2 output 5, the modular brain out[3].
                manual_rev: if manual_reverse() {
                    1 + if self.modular.is_some() { 3 } else { MANUAL_REVERSE_INTENT as u32 }
                } else {
                    0
                },
                honest: crate::honest_car::race_bits(),
                step_thr: crate::honest_car::steps(dt)[0],
                step_steer: crate::honest_car::steps(dt)[1],
                step_brake: crate::honest_car::steps(dt)[2],
                off_vel: off(std::mem::offset_of!(PhysicsStateGpu, vel)),
                off_fwd: off(std::mem::offset_of!(PhysicsStateGpu, fwd)),
                _pad_k4a: 0,
                _pad_k4b: 0,
            };
            // carro: the shadow check recomputes the command from the same spline knots.
            if shadow_host_check() && crate::honest_car::actuators_on() {
                self.honest_knots = knots.clone();
            }
            self.race
                .as_mut()
                .unwrap()
                .upload(&params, &inputs, &knots);
            if s5 && self.cmp_tick {
                host_race_in_words = bytemuck::cast_slice(&inputs[..]).to_vec();
            }
            if !self.phys_gpu.write_input(&fused_phys) {
                return false;
            }
            // ── gputick S4: life loop, impact damage and the post-tick chain ──────
            use universe::gpu::race_action::{
                BodyIn, BodyParams, F64_HEAD, F64_STRIDE, RaceBodyGpu, f64head, f64slot,
            };
            if self.race_body.is_none() {
                self.race_body = Some(RaceBodyGpu::new(
                    self.device.clone(),
                    self.queue.clone(),
                    self.capacity,
                ));
            }
            let chain = self.chain_request.take();
            let mut body_in: Vec<BodyIn> = Vec::with_capacity(n);
            let mut f64s: Vec<f64> = vec![0.0; F64_HEAD + n * F64_STRIDE];
            f64s[f64head::WALL_DRAIN] = WALL_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
            f64s[f64head::STAG_DRAIN] = STAG_LIFE_DRAIN.load(Ordering::Relaxed) as f64;
            f64s[f64head::IMPACT_LIFE] = crate::honest_car::impact_life_per_j();
            f64s[f64head::FUEL_RATE] = crate::honest_car::fuel_rate_slot();
            if let Some(c) = chain.as_ref() {
                f64s[f64head::LIFE_CAP] = c.life_cap;
                f64s[f64head::HOLE_DRAIN] = c.hole_drain;
                f64s[f64head::GANHO] = c.ganho;
            }
            for i in 0..n {
                let st = &states[i];
                let fiacao = self.fiacao_custo.get(i.min(self.fiacao_custo.len().max(1) - 1));
                let sensor = self.sensor_cost.get(i.min(self.sensor_cost.len().max(1) - 1));
                let mut b = BodyIn {
                    flags: (fiacao.is_some() as u32) | ((sensor.is_some() as u32) << 1),
                    fiacao: fiacao.copied().unwrap_or(0.0),
                    sensor: sensor.copied().unwrap_or(0.0),
                    hole_cooldown: st.hole_cooldown_ticks,
                    ..Default::default()
                };
                let fb = F64_HEAD + i * F64_STRIDE;
                f64s[fb + f64slot::LIFE] = st.life_left;
                f64s[fb + f64slot::FUEL] = st.fuel;
                f64s[fb + f64slot::ENGINE_COST] = universe::gpu::body::fuel_load_scale(&st.phys);
                f64s[fb + f64slot::COLLISION] = st.collision_energy_j;
                f64s[fb + f64slot::FUEL_CAPACITY] = st.fuel_capacity;
                if let Some(c) = chain.as_ref() {
                    b.prog_prev = c.prog_prev[i];
                    b.checkpoint = c.checkpoint[i];
                    b.voltas = c.voltas[i];
                    f64s[fb + f64slot::PROG_ACUM] = c.prog_acum[i];
                    f64s[fb + f64slot::BEST] = c.best[i];
                    // gputick S5 chain extras (odometer, joy, centering).
                    b.pos_prev_x = c.pos_prev[i][0];
                    b.pos_prev_z = c.pos_prev[i][1];
                    f64s[fb + f64slot::DIST_ACUM] = c.dist_acum[i];
                }
                b.wp_near = st.wp_near as u32;
                b.joy_tick = st.joy_tick;
                b.joy_streak = st.joy_streak;
                f64s[fb + f64slot::CENTER_PROG] = st.center_prog;
                f64s[fb + f64slot::CAP_LOSS] = st.life_cap_loss;
                body_in.push(b);
            }
            let out_off = |field: usize| (field / 4) as u32;
            use universe::gpu::physics::PhysicsOutputGpu as Po;
            let (track, nwp, npor, ld, start, portal) = match chain.as_ref() {
                Some(c) => (
                    self.chain_track.clone(),
                    self.chain_n_waypoints,
                    self.chain_n_portals,
                    c.lap_dist,
                    self.chain_start_progress,
                    c.portal_mode,
                ),
                None => (Vec::new(), 0, 0, 1.0, 0.0, false),
            };
            let bparams = BodyParams {
                n_beings: n as u32,
                zero_bits: 0,
                phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
                off_throttle: off(std::mem::offset_of!(PhysicsStateGpu, throttle)),
                out_stride_words: (std::mem::size_of::<Po>() / 4) as u32,
                off_out_pos_x: out_off(std::mem::offset_of!(Po, pos)),
                off_out_pos_z: out_off(std::mem::offset_of!(Po, pos)) + 2,
                off_out_impulse: out_off(std::mem::offset_of!(Po, _pad_lat)),
                off_out_energy: out_off(std::mem::offset_of!(Po, _pad_eng)),
                digest_stride: universe::gpu::retina_digest::EXTRA_OUT_STRIDE as u32,
                fuel_on: FUEL_ON.load(Ordering::Relaxed) as u32,
                contact_metrics: self.collect_contact_metrics as u32,
                chain_on: chain.is_some() as u32,
                portal_mode: portal as u32,
                n_portals: npor,
                n_waypoints: nwp,
                off_arcs: 2 * nwp,
                off_portals: 3 * nwp,
                grid_size: self.grid_size_cpu,
                setor_paga: SETOR_PAGA.load(Ordering::Relaxed) as u32,
                refuel_laps: REFUEL_LAPS.load(Ordering::Relaxed),
                life_earn_on: (LIFE_EARN.load(Ordering::Relaxed) > 0.0) as u32,
                hole_cooldown_ticks: crate::survival::HOLE_DAMAGE_COOLDOWN_TICKS,
                n_checkpoints: N_CHECKPOINTS,
                custo_rpm: CUSTO_RPM.load(Ordering::Relaxed),
                wall_near_m: WALL_NEAR_M,
                damage_scale: DANO_ESCALA.load(Ordering::Relaxed),
                lap_dist: ld,
                start_progress: start,
                cell_size: self.cell_size_cpu,
                s5_yaw: s5 as u32,
                s5_chain: (s5 && chain.is_some()) as u32,
                centro_simetrico: chain.as_ref().is_some_and(|c| c.centro_simetrico) as u32,
                off_out_fwd: out_off(std::mem::offset_of!(Po, fwd)),
                off_out_lat: out_off(std::mem::offset_of!(Po, lat)),
                off_out_av_y: out_off(std::mem::offset_of!(Po, av_y)),
                dt,
                half_track: chain.as_ref().map_or(1.0, |c| c.half_track),
                honest_life: crate::honest_car::life_bits(),
                off_brake: off(std::mem::offset_of!(PhysicsStateGpu, brake_cmd)),
                off_brake_max: off(std::mem::offset_of!(PhysicsStateGpu, brake_torque_max)),
                off_out_drive: out_off(std::mem::offset_of!(Po, drive_torque_out)),
                _pad2: 0,
                _pad3: 0,
            };
            self.race_body
                .as_mut()
                .unwrap()
                .upload(&bparams, &body_in, &f64s, &track);
            self.chain_active = chain;
            if s5 {
                use universe::gpu::race_action::{RaceSenseGpu, SenseIn, SenseParams};
                if self.race_sense.is_none() {
                    self.race_sense = Some(RaceSenseGpu::new(
                        self.device.clone(),
                        self.queue.clone(),
                        self.capacity,
                    ));
                }
                let sin: Vec<SenseIn> = (0..n)
                    .map(|i| {
                        let h = self.sensor_curve_ranges.get(i).copied().unwrap_or([40.0, 70.0, 120.0]);
                        SenseIn {
                            joy_tick: states[i].joy_tick,
                            joy_streak: states[i].joy_streak,
                            edge6: states[i].edge_row6,
                            edge7: states[i].edge_row7,
                            h0: h[0],
                            h1: h[1],
                            h2: h[2],
                            _p0: 0,
                        }
                    })
                    .collect();
                let rl = &self.racing_line;
                let mut line: Vec<f32> = Vec::with_capacity(rl.points.len() * 5);
                for q in &rl.points {
                    line.push(q.x);
                    line.push(q.y);
                }
                for q in &rl.tangents {
                    line.push(q.x);
                    line.push(q.y);
                }
                line.extend_from_slice(&rl.arc);
                let po = |field: usize| (field / 4) as u32;
                use PhysicsStateGpu as Ps;
                let sp = SenseParams {
                    n_beings: n as u32,
                    phys_stride_words: (universe::gpu::physics::INPUT_WGSL_STRIDE / 4) as u32,
                    temporal_stride: universe::gpu::perception::TEMPORAL_STRIDE as u32,
                    grid_size: self.grid_size_cpu,
                    n_points: rl.points.len() as u32,
                    life_cap: life_cap().max(1) as u32,
                    body_on: body_channels_on() as u32,
                    fuel_tank_on: (FUEL_TANK.load(Ordering::Relaxed) > 0.0) as u32,
                    continuous: continuous_wall_probes() as u32,
                    zero_bits: 0,
                    g_mu_bits: (0.9f32 * 9.81f32).to_bits(),
                    vision_flags: vision_flags()
                        | if self.obstacles.as_ref().is_some_and(|o| !o.cfg.blind) {
                            universe::gpu::vision::FLAG_OBSTACLES
                        } else {
                            0
                        },
                    cell_size: self.cell_size_cpu,
                    half_width: rl.half_width.max(1.0),
                    total_len: rl.total_len,
                    line_half_width: rl.half_width,
                    off_pos: po(std::mem::offset_of!(Ps, pos)),
                    off_fwd: po(std::mem::offset_of!(Ps, fwd)),
                    off_lat: po(std::mem::offset_of!(Ps, lat)),
                    off_vel: po(std::mem::offset_of!(Ps, vel)),
                    off_av_y: po(std::mem::offset_of!(Ps, av_y)),
                    off_wheels: po(std::mem::offset_of!(Ps, wheels)),
                    off_rpm: po(std::mem::offset_of!(Ps, current_rpm)),
                    off_max_rpm: po(std::mem::offset_of!(Ps, max_rpm)),
                    off_gear: po(std::mem::offset_of!(Ps, current_gear)),
                    off_steer: po(std::mem::offset_of!(Ps, steer)),
                    off_brake: po(std::mem::offset_of!(Ps, brake_cmd)),
                    off_engine_temp: po(std::mem::offset_of!(Ps, engine_temp)),
                    strain_on: crate::honest_car::engine_strain_on() as u32,
                    off_drive: po(std::mem::offset_of!(Ps, drive_torque_out)),
                    off_brake_max: po(std::mem::offset_of!(Ps, brake_torque_max)),
                    _ps: 0,
                };
                self.race_sense.as_mut().unwrap().upload(&sp, &sin, &line);
            }
        }
        // visao: vision rows on the host. A tick without the GPU sensor pass uploads them;
        // a compare tick keeps them to check the GPU rows bit for bit after the readback.
        self.vision_host_rows.clear();
        if vision_flags() != 0 {
            if self.vision.is_none() {
                self.vision = Some(universe::gpu::vision::VisionGpu::new(
                    self.device.clone(),
                    self.queue.clone(),
                    self.capacity,
                ));
            }
            if !s5 || self.cmp_tick {
                let gs = self.grid_size_cpu as usize;
                let cs = self.cell_size_cpu;
                for (i, st) in states.iter().take(n).enumerate() {
                    let p = &st.phys;
                    let row = crate::wall_probes::vision_row(
                        &self.grid_cpu,
                        gs,
                        cs,
                        [p.pos[0], p.pos[2]],
                        [p.fwd[0], p.fwd[2]],
                        [p.vel[0], p.vel[2]],
                        p.current_gear,
                        sensed_box(&self.obstacles, i),
                        [p.wheels[0][1], p.wheels[2][1], p.wheels[4][1], p.wheels[6][1]],
                        crate::drive::reverse_by_throttle().then_some(st.shift_target_rev == 1),
                    );
                    let mut row = row;
                    row[universe::gpu::vision::IDLE_SLOT] = idle_frac(&self.idle, i);
                    row[universe::gpu::vision::NOPROG_SLOT] = noprog_frac(&self.noprog, i);
                    self.vision_host_rows.extend_from_slice(&row);
                }
                if !s5 {
                    self.vision.as_ref().unwrap().upload_rows(&self.vision_host_rows);
                }
            }
            // junto-fix #317: the idle clock is a host value; on a tick whose rows the GPU
            // sensor pass computes, its slot is uploaded alone (the pass never writes it).
            if s5 && crate::idle::idle_on() {
                let f: Vec<f32> = (0..n).map(|i| idle_frac(&self.idle, i)).collect();
                self.vision.as_ref().unwrap().upload_slot(universe::gpu::vision::IDLE_SLOT, &f);
            }
            if s5 && crate::idle::noprog_on() {
                let f: Vec<f32> = (0..n).map(|i| noprog_frac(&self.noprog, i)).collect();
                self.vision.as_ref().unwrap().upload_slot(universe::gpu::vision::NOPROG_SLOT, &f);
            }
        }
        if let Some((w, every)) = self.vision_dump.as_mut() {
            if tick_idx % (*every).max(1) == 0 {
                use std::io::Write;
                use universe::gpu::vision as v;
                let gs = self.grid_size_cpu as usize;
                let cs = self.cell_size_cpu;
                for (i, st) in states.iter().take(n).enumerate() {
                    let p = &st.phys;
                    let row = crate::wall_probes::vision_row(
                        &self.grid_cpu,
                        gs,
                        cs,
                        [p.pos[0], p.pos[2]],
                        [p.fwd[0], p.fwd[2]],
                        [p.vel[0], p.vel[2]],
                        p.current_gear,
                        sensed_box(&self.obstacles, i),
                        [p.wheels[0][1], p.wheels[2][1], p.wheels[4][1], p.wheels[6][1]],
                        crate::drive::reverse_by_throttle().then_some(st.shift_target_rev == 1),
                    );
                    let mut line = format!(
                        "{tick_idx},{i},{},{:.3},{:.3},{:.4},{},{},{:.3}",
                        (st.life_left > 0.0) as u8,
                        p.pos[0],
                        p.pos[2],
                        row[v::VLONG_SLOT],
                        p.current_gear,
                        row[v::DIR_SLOT] as u8,
                        st.dist_wall_f,
                    );
                    for (k, d) in row.iter().enumerate().take(v::N_RAYS) {
                        line.push_str(&format!(",{d:.3}"));
                        let _ = k;
                    }
                    for (k, d) in row.iter().enumerate().take(v::N_RAYS) {
                        line.push_str(&format!(",{}", v::log_code(*d, v::ray_horizon(k))));
                    }
                    let _ = writeln!(w, "{line}");
                }
            }
        }
        // gputick S1: the wave copy into the perception staging buffer is only
        // needed on ticks where `read_after_submit` maps it.
        self.percept
            .set_wave_readback(AUDITAR.load(Ordering::Relaxed) || self.wave_writer.is_some());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("evolve-tick"),
            });
        if prints_this_tick {
            if let Some(t) = self.timer.as_mut() {
                t.begin_frame();
            }
        }
        // gpuloop (`--kernel-profile` only): GPU span of the whole command buffer.
        self.prof_span = if prints_this_tick {
            self.timer.as_mut().and_then(|t| t.mark_begin(&mut enc, "span.gpu_command_buffer"))
        } else {
            None
        };
        // gpuloop (`--kernel-profile` only): the passes before the retina were outside every
        // label (scatter, `race_sense`, reverse); one label so the profile accounts for them.
        let t_sense = if prints_this_tick {
            self.timer.as_mut().and_then(|t| t.mark_begin(&mut enc, "sense+reverse"))
        } else {
            None
        };
        // Host slots → buf_temporal, before any pass that reads the temporal state.
        self.percept
            .encode_host_scatter(&mut enc, &self.device, if s5 { 0 } else { n });
        if s5 {
            let sb = universe::gpu::race_action::SenseBindings {
                phys: self.phys_gpu.input_buffer(),
                grid: &self.buf_grid,
                f64s: &self.race_body.as_ref().unwrap().buf_f64,
                race_in: self.race.as_ref().unwrap().in_buffer(),
                temporal: self.percept.temporal_buffer(),
                poses_retina: &self.buf_poses_retina,
                poses_percept: self.percept.poses_buffer(),
                vision: self.vision.as_ref().map(|v| &v.buf_vision),
                obst: Some(self.phys_gpu.obstacle_buffer()),
            };
            self.race_sense.as_mut().unwrap().encode(&mut enc, n, &sb);
        }
        if fused {
            // Reverse state machine: after the scatter (it overwrites slot 32), before
            // the temporal perception pass that reads it.
            let bindings = universe::gpu::race_action::RaceBindings {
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
                .encode_reverse(&mut enc, n, &bindings);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_sense);
        }

        // Retina.
        let mut pitches_arr = [[0.0f32; 4]; 4];
        for row in 0..RETINA_ROWS {
            pitches_arr[row / 4][row % 4] = pitch(row);
        }
        let retina_params = RetinaParamsGpu {
            grid_size: self.grid_size,
            n_beings: n as u32,
            cell_size: self.cell_size,
            fov_half: (universe::visao::fov_deg() / 2.0).to_radians(),
            pitches: pitches_arr,
            // `--retina-beings` (docs/RETINA-BEINGS.md §2, `statics::RETINA_BEINGS_ON`):
            // off by default, so a run that does not ask for it takes exactly the DDA-only
            // path the kernel had before this field existed.
            beings_on: retina_beings_on() as u32,
            _pad0: universe::visao::road_view_enabled() as u32,
            // visao step B: the retina sees this car's obstacle box.
            _pad1: self.obstacles.as_ref().is_some_and(|o| !o.cfg.blind) as u32,
            _pad2: 0,
        };
        // gputick S1: uniform + bind group rebuilt when the params bytes or any bound
        // buffer change.
        let rp_key: Vec<u8> = bytemuck::bytes_of(&retina_params).to_vec();
        let rp_bufs = [
            self.buf_grid.clone(),
            self.buf_poses_retina.clone(),
            self.buf_retina_out.clone(),
            self.phys_gpu.obstacle_buffer().clone(),
        ];
        let rp_hit =
            matches!(&self.retina_bg_cache, Some((k, b, _)) if *k == rp_key && *b == rp_bufs);
        if let Some(t) = t_prep_encoder_setup {
            cpu_phases.push(("prep.encoder_setup", t.elapsed().as_secs_f32() * 1000.0));
        }
        if let (Some(t0), true) = (tick_t0, prints_this_tick) {
            // Everything before the first GPU call: per-being Rust loops building the
            // sensory extras, plus their uploads. Split out from `cpu.record` because
            // "the CPU spends 7 ms recording commands" and "the CPU spends 7 ms
            // computing per-being inputs" call for opposite fixes.
            cpu_phases.push(("rec.cpu_prep", t0.elapsed().as_secs_f32() * 1000.0));
        }
        let t_rec_gpu = prints_this_tick.then(std::time::Instant::now);
        if !rp_hit {
        let buf_rp = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("evolve-rp"),
                contents: bytemuck::bytes_of(&retina_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout_retina,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf_rp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.buf_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.buf_poses_retina.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.buf_retina_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.phys_gpu.obstacle_buffer().as_entire_binding(),
                },
            ],
        });
        self.retina_bg_cache = Some((rp_key, rp_bufs, bg));
        }
        let bg_retina = self.retina_bg_cache.as_ref().unwrap().2.clone();

        // Bracketed with `mark_begin`/`mark_end` rather than `scope`: `write_timestamp`
        // is called from here, where `&mut enc` is already in hand, instead of inside
        // `begin_compute_pass` — see `timing.rs` for why (this label also folds in
        // `copy_retina_prev`'s buffer copy, which runs just before the pass).
        let t_retina = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "retina"))
        } else {
            None
        };
        self.percept
            .copy_retina_prev(&mut enc, &self.buf_retina_out);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("evolve-retina-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_retina);
            pass.set_bind_group(0, &bg_retina, &[]);
            let total = (n * RETINA_TOTAL) as u32;
            pass.dispatch_workgroups(total.div_ceil(64), 1, 1);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_retina);
        }

        let visual_sample = self.visual_telemetry.as_mut().and_then(|t| t.sample_tick());
        let visual_alive: Vec<bool> = if visual_sample.is_some() {
            states.iter().map(|s| s.life_left > 0.0).collect()
        } else {
            Vec::new()
        };
        if visual_sample.is_some() {
            self.visual_telemetry.as_ref().unwrap().gpu.dispatch(
                &self.device,
                &mut enc,
                &self.buf_retina_out,
                &self.buf_poses_retina,
                n,
            );
        }

        // Percepção.
        let t_percept = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "perception"))
        } else {
            None
        };
        if s5 {
            // gputick S5: poses already written by `race_sense`.
            self.percept
                .bind_and_dispatch_gpu_poses(&mut enc, &self.device, n, &self.buf_retina_out);
        } else {
            self.percept.bind_and_dispatch(
                &mut enc,
                &self.device,
                &self.queue,
                &poses_percept[..n],
                &self.buf_retina_out,
            );
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_percept);
        }

        // CfC de percepção + min_wall_ahead + edge_row6/7 — TUDO na GPU agora.
        //
        // Roda DEPOIS de `percept.bind_and_dispatch` (que zera `buf_output` antes de
        // escrever os canais espaciais/temporais) porque este kernel escreve ch192-207
        // no MESMO `buf_output` via atomicOr — escrever antes do clear perderia esses
        // canais. Roda ANTES do cérebro, para que `brain.bind_and_dispatch` já veja
        // ch192-207 preenchidos. Substitui o antigo readback de 340 KB/tick (retina
        // inteira) + laço Rust — ver `gpu::retina_digest` para o antes/depois completo.
        let t_digest = if prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "retina_digest"))
        } else {
            None
        };
        let extra_bytes = self.retina_digest.bind_and_dispatch(
            &mut enc,
            &self.device,
            &self.queue,
            n,
            &self.buf_retina_out,
            self.percept.buf_output(),
        );
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_digest);
        }
        // visao: the vision channels overwrite their bytes after every other writer of
        // the wave (perception trio, digest) and before every reader (brains, gathers).
        let vflags = vision_flags();
        if vflags != 0 {
            let wave = self.percept.buf_output().clone();
            self.vision.as_mut().unwrap().encode_publish(&mut enc, n, vflags, &wave);
            self.percept.encode_wave_readback(&mut enc, n);
        }

        if let (Some(organism), Some(taxi)) = (&self.organism, &self.taxi) {
            taxi.encode_senses(
                &self.device,
                &mut enc,
                &organism.buf_state,
                self.phys_gpu.input_buffer(),
                self.percept.buf_output(),
                n,
            );
        }

        // ── FLY MAP (docs/FLY-MAP-BRAIN.md §4) ─────────────────────────────────
        //
        // Runs HERE for the same reason the slow brain's gather does: the sensory wave it
        // reads (`percept.buf_output()`) is only complete after `perception` and
        // `retina_digest` have written it, and it has to be read before this encoder is
        // submitted. It neither reads nor writes anything the fast brain touches, so the
        // two are independent within the encoder; the order between them is not
        // load-bearing, unlike the three orderings listed in `src/gpu/CLAUDE.md`.
        //
        // With `--fly-map` absent this is `None` and nothing at all is recorded.
        let fly_backend = BrainBackend::from_options(self.fly.as_ref(), self.fly_spiking.as_ref());
        if !matches!(fly_backend, BrainBackend::LegacyHybrid) {
            let t_fly = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut enc, "fly_map"))
            } else {
                None
            };
            if let Some(fly) = self.fly_spiking.as_ref() {
                // The retina is already resident in `buf_retina_out`; K1/K2/K3 remain
                // in this encoder so no CPU round trip occurs between perception and
                // the spiking readout. Motion mode is available to callers that bind
                // temporal contrast; the CLI currently selects photoreceptor mode.
                if trace_sample {
                    fly.set_debug_being(self.spiking_trace_being);
                }
            }
            fly_backend.dispatch(
                &mut enc,
                n,
                universe::brain_interface::SensorView {
                    perception_wave: self.percept.buf_output(),
                    retina: &self.buf_retina_out,
                },
                universe::fly_map::eye_on(),
                dt,
                tick_idx as u64,
            );
            if trace_sample {
                if let Some(fly) = self.fly_spiking.as_ref() {
                    fly.set_debug_being(self.spiking_trace_being);
                    fly.record_debug_snapshot(&mut enc, n);
                }
            }
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut enc, t_fly);
            }
        }

        // Cérebro rápido — só dispara a cada `brain_skip` ticks.
        //
        // A percepção e a física continuam a 64 Hz: o que muda é a frequência de DECISÃO,
        // não a do mundo. Nos ticks pulados o ser age com a última intenção, exatamente
        // como um organismo cuja via motora é mais lenta que a sensorial.
        self.brain_tick = self.brain_tick.wrapping_add(1);
        // Dispara também quando ainda NÃO existe intenção anterior utilizável.
        //
        // Sem esta condição, com skip>1 os primeiros ticks devolviam `intents` vazio, a
        // guarda `intents.len() != n` abortava o tick e a geração inteira morria: medido
        // com skip=4 → 0 m, 100% de mortalidade, 0,0 s. Sem a guarda, teria sido pior —
        // o número sairia bonitinho e eu concluiria que "skip alto faz o modelo morrer",
        // quando o que morre é a execução.
        let brain_fires = !self.brain_control_direct
            && (self.brain_skip <= 1
                || self.last_intents.len() != n
                || (self.brain_tick % self.brain_skip) == 0);
        let diagnostic_sample = self
            .driving_diagnostics
            .as_ref()
            .is_some_and(|diagnostics| diagnostics.sampling(tick_idx));
        let fresh_neural_sample = diagnostic_sample && brain_fires;
        let observed_being =
            fresh_neural_sample.then(|| self.driving_diagnostics.as_ref().unwrap().selected);
        self.brain.set_observed_being(observed_being);
        if self.organism.is_none() && self.brain.lifetime_enabled() {
            self.lifetime_reward_ticks += 1;
            for (i, state) in states[..n].iter().enumerate() {
                let pain = state.phys.contact_diagnostics().energy_loss_j / 10_000.0;
                self.lifetime_reward_sum[i] += (state.learning_reward - pain).clamp(-1.0, 1.0);
            }
        }
        if brain_fires && self.modular.is_some() {
            let t_mod = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut enc, "modular"))
            } else {
                None
            };
            self.modular
                .as_ref()
                .unwrap()
                .encode(&mut enc, self.percept.buf_output(), n);
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut enc, t_mod);
            }
        }
        if brain_fires && self.modular.is_none() {
            // No bracket recorded when `brain_fires` is false — an absent label reads
            // as "did not fire this tick" instead of a misleading 0.000 ms.
            let t_brain = if prints_this_tick {
                self.timer
                    .as_mut()
                    .and_then(|t| t.mark_begin(&mut enc, "brain"))
            } else {
                None
            };
            if self.erase_fast_memory {
                self.brain.clear_fast_memory(&mut enc, n);
            }
            if let (Some(body), Some(feedback)) = (&self.organism, &self.organism_feedback) {
                feedback.encode(
                    &self.device,
                    &mut enc,
                    &body.buf_state,
                    self.brain.lifetime_buffer(),
                    n,
                    self.feedback_mode,
                );
            } else if self.brain.lifetime_enabled() {
                let feedback: Vec<[f32; 4]> = states[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, state)| {
                        let reward =
                            self.lifetime_reward_sum[i] / self.lifetime_reward_ticks.max(1) as f32;
                        [
                            reward,
                            (state.fuel / state.fuel_capacity.max(1e-9)).clamp(0.0, 1.0) as f32,
                            if state.life_left > 0.0 { 1.0 } else { 0.0 },
                            0.0,
                        ]
                    })
                    .collect();
                self.brain.set_lifetime_feedback(&feedback);
                self.lifetime_reward_sum.fill(0.0);
                self.lifetime_reward_ticks = 0;
            }
            self.brain.set_world_tick(tick_idx as u32);
            // gputick S1: persistent uniform + cached bind group (one brain dispatch
            // per submitted encoder on this path).
            self.brain
                .bind_and_dispatch_persistent(&mut enc, n, dt, self.percept.buf_output());
            if let Some(t) = self.timer.as_mut() {
                t.mark_end(&mut enc, t_brain);
            }
        }

        // Cérebro lento — colhe 48 canais da onda que já está na GPU e roda.
        // Encadeado no MESMO encoder: nenhum readback intermediário, nenhuma volta à CPU.
        let legacy_slow = !self.brain_control_direct && self.modular.is_none();
        let t_slow_gather = if legacy_slow && prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "slow.gather"))
        } else {
            None
        };
        if legacy_slow {
            self.slow
                .dispatch_gather(&mut enc, self.percept.buf_output(), n);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_slow_gather);
        }
        let t_slow = if legacy_slow && prints_this_tick {
            self.timer
                .as_mut()
                .and_then(|t| t.mark_begin(&mut enc, "slow"))
        } else {
            None
        };
        if legacy_slow {
            self.slow.dispatch(&mut enc, n, dt);
        }
        if let Some(t) = self.timer.as_mut() {
            t.mark_end(&mut enc, t_slow);
        }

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
            // The modular dispatch was encoded above in this same encoder, so the copy
            // holds the layer state its motor read on this tick.
            if let (true, Some(modular)) = (fresh_neural_sample, self.modular.as_ref()) {
                self.driving_diagnostics
                    .as_ref()
                    .unwrap()
                    .record_modular_state(&mut enc, modular);
            }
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
                    total_gpu_ms = soma;
                }
            }
        }

        // Leitura do intent.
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
        let mut intents = if self.brain_control_direct {
            vec![[0.0f32; 96]; n]
        } else if brain_fires && self.modular.is_some() {
            let cmds = mod_read
                .map(|ticket| self.modular.as_ref().unwrap().collect_read(n, ticket))
                .unwrap_or_default();
            let v: Vec<[f32; 96]> = cmds
                .iter()
                .map(|c| {
                    let mut row = [0.0f32; 96];
                    row[..3].copy_from_slice(&c[..3]);
                    // visao: the reverse command (out[3], 0 without the reverse row)
                    // lands where the host rule reads it; never in the shift slots 3/4.
                    if manual_reverse() {
                        row[MANUAL_REVERSE_INTENT] = c[3];
                    }
                    row
                })
                .collect();
            if v.len() == n {
                self.last_intents = v.clone();
            }
            v
        } else if brain_fires {
            let v = intent_read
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
            return false;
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
            slow_read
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
        let fly_cmd = if !matches!(fly_backend, BrainBackend::LegacyHybrid) {
            let commands = fly_backend.read_commands_after_submit(n);
            if let Err(error) = brain_backend::validate_commands(&commands, n) {
                eprintln!("[brain-control] {error}; invalidating the run before physics");
                return false;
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
            let extra = digest_read
                .map(|ticket| self.retina_digest.collect_read(n, extra_bytes, ticket))
                .unwrap_or_default();
            if extra.len() != n {
                eprintln!(
                    "[retina-digest] readback returned {} of {n} beings; invalidating the run",
                    extra.len()
                );
                return false;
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
            return false;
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
        let t_asm = prints_this_tick.then(std::time::Instant::now);
        let diagnostic_being =
            diagnostic_sample.then(|| self.driving_diagnostics.as_ref().unwrap().selected);
        let mut selected_motor_trace: Option<MotorTrace> = None;
        // MARCA-ORDEM-FISICA (lida pelo teste piloto_entra_antes_da_fisica)
        // junto7 round 2: the command (after the head, before the actuators) per car, for the
        // abuse rule of the next tick; a dead car commands (0, brake 1) like on the GPU.
        let mut host_cmd: Vec<[f32; 2]> = vec![[0.0, 1.0]; n];
        let mut phys_states: Vec<PhysicsStateGpu> = (0..n)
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
                    // carro: the dead car's pedals move like any other (actuator stage).
                    if crate::honest_car::actuators_on() {
                        let p = &states[i].phys;
                        let single = crate::honest_car::single_pedal();
                        let (tt, tb) = if single { crate::honest_car::single_pedal_targets(0.0, 1.0) } else { (0.0, 1.0) };
                        let o = crate::honest_car::actuate(
                            [p.throttle, p.steer, p.brake_cmd],
                            [tt, 0.0, tb],
                            crate::honest_car::steps(dt),
                            single,
                        );
                        (s.throttle, s.steer, s.brake_cmd) = (o[0], o[1], o[2]);
                    }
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
                // carro C3 (#312): one signed pedal on row 0; its negative half is the
                // brake at every speed (no low-speed gate); row 2 is not read.
                let m_brake = if crate::honest_car::single_pedal() {
                    if let Some(t) = motor_trace.as_mut() {
                        t.brake_suppression = crate::native_action::BrakeSuppression::SinglePedal;
                        t.after_modulation[2] = crate::honest_car::signed_pedal(mapped.after_head[0]).1;
                    }
                    crate::honest_car::signed_pedal(mapped.after_head[0]).1
                } else if crate::honest_car::brake_to_zero() {
                    // #313: the brake works at every speed (no 2 m/s gate).
                    let bb = mapped.after_modulation[2];
                    if bb <= 0.0 {
                        0.0
                    } else {
                        if let Some(t) = motor_trace.as_mut() {
                            t.brake_suppression = crate::native_action::BrakeSuppression::None;
                        }
                        bb
                    }
                } else {
                    mapped.command.brake
                };

                let gear_in = s.current_gear; // junto-fix F3
                if manual_reverse() {
                    // visao --manual-reverse (host reference of race_action.wgsl): the
                    // brain's pedals and wheel, the reverse gear from its command.
                    s.throttle = mapped.command.throttle;
                    s.steer = mapped.command.steer;
                    s.brake_cmd = m_brake;
                    // junto-fix R1: the signed throttle is the direction request (drive.rs;
                    // race_action.wgsl, same expression and comparisons).
                    let rbt = crate::drive::reverse_by_throttle();
                    let sp = mapped.after_head[0] + mapped.slow_output[0] * 0.5 + mapped.hip_bias[0];
                    let (g, t, tg) = if rbt {
                        crate::drive::rbt_step(
                            s.current_gear,
                            states[i].shift_timer_s,
                            states[i].shift_target_rev,
                            speed_now,
                            sp,
                            crate::drive::deadzone(),
                            reverse_shift_time(),
                            dt,
                        )
                    } else {
                        manual_reverse_step(
                            s.current_gear,
                            states[i].shift_timer_s,
                            states[i].shift_target_rev,
                            speed_now,
                            intent[MANUAL_REVERSE_INTENT],
                            reverse_shift_time(),
                            dt,
                        )
                    };
                    if rbt && g == 0 {
                        let cap = 1.0 - mapped.slow_output[1].max(0.0) * 0.8;
                        s.throttle = crate::drive::throttle(sp, 0, cap);
                    }
                    s.current_gear = g;
                    states[i].shift_timer_s = t;
                    states[i].shift_target_rev = tg;
                } else if is_reversing {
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
                    s.brake_cmd = m_brake;
                    override_cause = OverrideCause::PostReverseLockout;
                    if s.current_gear <= 1 {
                        s.current_gear = 2;
                    }
                } else {
                    // Normal mode: full neural intent. NO crutches.
                    s.throttle = mapped.command.throttle;
                    s.steer = mapped.command.steer;
                    s.brake_cmd = m_brake;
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
                // junto-fix F3 (race_action.wgsl, same rule): forward (re)engaged from neutral or
                // reverse takes the gear of the speed under the road box.
                if crate::drive::gearbox_road() && s.current_gear == 2 && gear_in <= 1 {
                    s.current_gear = crate::drive::engage_gear(crate::drive::engage_speed(s.vel, s.fwd, speed_now), CAMBIO_TETO.load(Ordering::Relaxed)); // K4
                }
                // ── D4: HIDDEN DAMAGE (see DANO_ESCALA in statics.rs) ─────────────
                // Accumulates from high revs and walls; degrades throttle and steering. Applied
                // AFTER the command branches (affects what reaches the physics, including in
                // reverse) and BEFORE the gearbox (the RPM reading doesn't change in the same
                // tick).
                let dano_escala = DANO_ESCALA.load(Ordering::Relaxed);
                if self.organism.is_none()
                    && dano_escala > 0.0
                    && states[i].life_left > 0.0
                    && !crate::honest_car::no_control_damage()
                {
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
                // ── carro: one pedal axis and physical actuators (host reference of
                // race_action.wgsl; the brain's command is the target) ───────────────
                if crate::honest_car::actuators_on() {
                    host_cmd[i] = [s.throttle, s.brake_cmd];
                    let p = &states[i].phys;
                    let single = crate::honest_car::single_pedal();
                    let (tt, tb) = if single {
                        crate::honest_car::single_pedal_targets(s.throttle, s.brake_cmd)
                    } else {
                        (s.throttle, s.brake_cmd)
                    };
                    let prev = [p.throttle, p.steer, p.brake_cmd];
                    let tgt = [tt, s.steer, tb];
                    let o = crate::honest_car::actuate(prev, tgt, crate::honest_car::steps(dt), single);
                    (s.throttle, s.steer, s.brake_cmd) = (o[0], o[1], o[2]);
                    if let Some(trace) = motor_trace.as_mut() {
                        trace.actuator = Some(crate::native_action::ActuatorTrace {
                            pedal_mode: if single { "signed_single_pedal" } else { "two_pedals" },
                            pedal_command: if single { trace.after_head[0] } else { tt - tb },
                            previous: prev,
                            target: tgt,
                            applied: o,
                        });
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
                if modo_cambio > 0 && !is_reversing && !(manual_reverse() && s.current_gear <= 1) {
                    let rpm = states[i].phys.current_rpm;
                    let max_rpm = states[i].phys.max_rpm.max(1.0);
                    // Clutch engaged ≈ gear ≥2 and v > 3.5 m/s. Bevy uses wheel_rpm>1200,
                    // which at gear 2 (ratio 12) is v > 3.33 — same-order approximation.
                    let engaged = s.current_gear >= 2 && speed_now > 3.5;
                    states[i].shift_cooldown = (states[i].shift_cooldown - dt).max(0.0);
                    if states[i].shift_cooldown <= 0.0 {
                        let mut req: i32 = 0;
                        let teto = CAMBIO_TETO.load(Ordering::Relaxed);
                        if crate::drive::gearbox_road() {
                            // junto-fix R2: by speed with hysteresis (race_action.wgsl road branch).
                            req = crate::drive::road_request(s.current_gear, speed_now, teto);
                        } else if engaged && rpm > max_rpm * 0.85 && s.current_gear < teto {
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
        if crate::abuse::on() {
            self.abuse_cmd = host_cmd;
        }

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
        // visao step B: the box hit bit (contact mask 16) needs the diagnostics outputs.
        if self.driving_diagnostics.is_some()
            || self.collect_contact_metrics
            || self.brain.lifetime_enabled()
            || self.obstacles.is_some()
        {
            for state in &mut phys_states {
                state.config_flags |= universe::gpu::physics::CONTACT_DIAGNOSTICS_FLAG;
            }
        }
        if self.organism.is_none() {
            for state in &mut phys_states {
                crate::honest_car::apply_physics_bits(&mut state.config_flags);
            }
        }
        let obst_cmds: Vec<[f32; 3]> = if self.obstacles.is_some() {
            phys_states.iter().map(|s| [s.throttle, s.steer, s.brake_cmd]).collect()
        } else {
            Vec::new()
        };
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
        // visao step B (two-submission path): this tick's command and box contact for the
        // obstacle metrics (the fused path does the same in `finish_fused_tick`).
        if let Some(o) = self.obstacles.as_mut() {
            for i in 0..n.min(o.feedback.len()).min(obst_cmds.len()) {
                o.feedback[i].cmd = obst_cmds[i];
                o.feedback[i].box_contact = phys_states[i].contact_diagnostics().contact_mask & 16 != 0;
            }
        }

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
        // carro (actuator stage on): ch120 = the applied throttle (ch121/122 = applied steer
        // and brake), where the pedal actually is, instead of the brain's own command echo.
        let mem0: Vec<f32> = if crate::honest_car::pedal_sense_on() {
            (0..n).map(|i| states[i].phys.throttle.clamp(0.0, 1.0)).collect()
        } else {
            (0..n).map(|i| intents[i][0].clamp(0.0, 1.0)).collect()
        };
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
        let fonte = include_str!("context.rs");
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
    /// carro `--damage-kills`: damage read by the life loop (never stored back).
    dano: f32,
    life_left: f64,
    fuel: f64,
    wall_ticks: u32,
    ticks_alive: u32,
}

impl LifeView {
    fn of(s: &BeingState) -> Self {
        Self {
            dano: s.dano,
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
    /// carro: life capacity lost for good after the chain (`--no-life-regen`).
    pub cap_loss: Vec<f64>,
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

/// gputick S4b shadow check: a GPU value that differs from the host recomputation in any bit
/// ends the run, naming tick, car and quantity.
/// True when `--shadow-inject` targets this comparison (tick, car, shadow name).
pub(crate) fn shadow_inject_hits(tick: usize, car: usize, what: &str) -> bool {
    if let Some((q, t, c)) = shadow_inject().as_ref() {
        let target = match q.as_str() {
            "life" => "life_after_loop",
            "fuel" => "fuel_after_loop",
            "impact" => "dano",
            other => other,
        };
        return *t == tick && *c == car && target == what;
    }
    false
}

/// Tick at which `--shadow-inject` is set (forces the sampled sensor comparison that tick).
fn shadow_inject_tick() -> Option<usize> {
    shadow_inject().map(|(_, t, _)| t)
}

pub(crate) fn shadow_eq(tick: usize, car: usize, what: &str, gpu: u64, host: u64) {
    // Positive control (`--shadow-inject`): flip the lowest bit of one GPU value.
    let mut gpu = gpu;
    if shadow_inject_hits(tick, car, what) {
        gpu ^= 1;
    }
    if gpu != host {
        eprintln!(
            "[shadow] MISMATCH tick {tick} car {car} {what}: gpu bits {gpu:#x} host bits {host:#x}"
        );
        crate::batch::exit(1);
    }
}

/// gputick S5 `--sense-compare`: GPU vs host value statistics for one sensor family.
#[derive(Clone, Copy, Debug, Default)]
pub struct SenseStat {
    pub count: u64,
    pub max_abs: f64,
    /// max |g−h| / max(|h|, |g|, 1e-6)
    pub max_rel: f64,
    /// values whose bits differ
    pub mismatches: u64,
    /// largest distance in units in the last place (f32 values; f64 values count 0/1)
    pub max_ulp: u64,
}

/// f32 bits mapped to a monotonic integer (for ulp distances).
fn ordered32(b: u32) -> i64 {
    if b >> 31 == 1 { -((b & 0x7fff_ffff) as i64) } else { b as i64 }
}

impl SenseStat {
    fn add(&mut self, gpu: f32, host: f32) -> bool {
        let (g, h) = (gpu as f64, host as f64);
        let d = (g - h).abs();
        let rel = d / h.abs().max(g.abs()).max(1e-6);
        self.count += 1;
        self.max_abs = self.max_abs.max(d);
        self.max_rel = self.max_rel.max(rel);
        let ulp = (ordered32(gpu.to_bits()) - ordered32(host.to_bits())).unsigned_abs();
        self.max_ulp = self.max_ulp.max(ulp);
        let differs = gpu.to_bits() != host.to_bits();
        self.mismatches += differs as u64;
        differs
    }
    fn add64(&mut self, gpu: f64, host: f64) -> bool {
        self.count += 1;
        let d = (gpu - host).abs();
        self.max_abs = self.max_abs.max(d);
        self.max_rel = self.max_rel.max(d / host.abs().max(gpu.abs()).max(1e-12));
        let differs = gpu.to_bits() != host.to_bits();
        self.mismatches += differs as u64;
        self.max_ulp = self.max_ulp.max(differs as u64);
        differs
    }
}

/// gputick S5c (review M3): the failure rule of `--sense-compare`, per family.
/// Returns the largest allowed ulp distance (0 = bit-identical). gputick S5d (review L4):
/// every family is bit-identical since the glibc ports, so the rule is 0 everywhere.
fn sense_rule(_family: &str) -> u64 {
    0
}

impl GpuCtx {
    /// gputick S4b (review M2/L3): one-line proof of which path the ticks took.
    pub fn path_line(&self) -> String {
        format!(
            "fused_ticks={} gpu_chain_ticks={} gpu_sensor_ticks={} old_path_ticks={} denormal_fallbacks={} sense_compares={} f64_ok={} {}{}{}",
            self.path_fused, self.path_chain, self.path_sensors, self.path_old, self.path_denormal, self.path_sense_cmp, self.f64_ok,
            crate::libm_probe::summary(),
            if vision_flags() != 0 || self.manual_gear_compared > 0 || self.obstacles.is_some() {
                format!(
                    " vision_fan_compared={} vision_bytes_compared={} vision_box_compared={} obstacle_contacts_checked={} manual_gear_compared={}",
                    self.vision_fan_compared, self.vision_bytes_compared, self.vision_box_compared, self.obstacle_contacts_checked, self.manual_gear_compared
                )
            } else {
                String::new()
            },
            if crate::honest_car::any_on() {
                format!(
                    " honest_command_compared={} honest_actuator_compared={} honest_cap_loss_compared={}",
                    self.honest_cmd_compared, self.honest_act_compared, self.honest_cap_compared
                )
            } else {
                String::new()
            }
        )
    }

    fn sense_first(&mut self, family: &'static str, what: String) {
        if self.sense_first_seen.insert(family) {
            println!("  [sense-compare] first difference {family}: {what}");
        }
    }

    /// gputick S5d (review M3): under `--shadow-host-check` any differing sensor bit stops
    /// the run at once (every family is bit-identical, rule 0).
    fn sense_strict_fail(&self, family: &str) {
        if shadow_host_check() {
            eprintln!(
                "[shadow] MISMATCH tick {} sensor family {family} (first difference above)",
                self.shadow_tick
            );
            crate::batch::exit(1);
        }
    }

    /// `slot`/`car`/`tick` only label the first-offender line.
    pub fn sense_compare_add_at(&mut self, family: &'static str, gpu: f32, host: f32, car: usize, slot: usize) {
        if self.sense_cmp.entry(family).or_default().add(gpu, host) {
            let t = self.shadow_tick;
            self.sense_first(
                family,
                format!("tick {t} car {car} slot {slot} gpu {:#010x} host {:#010x}", gpu.to_bits(), host.to_bits()),
            );
            self.sense_strict_fail(family);
        }
    }

    pub fn sense_compare_add(&mut self, family: &'static str, gpu: f32, host: f32) {
        self.sense_compare_add_at(family, gpu, host, usize::MAX, usize::MAX);
    }

    pub fn sense_compare_add64(&mut self, family: &'static str, gpu: f64, host: f64, car: usize) {
        if self.sense_cmp.entry(family).or_default().add64(gpu, host) {
            let t = self.shadow_tick;
            self.sense_first(
                family,
                format!("tick {t} car {car} gpu {:#018x} host {:#018x}", gpu.to_bits(), host.to_bits()),
            );
            self.sense_strict_fail(family);
        }
    }

    /// Prints the cumulative `--sense-compare` table and applies the failure rule: exit 1 on a
    /// family above its allowed ulp distance or on any skipped tick.
    pub fn sense_compare_report(&self, label: &str) {
        let mut failed = Vec::new();
        for (family, s) in &self.sense_cmp {
            let rule = sense_rule(family);
            let ok = s.max_ulp <= rule;
            println!(
                "  [sense-compare] {label} {family:<22} n={:<9} mismatches={:<7} max_ulp={:<4} max_abs={:.3e} max_rel={:.3e} rule<= {rule} ulp: {}",
                s.count, s.mismatches, s.max_ulp, s.max_abs, s.max_rel, if ok { "PASS" } else { "FAIL" }
            );
            if !ok {
                failed.push(*family);
            }
        }
        println!("  [sense-compare] {label} skipped ticks: {}", self.sense_skipped);
        if self.sense_skipped > 0 || !failed.is_empty() {
            eprintln!(
                "[sense-compare] FAIL: families {failed:?}, skipped ticks {}",
                self.sense_skipped
            );
            crate::batch::exit(1);
        }
    }
}

/// Sensor family of a host-owned temporal slot (for `--sense-compare`).
fn slot_family(slot: usize) -> &'static str {
    match slot {
        10..=15 => "racing_line",
        16..=18 => "wall_probes",
        20 => "prop.align",
        21 => "prop.speed",
        22 => "prop.lat_vel",
        23 => "prop.life",
        24 => "prop.rpm",
        25 => "prop.gear",
        26 if crate::honest_car::engine_strain_on() => "prop.damage",
        26 => "prop.tyre_temp",
        27 => "prop.engine_temp",
        28 => "prop.curve_risk",
        29 => "prop.grass",
        30 if crate::honest_car::engine_strain_on() => "prop.strain",
        30 => "prop.steer",
        31 => "prop.stagnation",
        32..=48 => "extra",
        49..=57 => "extra2",
        58..=65 => "body",
        _ => "curves",
    }
}

/// Host yaw step (`apply_physics_results`, and the gputick shadow/compare reference):
/// rotate `fwd`/`lat` about +Y by `theta`, then renormalise.
///   rotate_y(θ): x' = x·cos(θ) - z·sin(θ),  z' = x·sin(θ) + z·cos(θ)
pub(crate) fn host_yaw_step(fwd: &mut [f32; 3], lat: &mut [f32; 3], theta: f32) {
    let (sin_t, cos_t) = theta.sin_cos();
    let (f, l) = (*fwd, *lat);
    fwd[0] = f[0] * cos_t - f[2] * sin_t;
    fwd[2] = f[0] * sin_t + f[2] * cos_t;
    lat[0] = l[0] * cos_t - l[2] * sin_t;
    lat[2] = l[0] * sin_t + l[2] * cos_t;
    // Normalize to avoid accumulated numerical drift.
    let fn_ = (fwd[0].powi(2) + fwd[2].powi(2)).sqrt().max(1e-6);
    let ln_ = (lat[0].powi(2) + lat[2].powi(2)).sqrt().max(1e-6);
    fwd[0] /= fn_;
    fwd[2] /= fn_;
    lat[0] /= ln_;
    lat[2] /= ln_;
}

/// junto-fix #317: fraction of the idle window used by car `i` (0 without the clock).
fn idle_frac(clocks: &[crate::idle::IdleClock], i: usize) -> f32 {
    clocks.get(i).map_or(0.0, |c| c.fraction(crate::idle::window_ticks()))
}

impl GpuCtx {
    /// junto-fix G2 (`--shadow-host-check` only): the grid the GPU sensors and race chain read,
    /// copied back once (blocking) after a hole relayout, to compare with `grid_cpu`.
    pub fn grid_gpu_readback(&self) -> Vec<u32> {
        let size = (self.grid_cpu.len() * 4) as u64;
        let st = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("grid-readback") });
        enc.copy_buffer_to_buffer(&self.buf_grid, 0, &st, 0, size);
        self.queue.submit(Some(enc.finish()));
        let slice = st.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("grid readback").expect("grid map");
        let out = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
        st.unmap();
        out
    }
}

/// junto-fix H2: fraction of the no-progress window used by car `i` (0 without the clock).
fn noprog_frac(clocks: &[crate::idle::IdleClock], i: usize) -> f32 {
    clocks.get(i).map_or(0.0, |c| c.fraction(crate::idle::noprog_window_ticks()))
}
