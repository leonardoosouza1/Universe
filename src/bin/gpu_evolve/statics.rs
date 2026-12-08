//! Estado global do binário `gpu_evolve` — flags/parâmetros lidos dentro do laço de
//! `tick()` (em `context.rs`), longe de onde os argumentos de linha de comando são
//! parseados (em `main.rs`).
//!
//! # Por que statics em vez de campos de struct
//!
//! `GpuCtx::tick()` roda por-ser, num laço apertado, e vários destes valores só existem
//! por flag de CLI (default = comportamento antigo). Passá-los como parâmetro exigiria
//! furar a assinatura de `tick()` a cada novo experimento — o histórico deste binário é
//! de crescer flag por flag. Statics resolvem isso ao custo de estado global implícito
//! (ver risco R2/R7 do REFACTOR_PLAN.md — não promover nenhum destes para a lib sem
//! encapsular numa struct de config primeiro).
//!
//! # Quem lê / quem escreve (tabela de propriedade)
//!
//! | Static | Escrito por | Lido por |
//! |---|---|---|
//! | `SLOW_ABLATED` | `main()` (flag `--no-slow`) | `slow_ablated()` em `context.rs::tick()` |
//! | `FUEL_ON`, `FUEL_TANK`, `REFUEL_LAPS`, `SETOR_PAGA` | `main()` (flags `--fuel*`) | `main()` (laço de geração, mecânica de combustível) |
//! | `NAVIGATION_OBSERVATION` | `main()` (flag `--navigation-observation`) | `context.rs::start_organism` (taxi senses schema) |
//! | `AUDITAR` | `main()` (flag `--auditar-visao`) | `context.rs::tick()` (decide se acumula auditoria) + `main()` (relatório final) |
//! | `SLOW_STEER_AUTH` | `main()` (flag `--slow-steer`) | `context.rs::tick()` (viés do volante do cérebro lento) |
//! | `PORTAL_CURVA` | `main()` (flag `--portal-curva`) | `main()` (laço de geração, escolha de setor) |
//! | `STEER_ALPHA` | `main()` (flag `--steer-alpha`) | `context.rs::tick()` (alisamento do volante) |
//! | `MOTOR_HEAD_MODE` | `main()` (flag `--motor-head`) | `context.rs::tick()` (native output transfer) |
//! | `THROTTLE_ARBITRATION_MODE` | `main()` (flag `--throttle-arbitration`) | `context.rs::tick()` (native throttle merge) |
//! | `REVERSE_CONTROLLER_V2` | `main()` (flag `--reverse-controller-v2`) | `context.rs::tick()` (reverse state machine) |
//! | `ORGANISM_LEGACY_PEDALS` | `main()` (flag `--organism-legacy-pedals`) | `organism_tick.rs` (body flags of the resident taxi: exclusive pedals, low-speed brake, static rest) |
//! | `ORGANISM_SIGNED_BRAKE` | `main()` (flag `--organism-signed-brake`) | `organism_tick.rs` (resident taxi: negative brake logit becomes drive in the exclusive net) |
//! | `WALL_LIFE_DRAIN`, `STAG_LIFE_DRAIN` | `main()` (flags `--wall-life`/`--stag-life-drain`) | `context.rs::tick()` (custo de vida) |
//! | `LIFE_CAP_TICKS` | `main()` (flag `--life-cap`) | `context.rs::tick()` + `main()`, via `life_cap()` |
//! | `LIFE_EARN` | `main()` (flag `--life-earn`) | `main()` (laço de geração, ganho de vida por avanço) |
//! | `PILOTO_GANHO`, `PILOTO_THR` | `main()` (flags `--pilot*`) | `context.rs::tick()` (override do piloto fantasma) |
//! | `STEER_FIXO`, `THR_FIXO`, `STEER_ESCALA` | `main()` (flags de diagnóstico bruto) | `context.rs::tick()` (override final, depois de tudo) |
//! | `PILOTO_SENSOR` | `main()` (flag `--pilot-sensor`) | `context.rs::tick()` (piloto sensorial, raios de parede) |
//! | `ATIVACAO_ON`, `ATIVACAO_N` | `main()` (flags `--ativacao`/`--ativacao-n`) | `context.rs::tick()` (decide se/quando amostra L1/L2) |
//!
//! ## Hostile world (BODY PHASE, 2026-08-17) — English rows, new code
//!
//! | Static | Written by | Read by |
//! |---|---|---|
//! | `universe::gpu::perception::BODY_CHANNELS_ON` (library, reached here through [`body_channels_on`]) | `main()` (flag `--interoception`, and any flag that needs the block) | `context.rs::tick()` (decides whether to pack + upload the body block) and `gpu::perception` (builds the `body_on` uniform field) |
//! | `STATIONS_N`, `STATION_CAPACITY`, `STATION_REGEN`, `STATION_RADIUS_M`, `STATION_TRANSFER` | `main()` (flags `--recurso-*`) | `main()` (places the stations once per generation) + `context.rs::tick()` (drain/recharge + the station channels) |
//! | `PREDATOR_SPEED_FRAC`, `PREDATOR_DRAIN`, `PREDATOR_RADIUS_M`, `PREDATOR_PERCEPT_M`, `PREDATOR_GRACE_TICKS`, `PREDATOR_SPAWN_BACK_M` | `main()` (flags `--predator*`) | `main()` (spawns once per generation) + `context.rs::tick()` (step, life drain, predator channels) |
//! | `TIRE_THERMAL_GAIN` | `main()` (flag `--tire-thermal`) | `main()` (builds the per-being `ThermalParams` once per generation) + `context.rs::tick()` (integrates the temperature and writes `env_grip`) |
//! | `SENSOR_COST`, `SENSOR_COST_K`, `SENSOR_COST_CAP` | `main()` (flags `--sensor-cost*`) | `main()` (recomputes the per-being subscription once per generation, next to the wiring cost) — the tick only reads the resulting `ctx.sensor_cost` vector |
//! | `universe::tau_bank::MODE` (library, reached here through [`tau_bank_mode`] / [`set_tau_bank_mode`]) | `main()` (flag `--tau-bank <free\|log-fixed\|spectral>`) | `gpu::evolution::Genome::pack_taus` (builds the bank uploaded once per generation) and `main()` (the `[tau]` diagnostic line) |
//! | `FLY_BRAIN` | `main()` (flag `--fly-brain`) | `context.rs::tick()` (decides whether the fly map's three commands REPLACE the fast brain's intents). The map, its buffers and its tau live on `GpuCtx` and in `main()`'s locals — device-backed state and one-shot setup, not hot-loop knobs |
//! | `FLY_SPIKING` | `main()` (flag `--fly-spiking`) | `context.rs::tick()` (selects the GPU-resident event-driven LIF fly map and its command override) |
//! | `FLY_CRUISE_THROTTLE`, `FLY_REFLEX_SIGN` | `main()` (flags `--fly-cruise-throttle`/`--fly-reflex-sign`, default 0.6/1.0, stored unconditionally after parsing) | `context.rs::tick()` (the FLY BRAIN OVERRIDE site, via `fly_map::apply_reflex_host_override`) |
//! | `FLY_REFLEX_THROTTLE_IS_NONE` | `main()`, once, from the loaded CPU-side `FlyMap::reflex_out` (`context.rs` never sees that struct, only `FlyMapGpu`) | `context.rs::tick()` (whether the reflex readout's throttle slot is NONE, i.e. `--fly-cruise-throttle` must substitute) |
//! | `PERFIL_KERNEL` | `main()` (flag `--kernel-profile <N>`) | `context.rs::tick()` (gates the per-N-tick GPU kernel timing printout). The `GpuTimer` itself is NOT here — it owns a `QuerySet` and buffers, which is device-backed state, not a CLI knob, so it lives on `GpuCtx` (`src/gpu/timing.rs`) |
//! | `RETINA_BEINGS_ON` | `main()` (flag `--retina-beings`) | `context.rs::tick()` (sets the retina kernel's `beings_on` uniform field, `docs/RETINA-BEINGS.md` §2) |
//! | `SOCIAL_SENSORS_ON` | `main()` (flag `--social-sensors`) | `context.rs::tick()` (allows population-relative proximity on channel 125) |
//! | `SLOW_CANONICAL_KINEMATICS` | `main()` (flag `--slow-kinematics legacy\|canonical`, default canonical) | `slow_canonical_kinematics()` from `context.rs::tick()` (slow-brain kinematic contract) |
//! | `CONTINUOUS_WALL_PROBES` | `main()` (flag `--wall-probes legacy\|continuous`, default continuous) | `continuous_wall_probes()` from `context.rs::tick()` and `driving_diagnostics.rs` |
//! | `CAMBIO_MODO` | `main()` (production default 1 at start-up, then flag `--gearbox`) | `context.rs::tick()` (gear selection) and `organism_tick.rs` (`gearbox_mode` of the resident taxi body) |
//! | `CAMBIO_TETO` | `main()` (production default 3, flag `--gearbox-ceiling`; `--gearbox-curriculum` resets it to 2 and raises it per rung) | `context.rs::tick()` (gear cap) and `organism_tick.rs` (`gear_cap`) |
//! | `CAMBIO_CURRICULO`, `CAMBIO_TETO_MAX` | `main()` (flag `--gearbox-curriculum`; the max is the `--gearbox-ceiling` value captured before the curriculum lowers the live cap) | `main()` (generation loop, curriculum rung advance) |
//! | `VEL_PICO`, `MARCHA_PICO` | `context.rs::tick()` (running max of speed and gear over the generation); `main()` resets both to 0 after the generation report | `main()` (generation report line) |
//! | `ORGANISM_LEGACY_TIRE_FRAME` | `main()` (flag `--organism-legacy-tire-frame`) | `organism_legacy_tire_frame()` (resident taxi body flag: historical front-wheel force transform) |
//! | `ORGANISM_POWERTRAIN_V2` | `main()` (flag `--organism-powertrain-v2`) | `organism_powertrain_v2()` (resident taxi body flag: explicit numerical powertrain profile) |
//! | `ORGANISM_STABLE_WHEELS` | `main()` (flag `--organism-stable-wheels`) | `organism_stable_wheels()` (resident taxi body flag) |
//! | `ORGANISM_BRAKE_PRIORITY` | `main()` (flag `--organism-brake-priority`) | `organism_brake_priority()` (resident taxi: brake wins over throttle in the pedal net) |
//! | `CUSTO_RPM` | `main()` (flag `--rpm-cost`) | `context.rs::tick()` (life burnt per tick above 90 % of max rpm) |
//! | `CUSTO_FIACAO`, `FIACAO_CAUDA` | `main()` (flags `--wiring-cost`, `--wiring-tail`) | `main()` (wiring-length fitness cost over the tail of the weight distribution) |
//! | `NEUROMOD_REGIOES` | `main()` (default off at start-up, flag `--neuromod-regions`) | `context.rs::tick()` (regional gate) and `driving_diagnostics.rs` (`regional_gating` field) |
//! | `FUEL_AUTO_K` | `main()` (flag `--fuel-auto <k>`; tank = lap length x k, recomputed at every track change) | `main()` (generation loop, fuel mechanics) |
//! | `DANO_ESCALA` | `main()` (production default 1.0 at start-up, flag `--damage-scale`) | `context.rs::tick()` (hidden damage accumulation, D4) and the generation report |
//! | `FLY_REFLEX_ALPHA`, `FLY_REFLEX_GAIN` | `main()` (flags `--fly-reflex-alpha`, `--fly-reflex-gain`, finite-checked) | `fly_reflex_alpha()` / `fly_reflex_gain()` from `context.rs::tick()` (fly-map steering reflex) |
//!
//! State, as opposed to dose, is deliberately NOT here: the station charges, the
//! predator pose, the per-being tyre temperature and the per-being subscription all
//! live in `GpuCtx` / `BeingState`. A static is a knob the CLI turns; simulation
//! state in a process global is how two runs in one process contaminate each other.

use std::sync::atomic::Ordering;

/// f32 atômico simples sobre AtomicU32 — só precisa de store/load, sem aritmética.
pub struct AtomicF32(crate::tl::TlU32);
impl AtomicF32 {
    pub const fn new() -> Self {
        Self(crate::tl::TlU32::new(0))
    }
    pub fn store(&self, v: f32, o: Ordering) {
        self.0.store(v.to_bits(), o)
    }
    pub fn load(&self, o: Ordering) -> f32 {
        f32::from_bits(self.0.load(o))
    }
}

/// Ablação da metade lenta: quando ligada, as três saídas do lento são zeradas antes
/// do consumo. O órgão continua rodando (mesmo custo, mesmo estado, mesma evolução dos
/// pesos) — só não INFORMA. É a ablação pareada correta: isola o efeito do sinal, não
/// o efeito de existir. Comparar contra um binário sem o órgão mudaria duas coisas.
pub static SLOW_ABLATED: crate::tl::TlBool = crate::tl::TlBool::new(false);

/// Population-relative observations are inappropriate while genomes are evaluated as
/// independent drivers on identical copies of a track: changing a competitor would then
/// change an elite's input and fitness. Multi-being worlds can opt in explicitly.
pub static SOCIAL_SENSORS_ON: crate::tl::TlBool =
    crate::tl::TlBool::new(false);

#[inline]
pub fn social_sensors_on() -> bool {
    SOCIAL_SENSORS_ON.load(Ordering::Relaxed)
}

/// Opt-in repairs to sensory contracts; legacy remains the baseline for checkpoints.
pub static SLOW_CANONICAL_KINEMATICS: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub static CONTINUOUS_WALL_PROBES: crate::tl::TlBool =
    crate::tl::TlBool::new(false);

pub fn slow_canonical_kinematics() -> bool {
    SLOW_CANONICAL_KINEMATICS.load(Ordering::Relaxed)
}

pub fn continuous_wall_probes() -> bool {
    CONTINUOUS_WALL_PROBES.load(Ordering::Relaxed)
}
#[inline]
pub fn slow_ablated() -> bool {
    SLOW_ABLATED.load(Ordering::Relaxed)
}

// VOXEL_WALL (material de parede = 2, mesma ordem de `VoxelType`) foi removido daqui —
// o único consumidor era o laço de `min_wall_ahead` em `context.rs::tick()`, migrado
// para `gpu/retina_digest.wgsl` (que tem sua própria cópia da constante, `VOXEL_WALL:
// u32 = 2u`, documentada lá). Ver `gpu::retina_digest` para a equivalência completa.
/// Distância à frente abaixo da qual o ser conta como "colado" na parede.
pub const WALL_NEAR_M: f32 = 3.0;
/// Liga o combustível (mecanismo restaurado das branches que completavam voltas).
pub static FUEL_ON: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// A cada quantas voltas reabastece. Na f1-world era 3.
pub static REFUEL_LAPS: crate::tl::TlU32 = crate::tl::TlU32::new(1);
/// organism-taxi-v1 navigation observation schema (2 or 3); written once by `main()`
/// from `--navigation-observation`, read by `context.rs::start_organism`.
pub static NAVIGATION_OBSERVATION: crate::tl::TlU32 =
    crate::tl::TlU32::new(2);
/// Tamanho do tanque. 1,0 é o original da `f1-world`.
///
/// Com consumo `(0,002 + acel²·0,004)/s`, um tanque de 1,0 dura de 166 s (pé no fundo) a
/// 500 s (marcha lenta). Numa geração de 8.000 ticks (125 s) ele NUNCA acaba — o mecanismo
/// existe e não morde. É por isso que o tanque precisa ser varrido junto com a duração:
/// combustível só cria incentivo se puder faltar antes do fim da geração.
pub static FUEL_TANK: AtomicF32 = AtomicF32::new();
/// Se cada SETOR reabastece (padrão) ou só a volta inteira (`--refuel-lap-only`).
pub static SETOR_PAGA: crate::tl::TlBool = crate::tl::TlBool::new(true);
pub static AUDITAR: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// Modo do câmbio (`--cambio`): 0 = travado (histórico: piso marcha 2, NUNCA sobe —
/// teto físico v_max = 21,5 m/s com ratio 3,8×3,7, max_rpm 8750, raio 0,33; o pico
/// real medido da população era 21,9 m/s, colado no limitador), 1 = auto por RPM
/// (paridade com motor.rs:2476-2482), 2 = neural (auto + override intent[3]/[4],
/// paridade com motor.rs:2484-2487). Padrão 0 até o A/B validar — mudar dinâmica
/// por default sem medir é proibido (docs/PLANO_EVOLUCAO.md).
pub static CAMBIO_MODO: crate::tl::TlU32 = crate::tl::TlU32::new(0);
/// Telemetria por geração: pico de velocidade (m/s) e marcha máxima atingida.
/// Zerados no início de cada geração (main.rs), atualizados no laço de decisão
/// (context.rs, single-thread — load/compare/store basta). Provam se o câmbio
/// vive: travado NUNCA passa de 21,5 m/s nem de marcha 2.
/// Marcha máxima do auto/neural (`--cambio-teto`, padrão 6). O A/B mostrou que
/// liberar até a 6ª (69 m/s) de uma vez DESTRÓI: retina cega >28 m/s. Teto 3
/// (30,5 m/s) sobe o limite ~40% ficando na borda da percepção — degrau de
/// currículo do CORPO, não do cérebro.
pub static CAMBIO_TETO: crate::tl::TlU32 = crate::tl::TlU32::new(6);
/// `--cambio-curriculo`: o teto COMEÇA em 2 (≡ travado) e sobe +1 a cada promoção
/// por mérito (mesmo gatilho da rotação de pista), até `CAMBIO_TETO_MAX` (o valor
/// de `--cambio-teto`). A promoção que sobe o teto NÃO roda a pista — um degrau
/// de cada vez, corpo primeiro, pista depois (teto3 fixo: readaptação incompleta
/// em 30 gens, Σ≥1V/gen 6-22 vs 24-36 do travado; teto6 direto: colapso 30-100×).
pub static CAMBIO_CURRICULO: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub static CAMBIO_TETO_MAX: crate::tl::TlU32 = crate::tl::TlU32::new(6);
pub static VEL_PICO: AtomicF32 = AtomicF32::new();
pub static MARCHA_PICO: crate::tl::TlU32 = crate::tl::TlU32::new(0);
/// Autoridade da metade lenta sobre o volante (padrão 0,20 histórico).
pub static SLOW_STEER_AUTH: AtomicF32 = AtomicF32::new();
/// Portais nas CURVAS em vez de setores uniformes.
pub static PORTAL_CURVA: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// Setores do circuito que precisam ser cruzados EM ORDEM.
///
/// 24 setores em 2.928 m dá ~122 m cada: perto o bastante para o próximo estar sempre ao
/// alcance de quem está avançando, longe o bastante para não premiar tremer no lugar.
pub const N_CHECKPOINTS: u32 = 24;
/// Peso do comando NOVO no alisamento do volante (1,0 = sem alisamento).
pub static STEER_ALPHA: AtomicF32 = AtomicF32::new();
/// Native motor-head transfer: 0 keeps the historical spline; 1 selects the
/// diagnostic linear transfer. The default preserves every existing checkpoint.
pub static MOTOR_HEAD_MODE: crate::tl::TlU32 = crate::tl::TlU32::new(0);
#[inline]
pub fn motor_head_linear() -> bool {
    MOTOR_HEAD_MODE.load(Ordering::Relaxed) == 1
}
/// Native throttle merge: 0 floors the head before modulation; 1 clamps after a signed merge.
pub static THROTTLE_ARBITRATION_MODE: crate::tl::TlU32 =
    crate::tl::TlU32::new(0);
#[inline]
pub fn throttle_arbitration_signed() -> bool {
    THROTTLE_ARBITRATION_MODE.load(Ordering::Relaxed) == 1
}
/// `--organism-legacy-pedals`: drop the resident-taxi body flags that commit 43f0b44
/// made unconditional (exclusive pedals, low-speed brake, static rest) so a paired A/B
/// is possible. Off (the default) keeps every 2026-09-22+ school run as it was.
pub static ORGANISM_LEGACY_PEDALS: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn organism_legacy_pedals() -> bool {
    ORGANISM_LEGACY_PEDALS.load(Ordering::Relaxed)
}
/// Reproduce the historical, non-power-conjugate front-wheel force transform.
/// Corrected taxi runs use the v2 transform; race runs keep their existing flags.
pub static ORGANISM_LEGACY_TIRE_FRAME: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub fn organism_legacy_tire_frame() -> bool {
    ORGANISM_LEGACY_TIRE_FRAME.load(Ordering::Relaxed)
}
/// Explicit numerical profile; old checkpoints retain their original dynamics.
pub static ORGANISM_POWERTRAIN_V2: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub fn organism_powertrain_v2() -> bool {
    ORGANISM_POWERTRAIN_V2.load(Ordering::Relaxed)
}
pub static ORGANISM_STABLE_WHEELS: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub fn organism_stable_wheels() -> bool {
    ORGANISM_STABLE_WHEELS.load(Ordering::Relaxed)
}
/// `--organism-signed-brake`: the negative half of the fast brake logit is pushed into
/// the exclusive net as drive instead of being clipped (the clip left the brake row on a
/// dead zone with no selection gradient; docs/SCHOOL-STOP-CONTRACT-AB-20260924.md).
/// Off (the default) keeps the 2026-09-22+ command mapping bit for bit.
pub static ORGANISM_SIGNED_BRAKE: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn organism_signed_brake() -> bool {
    ORGANISM_SIGNED_BRAKE.load(Ordering::Relaxed)
}
pub static ORGANISM_BRAKE_PRIORITY: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub fn organism_brake_priority() -> bool {
    ORGANISM_BRAKE_PRIORITY.load(Ordering::Relaxed)
}
/// Enables the corrected reverse state machine. Off preserves the historical inline path.
pub static REVERSE_CONTROLLER_V2: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn reverse_controller_v2() -> bool {
    REVERSE_CONTROLLER_V2.load(Ordering::Relaxed)
}
/// Ticks de vida consumidos a mais por tick colado. Global porque o custo é aplicado
/// dentro do laço de leitura da retina, longe do parsing de argumentos.
/// FÍSICA POR PARTES (Leonardo 2026-08-15: "penalizar por partes, com flags de
/// ligar/desligar, N baterias validando de verdade"). Peça 1: CUSTO DE RPM ALTO.
/// O campeão vive 73% dos ticks no limitador (medido no laboratório) — de graça.
/// Na física real, giro alto desgasta motor e bebe combustível. Moeda CRUZADA
/// (lei validada no ecossistema): custa VIDA (tempo), nunca a própria fitness.
/// Custo por tick = CUSTO_RPM × excesso, onde excesso = (rpm/max − 0,9)/0,1
/// (0 no limiar de 90%, 1 no limitador cravado). 0 = desligado (padrão).
pub static CUSTO_RPM: AtomicF32 = AtomicF32::new();
/// E-REG1 (docs/REGIOES_CEREBRAIS.md, M1): custo de FIAÇÃO por distância.
/// Neurônio L1 j tem posição j/96 num anel; canal de entrada c tem posição c/192
/// (a ordem dos canais JÁ agrupa famílias). dist = circular ∈ [0, 0,5].
/// Custo por tick do ser = λ × (Σ|w|·dist / Σ|w|) × 2  ∈ [0, λ], pago em VIDA.
/// Peso forte em fio longo encarece → seleção puxa cada neurônio pra perto do
/// que ele escuta; regiões emergem (ou a tese falha — Q medido decide). 0 = off.
pub static CUSTO_FIACAO: AtomicF32 = AtomicF32::new();
/// M4: liga o maestro — cérebro lento → 4 gates de região com RESERVA finita
/// (doc-09 §6.2). gate_b = 1 + 0,5·tanh(Σ w·slow_out + b) atenuado pela reserva;
/// usar o gate longe de 1,0 GASTA reserva (repõe devagar) → burnout mensurável.
pub static NEUROMOD_REGIOES: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
/// `--fuel-auto k`: o 4º VALOR da regra de três do Leonardo (2026-08-16).
/// MEDIDO na rodada 2 da energia: tanque 0,30 durou ~100 s → consumo 0,003/s;
/// 1875 m em 100 s → v típica 18,75 m/s. Logo o tanque VIÁVEL para uma volta L:
///   X = (L / 18,75) × 0,003 × k     (k = folga; 1,0 = exato, sem margem)
/// Recalculado A CADA troca de pista — a dose escala com o mundo, nunca mais
/// impossível-por-construção (rodada 2) nem inócua (rodada 1). 0 = desligado.
pub static FUEL_AUTO_K: AtomicF32 = AtomicF32::new();
/// D4 (ESCADA_DIFICULDADE.md): DANO OCULTO acumulado — RPM alto e parede
/// degradam o corpo DENTRO da vida (throttle ×(1−0,5·dano), direção ×(1−0,3·dano)),
/// sem canal sensorial direto. É o estado lento oculto do EXP10 — o regime onde
/// o maestro M4 tem teto alto. 0 = desligado; 1 = escala padrão dos acúmulos.
pub static DANO_ESCALA: AtomicF32 = AtomicF32::new();
/// E-REG1b: custo de fiação só na CAUDA — top-N conexões mais fortes por neurônio
/// (0 = todas, como E-REG1). Motivo (negativo do E-REG1 com mecanismo): a média
/// sobre 18k pesos tem variância interindividual ≈ 0 (dist 0,2491 vs 0,2493 ≈
/// acaso 0,25) — imposto constante não seleciona (mesma lei do Landauer/controle).
/// A cauda é onde genomas DIFEREM: seleção ganha gradiente.
pub static FIACAO_CAUDA: crate::tl::TlU32 = crate::tl::TlU32::new(0);
pub static WALL_LIFE_DRAIN: crate::tl::TlI64 = crate::tl::TlI64::new(0);
/// Ticks de vida consumidos a mais por tick PARADO (stagnation_ticks > 128). 0 = sem custo.
///
/// Conserto 1 (2026-08-12): o ser para em 272 m com vida = 3010 ticks e fica ESTÁTICO até
/// hp=0 (tick 4020). Com life-earn, parar é de graça — acumula vida ao andar e a gasta
/// lentamente estagnado. Esse dreno torna a paralisia FATAL: parado por 1 s extra gasta
/// drain × 64 ticks de vida. Com drain=2 e 3010 ticks restantes, o ser tem ~23 s para
/// tentar sair; com drain=4 tem ~12 s. Análogo ao wall_drain mas trigado por AUSÊNCIA
/// de movimento. Risco baixo se drain ≤ 2: quem reduz para curva tem stag=0 (speed≥1,5).
pub static STAG_LIFE_DRAIN: crate::tl::TlI64 = crate::tl::TlI64::new(0);
/// Initial exploration budget when life must be earned: 1,920 ticks = 30 s at 64 Hz.
/// At the default `life_earn = 12`, continued survival still requires new ordered
/// progress above 64/12 = 5.33 m/s; stopping consumes this finite budget.
pub const LIFE_START: i64 = 1920;
/// junto7 `--life-start-s S`: the birth budget of earned-life runs (default `LIFE_START`).
pub static LIFE_START_TICKS: crate::tl::TlI64 = crate::tl::TlI64::new(LIFE_START);
#[inline]
pub fn life_start() -> i64 {
    LIFE_START_TICKS.load(Ordering::Relaxed)
}
/// Accumulated-life ceiling in ticks. The 60-second default is deliberately larger
/// than the 30-second birth budget: early clean progress can be stored to cross a
/// later slow corner, while a newborn that does not move still dies after 30 seconds.
///
/// Era constante e virou o LIMITE REAL do experimento sem eu perceber: com earn=6 os seres
/// convergiam para 9,2 m/s e viviam exatamente 1920 ticks — o teto, não a competência deles.
/// A aritmética do equilíbrio diz que a 9,2 m/s e earn=6 a vida deveria ser
/// `640/(1 - v·earn/64)` = 4654 ticks. O banco truncado é que impedia.
///
/// É a mesma armadilha do orçamento de 8.000 ticks: uma constante que ninguém conferiu
/// contra a tarefa vira o resultado.
pub static LIFE_CAP_TICKS: crate::tl::TlI64 = crate::tl::TlI64::new(3840);
#[inline]
pub fn life_cap() -> i64 {
    LIFE_CAP_TICKS.load(Ordering::Relaxed)
}
/// Ticks de vida por metro avançado (lido dentro do laço, longe do parsing).
pub static LIFE_EARN: AtomicF32 = AtomicF32::new();

/// Ganho do PILOTO FANTASMA (`--piloto`). Zero = desligado (cérebro no comando).
///
/// Controlador puramente geométrico que ignora o cérebro e dirige pela racing line. Existe
/// para separar culpa do CORPO da culpa do CÉREBRO, que é a pergunta que nenhuma métrica de
/// dentro do cérebro responde: se o piloto fantasma faz a curva, o corpo obedece e o
/// problema é neural; se nem ele faz, há travamento no corpo ou na física.
///
/// O sinal do ganho é empírico — a convenção de `lateral_offset_from_line` não está
/// documentada, e chutar sinal é como se erra aqui. Rodar com +2 e −2 e ficar com o que
/// anda: é uma corrida de 3 gerações, mais barato que ler a convenção errado.
pub static PILOTO_GANHO: AtomicF32 = AtomicF32::new();
/// Acelerador do piloto fantasma (`--piloto-thr`). Padrão 0,45.
pub static PILOTO_THR: AtomicF32 = AtomicF32::new();
/// `--steer-fixo <v>`: crava o volante em `v`, DEPOIS de tudo — cérebro, KAN, alisamento,
/// viés do lento, override de ré. É o teste mais bruto possível: se o carro não descreve um
/// círculo com o volante no batente, o defeito é do corpo, não do modelo.
pub static STEER_FIXO: AtomicF32 = AtomicF32::new();
/// `--thr-fixo <v>`: idem para o acelerador.
pub static THR_FIXO: AtomicF32 = AtomicF32::new();
/// `--steer-escala <k>`: multiplica o volante do CÉREBRO por k antes de ir à física.
///
/// Medido na ablação: o corpo responde bem ao esterço (yaw 0,29 → 0,66 → 1,25 → 1,44 rad/s
/// para volante 0,10 → 0,25 → 0,50 → 0,75). A curva mais fechada do trecho exige 0,42 rad/s,
/// ou seja, volante ~0,20 basta. Com o cérebro no comando o carro gira 1,17-1,45 rad/s —
/// três vezes o necessário. Não é falta de autoridade, é excesso: escalar para baixo testa
/// se o gargalo é ganho de controle.
pub static STEER_ESCALA: AtomicF32 = AtomicF32::new();
/// `--piloto-sensor <g>`: controlador de vinte linhas que dirige SÓ por raios de parede.
/// Mede o teto da informação sensorial. Sinal do ganho é empírico.
pub static PILOTO_SENSOR: AtomicF32 = AtomicF32::new();

/// `--ativacao`: liga a coleta de métricas de ativação L1/L2 (E4, `analysis::activation`).
///
/// Lido por `context.rs::tick()` para decidir se faz o readback EXTRA de
/// `buf_cfc` (o de `final_intent` já acontece todo tick de qualquer forma — ver
/// comentário no ponto de amostragem). Desligado (padrão), custo é zero: nenhum
/// buffer novo é lido, nenhuma amostra é empilhada.
pub static ATIVACAO_ON: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// `--ativacao-n <N>`: período de amostragem em ticks. Padrão 64 (REFACTOR_PLAN.md §E4).
pub static ATIVACAO_N: crate::tl::TlU32 = crate::tl::TlU32::new(64);

// ─── HOSTILE WORLD (BODY PHASE, 2026-08-17) ────────────────────────────────────
//
// Everything below is dose, never state (see the ownership table in the header).
// Every one of these is off at its default, so a run without the new flags is the
// old run — the bit-for-bit guarantee the A/B needs (CLAUDE.md rule 3).

/// Typical sustained speed of a healthy being, m/s. MEASURED, not chosen: the
/// energy round-2 calibration recorded 1875 m in ~100 s, and the `--fuel-auto`
/// rule of three above is built on the same number. It is the denominator that
/// turns `--predator <f>` from "m/s" into "fraction of what a being can do", so a
/// dose reads the same on every track.
pub const TYPICAL_SPEED_MS: f32 = 18.75;

/// Whether the BODY BLOCK is feeding the sensory wave this run.
///
/// There is ONE flag, and it lives in the library (`gpu::perception`), because the
/// perception kernels build their `body_on` uniform field from it once per tick. A
/// second copy here would be a second source of truth for a value two kernels must
/// agree on, which is precisely how a channel ends up written by both kernels
/// (`atomicOr` corruption) or by neither. This function exists so the ownership
/// table has a row and `context.rs` has one name to call.
#[inline]
pub fn body_channels_on() -> bool {
    universe::gpu::perception::BODY_CHANNELS_ON.load(Ordering::Relaxed)
}

/// Which parametrisation builds the CfC decay-rate bank this run (`--tau-bank`).
///
/// Same shape as [`body_channels_on`] above, and for the same reason: the flag lives in
/// the library (`universe::tau_bank`) because the reader is `Genome::pack_taus`, a
/// library function called from `main.rs`, from `gpu::brain::screen` and from tests. A
/// copy here would be a second source of truth for which bank the GPU is about to get —
/// the failure mode being a run that prints `espectral` in its header and uploads the
/// free bank. These two functions exist so the ownership table has a row and `main.rs`
/// has one name to call.
#[inline]
pub fn tau_bank_mode() -> universe::tau_bank::TauBankMode {
    universe::tau_bank::mode()
}

/// Sets the τ bank parametrisation. Called once, from CLI parsing.
#[inline]
pub fn set_tau_bank_mode(m: universe::tau_bank::TauBankMode) {
    universe::tau_bank::set_mode(m);
}

/// Reference distance of the station proximity ramp (`1 - min(d/R, 1)` → ch115),
/// metres. Fixed by the D7 specification; it is a host-side dose by contract, so
/// changing it never touches WGSL (`perception/channels.rs`, BODY BLOCK header).
pub const STATION_PROX_REF_M: f32 = 300.0;

/// D7 `--resource-scarce <M>`: number of energy stations on the track. 0 = off.
///
/// The point of the degree is that M < N beings, so for the first time what one
/// being does (draining a station) changes the world another being finds. It also
/// REPLACES the per-sector refill — leaving both on would keep an infinite fuel
/// source next to a scarce one, which is a pressure that is off wearing the costume
/// of a pressure that is on (the `--fuel-auto` denominator bug, ESCADA_DIFICULDADE.md).
pub static STATIONS_N: crate::tl::TlU32 = crate::tl::TlU32::new(0);
/// `--resource-load <C>`: max and initial charge of each station, fuel units.
pub static STATION_CAPACITY: AtomicF32 = AtomicF32::new();
/// `--resource-regen <R>`: passive recharge per tick, fuel units. Deliberately below
/// idle consumption (0.002/64 = 3.125e-5/tick) so camping on a drained station is a
/// net LOSS — the anti-degeneration lock of the D7 spec.
pub static STATION_REGEN: AtomicF32 = AtomicF32::new();
/// `--resource-radius <m>`: drive-through radius, metres.
pub static STATION_RADIUS_M: AtomicF32 = AtomicF32::new();
/// `--resource-transfer <f>`: fuel per tick transferred to one being inside the radius.
pub static STATION_TRANSFER: AtomicF32 = AtomicF32::new();

/// `--predator <f>`: top speed of the predator as a fraction of [`TYPICAL_SPEED_MS`].
/// 0 = off. Escapability is by construction while f < 1: a healthy being outruns it
/// on a straight, so the pressure bites the slow and the cornering, and the dose stays
/// sweepable instead of being a coin flip.
pub static PREDATOR_SPEED_FRAC: AtomicF32 = AtomicF32::new();
/// `--predator-drain <D>`: life ticks per tick drained at zero distance. The ramp is
/// continuous and quadratic, `D * (1 - d/R)^2`, so contact is never an instant kill —
/// a step function would make mortality a threshold artefact rather than a dose.
pub static PREDATOR_DRAIN: AtomicF32 = AtomicF32::new();
/// `--predator-radius <m>`: radius of the drain ramp, metres.
pub static PREDATOR_RADIUS_M: AtomicF32 = AtomicF32::new();
/// `--predator-perception <m>`: reference distance of the ch124 proximity ramp, metres.
pub static PREDATOR_PERCEPT_M: AtomicF32 = AtomicF32::new();
/// `--predator-grace <ticks>`: immunity at the start of a generation. Without it the
/// arithmetic says a newborn (LIFE_START = 1,920) dies in 384 ticks = 6 s at D = 4, i.e.
/// before it could possibly have fled — that is the metric hitting a limit, not a being
/// failing (CLAUDE.md rule 4).
pub static PREDATOR_GRACE_TICKS: crate::tl::TlU32 =
    crate::tl::TlU32::new(1280);
/// `--predator-spawn <m>`: how far BEHIND the generation's start line the predator is
/// placed, in metres of track arc.
pub static PREDATOR_SPAWN_BACK_M: AtomicF32 = AtomicF32::new();

/// `--tire-thermal <gain>`: depth of the tyre-thermal grip curve. 0 = off.
///
/// The dose scales how far grip can fall away from the optimal temperature:
/// `floor = 1 - gain * (1 - 0.70)`. gain = 0 gives floor 1.0, i.e. `grip_factor ≡ 1`
/// and the mechanism is exactly off; gain = 1 is the legacy floor 0.70. The DC gain is
/// re-normalised to 1.0 at every dose (`tire_thermal::normalize_dc`), so a bigger dose
/// is a WIDER SWING, never less grip on average — otherwise the A/B would measure "less
/// grip is harder" instead of the dynamic, the confound this project already paid for.
pub static TIRE_THERMAL_GAIN: AtomicF32 = AtomicF32::new();

/// D8 `--sensor-cost <DOSE>`: life/tick charged for perception at reference use.
/// 0 = off. The subscription is per FAMILY of channels (`channels::CHANNEL_FAMILIES`),
/// so pruning one family removes a whole term. E-REG1 failed because its tax was the
/// mean of 18 432 weights, whose inter-individual variance goes to zero by the CLT —
/// a constant tax does not select. A family sum has somewhere to go.
pub static SENSOR_COST: AtomicF32 = AtomicF32::new();
/// `--sensor-cost-k <K>`: size of the per-family top-K tail. Default 4.
pub static SENSOR_COST_K: crate::tl::TlU32 = crate::tl::TlU32::new(4);
/// `--sensor-cost-cap <C>`: ceiling of the normalised per-family use `u_F`. Default
/// 2.0, which also bounds the whole tax at `2 * DOSE` — the ceiling the metric plan is
/// computed against.
pub static SENSOR_COST_CAP: AtomicF32 = AtomicF32::new();

/// `--kernel-profile <N>`: print per-kernel GPU milliseconds every N ticks. 0 = off
/// (the default — this instrument is diagnostic-only and must not change what a run
/// measures). First per-kernel timing this project has ever had; see
/// `src/gpu/timing.rs` for why no external profiler could produce this before.
pub static PERFIL_KERNEL: crate::tl::TlU32 = crate::tl::TlU32::new(0);
#[inline]
pub fn perfil_kernel() -> u32 {
    PERFIL_KERNEL.load(Ordering::Relaxed)
}

/// `--retina-beings` (`docs/RETINA-BEINGS.md` §2): the retina also intersects each ray
/// with every OTHER being's body, a cylinder of radius
/// `config::iara::vision::BEING_RADIUS_M`. OFF by default — it changes the input
/// distribution of every existing champion (`CLAUDE.md` rule 3), so an old champion needs
/// a paired A/B, not faith; with the flag off, `context.rs::tick()` sets the kernel's
/// `beings_on` uniform field to 0 and the retina takes exactly the DDA-only path it had
/// before this flag existed.
pub static RETINA_BEINGS_ON: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn retina_beings_on() -> bool {
    RETINA_BEINGS_ON.load(Ordering::Relaxed)
}

// ── C1 — SECTOR HIPPOCAMPUS (docs/PRD-CEREBRO-NEUROMOD.md §C1) ───────────────────
//
// Three knobs, three different questions. They are not redundant and the PRD asks for
// all three, so the table of who reads what:
//
// | Static | Written by | Read by |
// |---|---|---|
// | `HIPPOCAMPUS_ON` | `main()` (flag `--hippocampus-sector`) | `main()` (write at the sector crossing, per-generation `hip_gen<N>.f32`) and `context.rs::tick()` (read + bias) |
// | `HIPPOCAMPUS_ERASE` | `main()` (flag `--hippocampus-erase`) | `context.rs::tick()` (the read returns `ERASED_READ`) |
// | `HIPPOCAMPUS_DISABLED` | `main()` (flag `--no-hippocampus`) | `context.rs::tick()` (bias forced to zero); also flips `gpu::evolution::HIPPOCAMPUS_MUTATE_ON` off at parse time |  // check-language: allow -- quoting the flag name verbatim
//
// The state itself (24 slots per being) is NOT here — it lives on `GpuCtx`, for the
// reason the ownership table at the top of this file gives: a static is a knob the CLI
// turns, and simulation state in a process global is how two runs in one process
// contaminate each other.

/// `--hippocampus-sector`: turns the organ on — per-sector write, per-tick read, command
/// bias. OFF by default, so a run that does not ask for it takes exactly the old code
/// path (the bias is `[0, 0, 0]` and is added to commands that are then clamped exactly
/// as before).
pub static HIPPOCAMPUS_ON: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn hippocampus_on() -> bool {
    HIPPOCAMPUS_ON.load(Ordering::Relaxed)
}

/// `--hippocampus-erase`: the read returns `hippocampus::ERASED_READ` — memory zeroed,
/// bias column still 1.0.
///
/// **This is the memory ablation, not the organ ablation, and the difference is
/// deliberate.** The being keeps the resting bias `gain · tanh(W[:, 8])` it evolved; what
/// disappears is what it learned about the sectors. That is the question the battery
/// asks in `u2`: does the CONTENT of the memory pay? A champion that loses nothing when
/// its memory is erased was carrying decoration, and that is a result too.
///
/// To remove the ORGAN, use `--no-hippocampus`. The two are different experiments; running  // check-language: allow -- quoting the flag name verbatim
/// the wrong one answers a question nobody asked.
pub static HIPPOCAMPUS_ERASE: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn hippocampus_erase() -> bool {
    HIPPOCAMPUS_ERASE.load(Ordering::Relaxed)
}

/// `--no-hippocampus`: the control arm with the SAME genome layout.  // check-language: allow -- quoting the flag name verbatim
///
/// Forces the bias to `[0, 0, 0]` regardless of what the genome carries (so a champion
/// resumed with `--resume` from a run that already evolved a hippocampus cannot smuggle
/// it in) and freezes the mutation of `Genome::hip` (`HIPPOCAMPUS_MUTATE_ON` off). The
/// genome still carries and still serialises the 29 genes, so both arms write the same
/// `.bin` layout and a lineage stays comparable across the A/B.
///
/// Same shape as `--no-neuron-memory` and the rest of the P1.7 control flags: freeze  // check-language: allow -- quoting the flag name verbatim
/// the field AND ignore it downstream, which is strictly stronger than either alone.
pub static HIPPOCAMPUS_DISABLED: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn hippocampus_disabled() -> bool {
    HIPPOCAMPUS_DISABLED.load(Ordering::Relaxed)
}

/// Is the hippocampus allowed to bias the commands this tick?
///
/// One function so that `context.rs` cannot get the precedence between the three flags
/// wrong: `--no-hippocampus` beats `--hippocampus-sector`, and without `--hippocampus-sector`  // check-language: allow -- quoting the flag name verbatim
/// there is nothing to bias with in the first place.
#[inline]
pub fn hippocampus_active() -> bool {
    hippocampus_on() && !hippocampus_disabled()
}

/// `--fly-brain`: the three commands read out of the fly map REPLACE the fast brain's raw
/// intents, before `kan_eval` (docs/FLY-MAP-BRAIN.md §2).
///
/// OFF by default, and off it costs nothing: without `--fly-map` no map is loaded, no
/// buffer is created and `GpuCtx::fly` stays `None`, so the tick takes exactly the old
/// path. The override is the full-brain-replacement pattern of `PILOTO_GANHO` — the
/// governor, the sentinel and every clamp downstream of it are the same ones as today,
/// which is what makes the arm comparable to a normal run.
pub static FLY_BRAIN: crate::tl::TlBool = crate::tl::TlBool::new(false);
#[inline]
pub fn fly_brain() -> bool {
    FLY_BRAIN.load(Ordering::Relaxed)
}

/// `--fly-spiking`: use the GPU-resident event-driven LIF fly map as the command source.
/// The flag is deliberately separate from `FLY_BRAIN`: it selects the numerical model
/// (delayed spikes + synaptic current + K3 readout) as well as the override, while keeping
/// the legacy rate model available for A/B runs.
pub static FLY_SPIKING: crate::tl::TlBool = crate::tl::TlBool::new(false);
#[inline]
pub fn fly_spiking() -> bool {
    FLY_SPIKING.load(Ordering::Relaxed)
}

/// `--fly-cruise-throttle` (default 0.6): the constant throttle handed to the physics
/// when `--fly-readout reflex` is on and the map's reflex block declares no throttle
/// command (`docs/FLY-MAP-BRAIN.md` "Reflex readout"). Read by `context.rs::tick()`
/// through `fly_map::apply_reflex_host_override`, never touched when
/// [`FLY_REFLEX_THROTTLE_IS_NONE`] is false — steer and brake always come from the map.
pub static FLY_CRUISE_THROTTLE: AtomicF32 = AtomicF32::new();
#[inline]
pub fn fly_cruise_throttle() -> f32 {
    FLY_CRUISE_THROTTLE.load(Ordering::Relaxed)
}

/// `--fly-reflex-sign` (default 1.0, from `{1, -1}`): multiplies the steer command only,
/// before it reaches `intents`. The sign convention that maps "motion on the left" to a
/// left or right turn is not documented anywhere in this repository
/// (`docs/FLY-MAP-BRAIN.md` "Reflex readout"), so this is an experiment arm. `1.0` is a
/// bit-exact no-op (`x * 1.0 == x` for every finite `x`), which is what keeps a run that
/// never asks for `--fly-reflex-sign` reproducing the historical numbers.
/// `--fly-reflex-alpha` (default 0.0 = off): how fast the per-being steering baseline
/// follows the command, so the reflex reports CHANGE instead of an absolute level. The
/// adaptation time constant is `1 / alpha` ticks. Measured reason (F4v): at balanced drive
/// the readout's index sits at +0.133 instead of 0 and moves only 0.027 for a 20 % left/right
/// imbalance, so without this the wheel is pinned by a bias five to ten times the signal.
pub static FLY_REFLEX_ALPHA: AtomicF32 = AtomicF32::new();
#[inline]
pub fn fly_reflex_alpha() -> f32 {
    FLY_REFLEX_ALPHA.load(Ordering::Relaxed)
}

/// `--fly-reflex-gain` (default 1.0): multiplies the steering residual after the high-pass.
/// The usable swing measured on the real map in a track's regime is ~0.027; the wheel needs
/// O(0.5), which is what sets the useful range of this knob.
pub static FLY_REFLEX_GAIN: AtomicF32 = AtomicF32::new();
#[inline]
pub fn fly_reflex_gain() -> f32 {
    FLY_REFLEX_GAIN.load(Ordering::Relaxed)
}

pub static FLY_REFLEX_SIGN: AtomicF32 = AtomicF32::new();
#[inline]
pub fn fly_reflex_sign() -> f32 {
    FLY_REFLEX_SIGN.load(Ordering::Relaxed)
}

/// Whether the loaded map's `reflex_out` throttle pair is `(NONE, NONE)` — decided once,
/// in `main()`, from the CPU-side `FlyMap` (`context.rs` only ever sees `FlyMapGpu`,
/// which does not carry `reflex_out`). `false` unless `--fly-readout reflex` is on and
/// the map says so; `context.rs::tick()` reads it to decide whether
/// [`fly_cruise_throttle`] substitutes for the map's own (structurally zero) throttle.
pub static FLY_REFLEX_THROTTLE_IS_NONE: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
#[inline]
pub fn fly_reflex_throttle_is_none() -> bool {
    FLY_REFLEX_THROTTLE_IS_NONE.load(Ordering::Relaxed)
}

/// Sector index of a being, `0..N_CHECKPOINTS-1`, from its track progress.
///
/// THE one definition of this formula. It was written out twice — `avaliar_held_out` and
/// the training loop of `main()` (`main.rs:388` and `main.rs:3047` before this change) —
/// and the hippocampus would
/// have made it three times — exactly the duplication `docs/STYLE.md` §4 says this project
/// has already paid for twice, when `WAVE_U32S` was hand-declared six times and two copies
/// were missed.
///
/// `progress_m` and `lap_dist_m` are both in metres. The cast truncates, so a being
/// exactly on the finish line reads sector 0; `lap_dist_m <= 0` would be a degenerate
/// track, and the `max(1.0)` keeps it from producing a NaN index.
#[inline]
pub fn sector_of(progress_m: f32, lap_dist_m: f32) -> u32 {
    ((progress_m / lap_dist_m.max(1.0)) * N_CHECKPOINTS as f32) as u32
}

/// gputick S4b (review M1): `--shadow-host-check` also runs the host life loop, impact block
/// and post-tick chain on copies during fused ticks and compares bit for bit with the GPU;
/// any mismatch exits(1) naming car, tick and quantity. Off by default (no behaviour change).
pub static SHADOW_HOST_CHECK: crate::tl::TlBool =
    crate::tl::TlBool::new(false);
pub fn shadow_host_check() -> bool {
    SHADOW_HOST_CHECK.load(Ordering::Relaxed)
}
/// gputick S5: `--host-sensors` keeps the S4 path (host sensors, host yaw/odometer/joy/
/// centering), which reproduces the old ruler bit for bit. Off = sensors on the GPU.
pub static HOST_SENSORS: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn host_sensors() -> bool {
    HOST_SENSORS.load(Ordering::Relaxed)
}
/// gputick S5 validation: `--sense-compare` also runs the host sensor formulas on the same
/// state and prints per-family max relative differences (GPU values still drive the car).
pub static SENSE_COMPARE: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn sense_compare() -> bool {
    SENSE_COMPARE.load(Ordering::Relaxed)
}

/// gputick S5 (positive control of the shadow check, test only): `--shadow-inject
/// QUANTITY:TICK:CAR` flips the lowest bit of ONE GPU-returned value before the shadow
/// comparison (`life`, `fuel`, `laps`, `impact`, `checkpoint`). Refused unless
/// `--shadow-host-check` is on. Never changes the simulation itself.
/// gputick S6c: per thread (a test inject in one batch scenario must not reach the others).
thread_local! {
    static SHADOW_INJECT: std::cell::RefCell<Option<(String, usize, usize)>> = const { std::cell::RefCell::new(None) };
}
pub fn shadow_inject() -> Option<(String, usize, usize)> {
    SHADOW_INJECT.with(|s| s.borrow().clone())
}
pub fn set_shadow_inject(v: Option<(String, usize, usize)>) {
    SHADOW_INJECT.with(|s| *s.borrow_mut() = v);
}

/// gputick S5d (review M3): under `--shadow-host-check` the full sensor comparison of
/// `--sense-compare` also runs every N ticks (strict rule: any differing bit exits 1).
/// `--shadow-sense-every N` changes N (default 64).
pub static SHADOW_SENSE_EVERY: crate::tl::TlU32 = crate::tl::TlU32::new(64);
pub fn shadow_sense_every() -> usize {
    SHADOW_SENSE_EVERY.load(Ordering::Relaxed).max(1) as usize
}
/// Quantities `--shadow-inject` accepts (the first five map onto their shadow names).
pub const SHADOW_INJECT_NAMES: [&str; 33] = [
    "life", "fuel", "laps", "impact", "checkpoint", "odometer_step", "odometer_total",
    "center_prog", "wp_near", "joy_tick", "joy_streak", "yaw", "sensor",
    // visao: first fan distance of the car (vision rows) / manual reverse gear decision
    "fan", "manual_gear",
    // visao step B: GPU flag "the obstacle box set the front distance"
    "obstacle",
    // visao step B: GPU box contact vs host geometry
    "obstacle_contact",
    // visao A2: ch89 byte of the published wave
    "wave",
    // carro: command before the actuators, actuator output, life capacity lost
    "command", "actuator", "cap_loss", "pedal_sense",
    // carro #313: damage after the impact and strain passes
    "dano", "damage_sense", "strain_sense",
    // junto-fix: --sense-wheel-slip / --sense-steer-limit vision slots
    "wheel_slip", "steer_limit",
    // junto-fix #317: the idle clock slot (vision row slot 26 / ch124)
    "idle",
    // junto-fix R1 signed throttle (raw_rev_bits) / R2 road box gear
    "rbt", "road_gear",
    // junto-fix G2: GPU grid vs host grid after a hole relayout
    "hole_layout",
    // junto-fix H2: the no-progress clock slot (vision slot 27 / ch127)
    "no_progress",
    // junto-fix K2 (review 2 N4): the engine torque the GPU physics holds vs one birth scaling
    "torque_scale",
];
/// gputick S6c (test only, batch only): `--test-panic-tick T` panics at the start of tick T
/// (proves a failing scenario does not hang the others). -1 = off.
pub static TEST_PANIC_TICK: crate::tl::TlI64 = crate::tl::TlI64::new(-1);

// ── visao (front "visao", 2026-12-07) — per-scenario (thread-local) switches ──────────
/// `--manual-reverse`: no automatic reverse maneuver; the reverse gear is a brain output
/// (brain A `intent[5]`, modular brain motor row 3) and the brain senses direction,
/// signed speed and the rear rays (`gpu::vision`).
pub static MANUAL_REVERSE: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn manual_reverse() -> bool {
    MANUAL_REVERSE.load(Ordering::Relaxed)
}
/// `--forward-fan`: 16 DDA rays over ±45° to 150 m + rear + side rays (`gpu::vision`).
pub static FORWARD_FAN: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn forward_fan() -> bool {
    FORWARD_FAN.load(Ordering::Relaxed)
}
/// Host `intents` index of the reverse command under `--manual-reverse` (brain A: the
/// free L2 output 5; the modular brain's 4th motor row is copied there on the host).
pub const MANUAL_REVERSE_INTENT: usize = 5;
/// Direction changes (forward <-> reverse gear) only below this speed (m/s).
pub const MANUAL_REVERSE_ENGAGE_SPEED: f32 = 2.0;
/// Vision flags of `gpu::vision` for this scenario (0 = everything off).
pub fn vision_flags() -> u32 {
    (forward_fan() as u32) * universe::gpu::vision::FLAG_FAN
        | (manual_reverse() as u32) * universe::gpu::vision::FLAG_MANUAL_REVERSE
        | (crate::honest_car::sense_wheel_slip() as u32) * universe::gpu::vision::FLAG_WHEEL_SLIP
        | (crate::honest_car::sense_steer_limit() as u32) * universe::gpu::vision::FLAG_STEER_LIMIT
        | (crate::idle::idle_on() as u32) * universe::gpu::vision::FLAG_IDLE
        | (crate::drive::reverse_by_throttle() as u32) * universe::gpu::vision::FLAG_RBT
        | (crate::idle::noprog_on() as u32) * universe::gpu::vision::FLAG_NOPROG
}
/// visao A2: `--reverse-shift-time S` (default 0.3 s): a change of direction passes
/// through neutral (gear 1, no drive torque) for this long. Per scenario (thread-local).
pub static REVERSE_SHIFT_TIME_BITS: crate::tl::TlU32 = crate::tl::TlU32::new(0x3e99_999a); // 0.3
pub fn reverse_shift_time() -> f32 {
    f32::from_bits(REVERSE_SHIFT_TIME_BITS.load(Ordering::Relaxed))
}
/// Hysteresis of the reverse command (same literals in `race_action.wgsl`).
pub const MANUAL_REVERSE_ENGAGE: f32 = 0.5;
pub const MANUAL_REVERSE_RELEASE: f32 = 0.3;

/// visao `--manual-reverse` (A2), host reference of `race_action.wgsl`: one tick of the
/// direction state machine of a live car. State in: gear of the physics input, shift
/// timer (s), shift target (1 = reverse). Returns `(gear, timer, target)` before the
/// automatic gearbox (which never touches gears 0 and 1 in this mode).
///   shifting (timer > 0): timer -= dt; at 0 the gear becomes the target (0 or 2), else 1;
///   reverse:  command < RELEASE and |v| < 2 m/s → start a shift to forward;
///   forward:  command > ENGAGE  and |v| < 2 m/s → start a shift to reverse;
///             otherwise the forward rules (gear <= 1 → 2, downshift below 3 m/s).
pub fn manual_reverse_step(
    gear: u32,
    timer: f32,
    target: u32,
    speed: f32,
    raw_rev: f32,
    shift_time: f32,
    dt: f32,
) -> (u32, f32, u32) {
    let slow = speed < MANUAL_REVERSE_ENGAGE_SPEED;
    let (mut gear, mut timer, mut target) = (gear, timer, target);
    if timer > 0.0 {
        timer = (timer - dt).max(0.0);
        gear = if timer <= 0.0 {
            if target == 1 { 0 } else { 2 }
        } else {
            1
        };
    } else if gear == 0 {
        if raw_rev < MANUAL_REVERSE_RELEASE && slow {
            target = 0;
            timer = shift_time;
            gear = if timer > 0.0 { 1 } else { 2 };
        }
    } else if raw_rev > MANUAL_REVERSE_ENGAGE && slow {
        target = 1;
        timer = shift_time;
        gear = if timer > 0.0 { 1 } else { 0 };
    } else {
        if gear <= 1 {
            gear = 2;
        }
        if gear > 2 && speed < 3.0 {
            gear -= 1;
        }
    }
    (gear, timer, target)
}

#[cfg(test)]
mod visao_tests {
    use super::manual_reverse_step as step;
    const DT: f32 = 1.0 / 64.0;

    #[test]
    fn manual_reverse_hysteresis_shift_time_and_forward_rules() {
        // No command: never leaves forward, at any speed.
        for g in 2..=6 {
            for v in [0.0f32, 0.5, 1.99, 2.0, 5.0] {
                for raw in [0.0f32, 0.5, 0.3] {
                    assert_ne!(step(g, 0.0, 0, v, raw, 0.3, DT).0, 0);
                }
            }
        }
        // Engage above 0.5 only when slow; it goes through neutral for 0.3 s.
        assert_eq!(step(3, 0.0, 0, 2.5, 0.9, 0.3, DT), (2, 0.0, 0));
        let mut s = step(3, 0.0, 0, 1.0, 0.9, 0.3, DT);
        assert_eq!(s, (1, 0.3, 1));
        let mut neutral = 1;
        while s.1 > 0.0 {
            s = step(s.0, s.1, s.2, 0.0, 0.0, 0.3, DT); // command changes do not abort a shift
            if s.0 == 1 {
                neutral += 1;
            }
        }
        assert_eq!(s.0, 0);
        assert!((19..=21).contains(&neutral), "neutral ticks {neutral}");
        // In reverse: stays between 0.3 and 0.5 (hysteresis), leaves below 0.3 when slow.
        assert_eq!(step(0, 0.0, 1, 0.5, 0.4, 0.3, DT), (0, 0.0, 1));
        assert_eq!(step(0, 0.0, 1, 5.0, 0.0, 0.3, DT), (0, 0.0, 1));
        assert_eq!(step(0, 0.0, 1, 0.5, 0.2, 0.3, DT), (1, 0.3, 0));
        // Zero shift time: immediate.
        assert_eq!(step(3, 0.0, 0, 1.0, 0.9, 0.0, DT), (0, 0.0, 1));
        // Forward rules untouched: neutral -> 1st, downshift below 3 m/s.
        assert_eq!(step(1, 0.0, 0, 2.5, 0.0, 0.3, DT).0, 2);
        assert_eq!(step(4, 0.0, 0, 2.5, 0.0, 0.3, DT).0, 3);
        assert_eq!(step(4, 0.0, 0, 3.5, 0.0, 0.3, DT).0, 4);
        // A command that flips every tick cannot change direction faster than the shift.
        let (mut g, mut t, mut tg) = (2u32, 0.0f32, 0u32);
        let mut last_dir = 2u32;
        let mut changes = 0;
        for k in 0..2000 {
            let raw = if k % 2 == 0 { 1.0 } else { 0.0 };
            (g, t, tg) = step(g, t, tg, 0.0, raw, 0.3, DT);
            let dir = if g == 0 { 0 } else if g >= 2 { 2 } else { last_dir };
            if dir != last_dir {
                changes += 1;
                last_dir = dir;
            }
        }
        assert!(changes <= (2000.0 * DT / 0.3) as i32 + 1, "changes {changes}");
    }
}

/// junto-fix H1 (owner: "treinar em pista diferentes"): without `--width`, gauntlet/challenge
/// seeds of DIFFERENT widths in one run each use the width encoded in their seed (world, holes,
/// gate, sensors, fitness half width, records). Off when `--width` is given or all seeds agree
/// (then the single width is used exactly as before).
pub static PER_TRACK_WIDTH: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// Width of `seed`'s track: its band width under `PER_TRACK_WIDTH`, else `default`.
pub fn width_for(seed: u64, default: f32) -> f32 {
    if PER_TRACK_WIDTH.load(Ordering::Relaxed) {
        universe::challenge_track::band_width_m(seed).map_or(default, |w| w as f32)
    } else {
        default
    }
}
