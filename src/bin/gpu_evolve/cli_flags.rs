//! Canonical CLI flag registry of `gpu_evolve` — one table, every spelling.
//!
//! The argument loop in `main.rs` is 112 `match` arms deep, and until this table
//! existed each arm carried its flag's name as a bare literal. That made a rename a
//! 112-site edit with no way to check it: a queued battery passing the old spelling
//! would fall through to the `_ => {}` arm and run with the default instead, silently
//! — the class of failure `docs/MIGRATION.md` records for `--pista-held-out`.
//!
//! So the names live here, once. Every arm in `main.rs` matches the CANONICAL
//! (English) name; [`resolve`] maps a deprecated spelling onto it before the match and
//! warns once per alias, so nothing that is already in the queue breaks. Adding a flag
//! is one row here plus one arm there, and `cli_flags_tests.rs` fails if the two drift
//! apart in either direction.
//!
//! Renaming a flag is therefore: change `name`, move the old spelling into `aliases`.
//! Nothing is ever deleted from `aliases` — a run request written months ago is still
//! a valid input.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

/// One canonical flag of `gpu_evolve`, plus every spelling it used to answer to.
#[derive(Debug)]
pub struct Flag {
    /// Canonical English name, spelled exactly as the `match` arm in `main.rs`.
    pub name: &'static str,
    /// Deprecated spellings, still accepted with a warning. Never shrinks.
    pub aliases: &'static [&'static str],
    /// `true` when the argument that follows is this flag's value.
    ///
    /// The parser in `main.rs` does its own `i += 1`; this field is the declaration
    /// that a test checks against it, not a second implementation of it. Hence the
    /// `allow`: nothing on the RUN path reads it, and that is the point — a field the
    /// parser consulted would be a behaviour change, and this pass is a rename.
    #[allow(dead_code)]
    pub takes_value: bool,
    /// One line: what the flag does. Present tense, no leading capital.
    ///
    /// Printed by `gpu_evolve --help`. Unknown arguments fail before GPU startup
    /// so misspelled experiment settings cannot silently select a different arm.
    #[allow(dead_code)]
    pub help: &'static str,
}

/// `takes_value: true`, named so the table below reads as a table.
const VALUE: bool = true;
/// `takes_value: false` — a switch that consumes no argument.
const SWITCH: bool = false;

/// Row constructor, so one flag fits on one line of [`FLAGS`].
const fn flag(
    name: &'static str,
    aliases: &'static [&'static str],
    takes_value: bool,
    help: &'static str,
) -> Flag {
    Flag {
        name,
        aliases,
        takes_value,
        help,
    }
}

/// Every flag `gpu_evolve` accepts, in the order `main.rs` matches them.
///
/// Kept one row per line (`rustfmt::skip`) because it is a table: a reader compares
/// columns down the page, which rustfmt's per-field wrapping would destroy.
#[rustfmt::skip]
pub const FLAGS: &[Flag] = &[
    flag("--school-start-curriculum", &[], VALUE, "adaptive prepared-distance curriculum, e.g. 0,6,18,36,native; full coverage gates"),
    flag("--mutation-profile", &[], VALUE, "mutation contract: legacy or head-only (L2 service rows 5..7, all other genes frozen)"),
    flag("--city-family", &[], VALUE, "experimental grid spacing family: grid, compact or wide; requires city-seed"),
    flag("--city-lane-rule", &[], VALUE, "grid lane-side convention: legacy (v1, mirrored between axes) or consistent (ring rule on every street)"),
    flag("--city-seed", &[], VALUE, "explicit city environment seed, independent from evolutionary seed"),
    flag("--research-body", &[], VALUE, "controlled morphology comparison: fixed, random per generation, or evolved; metabolism genes neutral"),
    flag("--school-start-distance-m", &[], VALUE, "prepared pickup or onboard delivery start distance, 0..120 metres; service-v2 bench only"),
    flag("--school-service-course", &[], VALUE, "complete short delivery course, trip distance 12..96 metres in 3m cells; service-v2 bench only"),
    flag("--school-cross-city", &[], SWITCH, "four deterministic empty-pickup long delivery tasks; service-v2 bench, navigation v4/v5 only"),
    flag("--research-controller", &[], VALUE, "controller ablation: native (default) or linear sensory wave; GPU only"),
    flag("--silence-channels", &[], VALUE, "sensory channels read as 0 by the brain, up to two lo-hi ranges (end exclusive), e.g. 0-16,128-160 = retina pools + HD retina"),
    flag("--school-retain-skills", &[], VALUE, "reserve 1..16 offspring slots for proven archived skills; fresh school bench only"),
    flag("--driving-diagnostics", &[], SWITCH, "record contacts and selected sensory/brain snapshots"),
    flag("--shadow-host-check", &[], SWITCH, "gputick: recompute life, impact and the post-tick chain on the host and exit on any bit difference"),
    flag("--shadow-inject", &[], VALUE, "gputick test only: flip one bit of a GPU value (life|fuel|laps|impact|checkpoint|odometer_step|odometer_total|center_prog|wp_near|joy_tick|joy_streak|yaw|sensor):TICK:CAR before the shadow comparison"),
    flag("--host-sensors", &[], SWITCH, "gputick: keep the host sensor/yaw/odometer path (reproduces the S4/old ruler bit for bit)"),
    flag("--sense-compare", &[], SWITCH, "gputick: also compute the host sensors on the same state and report per-family differences"),
    flag("--shadow-sense-every", &[], VALUE, "gputick: with --shadow-host-check, compare every GPU sensor bit for bit with the host every N ticks (default 64)"),
    flag("--test-panic-tick", &[], VALUE, "gputick S6c test hook (batch scenario line with --batch-test-hooks): panic at the start of this tick"),
    flag("--slow-kinematics", &[], VALUE, "slow-brain input mapping: canonical (default) | legacy"),
    flag("--wall-probes", &[], VALUE, "CPU wall-distance sampling: continuous (default) | legacy"),
    flag("--vision-being", &[], VALUE, "being index for sensory/brain snapshots (default 0)"),
    flag("--vision-every", &[], VALUE, "snapshot cadence in ticks (default 16)"),
    flag("--ablate", &[], VALUE, "counterfactual output mask: cfc:N,l1:N,l2:N"),
    flag("--ablate-being", &[], VALUE, "population slot targeted by --ablate (default 0)"),
    flag("--ablate-from-tick", &[], VALUE, "first world tick eligible for --ablate"),
    flag("--erase-fast-memory", &[], SWITCH, "erase native sensory CfC state before each decision"),
    flag("--beings",                      &["--seres"],                    VALUE,  "beings per generation (default 60)"),
    flag("--ticks",                       &[],                             VALUE,  "ticks per generation (default 20000)"),
    flag("--gens",                        &[],                             VALUE,  "generations to run (default 100)"),
    flag("--sigma",                       &[],                             VALUE,  "mutation sigma (default 0.05)"),
    flag("--motor-p-mutate",              &[],                             VALUE,  "mutation probability for throttle/steer/brake L2 rows"),
    flag("--motor-sigma",                 &[],                             VALUE,  "mutation sigma for throttle/steer/brake L2 rows"),
    flag("--p-mutate",                    &[],                             VALUE,  "per-gene mutation probability (default 0.02)"),
    flag("--hip-p",                       &[],                             VALUE,  "per-gene mutation probability of the hippocampus block"),
    flag("--hip-sigma",                   &[],                             VALUE,  "mutation sigma of the hippocampus block"),
    flag("--no-slow",                     &["--sem-lento"],                SWITCH, "ablate the slow brain (control arm)"),  // check-language: allow
    flag("--l1-alive",                    &["--l1-vivos"],                 VALUE,  "keep only the N most alive L1 neurons"),
    flag("--resume-mix",                  &["--retomar-mix"],              VALUE,  "L1/L2 weight multiplier for resumed children; 1 preserves checkpoint weights"),
    flag("--switch-on-complete",          &["--trocar-ao-completar"],      VALUE,  "laps to complete before the track is switched"),
    flag("--curriculum-min-speed",        &["--curriculo-veloc-min"],      VALUE,  "minimum speed the curriculum demands, m/s"),
    flag("--tau-hetero",                  &[],                             SWITCH, "seed a heterogeneous tau bank"),
    flag("--tau-bank",                    &["--banco-tau"],                VALUE,  "tau bank parametrisation: free | log-fixed | spectral"),
    flag("--no-spectral-init",            &["--sem-init-espectral"],       SWITCH, "L1 is born raw, without the spectral gain (control arm)"),  // check-language: allow
    flag("--driving-reflex-birth",        &[],                             SWITCH, "experimentally seed sparse evolvable body reflexes at birth"),
    flag("--no-driving-reflex-birth",     &[],                             SWITCH, "use the default fully random motor pathways at birth"),
    flag("--evolving-sensors",            &["--sensores-evolutivos"],      SWITCH, "let FOV, ranges and lookaheads mutate"),
    flag("--snapshot-every", &[], VALUE, "save full organism runtime every N ticks; zero disables"),
    flag("--resume-state", &[], VALUE, "resume an organism runtime checkpoint directory"),
    flag("--scenario", &[], VALUE, "race-v1 or organism-taxi-v1; explicit body/world interface version"),
    flag("--ecology",                     &[], SWITCH, "bounded in-episode births paid from parent fuel; native brain"),
    flag("--ecology-founders",            &[], VALUE, "initial living beings; other slots are vacant"),
    flag("--ecology-maturity-ticks",      &[], VALUE, "minimum parent age and cooldown (default 640 ticks)"),
    flag("--ecology-min-progress",        &[], VALUE, "minimum signed track progress for reproduction (default 20 metres)"),
    flag("--plasticity",                  &[], SWITCH, "resident bounded motor plasticity; cleared at birth"),
    flag("--evolve-learning",             &[], SWITCH, "mutate inherited learning-rule parameters; enables plasticity"),
    flag("--development",                 &[], SWITCH, "age/energy-dependent neural development"),
    flag("--evolving-topology",            &[], SWITCH, "evolve bounded neuron/connection capacity masks"),
    flag("--adaptive-curriculum",          &[], SWITCH, "training-only mastery frontier with archive regression probes"),
    flag("--evolving-body",               &[],                             SWITCH, "evolve inherited engine/brake capacities with physical costs; requires --fuel"),
    flag("--fixed-body",                  &[],                             SWITCH, "express the historical car even when DNA carries body genes (default)"),
    flag("--fixed-sensors",               &["--sensores-fixos"],           SWITCH, "hold every sensor at SENSOR_DEFAULTS (default, control arm)"),
    flag("--no-neuron-memory",            &["--sem-memoria-neuronal"],     SWITCH, "freeze per-neuron memory at alpha = 0 (control arm)"),  // check-language: allow
    flag("--no-neuron-period",            &["--sem-periodo-neuronal"],     SWITCH, "freeze the per-neuron period of L1 (control arm)"),  // check-language: allow
    flag("--no-neuron-threshold",         &["--sem-limiar-neuronal"],      SWITCH, "freeze the per-neuron threshold of L1 (control arm)"),  // check-language: allow
    flag("--no-heterogeneous-activation", &["--sem-ativacao-heterogenea"], SWITCH, "freeze the per-neuron activation choice (control arm)"),  // check-language: allow
    flag("--hippocampus-sector",          &["--hipocampo-setor"],          SWITCH, "turn the sector hippocampus on, and its mutation with it"),
    flag("--hippocampus-erase",           &["--hipocampo-apagar"],         SWITCH, "erase the sector memory between laps"),
    flag("--no-hippocampus",              &["--sem-hipocampo"],            SWITCH, "force the hippocampus off (control arm; wins if it comes last)"),  // check-language: allow
    flag("--symmetric-center",            &["--centro-simetrico"],         SWITCH, "charge backwards progress in the `centro` fitness"),
    flag("--out-beta",                    &[],                             VALUE,  "output fatigue strength; 0 disables it"),
    flag("--output-gain",                 &["--ganho-saida"],              VALUE,  "gain applied to l2_raw/bypass before the tanh"),
    flag("--norm-l2-by-deviation",        &["--norm-l2-por-desvio"],       SWITCH, "normalise l2_raw by its own standard deviation (default)"),
    flag("--no-norm-l2-by-deviation",     &["--sem-norm-l2-por-desvio"],   SWITCH, "historical L2 path, unnormalised (control arm)"),  // check-language: allow
    flag("--pilot",                       &["--piloto"],                   VALUE,  "ghost-pilot gain; diagnostic, not production"),
    flag("--pilot-thr",                   &["--piloto-thr"],               VALUE,  "throttle the ghost pilot holds"),
    flag("--steer-fixed",                 &["--steer-fixo"],               VALUE,  "override steering with a constant"),
    flag("--steer-scale",                 &["--steer-escala"],             VALUE,  "scale the steering command"),
    flag("--pilot-sensor",                &["--piloto-sensor"],            VALUE,  "sensor gain of the ghost pilot"),
    flag("--thr-fixed",                   &["--thr-fixo"],                 VALUE,  "override throttle with a constant"),
    flag("--seed",                        &[],                             VALUE,  "population seed"),
    flag("--wall-cost",                   &[],                             VALUE,  "fitness metres charged per second near a wall (default 2)"),
    flag("--impact-cost",                 &[],                             VALUE,  "fitness metres charged per kilojoule dissipated in impacts (default 1)"),
    flag("--cost-gate-progress",          &[],                             VALUE,  "hold wall/impact cost at zero until the population median fitness reaches this many metres"),
    flag("--brain-skip",                  &[],                             VALUE,  "run the brain once every N ticks"),
    flag("--kernel-profile",              &["--perfil-kernel"],            VALUE,  "kernel profiling level"),
    flag("--wall-life",                   &[],                             VALUE,  "life lost per wall contact"),
    flag("--wiring-tail",                 &["--fiacao-cauda"],             VALUE,  "how many tail weights the wiring cost looks at"),
    flag("--wiring-cost",                 &["--custo-fiacao"],             VALUE,  "fitness cost per unit of wiring"),
    flag("--rpm-cost",                    &["--custo-rpm"],                VALUE,  "fitness cost per unit of RPM"),
    flag("--stag-life-drain",             &[],                             VALUE,  "life drained while stagnant"),
    flag("--same-start",                  &[],                             SWITCH, "every being starts at the same waypoint"),
    flag("--fixed-spawn-slots",           &[],                             SWITCH, "organism city: keep the being->spawn slot map fixed across generations (default rotates by hash(generation, seed))"),
    flag("--navigation-observation",      &[],                             VALUE,  "organism city taxi channels: v2 (dx/dz per 100 m, default) or v3 (body-frame direct direction), or v4 (local road direction), v5 (road preview bearing); compressed route distance; v6 hides every station/task position (ghost bench only)"),
    flag("--ghost-bench",                 &[],                             VALUE,  "carro-vivo bench: K shared starts per generation, slot s uses start (s % K + gen*K) % pool; taxi motor bench, no car-to-car contact, depot-free stations, hidden home"),
    flag("--ghost-start-pool",            &[],                             VALUE,  "ghost bench: number of evenly spread lane starts (>= 150 m from the home) the batch of K rotates through (default K)"),
    flag("--ghost-start",                 &[],                             VALUE,  "ghost bench fixture start x,z,forward_x,forward_z (repeatable; replaces the automatic pool)"),
    flag("--ghost-home",                  &[],                             VALUE,  "ghost bench hidden home x,z in metres (default: the lane slot farthest from every station)"),
    flag("--ghost-station-rotation",      &[],                             VALUE,  "ghost bench station layout: station i on intersection (c_i, c_(2i+1+R) mod n), default R=0"),
    flag("--frozen-life",                 &[],                             SWITCH, "organism body: fuel/water/material never drawn; fatigue and wear frozen, no repair; maturity keeps its clock unpaid; metabolism still reported; integrity still falls with impacts"),
    flag("--mod-inputs",                  &[],                             VALUE,  "modular brain (#290): input channels, e.g. walls,speed or curve,line,76-77 (presets walls speed body curve line approach, family names, all); turns the modular brain on for a from-scratch population"),
    flag("--mod-layers",                  &[],                             VALUE,  "modular brain layers bottom-up, e.g. liquid:16:1-8,liquid:8:32-512,static:16 (tau in ticks); none or absent = M0 inputs->motor"),
    flag("--mod-mutate",                  &[],                             VALUE,  "modular mutation scope: all (default) or new (only the layer added by the last mod_plug and its motor columns)"),
    flag("--mod-p",                       &[],                             VALUE,  "modular per-weight mutation probability (default 0.1)"),
    flag("--mod-sigma",                   &[],                             VALUE,  "modular mutation gaussian sigma (default 0.1)"),
    flag("--mod-intent-dump",             &[],                             SWITCH, "write {out}/mod_intents.bin: raw intents[0..3] of every car every tick (f32 LE), for tick-by-tick identity checks"),
    flag("--liquid-bypass-rows",          &[],                             VALUE,  "slot ranges (e.g. 0-39,80) whose fast liquid filter is bypassed: filter output = input, state untouched"),
    flag("--parked-rows",                 &[],                             VALUE,  "organism slot ranges driven as the parked reference R0: applied throttle forced to 0"),
    flag("--bench-stage",                 &[],                             VALUE,  "carro-vivo stage file (JSON, carro-vivo-stage-v1): groups of brains in one run, tau seeded and optionally locked per group, selection = mean U over the K ghost replicas, evolution inside each group only"),
    flag("--bench-population",            &[],                             VALUE,  "carro-vivo population list: lines `label group arch path` (arch: default, no-liquid, parked); genomes loaded with the --resume parser"),
    flag("--bench-exam",                  &[],                             VALUE,  "carro-vivo fixed exam S200 (JSON written by --bench-exam-write); training uses its 160 training scenarios"),
    flag("--bench-exam-sha256",           &[],                             VALUE,  "lock of --bench-exam: sha256 of the file; any other content is rejected"),
    flag("--bench-exam-write",            &[],                             VALUE,  "generate S200 (50 starts x 4 bodies, 10 starts held out) from this run's ghost world, write it, print its sha256 and exit without GPU work"),
    flag("--bench-eval",                  &[],                             VALUE,  "evaluation only: every --bench-population genome on every exam scenario of the split (all, test or train), --beings cars per batch, one batch per generation"),
    flag("--bench-checkpoint",            &[],                             SWITCH, "carro-vivo stage: after every generation (the last one too) write the next population to {out}/bench_checkpoint/genNNNN (two newest kept)"),
    flag("--bench-resume",                &[],                             VALUE,  "carro-vivo stage: continue from a --bench-checkpoint directory of the same run (same fingerprint, stage and exam); generation numbering and start rotation continue"),
    flag("--replay-gens",                 &[],                             VALUE,  "absolute generations whose replay is recorded (e.g. 0,30,59) or `none`; replaces the --replay-every rule"),
    flag("--taxi-reference-witness",      &[],                             SWITCH, "organism-taxi-v1 scripted reference controller; one being, one generation, never an evolution arm"),
    flag("--school",                      &[],                             VALUE,  "GPU-judged organism lesson: move, stop, turn_near, turn_far, approach_passenger, pickup, navigate_with_passenger or delivery"),
    flag("--school-mode",                 &[],                             VALUE,  "bench (passengers and taxi-taxi contacts off, fitness = lesson score) or life (judge only, taxi fitness)"),
    flag("--school-horizon",              &[],                             VALUE,  "judged ticks per lesson attempt (default: the generation tick budget)"),
    flag("--school-eval-starts",          &[],                             VALUE,  "deterministic starts evaluated per genome before school selection (default 1)"),
    flag("--school-curriculum",           &[],                             VALUE,  "lesson schedule over generations: adaptive (advance on competence) or uniform (cycle the list)"),
    flag("--school-lessons",              &[],                             VALUE,  "comma-separated curriculum lessons (default: all eight motor and taxi-service lessons)"),
    flag("--school-advance-p",            &[],                             VALUE,  "adaptive curriculum: minimum per-start success rate over a complete pool window (legacy: generation mean; default 0.5)"),
    flag("--school-advance-gens",         &[],                             VALUE,  "adaptive curriculum: consecutive competent coverage windows before the next lesson (legacy: generations; default 2)"),
    flag("--school-start-fold",           &[],                             VALUE,  "lesson starts taken from all, train, validation or test (candidate index mod 3)"),
    flag("--school-shared-start",         &[],                             VALUE,  "all beings of a generation judged on one lesson start of the fold: rotate (candidate = generation mod count) or fixed (candidate 0); default one start per slot, rotated by hash (docs/SCHOOL-SHARED-START-20260922.md)"),
    flag("--school-service-legacy", &[], SWITCH, "reproduce service-v1 judging; default service-v2 preserves exploration and accepts canonical taxi transitions"),
    flag("--school-stop-shaping",         &[],                             SWITCH, "stop lesson: score also pays 300*(1 - slowest speed inside / v_min) + 200*(longest near-stop dwell / hold_ticks); strict success is unchanged (docs/SCHOOL-STOP-SHAPING-20260922.md)"),
    flag("--school-stop-shaping-ref-mps", &[],                             VALUE,  "stop lesson: reference speed of the slowing term, 300*(1 - slowest speed inside / ref) (default: the contract's v_min, 3 m/s); a higher value pays slowing while still fast; requires --school-stop-shaping"),
    flag("--school-deadline-frac",        &[],                             VALUE,  "judging deadline as a fraction of the horizon in (0,1]; an attempt still open there closes as failure 16 (open_at_deadline) instead of truncation 3, so never arriving is no longer free (docs/GAP-SWEEP-20260924.md P0-1); off by default"),
    flag("--school-select",               &[],                             VALUE,  "selection score over the K starts of a genome: mean (default: mean minus the worst failure penalty) or worst (lowest start score; a one-start specialist cannot win) — requires --school-eval-starts >= 2"),
    flag("--school-start-pool",           &[],                             VALUE,  "lesson start candidates loaded for K > 1 (default K, which makes the per-generation rotation a no-op); N >= K rotates the batch of K through N starts (docs/GAP-SWEEP-20260924.md P0-2)"),
    flag("--organism-legacy-tire-frame", &[], SWITCH, "organism-taxi-v1: reproduce historical front-wheel force signs for paired regression; corrected power-conjugate frame is default"),
    flag("--organism-powertrain-v2", &[], SWITCH, "organism taxi: first-gear birth, load stall, paid explicit starter (intent9), shifted torque and versioned engine sensors78..80"),
    flag("--organism-brake-priority", &[], SWITCH, "explicit taxi pedal contract: positive brake owns the actuator without throttle cancellation; unsigned exclusive pedals only"),
    flag("--organism-stable-wheels", &[], SWITCH, "organism-taxi-v1: implicit wheel integration and immediate TCS cut / 100ms torque recovery; explicit opt-in for matched evaluation"),
    flag("--organism-legacy-pedals",      &[],                             SWITCH, "organism-taxi-v1: drop the body flags made unconditional by 43f0b44 (exclusive pedals, low-speed brake, static rest) for a paired A/B; off by default"),
    flag("--organism-signed-brake",       &[],                             SWITCH, "organism-taxi-v1: negative fast-brake logit becomes drive in the exclusive net instead of being clipped (removes the brake row's dead zone); off by default; incompatible with --organism-legacy-pedals"),
    flag("--school-stop-envelope-clamp-m", &[],                            VALUE,  "stop lesson: clamp of the braking-envelope excess integral in metres (default 6); penalty = -100*clamp(excess/clamp); requires --school-stop-envelope"),
    flag("--school-stop-envelope",        &[],                             SWITCH, "stop lesson: score also pays 200*(ticks under the braking envelope / ticks in the braking zone) - 100*clamp(excess integral / clamp, default 6 m, see --school-stop-envelope-clamp-m); envelope v_allow(d)=sqrt(v_stop^2+2*a_ref*(d-r_goal)), a_ref 2 m/s^2 measured; strict success is unchanged (docs/SCHOOL-STOP-ENVELOPE-20260923.md)"),
    flag("--school-stop-zone-entry-min-mps", &[],                          VALUE,  "stop lesson: the speed at the first entry into the braking zone (area_radius + v_min^2/(2 a_ref) = 6.25 m) must be at least this, else failure 17 zone_entry_slow; turns v_min from 'once, anywhere' into 'still at approach speed where braking starts' (docs/SCHOOL-STOP-CONTRACT-AB-20260924.md); default off; requires --school"),
    flag("--feedback-mode",               &[],                             VALUE,  "online reward composition: legacy (asymmetric energy term, default), symmetric (energy both ways, paid money as cost) or progress (symmetric plus same-key task progress)"),
    flag("--plasticity-freeze-after",     &[],                             VALUE,  "tick from which the plastic residual is applied but no longer updated; needs --plasticity"),
    flag("--help",                        &[],                             SWITCH, "print this flag table and exit"),
    flag("--social-sensors",              &[],                             SWITCH, "enable population-relative proximity inputs for multi-being worlds"),
    flag("--random-start",                &["--largada-aleatoria"],        SWITCH, "one random start waypoint, shared by the whole population"),
    flag("--damage",                      &["--dano"],                     VALUE,  "damage scale; 0 disables it"),
    flag("--sensory-noise",               &["--ruido-sensorial"],          VALUE,  "sigma of the gaussian noise added to the sensory wave"),
    flag("--dropout-noise",               &["--ruido-dropout"],            VALUE,  "probability a sensory channel is dropped"),
    flag("--weather",                     &["--clima"],                    VALUE,  "grip multiplier (1.0 = dry)"),
    flag("--weather-freq",                &["--clima-freq"],               VALUE,  "frequency the grip multiplier oscillates at, Hz"),
    flag("--wind",                        &["--vento"],                    VALUE,  "wind vector; takes TWO values, x and z"),
    flag("--ghost",                       &["--fantasma"],                 SWITCH, "life bonus for running ahead of the previous champion"),
    flag("--ladder",                      &["--escada"],                   SWITCH, "automatic difficulty ladder (see ladder module)"),
    flag("--interoception",               &["--interocepcao"],             SWITCH, "publish the eight body values into the sensory wave"),
    flag("--resource-scarce",             &["--recurso-escasso"],          VALUE,  "number of energy stations, fewer than the beings"),
    flag("--resource-load",               &["--recurso-carga"],            VALUE,  "energy a station holds"),
    flag("--resource-regen",              &["--recurso-regen"],            VALUE,  "station regeneration per second"),
    flag("--resource-radius",             &["--recurso-raio"],             VALUE,  "station radius, metres"),
    flag("--resource-transfer",           &["--recurso-transfer"],         VALUE,  "station transfer rate"),
    flag("--predator",                    &["--predador"],                 VALUE,  "predator speed as a fraction of the being's"),
    flag("--predator-drain",              &["--predador-dreno"],           VALUE,  "life the predator drains per second"),
    flag("--predator-radius",             &["--predador-raio"],            VALUE,  "predator reach, metres"),
    flag("--predator-perception",         &["--predador-percep"],          VALUE,  "distance at which the being perceives the predator, metres"),
    flag("--predator-grace",              &["--predador-gracia"],          VALUE,  "grace ticks before the predator starts hunting"),
    flag("--predator-spawn",              &["--predador-spawn"],           VALUE,  "how far behind the being the predator spawns, metres"),
    flag("--tire-thermal",                &["--pneu-termico"],             VALUE,  "thermal tire model gain; 0 disables it"),
    flag("--sensor-cost",                 &["--custo-sensor"],             VALUE,  "fitness cost per unit of sensor reach"),
    flag("--sensor-cost-k",               &["--custo-sensor-k"],           VALUE,  "exponent of the sensor cost"),
    flag("--sensor-cost-cap",             &["--custo-sensor-cap"],         VALUE,  "ceiling of the sensor cost"),
    flag("--pilot-formula",               &["--piloto-formula"],           VALUE,  "path to a closed-form pilot"),
    flag("--pilot-forge",                 &["--piloto-forja"],             VALUE,  "path to a forged pilot"),
    flag("--random-gate",                 &["--portao-aleatorio"],         VALUE,  "probability a region gate is randomised"),
    flag("--gate-seed",                   &["--portao-semente"],           VALUE,  "seed of the random region gate"),
    flag("--life-earn",                   &[],                             VALUE,  "life earned per metre"),
    flag("--width",                       &[],                             VALUE,  "track width, metres (default 18)"),
    flag("--fitness",                     &[],                             VALUE,  "fitness mode"),
    flag("--steer-alpha",                 &[],                             VALUE,  "steering low-pass alpha"),
    flag("--motor-head",                  &[],                             VALUE,  "native motor transfer: spline or linear"),
    flag("--throttle-arbitration",        &[],                             VALUE,  "native throttle merge: legacy or signed"),
    flag("--reverse-controller-v2",       &[],                             SWITCH, "use the corrected bounded reverse controller (default)"),
    flag("--legacy-reverse-controller",   &[],                             SWITCH, "use the historical reverse controller as a control arm"),
    flag("--fuel-auto",                   &[],                             VALUE,  "size the tank from the refuelling interval with factor k; enables fuel"),
    flag("--fuel",                        &[],                             SWITCH, "enable the fuel model"),
    flag("--no-fuel",                     &[],                             SWITCH, "disable fuel explicitly (fuel is off by default)"),
    flag("--fuel-tank",                   &[],                             VALUE,  "tank size, tank units; enables fuel"),
    flag("--refuel-lap-only",             &[],                             SWITCH, "refuel on lap close only, not on every sector"),
    flag("--audit-vision",                &["--auditar-visao"],            SWITCH, "audit what the retina actually sees"),
    flag("--retina-road-view",            &[], VALUE, "opt-in physical retina with log ground sampling 4..N metres (20..300); other sensors unchanged"),
    flag("--retina-centered-grid", &[], SWITCH, "diagnostic centered cell registration with legacy pitches and wall-range encoding; incompatible with retina-road-view"),
    flag("--retina-range",                &[],                             VALUE,  "how far the retina and every metric sensor reach, metres (default 33.3)"),
    flag("--retina-beings",               &[],                             SWITCH, "the retina also occludes on other beings' bodies (docs/RETINA-BEINGS.md)"),
    flag("--start-formation",             &[],                             SWITCH, "start beings in a non-overlapping formation at one waypoint"),
    flag("--no-holes",                    &["--sem-buracos"],              SWITCH, "remove the intentional holes from the track"),  // check-language: allow
    flag("--gearbox-curriculum",          &["--cambio-curriculo"],         SWITCH, "raise the gear ceiling along the curriculum"),
    flag("--gearbox-ceiling",             &["--cambio-teto"],              VALUE,  "highest gear allowed, 2..6"),
    flag("--gearbox",                     &["--cambio"],                   VALUE,  "gearbox mode: travado | auto | neural"),
    flag("--l2-freeze-blind",             &["--l2-congelar-cegas"],        SWITCH, "freeze the mutation of the L2 rows nothing reads (default)"),
    flag("--no-l2-freeze-blind",          &[],                             SWITCH, "allow unused L2 rows to mutate (control arm)"),
    flag("--region-mask",                 &["--mascara-regioes"],          SWITCH, "directed regions: the reference ceiling of M3 (default)"),
    flag("--no-region-mask",              &[],                             SWITCH, "disable the default directed region mask"),
    flag("--tau-seeded",                  &["--tau-semeado"],              SWITCH, "seed tau per region block instead of uniformly (default)"),
    flag("--no-tau-seeded",               &[],                             SWITCH, "disable the default region-specific tau seed"),
    flag("--real-peripheral-vision",      &["--visao-periferica-real"],    SWITCH, "ch144-159 look at the retina edges instead of copying the fovea"),
    flag("--forward-fan",                 &[],                             SWITCH, "visao: 16 DDA rays over +-45 deg to 150 m (ch144-159), side rays +-67.5 deg (ch92/93), rear rays 40 m (ch61-63); log distance code"),
    flag("--obstacles",                   &[],                             SWITCH, "visao step B: a surprise 2x2-cell box per car appears d = clamp(v*T, 10, 45) m ahead on its lane; seen by probes, fan, retina, grid samplers; collides; {out}/obstacles.jsonl"),
    flag("--obstacle-seed",               &[],                             VALUE,  "visao step B: schedule seed (default 1)"),
    flag("--obstacle-spacing",            &[],                             VALUE,  "visao step B: base spacing M metres between events, event gap U[M, 5M/3] (default 450)"),
    flag("--obstacle-warn",               &[],                             VALUE,  "visao step B: warning time LO-HI seconds, T ~ U[LO, HI] (default 1.0-1.5)"),
    flag("--obstacle-size",               &[],                             VALUE,  "visao step B: box side in grid cells, 1..=4 (default 2 = 6 m)"),
    flag("--obstacle-blind",              &[],                             SWITCH, "visao step B test control: the box collides but no sensor or retina sees it"),
    flag("--vision-dump",                 &[],                             VALUE,  "visao: write {out}/vision_dump.csv every N ticks (host vision rows of every car: 21 ray distances, log codes, signed speed, gear); host-only"),
    flag("--reverse-shift-time",          &[],                             VALUE,  "visao: with --manual-reverse, seconds a change of direction spends in neutral (no drive), default 0.3"),
    flag("--manual-reverse",              &[],                             SWITCH, "visao: no automatic reverse; the reverse gear is a brain output (brain A intent[5], modular 4th motor row); senses ch89 reverse engaged, ch91 signed speed, ch61-63 rear rays"),
    flag("--honest-car",                  &[],                             SWITCH, "carro: needs --manual-reverse (and --no-slow for brain A); all of --no-control-damage --brake-to-zero --brake-torque 12000 --engine-strain --steer-rate 2 --throttle-rate 5 --brake-rate 6.67 --impact-life-cost 4 --no-life-regen --damage-kills --hole-physics --honest-grip, plus --motor-head linear --out-beta 0 --steer-alpha 1"),
    flag("--no-control-damage",           &[],                             SWITCH, "carro: no hidden D4 damage (rpm excess, wall close); damage never scales throttle or steering"),
    flag("--single-pedal",                &[],                             SWITCH, "carro (NOT in --honest-car since #313): ONE signed pedal on output row 0 (+ throttle, - brake, 0 coast), the brake works down to 0 m/s; output row 2 is not read; refused with the slow brain on (use --no-slow) or the hippocampus"),
    flag("--steer-rate",                  &[],                             VALUE,  "carro: steering travel limit per second (2 = lock to lock in 1 s); 0 = none"),
    flag("--throttle-rate",               &[],                             VALUE,  "carro: throttle pedal travel limit per second; 0 = none"),
    flag("--brake-rate",                  &[],                             VALUE,  "carro: brake pedal travel limit per second; 0 = none"),
    flag("--impact-life-cost",            &[],                             VALUE,  "carro: life ticks lost per kJ of wall impact energy"),
    flag("--hole-life-cost",              &[],                             VALUE,  "carro: fraction of the life capacity lost per hole contact (default 1/3)"),
    flag("--no-life-regen",               &[],                             SWITCH, "carro: life never increases: no life earned by progress (budget = the whole episode, like --life-earn 0); hits and holes cost life for good"),
    flag("--damage-kills",                &[],                             SWITCH, "carro: damage >= 1 kills (also the D4 path)"),
    flag("--hole-physics",                &[],                             SWITCH, "carro: over a hole cell grip x0.4, drag 0.5/s, yaw kick 3 rad/s^2 and wheel pull 0.08 rad to a deterministic side"),
    flag("--honest-grip",                 &[],                             SWITCH, "carro C7: no lateral scrub outside the tyre model (it gave 2.4-3.3 g against a ~1.8 g tyre limit); the tyres are the only sideways force"),
    flag("--brake-to-zero",               &[],                             SWITCH, "carro #313: the brake works at every speed (no 2 m/s gate); two independent pedals stay"),
    flag("--brake-torque",                &[],                             VALUE,  "carro #313: total brake torque at full pedal, N m (historical body 4000); 0 = the body's"),
    flag("--engine-strain",               &[],                             SWITCH, "carro #313: throttle held by the brakes strains the drivetrain: damage += 0.2/s x min(drive, brake torque)/4000 N m; sensed on ch70 (damage) and ch74 (strain)"),
    flag("--fuel-rate",                   &[],                             VALUE,  "carro C5: fuel consumption multiplier (> 0; absent = historical)"),
    flag("--hole-density",                &[],                             VALUE,  "carro C5: multiplier on the number of intentional holes of each track (0..16; 1 = historical; extra holes on the next sharpest turns)"),
    flag("--no-traction-control",         &[],                             SWITCH, "junto-fix (opt-in, owner decision pending): physics traction control off (bit 4, and bounded TCS bit 12): the engine torque is never cut by the rear wheel slip"),
    flag("--sense-wheel-slip",            &[],                             SWITCH, "junto-fix (opt-in): ch73 = largest |wheel slip ratio| of the last physics step, floor(127 |s|) (127 = a wheel locked or spinning); replaces on_grass (constant 0 on walled race tracks); race path only"),
    flag("--sense-steer-limit",           &[],                             SWITCH, "junto-fix (opt-in): ch124 = current steering lock as a fraction of 35 deg (35 below 15 m/s, minus 0.4 deg per m/s above, floor 12), floor(127 msd/35); replaces the is_spinning flag; race path only, refused with body channels"),
    flag("--idle-timeout",                &[],                             VALUE,  "junto-fix #317 (opt-in): stuck clock: a car doing nothing (net displacement under 0.5 m over 2 s, K1; --idle-mode progress: no new best progress) for S seconds is retired (life 0, population idle_retired); sensed on ch75 (fraction of the window used); race path"),
    flag("--idle-min-progress",           &[],                             VALUE,  "junto-fix #317: metres of new best progress that restart the --idle-timeout clock (default 5)"),
    flag("--idle-mode",                   &[],                             VALUE,  "junto-fix F1: still (default: the clock counts ticks whose net displacement over the last 2 s is under 0.5 m; real motion resets it) | progress (old rule: no new best centre-line progress)"),
    flag("--no-progress-timeout",         &[],                             VALUE,  "junto-fix H2 (LEAD SUGGESTION, opt-in): retire a car with no new best centre-line progress (+--idle-min-progress m) for S seconds even if it moves; independent of --idle-timeout; sensed on ch127 (replaces the joy streak)"),
    flag("--end-when-all-dead",           &[],                             SWITCH, "junto-fix #317 T2 (opt-in): an evaluation pass whose cars are all dead or retired ends at that tick (no simulated dead time); ticks simulated per pass are printed and recorded"),
    flag("--abuse-kill-s",                &[],                             VALUE,  "junto7 (owner literal, opt-in): while applied throttle |thr| > 0.1 AND applied brake > 0.1 AND engine > 105 C, life drains capacity/(S*64) per tick and the life ceiling drops as much: S seconds accumulated in that state kill (death cause abuse); sensed through life, pedals and engine temperature"),
    flag("--overheat-kill-s",             &[],                             VALUE,  "junto7 (lead SUGGESTION, opt-in): engine at/above 140 C drains life like --abuse-kill-s whatever the pedals: S seconds accumulated kill (death cause overheat)"),
    flag("--life-start-s",                &[],                             VALUE,  "junto7 (opt-in): birth life budget in seconds of earned-life runs (default 30 s = 1920 ticks)"),
    flag("--skip-train-pass",             &[],                             SWITCH, "junto7 (opt-in, needs --tracks-per-gen): the training pass runs on the first multitrack track with the multitrack rules and serves as that track's evaluation (K passes per generation instead of K+1)"),
    flag("--score-intact",                &[],                             SWITCH, "junto7 (lead SUGGESTION, opt-in, needs --tracks-per-gen): per-track fitness multiplied by (1 - final damage) before the min over tracks"),
    flag("--reverse-by-throttle",         &[],                             SWITCH, "junto-fix R1 (owner 12-08): the throttle output is signed: < 0 asks for reverse, > 0 for forward, at any speed; the change passes through neutral for --reverse-shift-time; drive is |throttle| in the engaged direction; implies the --manual-reverse senses (ch89, ch91), refused together with --manual-reverse"),
    flag("--reverse-deadzone",            &[],                             VALUE,  "junto-fix R1 comparison arm (lead suggestion, default 0): |throttle| <= X asks for no direction"),
    flag("--gearbox-road",                &[],                             SWITCH, "junto-fix R2 (owner 12-08): automatic five-gear road box chosen by speed with hysteresis (3rd ~66 km/h, 4th ~106 km/h at redline, 5th beyond); ceiling 6; gear sensed on ch69"),
    flag("--implicit-wheels",             &[],                             SWITCH, "junto-fix F4 (in --honest-car): implicit wheel integration (physics bits 11, 12): no period-2 wheel oscillation at low speed"),
    flag("--engine-torque-scale",         &[],                             VALUE,  "junto-fix F6/G1: multiply the engine torque at birth by X (default 1; needs --honest-car; owner approved 0.4 with --gearbox-road)"),
    flag("--heat-by-load",                &[],                             SWITCH, "junto-fix F6 (lead suggestion, off): engine heat from the delivered torque fraction instead of the pedal (physics bit 18)"),
    flag("--engine-brake-continuous",     &[],                             SWITCH, "junto-fix K3 (LEAD SUGGESTION, off): engine braking continuous in the throttle, (1 - throttle) x 80 N per unit ratio x max_torque/620 (physics bit 19), instead of the full step below 5 % throttle"),
    flag("--holes-per-lap",               &[],                             SWITCH, "junto-fix G2 (owner): a NEW hole layout each time the leader of the pass completes a lap (gauntlet rule, deterministic from run seed, track, lap); nothing changes within 10 m behind / 40 m ahead of any live car; gauntlet tracks only"),
    flag("--holes-redraw-every-m",        &[],                             VALUE,  "junto-fix G2: a new hole layout each D metres of the leader's progress (same rule and protection as --holes-per-lap; testable before any car laps)"),
    flag("--neuromod-regions",            &["--neuromod-regioes"],         SWITCH, "M4 region conductor: the slow brain gates regions"),
    flag("--no-neuromod-regions",         &[],                             SWITCH, "disable the slow-brain region conductor (default)"),
    flag("--observe",                     &["--observar"],                 VALUE,  "record the neural chain of being 0 per tick into this path"),
    flag("--record-wave",                 &["--gravar-onda"],              VALUE,  "record the raw 192-channel wave of being 0 into this UWAV path"),
    flag("--curve-portal",                &["--portal-curva"],             SWITCH, "place the checkpoints on the curves instead of uniformly"),
    flag("--slow-steer",                  &[],                             VALUE,  "steering authority granted to the slow brain"),
    flag("--refuel-laps",                 &[],                             VALUE,  "refuel every N laps"),
    flag("--life-cap",                    &[],                             VALUE,  "ceiling on accumulated life"),
    flag("--n-elite",                     &[],                             VALUE,  "elite kept per generation (default 3)"),
    flag("--tourney",                     &[],                             VALUE,  "tournament size (default 3)"),
    flag("--gen-offset",                  &[],                             VALUE,  "generation number the run starts counting from"),
    flag("--activation",                  &["--ativacao"],                 SWITCH, "collect L1/L2 activation metrics and runtime guards"),
    flag("--activation-n",                &["--ativacao-n"],               VALUE,  "sample the activation metrics every N ticks (default 64)"),
    flag("--regions",                     &["--regioes"],                  SWITCH, "cross the activation samples with the local track curvature"),
    flag("--panel",                       &["--painel"],                   SWITCH, "serve the real-time HTTP panel"),
    flag("--panel-port",                  &["--painel-porta"],             VALUE,  "port of the HTTP panel (default 3200); enables the panel"),
    flag("--tracks",                      &["--pistas"],                   VALUE,  "comma-separated training track seeds, rotated per generation"),
    flag("--world",                       &[],                             VALUE,  "parametric WorldSpec (seed=N,radius=..,curves=..,width=..,holes=..,length=..), repeatable, rotated like --tracks"),
    flag("--world-file",                  &[],                             VALUE,  "JSON array of WorldSpec objects, a world pool"),
    flag("--track-held-out",              &["--pista-held-out"],           VALUE,  "track seed reserved for measuring generalisation"),
    flag("--held-out-every",              &["--held-out-cada"],            VALUE,  "measure the held-out track every K generations (default 5)"),  // check-language: allow
    flag("--tracks-per-gen",              &[],                             VALUE,  "evaluate every car on K of the --tracks (or all) each generation; select by the minimum laps over them"),
    flag("--held-out-own-tank",           &[],                             SWITCH, "held-out uses its own track's tank and refuels like training (implied by --tracks-per-gen)"),
    flag("--piece-stats",                 &[],                             SWITCH, "challenge/drill tracks: per piece type entries, completions, speed and where cars end (piece_stats_genNNNN.json)"),
    flag("--replay-every",                &["--replay-cada"],              VALUE,  "write a replay every N generations"),  // check-language: allow
    flag("--fly-map",                     &[],                             VALUE,  "path to a flymap v1 file; required by every other --fly-* flag"),
    flag("--fly-brain",                   &[],                             SWITCH, "the fly map's three commands replace the fast brain's intents"),
    flag("--brain-control",               &[],                             VALUE,  "direct: Fly drives the body; legacy: preserve native and Fly composition"),
    flag("--fly-reflex-alpha",            &[],                             VALUE,  "steering baseline adaptation rate per tick (0 = off)"),
    flag("--fly-reflex-gain",             &[],                             VALUE,  "gain applied to the steering residual after adaptation"),
    flag("--fly-readout-norm",            &[],                             SWITCH, "readout emits the normalised asymmetry index instead of the raw group difference"),
    flag("--fly-spiking",                 &[],                             SWITCH, "GPU-resident delayed LIF fly map drives the three commands (requires v2 pre-CSR)"),
    flag("--fly-tau",                     &[],                             VALUE,  "time constant of the fly rate model, in ticks (default 4)"),
    flag("--fly-p-bind",                  &[],                             VALUE,  "probability a binding gene is redrawn (default 0.05)"),
    flag("--fly-p-off",                   &[],                             VALUE,  "probability a live cell type is pruned (default 0.05)"),
    flag("--fly-p-on",                    &[],                             VALUE,  "probability a pruned cell type comes back (default 0.015)"),
    flag("--fly-sigma",                   &[],                             VALUE,  "sigma of the log-normal step on the fly gain and scale (default 0.1)"),
    flag("--fly-log-every",               &[],                             VALUE,  "print the elite's fly selection every N generations"),
    flag("--fly-spiking-trace",           &[],                             VALUE,  "write compact per-neuron spiking trace for the selected being"),
    flag("--fly-spiking-trace-every",     &[],                             VALUE,  "sample the spiking trace every N ticks (default 64)"),
    flag("--fly-spiking-trace-being",     &[],                             VALUE,  "being index recorded by the spiking trace (default 0)"),
    flag("--fly-eye",                     &[],                             SWITCH, "specific neurons are driven by specific retina pixels (needs a v2 map with the pixel-binding block)"),
    flag("--fly-readout",                 &[],                             VALUE,  "readout source for the three commands: genome | reflex (default genome; reflex needs a v3 map with the reflex-readout block)"),
    flag("--fly-cruise-throttle",         &[],                             VALUE,  "constant throttle used when --fly-readout reflex's throttle slot is NONE (default 0.6)"),
    flag("--fly-reflex-sign",             &[],                             VALUE,  "sign multiplied into the steer command under --fly-readout reflex: 1 or -1 (default 1)"),
    flag("--resume",                      &["--retomar"],                  SWITCH, "resume from the checkpoint in --out"),
    flag("--out",                         &[],                             VALUE,  "output directory"),
];

/// The flag `arg` names, by canonical name or by any deprecated alias. Pure lookup.
///
/// Linear over 112 rows, once per command-line argument — a map would be measurably
/// slower to build than this is to scan.
pub fn canonical(arg: &str) -> Option<&'static Flag> {
    FLAGS
        .iter()
        .find(|f| f.name == arg || f.aliases.contains(&arg))
}

/// [`canonical`], plus a one-time warning on stderr when `arg` is a deprecated alias.
///
/// This is what the argument loop calls. The warning is emitted once per alias per
/// process, so a flag repeated on the command line does not repeat the notice.
pub fn resolve(arg: &str) -> Option<&'static Flag> {
    let found = canonical(arg)?;
    if let Some(alias) = found.aliases.iter().copied().find(|a| *a == arg) {
        warn_once(
            alias,
            &format!("flag `{alias}` is deprecated, use `{}`", found.name),
        );
    }
    Some(found)
}

/// A deprecated spelling of a flag's VALUE, for the flags whose values are an enum.
#[derive(Debug)]
pub struct ValueAlias {
    /// Canonical name of the flag this value belongs to; must appear in [`FLAGS`].
    pub flag: &'static str,
    /// The deprecated value.
    pub alias: &'static str,
    /// The canonical value it maps to.
    pub name: &'static str,
}

/// Row constructor for [`VALUE_ALIASES`].
const fn value_alias(flag: &'static str, alias: &'static str, name: &'static str) -> ValueAlias {
    ValueAlias { flag, alias, name }
}

/// Deprecated values, per flag. Same contract as [`Flag::aliases`]: never shrinks.
#[rustfmt::skip]
pub const VALUE_ALIASES: &[ValueAlias] = &[
    value_alias("--tau-bank", "livre",    "free"),     // check-language: allow
    value_alias("--tau-bank", "log-fixo", "log-fixed"),
    value_alias("--tau-bank", "espectral", "spectral"),
];

/// The canonical spelling of `value` for `flag`, or `None` when it is already
/// canonical (or unknown — the caller still owns validation).
///
/// The pure half of [`resolve_value`], which is what the parser calls; this one exists
/// so a test can assert the mapping without emitting a warning, hence `allow`.
#[allow(dead_code)]
pub fn canonical_value(flag: &str, value: &str) -> Option<&'static str> {
    VALUE_ALIASES
        .iter()
        .find(|v| v.flag == flag && v.alias == value)
        .map(|v| v.name)
}

/// [`canonical_value`], plus a one-time warning naming the flag and both spellings.
pub fn resolve_value(flag: &str, value: &str) -> Option<&'static str> {
    let found = VALUE_ALIASES
        .iter()
        .find(|v| v.flag == flag && v.alias == value)?;
    warn_once(
        found.alias,
        &format!(
            "value `{}` of {} is deprecated, use `{}`",
            found.alias, found.flag, found.name
        ),
    );
    Some(found.name)
}

/// Prints `message` the first time `key` is seen in this process.
///
/// A `Mutex<BTreeSet>` and not a per-row `AtomicBool`: the set is touched at most 112
/// times in the life of a run, and the alternative is a second table to keep in step
/// with the first.
fn warn_once(key: &'static str, message: &str) {
    // gputick S6: per thread, so each scenario of a `--batch` warns like a solo run.
    thread_local! {
        static WARNED: std::cell::RefCell<BTreeSet<&'static str>> =
            const { std::cell::RefCell::new(BTreeSet::new()) };
    }
    WARNED.with(|set| {
        if set.borrow_mut().insert(key) {
            eprintln!("{message}");
        }
    });
}
