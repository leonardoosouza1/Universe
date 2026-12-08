//! gputick S6: N race-v1 scenarios in ONE process.
//!
//! `gpu_evolve --batch FILE` runs one thread per scenario. Each thread runs the normal
//! single-scenario program (`crate::run`) with its own argument vector, its own output
//! folder (same file names as a solo run, `stdout.log` included) and its own per-thread
//! configuration (`tl.rs`). All threads share ONE wgpu device and queue, and every tick the
//! scenarios' command buffers go to the GPU in ONE `queue.submit` (the "round" below).
//!
//! FILE format (one item per line, `#` starts a comment):
//!   shared: <arguments common to every scenario>
//!   scenario <name>: <arguments of this scenario>
//! A scenario line may only carry the per-scenario flags in `PER_SCENARIO`; everything else
//! (brain, body, rules, ticks, generations, population size) must be in `shared:` so it is
//! identical for every scenario — the library keeps some of it in process globals. Flags in
//! `REFUSED` are refused outright (they write process-wide state or are test-only).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Flags a scenario line may set (each takes one value).
pub const PER_SCENARIO: &[&str] = &[
    "--tracks",
    "--seed",
    "--out",
    "--width",
    "--tracks-per-gen",
    "--track-held-out",
    // visao step B: each scenario may draw its own obstacle schedule.
    "--obstacle-seed",
];

/// Test-only per-scenario flags, accepted only when `shared:` carries `--batch-test-hooks`
/// (that flag itself is removed before the scenarios parse their arguments).
pub const TEST_HOOKS: &[&str] = &["--shadow-inject", "--test-panic-tick"];

/// Flags refused in a batch (process-wide side effects, panels, test-only hooks).
pub const REFUSED: &[&str] = &[
    "--batch",
    "--shadow-inject",
    "--auditar-visao",
    "--audit-vision",
    "--painel",
    "--panel",
    "--kernel-profile",
    "--perfil-kernel",
    // gputick S6c (review H2, M2, M3): process-wide state or a fixed output path.
    "--ladder",
    "--escada",
    "--retina-road-view",
    "--observe",
    "--observar",
    "--record-wave",
    "--gravar-onda",
    "--fly-spiking-trace",
    "--test-panic-tick",
];

type Device = (Arc<wgpu::Device>, Arc<wgpu::Queue>, String);

static IN_BATCH: OnceLock<()> = OnceLock::new();
static SHARED_DEVICE: OnceLock<Option<Device>> = OnceLock::new();
static BATCHER: OnceLock<Batcher> = OnceLock::new();
/// gpuloop: `--batch-shared-device` on the `shared:` line restores the S6 layout (one device,
/// one queue, one submission per round). Default: every scenario opens its OWN device.
///
/// Why (measured 12-08, wgpu-core 24.0.5): `queue.submit` takes the device fence lock for
/// writing (`device/queue.rs:1070`) and `device.poll(Maintain::Wait)` holds it for reading
/// while it blocks on the GPU (`device/resource.rs:387-426`, waiting for the LAST submission
/// of any thread). With one shared device a scenario that waits for its readback stops every
/// other scenario from submitting, and the evaluation passes (outside the rounds) wait for
/// each other's work: the scenarios ran one after the other. Separate devices have separate
/// fences; the GPU interleaves their submissions. Results do not depend on the device.
static SHARED_DEVICE_MODE: OnceLock<bool> = OnceLock::new();

thread_local! {
    static ME: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static OWN_DEVICE: std::cell::OnceCell<Option<Device>> = const { std::cell::OnceCell::new() };
}

fn shared_device_mode() -> bool {
    SHARED_DEVICE_MODE.get().copied().unwrap_or(false)
}

/// Solo run: `open()`. Batch: with `--batch-shared-device` the first caller opens the device
/// and every scenario reuses it; otherwise each scenario thread opens (once) its own device.
pub fn device_or(open: impl FnOnce() -> Option<Device>) -> Option<Device> {
    if IN_BATCH.get().is_none() {
        return open();
    }
    if shared_device_mode() {
        return SHARED_DEVICE.get_or_init(open).clone();
    }
    OWN_DEVICE.with(|d| d.get_or_init(open).clone())
}

struct State {
    active: BTreeSet<usize>,
    arrived: BTreeMap<usize, Option<wgpu::CommandBuffer>>,
    round: u64,
    submits: u64,
}

pub struct Batcher {
    state: Mutex<State>,
    cv: Condvar,
}

impl Batcher {
    /// Submits every arrived command buffer (scenario order) when all active scenarios
    /// have arrived. Must be called with the lock held.
    fn try_complete(&self, st: &mut State) {
        if st.arrived.is_empty() || !st.active.iter().all(|id| st.arrived.contains_key(id)) {
            return;
        }
        let buffers: Vec<wgpu::CommandBuffer> =
            std::mem::take(&mut st.arrived).into_values().flatten().collect();
        if !buffers.is_empty() {
            let dev = SHARED_DEVICE.get().and_then(|d| d.as_ref()).expect("shared device");
            // gputick S6c (review H1/L3): a validation panic here would leave every scenario
            // waiting on this round; say so on the real stderr and stop the process.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dev.1.submit(buffers))).is_err() {
                let _ = std::io::Write::write_all(
                    &mut std::io::stderr(),
                    format!("[batch] queue.submit of round {} panicked (scenarios {:?}); aborting the batch\n", st.round, st.active).as_bytes(),
                );
                std::process::exit(70);
            }
            st.submits += 1;
        }
        st.round += 1;
        self.cv.notify_all();
    }

    /// One arrival per tick per active scenario: `Some(cb)` from a fused tick, `None` from a
    /// tick that submitted its own work. Returns once the round has been submitted.
    pub fn arrive(&self, id: usize, cb: Option<wgpu::CommandBuffer>) {
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let my_round = st.round;
        st.arrived.insert(id, cb);
        self.try_complete(&mut st);
        while st.round == my_round {
            st = self.cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    pub fn set_active(&self, id: usize, on: bool) {
        let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if on {
            st.active.insert(id);
        } else {
            st.active.remove(&id);
            self.try_complete(&mut st);
        }
    }

    pub fn submits(&self) -> u64 {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).submits
    }
}

/// The batcher, when the calling thread is a scenario inside its tick loop.
pub fn active() -> Option<(usize, &'static Batcher)> {
    if !ACTIVE.with(|a| a.get()) {
        return None;
    }
    Some((ME.with(|m| m.get())?, BATCHER.get()?))
}

/// Called by `run` around the per-tick loop: inside it this scenario takes part in rounds.
/// Rounds exist only with `--batch-shared-device` (one queue for all scenarios).
pub fn set_tick_loop(on: bool) {
    if !shared_device_mode() {
        return;
    }
    if let (Some(id), Some(b)) = (ME.with(|m| m.get()), BATCHER.get()) {
        ACTIVE.with(|a| a.set(on));
        b.set_active(id, on);
    }
}

/// gpuloop: enters the round protocol around a tick loop that may also be reached from inside
/// another one (the evaluator). Returns whether THIS call switched it on; pass that to
/// `tick_loop_leave`, which then switches it off again (an outer loop is left untouched).
pub fn tick_loop_enter() -> bool {
    if !shared_device_mode() || ME.with(|m| m.get()).is_none() || ACTIVE.with(|a| a.get()) {
        return false;
    }
    set_tick_loop(true);
    true
}

pub fn tick_loop_leave(entered: bool) {
    if entered {
        set_tick_loop(false);
    }
}

fn split_args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

/// Parses and validates the batch file. Returns (shared args, [(name, scenario args)]).
fn parse(text: &str) -> Result<(Vec<String>, Vec<(String, Vec<String>)>), String> {
    let mut shared: Option<Vec<String>> = None;
    let hooks = text.lines().any(|l| {
        let l = l.split('#').next().unwrap_or("").trim();
        l.starts_with("shared:") && l.split_whitespace().any(|a| a == "--batch-test-hooks")
    });
    let mut scenarios = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("shared:") {
            if shared.is_some() {
                return Err(format!("line {}: second `shared:` line", ln + 1));
            }
            shared = Some(split_args(rest).into_iter().filter(|a| a != "--batch-test-hooks" && a != "--batch-shared-device").collect());
        } else if let Some(rest) = line.strip_prefix("scenario ") {
            let (name, args) = rest
                .split_once(':')
                .ok_or_else(|| format!("line {}: `scenario NAME: ARGS` expected", ln + 1))?;
            let name = name.trim().to_string();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                return Err(format!("line {}: bad scenario name `{name}`", ln + 1));
            }
            let args = split_args(args);
            let mut k = 0;
            while k < args.len() {
                let test_hook = hooks && TEST_HOOKS.contains(&args[k].as_str());
                if !PER_SCENARIO.contains(&args[k].as_str()) && !test_hook {
                    return Err(format!(
                        "line {}: `{}` is not a per-scenario flag (allowed: {}); put it in `shared:` so every scenario has it",
                        ln + 1,
                        args[k],
                        PER_SCENARIO.join(" ")
                    ));
                }
                if k + 1 >= args.len() {
                    return Err(format!("line {}: `{}` needs a value", ln + 1, args[k]));
                }
                k += 2;
            }
            if !args.iter().any(|a| a == "--out") {
                return Err(format!("line {}: scenario `{name}` needs --out", ln + 1));
            }
            scenarios.push((name, args));
        } else {
            return Err(format!("line {}: unknown line `{line}`", ln + 1));
        }
    }
    let shared = shared.ok_or("missing `shared:` line")?;
    if std::env::var_os("UNIVERSE_RETINA_TELEMETRY").is_some() {
        return Err("UNIVERSE_RETINA_TELEMETRY is not supported in a batch (one fixed CSV path for every scenario)".into());
    }
    for a in &shared {
        if REFUSED.contains(&a.as_str()) {
            return Err(format!("`{a}` is not supported in a batch (process-wide side effects or test-only)"));
        }
        if PER_SCENARIO.contains(&a.as_str()) && a != "--width" && a != "--tracks-per-gen" && a != "--track-held-out" && a != "--obstacle-seed" {
            return Err(format!("`{a}` belongs on the scenario lines, not in `shared:`"));
        }
    }
    if scenarios.is_empty() {
        return Err("no `scenario` line".into());
    }
    let mut outs = BTreeSet::new();
    for (name, args) in &scenarios {
        let out = args[args.iter().position(|a| a == "--out").unwrap() + 1].clone();
        if !outs.insert(out.clone()) {
            return Err(format!("scenario `{name}`: --out {out} used twice"));
        }
    }
    Ok((shared, scenarios))
}

/// VRAM of this process (amdgpu `drm-memory-vram` in /proc/self/fdinfo), KiB.
fn process_vram_kib() -> Option<u64> {
    let mut best: Option<u64> = None;
    for e in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        if let Ok(text) = std::fs::read_to_string(e.path()) {
            for l in text.lines() {
                if let Some(v) = l.strip_prefix("drm-memory-vram:") {
                    let kib: u64 = v.trim().trim_end_matches("KiB").trim().parse().unwrap_or(0);
                    best = Some(best.map_or(kib, |b: u64| b.max(kib)));
                }
            }
        }
    }
    best
}

/// Entry point of `gpu_evolve --batch FILE`. Returns the process exit code.
pub fn run_batch(file: &str) -> i32 {
    let text = match std::fs::read_to_string(file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR --batch {file}: {e}");
            return 2;
        }
    };
    let (shared, scenarios) = match parse(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR --batch {file}: {e}");
            return 2;
        }
    };
    let shared_device = text.lines().any(|l| {
        let l = l.split('#').next().unwrap_or("").trim();
        l.starts_with("shared:") && l.split_whitespace().any(|a| a == "--batch-shared-device")
    });
    let _ = SHARED_DEVICE_MODE.set(shared_device);
    println!(
        "[batch] device layout: {}",
        if shared_device { "one shared device, one submission per round (--batch-shared-device)" } else { "one device per scenario" }
    );
    let _ = IN_BATCH.set(());
    let _ = BATCHER.set(Batcher {
        state: Mutex::new(State {
            active: BTreeSet::new(),
            arrived: BTreeMap::new(),
            round: 0,
            submits: 0,
        }),
        cv: Condvar::new(),
    });
    // gputick S6c (review H1/M1): a scenario exit is not an error worth a panic message; a
    // real panic is written to that scenario's stdout.log and (default hook, thread name =
    // scenario) to the process stderr.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info.payload().downcast_ref::<ScenarioExit>().is_some() {
            return;
        }
        crate::out_sink::write_sink_only(format_args!("PANIC {info}\n"));
        default_hook(info);
    }));
    let exe = std::env::args().next().unwrap_or_else(|| "gpu_evolve".into());
    println!("[batch] {} scenarios from {file}", scenarios.len());
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let peak = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let monitor = {
        let (stop, peak) = (stop.clone(), peak.clone());
        std::thread::spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(k) = process_vram_kib() {
                    peak.fetch_max(k, std::sync::atomic::Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        })
    };
    let t0 = std::time::Instant::now();
    let mut handles = Vec::new();
    for (id, (name, sargs)) in scenarios.into_iter().enumerate() {
        let mut argv = vec![exe.clone()];
        argv.extend(shared.iter().cloned());
        argv.extend(sargs.iter().cloned());
        let out = sargs[sargs.iter().position(|a| a == "--out").unwrap() + 1].clone();
        println!("[batch] scenario {id} `{name}`: {}", argv[1..].join(" "));
        let name_for_join = name.clone();
        let h = std::thread::Builder::new()
            .name(format!("scenario-{name}"))
            .stack_size(256 << 20)
            .spawn(move || -> i32 {
                let _ = std::fs::create_dir_all(&out);
                if let Err(e) = crate::out_sink::set_file(&std::path::Path::new(&out).join("stdout.log")) {
                    eprintln!("ERROR scenario {name}: stdout.log: {e}");
                    return 1;
                }
                ME.with(|m| m.set(Some(id)));
                let s = std::time::Instant::now();
                // gputick S6c (review H1): a panic or `batch::exit` ends only this scenario.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::run(argv)));
                ACTIVE.with(|a| a.set(false));
                if let Some(b) = BATCHER.get() {
                    b.set_active(id, false);
                }
                let (rc, why) = match result {
                    Ok(()) => (0, String::new()),
                    Err(p) => match p.downcast::<ScenarioExit>() {
                        Ok(e) => (e.0, "exit".to_string()),
                        Err(p) => {
                            let msg = p
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                                .unwrap_or_default();
                            (101, format!("panic: {msg}"))
                        }
                    },
                };
                let secs = s.elapsed().as_secs();
                println!("rc={rc} secs={secs}");
                crate::out_sink::close();
                let done = serde_json::json!({
                    "scenario": name,
                    "rc": rc,
                    "end": why,
                    "secs": secs,
                    "last_tick": LAST_TICK.with(|c| c.get()),
                    "binary_sha256": binary_sha256(),
                    "git_commit": option_env!("UNIVERSE_GIT_COMMIT").unwrap_or("unknown"),
                    "git_dirty": option_env!("UNIVERSE_GIT_DIRTY").unwrap_or("unknown"),
                    "source_sha256": option_env!("UNIVERSE_SOURCE_SHA256").unwrap_or("unknown"),
                });
                let _ = std::fs::write(std::path::Path::new(&out).join("done.json"), done.to_string());
                if rc != 0 {
                    let _ = std::io::Write::write_all(
                        &mut std::io::stderr(),
                        format!("[batch] scenario `{name}` ended with rc={rc} ({why}) at tick {}\n", LAST_TICK.with(|c| c.get())).as_bytes(),
                    );
                }
                rc
            })
            .expect("spawn scenario thread");
        handles.push((name_for_join, h));
    }
    let mut failed: Vec<String> = Vec::new();
    for (name, h) in handles {
        match h.join() {
            Ok(0) => {}
            Ok(rc) => failed.push(format!("{name}(rc={rc})")),
            Err(_) => failed.push(format!("{name}(thread lost)")),
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = monitor.join();
    println!(
        "[batch] done in {:.1} s; rounds submitted: {}; peak process VRAM {:.1} MiB; failed scenarios: {} {:?}",
        t0.elapsed().as_secs_f64(),
        BATCHER.get().map_or(0, Batcher::submits),
        peak.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1024.0
        ,
        failed.len(),
        failed
    );
    if failed.is_empty() { 0 } else { 1 }
}

/// gputick S6c (review H1/M1): `std::process::exit` inside a scenario thread would end every
/// scenario. The binary calls `crate::batch::exit` instead: in a batch it flushes the
/// scenario's output and unwinds the scenario thread with this payload (caught in
/// `run_batch`, which records the code); in a solo run it is `std::process::exit`.
pub struct ScenarioExit(pub i32);

pub fn exit(code: i32) -> ! {
    if ME.with(|m| m.get()).is_some() {
        crate::out_sink::flush();
        std::panic::panic_any(ScenarioExit(code));
    }
    std::process::exit(code)
}

pub fn in_batch() -> bool {
    IN_BATCH.get().is_some()
}

thread_local! {
    static LAST_TICK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Last tick index this scenario started (for `done.json`).
pub fn note_tick(t: usize) {
    LAST_TICK.with(|c| c.set(t));
}

/// sha256 of the running executable (hex), computed once.
pub fn binary_sha256() -> &'static str {
    static SHA: OnceLock<String> = OnceLock::new();
    SHA.get_or_init(|| {
        use sha2::{Digest, Sha256};
        std::env::current_exe()
            .and_then(std::fs::read)
            .map(|b| format!("{:x}", Sha256::digest(&b)))
            .unwrap_or_else(|_| "unknown".into())
    })
}
