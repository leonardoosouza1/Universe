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
];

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
];

type Device = (Arc<wgpu::Device>, Arc<wgpu::Queue>, String);

static IN_BATCH: OnceLock<()> = OnceLock::new();
static SHARED_DEVICE: OnceLock<Option<Device>> = OnceLock::new();
static BATCHER: OnceLock<Batcher> = OnceLock::new();

thread_local! {
    static ME: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Solo run: `open()`. Batch: the first caller opens the device, every scenario reuses it.
pub fn device_or(open: impl FnOnce() -> Option<Device>) -> Option<Device> {
    if IN_BATCH.get().is_none() {
        return open();
    }
    SHARED_DEVICE.get_or_init(open).clone()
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
            dev.1.submit(buffers);
            st.submits += 1;
        }
        st.round += 1;
        self.cv.notify_all();
    }

    /// One arrival per tick per active scenario: `Some(cb)` from a fused tick, `None` from a
    /// tick that submitted its own work. Returns once the round has been submitted.
    pub fn arrive(&self, id: usize, cb: Option<wgpu::CommandBuffer>) {
        let mut st = self.state.lock().unwrap();
        let my_round = st.round;
        st.arrived.insert(id, cb);
        self.try_complete(&mut st);
        while st.round == my_round {
            st = self.cv.wait(st).unwrap();
        }
    }

    fn set_active(&self, id: usize, on: bool) {
        let mut st = self.state.lock().unwrap();
        if on {
            st.active.insert(id);
        } else {
            st.active.remove(&id);
            self.try_complete(&mut st);
        }
    }

    pub fn submits(&self) -> u64 {
        self.state.lock().unwrap().submits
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
pub fn set_tick_loop(on: bool) {
    if let (Some(id), Some(b)) = (ME.with(|m| m.get()), BATCHER.get()) {
        ACTIVE.with(|a| a.set(on));
        b.set_active(id, on);
    }
}

fn split_args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

/// Parses and validates the batch file. Returns (shared args, [(name, scenario args)]).
fn parse(text: &str) -> Result<(Vec<String>, Vec<(String, Vec<String>)>), String> {
    let mut shared: Option<Vec<String>> = None;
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
            shared = Some(split_args(rest));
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
                if !PER_SCENARIO.contains(&args[k].as_str()) {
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
    for a in &shared {
        if REFUSED.contains(&a.as_str()) {
            return Err(format!("`{a}` is not supported in a batch (process-wide side effects or test-only)"));
        }
        if PER_SCENARIO.contains(&a.as_str()) && a != "--width" && a != "--tracks-per-gen" && a != "--track-held-out" {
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
        let h = std::thread::Builder::new()
            .name(format!("scenario-{name}"))
            .stack_size(256 << 20)
            .spawn(move || {
                let _ = std::fs::create_dir_all(&out);
                if let Err(e) = crate::out_sink::set_file(&std::path::Path::new(&out).join("stdout.log")) {
                    eprintln!("ERROR scenario {name}: stdout.log: {e}");
                    std::process::exit(1);
                }
                ME.with(|m| m.set(Some(id)));
                let s = std::time::Instant::now();
                crate::run(argv);
                println!("rc=0 secs={}", s.elapsed().as_secs());
                crate::out_sink::close();
            })
            .expect("spawn scenario thread");
        handles.push(h);
    }
    let mut failed = 0;
    for h in handles {
        if h.join().is_err() {
            failed += 1;
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = monitor.join();
    println!(
        "[batch] done in {:.1} s; rounds submitted: {}; peak process VRAM {:.1} MiB; failed scenarios: {failed}",
        t0.elapsed().as_secs_f64(),
        BATCHER.get().map_or(0, Batcher::submits),
        peak.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1024.0
    );
    if failed > 0 { 1 } else { 0 }
}
