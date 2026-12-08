//! Modular brain (#290): a small brain that starts almost empty and grows by
//! plugging modules, each new module born silent.
//!
//! Shape: `x` = K selected sensory channels (raw i8 / 127), then a stack of layers;
//! layer `l` reads `z_l = [x, h_0, .., h_{l-1}]` and the motor reads
//! `z = [x, h_0, .., h_{L-1}]`:
//!
//! ```text
//! static : h_l = tanh(b + W_in z_l)
//! liquid : h_l(t) = h_l(t-1) + (1/tau) * (tanh(b + W_in z_l + W_rec h_l(t-1)) - h_l(t-1))
//! motor  : intent[k] = tanh(bm_k + M_k . z),  k = throttle, steer, brake
//! ```
//!
//! `tau` is per neuron, in ticks, clamped to the layer range `[tau_lo, tau_hi]`
//! (tau = 1 means no memory). With zero layers the brain is M0: inputs -> motor.
//!
//! Plugging appends a layer at the end of the stack. Its motor columns are appended
//! at the END of every motor row and start at zero, and no old layer reads it, so the
//! old part computes exactly what it computed before (sums run in the same order; the
//! new terms add `0 * h`). See `plug` and `prefix_hash`.
//!
//! On disk the block lives inside genome format v6 (`genome_io.rs`); a genome without
//! it keeps its historical bytes.

use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::gpu::core::{storage_entry, uniform_entry};
use crate::gpu::evolution::GenoRng;
use crate::perception::channels::{CHANNEL_FAMILIES, N_CHANNELS};

/// Max layers in the stack (M1 + M2 + M3 + one spare).
pub const MAX_LAYERS: usize = 4;
/// Max neurons per layer (= threads per workgroup).
pub const MAX_WIDTH: usize = 128;
/// Max selected input channels (the whole wave).
pub const MAX_INPUTS: usize = N_CHANNELS;
/// Motor outputs: throttle, steer, brake (`intents[0..3]`).
pub const N_MOTOR: usize = 3;
/// Weight clamp after mutation.
pub const W_CLAMP: f32 = 4.0;
const BLOCK_MAGIC: &[u8; 4] = b"UMOD";
const BLOCK_VERSION: u32 = 1;
/// visao: block version of a brain that carries the reverse motor row (`rev`). A brain
/// without it keeps writing version 1, byte for byte as before.
const BLOCK_VERSION_REV: u32 = 2;

// ── Mutation controls (written once by gpu_evolve's parser, read in `evolve`) ──
static MOD_P_BITS: AtomicU32 = AtomicU32::new(0x3dcc_cccd); // 0.1
static MOD_SIGMA_BITS: AtomicU32 = AtomicU32::new(0x3dcc_cccd); // 0.1
static MOD_ONLY_NEW: AtomicBool = AtomicBool::new(false);

/// Sets the modular mutation dose: per-weight probability, gaussian sigma, and
/// whether only the most recently plugged layer (plus its motor columns) mutates.
pub fn set_mutation(p: f32, sigma: f32, only_new: bool) {
    MOD_P_BITS.store(p.to_bits(), Ordering::Relaxed);
    MOD_SIGMA_BITS.store(sigma.to_bits(), Ordering::Relaxed);
    MOD_ONLY_NEW.store(only_new, Ordering::Relaxed);
}

/// Current modular mutation dose `(p, sigma, only_new)`.
pub fn mutation() -> (f32, f32, bool) {
    (
        f32::from_bits(MOD_P_BITS.load(Ordering::Relaxed)),
        f32::from_bits(MOD_SIGMA_BITS.load(Ordering::Relaxed)),
        MOD_ONLY_NEW.load(Ordering::Relaxed),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Static = 0,
    Liquid = 1,
}

/// One layer request: kind, width and (liquid only) the tau range in ticks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSpec {
    pub kind: LayerKind,
    pub width: usize,
    pub tau_lo: f32,
    pub tau_hi: f32,
}

impl LayerSpec {
    /// Parses `liquid:W:LO-HI` or `static:W`.
    pub fn parse(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.trim().split(':').collect();
        let width = |w: &str| -> Result<usize, String> {
            let v: usize = w.parse().map_err(|_| format!("bad width `{w}`"))?;
            if v == 0 || v > MAX_WIDTH {
                return Err(format!("width {v} outside 1..={MAX_WIDTH}"));
            }
            Ok(v)
        };
        match parts.as_slice() {
            ["static", w] => Ok(Self {
                kind: LayerKind::Static,
                width: width(w)?,
                tau_lo: 1.0,
                tau_hi: 1.0,
            }),
            ["liquid", w, range] => {
                let (lo, hi) = range
                    .split_once('-')
                    .ok_or_else(|| format!("tau range `{range}` must be LO-HI (ticks)"))?;
                let lo: f32 = lo.parse().map_err(|_| format!("bad tau `{lo}`"))?;
                let hi: f32 = hi.parse().map_err(|_| format!("bad tau `{hi}`"))?;
                if !(lo >= 1.0 && hi >= lo && hi.is_finite()) {
                    return Err(format!("tau range {lo}-{hi} must satisfy 1 <= lo <= hi"));
                }
                Ok(Self {
                    kind: LayerKind::Liquid,
                    width: width(w)?,
                    tau_lo: lo,
                    tau_hi: hi,
                })
            }
            _ => Err(format!("layer `{s}` must be liquid:W:LO-HI or static:W")),
        }
    }

    /// Parses a comma-separated list; empty or `none` = no layer (M0).
    pub fn parse_list(s: &str) -> Result<Vec<Self>, String> {
        let s = s.trim();
        if s.is_empty() || s == "none" {
            return Ok(Vec::new());
        }
        let v: Vec<Self> = s.split(',').map(Self::parse).collect::<Result<_, _>>()?;
        if v.len() > MAX_LAYERS {
            return Err(format!("at most {MAX_LAYERS} layers"));
        }
        Ok(v)
    }
}

/// Named input presets. Channel meaning: `perception::channels` and
/// `gpu/perception.rs` header.
pub const INPUT_PRESETS: &[(&str, &[u16])] = &[
    // lateral wall distance left/right (76, 77) + forward free distance (118)
    ("walls", &[76, 77, 118]),
    // forward speed |v| (65)
    ("speed", &[65]),
    // body: velocity alignment, lateral velocity, rpm, gear, ch74 (|steer|; with
    // --engine-strain it carries the engine strain instead), stagnation
    ("body", &[64, 66, 68, 69, 74, 75]),
    // track curvature lookahead: 3 near/mid/far + 200/260/275/350 m
    ("curve", &[78, 79, 80, 112, 101, 113, 111]),
    // racing line: offset, derivative, lookahead offset
    ("line", &[108, 109, 110]),
    // wall approach rates (left, right, front) + min time to contact
    ("approach", &[102, 103, 104, 105]),
    // visao --forward-fan: 16 fan rays ±45° to 150 m, side rays ±67.5°, rear rays
    // (back, back-left, back-right) — `gpu::vision`
    ("fan", &[144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 125, 92, 93, 61, 62, 63]),
    // visao --manual-reverse: reverse engaged (89), signed longitudinal speed (91), rear rays
    ("reverse", &[89, 91, 61, 62, 63]),
    // carro (actuator stage on): applied throttle (120), steer (121), brake (122) — where
    // the pedals and the wheel actually are
    ("pedals", &[120, 121, 122]),
    // junto-fix (needs --engine-strain): damage (70) and engine strain (74), the car's health
    ("health", &[70, 74]),
    // junto-fix (needs --sense-wheel-slip): largest wheel slip ratio (73)
    ("wheel-slip", &[73]),
    // junto-fix (needs --sense-steer-limit): current steering lock / 35 deg (124)
    ("steer-limit", &[124]),
    // junto-fix #317 (needs --idle-timeout): fraction of the stuck-clock window used (75)
    ("idle", &[75]),
    // junto-fix H2 (needs --no-progress-timeout): fraction of the no-progress window used (127)
    ("no-progress", &[127]),
];

/// Parses `--mod-inputs`: presets above, family names from `CHANNEL_FAMILIES`,
/// `all`, single channels `N` and ranges `A-B` (inclusive), comma separated.
/// Order is kept, duplicates are dropped.
pub fn parse_inputs(s: &str) -> Result<Vec<u16>, String> {
    let mut out: Vec<u16> = Vec::new();
    let push = |c: usize, out: &mut Vec<u16>| -> Result<(), String> {
        if c >= N_CHANNELS {
            return Err(format!("channel {c} >= {N_CHANNELS}"));
        }
        if !out.contains(&(c as u16)) {
            out.push(c as u16);
        }
        Ok(())
    };
    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if tok == "all" {
            for c in 0..N_CHANNELS {
                push(c, &mut out)?;
            }
        } else if let Some((_, chans)) = INPUT_PRESETS.iter().find(|(n, _)| *n == tok) {
            for &c in *chans {
                push(c as usize, &mut out)?;
            }
        } else if let Some(&(_, lo, hi)) = CHANNEL_FAMILIES.iter().find(|(n, _, _)| *n == tok) {
            for c in lo..hi {
                push(c, &mut out)?;
            }
        } else if let Some((a, b)) = tok.split_once('-') {
            let a: usize = a.parse().map_err(|_| format!("bad input `{tok}`"))?;
            let b: usize = b.parse().map_err(|_| format!("bad input `{tok}`"))?;
            if b < a {
                return Err(format!("empty range `{tok}`"));
            }
            for c in a..=b {
                push(c, &mut out)?;
            }
        } else {
            let c: usize = tok.parse().map_err(|_| {
                format!("unknown input `{tok}` (presets, family names, N or A-B)")
            })?;
            push(c, &mut out)?;
        }
    }
    if out.is_empty() {
        return Err("no input channel selected".into());
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub kind: LayerKind,
    pub width: usize,
    pub tau_lo: f32,
    pub tau_hi: f32,
    /// `width x in_dim`, row = neuron.
    pub w_in: Vec<f32>,
    /// `width x width` (liquid only; empty for static).
    pub w_rec: Vec<f32>,
    pub bias: Vec<f32>,
    /// Per-neuron tau in ticks (liquid only; empty for static).
    pub tau: Vec<f32>,
}

impl Layer {
    fn weight_count(&self) -> usize {
        self.w_in.len() + self.w_rec.len() + self.bias.len() + self.tau.len()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModularBrain {
    /// Selected channels of the 192-wide sensory wave.
    pub inputs: Vec<u16>,
    pub layers: Vec<Layer>,
    /// `3 x motor_in`, row = output.
    pub motor: Vec<f32>,
    pub motor_bias: [f32; N_MOTOR],
    /// Index of the first layer added by the last plug (`layers.len()` when the
    /// stack was built in one go: then `--mod-mutate new` has nothing to mutate).
    pub plugged_at: u32,
    /// visao `--manual-reverse`: a 4th motor row, the reverse-gear command
    /// `intent[3] = tanh(rev[motor_in] + rev[..motor_in] . z)` (`motor_in` weights, then
    /// the bias). Born silent (all zero, so the command is 0 = forward). `None` = a
    /// historical 3-output brain.
    pub rev: Option<Vec<f32>>,
}

fn gauss_vec(rng: &mut crate::rng::Lcg, n: usize, sigma: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gaussian() * sigma).collect()
}

/// Log-uniform tau draws in `[lo, hi]`.
fn tau_vec(rng: &mut crate::rng::Lcg, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| (lo.ln() + rng.uniform() * (hi.ln() - lo.ln())).exp().clamp(lo, hi))
        .collect()
}

impl ModularBrain {
    pub fn k(&self) -> usize {
        self.inputs.len()
    }

    /// Input width of layer `l`: K + widths of the layers below it.
    pub fn in_dim(&self, l: usize) -> usize {
        self.k() + self.layers[..l].iter().map(|x| x.width).sum::<usize>()
    }

    pub fn motor_in(&self) -> usize {
        self.in_dim(self.layers.len())
    }

    /// Every heritable number (weights, biases, tau).
    pub fn weight_count(&self) -> usize {
        self.layers.iter().map(Layer::weight_count).sum::<usize>()
            + self.motor.len()
            + N_MOTOR
            + self.rev.as_ref().map_or(0, Vec::len)
    }

    /// visao: the same brain with a reverse motor row (zero weights, zero bias) when it
    /// has none; unchanged otherwise.
    pub fn with_reverse_row(&self) -> Self {
        let mut b = self.clone();
        if b.rev.is_none() {
            b.rev = Some(vec![0.0; self.motor_in() + 1]);
        }
        b
    }

    /// Random brain from scratch. Input and motor weights ~ N(0, 1/sqrt(fan_in)),
    /// recurrent ~ N(0, 0.5/sqrt(W)) (spectral radius near 0.5), biases 0,
    /// tau log-uniform in the layer range.
    pub fn random(inputs: &[u16], specs: &[LayerSpec], seed: u64) -> Result<Self, String> {
        Self::random_with(inputs, specs, seed, false)
    }

    /// visao A2: `random`, plus (when `reverse_row`) a reverse motor row drawn like the
    /// other motor rows (N(0, 1/sqrt(motor_in)), bias 0) AFTER every other number, so
    /// the rest of the brain is the same as `random` with the same seed.
    pub fn random_with(
        inputs: &[u16],
        specs: &[LayerSpec],
        seed: u64,
        reverse_row: bool,
    ) -> Result<Self, String> {
        let mut b = Self {
            inputs: inputs.to_vec(),
            layers: Vec::new(),
            motor: Vec::new(),
            motor_bias: [0.0; N_MOTOR],
            plugged_at: 0,
            rev: None,
        };
        let mut rng = crate::rng::Lcg::new(seed ^ 0x6d6f_6475_6c61_7231);
        for s in specs {
            let in_dim = b.motor_in();
            b.layers.push(Self::new_layer(s, in_dim, 1.0 / (in_dim as f32).sqrt(), &mut rng));
        }
        let mi = b.motor_in();
        b.motor = gauss_vec(&mut rng, N_MOTOR * mi, 1.0 / (mi as f32).sqrt());
        if reverse_row {
            let mut r = gauss_vec(&mut rng, mi, 1.0 / (mi as f32).sqrt());
            r.push(0.0);
            b.rev = Some(r);
        }
        b.plugged_at = b.layers.len() as u32;
        b.validate()?;
        Ok(b)
    }

    fn new_layer(s: &LayerSpec, in_dim: usize, in_sigma: f32, rng: &mut crate::rng::Lcg) -> Layer {
        let w = s.width;
        let liquid = s.kind == LayerKind::Liquid;
        Layer {
            kind: s.kind,
            width: w,
            tau_lo: s.tau_lo,
            tau_hi: s.tau_hi,
            w_in: gauss_vec(rng, w * in_dim, in_sigma),
            w_rec: if liquid {
                gauss_vec(rng, w * w, if in_sigma > 0.0 { 0.5 / (w as f32).sqrt() } else { 0.0 })
            } else {
                Vec::new()
            },
            bias: vec![0.0; w],
            tau: if liquid {
                tau_vec(rng, w, s.tau_lo, s.tau_hi)
            } else {
                Vec::new()
            },
        }
    }

    /// Returns a copy with one more layer at the top of the stack, born silent:
    /// its motor columns are zero and no old layer reads it. Its own input and
    /// recurrent weights are drawn with `in_sigma / sqrt(fan_in)` (0 = all zero),
    /// so mutating only its motor columns already changes the car.
    pub fn plug(&self, spec: &LayerSpec, in_sigma: f32, seed: u64) -> Result<Self, String> {
        if self.layers.len() >= MAX_LAYERS {
            return Err(format!("already {MAX_LAYERS} layers"));
        }
        let mut rng = crate::rng::Lcg::new(seed ^ 0x706c_7567_0000_0001);
        let old_mi = self.motor_in();
        let in_dim = old_mi;
        let layer = Self::new_layer(spec, in_dim, in_sigma / (in_dim as f32).sqrt(), &mut rng);
        let new_mi = old_mi + spec.width;
        let mut motor = Vec::with_capacity(N_MOTOR * new_mi);
        for k in 0..N_MOTOR {
            motor.extend_from_slice(&self.motor[k * old_mi..(k + 1) * old_mi]);
            motor.extend(std::iter::repeat(0.0).take(spec.width));
        }
        let mut b = self.clone();
        b.layers.push(layer);
        b.motor = motor;
        if let Some(r) = self.rev.as_ref() {
            let mut row = r[..old_mi].to_vec();
            row.extend(std::iter::repeat(0.0).take(spec.width));
            row.push(r[old_mi]);
            b.rev = Some(row);
        }
        b.plugged_at = self.layers.len() as u32;
        b.validate()?;
        Ok(b)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.inputs.is_empty() || self.inputs.len() > MAX_INPUTS {
            return Err("input count out of range".into());
        }
        if self.inputs.iter().any(|&c| c as usize >= N_CHANNELS) {
            return Err("input channel out of range".into());
        }
        if self.layers.len() > MAX_LAYERS {
            return Err("too many layers".into());
        }
        for (l, ly) in self.layers.iter().enumerate() {
            let in_dim = self.in_dim(l);
            let liquid = ly.kind == LayerKind::Liquid;
            if ly.width == 0 || ly.width > MAX_WIDTH {
                return Err(format!("layer {l}: width"));
            }
            if ly.w_in.len() != ly.width * in_dim
                || ly.bias.len() != ly.width
                || ly.w_rec.len() != if liquid { ly.width * ly.width } else { 0 }
                || ly.tau.len() != if liquid { ly.width } else { 0 }
            {
                return Err(format!("layer {l}: block sizes"));
            }
            if liquid && !(ly.tau_lo >= 1.0 && ly.tau_hi >= ly.tau_lo) {
                return Err(format!("layer {l}: tau range"));
            }
        }
        if self.motor.len() != N_MOTOR * self.motor_in() {
            return Err("motor size".into());
        }
        if self.plugged_at as usize > self.layers.len() {
            return Err("plugged_at".into());
        }
        if self.rev.as_ref().is_some_and(|r| r.len() != self.motor_in() + 1) {
            return Err("reverse row size".into());
        }
        let all_finite = self
            .layers
            .iter()
            .flat_map(|l| l.w_in.iter().chain(&l.w_rec).chain(&l.bias).chain(&l.tau))
            .chain(self.motor.iter())
            .chain(self.motor_bias.iter())
            .chain(self.rev.iter().flatten())
            .all(|v| v.is_finite());
        if !all_finite {
            return Err("non-finite value".into());
        }
        Ok(())
    }

    /// Same shape (inputs, kinds, widths, tau ranges): may share one GPU layout.
    pub fn same_shape(&self, o: &Self) -> bool {
        self.inputs == o.inputs
            && self.rev.is_some() == o.rev.is_some()
            && self.layers.len() == o.layers.len()
            && self.layers.iter().zip(&o.layers).all(|(a, b)| {
                a.kind == b.kind && a.width == b.width && a.tau_lo == b.tau_lo && a.tau_hi == b.tau_hi
            })
    }

    /// SHA-256 of the part made of inputs + the first `n_layers` layers + the motor
    /// columns that read them + motor bias. A plug must leave the prefix hash of
    /// the old stack unchanged.
    pub fn prefix_hash(&self, n_layers: usize) -> String {
        let mut h = Sha256::new();
        h.update(b"mod-prefix-v1");
        h.update((self.inputs.len() as u32).to_le_bytes());
        for &c in &self.inputs {
            h.update((c as u32).to_le_bytes());
        }
        h.update((n_layers as u32).to_le_bytes());
        for ly in &self.layers[..n_layers] {
            h.update([ly.kind as u8]);
            h.update((ly.width as u32).to_le_bytes());
            h.update(ly.tau_lo.to_le_bytes());
            h.update(ly.tau_hi.to_le_bytes());
            for v in ly.w_in.iter().chain(&ly.w_rec).chain(&ly.bias).chain(&ly.tau) {
                h.update(v.to_le_bytes());
            }
        }
        let cols = self.in_dim(n_layers);
        let mi = self.motor_in();
        for k in 0..N_MOTOR {
            for v in &self.motor[k * mi..k * mi + cols] {
                h.update(v.to_le_bytes());
            }
        }
        for v in &self.motor_bias {
            h.update(v.to_le_bytes());
        }
        if let Some(r) = self.rev.as_ref() {
            h.update(b"rev");
            for v in r[..cols].iter().chain(std::iter::once(&r[mi])) {
                h.update(v.to_le_bytes());
            }
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Mutates in place. With `only_new`, only layers `>= plugged_at` and the motor
    /// columns reading them move; otherwise every number moves. Weights are
    /// additive gaussian clamped to +-W_CLAMP; tau is multiplicative in log
    /// (sigma 0.2) clamped to its range.
    pub fn mutate(&mut self, rng: &mut impl GenoRng, p: f32, sigma: f32, only_new: bool) {
        // Nothing plugged (stack built in one go): `only_new` has no new part, so
        // everything mutates.
        let only_new = only_new && (self.plugged_at as usize) < self.layers.len();
        let first = if only_new { self.plugged_at as usize } else { 0 };
        let step = |w: &mut f32, rng: &mut dyn GenoRng| {
            if rng.chance() < p {
                *w = (*w + rng.gauss() * sigma).clamp(-W_CLAMP, W_CLAMP);
            }
        };
        for ly in self.layers.iter_mut().skip(first) {
            for w in ly.w_in.iter_mut().chain(ly.w_rec.iter_mut()).chain(ly.bias.iter_mut()) {
                step(w, rng);
            }
            let (lo, hi) = (ly.tau_lo, ly.tau_hi);
            for t in ly.tau.iter_mut() {
                if rng.chance() < p {
                    *t = (*t * (rng.gauss() * 0.2).exp()).clamp(lo, hi);
                }
            }
        }
        let col0 = if only_new { self.in_dim(first) } else { 0 };
        let mi = self.motor_in();
        for k in 0..N_MOTOR {
            for w in self.motor[k * mi + col0..(k + 1) * mi].iter_mut() {
                step(w, rng);
            }
        }
        if !only_new {
            for w in self.motor_bias.iter_mut() {
                step(w, rng);
            }
        }
        // visao: the reverse row mutates last, so a brain without it draws exactly the
        // random numbers it drew before.
        if let Some(r) = self.rev.as_mut() {
            for w in r[col0..mi].iter_mut() {
                step(w, rng);
            }
            if !only_new {
                step(&mut r[mi], rng);
            }
        }
    }

    // ── Serialization (inside genome v6) ──────────────────────────────────────

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let u = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        let f = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());
        o.extend_from_slice(BLOCK_MAGIC);
        u(&mut o, if self.rev.is_some() { BLOCK_VERSION_REV } else { BLOCK_VERSION });
        u(&mut o, self.inputs.len() as u32);
        for &c in &self.inputs {
            u(&mut o, c as u32);
        }
        u(&mut o, self.layers.len() as u32);
        u(&mut o, self.plugged_at);
        for ly in &self.layers {
            u(&mut o, ly.kind as u32);
            u(&mut o, ly.width as u32);
            f(&mut o, ly.tau_lo);
            f(&mut o, ly.tau_hi);
            for &v in ly.w_in.iter().chain(&ly.w_rec).chain(&ly.bias).chain(&ly.tau) {
                f(&mut o, v);
            }
        }
        for &v in self.motor.iter().chain(&self.motor_bias) {
            f(&mut o, v);
        }
        for &v in self.rev.iter().flatten() {
            f(&mut o, v);
        }
        o
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let mut off = 0usize;
        let mut word = || -> Result<[u8; 4], String> {
            let w: [u8; 4] = b
                .get(off..off + 4)
                .ok_or("truncated modular block")?
                .try_into()
                .unwrap();
            off += 4;
            Ok(w)
        };
        if &word()? != BLOCK_MAGIC {
            return Err("bad modular magic".into());
        }
        let version = u32::from_le_bytes(word()?);
        if version != BLOCK_VERSION && version != BLOCK_VERSION_REV {
            return Err("unknown modular block version".into());
        }
        let k = u32::from_le_bytes(word()?) as usize;
        if k == 0 || k > MAX_INPUTS {
            return Err("bad input count".into());
        }
        let mut inputs = Vec::with_capacity(k);
        for _ in 0..k {
            inputs.push(u32::from_le_bytes(word()?) as u16);
        }
        let n_layers = u32::from_le_bytes(word()?) as usize;
        let plugged_at = u32::from_le_bytes(word()?);
        if n_layers > MAX_LAYERS {
            return Err("bad layer count".into());
        }
        let mut b2 = Self {
            inputs,
            layers: Vec::new(),
            motor: Vec::new(),
            motor_bias: [0.0; N_MOTOR],
            plugged_at,
            rev: None,
        };
        for l in 0..n_layers {
            let kind = match u32::from_le_bytes(word()?) {
                0 => LayerKind::Static,
                1 => LayerKind::Liquid,
                _ => return Err("bad layer kind".into()),
            };
            let width = u32::from_le_bytes(word()?) as usize;
            if width == 0 || width > MAX_WIDTH {
                return Err("bad width".into());
            }
            let tau_lo = f32::from_le_bytes(word()?);
            let tau_hi = f32::from_le_bytes(word()?);
            let in_dim = b2.in_dim(l);
            let liquid = kind == LayerKind::Liquid;
            let mut read = |n: usize| -> Result<Vec<f32>, String> {
                (0..n).map(|_| word().map(f32::from_le_bytes)).collect()
            };
            let w_in = read(width * in_dim)?;
            let w_rec = read(if liquid { width * width } else { 0 })?;
            let bias = read(width)?;
            let tau = read(if liquid { width } else { 0 })?;
            b2.layers.push(Layer { kind, width, tau_lo, tau_hi, w_in, w_rec, bias, tau });
        }
        let mi = b2.motor_in();
        for _ in 0..N_MOTOR * mi {
            b2.motor.push(f32::from_le_bytes(word()?));
        }
        for k in 0..N_MOTOR {
            b2.motor_bias[k] = f32::from_le_bytes(word()?);
        }
        if version == BLOCK_VERSION_REV {
            let mut r = Vec::with_capacity(mi + 1);
            for _ in 0..mi + 1 {
                r.push(f32::from_le_bytes(word()?));
            }
            b2.rev = Some(r);
        }
        if off != b.len() {
            return Err("trailing bytes in modular block".into());
        }
        b2.validate()?;
        Ok(b2)
    }

    /// One-line description, e.g. `K=4 [liquid16(1-8)] motor_in=20 weights=...`.
    pub fn describe(&self) -> String {
        let layers: Vec<String> = self
            .layers
            .iter()
            .map(|l| match l.kind {
                LayerKind::Static => format!("static{}", l.width),
                LayerKind::Liquid => format!("liquid{}({}-{})", l.width, l.tau_lo, l.tau_hi),
            })
            .collect();
        format!(
            "K={} inputs={:?} layers=[{}] motor_in={} weights={} plugged_at={}{}",
            self.k(),
            self.inputs,
            layers.join(","),
            self.motor_in(),
            self.weight_count(),
            self.plugged_at,
            if self.rev.is_some() { " reverse_row=yes" } else { "" }
        )
    }
}

// ── GPU layout ────────────────────────────────────────────────────────────────

/// Offsets of one shape inside a per-car flat f32 block.
#[derive(Clone, Debug)]
pub struct GpuLayout {
    pub stride: usize,
    pub state_stride: usize,
    pub motor_off: usize,
    /// per layer: (width, kind, in_dim, off_w, off_r, off_b, off_tau, state_off)
    pub layers: Vec<[u32; 8]>,
}

impl GpuLayout {
    pub fn of(b: &ModularBrain) -> Self {
        let mut off = 0usize;
        let mut state = 0usize;
        let mut layers = Vec::new();
        for (l, ly) in b.layers.iter().enumerate() {
            let in_dim = b.in_dim(l);
            let off_w = off;
            off += ly.w_in.len();
            let off_r = off;
            off += ly.w_rec.len();
            let off_b = off;
            off += ly.bias.len();
            let off_tau = off;
            off += ly.tau.len();
            layers.push([
                ly.width as u32,
                ly.kind as u32,
                in_dim as u32,
                off_w as u32,
                off_r as u32,
                off_b as u32,
                off_tau as u32,
                state as u32,
            ]);
            state += ly.width;
        }
        let motor_off = off;
        off += b.motor.len() + N_MOTOR;
        // visao: reverse row (weights then bias) right after the motor biases.
        off += b.rev.as_ref().map_or(0, Vec::len);
        Self { stride: off, state_stride: state.max(1), motor_off, layers }
    }

    /// Flat per-car block in layout order.
    pub fn flatten_into(b: &ModularBrain, out: &mut Vec<f32>) {
        for ly in &b.layers {
            out.extend_from_slice(&ly.w_in);
            out.extend_from_slice(&ly.w_rec);
            out.extend_from_slice(&ly.bias);
            out.extend_from_slice(&ly.tau);
        }
        out.extend_from_slice(&b.motor);
        out.extend_from_slice(&b.motor_bias);
        if let Some(r) = b.rev.as_ref() {
            out.extend_from_slice(r);
        }
    }
}

/// Uniform block; must match `Params` in `modular.wgsl` (16-byte aligned arrays).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n_cars: u32,
    k_in: u32,
    n_layers: u32,
    motor_in: u32,
    stride: u32,
    state_stride: u32,
    motor_off: u32,
    /// visao: 1 = the reverse motor row exists (written to `out[3]`); 0 = historical.
    rev_row: u32,
    layer_a: [[u32; 4]; MAX_LAYERS],
    layer_b: [[u32; 4]; MAX_LAYERS],
    inputs: [[u32; 4]; MAX_INPUTS / 4],
}

/// Words of the packed sensory wave per being (must match `perception::WAVE_U32S`).
const WAVE_U32S: usize = crate::gpu::perception::WAVE_U32S;

pub struct ModularGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    capacity: usize,
    template: ModularBrain,
    layout: GpuLayout,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    buf_params: wgpu::Buffer,
    buf_weights: wgpu::Buffer,
    buf_state: wgpu::Buffer,
    buf_out: wgpu::Buffer,
    buf_readback: wgpu::Buffer,
    /// gputick S1: bind group reused while the bound wave buffer is the same.
    cache: std::sync::Mutex<Option<(wgpu::Buffer, wgpu::BindGroup)>>,
}

impl ModularGpu {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        capacity: usize,
        template: &ModularBrain,
    ) -> Self {
        let layout = GpuLayout::of(template);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("modular-brain"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("modular.wgsl"))),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("modular-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),  // packed sensory wave
                storage_entry(2, true),  // weights
                storage_entry(3, false), // state
                storage_entry(4, false), // out (4 f32 per car)
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("modular-pipeline"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cap = capacity.max(1);
        let mk = |label: &str, bytes: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let buf_params = mk("modular-params", std::mem::size_of::<Params>(), U::UNIFORM | U::COPY_DST);
        let buf_weights = mk("modular-weights", cap * layout.stride * 4, U::STORAGE | U::COPY_DST);
        // COPY_SRC: `--driving-diagnostics` copies the observed car's layer state out.
        let buf_state = mk(
            "modular-state",
            cap * layout.state_stride * 4,
            U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let buf_out = mk("modular-out", cap * 16, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let buf_readback = mk("modular-readback", cap * 16, U::MAP_READ | U::COPY_DST);
        let s = Self {
            device,
            queue,
            capacity: cap,
            template: template.clone(),
            layout,
            pipeline,
            bgl,
            buf_params,
            buf_weights,
            buf_state,
            buf_out,
            buf_readback,
            cache: std::sync::Mutex::new(None),
        };
        s.reset_state(cap);
        s
    }

    pub fn template(&self) -> &ModularBrain {
        &self.template
    }

    /// Uploads one brain per car (same shape as the template) and the params.
    pub fn upload(&self, brains: &[&ModularBrain]) -> Result<(), String> {
        let n = brains.len().min(self.capacity);
        let mut flat: Vec<f32> = Vec::with_capacity(n * self.layout.stride);
        for (i, b) in brains[..n].iter().enumerate() {
            if !b.same_shape(&self.template) {
                return Err(format!("car {i}: modular brain shape differs from the population"));
            }
            GpuLayout::flatten_into(b, &mut flat);
        }
        debug_assert_eq!(flat.len(), n * self.layout.stride);
        self.queue.write_buffer(&self.buf_weights, 0, bytemuck::cast_slice(&flat));
        let mut p: Params = bytemuck::Zeroable::zeroed();
        p.n_cars = n as u32;
        p.k_in = self.template.k() as u32;
        p.n_layers = self.layout.layers.len() as u32;
        p.motor_in = self.template.motor_in() as u32;
        p.stride = self.layout.stride as u32;
        p.state_stride = self.layout.state_stride as u32;
        p.motor_off = self.layout.motor_off as u32;
        p.rev_row = self.template.rev.is_some() as u32;
        for (l, a) in self.layout.layers.iter().enumerate() {
            p.layer_a[l] = [a[0], a[1], a[2], a[3]];
            p.layer_b[l] = [a[4], a[5], a[6], a[7]];
        }
        for (i, &c) in self.template.inputs.iter().enumerate() {
            p.inputs[i / 4][i % 4] = c as u32;
        }
        self.queue.write_buffer(&self.buf_params, 0, bytemuck::bytes_of(&p));
        Ok(())
    }

    /// Zeroes recurrent state and the last output (new life).
    pub fn reset_state(&self, n: usize) {
        let n = n.min(self.capacity);
        let zeros = vec![0u8; n * self.layout.state_stride * 4];
        self.queue.write_buffer(&self.buf_state, 0, &zeros);
        self.queue.write_buffer(&self.buf_out, 0, &vec![0u8; n * 16]);
    }

    /// Records the dispatch plus the copy into the readback buffer.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, wave: &wgpu::Buffer, n: usize) {
        let n = n.min(self.capacity);
        if n == 0 {
            return;
        }
        let mut cache = self.cache.lock().expect("modular cache");
        if !matches!(&*cache, Some((w, _)) if w == wave) {
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("modular-group"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wave.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.buf_weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.buf_state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.buf_out.as_entire_binding() },
            ],
        });
        *cache = Some((wave.clone(), group));
        }
        let group = &cache.as_ref().unwrap().1;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass-modular"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(n as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.buf_out, 0, &self.buf_readback, 0, (n * 16) as u64);
    }

    /// gputick S3: resident motor output (4 f32 per car, `[throttle, steer, brake, rev]`;
    /// `rev` is 0 unless the brain carries the visao reverse row).
    pub fn out_buffer(&self) -> &wgpu::Buffer {
        &self.buf_out
    }

    pub fn request_read(&self, n: usize) -> Option<crate::gpu::readback::ReadbackTicket> {
        let n = n.min(self.capacity);
        (n > 0).then(|| crate::gpu::readback::ReadbackTicket::request(&self.buf_readback, (n * 16) as u64))
    }

    /// Motor intents `[throttle, steer, brake, rev]` per car (`rev` 0 without the visao
    /// reverse row).
    pub fn collect_read(&self, n: usize, ticket: crate::gpu::readback::ReadbackTicket) -> Vec<[f32; 4]> {
        let n = n.min(self.capacity);
        if n == 0 || !ticket.is_ready() {
            return Vec::new();
        }
        let slice = self.buf_readback.slice(0..(n * 16) as u64);
        let data = slice.get_mapped_range();
        let v: &[f32] = bytemuck::cast_slice(&data);
        let out = (0..n).map(|i| [v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]]).collect();
        drop(data);
        self.buf_readback.unmap();
        out
    }

    /// Layer layout of the recurrent state of one car: `(kind, width, offset)` per layer,
    /// offsets in f32 inside the car's `state_stride` block.
    pub fn state_layers(&self) -> Vec<(LayerKind, usize, usize)> {
        self.template
            .layers
            .iter()
            .zip(&self.layout.layers)
            .map(|(l, a)| (l.kind, l.width, a[7] as usize))
            .collect()
    }

    /// Records a copy of car `being`'s layer state (`state_stride` f32, the values the
    /// last dispatch wrote, i.e. the `h` the motor read on that tick) into
    /// `destination` at `destination_offset`. Read-only for the simulation.
    pub fn copy_state_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        being: usize,
        destination_offset: u64,
    ) -> Result<(), String> {
        if being >= self.capacity {
            return Err(format!(
                "modular state: car {being} outside capacity {}",
                self.capacity
            ));
        }
        let bytes = (self.layout.state_stride * 4) as u64;
        if destination_offset % 4 != 0 || destination_offset + bytes > destination.size() {
            return Err("modular state does not fit its destination".into());
        }
        encoder.copy_buffer_to_buffer(
            &self.buf_state,
            being as u64 * bytes,
            destination,
            destination_offset,
            bytes,
        );
        Ok(())
    }

    /// Wave word stride the kernel assumes (for a static check).
    pub const WAVE_U32S: usize = WAVE_U32S;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct R(crate::rng::Lcg);
    impl GenoRng for R {
        fn chance(&mut self) -> f32 {
            self.0.uniform()
        }
        fn gauss(&mut self) -> f32 {
            self.0.gaussian()
        }
    }

    fn base() -> ModularBrain {
        let inp = parse_inputs("walls,speed").unwrap();
        ModularBrain::random(&inp, &LayerSpec::parse_list("liquid:16:1-8").unwrap(), 7).unwrap()
    }

    #[test]
    fn parse_inputs_presets_and_ranges() {
        assert_eq!(parse_inputs("walls,speed").unwrap(), vec![76, 77, 118, 65]);
        assert_eq!(parse_inputs("3-5,4,horizon").unwrap().len(), 3 + 32);
        assert_eq!(parse_inputs("all").unwrap().len(), 192);
        assert!(parse_inputs("192").is_err());
        assert!(parse_inputs("nope").is_err());
    }

    #[test]
    fn layer_spec_parse() {
        let v = LayerSpec::parse_list("liquid:16:1-8,liquid:8:32-512,static:16").unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v[2].kind, LayerKind::Static);
        assert!(LayerSpec::parse("liquid:200:1-2").is_err());
        assert!(LayerSpec::parse("liquid:8:0.5-2").is_err());
        assert!(LayerSpec::parse_list("none").unwrap().is_empty());
    }

    #[test]
    fn bytes_round_trip() {
        let b = base().plug(&LayerSpec::parse("static:5").unwrap(), 1.0, 3).unwrap();
        let back = ModularBrain::from_bytes(&b.to_bytes()).unwrap();
        assert_eq!(b, back);
        let mut bad = b.to_bytes();
        bad.push(0);
        assert!(ModularBrain::from_bytes(&bad).is_err());
    }

    #[test]
    fn reverse_row_is_silent_round_trips_and_leaves_v1_bytes_alone() {
        let b = base();
        let v1 = b.to_bytes();
        assert_eq!(u32::from_le_bytes(v1[4..8].try_into().unwrap()), 1);
        let r = b.with_reverse_row();
        assert_eq!(r.rev.as_ref().unwrap().len(), b.motor_in() + 1);
        assert!(r.rev.as_ref().unwrap().iter().all(|&w| w == 0.0));
        let bytes = r.to_bytes();
        assert_eq!(&bytes[..4], b"UMOD");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(&bytes[8..v1.len()], &v1[8..]);
        assert_eq!(ModularBrain::from_bytes(&bytes).unwrap(), r);
        assert_eq!(ModularBrain::from_bytes(&v1).unwrap(), b);
        assert!(!b.same_shape(&r));
        assert_eq!(r.prefix_hash(1), r.with_reverse_row().prefix_hash(1));
        // Plug keeps the old columns and the bias of the reverse row, new columns zero.
        let mut rr = r.clone();
        let mi = rr.motor_in();
        for (j, w) in rr.rev.as_mut().unwrap().iter_mut().enumerate() {
            *w = 0.01 * (j as f32 + 1.0);
        }
        let p = rr.plug(&LayerSpec::parse("static:3").unwrap(), 1.0, 5).unwrap();
        let pr = p.rev.as_ref().unwrap();
        assert_eq!(&pr[..mi], &rr.rev.as_ref().unwrap()[..mi]);
        assert!(pr[mi..mi + 3].iter().all(|&w| w == 0.0));
        assert_eq!(pr[mi + 3], rr.rev.as_ref().unwrap()[mi]);
        // Mutation of the 3-row part draws the same numbers with or without the row.
        let (mut a, mut c) = (b.clone(), r.clone());
        a.mutate(&mut R(crate::rng::Lcg::new(4)), 0.5, 0.1, false);
        c.mutate(&mut R(crate::rng::Lcg::new(4)), 0.5, 0.1, false);
        assert_eq!(a.motor, c.motor);
        assert_eq!(a.layers, c.layers);
        assert!(c.rev.as_ref().unwrap().iter().any(|&w| w != 0.0));
        let l = GpuLayout::of(&r);
        assert_eq!(l.stride, GpuLayout::of(&b).stride + mi + 1);
        assert!(parse_inputs("fan").unwrap().len() == 22 && parse_inputs("reverse").unwrap().len() == 5);
        // A2: a new random brain with the row = the same brain plus a random row.
        let inp = parse_inputs("walls,speed").unwrap();
        let sp = LayerSpec::parse_list("liquid:16:1-8").unwrap();
        let a = ModularBrain::random(&inp, &sp, 7).unwrap();
        let b = ModularBrain::random_with(&inp, &sp, 7, true).unwrap();
        assert_eq!((a.layers.clone(), a.motor.clone()), (b.layers.clone(), b.motor.clone()));
        let row = b.rev.as_ref().unwrap();
        assert!(row[..row.len() - 1].iter().any(|&w| w != 0.0) && row[row.len() - 1] == 0.0);
    }

    #[test]
    fn plug_keeps_prefix_and_zero_motor_columns() {
        let m0 = ModularBrain::random(&[76, 77, 118, 65], &[], 1).unwrap();
        assert_eq!(m0.weight_count(), 3 * 4 + 3);
        let m1 = m0.plug(&LayerSpec::parse("liquid:8:1-8").unwrap(), 1.0, 9).unwrap();
        let m2 = m1.plug(&LayerSpec::parse("liquid:4:32-512").unwrap(), 1.0, 9).unwrap();
        let m3 = m2.plug(&LayerSpec::parse("static:6").unwrap(), 1.0, 9).unwrap();
        assert_eq!(m0.prefix_hash(0), m1.prefix_hash(0));
        assert_eq!(m1.prefix_hash(1), m2.prefix_hash(1));
        assert_eq!(m2.prefix_hash(2), m3.prefix_hash(2));
        assert_ne!(m2.prefix_hash(2), m3.prefix_hash(3));
        let mi = m3.motor_in();
        for k in 0..3 {
            assert!(m3.motor[k * mi + m2.motor_in()..(k + 1) * mi].iter().all(|&w| w == 0.0));
        }
        assert_eq!(m3.plugged_at, 2);
    }

    #[test]
    fn mutate_only_new_leaves_prefix() {
        let m1 = base();
        let mut m2 = m1.plug(&LayerSpec::parse("liquid:8:32-512").unwrap(), 1.0, 2).unwrap();
        let before = m2.prefix_hash(1);
        let mut rng = R(crate::rng::Lcg::new(5));
        m2.mutate(&mut rng, 1.0, 0.1, true);
        assert_eq!(before, m2.prefix_hash(1));
        assert_ne!(m2.prefix_hash(2), m1.plug(&LayerSpec::parse("liquid:8:32-512").unwrap(), 1.0, 2).unwrap().prefix_hash(2));
        m2.mutate(&mut rng, 1.0, 0.1, false);
        assert_ne!(before, m2.prefix_hash(1));
        for t in &m2.layers[1].tau {
            assert!((32.0..=512.0).contains(t));
        }
    }

    #[test]
    fn m0_only_new_mutates_everything() {
        let mut m0 = ModularBrain::random(&[65], &[], 1).unwrap();
        let before = m0.clone();
        let mut rng = R(crate::rng::Lcg::new(5));
        m0.mutate(&mut rng, 1.0, 0.1, true);
        assert_ne!(before.motor, m0.motor);
        assert_ne!(before.motor_bias, m0.motor_bias);
    }

    #[test]
    fn genome_v6_round_trip_and_legacy_bytes_unchanged() {
        use crate::gpu::genome_io::{load_genome, save_genome};
        let dir = std::env::temp_dir().join(format!("modular_v6_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p_old = dir.join("old.bin");
        let p_new = dir.join("new.bin");
        let p_back = dir.join("back.bin");
        let g = crate::gpu::evolution::Genome::random(11);
        save_genome(&g, p_old.to_str().unwrap()).unwrap();
        let old_bytes = std::fs::read(&p_old).unwrap();
        assert_eq!(&old_bytes[4..8], &2u32.to_le_bytes());
        let mut gm = g.clone();
        gm.modular = Some(base());
        save_genome(&gm, p_new.to_str().unwrap()).unwrap();
        let back = load_genome(p_new.to_str().unwrap()).unwrap();
        assert_eq!(back.modular, gm.modular);
        assert_eq!(back.l1, g.l1);
        assert_eq!(back.fly, g.fly);
        // dropping the block gives back the exact legacy bytes
        let mut plain = back.clone();
        plain.modular = None;
        save_genome(&plain, p_back.to_str().unwrap()).unwrap();
        assert_eq!(std::fs::read(&p_back).unwrap(), old_bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layout_offsets() {
        let b = base().plug(&LayerSpec::parse("static:5").unwrap(), 1.0, 3).unwrap();
        let l = GpuLayout::of(&b);
        let mut flat = Vec::new();
        GpuLayout::flatten_into(&b, &mut flat);
        assert_eq!(flat.len(), l.stride);
        assert_eq!(flat[l.motor_off], b.motor[0]);
        assert_eq!(l.layers[1][2] as usize, 4 + 16);
        assert_eq!(l.state_stride, 21);
        assert_eq!(std::mem::size_of::<Params>(), 32 + 2 * 16 * MAX_LAYERS + 4 * MAX_INPUTS);
    }
}
