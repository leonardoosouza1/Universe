//! Shadow check and sensor compare of the GPU context: `--shadow-inject` hooks, bit-exact shadow
//! comparison, the per-family sensor statistics (`SenseStat`), the `[gputick]` path line and the
//! sense-compare report, slot families and the shared host yaw step. Moved verbatim (modsplit step 10).

#[allow(unused_imports)]
use super::*;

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
pub(crate) fn shadow_inject_tick() -> Option<usize> {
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
pub(crate) fn ordered32(b: u32) -> i64 {
    if b >> 31 == 1 { -((b & 0x7fff_ffff) as i64) } else { b as i64 }
}

impl SenseStat {
    pub(crate) fn add(&mut self, gpu: f32, host: f32) -> bool {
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
    pub(crate) fn add64(&mut self, gpu: f64, host: f64) -> bool {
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
pub(crate) fn sense_rule(_family: &str) -> u64 {
    0
}

impl GpuCtx {
    /// gputick S4b (review M2/L3): one-line proof of which path the ticks took.
    pub fn path_line(&self) -> String {
        format!(
            "fused_ticks={} gpu_chain_ticks={} gpu_sensor_ticks={} old_path_ticks={} denormal_fallbacks={} sense_compares={} f64_ok={} {}",
            self.path_fused, self.path_chain, self.path_sensors, self.path_old, self.path_denormal, self.path_sense_cmp, self.f64_ok,
            crate::libm_probe::summary()
        )
    }

    pub(crate) fn sense_first(&mut self, family: &'static str, what: String) {
        if self.sense_first_seen.insert(family) {
            println!("  [sense-compare] first difference {family}: {what}");
        }
    }

    /// gputick S5d (review M3): under `--shadow-host-check` any differing sensor bit stops
    /// the run at once (every family is bit-identical, rule 0).
    pub(crate) fn sense_strict_fail(&self, family: &str) {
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
pub(crate) fn slot_family(slot: usize) -> &'static str {
    match slot {
        10..=15 => "racing_line",
        16..=18 => "wall_probes",
        20 => "prop.align",
        21 => "prop.speed",
        22 => "prop.lat_vel",
        23 => "prop.life",
        24 => "prop.rpm",
        25 => "prop.gear",
        26 => "prop.tyre_temp",
        27 => "prop.engine_temp",
        28 => "prop.curve_risk",
        29 => "prop.grass",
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
