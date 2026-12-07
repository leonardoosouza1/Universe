//! gputick S5d (review M2): the GPU sensors reproduce this machine's glibc 2.39 float
//! `sinf`/`cosf`/`atan2f` bit for bit (ports in `race_body.wgsl`/`race_sense.wgsl`). A
//! different libm on the host (other glibc, other CPU ifunc variant) would split the GPU path
//! from `--host-sensors`. At startup the host libm is evaluated on a few probe inputs whose
//! glibc 2.39 results differ from the correctly rounded ones (and two on the range-reduction
//! path); any mismatch refuses the GPU sensors.

use std::hint::black_box as bb;
use std::sync::OnceLock;

unsafe extern "C" {
    fn gnu_get_libc_version() -> *const std::os::raw::c_char;
}

/// (name, f, glibc 2.39 x86_64 result bits). Inputs through `black_box`: LLVM would
/// otherwise constant-fold the calls with its own (different) arithmetic.
fn probes() -> [(&'static str, f32, u32); 6] {
    let x = |b: u32| bb(f32::from_bits(b));
    [
        ("sinf(0x3dc28f5c)", x(0x3dc28f5c).sin(), 0x3dc2447a),
        ("sinf(100)", bb(100f32).sin(), 0xbf01a12e),
        ("cosf(100)", bb(100f32).cos(), 0x3f5cc0ee),
        ("cosf(2)", bb(2f32).cos(), 0xbed51133),
        ("atan2f(0x399d4951,0.9)", x(0x399d4951).atan2(bb(0.9f32)), 0x39aec33e),
        ("atan2f(0.3,-0.7)", bb(0.3f32).atan2(bb(-0.7f32)), 0x402f261b),
    ]
}

pub struct LibmProbe {
    pub libc: String,
    pub ok: bool,
    /// `name=bits` for every probe (bits as the host libm computed them).
    pub values: Vec<(String, String)>,
}

static PROBE: OnceLock<LibmProbe> = OnceLock::new();

pub fn get() -> &'static LibmProbe {
    PROBE.get_or_init(|| {
        // SAFETY: glibc returns a static NUL-terminated string.
        let libc = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) }
            .to_string_lossy()
            .into_owned();
        let mut ok = true;
        let mut values = Vec::new();
        for (name, v, want) in probes() {
            ok &= v.to_bits() == want;
            values.push((name.to_string(), format!("{:#010x}", v.to_bits())));
        }
        LibmProbe { libc, ok, values }
    })
}

/// One-line summary for the `[gputick]` line.
pub fn summary() -> String {
    let p = get();
    format!("libc={} libm_probes={}", p.libc, if p.ok { "match" } else { "MISMATCH" })
}

pub fn json() -> serde_json::Value {
    let p = get();
    let probes: serde_json::Map<String, serde_json::Value> =
        p.values.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect();
    serde_json::json!({ "libc": p.libc, "match": p.ok, "probes": probes })
}

#[cfg(test)]
mod tests {
    #[test]
    fn probes_match_this_machine() {
        let p = super::get();
        assert!(p.ok, "host libm differs from glibc 2.39: {:?} ({})", p.values, p.libc);
    }
}
