//! gputick S5d (review M1): evidence that the GPU sensors reproduce the host libm.
//!
//! 1. `host_transcription_matches_libm` (CPU, always run): a Rust transcription of the two
//!    glibc 2.39 x86_64 routines the GPU ports copy, against the real host `f32::sin`/`cos`/
//!    `atan2` (glibc `sinf`/`cosf`/`atan2f`):
//!    - `sinf`/`cosf`: optimized-routines `sincosf`, the FMA ifunc variant this CPU selects
//!      (every multiply-add of the polynomial and of `reduce_fast` fused, `x * sign[n & 3]`
//!      and `n ^ 1` for cos), table `__sincosf_table` read out of libm.so.6;
//!    - `atan2f`/`atanf`: fdlibm float code (11-term `atanf`, plain SSE, no FMA).
//! 2. `gpu_ports_match_libm` (`#[ignore]`, real Vulkan GPU): the WGSL `glibc_sinf`,
//!    `glibc_cosf` (race_body.wgsl) and `atan2_glibc` (race_sense.wgsl) themselves, compiled
//!    by the driver, swept against the host libm including the range-reduction path
//!    0.785 <= |x| < 120 (this is what shows RADV fuses the f64 `fma`).
//!
//! Inputs come from a fixed-seed generator at run time, so LLVM cannot constant-fold the libm
//! calls (it folds them with its own arithmetic, which differs from glibc).

/// Fixed-seed LCG → uniform in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sign(&mut self) -> f64 {
        if self.next() < 0.5 { -1.0 } else { 1.0 }
    }
}

/// sin/cos sweep regions: (label, lo, hi) on |x|.
const SC_REGIONS: [(&str, f64, f64); 4] = [
    ("tiny |x|<2^-12", 0.0, 2.4e-4),
    ("poly |x|<pi/4", 2.4e-4, 0.785),
    ("reduce pi/4<=|x|<3", 0.786, 3.0),
    ("reduce 3<=|x|<119", 3.0, 119.0),
];

fn sc_inputs(per_region: usize, seed: u64) -> Vec<(usize, f32)> {
    let mut g = Lcg(seed);
    let mut v = Vec::with_capacity(per_region * SC_REGIONS.len());
    for (r, &(_, lo, hi)) in SC_REGIONS.iter().enumerate() {
        for _ in 0..per_region {
            let x = (lo + (hi - lo) * g.next()) * g.sign();
            v.push((r, x as f32));
        }
    }
    v
}

/// atan2 sweep regions: (label, |y| scale, |x| scale).
const AT_REGIONS: [(&str, f64, f64); 4] = [
    ("unit y, unit x", 1.0, 1.0),
    ("small y (curve cross)", 1e-3, 1.0),
    ("tiny y", 1e-7, 1.0),
    ("large y / small x", 30.0, 1e-3),
];

fn at_inputs(per_region: usize, seed: u64) -> Vec<(usize, f32, f32)> {
    let mut g = Lcg(seed);
    let mut v = Vec::with_capacity(per_region * AT_REGIONS.len() + 8);
    for (r, &(_, sy, sx)) in AT_REGIONS.iter().enumerate() {
        for _ in 0..per_region {
            let y = (sy * g.next() * g.sign()) as f32;
            let x = (sx * g.next() * g.sign()) as f32;
            v.push((r, y, x));
        }
    }
    for (y, x) in [(0.0f32, 1.0f32), (-0.0, 1.0), (0.0, -1.0), (-0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (0.5, 1.0), (0.25, 1.0)] {
        v.push((0, y, x));
    }
    v
}

// ── Rust transcription (host only) ───────────────────────────────────────────
const SC_HPI_INV: u64 = 0x41645f306dc9c883;
const SC_HPI: u64 = 0x3ff921fb54442d18;
/// table 0: c0, c1, s1, c2, s2, c3, s3, c4 (table 1 negates c0..c4).
const SC_T0: [u64; 8] = [
    0x3ff0000000000000, 0xbfdffffffd0c621c, 0xbfc555545995a603, 0x3fa55553e1068f19,
    0x3f81107605230bc4, 0xbf56c087e89a359d, 0xbf2994eb3774cf24, 0x3ef99343027bf8c3,
];

/// `fused`: the FMA ifunc variant (true, what this CPU runs) or the plain one (false, only to
/// find inputs where fusing matters).
fn fm(a: f64, b: f64, c: f64, fused: bool) -> f64 {
    if fused { a.mul_add(b, c) } else { a * b + c }
}
fn sc_poly(x: f64, x2: f64, tab: u32, n: i32, fused: bool) -> f32 {
    let d = f64::from_bits;
    let neg = if tab == 1 { -1.0 } else { 1.0 };
    let (c0, c1, s1, c2) = (d(SC_T0[0]) * neg, d(SC_T0[1]) * neg, d(SC_T0[2]), d(SC_T0[3]) * neg);
    let (s2, c3, s3, c4) = (d(SC_T0[4]), d(SC_T0[5]) * neg, d(SC_T0[6]), d(SC_T0[7]) * neg);
    if n & 1 == 0 {
        let x3 = x * x2;
        let sp1 = fm(x2, s3, s2, fused);
        let x7 = x3 * x2;
        let s = fm(x3, s1, x, fused);
        return fm(x7, sp1, s, fused) as f32;
    }
    let x4 = x2 * x2;
    let cp2 = fm(x2, c4, c3, fused);
    let cp1 = fm(x2, c1, c0, fused);
    let x6 = x4 * x2;
    let c = fm(x4, c2, cp1, fused);
    fm(x6, cp2, c, fused) as f32
}
fn top12(y: f32) -> u32 {
    (y.to_bits() >> 20) & 0x7ff
}
/// `cos == false`: sinf; `cos == true`: cosf. Valid for |y| < 120.
fn ref_sincosf(y: f32, cos: bool) -> f32 {
    ref_sincosf_v(y, cos, true)
}
fn ref_sincosf_v(y: f32, cos: bool, fused: bool) -> f32 {
    let x = y as f64;
    if top12(y) < top12(0.785398185) {
        if top12(y) < top12(f32::from_bits(0x39800000)) {
            return if cos { 1.0 } else { y };
        }
        return sc_poly(x, x * x, 0, cos as i32, fused);
    }
    let r = x * f64::from_bits(SC_HPI_INV);
    let n = ((r as i32).wrapping_add(0x800000)) >> 24;
    let xr = fm(-(n as f64), f64::from_bits(SC_HPI), x, fused);
    let sign = if (n & 3) == 1 || (n & 3) == 2 { -1.0 } else { 1.0 };
    let tab = u32::from(n & 2 != 0);
    sc_poly(xr * sign, xr * xr, tab, if cos { n ^ 1 } else { n }, fused)
}

fn fb(b: u32) -> f32 {
    f32::from_bits(b)
}
fn ref_atanf(x0: f32) -> f32 {
    let hx = x0.to_bits();
    let ix = hx & 0x7fffffff;
    let neg = hx >> 31 == 1;
    if ix > 0x4bffffff {
        if ix > 0x7f800000 {
            return x0;
        }
        return if neg { fb(0xbfc90fda) - fb(0x33a22168) } else { fb(0x33a22168) + fb(0x3fc90fda) };
    }
    let mut x = x0;
    let (id, hi, lo);
    if ix <= 0x3edfffff {
        if ix <= 0x30ffffff {
            return x0;
        }
        (id, hi, lo) = (-1, 0.0, 0.0);
    } else {
        x = x0.abs();
        if ix <= 0x3f97ffff {
            if ix <= 0x3f2fffff {
                x = ((x + x) - 1.0) / (x + 2.0);
                (id, hi, lo) = (0, fb(0x3eed6338), fb(0x31ac3769));
            } else {
                x = (x - 1.0) / (x + 1.0);
                (id, hi, lo) = (1, fb(0x3f490fda), fb(0x33222168));
            }
        } else if ix <= 0x401bffff {
            x = (x - 1.5) / (x * 1.5 + 1.0);
            (id, hi, lo) = (2, fb(0x3f7b985e), fb(0x33140fb4));
        } else {
            x = -1.0 / x;
            (id, hi, lo) = (3, fb(0x3fc90fda), fb(0x33a22168));
        }
    }
    let z = x * x;
    let w = z * z;
    let mut s1 = fb(0x3c8569d7);
    for c in [0x3d4bda59u32, 0x3d886b35, 0x3dba2e6e, 0x3e124925, 0x3eaaaaab] {
        s1 = s1 * w + fb(c);
    }
    s1 *= z;
    let mut s2 = fb(0xbd15a221);
    for c in [0x3d6ef16bu32, 0x3d9d8795, 0x3de38e38, 0x3e4ccccd] {
        s2 = s2 * w - fb(c);
    }
    s2 *= w;
    let t = (s1 + s2) * x;
    if id < 0 {
        return x - t;
    }
    let r = hi - ((t - lo) - x);
    if neg { -r } else { r }
}
fn ref_atan2f(y: f32, x: f32) -> f32 {
    let (hx, hy) = (x.to_bits(), y.to_bits());
    let (ix, iy) = (hx & 0x7fffffff, hy & 0x7fffffff);
    if ix > 0x7f800000 || iy > 0x7f800000 {
        return x + y;
    }
    if hx == 0x3f800000 {
        return ref_atanf(y);
    }
    let m = (hy >> 31) | ((hx >> 30) & 2);
    let (pi, tiny, pio2, pilo) = (fb(0x40490fdb), fb(0x0da24260), fb(0x3fc90fdb), fb(0x33bbbd2e));
    if iy == 0 {
        return match m {
            0 | 1 => y,
            2 => tiny + pi,
            _ => fb(0xc0490fdb) - tiny,
        };
    }
    if ix == 0 || iy == 0x7f800000 {
        return if hy >> 31 == 1 { fb(0xbfc90fdb) - tiny } else { tiny + pio2 };
    }
    let d = iy as i32 - ix as i32;
    let z = if d > 0x1e7fffff {
        pio2 - fb(0x333bbd2e)
    } else if hx >> 31 == 1 && (d >> 23) < -60 {
        0.0
    } else {
        ref_atanf((y / x).abs())
    };
    match m {
        0 => z,
        1 => fb(z.to_bits() ^ 0x8000_0000),
        2 => pi - (z + pilo),
        _ => (z + pilo) - pi,
    }
}

#[test]
fn host_transcription_matches_libm() {
    let per = 1_000_000;
    let mut report = Vec::new();
    let mut total_bad = 0u64;
    let mut bad = [[0u64; 2]; 4];
    for (r, x) in sc_inputs(per, 0x5eed_0001) {
        bad[r][0] += u64::from(ref_sincosf(x, false).to_bits() != x.sin().to_bits());
        bad[r][1] += u64::from(ref_sincosf(x, true).to_bits() != x.cos().to_bits());
    }
    for (r, &(label, _, _)) in SC_REGIONS.iter().enumerate() {
        report.push(format!("sincosf {label}: n={per} sin_diff={} cos_diff={}", bad[r][0], bad[r][1]));
        total_bad += bad[r][0] + bad[r][1];
    }
    let mut abad = [0u64; 4];
    let ins = at_inputs(per, 0x5eed_0002);
    for &(r, y, x) in &ins {
        abad[r] += u64::from(ref_atan2f(y, x).to_bits() != y.atan2(x).to_bits());
    }
    for (r, &(label, _, _)) in AT_REGIONS.iter().enumerate() {
        report.push(format!("atan2f {label}: n~{per} diff={}", abad[r]));
        total_bad += abad[r];
    }
    for l in &report {
        println!("[libm-host] {l}");
    }
    assert_eq!(total_bad, 0, "Rust transcription differs from host libm: {report:?}");
}

// ── GPU sweep of the WGSL ports ──────────────────────────────────────────────
const SC_TEST_ENTRY: &str = "
@group(1) @binding(0) var<storage, read> t_in: array<f32>;
@group(1) @binding(1) var<storage, read_write> t_out: array<u32>;
@compute @workgroup_size(64)
fn libm_test(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&t_in)) { return; }
    numeric_edge = false;
    let x = t_in[i];
    t_out[3u * i] = bitcast<u32>(glibc_sinf(x));
    t_out[3u * i + 1u] = bitcast<u32>(glibc_cosf(x));
    t_out[3u * i + 2u] = select(0u, 1u, numeric_edge) ^ p.zero_bits; // keeps `p` bound
}
";
const AT_TEST_ENTRY: &str = "
@group(1) @binding(0) var<storage, read> t_in: array<vec2<f32>>;
@group(1) @binding(1) var<storage, read_write> t_out: array<u32>;
@compute @workgroup_size(64)
fn libm_test(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&t_in)) { return; }
    numeric_edge = false;
    let v = t_in[i];
    t_out[2u * i] = bitcast<u32>(atan2_glibc(v.x, v.y));
    t_out[2u * i + 1u] = select(0u, 1u, numeric_edge) ^ p.zero_bits; // keeps `p` bound
}
";

/// Runs `libm_test` of `source + entry` over `input`, returning `out_words` u32 results.
fn run_gpu(source: &str, entry: &str, input: &[u8], out_words: usize, n: u32) -> Vec<u32> {
    use wgpu::util::DeviceExt;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("Vulkan adapter");
    assert_ne!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    println!("[libm-gpu] adapter {} driver {} {}", adapter.get_info().name, adapter.get_info().driver, adapter.get_info().driver_info);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))
    .expect("device with SHADER_F64 | SHADER_INT64");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("libm-test"),
        source: wgpu::ShaderSource::Wgsl(format!("{source}\n{entry}").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("libm-test"),
        layout: None,
        module: &shader,
        entry_point: Some("libm_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    // Uniform `p` with zero_bits = 0 (all zeros; only zero_bits is read).
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8; 1024],
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: input,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_bytes = (out_words * 4) as u64;
    let outb = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }],
    });
    let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: inb.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: outb.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &g0, &[]);
        pass.set_bind_group(1, &g1, &[]);
        let groups = n.div_ceil(64);
        let (gx, gy) = (groups.min(65535), groups.div_ceil(65535));
        assert_eq!(gy, 1, "sweep too large for one dispatch row");
        pass.dispatch_workgroups(gx, 1, 1);
    }
    enc.copy_buffer_to_buffer(&outb, 0, &staging, 0, out_bytes);
    queue.submit(Some(enc.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let v = bytemuck::cast_slice::<u8, u32>(&staging.slice(..).get_mapped_range()).to_vec();
    v
}

#[test]
#[ignore = "real Vulkan GPU with SHADER_F64; run with --ignored --nocapture"]
fn gpu_ports_match_libm() {
    let per = 1_000_000;
    let mut total_bad = 0u64;
    // sin/cos: race_body.wgsl.
    let sc = sc_inputs(per, 0x5eed_0003);
    let xs: Vec<f32> = sc.iter().map(|&(_, x)| x).collect();
    let out = run_gpu(include_str!("race_body.wgsl"), SC_TEST_ENTRY, bytemuck::cast_slice(&xs), xs.len() * 3, xs.len() as u32);
    let mut bad = [[0u64; 3]; 4];
    for (k, &(r, x)) in sc.iter().enumerate() {
        bad[r][0] += u64::from(out[3 * k] != x.sin().to_bits());
        bad[r][1] += u64::from(out[3 * k + 1] != x.cos().to_bits());
        bad[r][2] += u64::from(out[3 * k + 2] != 0);
    }
    for (r, &(label, _, _)) in SC_REGIONS.iter().enumerate() {
        println!("[libm-gpu] glibc_sinf/glibc_cosf {label}: n={per} sin_diff={} cos_diff={} edge={}", bad[r][0], bad[r][1], bad[r][2]);
        total_bad += bad[r].iter().sum::<u64>();
    }
    // Inputs where the unfused variant differs from libm: the GPU must match libm there,
    // which shows RADV really fuses the f64 `fma` of the WGSL port.
    let mut g = Lcg(0x5eed_0005);
    let mut disc: Vec<f32> = Vec::new();
    let mut scanned = 0u64;
    while disc.len() < 64 && scanned < 200_000_000 {
        scanned += 1;
        let x = ((0.786 + 118.0 * g.next()) * g.sign()) as f32;
        if ref_sincosf_v(x, false, false) != x.sin() || ref_sincosf_v(x, true, false) != x.cos() {
            disc.push(x);
        }
    }
    let out = run_gpu(include_str!("race_body.wgsl"), SC_TEST_ENTRY, bytemuck::cast_slice(&disc), disc.len() * 3, disc.len() as u32);
    let dbad = (0..disc.len())
        .filter(|&k| out[3 * k] != disc[k].sin().to_bits() || out[3 * k + 1] != disc[k].cos().to_bits())
        .count();
    println!("[libm-gpu] fma-discriminating inputs (unfused variant != libm): found {} in {scanned} scanned, GPU differs on {dbad}", disc.len());
    assert!(!disc.is_empty(), "no fma-discriminating input found");
    total_bad += dbad as u64;
    // |x| >= 120 and NaN must raise the edge flag.
    let big = [120.0f32, -150.0, 1e6, f32::NAN];
    let out = run_gpu(include_str!("race_body.wgsl"), SC_TEST_ENTRY, bytemuck::cast_slice(&big), big.len() * 3, big.len() as u32);
    let edges = (0..big.len()).filter(|&k| out[3 * k + 2] == 1).count();
    println!("[libm-gpu] out-of-range inputs flagged as numeric edge: {edges}/{}", big.len());
    total_bad += (big.len() - edges) as u64;
    // atan2: race_sense.wgsl.
    let at = at_inputs(per, 0x5eed_0004);
    let yx: Vec<[f32; 2]> = at.iter().map(|&(_, y, x)| [y, x]).collect();
    let out = run_gpu(include_str!("race_sense.wgsl"), AT_TEST_ENTRY, bytemuck::cast_slice(&yx), yx.len() * 2, yx.len() as u32);
    let mut abad = [[0u64; 2]; 4];
    let mut counts = [0u64; 4];
    for (k, &(r, y, x)) in at.iter().enumerate() {
        counts[r] += 1;
        abad[r][0] += u64::from(out[2 * k] != y.atan2(x).to_bits());
        abad[r][1] += u64::from(out[2 * k + 1] != 0);
    }
    for (r, &(label, _, _)) in AT_REGIONS.iter().enumerate() {
        println!("[libm-gpu] atan2_glibc {label}: n={} diff={} edge={}", counts[r], abad[r][0], abad[r][1]);
        total_bad += abad[r][0] + abad[r][1];
    }
    println!("[libm-gpu] total differing results (incl. unexpected edges): {total_bad}");
    assert_eq!(total_bad, 0);
}
