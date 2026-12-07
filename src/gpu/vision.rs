//! Long vision ("leque") and manual-reverse senses (front `visao`, 2026-12-07).
//!
//! Producer → buffer → consumer, one car, one tick:
//!
//! ```text
//! race_sense.wgsl `sense_probes` (S5 ticks)      host `wall_probes::vision_row`
//!   or the host on a non-S5 tick (upload)    ──►  (same arithmetic, bit for bit)
//!        │  VISION_STRIDE f32 per car: fan[16], rear[3], side[2], v_long, dir, box
//!        ▼
//!   buf_vision ──► vision_publish.wgsl (after perception + digest, before any brain)
//!        overwrites the bytes of the wave channels listed below (atomicAnd + atomicOr)
//!        ▼
//!   brain A (all 192 channels) / modular brain (`--mod-inputs fan|reverse|all`)
//! ```
//!
//! Every ray is the exact DDA of `wall_probes::distance` / `ray_distance` in
//! `race_sense.wgsl`; the direction is `fwd * cos + right * sin` with `right = (-fz, fx)`
//! (the same `right` as the existing right probe), cos/sin are the f32 constants below
//! (the WGSL copy is checked against this table by a test).
//!
//! Wave channels (only when the flag that owns them is on):
//!
//! | ch | owner flag | meaning | replaces |
//! |---|---|---|---|
//! | 144-159 | `--forward-fan` | fan ray k at (-45 + 6k)° (left → right), 150 m, log code | byte copy of 128-143 (block P) |
//! | 92, 93 | `--forward-fan` | side rays at -67.5° / +67.5°, 150 m, log code (SUGGESTION) | byte copies of ch90 (block M) |
//! | 61, 62, 63 | `--forward-fan` or `--manual-reverse` | rear rays: straight back, back-left (-150°), back-right (+150°), 40 m, log code | byte copies of ch60 (block I) |
//! | 89 | `--manual-reverse` | 127 = reverse gear engaged, 0 = forward | reverse-maneuver timer (always 0 when the automatic reverse is off) |
//! | 91 | `--manual-reverse` | signed longitudinal speed `vel·fwd`, 4 codes per m/s, ±127 | byte copy of ch90 (block M) |
//!
//! Log distance code (0 = touching, 127 = horizon): `round(127 ln(1 + d/2) / ln(1 + H/2))`.
//! Resolution: 150 m horizon → about 1.8 m per code at 50 m, 5 m per code at 150 m,
//! 0.14 m per code at 2 m; it never saturates before the horizon.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::core::{storage_entry, uniform_entry};

/// f32 per car in the vision buffer.
pub const VISION_STRIDE: usize = 24;
/// Fan rays (slots 0..16).
pub const FAN_RAYS: usize = 16;
/// Slot of the first rear ray (straight back, back-left, back-right).
pub const REAR_SLOT: usize = 16;
/// Slot of the first side ray (left, right).
pub const SIDE_SLOT: usize = 19;
/// Signed longitudinal speed `vel·fwd` (m/s).
pub const VLONG_SLOT: usize = 21;
/// 1.0 when the reverse gear (0) is engaged in the physics input, else 0.0.
pub const DIR_SLOT: usize = 22;
/// Bit 0: the obstacle box set the front probe distance this tick (step B diagnostics).
pub const BOX_SLOT: usize = 23;
/// Rays in the table below (fan + rear + side).
pub const N_RAYS: usize = 21;

pub const FAN_HORIZON_M: f32 = 150.0;
pub const REAR_HORIZON_M: f32 = 40.0;
pub const SIDE_HORIZON_M: f32 = 150.0;

/// `SenseParams.vision_flags` / `VisionParams.flags` bits.
pub const FLAG_FAN: u32 = 1;
pub const FLAG_MANUAL_REVERSE: u32 = 2;
pub const FLAG_OBSTACLES: u32 = 4;

/// `(cos, sin)` f32 bits of each ray angle (negative = left of the nose).
/// fan k = -45 + 6k degrees; rear 180, -150, +150; side -67.5, +67.5.
/// `cos`/`sin` of the angle in f64, rounded once to f32 (180°: exactly (-1, 0)).
pub const RAY_CS_BITS: [[u32; 2]; N_RAYS] = [
    [0x3f3504f3, 0xbf3504f3],
    [0x3f46f30a, 0xbf211b24],
    [0x3f56b31d, 0xbf0b6d77],
    [0x3f641901, 0xbee87171],
    [0x3f6eff20, 0xbeb77c01],
    [0x3f7746ea, 0xbe8483ee],
    [0x3f7cd925, 0xbe20305b],
    [0x3f7fa62f, 0xbd565e3a],
    [0x3f7fa62f, 0x3d565e3a],
    [0x3f7cd925, 0x3e20305b],
    [0x3f7746ea, 0x3e8483ee],
    [0x3f6eff20, 0x3eb77c01],
    [0x3f641901, 0x3ee87171],
    [0x3f56b31d, 0x3f0b6d77],
    [0x3f46f30a, 0x3f211b24],
    [0x3f3504f3, 0x3f3504f3],
    [0xbf800000, 0x00000000],
    [0xbf5db3d7, 0xbf000000],
    [0xbf5db3d7, 0x3f000000],
    [0x3ec3ef15, 0xbf6c835e],
    [0x3ec3ef15, 0x3f6c835e],
];

/// Ray angles in degrees, same order as [`RAY_CS_BITS`].
pub fn ray_angle_deg(k: usize) -> f64 {
    match k {
        0..=15 => -45.0 + 6.0 * k as f64,
        16 => 180.0,
        17 => -150.0,
        18 => 150.0,
        19 => -67.5,
        20 => 67.5,
        _ => panic!("ray {k} out of range"),
    }
}

/// Horizon of ray `k` (m).
pub fn ray_horizon(k: usize) -> f32 {
    match k {
        0..=15 => FAN_HORIZON_M,
        16..=18 => REAR_HORIZON_M,
        _ => SIDE_HORIZON_M,
    }
}

/// `(cos, sin)` of ray `k` as f32.
pub fn ray_cs(k: usize) -> (f32, f32) {
    (f32::from_bits(RAY_CS_BITS[k][0]), f32::from_bits(RAY_CS_BITS[k][1]))
}

/// Ray direction for a car with planar forward `(fx, fz)`; `right = (-fz, fx)`.
/// Plain f32 products and sums (no fused multiply-add), as the WGSL with its barriers.
pub fn ray_dir(fx: f32, fz: f32, k: usize) -> [f32; 2] {
    let (c, s) = ray_cs(k);
    [fx * c + (-fz) * s, fz * c + fx * s]
}

/// Log distance code in `[0, 127]` (host reference of `vision_publish.wgsl`, for tests
/// and dumps; the GPU `log` is not correctly rounded, so a code may differ by 1 at a
/// rounding boundary — the shadow check compares the distances, not the codes).
pub fn log_code(d: f32, horizon: f32) -> i32 {
    let v = 127.0 * (1.0 + d as f64 * 0.5).ln() / (1.0 + horizon as f64 * 0.5).ln();
    (v.round() as i32).clamp(0, 127)
}

/// Uniform of `vision_publish.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct VisionParams {
    pub n_beings: u32,
    pub flags: u32,
    pub wave_u32s: u32,
    pub stride: u32,
}

/// Owner of the per-car vision buffer and the channel publisher.
pub struct VisionGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    capacity: usize,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    buf_params: wgpu::Buffer,
    pub buf_vision: wgpu::Buffer,
    last_params: Option<VisionParams>,
    group: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl VisionGpu {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vision-publish"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("vision_publish.wgsl"))),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vision-publish-layout"),
            entries: &[uniform_entry(0), storage_entry(1, true), storage_entry(2, false)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vision-publish-pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vision_publish"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("vision_publish"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buf_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vision-params"),
            contents: bytemuck::bytes_of(&VisionParams::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let buf_vision = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vision-rows"),
            contents: bytemuck::cast_slice(&vec![0.0f32; cap * VISION_STRIDE]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            device,
            queue,
            capacity: cap,
            pipeline,
            layout,
            buf_params,
            buf_vision,
            last_params: None,
            group: None,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Host rows (a tick that did not run the GPU sensor pass).
    pub fn upload_rows(&self, rows: &[f32]) {
        assert!(rows.len() <= self.capacity * VISION_STRIDE);
        if !rows.is_empty() {
            self.queue
                .write_buffer(&self.buf_vision, 0, bytemuck::cast_slice(rows));
        }
    }

    /// Publishes the owned channels into the packed wave (`perception` output).
    pub fn encode_publish(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        n: usize,
        flags: u32,
        wave: &wgpu::Buffer,
    ) {
        assert!(n <= self.capacity);
        let params = VisionParams {
            n_beings: n as u32,
            flags,
            wave_u32s: crate::gpu::perception::WAVE_U32S as u32,
            stride: VISION_STRIDE as u32,
        };
        if self.last_params != Some(params) {
            self.queue
                .write_buffer(&self.buf_params, 0, bytemuck::bytes_of(&params));
            self.last_params = Some(params);
        }
        if !matches!(&self.group, Some((w, _)) if w == wave) {
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vision-publish-bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.buf_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.buf_vision.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wave.as_entire_binding() },
                ],
            });
            self.group = Some((wave.clone(), group));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pass-vision-publish"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group.as_ref().unwrap().1, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_table_is_the_rounded_cos_sin_of_each_angle() {
        for k in 0..N_RAYS {
            let a = ray_angle_deg(k).to_radians();
            let (c, s) = if k == 16 { (-1.0f32, 0.0f32) } else { (a.cos() as f32, a.sin() as f32) };
            assert_eq!(RAY_CS_BITS[k], [c.to_bits(), s.to_bits()], "ray {k}");
        }
    }

    #[test]
    fn wgsl_carries_the_same_ray_table() {
        let src = include_str!("race_sense.wgsl");
        for (k, [c, s]) in RAY_CS_BITS.iter().enumerate() {
            let lit = format!("vec2<u32>(0x{c:08x}u, 0x{s:08x}u)");
            assert!(src.contains(&lit), "ray {k}: {lit} missing in race_sense.wgsl");
        }
        assert_eq!(src.matches("vec2<u32>(0x").count(), N_RAYS);
    }

    #[test]
    fn log_code_resolves_near_and_far() {
        assert_eq!(log_code(0.0, FAN_HORIZON_M), 0);
        assert_eq!(log_code(FAN_HORIZON_M, FAN_HORIZON_M), 127);
        assert!(log_code(140.0, FAN_HORIZON_M) < 127);
        assert!(log_code(1.0, FAN_HORIZON_M) > 0);
        let mut last = -1;
        for d in 0..=150 {
            let c = log_code(d as f32, FAN_HORIZON_M);
            assert!(c >= last);
            last = c;
        }
    }
}
