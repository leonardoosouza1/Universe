//! Race-v1 action stage on the GPU (gputick S3): reverse state machine, native action
//! mapping, gear rules, hidden damage D4 and gearbox, recorded in the same encoder as the
//! brain and the physics so the legacy tick needs one submission and one readback.
//!
//! The arithmetic is a line-by-line port of the host code in
//! `src/bin/gpu_evolve/context.rs` (see `race_action.wgsl` for the bit-identity rules).
//! The host stays authoritative for every persisted per-being value: it uploads them in
//! [`RaceIn`] each tick and copies the results of [`RaceOut`] back after the readback.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gpu::core::{storage_entry, uniform_entry};

pub const KNOTS_PER_BEING: usize = 36;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RaceParams {
    pub n_beings: u32,
    pub zero_bits: u32,
    pub intent_stride: u32,
    pub intent_has_shift: u32,
    pub slow_on: u32,
    pub head_linear: u32,
    pub arb_signed: u32,
    pub reverse_v2: u32,
    pub gearbox_mode: u32,
    pub gear_ceiling: u32,
    pub phys_stride_words: u32,
    pub off_throttle: u32,
    pub off_brake: u32,
    pub off_steer: u32,
    pub off_gear: u32,
    pub temporal_stride: u32,
    pub dt: f32,
    pub steer_alpha: f32,
    pub slow_steer_auth: f32,
    pub damage_scale: f32,
    pub hip_zero: f32,
    pub wall_near_m: f32,
    pub rev_trigger_dist: f32,
    pub rev_trigger_speed: f32,
    pub rev_min_duration: f32,
    pub rev_max_duration: f32,
    pub rev_exit_clear: f32,
    pub rev_post_lockout: f32,
    pub rev_pedal: f32,
    pub rev_stag_ticks: u32,
    pub digest_stride: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RaceIn {
    pub alive_mask: u32,
    pub prev_steer: f32,
    pub speed: f32,
    pub rpm_excess: f32,
    pub rpm_high: u32,
    pub wall_close: u32,
    pub dano: f32,
    pub shift_cooldown: f32,
    pub shift_up_prev: f32,
    pub shift_down_prev: f32,
    pub rpm: f32,
    pub max_rpm1: f32,
    pub rev_remaining: f32,
    pub rev_lockout: f32,
    pub rev_failures: u32,
    pub rev_since: f32,
    pub fwd_dist: f32,
    pub stagnation: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RaceOut {
    pub throttle: f32,
    pub steer: f32,
    pub brake: f32,
    pub gear: u32,
    pub dano: f32,
    pub shift_cooldown: f32,
    pub shift_up_prev: f32,
    pub shift_down_prev: f32,
    pub lap_damage: f32,
    pub flags: u32,
    pub rev_remaining: f32,
    pub rev_lockout: f32,
    pub rev_failures: u32,
    pub rev_since: f32,
    pub rev_reset: u32,
    pub raw0: f32,
    pub raw1: f32,
    pub raw2: f32,
    pub mem0: f32,
    pub _p0: u32,
}

pub const RACE_OUT_ALIVE: u32 = 1;
pub const RACE_OUT_DAMAGE: u32 = 2;

/// Buffers bound by the action pass that belong to other subsystems.
pub struct RaceBindings<'a> {
    pub intents: &'a wgpu::Buffer,
    pub slow_out: &'a wgpu::Buffer,
    pub digest: &'a wgpu::Buffer,
    pub phys_in: &'a wgpu::Buffer,
    pub mem0: &'a wgpu::Buffer,
    pub temporal: &'a wgpu::Buffer,
}

pub struct RaceActionGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    capacity: usize,
    pipeline_reverse: wgpu::ComputePipeline,
    pipeline_action: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    buf_params: wgpu::Buffer,
    buf_in: wgpu::Buffer,
    buf_knots: wgpu::Buffer,
    buf_state: wgpu::Buffer,
    buf_out: wgpu::Buffer,
    /// One MAP_READ buffer for the whole per-tick readback.
    pub buf_readback: wgpu::Buffer,
    last_params: Option<RaceParams>,
    last_knots: Vec<f32>,
    group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl RaceActionGpu {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        capacity: usize,
        readback_bytes: u64,
    ) -> Self {
        let cap = capacity.max(1);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("race-action"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("race_action.wgsl"))),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("race-action-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_entry(9, false),
                storage_entry(10, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("race-action-pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipeline_reverse = mk_pipe("race_reverse");
        let pipeline_action = mk_pipe("race_action");
        use wgpu::BufferUsages as U;
        let mk = |label: &str, bytes: usize, usage: U| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let buf_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("race-params"),
            contents: bytemuck::bytes_of(&RaceParams::zeroed()),
            usage: U::UNIFORM | U::COPY_DST,
        });
        let buf_in = mk("race-in", cap * std::mem::size_of::<RaceIn>(), U::STORAGE | U::COPY_DST);
        let buf_knots = mk("race-knots", cap * KNOTS_PER_BEING * 4, U::STORAGE | U::COPY_DST);
        let buf_state = mk("race-state", cap * 32, U::STORAGE);
        let buf_out = mk(
            "race-out",
            cap * std::mem::size_of::<RaceOut>(),
            U::STORAGE | U::COPY_SRC,
        );
        let buf_readback = mk("race-tick-readback", readback_bytes as usize, U::MAP_READ | U::COPY_DST);
        Self {
            device,
            queue,
            capacity: cap,
            pipeline_reverse,
            pipeline_action,
            layout,
            buf_params,
            buf_in,
            buf_knots,
            buf_state,
            buf_out,
            buf_readback,
            last_params: None,
            last_knots: Vec::new(),
            group: None,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn out_buffer(&self) -> &wgpu::Buffer {
        &self.buf_out
    }

    /// Uploads params (only when changed), per-being inputs and knots (only when changed).
    /// Same one-dispatch-per-submit contract as `BrainGpu::bind_and_dispatch_persistent`.
    pub fn upload(&mut self, params: &RaceParams, inputs: &[RaceIn], knots: &[f32]) {
        assert!(inputs.len() <= self.capacity && knots.len() == inputs.len() * KNOTS_PER_BEING);
        if self.last_params.as_ref() != Some(params) {
            self.queue
                .write_buffer(&self.buf_params, 0, bytemuck::bytes_of(params));
            self.last_params = Some(*params);
        }
        if !inputs.is_empty() {
            self.queue
                .write_buffer(&self.buf_in, 0, bytemuck::cast_slice(inputs));
        }
        // Bit comparison, so -0.0/NaN knots are never treated as unchanged by mistake.
        let same = self.last_knots.len() == knots.len()
            && self
                .last_knots
                .iter()
                .zip(knots)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !same && !knots.is_empty() {
            self.queue
                .write_buffer(&self.buf_knots, 0, bytemuck::cast_slice(knots));
            self.last_knots = knots.to_vec();
        }
    }

    fn ensure_group(&mut self, b: &RaceBindings<'_>) {
        let key = vec![
            b.intents.clone(),
            b.slow_out.clone(),
            b.digest.clone(),
            b.phys_in.clone(),
            b.mem0.clone(),
            b.temporal.clone(),
        ];
        if matches!(&self.group, Some((k, _)) if *k == key) {
            return;
        }
        fn e(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }
        }
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("race-action-bg"),
            layout: &self.layout,
            entries: &[
                e(0, &self.buf_params),
                e(1, &self.buf_in),
                e(2, &self.buf_knots),
                e(3, b.intents),
                e(4, b.slow_out),
                e(5, b.digest),
                e(6, &self.buf_state),
                e(7, b.phys_in),
                e(8, b.mem0),
                e(9, &self.buf_out),
                e(10, b.temporal),
            ],
        });
        self.group = Some((key, group));
    }

    fn dispatch(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, b: &RaceBindings<'_>, reverse: bool) {
        self.ensure_group(b);
        let group = &self.group.as_ref().unwrap().1;
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if reverse { "pass-race-reverse" } else { "pass-race-action" }),
            timestamp_writes: None,
        });
        pass.set_pipeline(if reverse {
            &self.pipeline_reverse
        } else {
            &self.pipeline_action
        });
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }

    /// Reverse step: after the host-slot scatter, before the temporal perception pass.
    pub fn encode_reverse(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, b: &RaceBindings<'_>) {
        self.dispatch(enc, n, b, true);
    }

    /// Action stage: after brain/slow/digest, before physics kernel A.
    pub fn encode_action(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, b: &RaceBindings<'_>) {
        self.dispatch(enc, n, b, false);
    }
}
