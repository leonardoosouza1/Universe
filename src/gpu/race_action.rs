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
    /// visao `--manual-reverse`: 0 = automatic reverse (historical); `k + 1` = no
    /// automatic reverse, the reverse gear is a brain decision read at `intents[ib + k]`.
    pub manual_rev: u32,
    /// carro (honest car): bit0 no control damage, bit1 single pedal, bit2 actuator
    /// stage; 0 = historical path.
    pub honest: u32,
    /// Max actuator travel per tick (4.0 = no limit), `honest_car::steps`.
    pub step_thr: f32,
    pub step_steer: f32,
    pub step_brake: f32,
    /// junto-fix K4: word offsets of `vel` and `fwd` in the physics state (re-engage reads the
    /// sign of vel·fwd: a car rolling backward re-engages 1st).
    pub off_vel: u32,
    pub off_fwd: u32,
    pub _pad_k4a: u32,
    pub _pad_k4b: u32,
}

/// `RaceParams::honest` bits.
pub const HONEST_NO_DAMAGE: u32 = 1;
pub const HONEST_SINGLE_PEDAL: u32 = 2;
pub const HONEST_ACTUATORS: u32 = 4;
/// #313: the brake works at every speed (no 2 m/s gate).
pub const HONEST_NO_BRAKE_GATE: u32 = 8;
/// junto-fix R1 `--reverse-by-throttle` (gpu_evolve `drive.rs`).
pub const HONEST_REV_BY_THROTTLE: u32 = 16;
/// junto-fix R2 `--gearbox-road` (gpu_evolve `drive.rs`).
pub const HONEST_ROAD_GEARBOX: u32 = 32;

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
    /// visao A2 `--manual-reverse`: remaining shift time (s), 0 when not shifting.
    pub shift_timer: f32,
    /// visao A2: direction the shift goes to (1 = reverse, 0 = forward).
    pub shift_target: u32,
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
    /// visao: f32 bits of the raw reverse command under `--manual-reverse` (else 0).
    pub raw_rev_bits: u32,
    /// carro: the command before the single pedal and the actuators (0 when off).
    pub cmd_thr: f32,
    pub cmd_steer: f32,
    pub cmd_brake: f32,
    pub _p3: u32,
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
        let buf_in = mk(
            "race-in",
            cap * std::mem::size_of::<RaceIn>(),
            U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let buf_knots = mk("race-knots", cap * KNOTS_PER_BEING * 4, U::STORAGE | U::COPY_DST);
        let buf_state = mk("race-state", cap * 32, U::STORAGE | U::COPY_SRC);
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

    /// Reverse + life state (32 B per being).
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.buf_state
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

// ── gputick S4: race body (life loop, impact damage, post-tick chain) ─────────

/// f64 slots: constants first, then `F64_STRIDE` per being (see `race_body.wgsl`).
pub const F64_HEAD: usize = 8;
pub const F64_STRIDE: usize = 16;
pub mod f64slot {
    pub const LIFE: usize = 0;
    pub const FUEL: usize = 1;
    pub const ENGINE_COST: usize = 2;
    pub const PROG_ACUM: usize = 3;
    pub const BEST: usize = 4;
    pub const COLLISION: usize = 5;
    pub const LIFE_AFTER_TICK: usize = 6;
    pub const FUEL_AFTER_TICK: usize = 7;
    pub const FUEL_CAPACITY: usize = 8;
    pub const DIST_ACUM: usize = 9;
    pub const PASSO: usize = 10;
    pub const CENTER_PROG: usize = 11;
    /// carro: life capacity lost for good (final, after the chain).
    pub const CAP_LOSS: usize = 14;
    /// carro: the same right after the impact pass (shadow check, like LIFE_AFTER_TICK).
    pub const CAP_LOSS_AFTER_IMPACT: usize = 15;
    /// Life and fuel right after `race_life` (S4b shadow check).
    pub const LIFE_AFTER_LOOP: usize = 12;
    pub const FUEL_AFTER_LOOP: usize = 13;
}
pub mod f64head {
    pub const WALL_DRAIN: usize = 0;
    pub const STAG_DRAIN: usize = 1;
    pub const LIFE_CAP: usize = 2;
    pub const HOLE_DRAIN: usize = 3;
    pub const GANHO: usize = 4;
    /// carro `--impact-life-cost`: life ticks lost per joule of impact energy (0 = off).
    pub const IMPACT_LIFE: usize = 5;
    /// carro C5 `--fuel-rate`: consumption multiplier (0 = historical, no multiply).
    pub const FUEL_RATE: usize = 6;
}
/// `BodyParams::honest_life` bits.
pub const HONEST_CAP_LOSS: u32 = 1;
pub const HONEST_DAMAGE_KILLS: u32 = 2;
/// #313 `--engine-strain`: throttle against the brakes adds damage (race_post).
pub const HONEST_ENGINE_STRAIN: u32 = 4;

pub const LIFE_ALIVE: u32 = 1;
pub const LIFE_POS: u32 = 2;
pub const LIFE_WALL: u32 = 4;
pub const LIFE_TICK: u32 = 8;
pub const LIFE_DRY: u32 = 16;
pub const BODY_IMPACT: u32 = 1;
pub const BODY_CHAIN: u32 = 2;
pub const BODY_HOLE: u32 = 4;
pub const BODY_SECTOR: u32 = 8;
pub const BODY_LAP: u32 = 16;
/// A corrected f32 division/sqrt left its proven range (review L1): the host aborts.
pub const BODY_EDGE: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BodyParams {
    pub n_beings: u32,
    pub zero_bits: u32,
    pub phys_stride_words: u32,
    pub off_throttle: u32,
    pub out_stride_words: u32,
    pub off_out_pos_x: u32,
    pub off_out_pos_z: u32,
    pub off_out_impulse: u32,
    pub off_out_energy: u32,
    pub digest_stride: u32,
    pub fuel_on: u32,
    pub contact_metrics: u32,
    pub chain_on: u32,
    pub portal_mode: u32,
    pub n_portals: u32,
    pub n_waypoints: u32,
    pub off_arcs: u32,
    pub off_portals: u32,
    pub grid_size: u32,
    pub setor_paga: u32,
    pub refuel_laps: u32,
    pub life_earn_on: u32,
    pub hole_cooldown_ticks: u32,
    pub n_checkpoints: u32,
    pub custo_rpm: f32,
    pub wall_near_m: f32,
    pub damage_scale: f32,
    pub lap_dist: f32,
    pub start_progress: f32,
    pub cell_size: f32,
    pub s5_yaw: u32,
    pub s5_chain: u32,
    pub centro_simetrico: u32,
    pub off_out_fwd: u32,
    pub off_out_lat: u32,
    pub off_out_av_y: u32,
    pub dt: f32,
    pub half_track: f32,
    /// carro: bit0 hits lower the life capacity (`--no-life-regen`), bit1 damage >= 1
    /// kills (`--damage-kills`); 0 = historical.
    pub honest_life: u32,
    /// #313 engine strain: word offsets of the applied brake and the brake torque in the
    /// physics input, and of the drive torque in the physics output.
    pub off_brake: u32,
    pub off_brake_max: u32,
    pub off_out_drive: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BodyIn {
    pub flags: u32,
    pub fiacao: f32,
    pub sensor: f32,
    pub prog_prev: f32,
    pub checkpoint: u32,
    pub voltas: u32,
    pub hole_cooldown: u32,
    pub pos_prev_x: f32,
    pub pos_prev_z: f32,
    pub wp_near: u32,
    pub joy_tick: f32,
    pub joy_streak: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BodyOut {
    pub flags: u32,
    pub setor: u32,
    pub checkpoint: u32,
    pub voltas: u32,
    pub hole_cooldown: u32,
    pub cur: f32,
    pub avanco: f32,
    pub dano_d4: f32,
    pub lap_damage_d4: f32,
    pub wp_near: u32,
    pub joy_tick: f32,
    pub joy_streak: f32,
}

/// Extra bindings of the body passes that belong to other subsystems.
pub struct BodyBindings<'a> {
    pub digest: &'a wgpu::Buffer,
    pub phys_in: &'a wgpu::Buffer,
    pub phys_out: &'a wgpu::Buffer,
    pub grid: &'a wgpu::Buffer,
}

pub struct RaceBodyGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    capacity: usize,
    pipeline_life: wgpu::ComputePipeline,
    pipeline_post: wgpu::ComputePipeline,
    /// gpuloop: parallel `track_progress` (one workgroup per being) before `race_post`.
    pipeline_progress: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    buf_params: wgpu::Buffer,
    buf_progress: wgpu::Buffer,
    buf_in: wgpu::Buffer,
    pub buf_out: wgpu::Buffer,
    pub buf_f64: wgpu::Buffer,
    buf_track: wgpu::Buffer,
    track_len: usize,
    last_params: Option<BodyParams>,
    last_track: Vec<f32>,
    group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl RaceBodyGpu {
    /// Requires a device created with `SHADER_F64 | SHADER_INT64`.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("race-body"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("race_body.wgsl"))),
        });
        let mut entries = vec![uniform_entry(0)];
        for b in 1..=7u32 {
            // binding 5 (physics output) is written by the S5 yaw.
            entries.push(storage_entry(b, b != 5));
        }
        // binding 12 (gpuloop): `race_progress` output, read by `race_post`.
        for b in 8..=12u32 {
            entries.push(storage_entry(b, false));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("race-body-layout"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("race-body-pl"),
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
        let pipeline_life = mk_pipe("race_life");
        let pipeline_post = mk_pipe("race_post");
        let pipeline_progress = mk_pipe("race_progress");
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
            label: Some("race-body-params"),
            contents: bytemuck::bytes_of(&BodyParams::zeroed()),
            usage: U::UNIFORM | U::COPY_DST,
        });
        let buf_in = mk("race-body-in", cap * std::mem::size_of::<BodyIn>(), U::STORAGE | U::COPY_DST);
        let buf_out = mk("race-body-out", cap * std::mem::size_of::<BodyOut>(), U::STORAGE | U::COPY_SRC);
        let buf_f64 = mk(
            "race-body-f64",
            (F64_HEAD + cap * F64_STRIDE) * 8,
            U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let buf_track = mk("race-body-track", 16, U::STORAGE | U::COPY_DST);
        let buf_progress = mk("race-body-progress", cap * 8, U::STORAGE);
        Self {
            device,
            queue,
            capacity: cap,
            pipeline_life,
            pipeline_post,
            pipeline_progress,
            layout,
            buf_params,
            buf_progress,
            buf_in,
            buf_out,
            buf_f64,
            buf_track,
            track_len: 4,
            last_params: None,
            last_track: Vec::new(),
            group: None,
        }
    }

    pub fn f64_bytes(&self, n: usize) -> u64 {
        ((F64_HEAD + n * F64_STRIDE) * 8) as u64
    }

    /// Uploads params (when changed), per-being inputs, the f64 block and the track data
    /// (when changed). One call per submission.
    pub fn upload(&mut self, params: &BodyParams, inputs: &[BodyIn], f64s: &[f64], track: &[f32]) {
        assert!(inputs.len() <= self.capacity);
        assert_eq!(f64s.len(), F64_HEAD + inputs.len() * F64_STRIDE);
        if self.last_params.as_ref() != Some(params) {
            self.queue
                .write_buffer(&self.buf_params, 0, bytemuck::bytes_of(params));
            self.last_params = Some(*params);
        }
        if !inputs.is_empty() {
            self.queue
                .write_buffer(&self.buf_in, 0, bytemuck::cast_slice(inputs));
        }
        self.queue
            .write_buffer(&self.buf_f64, 0, bytemuck::cast_slice(f64s));
        let same = self.last_track.len() == track.len()
            && self
                .last_track
                .iter()
                .zip(track)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !same && !track.is_empty() {
            if track.len() > self.track_len {
                self.buf_track = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("race-body-track"),
                    size: (track.len() * 4).max(16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.track_len = track.len();
                self.group = None;
            }
            self.queue
                .write_buffer(&self.buf_track, 0, bytemuck::cast_slice(track));
            self.last_track = track.to_vec();
        }
    }

    fn ensure_group(&mut self, race: &RaceActionGpu, b: &BodyBindings<'_>) {
        let key = vec![
            b.digest.clone(),
            b.phys_in.clone(),
            b.phys_out.clone(),
            b.grid.clone(),
            race.buf_in.clone(),
            race.buf_state.clone(),
            race.buf_out.clone(),
            self.buf_track.clone(),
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
            label: Some("race-body-bg"),
            layout: &self.layout,
            entries: &[
                e(0, &self.buf_params),
                e(1, &race.buf_in),
                e(2, &self.buf_in),
                e(3, b.digest),
                e(4, b.phys_in),
                e(5, b.phys_out),
                e(6, &self.buf_track),
                e(7, b.grid),
                e(8, &race.buf_state),
                e(9, &race.buf_out),
                e(10, &self.buf_out),
                e(11, &self.buf_f64),
                e(12, &self.buf_progress),
            ],
        });
        self.group = Some((key, group));
    }

    fn dispatch(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        n: usize,
        race: &RaceActionGpu,
        b: &BodyBindings<'_>,
        post: bool,
    ) {
        self.ensure_group(race, b);
        let group = &self.group.as_ref().unwrap().1;
        // gpuloop: the chain's track progress, one workgroup per being, in its own pass
        // (the pass boundary orders it before `race_post`, which reads `buf_progress`).
        if post && self.last_params.is_some_and(|p| p.chain_on != 0) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass-race-progress"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_progress);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(n as u32, 1, 1);
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if post { "pass-race-post" } else { "pass-race-life" }),
            timestamp_writes: None,
        });
        pass.set_pipeline(if post {
            &self.pipeline_post
        } else {
            &self.pipeline_life
        });
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }

    /// Life loop: after the digest, before `race_action`.
    pub fn encode_life(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, race: &RaceActionGpu, b: &BodyBindings<'_>) {
        self.dispatch(enc, n, race, b, false);
    }

    /// Impact damage + post-tick chain: after physics kernel C.
    pub fn encode_post(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, race: &RaceActionGpu, b: &BodyBindings<'_>) {
        self.dispatch(enc, n, race, b, true);
    }
}

// ── gputick S5: host sensors on the GPU (`race_sense.wgsl`) ───────────────────

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SenseParams {
    pub n_beings: u32,
    pub phys_stride_words: u32,
    pub temporal_stride: u32,
    pub grid_size: u32,
    pub n_points: u32,
    pub life_cap: u32,
    pub body_on: u32,
    pub fuel_tank_on: u32,
    pub continuous: u32,
    pub zero_bits: u32,
    pub g_mu_bits: u32,
    /// visao: bit0 forward fan, bit1 manual-reverse senses (`gpu::vision`), bit2 obstacle
    /// boxes (step B); 0 = off.
    pub vision_flags: u32,
    pub cell_size: f32,
    pub half_width: f32,
    pub total_len: f32,
    pub line_half_width: f32,
    pub off_pos: u32,
    pub off_fwd: u32,
    pub off_lat: u32,
    pub off_vel: u32,
    pub off_av_y: u32,
    pub off_wheels: u32,
    pub off_rpm: u32,
    pub off_max_rpm: u32,
    pub off_gear: u32,
    pub off_steer: u32,
    pub off_brake: u32,
    pub off_engine_temp: u32,
    /// #313: 1 = ch70 carries the damage and ch74 the engine strain.
    pub strain_on: u32,
    pub off_drive: u32,
    pub off_brake_max: u32,
    pub _ps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SenseIn {
    pub joy_tick: f32,
    pub joy_streak: f32,
    pub edge6: f32,
    pub edge7: f32,
    pub h0: f32,
    pub h1: f32,
    pub h2: f32,
    pub _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SenseOut {
    pub dist_l: f32,
    pub dist_r: f32,
    pub dist_f: f32,
    /// bit 0: on grass; bit 1: numeric edge in the sensor pass (host aborts).
    pub on_grass: u32,
}

pub struct SenseBindings<'a> {
    pub phys: &'a wgpu::Buffer,
    pub grid: &'a wgpu::Buffer,
    pub f64s: &'a wgpu::Buffer,
    pub race_in: &'a wgpu::Buffer,
    pub temporal: &'a wgpu::Buffer,
    pub poses_retina: &'a wgpu::Buffer,
    pub poses_percept: &'a wgpu::Buffer,
    /// visao: per-car vision rows (`gpu::vision::VisionGpu::buf_vision`), or `None`
    /// (a small internal buffer is bound; nothing writes it while `vision_flags == 0`).
    pub vision: Option<&'a wgpu::Buffer>,
    /// visao step B: per-car obstacle boxes (`PhysicsGpu::obstacle_buffer`), or `None`
    /// (a zero buffer is bound; nothing reads it while `vision_flags & 4 == 0`).
    pub obst: Option<&'a wgpu::Buffer>,
}

pub struct RaceSenseGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    capacity: usize,
    /// Three passes (probes, racing line, proprioception): one big kernel made the
    /// RADV/ACO compiler crash in `create_compute_pipeline`, the same failure the physics
    /// and perception kernels hit before they were split.
    pipelines: [wgpu::ComputePipeline; 3],
    layout: wgpu::BindGroupLayout,
    buf_params: wgpu::Buffer,
    buf_in: wgpu::Buffer,
    pub buf_out: wgpu::Buffer,
    buf_line: wgpu::Buffer,
    line_len: usize,
    last_params: Option<SenseParams>,
    last_line: Vec<f32>,
    group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    buf_vision_none: wgpu::Buffer,
}

impl RaceSenseGpu {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("race-sense"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("race_sense.wgsl"))),
        });
        let mut entries = vec![uniform_entry(0)];
        for b in 1..=5u32 {
            entries.push(storage_entry(b, true));
        }
        for b in 6..=11u32 {
            entries.push(storage_entry(b, false));
        }
        entries.push(storage_entry(12, true));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("race-sense-layout"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("race-sense-pl"),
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
        let pipelines = [mk_pipe("sense_probes"), mk_pipe("sense_line"), mk_pipe("sense_prop")];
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
            label: Some("race-sense-params"),
            contents: bytemuck::bytes_of(&SenseParams::zeroed()),
            usage: U::UNIFORM | U::COPY_DST,
        });
        let buf_in = mk("race-sense-in", cap * std::mem::size_of::<SenseIn>(), U::STORAGE | U::COPY_DST);
        let buf_out = mk("race-sense-out", cap * std::mem::size_of::<SenseOut>(), U::STORAGE | U::COPY_SRC);
        let buf_line = mk("race-sense-line", 16, U::STORAGE | U::COPY_DST);
        let buf_vision_none = mk("race-sense-vision-none", 16, U::STORAGE);
        Self {
            device,
            queue,
            capacity: cap,
            pipelines,
            layout,
            buf_params,
            buf_in,
            buf_out,
            buf_line,
            line_len: 4,
            last_params: None,
            last_line: Vec::new(),
            group: None,
            buf_vision_none,
        }
    }

    /// `line`: points (x,z pairs), tangents (x,z pairs), arc — uploaded when changed.
    pub fn upload(&mut self, params: &SenseParams, inputs: &[SenseIn], line: &[f32]) {
        assert!(inputs.len() <= self.capacity);
        if self.last_params.as_ref() != Some(params) {
            self.queue
                .write_buffer(&self.buf_params, 0, bytemuck::bytes_of(params));
            self.last_params = Some(*params);
        }
        if !inputs.is_empty() {
            self.queue
                .write_buffer(&self.buf_in, 0, bytemuck::cast_slice(inputs));
        }
        let same = self.last_line.len() == line.len()
            && self
                .last_line
                .iter()
                .zip(line)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !same && !line.is_empty() {
            if line.len() > self.line_len {
                self.buf_line = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("race-sense-line"),
                    size: (line.len() * 4).max(16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.line_len = line.len();
                self.group = None;
            }
            self.queue
                .write_buffer(&self.buf_line, 0, bytemuck::cast_slice(line));
            self.last_line = line.to_vec();
        }
    }

    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, n: usize, b: &SenseBindings<'_>) {
        let vision = b.vision.unwrap_or(&self.buf_vision_none).clone();
        let obst = b.obst.unwrap_or(&self.buf_vision_none).clone();
        let key = vec![
            b.phys.clone(),
            b.grid.clone(),
            b.f64s.clone(),
            b.race_in.clone(),
            b.temporal.clone(),
            b.poses_retina.clone(),
            b.poses_percept.clone(),
            self.buf_line.clone(),
            vision.clone(),
            obst.clone(),
        ];
        if !matches!(&self.group, Some((k, _)) if *k == key) {
            fn e(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                }
            }
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("race-sense-bg"),
                layout: &self.layout,
                entries: &[
                    e(0, &self.buf_params),
                    e(1, b.phys),
                    e(2, &self.buf_in),
                    e(3, &self.buf_line),
                    e(4, b.grid),
                    e(5, b.f64s),
                    e(6, b.race_in),
                    e(7, b.temporal),
                    e(8, b.poses_retina),
                    e(9, b.poses_percept),
                    e(10, &self.buf_out),
                    e(11, &vision),
                    e(12, &obst),
                ],
            });
            self.group = Some((key, group));
        }
        let group = &self.group.as_ref().unwrap().1;
        for (k, pipe) in self.pipelines.iter().enumerate() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass-race-sense"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            // gpuloop: `sense_probes` (k = 0, 32 threads) and `sense_line` (k = 1, 256 threads)
            // run one workgroup per being.
            let groups = if k <= 1 { n as u32 } else { (n as u32).div_ceil(64) };
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
}

impl RaceActionGpu {
    /// Per-being inputs buffer (written by `race_sense` in S5).
    pub fn in_buffer(&self) -> &wgpu::Buffer {
        &self.buf_in
    }
}
