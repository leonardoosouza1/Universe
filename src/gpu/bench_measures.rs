//! carro-vivo bench measures (#274, META/CARRO-BANCADA-DE-TESTES.md §5 and §7 M7).
//!
//! Owner's words: "avaliar como cada um se sai. Como a taxa de saúde, taxa metabólica".
//!
//! One counter row per car, resident on the GPU, plus one visited-cell bitmap per car.
//! `U` (useful metres) = 15 m × street cells of 15 m entered for the FIRST time in this
//! life while the car is alive. The birth cell is marked at birth, so a parked car
//! scores 0, and driving in circles only counts the first lap.
//!
//! Flow (producer → buffer → consumer):
//! - host [`StreetMask::from_world`] → `street` (u32 bits, row-major `cz * cells_x + cx`,
//!   cell = floor(pos_m / 15)) → `bench_measures.wgsl::street_cell`;
//! - physics input/output (f32, m) + body state (128 f32) → `accumulate` →
//!   `counters` (16 f32 per car) and `visited` (`words` u32 per car);
//! - `read` (one readback per generation) → `bin/gpu_evolve/bench_table.rs` rows.
//!
//! The kernel only READS physics and body buffers; with the bench off it is never
//! created or dispatched, so default runs are untouched.

use std::borrow::Cow;

use wgpu::util::DeviceExt;

use crate::world::{VoxelType, VoxelWorld};

pub const PHYSICS_INPUT_STRIDE: usize = 92;
pub const PHYSICS_OUTPUT_STRIDE: usize = 56;
pub const BODY_STRIDE: usize = 128;
/// f32 counters per car.
pub const COUNTER_STRIDE: usize = 16;
/// Street cell edge (design §5: "células de 15 m de RUA").
pub const CELL_M: f32 = 15.0;

pub const C_CELLS: usize = 0;
pub const C_TICKS: usize = 1;
pub const C_ALIVE_TICKS: usize = 2;
pub const C_REVERSE: usize = 3;
pub const C_BRAKE: usize = 4;
pub const C_IMPACT: usize = 5;
pub const C_COLLISION_J: usize = 6;
pub const C_BASAL_J: usize = 7;
pub const C_MOTION_J: usize = 8;
pub const C_ODOMETER_M: usize = 9;
pub const C_INTEGRITY_START: usize = 10;
pub const C_DEATH_TICK: usize = 11;
pub const C_CONTACT: usize = 12;
pub const C_BIRTH_CELL: usize = 13;
/// Street cells first entered while in reverse gear (also counted in [`C_CELLS`]).
pub const C_REVERSE_CELLS: usize = 14;
/// Metres driven while in reverse gear (part of [`C_ODOMETER_M`]).
pub const C_REVERSE_ODOMETER_M: usize = 15;

/// Which 15 m cells are street. A cell is street when it contains the centre of at
/// least one road voxel (voxel `(col,row)` has its centre at `(col, row) × cell_size`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreetMask {
    pub cells_x: u32,
    pub cells_z: u32,
    pub cell_m: f32,
    pub bits: Vec<u32>,
}

impl StreetMask {
    pub fn empty(cells_x: u32, cells_z: u32, cell_m: f32) -> Self {
        let cells = (cells_x * cells_z) as usize;
        Self {
            cells_x,
            cells_z,
            cell_m,
            bits: vec![0; cells.div_ceil(32).max(1)],
        }
    }

    pub fn set(&mut self, cx: u32, cz: u32) {
        let cell = (cz * self.cells_x + cx) as usize;
        self.bits[cell / 32] |= 1 << (cell % 32);
    }

    pub fn is_street(&self, cx: u32, cz: u32) -> bool {
        let cell = (cz * self.cells_x + cx) as usize;
        self.bits[cell / 32] & (1 << (cell % 32)) != 0
    }

    pub fn words(&self) -> u32 {
        self.bits.len() as u32
    }

    pub fn street_cells(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn from_world(world: &VoxelWorld, cell_m: f32) -> Self {
        Self::from_grid(world.size, world.cell_size, &world.grid, cell_m)
    }

    /// `grid` is row-major, row = z voxel index (same as `VoxelWorld::get_voxel_at`).
    pub fn from_grid(size: usize, cell_size: f32, grid: &[VoxelType], cell_m: f32) -> Self {
        let extent = size as f32 * cell_size;
        let cells = (extent / cell_m).ceil() as u32;
        let mut mask = Self::empty(cells, cells, cell_m);
        for row in 0..size {
            for col in 0..size {
                if grid[row * size + col] != VoxelType::Road {
                    continue;
                }
                let cx = (col as f32 * cell_size / cell_m).floor() as u32;
                let cz = (row as f32 * cell_size / cell_m).floor() as u32;
                if cx < mask.cells_x && cz < mask.cells_z {
                    mask.set(cx, cz);
                }
            }
        }
        mask
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    tick: u32,
    cells_x: u32,
    cells_z: u32,
    cell_m: f32,
    words: u32,
    _a: u32,
    _b: u32,
}

pub struct BenchMeasuresGpu {
    layout: wgpu::BindGroupLayout,
    reset_pipeline: wgpu::ComputePipeline,
    accumulate_pipeline: wgpu::ComputePipeline,
    street: wgpu::Buffer,
    visited: wgpu::Buffer,
    counters: wgpu::Buffer,
    staging: wgpu::Buffer,
    mask: StreetMask,
    pub capacity: usize,
}

impl BenchMeasuresGpu {
    pub fn new(device: &wgpu::Device, capacity: usize, mask: StreetMask) -> Self {
        let capacity = capacity.max(1);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bench-measures-layout"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bench-measures"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("bench_measures.wgsl"))),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bench-measures-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bench-measures-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let street = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench-measures-street"),
            contents: bytemuck::cast_slice(&mask.bits),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let visited = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-measures-visited"),
            size: (capacity * mask.bits.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counter_bytes = (capacity * COUNTER_STRIDE * 4) as u64;
        let counters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-measures-counters"),
            size: counter_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-measures-readback"),
            size: counter_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            reset_pipeline: pipeline("reset"),
            accumulate_pipeline: pipeline("accumulate"),
            layout,
            street,
            visited,
            counters,
            staging,
            mask,
            capacity,
        }
    }

    pub fn mask(&self) -> &StreetMask {
        &self.mask
    }

    /// Zero every counter and bitmap, capture the birth integrity and mark the birth
    /// cell. Call inside the first resident tick, after the birth state is uploaded.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reset(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        physics_input: &wgpu::Buffer,
        physics_output: &wgpu::Buffer,
        body: &wgpu::Buffer,
        n: usize,
    ) -> Result<(), &'static str> {
        self.encode(device, encoder, true, physics_input, physics_output, body, n, 0)
    }

    /// Accumulate one tick. Call after the organism post pass of the same tick.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accumulate(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        physics_input: &wgpu::Buffer,
        physics_output: &wgpu::Buffer,
        body: &wgpu::Buffer,
        n: usize,
        tick: usize,
    ) -> Result<(), &'static str> {
        self.encode(device, encoder, false, physics_input, physics_output, body, n, tick)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        reset: bool,
        physics_input: &wgpu::Buffer,
        physics_output: &wgpu::Buffer,
        body: &wgpu::Buffer,
        n: usize,
        tick: usize,
    ) -> Result<(), &'static str> {
        if n == 0 || n > self.capacity || tick > u32::MAX as usize {
            return Err("bench-measures: invalid count/tick");
        }
        for (buffer, stride) in [
            (physics_input, PHYSICS_INPUT_STRIDE),
            (physics_output, PHYSICS_OUTPUT_STRIDE),
            (body, BODY_STRIDE),
        ] {
            if !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
                || buffer.size() < n as u64 * stride as u64 * 4
            {
                return Err("bench-measures: invalid resident buffer");
            }
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench-measures-params"),
            contents: bytemuck::bytes_of(&Params {
                n: n as u32,
                tick: tick as u32,
                cells_x: self.mask.cells_x,
                cells_z: self.mask.cells_z,
                cell_m: self.mask.cell_m,
                words: self.mask.words(),
                _a: 0,
                _b: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffers = [
            &params,
            physics_input,
            physics_output,
            body,
            &self.street,
            &self.visited,
            &self.counters,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench-measures-bind-group"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bench-measures"),
            timestamp_writes: None,
        });
        pass.set_pipeline(if reset {
            &self.reset_pipeline
        } else {
            &self.accumulate_pipeline
        });
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        Ok(())
    }

    /// One readback of `n` counter rows (generation boundary only).
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n: usize,
    ) -> Result<Vec<[f32; COUNTER_STRIDE]>, &'static str> {
        if n == 0 || n > self.capacity {
            return Err("bench-measures: invalid read count");
        }
        let bytes = (n * COUNTER_STRIDE * 4) as u64;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.counters, 0, &self.staging, 0, bytes);
        queue.submit(Some(encoder.finish()));
        let slice = self.staging.slice(0..bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        if !matches!(receiver.recv(), Ok(Ok(()))) {
            return Err("bench-measures: readback mapping failed");
        }
        let mapped = slice.get_mapped_range();
        let rows = bytemuck::cast_slice::<u8, [f32; COUNTER_STRIDE]>(&mapped).to_vec();
        drop(mapped);
        self.staging.unmap();
        Ok(rows)
    }
}

fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
#[path = "bench_measures_tests.rs"]
mod tests;
