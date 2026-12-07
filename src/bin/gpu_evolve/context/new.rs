//! `GpuCtx::new`: the device, every buffer, kernel object and bind group of the run. Moved verbatim
//! from `context.rs` (modsplit step 10).

#[allow(unused_imports)]
use super::*;

/// Start of `GpuCtx::new`: the Radeon ICD default, the shared (`--batch`) or own device + queue,
/// and whether SHADER_F64/SHADER_INT64 were granted (moved verbatim from `new`, modsplit step 11).
fn open_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String, bool)> {
    let icd_radeon = "/usr/share/vulkan/icd.d/radeon_icd.json";
    if std::path::Path::new(icd_radeon).exists() && std::env::var("VK_ICD_FILENAMES").is_err() {
        unsafe {
            std::env::set_var("VK_ICD_FILENAMES", icd_radeon);
        }
    }

    // gputick S6: in a `--batch` run every scenario shares ONE device and queue.
    let (device, queue, name) = crate::batch::device_or(|| {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    let info = adapter.get_info();
    let name = info.name.clone();
    if info.device_type == wgpu::DeviceType::Cpu
        || name.to_lowercase().contains("llvmpipe")
        || name.to_lowercase().contains("lavapipe")
    {
        eprintln!("A real GPU is required; software adapter rejected: {name}");
        return None;
    }
    let mut limits = wgpu::Limits::downlevel_defaults();
    // The brain uses 16 storage buffers (bindings 1..=16), including lifetime state.
    //
    // O teto é de configuração, não de silício — `downlevel_defaults()` pede 4 para
    // caber em GL antigo, e a RX 6750 XT anuncia bem mais. Pedir 12 dá folga para os
    // próximos dois buffers sem voltar aqui a cada binding novo; se algum adaptador
    // não suportar, `request_device` falha na abertura em vez de corromper dado.
    // M4 (buf_gates, binding 13) estourou os 12 — subido para 16 (RX 6750 XT
    // anuncia bem mais; medido: 12 era teto de config, não de silício).
    limits.max_storage_buffers_per_shader_stage = 16;
    let (raw_device, raw_queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("iara-evolve"),
            // TIMESTAMP_QUERY and TIMESTAMP_QUERY_INSIDE_ENCODERS are requested only when
            // the adapter offers them: asking for a feature the adapter lacks makes
            // request_device return None, and losing the whole device to gain a profiler
            // is a bad trade. `src/gpu/timing.rs`'s `GpuTimer::new` gates on the first bit
            // and returns None (silently, no timings) when it was not granted; the second
            // bit is checked separately inside `GpuTimer` (`can_mark_in_encoder`) because
            // `scope` does not need it but `mark_begin`/`mark_end` do — those call
            // `CommandEncoder::write_timestamp` directly, which is a different wgpu
            // feature from the pass-level `ComputePassTimestampWrites` `scope` uses.
            // Confirmed present on this adapter (RADV/RX 6750 XT) 2026-08-26: both bits
            // set in `adapter.features()`. This is the device `gpu_evolve` actually runs
            // the tick on; `src/gpu/mod.rs`'s `RetinaGpu` is a separate device used by the
            // Bevy/`gpu_validate` path only.
            // gputick S4: SHADER_F64 + SHADER_INT64 (life/fuel f64 and the f64 FMA barrier)
            // when the adapter offers them; without them the fused tick is not used.
            required_features: adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                    | wgpu::Features::SHADER_F64
                    | wgpu::Features::SHADER_INT64),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()?;
    let device = Arc::new(raw_device);
    let queue = Arc::new(raw_queue);
    Some((device, queue, name))
    })?;
    let f64_ok = device
        .features()
        .contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64);
    if !f64_ok {
        eprintln!("[gputick] SHADER_F64/SHADER_INT64 not granted: every tick uses the two-submission path");
    }
    Some((device, queue, name, f64_ok))
}

impl GpuCtx {
    pub fn new(world: &VoxelWorld, capacity: usize) -> Option<Self> {
        let (device, queue, name, f64_ok) = open_device()?;
        // 16 label slots: `tick()` uses at most 7 this session (retina, perception,
        // retina_digest, fly, brain, slow.gather, slow) plus headroom for the next kernel
        // someone adds without having to revisit this constant.
        let timer = GpuTimer::new(&device, 16);
        let cap = capacity.max(1);

        // COPY_DST: permite `reload_world()` trocar de pista via `write_buffer` sem
        // recriar buffer/bind-group/pipeline (P1, rotação de pistas — ver o mesmo
        // raciocínio em `gpu::perception::PerceptionGpu::reload_world`).
        let grid_u32: Vec<u32> = world.grid.iter().map(|v| *v as u32).collect();
        let buf_grid = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("evolve-grid"),
            contents: bytemuck::cast_slice(&grid_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let buf_poses_retina = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("evolve-poses-retina"),
            size: (cap * std::mem::size_of::<PoseRaw>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_retina_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("evolve-retina-out"),
            size: (cap * RETINA_TOTAL * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader_retina = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("evolve-retina"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(universe::gpu::RETINA_SHADER)),
        });
        let layout_retina = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("evolve-retina-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let pl_retina = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout_retina],
            push_constant_ranges: &[],
        });
        let pipeline_retina = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("evolve-retina-pipeline"),
            layout: Some(&pl_retina),
            module: &shader_retina,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let percept = PerceptionGpu::new(&device, &queue, world, cap)?;

        let brain = BrainGpu::new(Arc::clone(&device), Arc::clone(&queue), name.clone(), cap);
        let mut slow = SlowBrainGpu::new_shared(Arc::clone(&device), Arc::clone(&queue), cap);
        slow.set_canonical_kinematics(slow_canonical_kinematics());

        let grid_u8: Vec<u8> = world.grid.iter().map(|v| *v as u8).collect();
        let phys_gpu = PhysicsGpu::new_shared(
            Arc::clone(&device),
            Arc::clone(&queue),
            name.clone(),
            &grid_u8,
            &world.height_map,
            world.size,
            world.cell_size,
            cap,
        )?;

        let retina_digest = RetinaDigestGpu::new(&device, &queue, cap);

        // κ(x,z) da pista inicial — mesma fonte que `reload_world` usa depois.
        let track_curvatura = {
            let wps: Vec<(f32, f32)> = world.waypoints_world.iter().map(|p| (p.x, p.y)).collect();
            CurvaturaPista::medir(&wps)
        };

        eprintln!("[gpu_evolve] Adapter: {} · cap={}", name, cap);

        Some(Self {
            organism: None,
            taxi: None,
            taxi_witness: None,
            school: None,
            organism_action: None,
            organism_sensors: None,
            organism_telemetry: None,
            organism_resident_ready: false,
            force_organism_sample: false,
            organism_feedback: None,
            feedback_mode: 0,
            ghost_bench: false,
            frozen_life: false,
            bench_parked: Vec::new(),
            bench_straight: Vec::new(),
            bench_measures: None,
            bench_initial_bodies: Vec::new(),
            organism_orientation: None,
            organism_samples: Vec::new(),
            traffic: None,
            traffic_samples: Vec::new(),
            visual_telemetry: visual_telemetry::VisualTelemetry::from_env(&device, cap),
            driving_diagnostics: None,
            lifetime_reward_sum: vec![0.0; capacity],
            per_being_heads: Vec::new(),
            lifetime_reward_ticks: 0,
            collect_contact_metrics: false,
            erase_fast_memory: false,
            device,
            queue,
            pipeline_retina,
            layout_retina,
            buf_grid,
            buf_poses_retina,
            buf_retina_out,
            grid_size: world.size as u32,
            cell_size: world.cell_size,
            percept,
            brain,
            slow,
            obs_writer: None,
            wave_writer: None,
            spiking_trace_writer: None,
            spiking_trace_every: 64,
            spiking_trace_being: 0,
            fiacao_custo: Vec::new(),
            piloto_formula: None,
            piloto_forja: None,
            gates_w: Vec::new(),
            ultimo_gate: [1.0; 4],
            slow_samples: Vec::new(),
            last_intents: Vec::new(),
            retina_bg_cache: None,
            race: None,
            race_body: None,
            race_sense: None,
            cmp_staging: None,
            sense_cmp: Default::default(),
            sense_first_seen: Default::default(),
            sense_skipped: 0,
            cmp_tick: false,
            f64_ok,
            chain_request: None,
            chain_active: None,
            chain_out: None,
            chain_track: Vec::new(),
            chain_n_waypoints: 0,
            chain_n_portals: 0,
            chain_start_progress: 0.0,
            path_fused: 0,
            path_chain: 0,
            path_old: 0,
            path_denormal: 0,
            path_sense_cmp: 0,
            path_sensors: 0,
            batch_arrived: false,
            shadow_tick: 0,
            brain_skip: 1,
            brain_control_direct: false,
            modular: None,
            mod_intent_dump: None,
            brain_tick: 0,
            replay_raw_motor: Vec::new(),
            replay_capture: false,
            racing_line: world.racing_line.clone(),
            sensor_curve_ranges: vec![
                [
                    universe::gpu::evolution::SENSOR_DEFAULTS[3],
                    universe::gpu::evolution::SENSOR_DEFAULTS[4],
                    universe::gpu::evolution::SENSOR_DEFAULTS[5],
                ];
                cap
            ],
            grid_cpu: grid_u32,
            grid_size_cpu: world.size as u32,
            cell_size_cpu: world.cell_size,
            phys_gpu,
            retina_digest,
            capacity: cap,
            timer,
            l1_samples: Vec::new(),
            l2_samples: Vec::new(),
            policy_samples: Vec::new(),
            nan_seres: std::collections::HashSet::new(),
            regiao_l1: Vec::new(),
            regiao_l2: Vec::new(),
            track_curvatura,
            stations: Vec::new(),
            station_cfg: universe::resources::StationConfig::default(),
            predator: None,
            predator_params: universe::predator::PredatorParams::default(),
            predator_grace_ticks: 0,
            thermal: Vec::new(),
            sensor_cost: Vec::new(),
            tel_dry_beings: 0,
            tel_predator_ticks: 0,
            tel_predator_life: 0.0,
            tel_station_fuel: 0.0,
            tel_tire_temp_sum: 0.0,
            tel_tire_temp_sq: 0.0,
            tel_tire_temp_n: 0,
            lap_grass: Vec::new(),
            lap_damage: Vec::new(),
            lap_dry: Vec::new(),
            // C1: inert until `main()` sizes them, which it only does with
            // `--hippocampus-sector`. `hippocampus_bias` returns [0, 0, 0] on an empty bank.
            hip_mem: Vec::new(),
            hip_genes: Vec::new(),
            hip_writer: None,
            // FLY MAP: `main()` fills this only when `--fly-map` was passed.
            fly: None,
            fly_reflex_adapt: Vec::new(),
            fly_spiking: None,
        })
    }

}
