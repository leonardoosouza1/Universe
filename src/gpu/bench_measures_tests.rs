use super::*;

#[test]
fn street_mask_marks_cells_holding_a_road_voxel_centre() {
    // 10 voxels of 3 m = 30 m -> 2x2 cells of 15 m. Road voxel (col 5, row 0) has its
    // centre at x = 15 m: cell (1, 0). Road voxel (col 4, row 9): x = 12 m, z = 27 m:
    // cell (0, 1).
    let mut grid = vec![VoxelType::Grass; 100];
    grid[5] = VoxelType::Road;
    grid[9 * 10 + 4] = VoxelType::Road;
    let mask = StreetMask::from_grid(10, 3.0, &grid, CELL_M);
    assert_eq!((mask.cells_x, mask.cells_z), (2, 2));
    assert!(mask.is_street(1, 0) && mask.is_street(0, 1));
    assert!(!mask.is_street(0, 0) && !mask.is_street(1, 1));
    assert_eq!(mask.street_cells(), 2);
}

fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("real Vulkan adapter");
    assert_ne!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    eprintln!("adapter: {}", adapter.get_info().name);
    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("bench-measures-fixture"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))
    .expect("GPU device")
}

/// Scripted route on an 8x8 map of 15 m cells; street = row cz=1 and column cx=3.
/// Car 0 visits, by hand: (2,1) new, (3,1) new, (2,1) again, (3,2) new, (5,2) not a
/// street, (3,3) new, outside the map, the birth cell (1,1) again, (4,1) new on the tick
/// it dies, then (6,1) dead. Hand count: 5 new cells -> U = 75 m. Car 1 stays parked in
/// its birth cell: U = 0.
#[test]
#[ignore = "exclusive real GPU; bench measures U fixture"]
fn gpu_scripted_route_u_matches_hand_count() {
    let (device, queue) = device();
    let mut mask = StreetMask::empty(8, 8, CELL_M);
    for c in 0..8 {
        mask.set(c, 1);
        mask.set(3, c);
    }
    let measures = BenchMeasuresGpu::new(&device, 2, mask);
    let route: [[f32; 2]; 12] = [
        [20.0, 20.0], // birth, cell (1,1)
        [25.0, 20.0],
        [35.0, 20.0],
        [50.0, 20.0],
        [35.0, 20.0],
        [50.0, 35.0],
        [80.0, 35.0],
        [50.0, 50.0],
        [-5.0, 50.0],
        [20.0, 20.0],
        [65.0, 20.0], // tick 10: dies here, still counted
        [95.0, 20.0], // tick 11: dead, not counted
    ];
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let make = |label: &str, floats: usize| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (floats * 4) as u64,
            usage: storage,
            mapped_at_creation: false,
        })
    };
    let input = make("in", 2 * PHYSICS_INPUT_STRIDE);
    let output = make("out", 2 * PHYSICS_OUTPUT_STRIDE);
    let body = make("body", 2 * BODY_STRIDE);
    let write = |tick: usize| {
        let mut pin = vec![0.0f32; 2 * PHYSICS_INPUT_STRIDE];
        let mut pout = vec![0.0f32; 2 * PHYSICS_OUTPUT_STRIDE];
        let mut state = vec![0.0f32; 2 * BODY_STRIDE];
        let prev = route[tick.saturating_sub(1)];
        let now = route[tick];
        pin[36] = prev[0];
        pin[38] = prev[1];
        pout[36] = now[0];
        pout[38] = now[1];
        // Reverse gear on ticks 2 and 3, forward otherwise; brake on tick 4.
        pin[55] = f32::from_bits(if tick == 2 || tick == 3 { 0 } else { 2 });
        pin[52] = if tick == 4 { 0.5 } else { 0.0 };
        pin[PHYSICS_INPUT_STRIDE + 36] = 20.0;
        pin[PHYSICS_INPUT_STRIDE + 38] = 20.0;
        pin[PHYSICS_INPUT_STRIDE + 55] = f32::from_bits(2);
        pout[PHYSICS_OUTPUT_STRIDE + 36] = 20.0;
        pout[PHYSICS_OUTPUT_STRIDE + 38] = 20.0;
        for b in 0..2 {
            state[b * BODY_STRIDE + 8] = 0.9;
            state[b * BODY_STRIDE + 29] = if b == 0 && tick >= 10 { 0.0 } else { 1.0 };
            state[b * BODY_STRIDE + 51] = 2.0;
            state[b * BODY_STRIDE + 52] = 3.0;
        }
        queue.write_buffer(&input, 0, bytemuck::cast_slice(&pin));
        queue.write_buffer(&output, 0, bytemuck::cast_slice(&pout));
        queue.write_buffer(&body, 0, bytemuck::cast_slice(&state));
    };
    write(0);
    let mut encoder = device.create_command_encoder(&Default::default());
    measures
        .encode_reset(&device, &mut encoder, &input, &output, &body, 2)
        .unwrap();
    queue.submit(Some(encoder.finish()));
    for tick in 1..route.len() {
        write(tick);
        let mut encoder = device.create_command_encoder(&Default::default());
        measures
            .encode_accumulate(&device, &mut encoder, &input, &output, &body, 2, tick)
            .unwrap();
        queue.submit(Some(encoder.finish()));
    }
    let rows = measures.read(&device, &queue, 2).unwrap();
    eprintln!("car0 {:?}\ncar1 {:?}", rows[0], rows[1]);
    let car = &rows[0];
    assert_eq!(car[C_CELLS], 5.0, "hand count: 5 new street cells");
    assert_eq!(car[C_CELLS] * CELL_M, 75.0);
    assert_eq!(car[C_TICKS], 11.0);
    assert_eq!(car[C_ALIVE_TICKS], 10.0, "the tick of death counts, later ones do not");
    assert_eq!(car[C_DEATH_TICK], 10.0);
    assert_eq!(car[C_REVERSE], 2.0);
    // Reverse on ticks 2 and 3: (25,20)->(35,20) enters (2,1) new, 10 m; (35,20)->(50,20)
    // enters (3,1) new, 15 m. Both cells also stay in U.
    assert_eq!(car[C_REVERSE_CELLS], 2.0, "cells first entered in reverse");
    assert_eq!(car[C_REVERSE_ODOMETER_M], 25.0, "metres in reverse");
    assert_eq!(car[C_BRAKE], 1.0);
    assert_eq!(car[C_BASAL_J], 20.0);
    assert_eq!(car[C_MOTION_J], 30.0);
    assert_eq!(car[C_INTEGRITY_START], 0.9);
    assert_eq!(car[C_BIRTH_CELL], 9.0, "cell (1,1) = 1*8+1");
    let parked = &rows[1];
    assert_eq!(parked[C_CELLS], 0.0, "parked car: U = 0");
    assert_eq!(parked[C_ODOMETER_M], 0.0);
    assert_eq!(parked[C_ALIVE_TICKS], 11.0);
    assert_eq!(parked[C_DEATH_TICK], -1.0);
}
