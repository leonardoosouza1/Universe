//! Real-GPU contract for the carro-vivo "no liquid" row (M5, #274): a negative τ rate
//! in `buf_tau` makes the fast liquid filter pass its input through unchanged and
//! leaves that being's CfC state and fatigue untouched. No CPU oracle: the KAN is set
//! to the identity (all knots 1.0), so the filter input is the raw wave byte itself.
use super::*;

const N: usize = 2;
const DT: f32 = 1.0 / 64.0;

fn device() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>, String) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("CONTRACT FAIL: real Vulkan GPU unavailable; no skip/fallback");
    let info = adapter.get_info();
    assert!(
        matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
        "CONTRACT FAIL: software/nonphysical adapter: {info:?}"
    );
    eprintln!("CONTRACT GPU: {} ({:?})", info.name, info.device_type);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("liquid-bypass-contract"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))
    .expect("CONTRACT FAIL: GPU device");
    (Arc::new(device), Arc::new(queue), info.name)
}

fn read_f32(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<f32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liquid-bypass-readback"),
        size: src.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
    queue.submit(Some(enc.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let values = bytemuck::cast_slice::<u8, f32>(&staging.slice(..).get_mapped_range()).to_vec();
    staging.unmap();
    values
}

/// Runs three brain dispatches with being 0's τ set to `being0_rate` on every channel
/// and returns (being-0 filter output per tick, raw wave, final buf_cfc, final fatigue).
fn run(being0_rate: f32) -> (Vec<Vec<f32>>, Vec<i32>, Vec<f32>, Vec<f32>) {
    let (device, queue, name) = device();
    let mut brain = BrainGpu::new(device.clone(), queue.clone(), name, N);
    queue.write_buffer(
        &brain.buf_kan,
        0,
        bytemuck::cast_slice(&vec![1.0f32; N * 192 * 16]),
    );
    let mut taus = vec![4.0f32; N * 96];
    taus[..96].fill(being0_rate);
    brain.upload_tau(&taus, N);
    let mut enc = device.create_command_encoder(&Default::default());
    for buffer in [&brain.buf_cfc, &brain.buf_fatigue, &brain.buf_neuron_mem] {
        enc.clear_buffer(buffer, 0, None);
    }
    queue.submit(Some(enc.finish()));
    // Nonzero bytes of both signs on every channel 0..95, identical for both beings.
    let wave: Vec<i32> = (0..N * 192)
        .map(|k| {
            let ch = (k % 192) as i32;
            let v = (ch * 37) % 200 - 100;
            if v == 0 { 55 } else { v }
        })
        .collect();
    let mut outputs = Vec::new();
    for tick in 1..=3u32 {
        brain.set_world_tick(tick);
        let mut enc = device.create_command_encoder(&Default::default());
        brain.bind_and_dispatch(&mut enc, N, &wave, DT, None);
        queue.submit(Some(enc.finish()));
        let (_, cfc_in, _) = brain.download_debug();
        outputs.push(cfc_in);
    }
    let cfc = read_f32(&device, &queue, &brain.buf_cfc);
    let fatigue = read_f32(&device, &queue, &brain.buf_fatigue);
    (outputs, wave, cfc, fatigue)
}

#[test]
#[ignore = "exclusive real GPU; carro-vivo M5 liquid bypass"]
fn negative_tau_rate_passes_filter_input_and_keeps_state() {
    let (outputs, wave, cfc, fatigue) = run(-1.0);
    for (tick, out) in outputs.iter().enumerate() {
        for ch in 0..96 {
            assert_eq!(
                out[ch], wave[ch] as f32,
                "tick {tick} channel {ch}: bypass output must equal the filter input"
            );
        }
    }
    let cfc_stride = 97;
    assert!(
        cfc[..96].iter().all(|v| *v == 0.0),
        "bypass being's liquid state changed: {:?}",
        &cfc[..8]
    );
    assert!(fatigue[..96].iter().all(|v| *v == 0.0), "bypass fatigue changed");
    // The counter still advances (other channels/beings stay on their hash sequence).
    assert_eq!(cfc[96].to_bits(), 3);
    // The neighbour with an ordinary τ integrated its input in the same dispatches.
    assert!(cfc[cfc_stride..cfc_stride + 96].iter().any(|v| *v != 0.0));
    eprintln!(
        "M5 PASS: 3 ticks x 96 channels output==input; state/fatigue 0; neighbour state[0]={}",
        cfc[cfc_stride]
    );
}

#[test]
#[ignore = "exclusive real GPU; carro-vivo M5 control arm (ordinary tau)"]
fn ordinary_tau_rate_filters_and_integrates() {
    let (outputs, wave, cfc, _) = run(4.0);
    let equal = (0..96).filter(|&ch| outputs[0][ch] == wave[ch] as f32).count();
    assert!(equal < 96, "ordinary filter must not pass its input through");
    assert!(cfc[..96].iter().any(|v| *v != 0.0));
    eprintln!("M5 CONTROL: ordinary tau, {equal}/96 channels equal input at tick 1");
}
