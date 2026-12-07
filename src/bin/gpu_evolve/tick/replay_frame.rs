//! Leader replay frame (16 Hz): pose, speed, laps, life, fuel, applied and raw motor commands,
//! wall distances of every recorded being. Moved verbatim (modsplit step 7).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::generation::*;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::tick::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

/// Leader replay frame of this tick (every 4th tick).
pub(crate) fn record(su_ctx: &mut GpuSetup, g_replay: &mut ReplayOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, tick_i: usize) {
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let ReplayOfGen { n_grav, replay_life_capacity, ref replay_path, ref mut replay_writer, .. } = *g_replay;
    let StatesOfGen { ref mut states, .. } = *g_states;
    let Accumulators { ref mut dist_acum, ref mut voltas_reais, .. } = *g_acc;
    // Odômetro: distância euclidiana entre pos[t-1] e pos[t].
    // Com dt=1/64s e v≤60m/s, passo ≤0.94m → erro ≈ arclength < 0.1%.
    // Quadro de replay do líder, a 16 Hz.
    if (tick_i + 1) % 4 == 0 {
        if let Some(rw) = replay_writer {
            for lider in 0..n_grav {
                let ph = &states[lider].phys;
                let vel = (ph.vel[0].powi(2) + ph.vel[2].powi(2)).sqrt();
                let raw = ctx
                    .replay_raw_motor
                    .get(lider)
                    .copied()
                    .unwrap_or([f32::NAN; 3]);
                if raw.iter().any(|v| !v.is_finite()) {
                    eprintln!(
                        "ERROR --replay: missing/nonfinite raw motor command for being {lider} at tick {}",
                        tick_i + 1
                    );
                    crate::batch::exit(1);
                }
                let fuel_norm = if FUEL_ON.load(Ordering::Relaxed) {
                    let tank = (states[lider].fuel_capacity as f32).max(0.01);
                    ((states[lider].fuel as f32 / tank).clamp(0.0, 1.0) * 127.0) as u8
                } else {
                    0
                };
                let rf = universe::replay::ReplayFrame {
                    pos: ph.pos,
                    fwd: [ph.fwd[0], ph.fwd[2]],
                    speed: vel,
                    yaw_rate: ph.av_y,
                    arc_prog: dist_acum[lider] as f32,
                    laps: voltas_reais[lider].min(u16::MAX as u32) as u16,
                    gear: ph.current_gear as u8,
                    // Vida restante no lugar do HP: é o recurso que este caminho
                    // realmente consome, e é o que explica o ser parar.
                    hp_norm: ((states[lider].life_left.max(0.0) as f32
                        / replay_life_capacity as f32)
                        .min(1.0)
                        * 127.0) as u8,
                    fuel_norm,
                    tick: (tick_i + 1) as u32,
                    // COMANDOS: sem eles não dá para separar "o cérebro não manda
                    // virar" de "o carro não consegue virar" — e é exatamente essa a
                    // pergunta agora que sabemos que todos param na primeira curva.
                    // `intent_*` é a decisão neural crua; `final_*` é o que a física
                    // recebeu depois do KAN, da modulação lenta e do trecho de ré.
                    final_thr: ph.throttle,
                    final_str: ph.steer,
                    final_brk: ph.brake_cmd,
                    // Distâncias às paredes: agora gravadas de verdade (Conserto 4, 2026-08-12).
                    // Antes chegavam zeradas via ..Default::default(). Com estes valores é
                    // possível saber exatamente o que o cérebro via ao parar na curva.
                    dist_wall_l: states[lider].dist_wall_l,
                    dist_wall_r: states[lider].dist_wall_r,
                    dist_wall_f: states[lider].dist_wall_f,
                    intent_thr: raw[0],
                    intent_str: raw[1],
                    intent_brk: raw[2],
                    ..Default::default()
                };
                if let Err(error) = rw.write_frame(lider as u8, &rf) {
                    eprintln!("ERROR --replay {}: {error}", replay_path.display());
                    crate::batch::exit(1);
                }
            }
        }
    }

}

