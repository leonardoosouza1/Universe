//! `gpu_evolve` argument loop, part 2 of 2 (see `arms_1.rs`).

use super::Cli;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

/// Flags "--damage" .. "--slow-kinematics" (37 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_5(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        // D4: dano oculto (0=off; 1=escala padrão). Ver ESCADA_DIFICULDADE.md.
        "--damage" => {
            i += 1;
            if i < args.len() {
                DANO_ESCALA.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        // D3: ruído sensorial (σ em unidades i8; 6 ≈ 5% da faixa) + prob de falha.
        "--sensory-noise" => {
            i += 1;
            if i < args.len() {
                c.ruido_sigma = args[i].parse().unwrap_or(0.0);
            }
        }
        "--dropout-noise" => {
            i += 1;
            if i < args.len() {
                c.ruido_drop = args[i].parse().unwrap_or(0.0);
            }
        }
        // D5: clima — μ base (<1 = escorregadio), freq espacial, vento N.
        "--weather" => {
            i += 1;
            if i < args.len() {
                c.clima_mu = args[i].parse().unwrap_or(1.0);
            }
        }
        "--weather-freq" => {
            i += 1;
            if i < args.len() {
                c.clima_freq = args[i].parse().unwrap_or(0.0);
            }
        }
        "--wind" => {
            i += 1;
            if i + 1 < args.len() {
                c.vento_x = args[i].parse().unwrap_or(0.0);
                i += 1;
                c.vento_z = args[i].parse().unwrap_or(0.0);
            }
        }
        // D6: fantasma do campeão anterior (bônus de vida por estar à frente).
        "--ghost" => {
            c.fantasma_on = true;
        }
        // ESCADA completa (controlador automático de dificuldade; ver escada.rs).
        "--ladder" => {
            c.escada_on = true;
        }
        // ── HOSTILE WORLD (BODY PHASE, 2026-08-17) ───────────────────
        //
        // INTEROCEPTION — turns the BODY BLOCK on: eight CPU-computed values
        // per being per tick reach the sensory wave (registry
        // `perception::channels::BODY_SLOTS`). Off by default: it changes the
        // input distribution of ch98/ch114-117, so an existing champion needs
        // a paired A/B, not faith (CLAUDE.md rule 3, same contract as
        // `--real-peripheral-vision` above).
        //
        // Two of the eight slots are SOURCE MOVES that carry the same number
        // the old path carried (ch70 with the thermal model off, ch71 always),
        // so the flag's real content is: OwnFuel becomes visible, and the five
        // measured-dead channels stop being constant. That is why it deserves
        // its own flag instead of riding along with a world pressure.
        "--interoception" => {
            universe::gpu::perception::BODY_CHANNELS_ON.store(true, Ordering::Relaxed);
        }
        // D7 — scarce resource: M energy stations, M < N beings.
        "--resource-scarce" => {
            i += 1;
            if i < args.len() {
                STATIONS_N.store(args[i].parse().unwrap_or(0), Ordering::Relaxed);
            }
        }
        "--resource-load" => {
            i += 1;
            if i < args.len() {
                STATION_CAPACITY.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--resource-regen" => {
            i += 1;
            if i < args.len() {
                STATION_REGEN.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--resource-radius" => {
            i += 1;
            if i < args.len() {
                STATION_RADIUS_M.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--resource-transfer" => {
            i += 1;
            if i < args.len() {
                STATION_TRANSFER.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        // PREDATOR — dose is a FRACTION of the measured typical speed, so the
        // same number means the same pressure on every track.
        "--predator" => {
            i += 1;
            if i < args.len() {
                PREDATOR_SPEED_FRAC
                    .store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--predator-drain" => {
            i += 1;
            if i < args.len() {
                PREDATOR_DRAIN.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--predator-radius" => {
            i += 1;
            if i < args.len() {
                PREDATOR_RADIUS_M.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--predator-perception" => {
            i += 1;
            if i < args.len() {
                PREDATOR_PERCEPT_M.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--predator-grace" => {
            i += 1;
            if i < args.len() {
                PREDATOR_GRACE_TICKS.store(args[i].parse().unwrap_or(0), Ordering::Relaxed);
            }
        }
        "--predator-spawn" => {
            i += 1;
            if i < args.len() {
                PREDATOR_SPAWN_BACK_M
                    .store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        // TYRE THERMAL — dose = depth of the grip curve; DC gain re-normalised
        // to 1.0 at every dose, so a bigger dose is a wider SWING, never less
        // grip on average (see TIRE_THERMAL_GAIN in statics.rs).
        "--tire-thermal" => {
            i += 1;
            if i < args.len() {
                TIRE_THERMAL_GAIN.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        // D8 — perception costs energy: a per-family subscription paid in life.
        "--sensor-cost" => {
            i += 1;
            if i < args.len() {
                SENSOR_COST.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--sensor-cost-k" => {
            i += 1;
            if i < args.len() {
                SENSOR_COST_K.store(args[i].parse().unwrap_or(4), Ordering::Relaxed);
            }
        }
        "--sensor-cost-cap" => {
            i += 1;
            if i < args.len() {
                SENSOR_COST_CAP.store(args[i].parse().unwrap_or(2.0), Ordering::Relaxed);
            }
        }
        // PILOTO POR FÓRMULA (PILOTO_POR_FORMULA.md): ser 0 dirigido pelo
        // controlador ridge destilado do replay do campeão.
        "--pilot-formula" => {
            i += 1;
            if i < args.len() {
                c.piloto_formula_path = Some(args[i].clone());
            }
        }
        // PILOTO v2 (não-linear, base pirâmide + arctanh na saída). Erra 31%
        // menos no held-out temporal que o linear (0,179 vs 0,261) — a pergunta
        // que este flag responde é se isso passa do limiar em que o erro deixa
        // de acumular em malha fechada.
        "--pilot-forge" => {
            i += 1;
            if i < args.len() {
                c.piloto_forja_path = Some(args[i].clone());
            }
        }
        // Controle do portão: abstenção ALEATÓRIA na mesma dose (ver
        // piloto_linear.rs). Responde "o portão escolhe bem ou qualquer
        // intervenção do cérebro na mesma taxa já bastaria?".
        "--random-gate" => {
            i += 1;
            if i < args.len() {
                c.portao_aleatorio = args[i].parse().unwrap_or(0.0);
            }
        }
        "--gate-seed" => {
            i += 1;
            if i < args.len() {
                c.portao_semente = args[i].parse().unwrap_or(0);
            }
        }
        "--life-earn" => {
            i += 1;
            if i < args.len() {
                c.life_earn = args[i].parse().unwrap_or(0.0);
            }
        }
        "--width" => {
            i += 1;
            if i < args.len() {
                c.track_width = args[i].parse().unwrap_or(18.0);
            }
        }
        "--fitness" => {
            i += 1;
            if i < args.len() {
                c.modo_fitness = args[i].clone();
            }
        }
        "--steer-alpha" => {
            i += 1;
            if i < args.len() {
                c.steer_alpha = args[i].parse().unwrap_or(0.5);
            }
        }
        "--motor-head" => {
            i += 1;
            c.motor_head_mode = match args.get(i).map(String::as_str) {
                Some("spline") => 0,
                Some("linear") => 1,
                _ => {
                    eprintln!("ERROR --motor-head requires spline or linear");
                    crate::batch::exit(1)
                }
            };
        }
        "--throttle-arbitration" => {
            i += 1;
            c.throttle_arbitration_mode = match args.get(i).map(String::as_str) {
                Some("legacy") => 0,
                Some("signed") => 1,
                _ => {
                    eprintln!("ERROR --throttle-arbitration requires legacy or signed");
                    crate::batch::exit(1)
                }
            };
        }
        "--reverse-controller-v2" => {
            c.reverse_controller_mode = reverse_controller::ReverseMode::V2;
        }
        "--legacy-reverse-controller" => {
            c.reverse_controller_mode = reverse_controller::ReverseMode::Legacy;
        }
        "--slow-kinematics" => {
            i += 1;
            c.canonical_slow_kinematics = match args.get(i).map(String::as_str) {
                Some("legacy") => false,
                Some("canonical") => true,
                _ => {
                    eprintln!("ERROR --slow-kinematics requires legacy or canonical");
                    crate::batch::exit(1)
                }
            };
        }
        _ => return None,
    }
    Some(i)
}

/// Flags "--wall-probes" .. "--world" (40 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_6(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        "--wall-probes" => {
            i += 1;
            c.continuous_probes = match args.get(i).map(String::as_str) {
                Some("legacy") => false,
                Some("continuous") => true,
                _ => {
                    eprintln!("ERROR --wall-probes requires legacy or continuous");
                    crate::batch::exit(1)
                }
            };
        }
        // Regra de três do combustível: tanque = f(volta da pista) × k. Ver statics.rs.
        "--fuel-auto" => {
            i += 1;
            if i < args.len() {
                c.fuel_auto_k = Some(args[i].parse().unwrap_or(0.0));
                c.fuel_on = true;
            }
        }
        "--fuel" => {
            c.fuel_on = true;
        }
        "--fuel-tank" => {
            i += 1;
            if i < args.len() {
                c.fuel_tank = args[i].parse().unwrap_or(1.0);
                c.fuel_auto_k = None;
                c.fuel_on = true;
            }
        }
        "--no-fuel" => {
            c.fuel_on = false;
            c.fuel_auto_k = None;
        }
        "--refuel-lap-only" => {
            c.setor_paga = false;
        }
        "--audit-vision" => {
            c.auditar_visao = true;
        }
        // `--retina-beings` (docs/RETINA-BEINGS.md §2): the retina also
        // intersects each ray with every OTHER being's body. Off by default — it
        // changes the input distribution of every existing champion (CLAUDE.md
        // rule 3), so an old champion needs a paired A/B, not faith.
        "--retina-beings" => {
            RETINA_BEINGS_ON.store(true, Ordering::Relaxed);
        }
        // Perceptual horizon, metres. A value <= 0 (or unparseable) keeps the
        // default rather than blinding the run: `visao::pitch_at` would clamp a
        // zero to 1 m anyway, and a silent 1 m retina is not a control arm.
        "--retina-centered-grid" => {
            c.retina_centered_grid = true;
        }
        "--retina-road-view" => {
            i += 1;
            let value = args
                .get(i)
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && (20.0..=300.0).contains(v))
                .unwrap_or_else(|| {
                    eprintln!("--retina-road-view requires metres in [20, 300]");
                    crate::batch::exit(2);
                });
            c.road_view_range_m = Some(value);
        }
        "--retina-range" => {
            i += 1;
            if i < args.len() {
                let v: f32 = args[i].parse().unwrap_or(universe::visao::ALCANCE_PADRAO);
                if v > 0.0 {
                    c.retina_range_m = v;
                } else {
                    eprintln!(
                        "--retina-range {v} is not positive; keeping the default \
                         {:.1} m",
                        universe::visao::ALCANCE_PADRAO
                    );
                }
            }
        }
        // Remove os buracos intencionais da pista (world.rs:141). Existia so no
        // caminho Bevy (main.rs:50); exposto aqui porque a bateria pos-refatoracao
        // mostrou a POPULACAO estacionada em 1.076 m por 20 geracoes — 11 m antes
        // do campo de buracos (1.087-1.092 m). Este A/B e o que separa "nao
        // aprendem a desviar" de "os buracos sao a segunda parede".
        "--no-holes" => {
            universe::world::NO_HOLES.store(true, Ordering::Relaxed);
        }
        // Câmbio: travado (histórico, teto 21,5 m/s), auto (RPM, paridade Bevy)
        // ou neural (auto + intent[3]/[4]). Ver CAMBIO_MODO em statics.rs.
        "--gearbox-curriculum" => {
            CAMBIO_CURRICULO.store(true, Ordering::Relaxed);
        }
        "--gearbox-ceiling" => {
            i += 1;
            if i < args.len() {
                CAMBIO_TETO
                    .store(args[i].parse().unwrap_or(6).clamp(2, 6), Ordering::Relaxed);
            }
        }
        "--gearbox" => {
            i += 1;
            if i < args.len() {
                let m = match args[i].as_str() {
                    "travado" => 0u32,
                    "auto" => 1,
                    "neural" => 2,
                    other => {
                        // check-language: allow -- the three MODE names are the
                        // machine contract of the battery scripts; only the
                        // sentence around them is translated here.
                        eprintln!(
                            "--gearbox '{other}' is invalid (travado|auto|neural); using travado"
                        );
                        0
                    }
                };
                CAMBIO_MODO.store(m, Ordering::Relaxed);
            }
        }
        // Congela a mutação das linhas 5..48 de L2 (saídas que nenhum pipeline
        // lê — "feature neurons" sem consumidor; 4.128 pesos de busca inerte).
        "--l2-freeze-blind" => {
            c.congela_l2_cegas = true;
        }
        "--no-l2-freeze-blind" => {
            c.congela_l2_cegas = false;
        }
        // M3: regiões DIRIGIDAS (teto de referência) — ver evolution.rs::mascara_permite.
        "--region-mask" => {
            c.mascara_regioes = true;
        }
        "--no-region-mask" => {
            c.mascara_regioes = false;
        }
        // E-REG2 (M2): semeia τ por BLOCO (mesmos 4 blocos do M3) — reflexo
        // curto na parede/estrada, longo no associativo. Função segue tempo?
        "--tau-seeded" => {
            c.tau_semeado = true;
        }
        "--no-tau-seeded" => {
            c.tau_semeado = false;
        }
        // Visão periférica REAL: ch144-159 deixam de ser cópia bit-a-bit da
        // fóvea e passam a olhar as bordas da retina (ver perception.wgsl).
        // Off por padrão — muda a DISTRIBUIÇÃO de entrada, então campeão
        // antigo precisa de A/B pareado, não de fé.
        "--real-peripheral-vision" => {
            universe::gpu::perception::PERIF_REAL.store(true, Ordering::Relaxed);
        }
        // M4: maestro de regiões (lento→gates com reserva). Ver statics.rs.
        "--neuromod-regions" => {
            NEUROMOD_REGIOES.store(true, Ordering::Relaxed);
        }
        "--no-neuromod-regions" => {
            NEUROMOD_REGIOES.store(false, Ordering::Relaxed);
        }
        // Laboratório de observação: grava a cadeia neural do ser 0 por tick
        // (394 f32/linha, ver context.rs). Usar com --retomar --gens 1.
        "--observe" => {
            i += 1;
            if i < args.len() {
                c.observar_path = Some(args[i].clone());
            }
        }
        // Open-loop screen, input side: records the raw 192-channel sensory
        // wave for being 0 (the same being --observe records), one row per
        // tick (195 f32/row, see gpu::wave_record). Off by default — forces a
        // per-tick readback of the whole wave buffer.
        "--record-wave" => {
            i += 1;
            if i < args.len() {
                c.gravar_onda_path = Some(args[i].clone());
            }
        }
        "--curve-portal" => {
            c.portal_curva = true;
        }
        "--slow-steer" => {
            i += 1;
            if i < args.len() {
                c.slow_steer_auth = args[i].parse().unwrap_or(0.20);
            }
        }
        "--refuel-laps" => {
            i += 1;
            if i < args.len() {
                c.refuel_laps = args[i].parse().unwrap_or(1).max(1);
            }
        }
        "--life-cap" => {
            i += 1;
            if i < args.len() {
                c.life_cap_arg = args[i].parse().unwrap_or(0);
            }
        }
        "--n-elite" => {
            i += 1;
            if i < args.len() {
                c.evo_n_elite = args[i].parse().unwrap_or(3);
            }
        }
        "--tourney" => {
            i += 1;
            if i < args.len() {
                c.evo_tourney = args[i].parse().unwrap_or(3);
            }
        }
        "--gen-offset" => {
            i += 1;
            if i < args.len() {
                c.gen_offset = args[i].parse().unwrap_or(0);
            }
        }
        "--activation" => {
            c.ativacao_on = true;
        }
        "--activation-n" => {
            i += 1;
            if i < args.len() {
                c.ativacao_n = args[i].parse().unwrap_or(64).max(1);
            }
        }
        "--regions" => {
            c.regioes_on = true;
        }
        "--panel" => {
            c.painel_on = true;
        }
        "--panel-port" => {
            i += 1;
            if i < args.len() {
                c.painel_porta = args[i].parse().unwrap_or(3200);
                c.painel_on = true;
            }
        }
        "--tracks" => {
            i += 1;
            if i < args.len() {
                c.pistas = parse_pistas(&args[i]);
            }
        }
        // `--world <spec>` (repeatable): a parametric WorldSpec, see
        // `universe::world_spec::parse`. A bad spec exits loudly (2) instead of
        // silently falling back — unlike `--tracks`, this is a deliberate
        // difficulty experiment, so a typo should not quietly train on 8005.
        "--world" => {
            i += 1;
            if i < args.len() {
                match universe::world_spec::parse(&args[i]) {
                    Ok(spec) => c.mundos.push(spec),
                    Err(e) => {
                        eprintln!("{e}");
                        crate::batch::exit(2);
                    }
                }
            }
        }
        _ => return None,
    }
    Some(i)
}

/// Flags "--world-file" .. "--out" (29 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_7(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        "--world-file" => {
            i += 1;
            if i < args.len() {
                match universe::world_spec::parse_world_file(std::path::Path::new(&args[i]))
                {
                    Ok(mut specs) => c.mundos.append(&mut specs),
                    Err(e) => {
                        eprintln!("{e}");
                        crate::batch::exit(2);
                    }
                }
            }
        }
        "--track-held-out" => {
            i += 1;
            if i < args.len() {
                c.pista_held_out = args[i].parse().ok();
            }
        }
        "--held-out-every" => {
            i += 1;
            if i < args.len() {
                c.held_out_cada = args[i].parse().unwrap_or(5).max(1);
            }
        }
        "--tracks-per-gen" => {
            i += 1;
            match args.get(i).map(|s| multitrack::TracksPerGen::parse(s)) {
                Some(Ok(k)) => c.tracks_per_gen = Some(k),
                Some(Err(e)) => {
                    eprintln!("ERROR --tracks-per-gen: {e}");
                    crate::batch::exit(2);
                }
                None => {
                    eprintln!("ERROR --tracks-per-gen needs a value (K >= 1 or all)");
                    crate::batch::exit(2);
                }
            }
        }
        "--held-out-own-tank" => {
            c.held_out_own_tank = true;
        }
        "--piece-stats" => {
            c.piece_stats_on = true;
        }
        "--replay-every" => {
            i += 1;
            if i < args.len() {
                c.replay_every = args[i].parse().unwrap_or(1).max(1);
            }
        }
        // ── FLY MAP (docs/FLY-MAP-BRAIN.md §5) ───────────────────────────
        // `--fly-map` is the switch that turns the whole subsystem on: without a
        // path there is no map, so `--fly-brain` and the four rates have nothing
        // to act on and the run takes exactly the old code path.
        "--fly-map" => {
            i += 1;
            if i < args.len() {
                c.fly_map_path = Some(args[i].clone());
            }
        }
        // Turns the map into the DRIVER (its three commands replace the fast
        // brain's intents) and, with it, the mutation of the `fly` block — the
        // same coupling `--hippocampus-sector` has, and for the same reason: that
        // block is the last consumer of `rng`, so a run that does not ask for it
        // must not draw from it at all.
        "--fly-brain" => {
            FLY_BRAIN.store(true, Ordering::Relaxed);
            universe::gpu::evolution::FLY_MUTATE_ON.store(true, Ordering::Relaxed);
        }
        "--fly-spiking" => {
            c.fly_spiking_on = true;
            FLY_SPIKING.store(true, Ordering::Relaxed);
            // Spiking is itself a command source. Enable the same fly genome
            // mutation path as --fly-brain so the selected connectome bindings
            // can evolve during the run.
            universe::gpu::evolution::FLY_MUTATE_ON.store(true, Ordering::Relaxed);
        }
        "--brain-control" => {
            i += 1;
            match args.get(i).map(String::as_str) {
                Some("direct") => c.brain_control_direct = true,
                Some("legacy") => c.brain_control_direct = false,
                _ => {
                    eprintln!("[ERROR] --brain-control requires `direct` or `legacy`.");
                    crate::batch::exit(2);
                }
            }
        }
        "--fly-tau" => {
            i += 1;
            if i < args.len() {
                c.fly_tau_steps = args[i].parse().unwrap_or(c.fly_tau_steps).max(1);
            }
        }
        "--fly-p-bind" => {
            i += 1;
            if i < args.len() {
                c.evo_fly_p_bind = args[i].parse().unwrap_or(c.evo_fly_p_bind);
            }
        }
        "--fly-p-off" => {
            i += 1;
            if i < args.len() {
                c.evo_fly_p_off = args[i].parse().unwrap_or(c.evo_fly_p_off);
            }
        }
        "--fly-p-on" => {
            i += 1;
            if i < args.len() {
                c.evo_fly_p_on = args[i].parse().unwrap_or(c.evo_fly_p_on);
            }
        }
        "--fly-sigma" => {
            i += 1;
            if i < args.len() {
                c.evo_fly_sigma = args[i].parse().unwrap_or(c.evo_fly_sigma);
            }
        }
        "--fly-log-every" => {
            i += 1;
            if i < args.len() {
                c.fly_log_every = args[i].parse().unwrap_or(0);
            }
        }
        "--fly-spiking-trace" => {
            i += 1;
            if i < args.len() {
                c.fly_spiking_trace_path = Some(args[i].clone());
            }
        }
        "--fly-spiking-trace-every" => {
            i += 1;
            if i < args.len() {
                c.fly_spiking_trace_every = args[i].parse().unwrap_or(64).max(1);
            }
        }
        "--fly-spiking-trace-being" => {
            i += 1;
            if i < args.len() {
                c.fly_spiking_trace_being = args[i].parse().unwrap_or(0);
            }
        }
        // Anatomical binding (docs/FLY-MAP-BRAIN.md "Eye binding"): every neuron
        // the exporter wired to a retina pixel is driven by that pixel instead of
        // by the genome's channel binding. Requires a v2 map with the
        // pixel-binding block — checked below, once the map itself has loaded,
        // the same two-step shape as `--fly-brain` needing `--fly-map`.
        "--fly-eye" => {
            universe::fly_map::FLY_EYE_ON.store(true, Ordering::Relaxed);
        }
        // Reads the anatomical steering reflex straight off the map instead of
        // evolving a readout (docs/FLY-MAP-BRAIN.md "Reflex readout"): checked
        // below, once the map itself has loaded, the same two-step shape as
        // `--fly-eye`/`--fly-brain` needing `--fly-map`.
        "--fly-reflex-alpha" => {
            i += 1;
            c.fly_reflex_alpha_v = brain_backend::finite_parameter(
                args.get(i),
                "--fly-reflex-alpha",
                0.0,
                1.0,
            )
            .unwrap_or_else(|error| {
                eprintln!("[ERROR] {error}");
                crate::batch::exit(2)
            });
        }
        "--fly-reflex-gain" => {
            i += 1;
            c.fly_reflex_gain_v = brain_backend::finite_parameter(
                args.get(i),
                "--fly-reflex-gain",
                0.0,
                f32::MAX,
            )
            .unwrap_or_else(|error| {
                eprintln!("[ERROR] {error}");
                crate::batch::exit(2)
            });
        }
        "--fly-readout-norm" => {
            // The measured quantity (191v/193v) is the normalised asymmetry index, not
            // the raw group difference; F3v showed the difference pins the wheel to one
            // side. Off by default so every historical run stays bit-identical.
            universe::fly_map::FLY_READOUT_NORM_ON.store(true, Ordering::Relaxed);
        }
        "--fly-readout" => {
            i += 1;
            if i >= args.len() {
                eprintln!(
                    "[ERROR] --fly-readout requires a value: genome | reflex.\n\
                     [ERROR] `genome` is the default (the fly block's own \
                     out_pair genes select the readout, as today)."
                );
                crate::batch::exit(1);
            }
            match args[i].as_str() {
                "genome" => {
                    universe::fly_map::FLY_READOUT_REFLEX_ON
                        .store(false, Ordering::Relaxed);
                }
                "reflex" => {
                    universe::fly_map::FLY_READOUT_REFLEX_ON.store(true, Ordering::Relaxed);
                }
                other => {
                    eprintln!(
                        "[ERROR] --fly-readout {other}: unknown mode.\n\
                         [ERROR] Valid values are: genome | reflex.\n\
                         [ERROR] Refusing to fall back to `genome` — a run that \
                         silently swaps\n\
                         [ERROR] the readout arm under test reports plausible \
                         numbers for a\n\
                         [ERROR] command source nobody asked for."
                    );
                    crate::batch::exit(1);
                }
            }
        }
        "--fly-cruise-throttle" => {
            i += 1;
            c.fly_cruise_throttle_v = brain_backend::finite_parameter(
                args.get(i),
                "--fly-cruise-throttle",
                0.0,
                1.0,
            )
            .unwrap_or_else(|error| {
                eprintln!("[ERROR] {error}");
                crate::batch::exit(2)
            });
        }
        "--fly-reflex-sign" => {
            i += 1;
            if i < args.len() {
                c.fly_reflex_sign_v = match args[i].as_str() {
                    "1" => 1.0,
                    "-1" => -1.0,
                    other => {
                        eprintln!(
                            "[ERROR] --fly-reflex-sign {other}: only 1 or -1 are \
                             valid — the sign convention that maps \"motion on \
                             the left\" to a left or right turn is not \
                             documented anywhere in this repository \
                             (docs/FLY-MAP-BRAIN.md \"Reflex readout\"), so it \
                             is an experiment arm, not a free gain."
                        );
                        crate::batch::exit(1);
                    }
                };
            }
        }
        "--resume" => {
            c.retomar = true;
        }
        "--out" => {
            i += 1;
            if i < args.len() {
                c.out_dir = args[i].clone();
            }
        }
        _ => return None,
    }
    Some(i)
}

