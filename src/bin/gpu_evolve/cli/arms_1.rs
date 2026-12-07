//! `gpu_evolve` argument loop, part 1 of 2: the arms that turn one flag into a `Cli` field (or a
//! per-thread static, `tl.rs`/`statics.rs`). Moved verbatim from `main.rs`; field names gained `c.`.

use super::Cli;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

/// Flags "--shadow-host-check" .. "--organism-signed-brake" (34 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_1(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        "--shadow-host-check" => {
            SHADOW_HOST_CHECK.store(true, Ordering::Relaxed);
        }
        "--shadow-inject" => {
            i += 1;
            let spec = args.get(i).cloned().unwrap_or_default();
            let parts: Vec<&str> = spec.split(':').collect();
            let ok = parts.len() == 3
                && SHADOW_INJECT_NAMES.contains(&parts[0]);
            let (t, c) = (parts.get(1).and_then(|v| v.parse().ok()), parts.get(2).and_then(|v| v.parse().ok()));
            match (ok, t, c) {
                (true, Some(t), Some(c)) => {
                    set_shadow_inject(Some((parts[0].to_string(), t, c)));
                }
                _ => {
                    eprintln!("ERROR --shadow-inject needs QUANTITY:TICK:CAR with QUANTITY in {}", SHADOW_INJECT_NAMES.join("|"));
                    crate::batch::exit(2);
                }
            }
        }
        "--test-panic-tick" => {
            i += 1;
            match args.get(i).and_then(|v| v.parse::<i64>().ok()).filter(|_| crate::batch::in_batch()) {
                Some(t) => TEST_PANIC_TICK.store(t, Ordering::Relaxed),
                None => {
                    eprintln!("ERROR --test-panic-tick needs a tick and is a batch test hook (--batch with --batch-test-hooks)");
                    crate::batch::exit(2);
                }
            }
        }
        "--host-sensors" => {
            HOST_SENSORS.store(true, Ordering::Relaxed);
        }
        "--sense-compare" => {
            SENSE_COMPARE.store(true, Ordering::Relaxed);
        }
        "--shadow-sense-every" => {
            i += 1;
            match args.get(i).and_then(|v| v.parse::<u32>().ok()).filter(|&v| v >= 1) {
                Some(v) => SHADOW_SENSE_EVERY.store(v, Ordering::Relaxed),
                None => {
                    eprintln!("ERROR --shadow-sense-every needs an integer >= 1");
                    crate::batch::exit(2);
                }
            }
        }
        "--driving-diagnostics" => {
            c.driving_diagnostics_on = true;
        }
        "--school-start-curriculum" => {
            i += 1;
            c.research_distance_stages = args
                .get(i)
                .ok_or_else(|| "missing curriculum".to_owned())
                .and_then(|v| research_contract::parse_curriculum(v))
                .unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    crate::batch::exit(2)
                });
        }
        "--school-service-course" => {
            i += 1;
            c.research_service_course = Some(args.get(i).and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && (12.0..=96.0).contains(v) && (*v / 3.0).fract() == 0.0)
                .unwrap_or_else(|| {eprintln!("--school-service-course requires a whole number of 3m cells in 12..=96 metres"); crate::batch::exit(2)}));
        }
        "--school-cross-city" => {
            c.school_cross_city = true;
        }
        "--school-start-distance-m" => {
            i += 1;
            c.research_start_distance = Some(
                args.get(i)
                    .ok_or_else(|| "missing start distance".to_owned())
                    .and_then(|v| research_contract::StartDistanceMetres::parse(v))
                    .unwrap_or_else(|e| {
                        eprintln!("ERROR: {e}");
                        crate::batch::exit(2)
                    }),
            );
        }
        "--city-family" => {
            i += 1;
            c.research_city_family = Some(
                args.get(i)
                    .and_then(|v| universe::organism_city::CityFamily::parse(v))
                    .unwrap_or_else(|| {
                        eprintln!("--city-family requires grid, compact or wide");
                        crate::batch::exit(2)
                    }),
            );
        }
        "--city-lane-rule" => {
            i += 1;
            match args
                .get(i)
                .and_then(|v| universe::organism_city::LaneRule::parse(v))
            {
                Some(rule) => universe::organism_city::set_lane_rule(rule),
                None => {
                    eprintln!("--city-lane-rule requires legacy or consistent");
                    crate::batch::exit(2)
                }
            }
        }
        "--city-seed" => {
            i += 1;
            c.research_city_seed = Some(
                args.get(i)
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or_else(|| {
                        eprintln!("--city-seed requires an explicit u64 environment seed");
                        crate::batch::exit(2)
                    }),
            );
        }
        "--research-body" => {
            i += 1;
            c.research_body = Some(
                args.get(i)
                    .filter(|v| matches!(v.as_str(), "fixed" | "random" | "evolved"))
                    .cloned()
                    .unwrap_or_else(|| {
                        eprintln!("--research-body requires fixed, random or evolved");
                        crate::batch::exit(2)
                    }),
            );
        }
        "--silence-channels" => {
            i += 1;
            c.silence_channels = match args
                .get(i)
                .map(|t| universe::gpu::brain::parse_silence_channels(t))
            {
                Some(Ok(ranges)) => ranges,
                Some(Err(err)) => {
                    eprintln!("--silence-channels: {err}");
                    crate::batch::exit(2)
                }
                None => {
                    eprintln!("--silence-channels requires lo-hi[,lo-hi]");
                    crate::batch::exit(2)
                }
            };
        }
        "--research-controller" => {
            i += 1;
            c.research_linear = match args.get(i).map(String::as_str) {
                Some("native") => false,
                Some("linear") => true,
                _ => {
                    eprintln!("--research-controller requires native or linear");
                    crate::batch::exit(2)
                }
            };
        }
        "--mutation-profile" => {
            i += 1;
            c.research_mutation = args
                .get(i)
                .and_then(|v| universe::gpu::evolution::MutationProfile::parse(v).ok())
                .unwrap_or_else(|| {
                    eprintln!("--mutation-profile requires legacy or head-only");
                    crate::batch::exit(2)
                });
        }
        "--school-retain-skills" => {
            i += 1;
            c.research_retention = args
                .get(i)
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| (1..=16).contains(v))
                .unwrap_or_else(|| {
                    eprintln!("--school-retain-skills requires 1..=16 slots");
                    crate::batch::exit(2)
                });
        }
        "--school-service-legacy" => {
            c.school_service_legacy = true;
        }
        "--school-stop-shaping" => {
            c.school_stop_shaping = true;
        }
        "--school-stop-envelope" => {
            c.school_stop_envelope = true;
        }
        "--school-stop-shaping-ref-mps" => {
            i += 1;
            c.school_stop_shaping_ref_mps = Some(
                args.get(i)
                    .and_then(|a| a.parse::<f32>().ok())
                    .filter(|v| *v > 0.0)
                    .unwrap_or_else(|| {
                        eprintln!(
                            "--school-stop-shaping-ref-mps requires a positive speed in m/s"
                        );
                        crate::batch::exit(2);
                    }),
            );
        }
        "--school-stop-zone-entry-min-mps" => {
            i += 1;
            c.school_stop_zone_entry_min_mps = Some(args.get(i).and_then(|a| a.parse::<f32>().ok()).filter(|v| *v > 0.0).unwrap_or_else(|| {
                eprintln!("--school-stop-zone-entry-min-mps requires a positive speed in m/s");
                crate::batch::exit(2);
            }));
        }
        "--school-stop-envelope-clamp-m" => {
            i += 1;
            c.school_stop_envelope_clamp_m = Some(args.get(i).and_then(|a| a.parse::<f32>().ok()).filter(|c| *c > 0.0).unwrap_or_else(|| {
                eprintln!("--school-stop-envelope-clamp-m requires a positive distance in metres");
                crate::batch::exit(2);
            }));
        }
        "--school-deadline-frac" => {
            i += 1;
            c.school_deadline_frac = Some(args.get(i).and_then(|a| a.parse::<f32>().ok()).filter(|f| *f > 0.0 && *f <= 1.0).unwrap_or_else(|| {
                eprintln!("--school-deadline-frac requires a fraction of the horizon in (0, 1]");
                crate::batch::exit(2);
            }));
        }
        "--school-select" => {
            i += 1;
            c.school_select = args
                .get(i)
                .and_then(|a| school_batch::SchoolSelection::parse(a))
                .unwrap_or_else(|| {
                    eprintln!("--school-select requires mean or worst");
                    crate::batch::exit(2);
                });
        }
        "--school-start-pool" => {
            i += 1;
            c.school_start_pool = args
                .get(i)
                .and_then(|a| a.parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or_else(|| {
                    eprintln!("--school-start-pool requires a positive candidate count");
                    crate::batch::exit(2);
                });
        }
        "--organism-legacy-tire-frame" => {
            statics::ORGANISM_LEGACY_TIRE_FRAME
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        "--organism-powertrain-v2" => {
            statics::ORGANISM_POWERTRAIN_V2
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        "--organism-stable-wheels" => {
            statics::ORGANISM_STABLE_WHEELS
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        "--organism-legacy-pedals" => {
            statics::ORGANISM_LEGACY_PEDALS
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        "--organism-brake-priority" => {
            statics::ORGANISM_BRAKE_PRIORITY.store(true, Ordering::Relaxed);
        }
        "--organism-signed-brake" => {
            statics::ORGANISM_SIGNED_BRAKE
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        _ => return None,
    }
    Some(i)
}

/// Flags "--school-shared-start" .. "--fixed-sensors" (43 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_2(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        "--school-shared-start" => {
            i += 1;
            c.school_shared_start = args
                .get(i)
                .and_then(|a| universe::organism_school::SharedStart::parse(a));
            if c.school_shared_start.is_none() {
                eprintln!("--school-shared-start requires rotate or fixed");
                crate::batch::exit(2);
            }
        }
        "--erase-fast-memory" => {
            c.erase_fast_memory = true;
        }
        "--vision-being" => {
            i += 1;
            c.vision_being = args.get(i).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                eprintln!("ERROR --vision-being requires a nonnegative integer");
                crate::batch::exit(1)
            });
        }
        "--vision-every" => {
            i += 1;
            c.vision_every = args
                .get(i)
                .and_then(|v| v.parse().ok())
                .filter(|v| *v > 0)
                .unwrap_or_else(|| {
                    eprintln!("ERROR --vision-every requires a positive integer");
                    crate::batch::exit(1)
                });
        }
        "--ablate" => {
            i += 1;
            c.ablate_spec = Some(args.get(i).cloned().unwrap_or_else(|| {
                eprintln!("ERROR --ablate requires cfc:N,l1:N,l2:N targets");
                crate::batch::exit(2)
            }));
        }
        "--ablate-being" => {
            i += 1;
            c.ablate_being = args.get(i).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                eprintln!("ERROR --ablate-being requires a nonnegative integer");
                crate::batch::exit(2)
            });
        }
        "--ablate-from-tick" => {
            i += 1;
            c.ablate_from_tick =
                Some(args.get(i).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                    eprintln!("ERROR --ablate-from-tick requires a u32 tick");
                    crate::batch::exit(2)
                }));
        }
        "--beings" => {
            i += 1;
            if i < args.len() {
                c.n_seres = args[i].parse().unwrap_or(60);
            }
        }
        "--ticks" => {
            i += 1;
            if i < args.len() {
                c.n_ticks = args[i].parse().unwrap_or(8_000);
            }
        }
        "--gens" => {
            i += 1;
            if i < args.len() {
                c.n_gens = args[i].parse().unwrap_or(100);
            }
        }
        "--sigma" => {
            i += 1;
            if i < args.len() {
                c.evo_sigma = args[i].parse().unwrap_or(0.05);
            }
        }
        "--p-mutate" => {
            i += 1;
            if i < args.len() {
                c.evo_p_mutate = args[i].parse().unwrap_or(0.02);
            }
        }
        "--motor-p-mutate" => {
            i += 1;
            if i < args.len() {
                c.evo_motor_p_mutate = args[i].parse().ok();
            }
        }
        "--motor-sigma" => {
            i += 1;
            if i < args.len() {
                c.evo_motor_sigma = args[i].parse().ok();
            }
        }
        "--hip-p" => {
            i += 1;
            if i < args.len() {
                c.evo_hip_p = args[i].parse().unwrap_or(1.0);
            }
        }
        "--hip-sigma" => {
            i += 1;
            if i < args.len() {
                c.evo_hip_sigma = args[i].parse().unwrap_or(0.2);
            }
        }
        "--no-slow" => {
            SLOW_ABLATED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // Curva de capacidade: quantos dos 96 neuronios de L1 ficam vivos.
        // O PR mede 6,7 dimensoes em uso; esta flag testa se isso se traduz em
        // metros — cortar ate onde o desempenho aguentar.
        "--l1-alive" => {
            i += 1;
            if i < args.len() {
                c.l1_vivos = args[i].parse().unwrap_or(0);
            }
        }
        "--resume-mix" => {
            i += 1;
            if i < args.len() {
                c.retomar_mix = args[i].parse().unwrap_or(0.85);
            }
        }
        "--switch-on-complete" => {
            i += 1;
            if i < args.len() {
                c.trocar_ao_completar = args[i].parse().unwrap_or(1);
            }
        }
        // P1.8: piso de velocidade mediana para a rota alternativa de promoção
        // do currículo (ver doc de `curriculo_veloc_min` acima).
        "--curriculum-min-speed" => {
            i += 1;
            if i < args.len() {
                c.curriculo_veloc_min = args[i].parse().unwrap_or(c.curriculo_veloc_min);
            }
        }
        // Banco de τ log-uniforme em [25 ms, 4 s] em vez do τ = 2,0 s uniforme.
        // Sem a flag o comportamento é o histórico — é o braço de controle.
        "--tau-hetero" => {
            c.tau_hetero = true;
        }
        // Prediction 186: which PARAMETRISATION builds the decay-rate bank that
        // is uploaded, without ever rewriting `Genome::tau` (so checkpoints and
        // `--resume` cross modes). `free` is the default and is today's
        // behaviour bit for bit. See `universe::tau_bank`. The three values had
        // Portuguese spellings until 2026-09-12; `cli_flags::resolve_value`
        // still accepts them, once per run, with a warning.
        "--tau-bank" => {
            i += 1;
            if i >= args.len() {
                eprintln!(
                    "[ERROR] --tau-bank requires a value: free | log-fixed | spectral.\n\
                     [ERROR] `free` is the default (96 free genes, historical behaviour)."
                );
                crate::batch::exit(1);
            }
            let given = args[i].as_str();
            let value = cli_flags::resolve_value(arg, given).unwrap_or(given);
            match universe::tau_bank::TauBankMode::from_flag(value) {
                Some(m) => set_tau_bank_mode(m),
                None => {
                    eprintln!(
                        "[ERROR] --tau-bank {given}: unknown mode.\n\
                         [ERROR] Valid values are: free | log-fixed | spectral.\n\
                         [ERROR] Refusing to fall back to `free` — a run that\n\
                         [ERROR] silently swaps the arm under test reports plausible\n\
                         [ERROR] numbers for a bank you did not ask for."
                    );
                    crate::batch::exit(1);
                }
            }
        }
        // P0.5: inicialização espectral de L1 vem LIGADA por padrão (genoma
        // nasce com ganho espectral ≈ 1.0 em vez do ~7.0 cru medido com
        // σ=0.30 i.i.d. — ver `gpu::evolution::Genome::random`). Esta flag
        // DESLIGA para rodar o braço de controle do A/B.
        "--no-spectral-init" => {
            universe::gpu::evolution::SPECTRAL_INIT_ON.store(false, Ordering::Relaxed);
        }
        "--driving-reflex-birth" => {
            universe::gpu::evolution::DRIVING_REFLEX_BIRTH_ON
                .store(true, Ordering::Relaxed);
        }
        "--no-driving-reflex-birth" => {
            universe::gpu::evolution::DRIVING_REFLEX_BIRTH_ON
                .store(false, Ordering::Relaxed);
        }
        // FASE SENSORES (degrau 1): liga a evolução de FOV/alcances/lookaheads de
        // curvatura (ver doc de `SENSORS_EVOLVE_ON`). Padrão DESLIGADA — sem esta
        // flag, todo genoma nasce e permanece em `SENSOR_DEFAULTS` (os hardcodes de
        // hoje), protegendo qualquer bateria em curso que não passe a flag nova.
        "--evolving-sensors" => {
            universe::gpu::evolution::SENSORS_EVOLVE_ON.store(true, Ordering::Relaxed);
        }
        "--snapshot-every" => {
            i += 1;
            c.snapshot_every =
                args.get(i).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                    eprintln!("invalid --snapshot-every");
                    crate::batch::exit(2)
                });
        }
        "--resume-state" => {
            i += 1;
            c.resume_state = Some(args.get(i).expect("--resume-state requires path").clone());
        }
        "--taxi-reference-witness" => {
            c.taxi_reference_witness = true;
        }
        "--scenario" => {
            i += 1;
            c.organism_taxi = match args.get(i).map(String::as_str) {
                Some("organism-taxi-v1") => true,
                Some("race-v1") => false,
                _ => {
                    eprintln!("--scenario requires race-v1 or organism-taxi-v1");
                    crate::batch::exit(2);
                }
            };
        }
        "--ecology" => {
            c.ecology_on = true;
        }
        "--ecology-founders" => {
            i += 1;
            c.ecology_founders = Some(args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0));
        }
        "--ecology-maturity-ticks" => {
            i += 1;
            c.ecology_maturity = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
        }
        "--ecology-min-progress" => {
            i += 1;
            c.ecology_progress = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN);
        }
        "--plasticity" => {
            c.lifetime_flags |= 1;
        }
        "--development" => {
            c.lifetime_flags |= 2;
        }
        "--evolving-topology" => {
            c.lifetime_flags |= 4;
        }
        "--evolve-learning" => {
            c.evolve_learning = true;
            c.lifetime_flags |= 1;
        }
        "--adaptive-curriculum" => {
            c.adaptive_curriculum_on = true;
        }
        "--evolving-body" => {
            c.evolving_body = true;
        }
        "--fixed-body" => {
            c.evolving_body = false;
        }
        // Força de volta ao braço de controle (já é o padrão) — nome literal pedido
        // pela tarefa. Vence se vier DEPOIS de `--evolving-sensors` na linha de
        // comando, igual `--sem-lento`/`--sem-init-espectral` para outros experimentos.
        "--fixed-sensors" => {
            universe::gpu::evolution::SENSORS_EVOLVE_ON.store(false, Ordering::Relaxed);
        }
        _ => return None,
    }
    Some(i)
}

/// Flags "--no-neuron-memory" .. "--mod-layers" (39 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_3(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        // P1.7 (docs/PLANO_EVOLUCAO.md) — braço de controle do cérebro
        // assíncrono, um por mecanismo. Cada um CONGELA a mutação do campo
        // (atomic em `gpu::evolution`) E força o shader a ignorar o que o
        // genoma carregar (`BrainGpu::*_off`) — ver a doc das variáveis
        // `sem_*` acima. Sem nenhuma destas flags (padrão), os três
        // mecanismos mutam livremente a partir do neutro de nascença.
        "--no-neuron-memory" => {
            c.sem_memoria_neuronal = true;
            universe::gpu::evolution::NEURON_MEM_MUTATE_ON.store(false, Ordering::Relaxed);
        }
        "--no-neuron-period" => {
            c.sem_periodo_neuronal = true;
            universe::gpu::evolution::NEURON_PERIOD_MUTATE_ON
                .store(false, Ordering::Relaxed);
        }
        "--no-neuron-threshold" => {
            c.sem_limiar_neuronal = true;
            universe::gpu::evolution::NEURON_THRESHOLD_MUTATE_ON
                .store(false, Ordering::Relaxed);
        }
        "--no-heterogeneous-activation" => {
            c.sem_ativacao_heterogenea = true;
            universe::gpu::evolution::NEURON_ACTIVATION_MUTATE_ON
                .store(false, Ordering::Relaxed);
        }

        // C1 (docs/PRD-CEREBRO-NEUROMOD.md §C1) — sector hippocampus. Three
        // flags, three questions; see the doc of each static in `statics.rs`.
        //
        // `--hippocampus-sector` is also what turns the MUTATION of `Genome::hip` on.
        // It has to: that block is the last consumer of `rng` in `evolve()`, so a
        // run that does not ask for the hippocampus must not draw from it at all,
        // or every other field of every being after the first would stop matching
        // a run of the previous binary (see `HIPPOCAMPUS_MUTATE_ON`).
        // The third flag below is the control arm, and it wins if it comes AFTER
        // the first one on the command line — the same precedence rule as
        // `--fixed-sensors` over `--evolving-sensors`.
        //
        // check-language: off -- the three flag NAMES below are Portuguese, like
        // every other CLI flag this binary already accepts (`--no-slow`,
        // `--no-neuron-memory`). The PRD names them; renaming them here would
        // break the battery scripts of C4. Only the literals are exempted.
        "--hippocampus-sector" => {
            HIPPOCAMPUS_ON.store(true, Ordering::Relaxed);
            universe::gpu::evolution::HIPPOCAMPUS_MUTATE_ON.store(true, Ordering::Relaxed);
        }
        "--hippocampus-erase" => {
            HIPPOCAMPUS_ERASE.store(true, Ordering::Relaxed);
        }
        "--no-hippocampus" => {
            HIPPOCAMPUS_DISABLED.store(true, Ordering::Relaxed);
            universe::gpu::evolution::HIPPOCAMPUS_MUTATE_ON.store(false, Ordering::Relaxed);
        }
        // check-language: on
        // Cobra o recuo na fitness `centro` (ver a acumulação de `center_prog`).
        "--symmetric-center" => {
            c.centro_simetrico = true;
        }
        // Força da fadiga de SAÍDA. 0,85 (padrão) faz comando sustentado sair a
        // 15% da intenção em ~1 s; 0,0 desliga. Ver `BrainParams::out_beta`.
        "--out-beta" => {
            i += 1;
            if i < args.len() {
                c.out_beta = args[i].parse().unwrap_or(c.out_beta);
            }
        }
        // P1.5: ganho de saída (era a constante 2.0 hardcoded na ETAPA 2).
        // Ver `BrainParams::out_gain` e o comentário de `ganho_saida` acima.
        "--output-gain" => {
            i += 1;
            if i < args.len() {
                c.ganho_saida = args[i].parse().unwrap_or(c.ganho_saida);
            }
        }
        // P1.5/P1.8: normaliza l2_raw pelo desvio-padrão dos 48 valores do ser
        // antes do ganho/tanh. LIGADA por padrão desde P1.8 — esta flag vira
        // no-op explícito (mantida para não quebrar scripts existentes).
        "--norm-l2-by-deviation" => {
            c.norm_l2_por_desvio = true;
        }
        // Braço de controle: desliga a normalização e volta ao comportamento
        // histórico pré-P1.8 (l2_std fixo em 1.0, divisão é no-op no shader).
        "--no-norm-l2-by-deviation" => {
            c.norm_l2_por_desvio = false;
        }
        // Piloto fantasma: ganho do controlador geométrico. 0 = cérebro no comando.
        "--pilot" => {
            i += 1;
            if i < args.len() {
                c.piloto = args[i].parse().unwrap_or(0.0);
            }
        }
        "--pilot-thr" => {
            i += 1;
            if i < args.len() {
                c.piloto_thr = args[i].parse().unwrap_or(0.45);
            }
        }
        "--steer-fixed" => {
            i += 1;
            if i < args.len() {
                c.steer_fixo = args[i].parse().unwrap_or(0.0);
            }
        }
        "--steer-scale" => {
            i += 1;
            if i < args.len() {
                c.steer_escala = args[i].parse().unwrap_or(0.0);
            }
        }
        "--pilot-sensor" => {
            i += 1;
            if i < args.len() {
                c.piloto_sensor = args[i].parse().unwrap_or(0.0);
            }
        }
        "--thr-fixed" => {
            i += 1;
            if i < args.len() {
                c.thr_fixo = args[i].parse().unwrap_or(0.0);
            }
        }
        "--seed" => {
            i += 1;
            if i < args.len() {
                c.pop_seed = args[i].parse().unwrap_or(0);
            }
        }
        "--wall-cost" => {
            i += 1;
            if i < args.len() {
                c.wall_cost = args[i].parse().unwrap_or(0.0);
            }
        }
        "--impact-cost" => {
            i += 1;
            if i < args.len() {
                c.impact_cost = args[i].parse().unwrap_or(0.0);
            }
        }
        "--cost-gate-progress" => {
            i += 1;
            if i < args.len() {
                c.cost_gate_progress = args[i].parse::<f64>().ok().filter(|m| *m > 0.0);
            }
        }
        "--brain-skip" => {
            i += 1;
            if i < args.len() {
                c.brain_skip = args[i].parse().unwrap_or(1).max(1);
            }
        }
        "--kernel-profile" => {
            i += 1;
            if i < args.len() {
                // 0 = off (default). Prints per-kernel GPU milliseconds every N
                // ticks — see `statics::PERFIL_KERNEL` and `context.rs::tick()`.
                PERFIL_KERNEL.store(args[i].parse().unwrap_or(0), Ordering::Relaxed);
            }
        }
        "--wall-life" => {
            i += 1;
            if i < args.len() {
                c.wall_life = args[i].parse().unwrap_or(0);
            }
        }
        // FÍSICA 1: vida/tick queimada por girar acima de 90% do RPM (0=off).
        // E-REG1: λ do custo de fiação por distância (0=off). Ver statics.rs.
        "--wiring-tail" => {
            i += 1;
            if i < args.len() {
                FIACAO_CAUDA.store(args[i].parse().unwrap_or(0), Ordering::Relaxed);
            }
        }
        "--wiring-cost" => {
            i += 1;
            if i < args.len() {
                CUSTO_FIACAO.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--rpm-cost" => {
            i += 1;
            if i < args.len() {
                CUSTO_RPM.store(args[i].parse().unwrap_or(0.0), Ordering::Relaxed);
            }
        }
        "--stag-life-drain" => {
            i += 1;
            if i < args.len() {
                c.stag_life = args[i].parse().unwrap_or(0);
            }
        }
        "--same-start" => {
            c.same_start = true;
        }
        "--fixed-spawn-slots" => {
            c.fixed_spawn_slots = true;
        }
        "--ghost-bench" => {
            i += 1;
            let k = args
                .get(i)
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|k| *k > 0)
                .unwrap_or_else(|| {
                    eprintln!("--ghost-bench requires a positive count of shared starts");
                    crate::batch::exit(2);
                });
            c.ghost_bench = Some(ghost_bench::GhostBenchConfig {
                starts_per_generation: k,
                ..Default::default()
            });
        }
        "--ghost-start-pool" => {
            i += 1;
            c.ghost_start_pool = args
                .get(i)
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|p| *p > 0)
                .unwrap_or_else(|| {
                    eprintln!("--ghost-start-pool requires a positive count");
                    crate::batch::exit(2);
                });
        }
        "--ghost-start" => {
            i += 1;
            c.ghost_starts.push(
                ghost_bench::parse_start(args.get(i).map_or("", String::as_str))
                    .unwrap_or_else(|e| {
                        eprintln!("--ghost-start: {e}");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--ghost-home" => {
            i += 1;
            c.ghost_home = Some(
                ghost_bench::parse_home(args.get(i).map_or("", String::as_str))
                    .unwrap_or_else(|e| {
                        eprintln!("--ghost-home: {e}");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--ghost-station-rotation" => {
            i += 1;
            c.ghost_station_rotation = args
                .get(i)
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| {
                    eprintln!("--ghost-station-rotation requires a nonnegative integer");
                    crate::batch::exit(2);
                });
        }
        "--frozen-life" => {
            c.frozen_life = true;
        }
        "--mod-inputs" => {
            i += 1;
            c.mod_inputs = args.get(i).cloned();
        }
        "--mod-layers" => {
            i += 1;
            c.mod_layers = args.get(i).cloned();
        }
        _ => return None,
    }
    Some(i)
}

/// Flags "--mod-mutate" .. "--random-start" (30 arms, in the order of the original argument loop). Returns the
/// index of the last argument this flag consumed, or `None` when `arg` is not one of them.
pub(super) fn group_4(c: &mut Cli, args: &Vec<String>, mut i: usize, arg: &str) -> Option<usize> {
    match arg {
        "--mod-mutate" => {
            i += 1;
            c.mod_only_new = match args.get(i).map(String::as_str) {
                Some("all") => false,
                Some("new") => true,
                _ => {
                    eprintln!("--mod-mutate requires all or new");
                    crate::batch::exit(2);
                }
            };
        }
        "--mod-p" => {
            i += 1;
            c.mod_p = args
                .get(i)
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| (0.0..=1.0).contains(v))
                .unwrap_or_else(|| {
                    eprintln!("--mod-p requires a probability in [0,1]");
                    crate::batch::exit(2);
                });
        }
        "--mod-sigma" => {
            i += 1;
            c.mod_sigma = args
                .get(i)
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| {
                    eprintln!("--mod-sigma requires a nonnegative number");
                    crate::batch::exit(2);
                });
        }
        "--mod-intent-dump" => {
            c.mod_intent_dump = true;
        }
        "--liquid-bypass-rows" => {
            i += 1;
            c.liquid_bypass_rows = Some(
                ghost_bench::parse_rows(args.get(i).map_or("", String::as_str))
                    .unwrap_or_else(|e| {
                        eprintln!("--liquid-bypass-rows: {e}");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--parked-rows" => {
            i += 1;
            c.parked_rows = Some(
                ghost_bench::parse_rows(args.get(i).map_or("", String::as_str))
                    .unwrap_or_else(|e| {
                        eprintln!("--parked-rows: {e}");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--bench-stage" => {
            i += 1;
            c.bench_args.stage = Some(bench_value(&args, i, "--bench-stage"));
        }
        "--bench-population" => {
            i += 1;
            c.bench_args.population = Some(bench_value(&args, i, "--bench-population"));
        }
        "--bench-exam" => {
            i += 1;
            c.bench_args.exam = Some(bench_value(&args, i, "--bench-exam"));
        }
        "--bench-exam-sha256" => {
            i += 1;
            c.bench_args.exam_sha256 = Some(bench_value(&args, i, "--bench-exam-sha256"));
        }
        "--bench-exam-write" => {
            i += 1;
            c.bench_args.exam_write = Some(bench_value(&args, i, "--bench-exam-write"));
        }
        "--bench-eval" => {
            i += 1;
            c.bench_args.eval_split = Some(bench_value(&args, i, "--bench-eval"));
        }
        "--bench-checkpoint" => {
            c.bench_checkpoint = true;
        }
        "--bench-resume" => {
            i += 1;
            c.bench_resume = Some(bench_value(&args, i, "--bench-resume"));
        }
        "--replay-gens" => {
            i += 1;
            let spec = bench_value(&args, i, "--replay-gens");
            c.replay_gens = Some(if spec == "none" {
                Vec::new()
            } else {
                spec.split(',')
                    .map(|g| g.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap_or_else(|_| {
                        eprintln!("--replay-gens takes comma-separated generations or `none`");
                        crate::batch::exit(2);
                    })
            });
        }
        "--school" => {
            i += 1;
            c.school_lesson = Some(
                args.get(i)
                    .and_then(|a| universe::gpu::school::Lesson::parse(a))
                    .unwrap_or_else(|| {
                        eprintln!("--school requires move, stop, turn_near, turn_far, approach_passenger, pickup, navigate_with_passenger or delivery");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--school-mode" => {
            i += 1;
            c.school_bench = match args.get(i).map(String::as_str) {
                Some("bench") => true,
                // life: the judge observes the lesson while passengers and taxi-taxi
                // contacts stay on; fitness remains the taxi fitness.
                Some("life") => false,
                _ => {
                    eprintln!("--school-mode requires bench or life");
                    crate::batch::exit(2);
                }
            };
        }
        "--school-curriculum" => {
            i += 1;
            c.school_curriculum = match args.get(i).map(String::as_str) {
                Some("adaptive") => Some("adaptive"),
                Some("uniform") => Some("uniform"),
                _ => {
                    eprintln!("--school-curriculum requires adaptive or uniform");
                    crate::batch::exit(2);
                }
            };
        }
        "--school-lessons" => {
            i += 1;
            c.school_lessons = args
                .get(i)
                .map(|list| {
                    list.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
                .iter()
                .map(|name| {
                    universe::gpu::school::Lesson::parse(name).unwrap_or_else(|| {
                        eprintln!("--school-lessons: unknown lesson {name}");
                        crate::batch::exit(2);
                    })
                })
                .collect();
            if c.school_lessons.is_empty() {
                eprintln!("--school-lessons requires a comma-separated list of lessons");
                crate::batch::exit(2);
            }
        }
        "--school-advance-p" => {
            i += 1;
            c.school_advance_p = args
                .get(i)
                .and_then(|a| a.parse().ok())
                .filter(|p: &f64| (0.0..=1.0).contains(p))
                .unwrap_or_else(|| {
                    eprintln!("--school-advance-p requires a probability in 0..=1");
                    crate::batch::exit(2);
                });
        }
        "--school-advance-gens" => {
            i += 1;
            c.school_advance_gens = args
                .get(i)
                .and_then(|a| a.parse().ok())
                .filter(|g| *g > 0)
                .unwrap_or_else(|| {
                    eprintln!("--school-advance-gens requires a positive generation count");
                    crate::batch::exit(2);
                });
        }
        "--school-start-fold" => {
            i += 1;
            c.school_start_fold = args
                .get(i)
                .and_then(|a| universe::organism_school::LessonFold::parse(a))
                .unwrap_or_else(|| {
                    eprintln!(
                        "--school-start-fold requires all, train, validation or test"
                    );
                    crate::batch::exit(2);
                });
        }
        "--feedback-mode" => {
            i += 1;
            c.feedback_mode = match args.get(i).map(String::as_str) {
                Some("legacy") => 0,
                Some("symmetric") => 1,
                Some("progress") => 2,
                _ => {
                    eprintln!("--feedback-mode requires legacy, symmetric or progress");
                    crate::batch::exit(2);
                }
            };
        }
        "--plasticity-freeze-after" => {
            i += 1;
            c.plasticity_freeze_after =
                Some(args.get(i).and_then(|a| a.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--plasticity-freeze-after requires a tick index");
                    crate::batch::exit(2);
                }));
        }
        "--school-horizon" => {
            i += 1;
            c.school_horizon = Some(
                args.get(i)
                    .and_then(|a| a.parse().ok())
                    .filter(|h| *h > 0)
                    .unwrap_or_else(|| {
                        eprintln!("--school-horizon requires a positive tick count");
                        crate::batch::exit(2);
                    }),
            );
        }
        "--school-eval-starts" => {
            i += 1;
            c.school_eval_starts = args
                .get(i)
                .and_then(|a| a.parse().ok())
                .filter(|starts| *starts > 0)
                .unwrap_or_else(|| {
                    eprintln!("--school-eval-starts requires a positive count");
                    crate::batch::exit(2);
                });
        }
        "--navigation-observation" => {
            i += 1;
            c.navigation_observation = match args.get(i).map(String::as_str) {
                Some("v2") => 2,
                Some("v3") => 3,
                Some("v4") => 4,
                Some("v5") => 5,
                Some("v6") => 6,
                _ => {
                    eprintln!("--navigation-observation requires v2, v3, v4, v5 or v6");
                    crate::batch::exit(2);
                }
            };
            NAVIGATION_OBSERVATION.store(c.navigation_observation, Ordering::Relaxed);
        }
        "--social-sensors" => {
            SOCIAL_SENSORS_ON.store(true, Ordering::Relaxed);
        }
        "--start-formation" => {
            c.start_formation = true;
            c.same_start = true;
        }
        // D2 (ESCADA_DIFICULDADE.md): largada num waypoint ALEATÓRIO por geração
        // (o MESMO para todos os seres da gen — comparável; derivado da seed da
        // gen). Mata a decoração de traçado sem reintroduzir o ruído de largada.
        "--random-start" => {
            c.largada_aleatoria = true;
            c.same_start = true;
        }
        _ => return None,
    }
    Some(i)
}

