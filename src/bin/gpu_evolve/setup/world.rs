//! The first world of the run: track-set warnings, the pass gate (every training/held-out
//! track must be drivable before any GPU work), the research-contract refusals, the first
//! world / city / stations / service course, and the perceptual horizon. Moved verbatim from
//! `run()` (modsplit step 3).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `track_gate` hands to the rest of the run.
pub(crate) struct TrackGate {
    pub(crate) research_head_only: bool,
}

/// Held-out-in-training warning, the track pass gate and the research-contract refusals.
pub(crate) fn track_gate(cli: &mut Cli, su_fly: &mut FlyPlan) -> TrackGate {
    let Cli { ativacao_on, brain_control_direct, driving_diagnostics_on, ecology_on, escada_on, evo_n_elite, evolve_learning, ref mut evolving_body, lifetime_flags, mascara_regioes, motor_head_mode, ref mundos, n_seres, navigation_observation, ref observar_path, organism_taxi, piloto, ref piloto_forja_path, ref piloto_formula_path, piloto_sensor, piloto_thr, pista_held_out, ref pistas, ref research_body, research_city_family, research_city_seed, ref research_distance_stages, research_linear, research_mutation, research_retention, research_service_course, ref mut research_start_distance, ref resume_state, retomar, school_bench, school_cross_city, school_curriculum, school_eval_starts, school_lesson, school_service_legacy, school_shared_start, school_start_fold, steer_escala, steer_fixo, taxi_reference_witness, thr_fixo, track_width, trocar_ao_completar, .. } = *cli;
    let FlyPlan { ref ablation_plan, .. } = *su_fly;

    // ── Rotação de pistas (P1, docs/PLANO_EVOLUCAO.md) ────────────────────────
    // Aviso não-fatal: se a pista reservada também estiver no conjunto de treino,
    // ela deixa de medir generalização — o campeão veria a "reservada" durante o
    // treino normal, então nunca é surpreendido por ela no bloco [generalizacao].
    if let Some(ho) = pista_held_out {
        if pistas.contains(&ho) {
            eprintln!(
                "[AVISO] --pista-held-out {} também está em --pistas — ela não é mais \
                 reservada, a medição de generalização fica inválida.",
                ho
            );
        }
    }

    // ── Gate de passabilidade (P1.8) ────────────────────────────────────────────
    // Achado "pista_check nunca é chamado por gpu_evolve — não existe gate contra
    // pista com defeito": sementes procedurais podiam ter eixo cortando parede ou
    // estrangulamento e nada impedia uma bateria inteira de treinar contra um mapa
    // impossível (quatro controladores independentes já pararam no mesmo ponto por
    // isso). Valida TODAS as seeds de `--pistas`/`--pista-held-out` ANTES de subir
    // GPU/gastar uma geração sequer — mesma checagem de `pista_check.rs`
    // (`VoxelWorld::validar_pista`), sem precisar rodar o binário à parte.
    if !pistas.is_empty() || pista_held_out.is_some() {
        let mut seeds_a_checar: Vec<u64> = pistas.clone();
        if let Some(ho) = pista_held_out {
            if !seeds_a_checar.contains(&ho) {
                seeds_a_checar.push(ho);
            }
        }
        let mut alguma_falhou = false;
        for &s in &seeds_a_checar {
            // A challenge-band seed that does not decode, or that the generator rejects,
            // stops here with its reason, before any world is built (review item A3).
            if let Err(e) = universe::world::check_track_seed(s) {
                eprintln!("[challenge] seed {s} rejected: {e}");
                crate::batch::exit(1);
            }
            // Challenge seeds carry the width their clearance was validated for.
            if let Some(width_m) = universe::challenge_track::band_width_m(s) {
                if (track_width - width_m as f32).abs() > 1e-3 {
                    alguma_falhou = true;
                    eprintln!(
                        "[pista_check] seed {s}: challenge track validated for width {} m, \
                         run it with --width {} (holes and clearance depend on it)",
                        width_m, width_m
                    );
                    continue;
                }
            }
            let w = {
                let _q = universe::world::silence_map_diag();
                VoxelWorld::new(s, track_width)
            };
            let ate = w.lap_distance.max(1.0);
            let defeitos = w.validar_pista(track_width, ate);
            if !defeitos.is_empty() {
                alguma_falhou = true;
                eprintln!(
                    "[pista_check] seed {s}: {} defeito(s) em {ate:.0}m de eixo — {}{}",
                    defeitos.len(),
                    defeitos
                        .iter()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" | "),
                    if defeitos.len() > 3 { " | ..." } else { "" }
                );
            } else {
                println!("[pista_check] seed {s}: OK ({ate:.0}m de eixo examinados, sem defeito)");
            }
        }
        if alguma_falhou {
            eprintln!(
                "\nERRO: uma ou mais pistas de --pistas/--pista-held-out têm defeito \
                 geométrico (eixo fora do asfalto ou estrangulamento) — nenhum controlador \
                 venceria essa pista (achado P1.8). Rode `pista_check --seed <N> --width {track_width}` \
                 para o detalhe completo e ajuste --pistas/--width antes de treinar."
            );
            crate::batch::exit(1);
        }
    }

    if !research_distance_stages.is_empty() {
        if research_start_distance.is_some()
            || school_shared_start.is_some()
            || retomar
            || resume_state.is_some()
        {
            eprintln!(
                "distance curriculum requires a fresh run, distinct starts and no fixed-distance override"
            );
            crate::batch::exit(2);
        }
        *research_start_distance = research_distance_stages[0];
    }
    if research_service_course.is_some()
        && (!organism_taxi
            || !school_bench
            || school_service_legacy
            || school_lesson != Some(universe::gpu::school::Lesson::Delivery)
            || school_curriculum.is_some()
            || research_start_distance.is_some()
            || !research_distance_stages.is_empty()
            || school_shared_start.is_some()
            || school_start_fold != universe::organism_school::LessonFold::All
            || ecology_on
            || resume_state.is_some()
            || research_city_family.is_some()
            || !pistas.is_empty()
            || !mundos.is_empty()
            || trocar_ao_completar != 0
            || pista_held_out.is_some())
    {
        eprintln!(
            "short full-service course requires taxi delivery service-v2 bench, all course starts, fixed city, no prepared dropoff/lesson curriculum/ecology/runtime resume"
        );
        crate::batch::exit(2);
    }
    if school_cross_city
        && (research_service_course.is_some()
            || research_start_distance.is_some()
            || !organism_taxi
            || !school_bench
            || school_service_legacy
            || school_lesson != Some(universe::gpu::school::Lesson::Delivery)
            || school_curriculum.is_some()
            || !matches!(navigation_observation, 4 | 5)
            || school_shared_start.is_some()
            || school_start_fold != universe::organism_school::LessonFold::All
            || ecology_on
            || resume_state.is_some()
            || school_eval_starts != 4
            || research_city_family.is_some()
            || !pistas.is_empty()
            || !mundos.is_empty()
            || trocar_ao_completar != 0
            || pista_held_out.is_some())
    {
        eprintln!(
            "cross-city course requires exactly four service-v2 bench delivery starts, navigation v4/v5, fixed city, no short/prepared/curriculum/resume flags"
        );
        crate::batch::exit(2);
    }
    let research_head_only =
        research_mutation.scope() == universe::gpu::evolution::MutationScope::ServiceHeadOnly;
    if research_head_only
        && (!organism_taxi
            || research_linear
            || ecology_on
            || *evolving_body
            || research_body.as_deref() != Some("fixed")
            || lifetime_flags != 0
            || evolve_learning)
    {
        eprintln!(
            "head-only mutation requires native episodic taxi with fixed body and no lifetime learning; it freezes every other genome block"
        );
        crate::batch::exit(2);
    }
    if research_city_family.is_some() != research_city_seed.is_some()
        || research_city_family.is_some()
            && (!organism_taxi
                || pista_held_out.is_some()
                || !pistas.is_empty()
                || !mundos.is_empty()
                || trocar_ao_completar != 0)
    {
        eprintln!(
            "city variants require taxi, both --city-family and --city-seed, and external frozen-policy evaluation instead of legacy track-held-out"
        );
        crate::batch::exit(2);
    }
    if research_body.is_some() {
        if !organism_taxi || ecology_on || resume_state.is_some() {
            eprintln!("body comparison requires episodic taxi, no ecology or runtime resume");
            crate::batch::exit(2);
        }
        *evolving_body = research_body.as_deref() != Some("fixed");
    }
    if research_start_distance.is_some()
        && (!organism_taxi
            || !school_bench
            || school_service_legacy
            || school_curriculum.is_some()
            || !matches!(
                school_lesson,
                Some(
                    universe::gpu::school::Lesson::Pickup | universe::gpu::school::Lesson::Delivery
                )
            ))
    {
        eprintln!("prepared starts require a fixed pickup/delivery service-v2 bench");
        crate::batch::exit(2);
    }
    if research_retention > 0
        && (escada_on
            || school_eval_starts < 2
            || research_head_only
            || research_body.as_deref() == Some("random")
            || !organism_taxi
            || school_lesson.is_none() && school_curriculum.is_none()
            || !school_bench
            || retomar
            || resume_state.is_some()
            || research_retention + evo_n_elite >= n_seres / school_eval_starts)
    {
        eprintln!(
            "skill retention requires K>=2 common starts, no head-only/random-body, fresh school bench and free offspring slots"
        );
        crate::batch::exit(2);
    }
    if research_linear
        && (mascara_regioes
            || motor_head_mode != 0
            || !SLOW_ABLATED.load(Ordering::Relaxed)
            || !organism_taxi
            || brain_control_direct
            || fly_brain()
            || fly_spiking()
            || lifetime_flags != 0
            || hippocampus_on()
            || observar_path.is_some()
            || driving_diagnostics_on
            || ablation_plan.is_some()
            || ativacao_on
            || taxi_reference_witness
            || piloto != 0.0
            || piloto_thr != 0.0
            || piloto_sensor != 0.0
            || piloto_formula_path.is_some()
            || piloto_forja_path.is_some()
            || steer_fixo != 0.0
            || steer_escala != 0.0
            || thr_fixo != 0.0)
    {
        eprintln!(
            "linear controller requires --no-region-mask, --no-slow and native taxi buffers, no lifetime/hip/fly/ablation or native neural trace; use replay and school metrics"
        );
        crate::batch::exit(2);
    }
    TrackGate { research_head_only }
}

/// What `first_world` hands to the rest of the run.
pub(crate) struct FirstWorld {
    pub(crate) idx_curriculo: usize,
    pub(crate) lap_dist: f64,
    pub(crate) organism_city: Option<universe::organism_city::CityPlan>,
    pub(crate) organism_stations: Vec<[f32; 8]>,
    pub(crate) service_course: Option<service_course::ServiceCourse>,
    pub(crate) world: VoxelWorld,
    pub(crate) world_key_atual: u64,
    pub(crate) world_seed_atual: u64,
}

/// Seed of the first generation's track, the first world (or taxi city + stations, ghost-bench
/// layout, service course), lap length, and the perceptual horizon (`--retina-range`), set
/// before `GpuCtx::new` bakes it into the retina uniform.
pub(crate) fn first_world(cli: &mut Cli, su_bench: &mut BenchPlan) -> FirstWorld {
    let Cli { ref bench_args, gen_offset, ref ghost_bench, held_out_cada, ref mundos, n_seres, organism_taxi, pista_held_out, ref pistas, research_city_family, research_city_seed, research_service_course, retina_centered_grid, retina_range_m, road_view_range_m, school_cross_city, track_width, .. } = *cli;
    let BenchPlan { ref bench, .. } = *su_bench;
    // ── Mundo ─────────────────────────────────────────────────────────────────
    // Seed = a pista de TREINO da primeira geração que este processo vai rodar
    // (`gen_offset` != 0 ao retomar). Sem `--pistas` (lista vazia), `pista_da_gen`
    // devolve 9001 para qualquer geração — mesmo hardcode literal de antes desta
    // mudança, então o A/B em andamento não é afetado.
    let t0 = Instant::now();
    // Índice do currículo: anda por MÉRITO (volta completada), não por geração.
    let idx_curriculo: usize = gen_offset;
    let (mut world, world_seed_atual, world_key_atual) = if organism_taxi {
        let _quiet = universe::world::silence_map_diag();
        resolve_world(&pistas, &mundos, gen_offset, track_width)
    } else {
        resolve_world(&pistas, &mundos, gen_offset, track_width)
    };
    let organism_city = organism_taxi.then(|| match research_city_family {
        Some(family) => universe::organism_city::build_city_variant(
            &mut world,
            research_city_seed.unwrap(),
            family,
        )
        .expect("city variant contract"),
        None => universe::organism_city::build_city(&mut world),
    });
    let mut organism_stations = if organism_taxi {
        let stations = organism_city.as_ref().unwrap().stations.clone();
        universe::organism_scenario::validate_city(&world, &stations).expect("invalid taxi city");
        if research_city_family.is_some() {
            universe::organism_city::validate_city_postconditions(
                &world,
                organism_city.as_ref().unwrap(),
                n_seres,
            )
            .expect("city geometry postconditions");
        }
        stations
    } else {
        Vec::new()
    };
    if let Some(cfg) = ghost_bench.as_ref() {
        organism_stations = ghost_layout(&world, &organism_stations, cfg);
        if let Some(path) = bench_args.exam_write.as_deref() {
            match bench_run::write_exam(path, &world, &organism_stations, cfg) {
                Ok(sha) => {
                    println!("[bench] S200 written: {path}\n[bench] sha256 (the lock): {sha}");
                    crate::batch::exit(0);
                }
                Err(e) => {
                    eprintln!("--bench-exam-write: {e}");
                    crate::batch::exit(2);
                }
            }
        }
        if let Some(exam) = bench.as_ref().and_then(|b| b.exam()) {
            bench_run::check_exam_world(exam, &world, &organism_stations, cfg).unwrap_or_else(|e| {
                eprintln!("--bench-exam: {e}");
                crate::batch::exit(2);
            });
        }
    }
    let service_course = if school_cross_city {
        Some(
            cross_city_course::build(&world, &organism_stations).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                crate::batch::exit(2)
            }),
        )
    } else {
        research_service_course.map(|distance| {
            service_course::build(&world, distance).unwrap_or_else(|e| {
                eprintln!("ERROR: {e}");
                crate::batch::exit(2)
            })
        })
    };
    if let Some(course) = &service_course {
        organism_stations = course.stations.clone();
        universe::organism_scenario::validate_city(&world, &organism_stations)
            .expect("service course roads and stations");
    }
    let lap_dist = world.lap_distance as f64;
    if organism_taxi {
        println!(
            "city: {}×{} cells · {} road-axis waypoints · {} stations [{:.0}ms] · seed={}",
            world.size,
            world.size,
            world.waypoints_world.len(),
            organism_stations.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
            world_seed_atual
        );
    } else {
        println!(
            "mundo: {}×{} · {} wp · volta={:.0}m  [{:.0}ms] · pista inicial seed={}",
            world.size,
            world.size,
            world.waypoints_world.len(),
            lap_dist,
            t0.elapsed().as_secs_f64() * 1000.0,
            world_seed_atual
        );
    }
    // ── Perceptual horizon (`--retina-range`) ─────────────────────────────────
    // Set BEFORE `GpuCtx::new`, which bakes `visao::pitch` into the retina uniform.
    // `visao::definir` is a `OnceLock::set`, so this is the one and only call in the
    // process; with the flag absent the value is `ALCANCE_PADRAO` and every consumer
    // takes its identity branch (`pitch_at` returns the const table, `range_scale_of`
    // returns exactly 1.0). Printed unconditionally, next to MAP DIAG: a run whose
    // horizon you cannot read off the log is an unlabelled experiment. The four sensor
    // numbers on the line are the BIRTH values (`SENSOR_DEFAULTS`) after scaling; under
    // `--evolving-sensors` each being carries its own, scaled by the same factor.
    if retina_centered_grid && road_view_range_m.is_some() {
        eprintln!(
            "--retina-centered-grid and --retina-road-view are separate geometry profiles; select one"
        );
        crate::batch::exit(2);
    }
    if retina_centered_grid {
        universe::visao::set_centered_legacy_grid();
        println!(
            "   [retina-centered-grid] legacy-centered-grid-v1; inherited pitch/range encoding retained"
        );
    }
    if let Some(range) = road_view_range_m {
        universe::visao::set_road_view(range).expect("validated road-view range");
        println!(
            "   [retina-road-view] physical-v1; log ground sampling 4..{range} m; independent probes unchanged"
        );
    }
    universe::visao::definir(universe::visao::Params {
        alcance_m: retina_range_m,
        fov_deg: universe::config::iara::vision::FOV_DEG,
    });
    {
        let s = universe::visao::range_scale();
        let d = universe::gpu::evolution::SENSOR_DEFAULTS;
        let ground_horizon =
            universe::visao::ROAD_VIEW_REFERENCE_EYE_HEIGHT_M / -universe::visao::pitch(0).tan();
        use universe::gpu::evolution::sensor_idx as sx;
        println!(
            "   [retina] nominal ground horizon = {:.1} m (probe scale x{:.3}) · ideal braking bound {:.1} m/s · wall {:.1} m · \
             lateral {:.1} m · curvature {:.0}/{:.0}/{:.0} m",
            ground_horizon,
            s,
            universe::visao::velocidade_cega(ground_horizon, 11.4),
            d[sx::WALL_RANGE_M] * s,
            d[sx::LAT_RANGE_M] * s,
            d[sx::CURV_NEAR_M] * s,
            d[sx::CURV_MID_M] * s,
            d[sx::CURV_FAR_M] * s,
        );
    }
    if !pistas.is_empty() {
        println!(
            "  [pistas] rotação LIGADA: {:?} (gen % {})",
            pistas,
            pistas.len()
        );
    }
    if let Some(ho) = pista_held_out {
        println!(
            "  [pistas] held-out seed={} a cada {} gerações (medição pura, NUNCA entra na seleção)",
            ho, held_out_cada
        );
    }
    println!();

    FirstWorld { idx_curriculo, lap_dist, organism_city, organism_stations, service_course, world, world_key_atual, world_seed_atual }
}

