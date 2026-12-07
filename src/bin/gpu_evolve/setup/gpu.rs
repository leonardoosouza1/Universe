//! The GPU context of the run: the HTTP panel, `GpuCtx::new` and its per-run configuration
//! (bench, fly map, pilots, noise/climate), the ladder/ghost state and recorders, the
//! hostile-world defaults and ceilings, and the brain flags. Moved verbatim from `run()`
//! (modsplit step 3).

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

/// What `context` hands to the rest of the run.
pub(crate) struct GpuSetup {
    pub(crate) ctx: GpuCtx,
    pub(crate) painel: Option<painel::PainelHandle>,
    pub(crate) t1: Instant,
}

/// The HTTP panel (launched before the GPU on purpose), `GpuCtx::new` and its per-run
/// configuration: ablation plan, bench, fly map upload, pilots, observation schema banner,
/// noise and climate.
pub(crate) fn context(cli: &mut Cli, su_fly: &mut FlyPlan, su_bench: &mut BenchPlan, su_world: &mut FirstWorld) -> GpuSetup {
    let Cli { brain_control_direct, brain_skip, canonical_slow_kinematics, clima_freq, clima_mu, continuous_probes, driving_diagnostics_on, erase_fast_memory, feedback_mode, fly_spiking_on, fly_tau_steps, frozen_life, ref ghost_bench, impact_cost, motor_head_mode, n_seres, ref out_dir, painel_on, painel_porta, ref piloto_forja_path, ref piloto_formula_path, portao_aleatorio, portao_semente, research_linear, reverse_controller_mode, ruido_drop, ruido_sigma, throttle_arbitration_mode, vento_x, vento_z, .. } = *cli;
    let FlyPlan { ref ablation_plan, ref fly_map, .. } = *su_fly;
    let BenchPlan { ref bench, ref parked_mask, .. } = *su_bench;
    let FirstWorld { ref world, .. } = *su_world;
    // ── Painel HTTP tempo-real (E5, `--panel`) ────────────────────────────────
    // Lançado ANTES do GPU subir de propósito: `GpuCtx::new` pode levar segundos, e o
    // traçado (`set_track`) já fica disponível em `/api/status` enquanto isso acontece.
    let painel: Option<painel::PainelHandle> = if painel_on {
        let p = painel::PainelHandle::launch(painel_porta);
        p.set_track(&world.waypoints_world);
        Some(p)
    } else {
        None
    };

    // Diagnostics writes these modes during construction, before the first tick.
    MOTOR_HEAD_MODE.store(motor_head_mode, Ordering::Relaxed);
    SLOW_CANONICAL_KINEMATICS.store(canonical_slow_kinematics, Ordering::Relaxed);
    CONTINUOUS_WALL_PROBES.store(continuous_probes, Ordering::Relaxed);
    THROTTLE_ARBITRATION_MODE.store(throttle_arbitration_mode, Ordering::Relaxed);
    REVERSE_CONTROLLER_V2.store(
        reverse_controller_mode == reverse_controller::ReverseMode::V2,
        Ordering::Relaxed,
    );

    // ── GPU ───────────────────────────────────────────────────────────────────
    let t1 = Instant::now();
    let mut ctx = match GpuCtx::new(&world, n_seres) {
        Some(c) => c,
        None => {
            eprintln!("ERRO: sem GPU utilizável. Abortando.");
            crate::batch::exit(1);
        }
    };
    if let Some(plan) = ablation_plan.as_ref() {
        ctx.brain.set_ablation(plan, n_seres);
    }
    ctx.erase_fast_memory = erase_fast_memory;
    ctx.feedback_mode = feedback_mode;
    ctx.ghost_bench = ghost_bench.is_some();
    ctx.frozen_life = frozen_life;
    ctx.bench_parked = parked_mask.clone().unwrap_or_default();
    if bench.is_some() {
        ctx.bench_measures = Some(universe::gpu::bench_measures::BenchMeasuresGpu::new(
            &ctx.device,
            ctx.capacity,
            universe::gpu::bench_measures::StreetMask::from_world(
                &world,
                universe::gpu::bench_measures::CELL_M,
            ),
        ));
        // Top view for the stage panel (M9): road voxels as horizontal runs.
        std::fs::create_dir_all(&out_dir).expect("create bench output directory");
        std::fs::write(
            format!("{out_dir}/bench_map.json"),
            serde_json::to_vec(&bench_checkpoint::road_map(&world)).unwrap(),
        )
        .expect("write bench map");
    }
    ctx.collect_contact_metrics =
        impact_cost > 0.0 || DANO_ESCALA.load(Ordering::Relaxed) > 0.0 || driving_diagnostics_on;
    ctx.brain_skip = brain_skip;
    ctx.brain_control_direct = brain_control_direct;
    // FLY MAP: the connectome goes resident on the SAME device as every other kernel —
    // `GpuCtx` owns the device, so the map shares it instead of opening a second one
    // (`src/gpu/CLAUDE.md`, "one device, all buffers resident").
    if let Some(map) = fly_map.as_ref() {
        // The two fly implementations own separate state layouts. Keep the selected
        // model only: allocating the legacy rate buffers alongside the spiking ring
        // needlessly duplicates the connectome's hot state on large maps.
        if fly_spiking_on {
            match universe::gpu::fly_map::FlySpikingGpu::new(
                std::sync::Arc::clone(&ctx.device),
                std::sync::Arc::clone(&ctx.queue),
                map,
                n_seres,
                universe::fly_map::spiking::SpikingParams::default(),
            ) {
                Some(gpu) => {
                    println!(
                        "  [fly-spiking] delayed LIF + integer synapse accumulator resident on the GPU · {}",
                        if fly_spiking() {
                            "DRIVING the beings (--fly-spiking)"
                        } else {
                            "stepping only"
                        }
                    );
                    ctx.fly_spiking = Some(gpu);
                }
                None => {
                    eprintln!(
                        "[ERROR] --fly-spiking: the map lacks a valid presynaptic CSR or does not fit on this device."
                    );
                    crate::batch::exit(1);
                }
            }
        } else {
            match universe::gpu::fly_map::FlyMapGpu::new(
                std::sync::Arc::clone(&ctx.device),
                std::sync::Arc::clone(&ctx.queue),
                map,
                n_seres,
                fly_tau_steps,
            ) {
                Some(gpu) => {
                    println!(
                        "  [fly-map] resident on the GPU · alpha = 1/{} · {}",
                        fly_tau_steps,
                        if fly_brain() {
                            "DRIVING the beings (--fly-brain)"
                        } else {
                            "stepping only — the fast brain still drives"
                        }
                    );
                    ctx.fly = Some(gpu);
                }
                None => {
                    eprintln!(
                        "[ERROR] --fly-map: the map does not fit on this device (see above)."
                    );
                    crate::batch::exit(1);
                }
            }
        }
    }
    if let Some(p) = piloto_forja_path {
        match piloto_forja::PilotoForja::carregar(p) {
            Some(pf) => {
                println!(
                    "  [piloto-forja] ser 0 dirigido pela base {} ({} features, {} mult/tick)",
                    pf.base(),
                    pf.n_features(),
                    pf.mult_por_tick()
                );
                ctx.piloto_forja = Some(pf);
            }
            None => eprintln!("[ERRO] não consegui carregar o piloto v2 de {p}"),
        }
    }
    let selected_brain =
        brain_backend::BrainBackend::from_options(ctx.fly.as_ref(), ctx.fly_spiking.as_ref());
    let schema = universe::brain_interface::OBSERVATION_SCHEMA_V1;
    println!(
        "  [brain-interface] model={} mode={} retina={} wave={} motor_channels=3",
        if research_linear {
            "linear-wave-v2"
        } else {
            selected_brain.name()
        },
        if brain_control_direct {
            "direct"
        } else {
            "legacy"
        },
        schema.retina_samples,
        schema.wave_channels
    );

    if let Some(p) = piloto_formula_path {
        match piloto_linear::PilotoLinear::carregar(p) {
            Some(pl) => {
                println!(
                    "  [piloto-formula] ser 0 dirigido pela fórmula ({} entradas)",
                    pl.n_entradas()
                );
                let mut pl = pl;
                pl.prob_aleatoria = portao_aleatorio;
                pl.semente = portao_semente;
                if portao_aleatorio > 0.0 {
                    println!(
                        "  [piloto] CONTROLE: portão ALEATÓRIO com p={portao_aleatorio:.3} (ignora o estado)"
                    );
                }
                ctx.piloto_formula = Some(pl);
            }
            None => {
                eprintln!("ERRO: --piloto-formula não carregou {p}");
                crate::batch::exit(1);
            }
        }
    }
    if ruido_sigma > 0.0 || ruido_drop > 0.0 {
        ctx.brain.set_noise(ruido_sigma, ruido_drop);
        println!("  [ruido] D3: sigma={ruido_sigma} dropout={ruido_drop}");
    }
    if clima_mu < 1.0 || vento_x != 0.0 || vento_z != 0.0 {
        ctx.phys_gpu
            .set_clima(clima_mu, vento_x, vento_z, clima_freq);
        println!("  [clima] D5: mu={clima_mu} freq={clima_freq} vento=({vento_x},{vento_z}) N");
    }
    // Estado da escada/fantasma (vivem no laço de gerações).
    GpuSetup { ctx, painel, t1 }
}

/// What `ladder_and_recorders` hands to the rest of the run.
pub(crate) struct LadderAndRecorders {
    pub(crate) elite_fitness_anterior: Option<f64>,
    pub(crate) elite_fitness_anterior_pista: Option<u64>,
    pub(crate) elite_reprod: Vec<f64>,
    pub(crate) escada_ctl: Option<escada::Escada>,
    pub(crate) fantasma_atual: fantasma::Fantasma,
    pub(crate) hist_med_escada: Vec<f64>,
    pub(crate) ref_familias: Vec<f32>,
}

/// Ladder/ghost state, gearbox-curriculum families, the observe / record-wave / spiking-trace
/// writers, and the elite-reproduction history.
pub(crate) fn ladder_and_recorders(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup) -> LadderAndRecorders {
    let Cli { escada_on, fly_spiking_trace_being, fly_spiking_trace_every, ref fly_spiking_trace_path, fuel_on, fuel_tank, ref gravar_onda_path, life_earn, ref observar_path, organism_taxi, refuel_laps, setor_paga, stag_life, steer_alpha, wall_life, .. } = *cli;
    let FirstWorld { ref world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let escada_ctl = if escada_on {
        Some(escada::Escada::padrao())
    } else {
        None
    };
    let fantasma_atual: fantasma::Fantasma = fantasma::Fantasma::default();
    let hist_med_escada: Vec<f64> = Vec::new();
    /// D8 — per-family reference use `ref_F`, FROZEN at the first generation the flag
    /// is on and never recomputed.
    ///
    /// Frozen because a reference that follows the population is not a tax, it is a
    /// ranking: if `ref_F` is always the current median, half the population always
    /// pays above reference no matter how much everyone prunes, and the pressure can
    /// never be satisfied — the incentive to prune disappears exactly when the
    /// population starts responding to it. A frozen reference means "cheaper than the
    /// population WAS" is a real, reachable win.
    let ref_familias: Vec<f32> = Vec::new();
    if CAMBIO_CURRICULO.load(Ordering::Relaxed) {
        // O valor de --cambio-teto vira o MÁXIMO; o teto vivo começa em 2 (≡ travado).
        CAMBIO_TETO_MAX.store(CAMBIO_TETO.load(Ordering::Relaxed), Ordering::Relaxed);
        CAMBIO_TETO.store(2, Ordering::Relaxed);
        println!(
            "  [cambio] currículo de teto LIGADO: começa na marcha 2, sobe por mérito até {}",
            CAMBIO_TETO_MAX.load(Ordering::Relaxed)
        );
    }
    if let Some(path) = observar_path {
        match std::fs::File::create(path) {
            Ok(f) => {
                ctx.obs_writer = Some(std::io::BufWriter::new(f));
                println!("  [observar] gravando cadeia neural do ser 0 em {path} (394 f32/tick)");
            }
            Err(e) => {
                eprintln!("ERRO --observe {path}: {e}");
                crate::batch::exit(1);
            }
        }
    }
    if let Some(path) = gravar_onda_path {
        match std::fs::File::create(path) {
            Ok(f) => {
                ctx.wave_writer = Some(std::io::BufWriter::new(f));
                println!(
                    "  [gravar-onda] recording being 0's raw sensory wave to {path} \
                     ({} f32/row)",
                    universe::gpu::wave_record::ROW_F32
                );
            }
            Err(e) => {
                eprintln!("ERROR --record-wave {path}: {e}");
                crate::batch::exit(1);
            }
        }
    }
    if let Some(path) = fly_spiking_trace_path {
        match ctx.enable_spiking_trace(path, fly_spiking_trace_every, fly_spiking_trace_being) {
            Ok(()) => println!(
                "  [fly-spiking-trace] recording being {} every {} ticks to {} (compact GPU snapshot)",
                fly_spiking_trace_being, fly_spiking_trace_every, path
            ),
            Err(e) => {
                eprintln!("ERROR --fly-spiking-trace {path}: {e}");
                crate::batch::exit(1);
            }
        }
    }
    // Fitness do melhor da geração anterior — o mesmo genoma reaparece sem mutação no
    // slot 0 da geração seguinte, então a comparação é do genoma consigo mesmo.
    let elite_fitness_anterior: Option<f64> = None;
    // P1.8, achado "métrica de reprodução do elite não corrige quando a pista
    // muda entre as duas gerações comparadas" — guarda em QUAL pista a fitness
    // anterior foi medida; só compara/empurra pra `elite_reprod` quando a pista
    // desta geração é a MESMA.
    let elite_fitness_anterior_pista: Option<u64> = None;
    let elite_reprod: Vec<f64> = Vec::new();
    WALL_LIFE_DRAIN.store(wall_life, Ordering::Relaxed);
    STAG_LIFE_DRAIN.store(stag_life, Ordering::Relaxed);
    LIFE_EARN.store(life_earn, Ordering::Relaxed);
    STEER_ALPHA.store(steer_alpha.clamp(0.05, 1.0), Ordering::Relaxed);
    FUEL_ON.store(fuel_on, Ordering::Relaxed);
    REFUEL_LAPS.store(refuel_laps, Ordering::Relaxed);
    FUEL_TANK.store(fuel_tank.max(0.01), Ordering::Relaxed);
    // A pista INICIAL também precisa do tanque calculado — sem isto `--fuel-auto`
    // only applied after the first track change (see `automatic_fuel_tank`).
    {
        let k = FUEL_AUTO_K.load(Ordering::Relaxed);
        if k > 0.0 {
            let x = automatic_fuel_tank(world.lap_distance as f64, k, setor_paga);
            FUEL_TANK.store(x, Ordering::Relaxed);
            if !organism_taxi {
                println!(
                    "  [fuel-auto] pista inicial (volta {:.0} m) → tanque {x:.4} (k={k})",
                    world.lap_distance
                );
            }
        }
    }
    SETOR_PAGA.store(setor_paga, Ordering::Relaxed);
    LadderAndRecorders { elite_fitness_anterior, elite_fitness_anterior_pista, elite_reprod, escada_ctl, fantasma_atual, hist_med_escada, ref_familias }
}

/// HOSTILE WORLD (body phase): defaults, refusals and the arithmetic ceilings printed before
/// any run (fuel tank, damage, thermal, stations, predator, costs).
pub(crate) fn hostile_world(cli: &mut Cli) {
    let Cli { auditar_visao, n_seres, n_ticks, portal_curva, slow_steer_auth, .. } = *cli;
    // ── HOSTILE WORLD: defaults, refusals and the ceilings (BODY PHASE) ───────
    //
    // Runs AFTER `SETOR_PAGA` on purpose: D7 has to be able to take the sector
    // refill away, and it can only do that once the flag has been stored.
    //
    // Everything printed here is arithmetic done BEFORE any run (CLAUDE.md rule 4).
    // The point is not decoration: a hard 0% or a hard 100% is a metric hitting its
    // limit, and the only way to tell that apart from a result is to have written the
    // limit down first.
    {
        use universe::gpu::perception::BODY_CHANNELS_ON;

        // Defaults for the dose knobs. `AtomicF32::new()` is 0.0, and 0.0 means "off"
        // for the master switches (`--resource-scarce`, `--predator`, `--tire-thermal`,
        // `--sensor-cost`) but would mean "broken" for the shape knobs — a station
        // with radius 0 can never be reached, and that is a pressure that is silently
        // off, the exact failure the dose canary exists to catch.
        let default_f32 = |s: &AtomicF32, v: f32| {
            if s.load(Ordering::Relaxed) <= 0.0 {
                s.store(v, Ordering::Relaxed);
            }
        };
        default_f32(&STATION_CAPACITY, universe::resources::DEFAULT_CAPACITY);
        default_f32(
            &STATION_REGEN,
            universe::resources::DEFAULT_RECHARGE_PER_TICK,
        );
        default_f32(&STATION_RADIUS_M, universe::resources::DEFAULT_RADIUS_M);
        default_f32(
            &STATION_TRANSFER,
            universe::resources::DEFAULT_TRANSFER_PER_TICK,
        );
        default_f32(&PREDATOR_DRAIN, 4.0);
        default_f32(&PREDATOR_RADIUS_M, 12.0);
        default_f32(&PREDATOR_PERCEPT_M, 60.0);
        default_f32(&PREDATOR_SPAWN_BACK_M, 150.0);
        default_f32(&SENSOR_COST_CAP, 2.0);

        let n_stations = STATIONS_N.load(Ordering::Relaxed);
        let pred_frac = PREDATOR_SPEED_FRAC.load(Ordering::Relaxed);
        let thermal_gain = TIRE_THERMAL_GAIN.load(Ordering::Relaxed);
        let sensor_dose = SENSOR_COST.load(Ordering::Relaxed);
        let body_on = BODY_CHANNELS_ON.load(Ordering::Relaxed);

        if n_stations > 0 {
            // REFUSAL, not a warning. `--resource-scarce` without fuel consumption is
            // "decoration by construction" (D7 spec): the stations would hand out a
            // resource nothing spends, every dose would produce the same number, and
            // the run would look like a measurement of a pressure that never existed.
            if !FUEL_ON.load(Ordering::Relaxed) {
                eprintln!(
                    "[recurso] ERROR: --resource-scarce {n_stations} requires --fuel or \
                     --fuel-auto. With nothing consuming it, a station is decoration and every \
                     dose would produce the same number."
                );
                crate::batch::exit(2);
            }
            // D7 REPLACES the per-sector refill; it does not sit next to it. Leaving
            // both on keeps an infinite fuel source beside a scarce one — the being
            // would top up at every checkpoint and the stations would never be
            // contested, which is a pressure that is off wearing the costume of one
            // that is on (the `--fuel-auto` denominator bug, ESCADA_DIFICULDADE.md).
            // REGISTERED DECISION (mission rule 7): the flag loses to the degree.
            if SETOR_PAGA.load(Ordering::Relaxed) {
                println!(
                    "  [recurso] per-SECTOR refill disabled — the {n_stations} stations become \
                     the only fuel source (D7 replaces the refill, it does not add to it)."
                );
                SETOR_PAGA.store(false, Ordering::Relaxed);
            }
            // Same reason, for the lap refill: `REFUEL_LAPS` is read at every closed
            // lap. Pushed out of reach instead of adding a branch, so the existing
            // refill code path is untouched.
            REFUEL_LAPS.store(u32::MAX, Ordering::Relaxed);

            // Ceiling, computed here and printed: supply against full demand.
            let tank = FUEL_TANK.load(Ordering::Relaxed) as f64;
            let cap = STATION_CAPACITY.load(Ordering::Relaxed) as f64;
            let regen = STATION_REGEN.load(Ordering::Relaxed) as f64;
            // Cruise consumption at thr ~= 0.7: (0.002 + 0.7^2 * 0.004) / 64 per tick,
            // the same formula the tick charges (context.rs, fuel block).
            let per_tick = (0.002 + 0.7 * 0.7 * 0.004) / 64.0;
            let demand = per_tick * n_ticks as f64 * n_seres as f64;
            // Split, because the total hid the only term the dose controls. Measured
            // 2026-08-26 sweeping stations 16/8/4/2 at charge 0.15: distance moved 2726,
            // 2799, 2981, 2944 m — a 255 m spread against the ~1000 m the flag costs just
            // by being on. The reason is here: `n_seres * tank` is 48.00 u of a 59.40 u
            // demand, 81%, and `--resource-scarce M` cannot touch it. The stations
            // contribute 8.80 u at M=16 down to 1.10 u at M=2, so the whole dial can only
            // move supply between 81% and 96%. It is structurally unable to make the
            // resource scarce; the knob that can is `--fuel-tank`.
            let supply_tanques = n_seres as f64 * tank;
            let supply_postos = n_stations as f64 * (cap + regen * n_ticks as f64);
            let supply = supply_tanques + supply_postos;
            let frac_postos = supply_postos / demand.max(1e-9);
            println!(
                "  [recurso] CEILING before running: supply {supply:.2} u vs full demand \
                 {demand:.2} u = {:.0}% — sustains ~{:.0} of {n_seres} beings for the whole \
                 generation (stations {n_stations}, charge {cap:.2}, tank {tank:.4}).",
                100.0 * supply / demand.max(1e-9),
                supply / (per_tick * n_ticks as f64).max(1e-9),
            );
            println!(
                "  [recurso]   of which starting tanks {supply_tanques:.2} u ({:.0}% of demand, \
                 NOT touched by the dose) and stations {supply_postos:.2} u ({:.0}%) — the \
                 stations are the only part `--resource-scarce` moves.",
                100.0 * supply_tanques / demand.max(1e-9),
                100.0 * frac_postos,
            );
            if supply >= demand {
                println!(
                    "  [recurso] WARNING: supply covers 100% of demand — at this dose the \
                     resource is NOT scarce and the number will match the off arm."
                );
            }
            if frac_postos < 0.25 {
                println!(
                    "  [recurso] WARNING: the stations are only {:.0}% of demand, so changing \
                     their number cannot change much. Starting tanks already cover {:.0}%. \
                     Lower --fuel-tank (or raise --resource-load) before reading M as a dose.",
                    100.0 * frac_postos,
                    100.0 * supply_tanques / demand.max(1e-9),
                );
            }
        }

        if pred_frac > 0.0 {
            let v_pred = pred_frac * TYPICAL_SPEED_MS;
            let d_max = PREDATOR_DRAIN.load(Ordering::Relaxed);
            let cap_life = life_cap() as f32;
            // Fastest possible death: a STOPPED being in contact loses d_max + 1
            // life/tick (the drain plus the ordinary one-per-tick).
            let ticks_to_die = cap_life / (d_max + 1.0).max(1e-6);
            // Physical mortality ceiling: the predator drains one target at a time.
            let max_deaths = (n_ticks as f32 / ticks_to_die.max(1e-6)).floor();
            println!(
                "  [predador] CEILING before running: v_pred {v_pred:.2} m/s vs cruise \
                 {TYPICAL_SPEED_MS:.2} m/s (gap {:+.2} — a straight is an escape while the gap \
                 is >0); fastest possible death {ticks_to_die:.0} ticks from a full cap; \
                 physically possible mortality <= {max_deaths:.0}/{n_seres} = {:.0}%.",
                TYPICAL_SPEED_MS - v_pred,
                100.0 * max_deaths / n_seres as f32,
            );
            if pred_frac >= 1.0 {
                println!(
                    "  [predador] WARNING: dose >= 1.0 — the predator is faster than the \
                     measured cruise, escaping on a straight stops existing, and mortality \
                     becomes luck of the start rather than competence."
                );
            }
        }

        if thermal_gain > 0.0 {
            // Ceiling of the thermal metric: the equilibrium temperature of each
            // sustained regime, closed form, before any run.
            let p = thermal_base_params(thermal_gain);
            let band = universe::tire_thermal::reference_band();
            let dc = universe::tire_thermal::dc_gain(&band, &p);
            println!(
                "  [pneu] CEILING before running: grip floor {:.2}, DC trim {:.3} \
                 (measured DC gain {dc:.4} — 1.000 means the ON arm has the SAME mean grip as \
                 the off arm, so the A/B measures the dynamic and not a nerf).",
                p.floor, p.gain_trim,
            );
            for (nome, slip) in [
                ("parked", 0.00f32),
                ("cruise", 0.05),
                ("proper corner", 0.15),
                ("over-driven", 0.30),
                ("sustained slide", 0.60),
            ] {
                let u = universe::tire_thermal::equilibrium_temp(slip, TYPICAL_SPEED_MS, 1.0, &p);
                println!(
                    "  [pneu]   {nome:<14} slip {slip:.2} → T* {u:.3} ({:.0} C) → grip {:.3}",
                    universe::tire_thermal::celsius(u),
                    universe::tire_thermal::grip_factor(u, &p),
                );
            }
            if (dc - 1.0).abs() > 1e-3 {
                println!(
                    "  [pneu] WARNING: DC gain {dc:.4} != 1.000 — at this dose the ON arm has \
                     a different mean grip from the off arm and the A/B would measure the offset."
                );
            }
        }

        if sensor_dose > 0.0 {
            let k = SENSOR_COST_K.load(Ordering::Relaxed);
            let cap_u = SENSOR_COST_CAP.load(Ordering::Relaxed);
            // The differential of pruning ONE family of 16 channels, in life ticks over
            // a whole generation — the number that says whether selection can see it.
            let dif = sensor_dose * 16.0 / 192.0;
            println!(
                "  [sensor] CEILING before running: tax at reference use = {sensor_dose:.3} \
                 life/tick, maximum {:.3} (u cap {cap_u:.1}), top-K tail = {k}; pruning ONE \
                 family of 16 channels saves {dif:.4} life/tick = {:.0} ticks out of {n_ticks} — \
                 if that is smaller than the typical difference between individuals the pressure \
                 does not select (E-REG1b's negative).",
                sensor_dose * cap_u,
                dif * n_ticks as f32,
            );
        }

        // A pressure the being cannot feel is a pressure that cannot be learned. It is
        // still a legitimate arm (it separates "the world got harder" from "the brain
        // got more input"), so this warns instead of refusing — but it warns LOUDLY,
        // because reading a flat dose curve as "the mechanism is weak" when the signal
        // simply never reached the brain is how a session gets spent.
        if !body_on && (n_stations > 0 || pred_frac > 0.0 || thermal_gain > 0.0) {
            println!(
                "  [aviso] hostile-world pressure ON and --interoception OFF: the being does \
                 NOT feel station/predator/temperature (ch70, ch98, ch114-117, ch124 keep their \
                 old source). Valid arm, but the dose measures the world, not the brain."
            );
        }
        if body_on {
            println!(
                "  [interocepcao] BODY BLOCK on: {} CPU channels -> sensory wave (registry \
                 BODY_SLOTS). ch70/ch71 are a SOURCE MOVE — with the thermal model off they \
                 carry the same number as before.",
                universe::perception::channels::BODY_K
            );
        }
    }
    AUDITAR.store(auditar_visao, Ordering::Relaxed);
    PORTAL_CURVA.store(portal_curva, Ordering::Relaxed);
    SLOW_STEER_AUTH.store(slow_steer_auth, Ordering::Relaxed);
}

/// Life cap, brain flags copied into `ctx.brain`, driving diagnostics, the record-wave header,
/// activation metrics and the pilot / output-gain banners.
pub(crate) fn brain_flags(cli: &mut Cli, su_fly: &mut FlyPlan, su_ctx: &mut GpuSetup) {
    let Cli { ativacao_n, ativacao_on, brain_skip, driving_diagnostics_on, ganho_saida, life_cap_arg, life_earn, n_seres, n_ticks, norm_l2_por_desvio, organism_taxi, out_beta, ref out_dir, piloto, piloto_sensor, piloto_thr, research_linear, ruido_drop, ruido_sigma, sem_ativacao_heterogenea, sem_limiar_neuronal, sem_memoria_neuronal, sem_periodo_neuronal, silence_channels, steer_escala, steer_fixo, taxi_reference_witness, thr_fixo, vision_being, vision_every, .. } = *cli;
    let FlyPlan { ref ablation_plan, .. } = *su_fly;
    let GpuSetup { ref mut ctx, ref t1, .. } = *su_ctx;
    if life_cap_arg > 0 {
        LIFE_CAP_TICKS.store(life_cap_arg, Ordering::Relaxed);
    } else if life_earn <= 0.0 {
        // Fixed-life episodes initialize `life_left` with `n_ticks`. The body sensor
        // must use the same capacity; the old 1,920 denominator kept ch67 saturated
        // at 1.0 through most long episodes and hid the organism's real remaining life.
        LIFE_CAP_TICKS.store(n_ticks.max(1) as i64, Ordering::Relaxed);
    }
    ctx.brain.linear_wave = research_linear;
    ctx.brain.silence_channels = silence_channels;
    ctx.brain.out_beta = out_beta;
    ctx.brain.out_gain = ganho_saida;
    ctx.brain.norm_l2_by_std = norm_l2_por_desvio;
    // P1.7 — mesmo bit que congela a mutação em `evolve()` (armado acima, no parsing
    // das flags) TAMBÉM desliga a LEITURA do campo no shader — ver `mech_off_mask`
    // em `BrainGpu`/`brain.wgsl`. Redundante quando o genoma nunca mutou (o campo já
    // está neutro), mas necessário quando `--retomar` carrega um genoma que já tinha
    // mutado ANTES da flag ser passada: sem isto, `--sem-X` deixaria de ser o braço
    // de controle de verdade a partir do segundo `--resume`.
    ctx.brain.mem_off = sem_memoria_neuronal;
    ctx.brain.period_off = sem_periodo_neuronal;
    ctx.brain.threshold_off = sem_limiar_neuronal;
    ctx.brain.activation_off = sem_ativacao_heterogenea;
    if driving_diagnostics_on {
        std::fs::create_dir_all(&out_dir).expect("create diagnostic output directory");
        ctx.driving_diagnostics = Some(
            driving_diagnostics::DrivingDiagnostics::new(
                &ctx.device,
                &ctx.brain,
                std::path::Path::new(&out_dir),
                n_seres,
                vision_being,
                vision_every,
                organism_taxi,
                taxi_reference_witness,
                ablation_plan.as_ref(),
            )
            .unwrap_or_else(|error| {
                eprintln!("ERROR --driving-diagnostics: {error}");
                crate::batch::exit(1)
            }),
        );
    }
    // `--record-wave`'s config header (Task 5 review round): written here, once, after
    // every flag above that changes the brain's forward pass has its final value, and
    // before the tick loop starts. `set_noise` runs earlier (ruido_sigma/ruido_drop are
    // already in `ctx.brain`, but reading the pre-`set_noise` locals directly is exactly
    // as accurate and avoids relying on the field names staying `pub`).
    //
    // Captures the STARTING configuration, not necessarily every value for the whole
    // run: a multi-generation battery whose difficulty ladder changes noise mid-run
    // (`set_noise` is also called from the ladder, `main.rs:3238`) would need this header
    // re-checked per generation, which `--record-wave`'s existing single-being,
    // single-run design does not need to handle today.
    if let Some(w) = ctx.wave_writer.as_mut() {
        let wave_cfg = universe::gpu::wave_record::WaveConfig {
            dt: 1.0 / 64.0, // gpu_evolve's fixed tick length, see this file's `let dt` sites
            out_beta,
            out_gain: ganho_saida,
            norm_l2_by_std: norm_l2_por_desvio as u32,
            noise_sigma: ruido_sigma,
            dropout_prob: ruido_drop,
            // check-language: off -- existing Portuguese locals from this file's own
            // flag parsing (`sem_memoria_neuronal` etc., already on the allowlist);
            // referencing them here is not new Portuguese prose.
            mem_off: sem_memoria_neuronal as u32,
            period_off: sem_periodo_neuronal as u32,
            threshold_off: sem_limiar_neuronal as u32,
            activation_off: sem_ativacao_heterogenea as u32,
            // check-language: on
            neuromod_regioes: NEUROMOD_REGIOES.load(Ordering::Relaxed) as u32,
            brain_skip,
            pilot_active: (ctx.piloto_forja.is_some() || ctx.piloto_formula.is_some()) as u32,
        };
        if let Err(e) = universe::gpu::wave_record::write_header(w, &wave_cfg) {
            eprintln!("ERROR --record-wave: failed to write the UWAV config header: {e}");
            crate::batch::exit(1);
        }
    }
    PILOTO_GANHO.store(piloto, Ordering::Relaxed);
    PILOTO_THR.store(
        if piloto_thr > 0.0 { piloto_thr } else { 0.45 },
        Ordering::Relaxed,
    );
    STEER_FIXO.store(steer_fixo, Ordering::Relaxed);
    STEER_ESCALA.store(steer_escala, Ordering::Relaxed);
    PILOTO_SENSOR.store(piloto_sensor, Ordering::Relaxed);
    ATIVACAO_ON.store(ativacao_on, Ordering::Relaxed);
    ATIVACAO_N.store(ativacao_n, Ordering::Relaxed);
    if ativacao_on {
        println!(
            "[ativacao] métricas de ativação L1/L2 LIGADAS — amostra a cada {ativacao_n} ticks"
        );
    }
    if piloto_sensor != 0.0 {
        println!(
            "PILOTO SENSORIAL (ganho {piloto_sensor:+.2}) — sem cérebro, só raios de \
                  parede. Mede o TETO DA INFORMAÇÃO, não o modelo."
        );
    }
    THR_FIXO.store(thr_fixo, Ordering::Relaxed);
    if steer_fixo != 0.0 || thr_fixo != 0.0 {
        println!(
            "OVERRIDE BRUTO: volante={steer_fixo:+.2} acelerador={thr_fixo:.2} \
                  — o cérebro NÃO comanda nada. Isto mede o CORPO."
        );
    }
    if piloto != 0.0 {
        println!(
            "PILOTO FANTASMA ligado (ganho {piloto:+.1}) — o cérebro NÃO comanda o volante. \
                  Isto mede o CORPO, não o modelo."
        );
    }
    if (out_beta - universe::gpu::brain::OUT_BETA_DEFAULT).abs() > 1e-6 {
        println!(
            "fadiga de saída: out_beta={out_beta:.2} (padrão {:.2}) — comando sustentado \
                  sai a {:.0}% da intenção",
            universe::gpu::brain::OUT_BETA_DEFAULT,
            100.0 * (1.0 - out_beta).max(0.0)
        );
    }
    if (ganho_saida - universe::gpu::brain::OUT_GAIN_DEFAULT).abs() > 1e-6 {
        println!(
            "[P1.5] ganho de saída: out_gain={ganho_saida:.2} (padrão {:.2}) — ETAPA 2 \
                  (l2_raw e bypass) escalada antes da fadiga/tanh",
            universe::gpu::brain::OUT_GAIN_DEFAULT
        );
    }
    if norm_l2_por_desvio {
        println!(
            "[P1.5/P1.8] normalização de L2 por desvio-padrão LIGADA (padrão desde P1.8) \
                  — l2_raw dividido pelo desvio dos 48 valores do ser antes do ganho/tanh"
        );
    } else {
        println!(
            "[P1.5/P1.8] normalização de L2 por desvio-padrão DESLIGADA (--sem-norm-l2-por-desvio) \
                  — braço de controle, comportamento histórico pré-P1.8 (l2_std=1.0, saturação de L2 \
                  não corrigida)"
        );
    }
    println!(
        "GpuCtx pronto  [{:.0}ms]",
        t1.elapsed().as_secs_f64() * 1000.0
    );

}

