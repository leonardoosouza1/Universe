//! Per-generation report: elite reproduction check, generation stats and population json, ladder /
//! ghost, hostile-world telemetry, the per-generation report lines, piece stats, panel, track
//! curriculum, survival / fuel / velocity report, organism result. Moved verbatim (modsplit step 8).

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
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `stats_and_population` hands to the rest of the run.
pub(crate) struct StatsOfGen {
    pub(crate) r: GenResult,
    pub(crate) t_gen_s: f64,
}

/// Elite reproduction check, generation statistics, `population_gen<NNNN>.json`, the generation
/// line, histories, ladder and ghost of the next generation.
pub(crate) fn stats_and_population(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_replay: &mut ReplayOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, g_fit: &mut FitnessOfGen, g_sel: &mut SelectionOfGen) -> StatsOfGen {
    let Cli { ref mut fantasma_on, n_seres, organism_taxi, ref out_dir, .. } = *cli;
    let FirstWorld { ref mut lap_dist, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref mut elite_fitness_anterior, ref mut elite_fitness_anterior_pista, ref mut elite_reprod, ref mut escada_ctl, ref mut fantasma_atual, ref mut hist_med_escada, .. } = *su_rec;
    let LoopState { ref mut hist_med, .. } = *su_loop;
    let TrackOfGen { gen_abs, seed_gen, .. } = *g_track;
    let ReplayOfGen { t_gen, .. } = *g_replay;
    let StatesOfGen { ref states, .. } = *g_states;
    let Accumulators { ref cruzamentos, ref dist_acum, ref prog_acum, .. } = *g_acc;
    let FitnessOfGen { ref fitness, .. } = *g_fit;
    let SelectionOfGen { ref selection_fitness, .. } = *g_sel;
    // ── O campeão se REPRODUZ? ─────────────────────────────────────────────
    //
    // `evolve()` passa os `n_elite` melhores SEM MUTAÇÃO. Logo `genomes[0]` desta
    // geração é literalmente o mesmo genoma que foi o melhor da anterior. Comparar a
    // fitness dele agora com a de então mede uma coisa só, e sem custo nenhum:
    // quanto do "campeão" era genoma e quanto era SORTE.
    //
    // CORREÇÃO (2026-08-11): antes usava `dist_acum[0]` (hodômetro, ~250 m) para
    // comparar com `fitness.max` da geração anterior (checkpoints × lap_dist, ~8800 m).
    // Grandezas diferentes → razão 3%, que não significa nada. Agora ambos os lados
    // são calculados com a mesma fórmula de fitness (seja checkpoints, prog ou dist).
    // O slot 0 de `fitness` corresponde a `genomes[0]` = elite da geração anterior.
    if let Some(anterior) = *elite_fitness_anterior {
        if *elite_fitness_anterior_pista == Some(seed_gen) {
            let agora = selection_fitness[0];
            let razao = if anterior > 1.0 {
                agora / anterior
            } else {
                f64::NAN
            };
            println!(
                "  [elite] mesmo genoma: {:.0} → {:.0} (fitness, {:.0}% do anterior) · hodômetro={:.0}m",
                anterior,
                agora,
                100.0 * razao,
                dist_acum[0]
            );
            elite_reprod.push(razao);
        } else {
            println!(
                "  [elite] pista mudou desde a última reavaliação (seed {} → {}) — razão \
                 não comparável, pulando",
                elite_fitness_anterior_pista.unwrap_or(0),
                seed_gen
            );
        }
    }

    // DISPERSÃO DA FITNESS — se for zero, a seleção é cega.
    //
    // `med=369m max=369m` no log significa mediana igual ao máximo: todos os 48 seres
    // com a MESMA nota. Torneio entre iguais é sorteio, elitismo entre iguais é
    // arbitrário, e a evolução vira passeio aleatório por mais gerações que se rode.
    // Nenhum incentivo, percepção ou física conserta isso — não há o que ordenar.
    {
        let mut f = selection_fitness.clone();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (lo, hi) = (f[0], f[f.len() - 1]);
        let m = f.iter().sum::<f64>() / f.len() as f64;
        let sd = (f.iter().map(|v| (v - m).powi(2)).sum::<f64>() / f.len() as f64).sqrt();
        let distintos = {
            let mut u = f.clone();
            u.dedup_by(|a, b| (*a - *b).abs() < 0.5);
            u.len()
        };
        println!(
            "  [seleção] fitness {:.0}..{:.0} · desvio {:.2} · valores distintos {}/{}",
            lo,
            hi,
            sd,
            distintos,
            f.len()
        );
        if distintos <= 2 {
            println!("            ⇒ SELEÇÃO CEGA: quase todos com a mesma nota.");
        }
    }

    // gen_stats conta "voltas" como fitness/lap_dist. Com a fitness de checkpoint
    // valendo lap_dist por setor, isso vira número inflado (3 setores = "3 voltas").
    // As VOLTAS mostradas têm de vir do progresso real na pista, não da fitness.
    let r = gen_stats(
        gen_abs,
        &if organism_taxi {
            dist_acum.clone()
        } else {
            prog_acum.iter().map(|p| p.max(0.0)).collect::<Vec<_>>()
        },
        *lap_dist,
    );
    let t_gen_s = t_gen.elapsed().as_secs_f64();

    // Record every being, separating physical death from low track progress.
    let population: Vec<_> = (0..n_seres)
        .map(|i| {
            serde_json::json!({
                "being": i, "progress_m": if organism_taxi {None} else {Some(prog_acum[i])}, "distance_m": dist_acum[i],
                "scenario": if organism_taxi {"organism-taxi-v1"} else {"race-v1"},
                "deliveries": if organism_taxi {Some(ctx.organism_samples[i].values[68])} else {None},
                "fitness": fitness[i], "alive_ticks": states[i].ticks_alive,
                "impact_count": if organism_taxi {ctx.organism_samples[i].values[101] as u32} else {states[i].impact_count},
                "collision_energy_j": if organism_taxi {ctx.organism_samples[i].values[100] as f64} else {states[i].collision_energy_j},
                "hole_hits": if organism_taxi {None} else {Some(states[i].hole_hits)},
                "fuel_remaining": states[i].fuel,
                "life_remaining_ticks": if organism_taxi {None} else {Some(states[i].life_left)},
                "low_progress": if organism_taxi {dist_acum[i] < 10.0} else {prog_acum[i].max(0.0) < 10.0},
                "life_exhausted": states[i].life_left <= 0.0,
                "x": states[i].phys.pos[0], "z": states[i].phys.pos[2],
            })
        })
        .collect();
    let population_path = format!("{out_dir}/population_gen{gen_abs:04}.json");
    std::fs::write(
        &population_path,
        serde_json::to_vec_pretty(&population).unwrap(),
    )
    .expect("write population measurement artifact");
    println!(
        "  [population] low_progress={}/{} life_exhausted={}/{} (independent endpoints)",
        population
            .iter()
            .filter(|p| p["low_progress"] == true)
            .count(),
        n_seres,
        population
            .iter()
            .filter(|p| p["life_exhausted"] == true)
            .count(),
        n_seres
    );

    hist_med.push(r.dist_med);
    // D6: o melhor da geração vira o fantasma da próxima.
    if *fantasma_on || escada_ctl.is_some() {
        let best_i = fitness
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        *fantasma_atual = fantasma::Fantasma::gravar(&cruzamentos[best_i]);
    }
    // ESCADA: avalia a dose do mundo e sobe/segura/recua degraus (escada.rs).
    if let Some(ctl) = escada_ctl.as_mut() {
        hist_med_escada.push(r.dist_med);
        let promo_pct = r.n_ge1v as f32 / n_seres as f32;
        let recuperou = hist_med_escada.len() >= 15
            && r.dist_med >= hist_med_escada[hist_med_escada.len() - 15] * 0.8;
        let veredito = ctl.avaliar(promo_pct, r.mortality, recuperou);
        match &veredito {
            escada::Veredito::Sobe(d) | escada::Veredito::Rece(d) => match d {
                escada::Degrau::FuelK(k) => {
                    FUEL_AUTO_K.store(*k, Ordering::Relaxed);
                }
                escada::Degrau::Ruido(sig) => {
                    ctx.brain.set_noise(*sig, 0.02);
                }
                escada::Degrau::Dano(e) => {
                    DANO_ESCALA.store(*e, Ordering::Relaxed);
                }
                escada::Degrau::Clima(mu) => {
                    ctx.phys_gpu.set_clima(*mu, 0.0, 0.0, 0.03);
                }
                escada::Degrau::Fantasma => {
                    *fantasma_on = true;
                }
                // D7 — the ladder turning the scarce resource on/tighter.
                //
                // It takes the sector refill away at the same moment, exactly as
                // the CLI path does: D7 REPLACES the refill, and leaving both on
                // would put an infinite fuel source next to a scarce one, which is
                // a pressure that reads as on and behaves as off. Done here rather
                // than once at start-up because the ladder can reach D7 in the
                // middle of a battery that began with the refill enabled.
                escada::Degrau::Resource(m) => {
                    STATIONS_N.store(*m, Ordering::Relaxed);
                    if SETOR_PAGA.load(Ordering::Relaxed) {
                        SETOR_PAGA.store(false, Ordering::Relaxed);
                        REFUEL_LAPS.store(u32::MAX, Ordering::Relaxed);
                        println!(
                            "  [recurso] D7 turned on by the ladder: per-sector refill \
                             DISABLED, {m} stations become the only source."
                        );
                    }
                    // The being cannot learn a pressure it cannot sense. The ladder
                    // is autonomous, so it turns the body block on rather than
                    // leaving a silent unsensed degree running for 200 generations.
                    if !universe::gpu::perception::BODY_CHANNELS_ON.load(Ordering::Relaxed) {
                        universe::gpu::perception::BODY_CHANNELS_ON
                            .store(true, Ordering::Relaxed);
                        println!(
                            "  [interocepcao] turned on by the ladder together with D7 — \
                             without the station channels (ch114-116) the rung would be a \
                             pressure the being cannot feel."
                        );
                    }
                }
                // D8 — the ladder tightening the sensory subscription. The frozen
                // reference `ref_familias` is computed on the first generation the
                // dose is non-zero (see the block next to the wiring cost).
                escada::Degrau::SensorCost(dose) => {
                    SENSOR_COST.store(*dose, Ordering::Relaxed);
                }
            },
            escada::Veredito::Mantem => {}
        }
        println!("{}", ctl.descrever());
    }
    StatsOfGen { r, t_gen_s }
}

/// Hostile-world telemetry: one line per mechanism per generation.
pub(crate) fn hostile_telemetry(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_loop: &mut LoopState, g_states: &mut StatesOfGen, g_fit: &mut FitnessOfGen, g_stats: &mut StatsOfGen) {
    let Cli { n_seres, .. } = *cli;
    let FirstWorld { ref mut lap_dist, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LoopState { ref mut hist_lap, ref mut hist_max, .. } = *su_loop;
    let StatesOfGen { ref states, .. } = *g_states;
    let FitnessOfGen { n_ticks, .. } = *g_fit;
    let StatsOfGen { ref r, .. } = *g_stats;
    // ── HOSTILE WORLD: telemetry, one line per mechanism per generation ────
    //
    // These lines are the dose canary's readout. The rule they exist to serve:
    // different doses must produce DIFFERENT numbers, including the arm with the
    // mechanism off — a dose that does not differentiate is not weak pressure, it
    // is pressure that is switched off (ESCADA_DIFICULDADE.md, permanent canary).
    // Two silent bugs were caught by exactly this before, and neither showed up in
    // the fitness.
    if !ctx.stations.is_empty() {
        let cap = ctx.station_cfg.capacity.max(1e-6);
        let carga_med: f32 =
            ctx.stations.iter().map(|s| s.charge).sum::<f32>() / ctx.stations.len() as f32;
        // Spread of fuel among the LIVING. Competition should OPEN the spread;
        // an unchanged spread with the stations on says nobody actually lost the
        // dispute. Corpses are excluded — a dead being's tank is frozen at whatever
        // killed it, and averaging that in is the "say who the statistic is about"
        // rule (CLAUDE.md rule 1).
        let vivos: Vec<f64> = states
            .iter()
            .filter(|s| s.life_left > 0.0)
            .map(|s| s.fuel)
            .collect();
        let (med_f, dp_f) = if vivos.is_empty() {
            (0.0, 0.0)
        } else {
            let m = vivos.iter().sum::<f64>() / vivos.len() as f64;
            let v = vivos.iter().map(|f| (f - m) * (f - m)).sum::<f64>() / vivos.len() as f64;
            (m, v.sqrt())
        };
        println!(
            "  [recurso] stations {} (exhausted {}), mean charge {carga_med:.3}/{cap:.2}, \
             fuel transferred {:.3} u, beings that ran dry {}/{n_seres}, \
             fuel of the LIVING mean {med_f:.4} sd {dp_f:.4} (n={})",
            ctx.stations.len(),
            ctx.stations_exhausted(),
            ctx.tel_station_fuel,
            ctx.tel_dry_beings,
            vivos.len(),
        );
    }
    if ctx.predator.is_some() {
        // Being-ticks under the drain, not "beings caught": the drain is a ramp, so
        // there is no moment of capture to count, and a threshold invented for the
        // log would report a number the mechanism does not have.
        println!(
            "  [predador] v_cap {:.2} m/s, being-ticks under drain {} ({:.2}% of the {} \
             being-ticks of the generation), life drained {:.0} ticks (mean {:.1}/being)",
            ctx.predator_params.speed_cap,
            ctx.tel_predator_ticks,
            100.0 * ctx.tel_predator_ticks as f64 / (n_ticks as f64 * n_seres as f64).max(1.0),
            n_ticks * n_seres,
            ctx.tel_predator_life,
            ctx.tel_predator_life / n_seres as f64,
        );
    }
    if !ctx.thermal.is_empty() && ctx.tel_tire_temp_n > 0 {
        let med = ctx.tel_tire_temp_sum / ctx.tel_tire_temp_n as f64;
        // The SWING is the dose canary, not the mean — see `tel_tire_temp_sq`.
        let dp = (ctx.tel_tire_temp_sq / ctx.tel_tire_temp_n as f64 - med * med)
            .max(0.0)
            .sqrt();
        println!(
            "  [pneu] temperature swing sd {dp:.4} ({:.1} C) — THIS is the dose canary; \
             an sd that does not move with the dose means the model is not integrating.",
            dp * universe::tire_thermal::T_SCALE_CELSIUS as f64,
        );
        println!(
            "  [pneu] mean normalised temperature {med:.3} ({:.0} C) over {} being-ticks; \
             population mean optimum {:.3}",
            universe::tire_thermal::celsius(med as f32),
            ctx.tel_tire_temp_n,
            ctx.thermal.iter().map(|p| p.optimal).sum::<f32>() / ctx.thermal.len() as f32,
        );
    }
    if !ctx.sensor_cost.is_empty() {
        let m = ctx.sensor_cost.iter().sum::<f32>() / ctx.sensor_cost.len() as f32;
        let lo = ctx.sensor_cost.iter().copied().fold(f32::MAX, f32::min);
        let hi = ctx.sensor_cost.iter().copied().fold(f32::MIN, f32::max);
        println!(
            "  [sensor] tax life/tick: mean {m:.4} min {lo:.4} max {hi:.4} \
             (spread {:.4} — if it is ~0 the tax became a constant and does not select, \
             which is how E-REG1 failed)",
            hi - lo,
        );
    }
    hist_lap.push(*lap_dist);
    hist_max.push(r.dist_max);

}

/// What `generation_report` hands to the rest of the run.
pub(crate) struct ReportOfGen {
    pub(crate) vmed: f64,
}

/// Per-generation report lines (laps, sectors, portals, curriculum), piece stats json, the panel at
/// the end of the generation, and the legacy track curriculum (promotion floors).
pub(crate) fn generation_report(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, g_stats: &mut StatsOfGen, g_best: &mut BestOfGen) -> ReportOfGen {
    let Cli { curriculo_veloc_min, n_seres, organism_taxi, ref out_dir, ref pistas, pop_seed, trocar_ao_completar, .. } = *cli;
    let FirstWorld { ref mut idx_curriculo, ref mut world_seed_atual, .. } = *su_world;
    let GpuSetup { ref mut ctx, ref painel, .. } = *su_ctx;
    let LoopState { ref mut adaptive, ref mut hist_med, .. } = *su_loop;
    let TrackOfGen { gen_abs, seed_gen, .. } = *g_track;
    let StatesOfGen { ref states, .. } = *g_states;
    let Accumulators { ref checkpoint, ref dist_acum, ref mut lap_tracker, ref mut piece_stats, ref portais, ref voltas_reais, .. } = *g_acc;
    let StatsOfGen { ref mut r, .. } = *g_stats;
    let BestOfGen { best_physical_slot, .. } = *g_best;
    // ── Relatório por geração ──────────────────────────────────────────────
    // Voltas REAIS: setores cruzados em ordem fechando o circuito. O contador antigo
    // (`≥1V` = hodômetro ≥ 2928 m) chamava de volta qualquer ser que acumulasse a
    // distância, inclusive girando em círculo na mesma curva.
    let v1 = voltas_reais.iter().filter(|&&v| v >= 1).count();
    let v2 = voltas_reais.iter().filter(|&&v| v >= 2).count();
    // Validação cruzada 2026-08-15: o ≥1V/≥2V da linha oficial vinha de
    // prog_acum (projeção de arco, que PERDE metros em quinas de projeção) e
    // divergia do contador de setores em ordem (13 vs 22 ≥2V nas mesmas gens
    // de rpm-evolucao-s31). Setor em ordem é incheatável e é o mesmo critério
    // do currículo — a linha oficial agora reporta ELE. dist_med/max seguem
    // de prog_acum (metros contínuos são a métrica certa pra distância).
    r.n_ge1v = v1;
    r.n_ge2v = v2;
    if let Some(curriculum) = adaptive.as_mut() {
        let score = if organism_taxi {
            ctx.organism_samples
                .iter()
                .filter(|s| s.values[68] >= 1.0 && s.values[29] > 0.5)
                .count() as f64
                / n_seres.max(1) as f64
        } else {
            v1 as f64 / n_seres.max(1) as f64
        };
        let event = curriculum
            .observe(score)
            .expect("valid training success fraction");
        let record = serde_json::json!({"schema_version":1,"generation":gen_abs,
            "training_seed":seed_gen,"success_fraction":score,
            "frontier_index":curriculum.frontier_index(),"mastered":curriculum.mastered(),
            "event":event.map(|e| format!("{:?}",e.kind)),"source":if organism_taxi { "taxi_delivery_and_survival_training_only" } else { "ordered_lap_crossings_training_only" }});
        std::fs::write(
            format!("{out_dir}/curriculum_gen{gen_abs:04}.json"),
            record.to_string(),
        )
        .expect("write curriculum provenance");
    }
    let cp_med = {
        let mut c: Vec<u32> = checkpoint.clone();
        c.sort_unstable();
        c[c.len() / 2]
    };
    let cp_max = checkpoint.iter().copied().max().unwrap_or(0);
    // O denominador MUDA com `--portal-curva` (43 portais em curvas contra 24 setores
    // uniformes). Imprimir `N_CHECKPOINTS` fixo nos dois casos faz "4/24" parecer melhor
    // que "3/24" quando na verdade são 4/43 (9,3% da volta) contra 3/24 (12,5%) — a
    // condição pior aparecendo como melhor. Por isso a FRAÇÃO vai junto: ela é a única
    // grandeza comparável entre os dois modos.
    let n_portais = if PORTAL_CURVA.load(Ordering::Relaxed) {
        portais.len() as u32
    } else {
        N_CHECKPOINTS
    };
    if !organism_taxi {
        println!(
            "  [setores] mediana {}/{} ({:.1}% da volta) · melhor {}/{} ({:.1}%) · voltas reais: {} seres ≥1, {} ≥2",
            cp_med,
            n_portais,
            100.0 * cp_med as f32 / n_portais.max(1) as f32,
            cp_max,
            n_portais,
            100.0 * cp_max as f32 / n_portais.max(1) as f32,
            v1,
            v2
        );
        let lap_records = std::mem::replace(lap_tracker, laps::LapTracker::new(0)).finish();
        let lap_summary = laps::summary(&lap_records);
        println!("  {}", lap_summary.log_line(n_seres));
        let lap_seeds: Vec<u64> = (0..n_seres)
            .map(|i| population_seed_for(pop_seed, i))
            .collect();
        let lap_path = format!("{}/laps_gen{:04}.jsonl", out_dir, gen_abs);
        if let Err(e) = laps::write_jsonl(&lap_path, &lap_records, &lap_seeds) {
            eprintln!(
                "[gen {:4}] WARNING: could not write {}: {}",
                gen_abs, lap_path, e
            );
        }
    }
    // `--piece-stats` (#292): champion = the slot saved as evolve_best (argmax of the
    // selection score, which is the multitrack score under --tracks-per-gen).
    if let Some(ps) = piece_stats.take() {
        let (json, line) = ps.report(gen_abs, best_physical_slot);
        println!("  {line}");
        let path = format!("{out_dir}/piece_stats_gen{gen_abs:04}.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&json).expect("piece stats"))
            .unwrap_or_else(|e| eprintln!("[gen {gen_abs:4}] WARNING: could not write {path}: {e}"));
    }

    // ── Painel: fim de geração (E5) ─────────────────────────────────────────
    // Fica AQUI (não logo após `hist_med.push`, mais acima) porque é onde `checkpoint`
    // e `n_portais` (para `setores`) já estão prontos — e `hist_med` já recebeu o push
    // desta geração, então `linear_slope` já enxerga o ponto atual.
    if let Some(p) = &painel {
        let setores_frac: Vec<f32> = (0..n_portais)
            .map(|s| {
                checkpoint.iter().filter(|&&c| c > s).count() as f32 / n_seres.max(1) as f32
            })
            .collect();
        let slope = if hist_med.len() >= 2 {
            linear_slope(&hist_med).0
        } else {
            0.0
        };
        p.update_gen(
            gen_abs as u32,
            r.dist_med,
            r.dist_max,
            r.mortality * 100.0,
            0.0, // obediência: não calculada neste laço — ver doc de `PainelState::obediencia_pct`.
            setores_frac,
            slope,
        );
    }

    // Velocidade mediana da população (m/s) — hoisted pra cima do bloco de relatório
    // de baixo (que a usa de novo) porque o gate do currículo (abaixo) também precisa
    // dela ANTES daquele bloco rodar. Mesma fórmula: distância acumulada / tempo vivo.
    let vmed: f64 = {
        let mut v: Vec<f64> = (0..n_seres)
            .map(|i| {
                let seg = (states[i].ticks_alive.max(1) as f64) / 64.0;
                dist_acum[i] / seg
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };

    // Circuito dominado? Então a próxima geração corre numa pista nova.
    //
    // P1.8, achado "currículo promove com métrica DIFERENTE da que o log mostra
    // como voltas reais": usa `v1` (voltas_reais ORDENADO, setor a setor) em vez
    // de `r.n_ge1v` (hodômetro/prog_acum ≥ lap_dist, que faz aliasing de posição
    // — `get_track_progress` busca o segmento mais PRÓXIMO, sem exigir ordem de
    // visita) — os dois calculam a mesma pergunta por caminhos genuinamente
    // diferentes, e só `v1` bate com o texto que o log já imprime como "voltas
    // reais" (bloco `[setores]`, logo acima).
    //
    // Achado "UM ser rastejando promove a turma inteira" (`--switch-on-complete 1`):
    // a promoção agora exige UMA das duas rotas, não só o `N` cru do usuário:
    //   (a) `v1` cobre pelo menos 25% da população (amplitude — não foi 1 sortudo), OU
    //   (b) `v1` já bate o `N` configurado E a mediana de velocidade da geração supera
    //       `curriculo_veloc_min` (ritmo — quem completou não estava rastejando).
    // Isso reforça, nunca afrouxa, o `N` que o usuário pediu: o piso populacional só
    // AUMENTA o `N` efetivo quando 25% da população é maior que ele.
    let piso_populacional = (((n_seres as f64) * 0.25).ceil() as usize).max(1);
    let limiar_efetivo = trocar_ao_completar.max(piso_populacional);
    let cond_populacao = v1 >= limiar_efetivo;
    let cond_veloc = v1 >= trocar_ao_completar && vmed >= curriculo_veloc_min;
    if !organism_taxi && trocar_ao_completar > 0 && (cond_populacao || cond_veloc) {
        // Currículo de TETO DE MARCHA: a promoção sobe o corpo ANTES de rodar a
        // pista — um degrau por vez. Só quando o teto está no máximo a promoção
        // volta a rodar a pista.
        let teto_atual = CAMBIO_TETO.load(Ordering::Relaxed);
        let teto_max = CAMBIO_TETO_MAX.load(Ordering::Relaxed);
        if CAMBIO_CURRICULO.load(Ordering::Relaxed)
            && CAMBIO_MODO.load(Ordering::Relaxed) > 0
            && teto_atual < teto_max
        {
            CAMBIO_TETO.store(teto_atual + 1, Ordering::Relaxed);
            println!(
                "  [cambio] população completou a volta ({v1} seres) — teto de marcha {} → {} (pista continua {})",
                teto_atual,
                teto_atual + 1,
                world_seed_atual
            );
        } else {
            *idx_curriculo += 1;
            let proxima = pista_da_gen(&pistas, *idx_curriculo);
            let via = if cond_populacao {
                format!(
                    "população (v1={} ≥ {} = max(N={}, 25%={}))",
                    v1, limiar_efetivo, trocar_ao_completar, piso_populacional
                )
            } else {
                format!(
                    "velocidade (v1={} ≥ N={} · mediana {:.2}m/s ≥ piso {:.2}m/s)",
                    v1, trocar_ao_completar, vmed, curriculo_veloc_min
                )
            };
            println!(
                "  [curriculo] {} seres completaram a volta via {} — pista {} → {}",
                v1, via, world_seed_atual, proxima
            );
        }
    } else if !organism_taxi && trocar_ao_completar > 0 && v1 > 0 {
        // Visível mesmo quando NÃO promove: sem isto, "por que não trocou" exige
        // reler o código toda vez que alguém completa a volta e a pista não muda.
        println!(
            "  [curriculo] {} seres completaram a volta, mas nem população (precisa {}) \
             nem velocidade (mediana {:.2}m/s, precisa {:.2}m/s com N={}) bateram o piso \
             — pista continua {}",
            v1,
            limiar_efetivo,
            vmed,
            curriculo_veloc_min,
            trocar_ao_completar,
            world_seed_atual
        );
    }

    ReportOfGen { vmed }
}

/// Organism result json, lifeless count, fuel report, mean velocity report, organism summary.
pub(crate) fn survival_report(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_acc: &mut Accumulators, g_fit: &mut FitnessOfGen, g_stats: &mut StatsOfGen, g_rep: &mut ReportOfGen) {
    let Cli { impact_cost, n_seres, organism_taxi, wall_cost, .. } = *cli;
    let FirstWorld { ref mut lap_dist, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let StatesOfGen { ref states, .. } = *g_states;
    let Accumulators { ref dist_acum, ref prog_acum, .. } = *g_acc;
    let FitnessOfGen { n_ticks, wall_frac, .. } = *g_fit;
    let StatsOfGen { ref r, t_gen_s, .. } = *g_stats;
    let ReportOfGen { vmed, .. } = *g_rep;
    if organism_taxi {
        println!("  [taxi-runtime] generation={gen_abs} elapsed_seconds={t_gen_s:.1}");
    } else {
        println!(
            "gen {:4} | med={:7.0}m ({:.2}V) max={:7.0}m ({:.2}V) | ≥1V={} ≥2V={} low_progress={:.0}% | {:.1}s",
            gen_abs,
            r.dist_med,
            r.dist_med / *lap_dist,
            r.dist_max,
            r.dist_max / *lap_dist,
            r.n_ge1v,
            r.n_ge2v,
            r.mortality * 100.0,
            t_gen_s,
        );
    }

    let lifeless = states
        .iter()
        .take(n_seres)
        .filter(|s| s.life_left <= 0.0)
        .count();
    if !organism_taxi && FUEL_ON.load(Ordering::Relaxed) {
        let secos = states
            .iter()
            .take(n_seres)
            .filter(|s| s.fuel <= 0.0)
            .count();
        let mut f: Vec<f64> = states
            .iter()
            .take(n_seres)
            .map(|s| s.fuel.max(0.0))
            .collect();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  [combustível] secos {}/{} · tanque restante mediano {:.2} · tanque inicial {:.2}",
            secos,
            n_seres,
            f[f.len() / 2],
            FUEL_TANK.load(Ordering::Relaxed)
        );
    }
    // Velocidade média da população. É a grandeza que a vida-ganha ataca: a distância
    // pode subir só por ter mais tempo, mas a velocidade não mente.
    // (`vmed` já foi calculada acima, antes do gate do currículo — reusa aqui.)
    if !organism_taxi {
        let vida_med = states
            .iter()
            .take(n_seres)
            .map(|s| s.ticks_alive as f64)
            .sum::<f64>()
            / n_seres as f64;
        {
            // Hodômetro contra progresso: a lacuna entre os dois É o quanto o ser anda sem
            // avançar na pista. Com fitness de hodômetro essa lacuna era invisível e ele
            // podia ir reto para fora do circuito sem perder nada.
            let mut od: Vec<f64> = dist_acum.clone();
            od.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut pr: Vec<f64> = prog_acum.clone();
            pr.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (odm, prm) = (od[od.len() / 2], pr[pr.len() / 2]);
            println!(
                "  [pista] hodômetro {:.0} m · progresso {:.0} m · aproveitamento {:.0}%",
                odm,
                prm,
                if odm > 1.0 { 100.0 * prm / odm } else { 0.0 }
            );
        }
        // Telemetria do portão do piloto: quanto da corrida o CÉREBRO reassumiu.
        // É a medida direta de "onde a fórmula não sabe" — e o número que diz se o
        // domínio destilado cobre a pista nova (ver E-PIL1 em docs/DESTILABILIDADE.md).
        if let Some(pl) = ctx.piloto_formula.as_ref() {
            let tot = pl.decisoes + pl.abstencoes;
            if tot > 0 {
                println!(
                    "  [piloto] fórmula decidiu {} ticks · cérebro reassumiu {} ({:.1}%)",
                    pl.decisoes,
                    pl.abstencoes,
                    100.0 * pl.abstencoes as f64 / tot as f64
                );
                let (med, mx, q) = pl.estat_seqs();
                println!(
                    "  [piloto] sequências de abstenção: {q} blocos · mediana {med:.0} ticks · maior {mx}"
                );
            }
        }
        if NEUROMOD_REGIOES.load(Ordering::Relaxed) {
            println!(
                "  [neuromod] gates ser0 [visão,parede,corpo,assoc] = [{:.2},{:.2},{:.2},{:.2}] · reserva [{:.2},{:.2},{:.2},{:.2}]",
                ctx.ultimo_gate[0],
                ctx.ultimo_gate[1],
                ctx.ultimo_gate[2],
                ctx.ultimo_gate[3],
                states[0].nm_reserva[0],
                states[0].nm_reserva[1],
                states[0].nm_reserva[2],
                states[0].nm_reserva[3]
            );
        }
        println!(
            "  [veloc] mediana {:.2} m/s ({:.1} km/h) | pico {:.1} m/s | marcha máx {} | vida média {:.0}% da geração",
            vmed,
            vmed * 3.6,
            VEL_PICO.load(Ordering::Relaxed),
            MARCHA_PICO.load(Ordering::Relaxed),
            100.0 * vida_med / n_ticks as f64
        );
        VEL_PICO.store(0.0, Ordering::Relaxed);
        MARCHA_PICO.store(0, Ordering::Relaxed);
    }
    if organism_taxi {
        println!(
            "  [organism-contact] energy_j={:.3} impact_ticks={} dead={}/{}",
            ctx.organism_samples
                .iter()
                .map(|s| s.values[100] as f64)
                .sum::<f64>(),
            ctx.organism_samples
                .iter()
                .map(|s| s.values[101] as u64)
                .sum::<u64>(),
            lifeless,
            n_seres
        );
    } else {
        println!(
            "  [wall] {:.1}% of ticks glued (<{:.0} m) | lifeless: {}/{} | cost={:.0} m/s",
            100.0 * wall_frac,
            WALL_NEAR_M,
            lifeless,
            n_seres,
            wall_cost
        );
        if impact_cost > 0.0 {
            let total_energy_j: f64 = states.iter().map(|state| state.collision_energy_j).sum();
            let total_impacts: u64 = states
                .iter()
                .map(|state| u64::from(state.impact_count))
                .sum();
            println!(
                "  [impact] {:.1} kJ/being · {} impact steps · cost={:.3} m/kJ",
                total_energy_j / 1000.0 / n_seres as f64,
                total_impacts,
                impact_cost,
            );
        }
        let hole_hits: u64 = states.iter().map(|state| u64::from(state.hole_hits)).sum();
        println!(
            "  [survival] hole contact episodes={} · fuel dry beings={}",
            hole_hits, ctx.tel_dry_beings
        );
    }

}

