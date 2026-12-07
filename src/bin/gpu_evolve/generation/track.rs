//! Start of a generation: start-distance / school curricula, the track of this generation
//! (rotation or adaptive curriculum), world reload and the `--fuel-auto` tank. Moved verbatim
//! from the generation loop (modsplit step 6).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::generation::*;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
/// What `begin` hands to the rest of the run.
pub(crate) struct TrackOfGen {
    pub(crate) gen_abs: usize,
    pub(crate) rotation_idx: usize,
    pub(crate) seed_gen: u64,
}

/// Start of a generation: curricula (start distance, school lessons, research body), genome
/// diversity, the track of this generation (rotation / adaptive curriculum), world reload,
/// `--fuel-auto` tank, and the per-generation audit reset.
pub(crate) fn begin(cli: &mut Cli, su_bench: &mut BenchPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_pop: &mut Population, su_loop: &mut LoopState, generation_idx: usize) -> TrackOfGen {
    let Cli { gen_offset, ref ghost_bench, ref mundos, n_seres, organism_taxi, ref pistas, pop_seed, ref research_body, research_city_family, research_city_seed, ref research_distance_stages, ref mut research_start_distance, school_advance_gens, school_advance_p, school_curriculum, school_eval_starts, ref mut school_lesson, ref school_lessons, track_width, trocar_ao_completar, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let FirstWorld { ref mut idx_curriculo, ref mut lap_dist, ref mut organism_city, ref mut organism_stations, ref mut world, ref mut world_key_atual, ref mut world_seed_atual, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let LoopState { ref mut adaptive, ref mut research_distance_index, ref mut research_distance_streak, ref mut school_coverage, ref mut school_last_p_hat, ref mut school_lesson_index, ref mut school_streak, .. } = *su_loop;
    // gen_abs = número absoluto da geração (para relatório e arquivo de save).
    let gen_abs = gen_offset + generation_idx;
    if !research_distance_stages.is_empty() {
        if let Some(rate) = school_last_p_hat.take() {
            *research_distance_streak = if rate >= school_advance_p {
                *research_distance_streak + 1
            } else {
                0
            };
            if *research_distance_streak >= school_advance_gens
                && *research_distance_index + 1 < research_distance_stages.len()
            {
                *research_distance_index += 1;
                *research_start_distance = research_distance_stages[*research_distance_index];
                *research_distance_streak = 0;
                school_coverage.clear();
            }
        }
        println!(
            "[start-curriculum] stage={research_distance_index} distance_m={:?} streak={research_distance_streak}",
            research_start_distance.map(|d| d.get())
        );
    }
    if let Some(mode) = school_curriculum {
        let mut advanced = false;
        if mode == "adaptive" {
            if let Some(p_hat) = school_last_p_hat.take() {
                if p_hat >= school_advance_p {
                    *school_streak += 1
                } else {
                    *school_streak = 0
                }
                if *school_streak >= school_advance_gens
                    && *school_lesson_index + 1 < school_lessons.len()
                {
                    *school_lesson_index += 1;
                    school_coverage.clear();
                    *school_streak = 0;
                    advanced = true;
                }
            }
        } else {
            *school_lesson_index = generation_idx % school_lessons.len();
            school_coverage.clear();
        }
        *school_lesson = Some(school_lessons[*school_lesson_index]);
        println!(
            "  [curriculum] gen={gen_abs} mode={mode} lesson={} index={school_lesson_index}/{} streak={school_streak} advance={advanced} threshold_p={school_advance_p} threshold_gens={school_advance_gens}",
            school_lessons[*school_lesson_index].name(),
            school_lessons.len()
        );
    }
    if let Some(mode) = research_body.as_deref() {
        body_evolution::apply_research_control(
            &mut *genomes,
            school_eval_starts,
            mode,
            gen_abs,
            pop_seed,
        );
    }
    let genome_diversity = genome_diagnostics::measure(&genomes);
    println!(
        "  [genome] fast hashes {}/{} · mean RMS delta from slot0 {:.6} | brake-row hashes {}/{} · mean RMS delta from slot0 {:.6}",
        genome_diversity.distinct_fast_hashes,
        n_seres,
        genome_diversity.fast_rms_from_slot0,
        genome_diversity.distinct_brake_row_hashes,
        n_seres,
        genome_diversity.brake_row_rms_from_slot0,
    );
    if let Some(diagnostics) = ctx.driving_diagnostics.as_mut() {
        diagnostics
            .reset(gen_abs, &genomes[diagnostics.selected])
            .unwrap_or_else(|error| {
                eprintln!("ERROR --driving-diagnostics genome snapshot: {error}");
                crate::batch::exit(1)
            });
    }

    // ── Rotação de pistas (P1) ──────────────────────────────────────────────
    // `seed_gen` é a pista de TREINO desta geração. Sem `--pistas` (lista
    // vazia), `pista_da_gen` sempre devolve 9001 — `seed_gen == world_seed_atual`
    // em toda geração, o `if` abaixo nunca dispara, e o comportamento fica
    // idêntico ao binário de antes desta mudança (mundo criado uma vez, nunca
    // recarregado). `world_seed_atual` também é o que a avaliação held-out
    // (mais abaixo) deixa "sujo" ao trocar de pista por conta própria — este
    // `if` é o que traz o treino de volta no início da PRÓXIMA geração, sem
    // precisar de nenhum código de "restaurar" no bloco held-out em si.
    // ── CURRÍCULO: avança a pista quando o circuito for DOMINADO ─────────
    //
    // Leonardo: *"pegue o campeão e rode em pistas diferentes; quando ele completar o
    // circuito, troque de pista."*
    //
    // A rotação por geração (`gen % n`) troca a pista no relógio, independente de o ser
    // estar aprendendo ou apanhando. Com `--trocar-ao-completar N`, o índice do
    // currículo só avança quando pelo menos N seres completam uma volta: enquanto a
    // pista não for vencida, ela continua; vencida, vem a próxima. É a diferença entre
    // trocar de assunto no relógio e trocar quando a lição foi aprendida.
    //
    // O índice é separado de `gen_abs` justamente porque um deles anda sozinho e o
    // outro só anda por mérito.
    let rotation_idx = if let Some(curriculum) = adaptive.as_mut() {
        let seed = curriculum
            .seed_for_episode()
            .expect("finite curriculum keeps probing its archive");
        pistas
            .iter()
            .position(|s| *s == seed)
            .expect("training-only curriculum")
    } else if trocar_ao_completar > 0 {
        *idx_curriculo
    } else {
        gen_abs
    };
    let (seed_gen, key_gen) = peek_world(&pistas, &mundos, rotation_idx);
    if key_gen != *world_key_atual {
        let (world_novo, seed_novo, key_novo) = if organism_taxi {
            let _quiet = universe::world::silence_map_diag();
            resolve_world(&pistas, &mundos, rotation_idx, track_width)
        } else {
            resolve_world(&pistas, &mundos, rotation_idx, track_width)
        };
        *world = world_novo;
        if organism_taxi {
            *organism_city = Some(match research_city_family {
                Some(family) => universe::organism_city::build_city_variant(
                    &mut *world,
                    research_city_seed.unwrap(),
                    family,
                )
                .expect("city variant contract"),
                None => universe::organism_city::build_city(&mut *world),
            });
            *organism_stations = organism_city.as_ref().unwrap().stations.clone();
            universe::organism_scenario::validate_city(&world, &organism_stations)
                .expect("disconnected taxi city");
            if let Some(cfg) = ghost_bench.as_ref() {
                *organism_stations = ghost_layout(&world, &organism_stations, cfg);
                if let Some(exam) = bench.as_ref().and_then(|b| b.exam()) {
                    bench_run::check_exam_world(exam, &world, &organism_stations, cfg)
                        .expect("--bench-exam world changed during the run");
                }
            }
            if research_city_family.is_some() {
                universe::organism_city::validate_city_postconditions(
                    &world,
                    organism_city.as_ref().unwrap(),
                    n_seres,
                )
                .expect("city geometry postconditions");
            }
        }
        ctx.reload_world(&world);
        *world_seed_atual = seed_novo;
        *world_key_atual = key_novo;
        *lap_dist = world.lap_distance as f64;
        let k = FUEL_AUTO_K.load(Ordering::Relaxed);
        if k > 0.0 {
            // REGRA DE TRÊS, AGORA NO DENOMINADOR CERTO (conserto de 2026-08-16).
            //
            // Era X = L/18,75 × 0,003 × k — tanque dimensionado para uma VOLTA
            // inteira. Só que o reabastecimento acontece a cada SETOR
            // (SETOR_PAGA, ver o bloco de checkpoint), e são 24 setores por volta:
            // o tanque saía ~12× maior que o intervalo em que é recarregado, e
            // por isso NUNCA prendia. Medição que expôs: 34 de 35 gerações da
            // bateria-escada com mortalidade 0% mesmo com combustível apertado
            // até k=1,0, ruído, dano e clima LIGADOS ao mesmo tempo.
            //
            // Conta: setor = L/24 ≈ 122 m; a 18,75 m/s são 6,5 s; consumo
            // (0,002 + 0,004·thr²)/s ≈ 0,006/s a fundo → 0,039 por setor. Com
            // tanque de volta (0,468 em 9001) sobrava para 12 setores.
            //
            // Agora k=1,0 significa "exatamente o necessário para alcançar o
            // próximo setor na velocidade típica" — um número que MORDE, e a
            // escada aperta a partir daí. Quem for mais devagar que o típico
            // fica sem combustível: é essa a pressão que faltava.
            let refill_each_sector = SETOR_PAGA.load(Ordering::Relaxed);
            let x = automatic_fuel_tank(*lap_dist, k, refill_each_sector);
            FUEL_TANK.store(x, Ordering::Relaxed);
            let interval_name = if refill_each_sector { "setor" } else { "volta" };
            if !organism_taxi {
                println!(
                    "  [fuel-auto] pista {seed_gen} (volta {lap_dist:.0} m) → tanque {x:.4} \
                          (k={k}; 1,0 = cobre um(a) {interval_name} a 18,75 m/s)"
                );
            }
        }
    }
    println!(
        "  [{}] gen {:4} usa seed={} ({} waypoints, extensão={:.0}m)",
        if organism_taxi { "city" } else { "pista" },
        gen_abs,
        seed_gen,
        world.waypoints_world.len(),
        lap_dist
    );

    // Limita a memória de AUDIT_ACUM (risco R6 do REFACTOR_PLAN.md): sem isto,
    // uma bateria de 100 gerações × 8.000 ticks acumula ~166 MB sem nunca liberar.
    // Efeito colateral aceito: o relatório final passa a refletir só a ÚLTIMA
    // geração — que é o dado útil (população evoluída, não diluída pelos
    // indivíduos aleatórios do início).
    audit::nova_geracao();
    TrackOfGen { gen_abs, rotation_idx, seed_gen }
}

