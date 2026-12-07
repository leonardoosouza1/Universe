//! Genomes -> engines -> GPU: L1 ablation copy, wiring cost (E-REG1), sensory subscription
//! cost (D8), regional neuromodulation, hippocampus genes, fly selection, τ / sensors / neuron
//! metadata uploads, the recurrent-state reset. Moved verbatim (modsplit step 6).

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
#[allow(unused_imports)]
use std::time::Instant;

/// What `engines_and_costs` hands to the rest of the run.
pub(crate) struct EnginesOfGen {
    pub(crate) engines: Vec<SovereignEngine>,
}

/// Genomes into engines (with the `--l1-alive` ablation copy), the wiring cost (E-REG1) and the
/// sensory subscription cost (D8) of every being.
pub(crate) fn engines_and_costs(cli: &mut Cli, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, g_track: &mut TrackOfGen) -> EnginesOfGen {
    let Cli { l1_vivos, n_seres, .. } = *cli;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref mut ref_familias, .. } = *su_rec;
    let Population { ref mut genomes, .. } = *su_pop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    // ── Aplica genomas nos engines ─────────────────────────────────────────
    let mut engines: Vec<SovereignEngine> =
        (0..n_seres).map(|_| SovereignEngine::new()).collect();
    for (i, (eng, genome)) in engines.iter_mut().zip(genomes.iter()).enumerate() {
        if l1_vivos > 0 {
            // Ablacao aplicada numa COPIA: o genoma herdado fica intacto, so o corpo
            // avaliado perde os neuronios. Assim a curva mede o efeito de ter menos
            // neuronios ATIVOS, sem mutilar a heranca ao longo das geracoes.
            let mut g = genome.clone();
            g.ablar_l1_acima_de(l1_vivos);
            g.apply_to_engine(eng);
        } else {
            genome.apply_to_engine(eng);
        }
    }
    // E-REG1: custo de fiação por ser, recalculado por geração (pesos fixos na
    // vida). dist circular entre pos do canal (c/192) e do neurônio (j/96);
    // custo = λ × média ponderada por |w| × 2 ∈ [0, λ] vida/tick.
    {
        let lam = CUSTO_FIACAO.load(Ordering::Relaxed);
        if lam > 0.0 {
            let cauda = FIACAO_CAUDA.load(Ordering::Relaxed) as usize;
            ctx.fiacao_custo = genomes
                .iter()
                .map(|g| {
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    for j in 0..universe::config::iara::brain::L1_NEURONS {
                        let pj = j as f64 / 96.0;
                        let linha: Vec<(f64, f64)> = (0
                            ..universe::config::iara::brain::SENSORY_WAVE_SIZE)
                            .map(|c| {
                                let w = g.l1
                                    [j * universe::config::iara::brain::SENSORY_WAVE_SIZE + c]
                                    .abs() as f64;
                                let pc = c as f64 / 192.0;
                                let d = (pj - pc).abs();
                                (w, d.min(1.0 - d))
                            })
                            .collect();
                        // E-REG1b: com --fiacao-cauda N, só as N conexões mais FORTES do
                        // neurônio pagam fio — é onde os genomas diferem (ver statics.rs).
                        let mut itens = linha;
                        if cauda > 0 {
                            itens.sort_by(|a, b| {
                                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            itens.truncate(cauda);
                        }
                        for (w, d) in itens {
                            num += w * d;
                            den += w;
                        }
                    }
                    (lam as f64 * (num / den.max(1e-9)) * 2.0) as f32
                })
                .collect();
        } else {
            ctx.fiacao_custo.clear();
        }
    }
    // ── D8 — sensory subscription per being (`--sensor-cost`) ────────────
    //
    // Same site and same lifetime as the wiring cost above: the weights do not
    // change inside a generation, so neither does the tax; recomputing it per tick
    // would be 18 432 reads × 48 beings × 20 000 ticks for a constant.
    //
    // Why per FAMILY and not per weight — the mechanism, not the intention. E-REG1
    // taxed the mean of 18 432 terms, whose inter-individual variance the CLT
    // drives to zero: the measured spread was 0.2491 vs 0.2493 against a chance
    // value of 0.25, i.e. a constant tax, and a constant tax does not select (same
    // shape as the Landauer control). Here the unit is a family: zeroing the
    // peripheral family removes its whole term, `DOSE * 16/192`, which is a
    // difference a genome can actually own.
    //
    // The tail (top-K per family, K = `--sensor-cost-k`) rather than the family
    // mean, for the same reason E-REG1b moved to a tail: the mean over a family is
    // again an average that concentrates, while the strongest few columns are where
    // genomes differ.
    //
    // `m_i` (mean |w| over the whole layer) is the DC normaliser: without it,
    // shrinking every weight uniformly would cut the tax without pruning anything —
    // the "normalise the DC gain" lesson, in its cheapest possible disguise.
    {
        let dose = SENSOR_COST.load(Ordering::Relaxed);
        if dose > 0.0 {
            use universe::config::iara::brain::{L1_NEURONS, SENSORY_WAVE_SIZE};
            use universe::perception::channels::CHANNEL_FAMILIES;
            let k_tail = SENSOR_COST_K.load(Ordering::Relaxed).max(1) as usize;
            let cap_u = SENSOR_COST_CAP.load(Ordering::Relaxed).max(1e-3);
            // a_F for every being: the top-K mean of the normalised column sums of
            // the family.
            let a_por_ser: Vec<Vec<f32>> = genomes
                .iter()
                .map(|g| {
                    let total: f32 = (0..L1_NEURONS * SENSORY_WAVE_SIZE)
                        .map(|w| (g.l1[w] as f32).abs())
                        .sum();
                    let m_i = (total / (L1_NEURONS * SENSORY_WAVE_SIZE) as f32).max(1e-6);
                    let col: Vec<f32> = (0..SENSORY_WAVE_SIZE)
                        .map(|c| {
                            let s: f32 = (0..L1_NEURONS)
                                .map(|j| (g.l1[j * SENSORY_WAVE_SIZE + c] as f32).abs())
                                .sum();
                            s / (L1_NEURONS as f32 * m_i)
                        })
                        .collect();
                    CHANNEL_FAMILIES
                        .iter()
                        .map(|&(_, lo, hi)| {
                            let mut v: Vec<f32> = col[lo..hi].to_vec();
                            v.sort_by(|a, b| b.total_cmp(a));
                            let k = k_tail.min(v.len());
                            v[..k].iter().sum::<f32>() / k as f32
                        })
                        .collect()
                })
                .collect();
            // Freeze the reference on the first generation the flag is on. Floor
            // eps = 0.05 so a family the population already ignores cannot make
            // `a_F / ref_F` explode (that is what the cap is the second guard for).
            if ref_familias.is_empty() && !a_por_ser.is_empty() {
                *ref_familias = (0..CHANNEL_FAMILIES.len())
                    .map(|f| {
                        let mut col: Vec<f32> = a_por_ser.iter().map(|a| a[f]).collect();
                        col.sort_by(|a, b| a.total_cmp(b));
                        col[col.len() / 2].max(0.05)
                    })
                    .collect();
                println!(
                    "  [sensor] reference FROZEN at gen {gen_abs} (population median per \
                     family): {}",
                    CHANNEL_FAMILIES
                        .iter()
                        .zip(ref_familias.iter())
                        .map(|(&(nome, _, _), r)| format!("{nome}={r:.2}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            ctx.sensor_cost = a_por_ser
                .iter()
                .map(|a| {
                    let mut c = 0.0f32;
                    for (f, &(_, lo, hi)) in CHANNEL_FAMILIES.iter().enumerate() {
                        let u = (a[f] / ref_familias[f]).min(cap_u);
                        c += ((hi - lo) as f32 / SENSORY_WAVE_SIZE as f32) * u;
                    }
                    dose * c
                })
                .collect();
        } else {
            ctx.sensor_cost.clear();
        }
    }
    EnginesOfGen { engines }
}

/// Regional neuromodulation, hippocampus genes, fly selection, engines / τ / sensors / neuron
/// metadata to the GPU, the L1 firing estimate, and the reset of every recurrent state.
pub(crate) fn to_gpu(cli: &mut Cli, su_fly: &mut FlyPlan, su_bench: &mut BenchPlan, su_ctx: &mut GpuSetup, su_pop: &mut Population, g_track: &mut TrackOfGen, g_engines: &mut EnginesOfGen, generation_idx: usize) {
    let Cli { ecology_on, evolving_body, fly_log_every, lifetime_flags, n_seres, n_ticks, organism_taxi, sem_periodo_neuronal, .. } = *cli;
    let FlyPlan { ref fly_map, .. } = *su_fly;
    let BenchPlan { ref mut bench, ref liquid_bypass_mask, .. } = *su_bench;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { ref mut genomes, .. } = *su_pop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let EnginesOfGen { ref engines, .. } = *g_engines;
    if NEUROMOD_REGIOES.load(Ordering::Relaxed) {
        ctx.gates_w = genomes
            .iter()
            .flat_map(|g| g.gates_w.iter().copied())
            .collect();
    }
    // C1 — hippocampus: genes flattened once per generation (same lifetime and same
    // reason as `gates_w`), and the 24 slots per being REBUILT, not carried. A new
    // generation is a new life: memory crossing the boundary is the same family of
    // bug as `buf_cfc` inheriting the parent's CfC state, which made the champion's
    // re-evaluation non-deterministic (see this binary's CLAUDE.md, "Recurrent state
    // crosses the generation boundary unless it is reset").
    if hippocampus_on() {
        ctx.hip_genes = genomes.iter().flat_map(|g| g.hip.iter().copied()).collect();
        ctx.hip_mem =
            vec![universe::gpu::hippocampus::SectorMemory::new(); genomes.len().max(n_seres)];
    }
    // FLY MAP: the selection is the only part of this subsystem that changes between
    // generations, and it changes exactly once — same lifetime and same reason as
    // `gates_w` and `hip_genes` above. The state is reset with it: a child inheriting
    // its parent's membrane potentials would make the champion's re-evaluation
    // non-deterministic, which is the bug this binary already paid for with `buf_cfc`.
    if let (Some(fly), Some(l)) = (ctx.fly.as_ref(), universe::fly_map::layout()) {
        let blocks: Vec<&[f32]> = genomes.iter().map(|g| g.fly.as_slice()).collect();
        let mut sel = universe::fly_map::pack_selection(&blocks, l, n_seres);
        // `--fly-readout reflex` (docs/FLY-MAP-BRAIN.md "Reflex readout"): overrides
        // the PACKED `out_pair` with the map's own reflex block, for every being,
        // every generation — `genomes[i].fly` itself (the `Vec<f32>` blocks
        // `pack_selection` just read) is never touched, only this copy.
        if universe::fly_map::readout_reflex_on() {
            if let Some(reflex_out) = fly_map.as_ref().and_then(|m| m.reflex_out) {
                universe::fly_map::apply_reflex_readout(&mut sel, reflex_out);
            }
        }
        fly.upload_selection(&sel, n_seres);
        fly.reset_state();
        if fly_log_every > 0 && gen_abs % fly_log_every == 0 && !genomes.is_empty() {
            log_fly_elite(gen_abs, &genomes[0].fly, l);
        }
    }
    if let (Some(fly), Some(l)) = (ctx.fly_spiking.as_ref(), universe::fly_map::layout()) {
        let blocks: Vec<&[f32]> = genomes.iter().map(|g| g.fly.as_slice()).collect();
        let mut sel = universe::fly_map::pack_selection(&blocks, l, n_seres);
        if universe::fly_map::readout_reflex_on() {
            if let Some(reflex_out) = fly_map.as_ref().and_then(|m| m.reflex_out) {
                universe::fly_map::apply_reflex_readout(&mut sel, reflex_out);
            }
        }
        fly.upload_selection(&sel, n_seres);
        fly.reset_state();
        if fly_log_every > 0 && gen_abs % fly_log_every == 0 && !genomes.is_empty() {
            log_fly_elite(gen_abs, &genomes[0].fly, l);
        }
    }
    ctx.upload_engines(&engines);
    // Banco de τ: vai separado porque τ vive no genoma, não no `SovereignEngine`.
    // Uma vez por geração, como os pesos — τ é herdado e fixo na vida do ser.
    let bench_bypass = bench.as_ref().and_then(|b| b.bypass_mask(generation_idx));
    if let Some(mask) = bench_bypass.as_ref().or(liquid_bypass_mask.as_ref()) {
        let mut taus = Genome::pack_taus(&genomes);
        ghost_bench::apply_liquid_bypass(&mut taus, mask);
        ctx.brain.upload_tau(&taus, n_seres);
    } else {
        ctx.brain.upload_tau(&Genome::pack_taus(&genomes), n_seres);
    }
    ctx.brain.upload_lifetime(
        &genomes.iter().map(|g| g.lifetime).collect::<Vec<_>>(),
        lifetime_flags,
    );
    if organism_taxi || ecology_on || evolving_body || lifetime_flags != 0 {
        ctx.per_being_heads = genomes.iter().map(|g| g.kan_knots).collect();
    }
    // Banco de sensores (FASE SENSORES, degrau 1): mesmo motivo do τ — vive no
    // genoma, sobe uma vez por geração para o pipeline ESPACIAL de percepção.
    // Com `SENSORS_EVOLVE_ON` no padrão (desligado), todo genoma tem
    // `SENSOR_DEFAULTS` e este upload sobe os hardcodes de hoje — equivalente a
    // nunca chamar o upload, só documenta a fonte única.
    ctx.upload_sensors(&Genome::pack_sensors(&genomes), n_seres);
    // P1.7 (cérebro assíncrono) — metadados por neurônio (alfa/período/limiar/
    // ativação): mesmo motivo do τ/sensores, uma vez por geração.
    ctx.brain
        .upload_neuron_meta(&Genome::pack_neuron_meta(&genomes), n_seres);
    if let Some(m) = ctx.modular.as_ref() {
        let brains: Vec<&universe::gpu::modular::ModularBrain> = genomes
            .iter()
            .map(|g| g.modular.as_ref().expect("modular genome"))
            .collect();
        if let Err(e) = m.upload(&brains) {
            eprintln!("[ERROR] modular upload: {e}");
            crate::batch::exit(1);
        }
    }

    // ── P1.7, mecanismo 2 — quantos neurônios de L1 disparam por tick ──────
    //
    // Requisito da tarefa: reportar quantos neurônios EFETIVAMENTE recalculam
    // por tick (média e desvio), com a honestidade de que isto é REPRESENTAÇÃO,
    // não velocidade — ver `simulate_l1_fire_counts`. Simulado em CPU pura (sem
    // GPU, sem readback): o período de cada neurônio já está conhecido antes do
    // tick 0 rodar. Janela de 840 ticks = MMC(1..8), cobre um ciclo completo dos
    // períodos possíveis (1..8, clamp de `evolve()`) independente de onde a
    // amostragem começaria dentro da corrida de verdade.
    if !sem_periodo_neuronal && !organism_taxi {
        let periods_flat: Vec<f32> = genomes
            .iter()
            .flat_map(|g| g.neuron_period_l1.iter().copied())
            .collect();
        let janela = n_ticks.min(840).max(1);
        let (media_disp, desvio_disp) =
            universe::gpu::evolution::simulate_l1_fire_counts(&periods_flat, n_seres, janela);
        let total_neuronios = (n_seres * universe::gpu::evolution::N_L1_NEURONS) as f64;
        println!(
            "  [periodo] neurônios de L1 disparando/tick: {:.1} ± {:.1} de {:.0} ({:.1}%) \
             · janela simulada {} ticks (REPRESENTAÇÃO, não velocidade — GPU roda todas as threads de qualquer forma)",
            media_disp,
            desvio_disp,
            total_neuronios,
            100.0 * media_disp / total_neuronios.max(1.0),
            janela
        );
    }

    // ── Reseta CfC entre gerações ──────────────────────────────────────────
    // reset_cfc() reseta só percept_cfc (percepção visual).
    // CORREÇÃO (2026-08-11): buf_cfc (estado recorrente, 97 f32 por ser) e
    // buf_fatigue (fadiga adaptativa, 192 f32 por ser) residem na GPU e nunca eram
    // zerados entre gerações — o filho herdava o estado CfC do pai em silêncio.
    // Isso torna a reavaliação do campeão não-determinística: o elite na gen N+1
    // começa com o estado CfC acumulado da gen N, não com zeros.
    ctx.reset_cfc(n_seres);
    for i in 0..n_seres {
        ctx.brain.reset_cfc(i);
    }
    // Mesma família: `last_intents` (decisão cacheada p/ ticks em que o cérebro
    // não dispara) e `brain_tick` atravessavam a fronteira de geração — os
    // primeiros ticks da gen nova reusavam a ÚLTIMA decisão da gen anterior
    // (achado da bateria de validação P1.9).
    ctx.last_intents.clear();
    ctx.brain_tick = 0;

}

