//! Slow-brain usefulness report and the `--activation` / `--regions` report (L1/L2 statistics,
//! contextual sparsity, track regions x activation, runtime alarms). Moved verbatim (modsplit step 8).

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

/// Does the slow brain deserve to exist? (slow samples report).
pub(crate) fn slow_report(su_ctx: &mut GpuSetup, g_stats: &mut StatsOfGen) {
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let StatsOfGen { .. } = *g_stats;
    // ── O lento merece existir? ────────────────────────────────────────────
    // Razão de participação das três saídas: perto de 3 = três decisões distintas;
    // perto de 1 = um canal usando três nomes, e crescer o órgão seria só espaço.
    if !ctx.slow_samples.is_empty() {
        let samples = std::mem::take(&mut ctx.slow_samples);
        let pr = universe::math::linalg::participation_ratio(&samples);
        let amp: Vec<f32> = (0..3)
            .map(|k| {
                let mx = samples.iter().map(|r| r[k]).fold(f32::MIN, f32::max);
                let mn = samples.iter().map(|r| r[k]).fold(f32::MAX, f32::min);
                mx - mn
            })
            .collect();
        match pr {
            Some(v) => println!(
                "  [lento] PR={:.2}/3 ({:.0}% da capacidade) | amplitude {:.3} {:.3} {:.3} | n={}",
                v,
                100.0 * v / 3.0,
                amp[0],
                amp[1],
                amp[2],
                samples.len()
            ),
            None => println!("  [lento] samples insuficientes (n={})", samples.len()),
        }
    }

}

/// `--activation` report: L1/L2 statistics and alarms, contextual sparsity, regions x activation,
/// panel layers, policy entropy, NaN beings.
pub(crate) fn activation_report(cli: &mut Cli, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, g_fit: &mut FitnessOfGen, g_sel: &mut SelectionOfGen, g_stats: &mut StatsOfGen, g_best: &mut BestOfGen) {
    let Cli { .. } = *cli;
    let GpuSetup { .. } = *su_ctx;
    let LadderAndRecorders { .. } = *su_rec;
    let Population { .. } = *su_pop;
    let FitnessOfGen { .. } = *g_fit;
    let SelectionOfGen { .. } = *g_sel;
    let StatsOfGen { .. } = *g_stats;
    let BestOfGen { .. } = *g_best;
    // ── Ativação L1/L2 + guardas de runtime (E4, `--ativacao`) ─────────────
    //
    // `std::mem::take` limpa `ctx.l1_samples`/`l2_samples`/`policy_samples`/
    // `nan_seres` no ato de consumir — mesmo padrão de `slow_samples` acima:
    // sem isso as amostras se acumulariam sem limite numa bateria longa
    // (risco R6 do REFACTOR_PLAN.md), e o relatório passaria a misturar
    // gerações diferentes em vez de mostrar só a que acabou de rodar.
    if ATIVACAO_ON.load(Ordering::Relaxed) {
        activation_body(cli, su_ctx, su_rec, su_pop, g_fit, g_sel, g_stats, g_best);
    }

}

/// The `--activation` report itself (body of `if ATIVACAO_ON` in `activation_report`).
pub(crate) fn activation_body(cli: &mut Cli, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, g_fit: &mut FitnessOfGen, g_sel: &mut SelectionOfGen, g_stats: &mut StatsOfGen, g_best: &mut BestOfGen) {
    let tk_activation_stats = generation::activation::activation_stats(cli, su_ctx, su_rec, su_pop, g_fit, g_sel, g_best);
    let Cli { regioes_on, .. } = *cli;
    let GpuSetup { ref painel, .. } = *su_ctx;
    let LadderAndRecorders { .. } = *su_rec;
    let Population { .. } = *su_pop;
    let FitnessOfGen { .. } = *g_fit;
    let SelectionOfGen { .. } = *g_sel;
    let StatsOfGen { .. } = *g_stats;
    let BestOfGen { .. } = *g_best;
    let generation::activation::ActivationStats { l1, l1_alarms, l1_stats, l2, l2_alarms, l2_stats, nan_seres, regiao_l1, regiao_l2, .. } = tk_activation_stats;
    // ── REGIÕES DA PISTA × ATIVAÇÃO (`--regioes`, src/analysis/regioes.rs) ──
    //
    // Leonardo: "o cérebro vai trabalhar em dimensões, neurônios e partes
    // diferentes conforme ele está na pista, e isso precisa ser medido."
    // Nunca cruzamos ativação com POSIÇÃO — isto cruza as MESMAS amostras
    // `l1`/`l2` de cima com o contexto físico que `ctx.tick()` grava em
    // lockstep (`regiao_l1`/`regiao_l2`): curvatura local, velocidade,
    // distância à parede.
    if regioes_on {
        use universe::analysis::regioes;
        // Limiares SEMPRE reportados (armadilha nº1 do protocolo de
        // `contextual.rs`: nada aqui zera exatamente, o número depende da
        // escolha). `LIMIAR_ATIVACAO_COESAO` reusa o mesmo valor do bloco
        // `[contextual]` acima para a coesão ser comparável ao E3 geral.
        const LIMIAR_CURVA: f32 = 0.02; // 1/m — raio < 50 m conta como "curva"
        const LIMIAR_ESPECIALIZACAO: f32 = 0.30;
        const LIMIAR_ATIVACAO_COESAO: f32 = 0.05;

        for (nome, amostras, contexto) in [("L1", &l1, &regiao_l1), ("L2", &l2, &regiao_l2)]
        {
            match regioes::analisar(
                nome,
                amostras,
                contexto,
                LIMIAR_CURVA,
                LIMIAR_ESPECIALIZACAO,
                LIMIAR_ATIVACAO_COESAO,
            ) {
                Some(r) => {
                    println!(
                        "  [regioes:{}] limiar_curva={:.3} 1/m · amostras reta={} curva={}",
                        nome, r.limiar_curva, r.n_reta, r.n_curva
                    );
                    println!(
                        "  [regioes:{}] especializacao >= {:.2}: {}/{} neuronios · idx {:?}",
                        nome,
                        r.limiar_especializacao,
                        r.indices_especializados.len(),
                        r.por_neuronio.len(),
                        r.indices_especializados
                    );
                    let mut ord = r.por_neuronio.clone();
                    ord.sort_by(|a, b| {
                        b.indice_especializacao
                            .partial_cmp(&a.indice_especializacao)
                            .unwrap()
                    });
                    let top: Vec<String> = ord.iter().take(5).map(|e| format!(
                        "#{}(idx={:.2} corr_curva={:+.2} corr_vel={:+.2} corr_parede={:+.2})",
                        e.indice, e.indice_especializacao, e.correlacao_curvatura,
                        e.correlacao_velocidade, e.correlacao_dist_parede)).collect();
                    println!("  [regioes:{}] top especializados: {}", nome, top.join(" "));
                    match &r.coesao {
                        Some(co) => println!(
                            "  [regioes:{}] coesao dos especializados: co-ativacao {:.3} vs independente {:.3} · excesso {:+.3}",
                            nome, co.coativacao_media, co.esperado_independente, co.excesso
                        ),
                        None => println!(
                            "  [regioes:{}] coesao: N/A (menos de 2 especializados ou menos de 2 amostras de curva)",
                            nome
                        ),
                    }
                }
                None => println!(
                    "  [regioes:{}] sem dados (amostras={} contexto={} — desalinhado ou vazio)",
                    nome,
                    amostras.len(),
                    contexto.len()
                ),
            }
        }
    }

    // Acumula para o painel (E5, `--painel`) enquanto imprime — mesmos números,
    // um destino a mais. `painel_layers`/`painel_alarms` só são consumidos se
    // `painel` for `Some`; construir sempre é barato (poucas dezenas de floats).
    let mut painel_layers: Vec<painel::LayerSnapshot> = Vec::with_capacity(2);
    let mut painel_alarms: Vec<String> = Vec::new();

    // Ultimo instante de cada camada: `l1`/`l2` sao [amostra][neuronio] achatados,
    // entao a ultima fatia de tamanho N e o estado no fim da geracao. E o "agora"
    // que o painel anima; os agregados ao lado contam a historia.
    let mut ultima_amostra_camada: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    // `l1`/`l2` sao Vec<Vec<f32>>: uma linha por amostra, uma coluna por neuronio.
    for (nome, buf) in [("L1", &l1), ("L2", &l2)] {
        if let Some(ultima) = buf.last() {
            ultima_amostra_camada.insert(nome.to_string(), ultima.clone());
        }
    }

    for (stats, alarms) in [(&l1_stats, &l1_alarms), (&l2_stats, &l2_alarms)] {
        universe::analysis::activation::print_stats_report(stats, alarms);
        let n_neurons = stats.neurons.len().max(1);
        let dead_pct: f32 =
            stats.neurons.iter().map(|s| s.dead_pct).sum::<f32>() / n_neurons as f32;
        let saturad_pct: f32 =
            stats.neurons.iter().map(|s| s.saturated_pct).sum::<f32>() / n_neurons as f32;
        let snr_pct: f32 =
            stats.neurons.iter().map(|s| s.snr_i8).sum::<f32>() / n_neurons as f32;
        println!(
            "  [ativacao:{}] amostras={} dead_pct={:.1}% saturad_pct={:.1}% \
             raio_espectral={} rank_efetivo={} alarmes={}",
            stats.layer_name,
            stats.n_samples,
            dead_pct,
            saturad_pct,
            stats
                .spectral_radius
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "n/a".into()),
            stats
                .effective_rank
                .map(|k| format!("{k}/{n_neurons}"))
                .unwrap_or_else(|| "n/a (pesos nao entregues)".into()),
            alarms.len(),
        );
        if painel.is_some() {
            painel_layers.push(painel::LayerSnapshot {
                name: stats.layer_name.clone(),
                dead_pct,
                saturated_pct: saturad_pct,
                // Painel usa 0/0 como sentinela de "nao medido"; o rotulo textual
                // fica no relatorio de texto, que e onde a leitura humana acontece.
                spectral_radius: stats.spectral_radius.unwrap_or(0.0),
                effective_rank: stats.effective_rank.unwrap_or(0),
                snr_i8: snr_pct,
                histogram: stats.histogram.clone(),
                // Ativacao viva: `live` e o ultimo valor amostrado de cada
                // neuronio (o "agora" da camada); `mean_per_neuron` e a media da
                // geracao (o "sempre"). Ver os dois lado a lado distingue neuronio
                // que RESPONDE a pista de neuronio que so tem vies alto.
                live: ultima_amostra_camada
                    .get(&stats.layer_name)
                    .cloned()
                    .unwrap_or_default(),
                mean_per_neuron: stats.neurons.iter().map(|n| n.mean).collect(),
            });
            for a in alarms {
                painel_alarms.push(format!(
                    "{}: {:?} valor={:.2} limiar={:.2}",
                    a.layer, a.kind, a.value, a.threshold
                ));
            }
        }
    }
    if let Some(pe) = l2_stats.policy_entropy {
        println!(
            "  [ativacao:L2] entropia_politica={:.3} nats (limiar {:.2}) · ser 0 = campeão herdado",
            pe,
            universe::math::thresholds::POLICY_ENTROPY_MIN,
        );
    }
    if !nan_seres.is_empty() {
        println!(
            "  [ativacao] ALARME: NaN/Inf detectado no estado L1 de {} ser(es) nesta geração",
            nan_seres.len(),
        );
        if painel.is_some() {
            painel_alarms.push(format!(
                "NaN/Inf detectado no estado L1 de {} ser(es) nesta geração",
                nan_seres.len()
            ));
        }
    }
    if let Some(p) = &painel {
        p.update_activation(painel_layers, painel_alarms);
    }
}

/// What `activation_stats` hands to the rest of the run.
pub(crate) struct ActivationStats {
    pub(crate) l1: Vec<Vec<f32>>,
    pub(crate) l1_alarms: Vec<universe::analysis::activation::ActivationAlarm>,
    pub(crate) l1_stats: universe::analysis::activation::LayerStats,
    pub(crate) l2: Vec<Vec<f32>>,
    pub(crate) l2_alarms: Vec<universe::analysis::activation::ActivationAlarm>,
    pub(crate) l2_stats: universe::analysis::activation::LayerStats,
    pub(crate) nan_seres: std::collections::HashSet<usize>,
    pub(crate) regiao_l1: Vec<universe::analysis::regioes::ContextoAmostra>,
    pub(crate) regiao_l2: Vec<universe::analysis::regioes::ContextoAmostra>,
}

/// Takes the activation samples out of the GPU context, computes the L1/L2 statistics and alarms of
/// the best genome, and prints the contextual-sparsity report (E1-E4).
pub(crate) fn activation_stats(cli: &mut Cli, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, g_fit: &mut FitnessOfGen, g_sel: &mut SelectionOfGen, g_best: &mut BestOfGen) -> ActivationStats {
    let Cli { n_seres, .. } = *cli;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref mut elite_fitness_anterior, .. } = *su_rec;
    let Population { ref mut genomes, .. } = *su_pop;
    let FitnessOfGen { ref fitness, .. } = *g_fit;
    let SelectionOfGen { ref selection_fitness, .. } = *g_sel;
    let BestOfGen { best_idx, .. } = *g_best;
    let l1 = std::mem::take(&mut ctx.l1_samples);
    let l2 = std::mem::take(&mut ctx.l2_samples);
    let policy = std::mem::take(&mut ctx.policy_samples);
    let nan_seres = std::mem::take(&mut ctx.nan_seres);
    // Contexto físico alinhado 1:1 a `l1`/`l2` (`--regioes`) — ver doc de
    // `regiao_l1`/`regiao_l2` em context.rs. Sempre tomado aqui (mesmo sem
    // `--regioes`) para não vazar amostra entre gerações, mesmo raciocínio
    // do `mem::take` das linhas acima.
    let regiao_l1 = std::mem::take(&mut ctx.regiao_l1);
    let regiao_l2 = std::mem::take(&mut ctx.regiao_l2);

    // Pesos de L1 do CAMPEÃO desta geração (`best_idx`, calculado acima a
    // partir da fitness) — mesma fonte que o bloco `[tau]` logo abaixo usa
    // para `campeao.tau`. Só CPU: `Genome::l1` já está em memória, sem
    // readback de GPU nenhum.
    let l1_w = &genomes[best_idx].l1;

    use universe::analysis::activation::collect_activation_stats;
    use universe::config::iara::brain::{L1_NEURONS, L2_NEURONS};

    let (l1_stats, l1_alarms) =
        collect_activation_stats("L1", &l1, Some(l1_w), L1_NEURONS, None);
    let (l2_stats, l2_alarms) =
        collect_activation_stats("L2", &l2, None, L2_NEURONS, Some(&policy));

    // ── ESPARSIDADE CONTEXTUAL (E1-E4 do protocolo) ────────────────────
    //
    // Pergunta diferente da de cima: `[ativacao]` mede a SAÚDE da camada (morto,
    // saturado, ganho); isto mede QUEM dispara para QUAL situação. A distinção
    // importa porque a esparsidade ESTÁTICA (quais neurônios são globalmente
    // importantes) esta refutada — com os 8 "mais importantes" de 128 o
    // desempenho fica pior que o baseline, e a nossa atencao por canal ja media
    // uniforme (0,52-0,66%). O que existe e a esparsidade CONTEXTUAL.
    //
    // Limiar sempre impresso: `tanh` nao zera exatamente, entao o numero depende
    // da escolha, e escolha que muda resultado tem de aparecer no relatorio.
    {
        use universe::analysis::contextual as ctx;
        const LIMIAR: f32 = 0.05;
        // Entradas da Lei do Garimpo. `ganho` = quanto o melhor da geracao
        // superou o melhor da anterior; `disp` = desvio da fitness na populacao,
        // que e a escala do ruido contra a qual o ganho e comparado.
        let ganho_fitness_geracao: Option<f32> =
            elite_fitness_anterior.map(|ant| (selection_fitness[0] - ant).max(0.0) as f32);
        let disp_fitness: f32 = {
            let vals: Vec<f32> = fitness.iter().map(|f| *f as f32).collect();
            universe::math::stats::std_dev(&vals)
        };
        for (nome, amostras) in [("L1", &l1), ("L2", &l2)] {
            if amostras.len() < 2 {
                continue;
            }
            let e = ctx::esparsidade(nome, amostras, LIMIAR);
            let p = ctx::persistencia(nome, amostras, LIMIAR, 37);
            let q = ctx::quente_frio(nome, amostras, LIMIAR);
            println!(
                "  [contextual:{}] limiar={:.2} · ativos {:.1}%±{:.1} · saturado {:.1}%",
                nome,
                LIMIAR,
                e.fracao_ativa_media * 100.0,
                e.fracao_ativa_sigma * 100.0,
                e.saturacao_media * 100.0
            );
            println!(
                "  [contextual:{}] persistencia {:.1}% · baseline {:.1}% · ganho {:+.1} pts · churn {:.1}%",
                nome,
                p.persistencia * 100.0,
                p.baseline_aleatorio * 100.0,
                p.ganho_temporal * 100.0,
                p.churn * 100.0
            );
            println!(
                "  [contextual:{}] {} neuronios cobrem 80% das ativacoes · {} nunca · {} sempre",
                nome, q.neuronios_para_80pct, q.nunca_ativos, q.sempre_ativos
            );
            // Armadilha nº 1 do protocolo: `tanh` nao zera, entao "ativo" e uma
            // escolha de limiar. A curva mostra se a conclusao sobrevive a ela.
            let sens = ctx::sensibilidade_ao_limiar(amostras, &[0.01, 0.05, 0.2, 0.5, 0.9]);
            let curva: Vec<String> = sens
                .iter()
                .map(|(l, f)| format!("{l:.2}→{:.0}%", f * 100.0))
                .collect();
            println!(
                "  [contextual:{}] sensibilidade ao limiar: {}",
                nome,
                curva.join(" · ")
            );

            // E3 — co-ativacao. E a base EMPIRICA para dividir o cerebro em
            // regioes: os grupos tem de sair de neuronios que disparam juntos,
            // nao de caixas desenhadas a priori. Excesso ~0 significa que cada
            // neuronio decide sozinho — sem estrutura de grupo, nao ha regiao a
            // separar (foi o que pesos aleatorios deram no protocolo: -0,1%).
            let co = ctx::coativacao(nome, amostras, LIMIAR, 5);
            println!(
                "  [contextual:{}] co-ativacao {:.3} vs independente {:.3} · excesso {:+.3}",
                nome, co.coativacao_media, co.esperado_independente, co.excesso
            );
            if !co.pares_fortes.is_empty() {
                let ps: Vec<String> = co
                    .pares_fortes
                    .iter()
                    .map(|(i, j, e)| format!("({i},{j}){e:+.2}"))
                    .collect();
                println!(
                    "  [contextual:{}] pares mais acoplados: {}",
                    nome,
                    ps.join(" ")
                );
            }

            // CAPACIDADE — quanto espaco este cerebro realmente USA.
            //
            // Leonardo: "podemos avaliar o quanto de espaco eles realmente
            // precisam, e se o modelo ficar com pouco espaco a gente vai
            // aumentando". `participation_ratio` responde isso a partir das
            // ativacoes reais: PR = (Σλ)²/Σλ² sobre o espectro da covariancia.
            // PR perto de N = usa todas as dimensoes (saturado, pede crescer);
            // PR << N = ha capacidade ociosa, crescer nao ajudaria.
            let n_neur = amostras[0].len();
            if let Some(pr) = universe::math::linalg::participation_ratio(amostras) {
                println!(
                    "  [contextual:{}] capacidade: PR {:.1}/{} ({:.0}% das dimensoes em uso)",
                    nome,
                    pr,
                    n_neur,
                    100.0 * pr / n_neur as f32
                );

                // LEI DO GARIMPO — crescer o cerebro se justifica AGORA?
                //
                // Leonardo: "o modelo vai chegar em um maximo e vamos precisar
                // dessa evolucao". O veredito precisa de DUAS condicoes, e por
                // isso a funcao existia mas nunca foi chamada — faltava plugar:
                //
                //  (A) capacidade SATURADA (PR encostando na largura): se ha
                //      dimensao ociosa, crescer so adiciona peso morto;
                //  (B) o ganho de fitness exceder o limiar de ruido de busca,
                //      sigma*sqrt(2*ln M) com M = numero de alternativas testadas
                //      (a populacao). Sem isso, "melhorou" e o melhor de M sorteios,
                //      nao competencia — o mesmo erro que o Deflated Sharpe corrige
                //      em financas.
                //
                // Um veredito por camada, porque cada uma satura no seu tempo.
                let ganho = ganho_fitness_geracao.unwrap_or(0.0);
                let v = universe::brain_capacity::growth_verdict(
                    amostras,
                    n_neur,
                    0.80,
                    ganho,
                    disp_fitness,
                    n_seres,
                );
                let (rotulo, acao) = match v {
                    universe::brain_capacity::Verdict::Grow => (
                        "CRESCER",
                        "capacidade saturada e ganho acima do ruido de busca",
                    ),
                    universe::brain_capacity::Verdict::WastedSpace => (
                        "nao crescer",
                        "ha dimensoes ociosas — crescer desperdicaria",
                    ),
                    universe::brain_capacity::Verdict::GainNotReal => (
                        "nao crescer",
                        "saturada, mas o ganho nao passa do limiar do Garimpo",
                    ),
                    universe::brain_capacity::Verdict::InsufficientData => (
                        "indefinido",
                        "amostras insuficientes para estimar a covariancia",
                    ),
                };
                println!("  [garimpo:{}] {} — {}", nome, rotulo, acao);
            }
        }
    }

    ActivationStats { l1, l1_alarms, l1_stats, l2, l2_alarms, l2_stats, nan_seres, regiao_l1, regiao_l2 }
}

