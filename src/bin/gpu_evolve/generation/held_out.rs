//! τ-bank report and the held-out evaluation of the generation (measurement only: selection never
//! sees it). Moved verbatim (modsplit step 8).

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

/// τ-bank report, held-out evaluation, elite fitness memory and the history push.
pub(crate) fn tau_and_held_out(cli: &mut Cli, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_pop: &mut Population, su_loop: &mut LoopState, g_track: &mut TrackOfGen, g_states: &mut StatesOfGen, g_fit: &mut FitnessOfGen, g_sel: &mut SelectionOfGen, g_stats: StatsOfGen, g_best: &mut BestOfGen) {
    let Cli { auditar_visao, evolving_body, held_out_cada, impact_cost, ref modo_fitness, n_seres, organism_taxi, pista_held_out, same_start, track_width, wall_cost, .. } = *cli;
    let FirstWorld { ref mut world, .. } = *su_world;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref mut elite_fitness_anterior, ref mut elite_fitness_anterior_pista, .. } = *su_rec;
    let Population { ref mut genomes, .. } = *su_pop;
    let LoopState { held_out_rules, ref mut hist_results, kan_knots_global, .. } = *su_loop;
    let TrackOfGen { gen_abs, seed_gen, .. } = *g_track;
    let StatesOfGen { ref states, .. } = *g_states;
    let FitnessOfGen { ref fitness, n_ticks, .. } = *g_fit;
    let SelectionOfGen { ref selection_fitness, .. } = *g_sel;
    let StatsOfGen { r, .. } = g_stats;
    let BestOfGen { best_idx, .. } = *g_best;
    // ── Banco de τ ────────────────────────────────────────────────────────
    //
    // A pergunta que esta linha responde não é "τ está ligado?", é "a SELEÇÃO quer
    // τ variado?". Se a dispersão do campeão encolher geração após geração, a
    // população está convergindo para um τ só e a heterogeneidade não paga aqui —
    // resultado negativo legítimo, e barato de ver. Se crescer, paga.
    //
    // Reporta em SEGUNDOS (τ = 1/d) porque é a grandeza com significado físico:
    // dá para comparar direto com o tempo que o ser leva para atravessar a curva.
    //
    // Reads `effective_tau()`, not `tau`: under `--tau-bank log-fixed`/`spectral`
    // the raw genes are no longer what the GPU sees, and printing them would answer
    // a question nobody asked — the dispersion that matters is the one the CfC runs
    // with. Under `livre` the two are the same vector, so the line is unchanged.
    {
        let campeao = &genomes[best_idx];
        let mut taus: Vec<f32> = campeao.effective_tau().iter().map(|&d| 1.0 / d).collect();
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p10 = taus[taus.len() / 10];
        let p50 = taus[taus.len() / 2];
        let p90 = taus[taus.len() * 9 / 10];
        // Dispersão da população inteira, não só do campeão: um elite com τ espalhado
        // dentro de uma população uniforme seria sorte, não seleção.
        let disp_pop: f32 = genomes
            .iter()
            .map(|g| {
                let mut t: Vec<f32> = g.effective_tau().iter().map(|&d| 1.0 / d).collect();
                t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                t[t.len() * 9 / 10] / t[t.len() / 10].max(1e-6)
            })
            .sum::<f32>()
            / genomes.len() as f32;
        println!(
            "  [tau] campeão τ p10 {:.3}s · mediana {:.3}s · p90 {:.3}s (espalha {:.1}×) | população {:.1}×",
            p10,
            p50,
            p90,
            p90 / p10.max(1e-6),
            disp_pop
        );
        // The mode goes on its own line instead of into the format string above, so
        // `free` prints byte-identically to every run that predates `--tau-bank`
        // (the exact format quoted in docs/CHAMPION_RELOAD.md:50-51 included).
        let bank_mode = tau_bank_mode();
        if bank_mode != universe::tau_bank::TauBankMode::Free {
            println!(
                "  [tau] the numbers above are the EFFECTIVE bank of --tau-bank {} — {}",
                bank_mode.as_flag(),
                bank_mode.describe()
            );
        }
    }

    // ── Held-out (P1) ───────────────────────────────────────────────────────
    //
    // Roda DEPOIS de todo relatório desta geração que consome
    // `ctx.l1_samples`/`l2_samples`/`slow_samples`/`policy_samples`/`nan_seres`
    // (blocos `[lento]` e `[ativacao:*]` acima, que já fizeram `mem::take`) —
    // colocar antes contaminaria o relatório de ativação DESTA geração com
    // ticks da pista reservada. E roda ANTES de `evolve()` logo abaixo — item 4
    // da TAREFA: a seleção nunca vê este número (ver doc de `avaliar_held_out`
    // para o porquê).
    if let Some(ho_seed) = pista_held_out {
        if gen_abs % held_out_cada == 0 {
            // P1.8, achado "avaliar_held_out contamina AUDIT_ACUM": `ctx.tick()`
            // acumula em AUDIT_ACUM (context.rs, gate `AUDITAR`) sempre que a flag
            // está ligada — sem distinguir se o tick veio do laço de treino ou
            // daqui. Desliga a flag SÓ durante os ticks do held-out (pista
            // diferente da de treino) e restaura logo depois — mesmo padrão que
            // `avaliar_held_out` já usa pra `l1_samples`/`l2_samples`/etc (limpos
            // antes, main.rs ~linha 266-280), mas resolvido pelo toggle que já
            // existe (`AUDITAR`, statics.rs) em vez de clonar o `AuditAcum` inteiro.
            // Bônus: held-out para de pagar o readback de visão que nunca usa.
            AUDITAR.store(false, Ordering::Relaxed);
            let held_med = avaliar_held_out(
                &mut *ctx,
                &genomes,
                evolving_body,
                n_seres,
                n_ticks,
                track_width,
                same_start,
                &modo_fitness,
                wall_cost,
                impact_cost,
                ho_seed,
                &kan_knots_global,
                held_out_rules,
            );
            AUDITAR.store(auditar_visao, Ordering::Relaxed);
            // Mesma classe do toggle AUDITAR acima: o held-out roda ctx.tick()
            // com os MESMOS statics de telemetria — sem este reset, o pico de
            // velocidade/marcha da pista RESERVADA vazava pro [veloc] da
            // geração de treino seguinte (achado da bateria de validação P1.9).
            VEL_PICO.store(0.0, Ordering::Relaxed);
            MARCHA_PICO.store(0, Ordering::Relaxed);
            // `avaliar_held_out` trocou a pista na GPU para `ho_seed` — a
            // próxima geração detecta isso (`seed_gen != world_seed_atual`,
            // topo do laço) e recarrega a pista de treino sozinha, sem
            // precisar de nenhum código de "restaurar" aqui.
            ctx.reload_world(&world);

            // MEDIAN of the living (task item 3) — the same "alive" criterion
            // (`life_left > 0.0`) used in the rest of this generation's report
            // (e.g. the `lifeless` block right below).
            let treino_vivos: Vec<f64> = (0..n_seres)
                .filter(|&i| states[i].life_left > 0.0)
                .map(|i| fitness[i])
                .collect();
            let treino_med = if treino_vivos.is_empty() {
                // Ninguém vivo no treino: cai para todos, mesmo critério de
                // `avaliar_held_out` — mantém as duas médias no mesmo padrão.
                let mut f = fitness.clone();
                f.sort_by(|a, b| a.partial_cmp(b).unwrap());
                f[f.len() / 2]
            } else {
                let mut v = treino_vivos;
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let razao = if treino_med > 1.0 {
                held_med / treino_med
            } else {
                f64::NAN
            };
            println!(
                "  [generalizacao] gen={:4} treino={:.3}{} held={:.3}{} razao={:.3}  \
                 (pista treino=seed {} · held-out=seed {})",
                gen_abs,
                treino_med,
                if organism_taxi { " score" } else { "m" },
                held_med,
                if organism_taxi { " score" } else { "m" },
                razao,
                seed_gen,
                ho_seed,
            );
        }
    }

    // O genoma que vai para o slot 0 da próxima geração é o melhor DESTA.
    *elite_fitness_anterior = Some(selection_fitness.iter().cloned().fold(f64::MIN, f64::max));
    *elite_fitness_anterior_pista = Some(seed_gen);

    hist_results.push(r);

}

