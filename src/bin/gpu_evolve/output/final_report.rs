//! End of the run: bench finish, elite-reproduction summary, OLS trajectories of the median and
//! the maximum, the full table, the vision audit and `gputick.meta.json`. Moved verbatim from
//! `run()` (modsplit step 5).

#[allow(unused_imports)]
use crate::cli::Cli;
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

/// Final report of the run (organism-taxi runs print their own two lines and stop).
pub(crate) fn print_final(cli: &mut Cli, su_bench: &mut BenchPlan, su_world: &mut FirstWorld, su_ctx: &mut GpuSetup, su_rec: &mut LadderAndRecorders, su_loop: &mut LoopState) {
    let Cli { gen_offset, n_gens, n_seres, n_ticks, organism_taxi, ref out_dir, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let FirstWorld { lap_dist, .. } = *su_world;
    let GpuSetup { ref ctx, .. } = *su_ctx;
    let LadderAndRecorders { ref elite_reprod, .. } = *su_rec;
    let LoopState { ref hist_lap, ref hist_max, ref hist_med, ref hist_results, t_total, .. } = *su_loop;
    if let Some(b) = bench.as_mut() {
        b.finish(&out_dir);
    }
    let total_s = t_total.elapsed().as_secs_f64();
    if organism_taxi {
        println!(
            "=== ORGANISM GPU RUN COMPLETE: {n_gens} generations, {n_seres} beings, {total_s:.1}s ==="
        );
        println!("Task outcomes and resource budgets: {out_dir}/organism_result_gen*.json");
        println!("Execution success is not evidence of learned delivery or generalization.");
        return;
    }

    println!();
    if !elite_reprod.is_empty() {
        let validos: Vec<f64> = elite_reprod
            .iter()
            .cloned()
            .filter(|v| v.is_finite())
            .collect();
        if !validos.is_empty() {
            let media = validos.iter().sum::<f64>() / validos.len() as f64;
            let mut ord = validos.clone();
            ord.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mediana = ord[ord.len() / 2];
            let piores = ord.iter().filter(|&&v| v < 0.5).count();
            println!();
            println!("=== REPRODUTIBILIDADE DO CAMPEÃO ===");
            println!("  o MESMO genoma, reavaliado na geração seguinte:");
            println!(
                "  média {:.0}% · mediana {:.0}% do resultado anterior · n={}",
                100.0 * media,
                100.0 * mediana,
                validos.len()
            );
            println!(
                "  perdeu mais da METADE em {}/{} gerações",
                piores,
                validos.len()
            );
            println!("  (100% = fitness é do genoma; muito abaixo = seleção premiou sorte)");
        }
    }

    println!("=== RESULTADO FINAL ({:.1}s total) ===", total_s);
    println!(
        "  gerações: {} · seres: {} · ticks/gen: {}",
        n_gens, n_seres, n_ticks
    );
    if let Some(fly) = ctx.fly_spiking.as_ref() {
        let traffic = fly.traffic();
        let ticks = traffic.ticks.max(1);
        println!(
            "  [fly-spiking][tráfego] CPU→GPU total {:.2} MiB ({} chamadas) · setup/reset {:.2} MiB",
            traffic.cpu_to_gpu_bytes as f64 / (1024.0 * 1024.0),
            traffic.cpu_to_gpu_calls,
            traffic
                .cpu_to_gpu_bytes
                .saturating_sub(traffic.tick_cpu_to_gpu_bytes) as f64
                / (1024.0 * 1024.0),
        );
        println!(
            "  [fly-spiking][tráfego] CPU→GPU por tick {:.1} B ({:.2} uploads/tick) · GPU→CPU total {:.2} MiB ({} readbacks)",
            traffic.tick_cpu_to_gpu_bytes as f64 / ticks as f64,
            traffic.tick_cpu_to_gpu_calls as f64 / ticks as f64,
            traffic.gpu_to_cpu_bytes as f64 / (1024.0 * 1024.0),
            traffic.gpu_to_cpu_calls,
        );
        println!(
            "  [fly-spiking][tráfego] GPU→CPU por tick {:.1} B ({:.2} mapas/tick) · cópias internas total {:.2} MiB, por tick {:.1} B",
            traffic.tick_gpu_to_cpu_bytes as f64 / ticks as f64,
            traffic.tick_gpu_to_cpu_calls as f64 / ticks as f64,
            traffic.gpu_internal_copy_bytes as f64 / (1024.0 * 1024.0),
            traffic.tick_gpu_internal_copy_bytes as f64 / ticks as f64,
        );
    }
    println!();

    // ── Última geração ─────────────────────────────────────────────────────────
    if let Some(last) = hist_results.last() {
        println!("Última geração (gen {:4}):", last.generation);
        println!(
            "  mediana: {:.0}m ({:.3} voltas)",
            last.dist_med,
            last.dist_med / lap_dist
        );
        println!(
            "  máximo:  {:.0}m ({:.3} voltas)",
            last.dist_max,
            last.dist_max / lap_dist
        );
        println!(
            "  ≥1 volta: {}/{}  ≥2 voltas: {}/{}",
            last.n_ge1v, n_seres, last.n_ge2v, n_seres
        );
        println!("  progress below 10 m: {:.1}%", last.mortality * 100.0);
        println!();
    }

    // ── Inclinação da MEDIANA com teste de janela encolhida ───────────────────
    println!("=== TRAJETÓRIA DA MEDIANA (OLS) ===");
    if hist_med.len() >= 2 {
        let (slope, stderr) = linear_slope(&hist_med);
        let sigma_ratio = if stderr > 1e-10 { slope / stderr } else { 0.0 };
        println!(
            "  Todas {} gens: slope={:+.2}m/gen  σ={:.2}  razão={:.2}σ",
            hist_med.len(),
            slope,
            stderr,
            sigma_ratio
        );

        // Teste de janela encolhida: remove as últimas 1, 2, 3 gens e recalcula.
        // Se a inclinação some ao remover poucos pontos, era artefato de janela.
        for remover in 1..=3.min(hist_med.len().saturating_sub(2)) {
            let n_restante = hist_med.len() - remover;
            let (s2, e2) = linear_slope(&hist_med[..n_restante]);
            let sr2 = if e2 > 1e-10 { s2 / e2 } else { 0.0 };
            println!(
                "  -{}gen ({} gens): slope={:+.2}m/gen  σ={:.2}  razão={:.2}σ",
                remover, n_restante, s2, e2, sr2
            );
        }
    } else {
        println!("  Dados insuficientes (< 2 gerações).");
    }

    println!();
    println!("=== TRAJETÓRIA DO MÁXIMO ===");
    if hist_max.len() >= 2 {
        let (slope, stderr) = linear_slope(&hist_max);
        let sigma_ratio = if stderr > 1e-10 { slope / stderr } else { 0.0 };
        println!(
            "  Todas {} gens: slope={:+.2}m/gen  σ={:.2}  razão={:.2}σ",
            hist_max.len(),
            slope,
            stderr,
            sigma_ratio
        );
    }

    // ── Tabela completa das medianas ───────────────────────────────────────────
    println!();
    println!("=== TABELA COMPLETA (gen | mediana metros | voltas) ===");
    for (i, (&med, &max)) in hist_med.iter().zip(hist_max.iter()).enumerate() {
        let ld = hist_lap.get(i).copied().unwrap_or(lap_dist);
        println!(
            "  gen {:4}: med={:7.0}m ({:.3}V) max={:7.0}m ({:.3}V)",
            gen_offset + i,
            med,
            med / ld,
            max,
            max / ld
        );
    }

    println!();

    // Imprime relatório da auditoria se ela foi ativada.
    if AUDITAR.load(Ordering::Relaxed) || audit::n_ticks_acumulados() > 0 {
        audit::auditoria_relatorio();
    }

    // gputick S4b (review M2/L3): which path the ticks took, on stdout and in a file.
    println!("[gputick] run {}", ctx.path_line());
    let _ = std::fs::write(
        format!("{out_dir}/gputick.meta.json"),
        serde_json::json!({
            "fused_ticks": ctx.path_fused,
            "gpu_chain_ticks": ctx.path_chain,
            "gpu_sensor_ticks": ctx.path_sensors,
            "old_path_ticks": ctx.path_old,
            "denormal_fallbacks": ctx.path_denormal,
            "f64_ok": ctx.f64_ok,
            "libm": libm_probe::json(),
            "sense_compares": ctx.path_sense_cmp,
            "binary_sha256": batch::binary_sha256(),
            "batch": batch::in_batch(),
        })
        .to_string(),
    );
    println!("=== FIM gpu_evolve ===");
}

