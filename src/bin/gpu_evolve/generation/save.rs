//! Best genome of the generation (`evolve_best_gen<NNNN>.bin`) and the multitrack champions.
//! Moved verbatim (modsplit step 8).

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

/// What `save_best` hands to the rest of the run.
pub(crate) struct BestOfGen {
    pub(crate) best_idx: usize,
    pub(crate) best_physical_slot: usize,
}

/// Best genome of the generation (`evolve_best_gen<NNNN>.bin`) and the multitrack champions.
pub(crate) fn save_best(cli: &mut Cli, su_bench: &mut BenchPlan, su_pop: &mut Population, g_track: &mut TrackOfGen, g_sel: &mut SelectionOfGen) -> BestOfGen {
    let Cli { ref modo_fitness, n_seres, ref out_dir, school_eval_starts, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let Population { ref mut genomes, .. } = *su_pop;
    let TrackOfGen { gen_abs, .. } = *g_track;
    let SelectionOfGen { ref multitrack_eval, ref selection_fitness, .. } = *g_sel;
    // ── Salva melhor genoma ────────────────────────────────────────────────
    // Usa gen_abs no nome do arquivo — continua sequência do checkpoint.
    // Melhor pela MESMA grandeza que a seleção usa — senão o genoma salvo e o
    // relatório de reprodutibilidade falam de um campeão que a evolução não escolheu.
    let best_idx = selection_fitness
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let save_path = format!("{}/evolve_best_gen{:04}.bin", out_dir, gen_abs);
    let bench_replicas = bench.as_ref().filter(|b| b.stage.is_some()).map_or(1, |b| b.k);
    let best_physical_slot = best_idx * school_eval_starts * bench_replicas;
    if let Err(e) = save_genome(&genomes[best_physical_slot], &save_path) {
        eprintln!("[gen {:4}] AVISO: falha ao salvar genoma: {}", gen_abs, e);
    }
    // `--tracks-per-gen`: every car's per-track metres and laps, and the saved
    // champion's, so its score can be re-derived from the file by hand.
    if let Some((seeds, per_track, laps_m, score)) = multitrack_eval.as_ref() {
        let laps_of = |i: usize| -> Vec<f64> {
            per_track.iter().zip(laps_m).map(|(f, l)| f[i] / l).collect()
        };
        let metres_of = |i: usize| -> Vec<f64> { per_track.iter().map(|f| f[i]).collect() };
        let beings: Vec<serde_json::Value> = (0..n_seres)
            .map(|i| {
                serde_json::json!({"slot": i, "metres": metres_of(i), "laps": laps_of(i),
                    "score": score[i]})
            })
            .collect();
        let tracks: Vec<serde_json::Value> = seeds
            .iter()
            .zip(per_track.iter().zip(laps_m))
            .map(|(s, (f, l))| {
                let laps: Vec<f64> = f.iter().map(|x| x / l).collect();
                serde_json::json!({"seed": s, "lap_m": l,
                    "median_m": multitrack::median(f), "max_m": multitrack::max(f),
                    "median_laps": multitrack::median(&laps), "max_laps": multitrack::max(&laps)})
            })
            .collect();
        let record = serde_json::json!({
            "schema_version": 1,
            "generation": gen_abs,
            "formula": "score_i = min over tracks t of fitness_i(t) / lap_m(t); fitness = --fitness metres after the wall/impact discount",
            "fitness_mode": modo_fitness,
            "tracks": tracks,
            "beings": beings,
            "champion": {"slot": best_idx, "saved_as": save_path, "score": selection_fitness[best_idx],
                "metres": metres_of(best_idx), "laps": laps_of(best_idx)},
        });
        let path = format!("{out_dir}/multitrack_gen{gen_abs:04}.json");
        if let Err(e) = std::fs::write(&path, serde_json::to_vec_pretty(&record).unwrap()) {
            eprintln!("ERROR writing {path}: {e}");
            crate::batch::exit(1);
        }
        let laps_txt: Vec<String> = seeds
            .iter()
            .zip(laps_of(best_idx))
            .map(|(s, l)| format!("{s}={l:.4}"))
            .collect();
        println!(
            "  [multitrack] gen {gen_abs:4} saved champion slot {best_idx}: score {:.4} laps \
             = min of [{}] -> {save_path}",
            selection_fitness[best_idx],
            laps_txt.join(", ")
        );
    }

    BestOfGen { best_idx, best_physical_slot }
}

