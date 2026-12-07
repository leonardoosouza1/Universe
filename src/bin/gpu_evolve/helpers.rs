//! Small helpers shared by setup and the generation loop: automatic fuel tank, tyre-thermal base
//! parameters, start direction at a waypoint, latest checkpoint on disk, fly-elite log, world
//! peek/resolve for the track rotation, bench flag values and the ghost-bench station layout.
//! Moved verbatim from `main.rs` (modsplit step 9).

#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;

// ── Avaliação held-out (P1, docs/PLANO_EVOLUCAO.md §P1) ───────────────────────

/// Avalia a POPULAÇÃO ATUAL (mesmos genomas já upados na GPU — pesos não mudam
/// entre pistas, só a geometria muda) na pista RESERVADA, por `n_ticks` (mesmo N
/// do treino). NÃO muta `genomes` e não participa de `evolve()` — é medição pura.
///
/// # Por que a seleção nunca vê este número (item 4 da TAREFA)
///
/// `evolve()` só recebe a `fitness` de treino (chamado depois deste bloco no laço
/// principal, com o vetor calculado ANTES da avaliação held-out rodar). Se a
/// seleção enxergasse também a fitness held-out, o campeão passaria a ser
/// escolhido (também) pelo desempenho na pista reservada — e ela deixaria de medir
/// generalização, porque o próprio processo de seleção teria decorado ela também.
/// Held-out só serve para alguma coisa enquanto continuar sendo a pista que a
/// seleção NUNCA otimiza contra; por isso esta função devolve só um `f64` de
/// relatório, sem tocar em `genomes`/`EvoParams`/`evolve`.
///
/// # Simplificações deliberadas (documentadas, não esquecidas)
///
/// Reimplementa (não reusa) o núcleo de acumulação de fitness do laço principal —
/// odômetro, progresso monotônico, checkpoints em ordem, centralização — em vez de
/// extrair uma função compartilhada, porque o laço principal está entrelaçado com
/// replay/painel/dopamina/combustível/ativação, e tocar naquele bloco aumentaria o
/// risco de mudar o comportamento do A/B em andamento por acidente. Ficam de fora
/// de propósito (e não afetam a fórmula de nenhum `--fitness`):
/// - `--curve-portal`: held-out sempre usa setor UNIFORME. Comparar `razao` exige
///   a mesma contagem de setores nos dois lados; misturar contagens (43 portais no
///   treino, 24 setores no held-out) tornaria a razão incomparável.
/// - `--fuel`: held-out mede se a ROTA generaliza, não se a gestão de tanque
///   generaliza — os dois são perguntas diferentes.
/// - dopamina (`joy_tick`/`joy_streak`): não alimenta NENHUMA fórmula de fitness
///   (`dist`/`prog`/`checkpoint`/`centro`), só um canal sensorial.
/// - `--wall-cost` e vida "ganha por metro" (`--life-earn`): held-out dá vida
///   CHEIA (`n_ticks`) para medir se o corpo/cérebro navega a pista reservada, não
///   se a população sobrevive com o orçamento de fôlego calibrado para o TREINO.
///
/// Direção de largada em um waypoint, à prova do FECHAMENTO DO LAÇO.
///
/// A lista de waypoints repete o primeiro ponto no fim para fechar o circuito
/// (`world.rs`, `waypoints.push(waypoints[0])`). Nascer nesse último índice dava
/// `wp == wp_next` → `dx = dz = 0` → com o antigo `.max(1e-6)` o versor saía
/// `[0,0,0]`: orientação DEGENERADA. Efeito medido em 2026-08-16 (pista 8200,
/// `--random-start` sorteou wi=105/106): velocidade EXATAMENTE 0,00 a
/// corrida inteira com acelerador 0,4-0,6 aplicado e RPM girando, hodômetro 0 m,
/// 48/48 mortos e `fitness 2377..2377 · valores distintos 1/48` — uma geração
/// inteira de SELEÇÃO CEGA. Reproduzido em 10 s com `--seed 405` (wi=105) contra
/// `--seed 285` (wi=50, normal: 19/48 notas distintas, mortalidade 0%).
///
/// Conserto: procurar adiante (com wrap) o primeiro waypoint REALMENTE distinto.
/// Nunca devolve versor nulo em pista válida; se a pista inteira for um ponto só,
/// devolve [1,0,0] e avisa — melhor um ser andando em linha reta que 48 pinos.
/// Fuel capacity is sized from the actual refill interval.
///
/// Dois bugs foram pagos aqui em 2026-08-16, e os dois eram invisíveis no log:
/// 1. a conta usava a VOLTA (`L/18,75 × 0,003 × k`) enquanto o reabastecimento
///    acontece a cada setor (24 por volta) — tanque ~12× maior que o intervalo em
///    que é recarregado, logo NUNCA prendia;
/// 2. a conta só rodava na TROCA de pista, então em corrida de pista única (e na
///    primeira geração de qualquer bateria) `--fuel-auto k` não fazia nada: k=2,0,
///    1,0 e 0,7 davam resultado IDÊNTICO (1923 m, mortalidade 0%) — o canário de
///    números iguais pegou.
/// Juntos explicam por que a bateria-escada teve 34 de 35 gerações com mortalidade
/// 0% mesmo com combustível, ruído, dano e clima ligados.
///
/// `k = 1` is the fuel needed to cover that interval at 18.75 m/s under full
/// throttle consumption (0.006 units/s). Sector refill uses L/24; lap-only refill
/// uses L. The same function therefore cannot silently grant a lap-sized tank to a
/// sector-refill run or a sector-sized tank to a lap-refill run.
pub(crate) fn automatic_fuel_tank(lap_dist: f64, k: f32, refill_each_sector: bool) -> f32 {
    let refill_distance_m = if refill_each_sector {
        lap_dist as f32 / N_CHECKPOINTS as f32
    } else {
        lap_dist as f32
    };
    (refill_distance_m / 18.75) * 0.006 * k
}

/// Base tyre-thermal parameters for a dose, DC-normalised — the population's shared
/// shape, before the per-being spread.
///
/// The dose scales the DEPTH of the grip curve: `floor = 1 - gain * (1 - 0.70)`, so
/// gain 0 gives floor 1.0 (`grip_factor` is identically 1: the mechanism is exactly
/// off, not approximately off) and gain 1 gives the legacy floor 0.70.
///
/// `max_factor` is DERIVED, not chosen. `normalize_dc` finds the trim that makes mean
/// applied grip exactly 1.0 over the reference band, and that trim grows as the floor
/// drops (deeper bell, lower raw mean). A fixed cap of 1.20 is enough for gain 1 but
/// BINDS at gain 2 — the trim would be clamped, the mean would land below 1.0, and the
/// "ON" arm would silently be "less grip everywhere". That is the DC-gain confound this
/// project already paid for, reappearing one dose later. So the cap is set just above
/// the trim the band requires (5% slack) and can never bind inside the band.
///
/// Concretely: raw mean over the band is `g0`; the trim converges to `1/g0`; the peak
/// applied factor is `1 * (1/g0)`, which is `< 1.05/g0 = max_factor`.
pub(crate) fn thermal_base_params(gain: f32) -> universe::tire_thermal::ThermalParams {
    use universe::tire_thermal as th;
    let floor = (1.0 - gain * (1.0 - th::DEFAULT_FLOOR)).clamp(0.0, 1.0);
    let band = th::reference_band();
    let mut p = th::ThermalParams {
        floor,
        max_factor: f32::INFINITY,
        ..Default::default()
    };
    let g0 = th::dc_gain(&band, &p).max(1e-6);
    p.max_factor = 1.05 / g0;
    th::normalize_dc(&p, &band)
}

pub(crate) fn frente_do_waypoint(wps: &[bevy::math::Vec2], wi: usize) -> [f32; 3] {
    let n = wps.len();
    let wp = wps[wi];
    for passo in 1..n {
        let cand = wps[(wi + passo) % n];
        let dx = cand.x - wp.x;
        let dz = cand.y - wp.y;
        let len = (dx * dx + dz * dz).sqrt();
        if len > 1e-3 {
            return [dx / len, 0.0, dz / len];
        }
    }
    eprintln!("[AVISO] largada degenerada: todos os {n} waypoints coincidem com o índice {wi}");
    [1.0, 0.0, 0.0]
}

/// Retorna a MEDIANA da fitness held-out entre os seres que terminaram VIVOS
/// (`life_left > 0`) — item 3 da TAREFA ("razão usa mediana dos vivos"). Se
/// ninguém sobreviver, cai para a mediana de TODOS (avisado via `eprintln!`) em
/// vez de indexar um vetor vazio.
// ── Ponto de entrada ──────────────────────────────────────────────────────────

/// Finds the highest-numbered `evolve_best_gen*.bin` in `dir`, or `None`.
///
/// This used to be written inline as `for g in 0..n_gens`, bounding the search by the
/// number of generations about to run instead of by what is on disk. With `--gens 1` it
/// only ever looked for `evolve_best_gen0000.bin`, so `--resume` on a directory holding
/// `evolve_best_gen0043.bin` found nothing and fell through to a RANDOM population — while
/// the header had already printed "resuming from checkpoint". Measured 2026-08-25: a day
/// of "champion" analysis ran on default genomes and only the τ telemetry gave it away
/// (p10 = median = p90 = 2.000 s, which is `DECAY_DEFAULT`, not an evolved bank).
///
/// Read the directory. Never bound this by `n_gens`.
pub(crate) fn latest_checkpoint(dir: &str) -> Option<(usize, String)> {
    let mut latest: Option<(usize, String)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("evolve_best_gen") else {
            continue;
        };
        let Some(digits) = rest.strip_suffix(".bin") else {
            continue;
        };
        let Ok(gen_id) = digits.parse::<usize>() else {
            continue;
        };
        if latest.as_ref().is_none_or(|(best, _)| gen_id > *best) {
            latest = Some((gen_id, entry.path().to_string_lossy().into_owned()));
        }
    }
    latest
}

#[cfg(test)]
mod checkpoint_tests {
    use super::{N_CHECKPOINTS, automatic_fuel_tank, latest_checkpoint};

    /// The regression: a checkpoint numbered far above `--gens` must still be found.
    #[test]
    fn finds_a_checkpoint_numbered_above_gens() {
        let dir = std::env::temp_dir().join(format!("uni_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy().into_owned();

        assert!(latest_checkpoint(&d).is_none(), "empty dir must give None");

        for nome in ["evolve_best_gen0043.bin", "evolve_best_gen0007.bin"] {
            std::fs::write(dir.join(nome), b"x").unwrap();
        }
        // Files that must NOT be picked up.
        for nome in [
            "evolve_best_gen.bin",
            "evolve_best_genABCD.bin",
            "outra.bin",
        ] {
            std::fs::write(dir.join(nome), b"x").unwrap();
        }

        let (gen_id, path) = latest_checkpoint(&d).expect("must find gen 43");
        assert_eq!(
            gen_id, 43,
            "must take the HIGHEST generation, not the first listed"
        );
        assert!(
            path.ends_with("evolve_best_gen0043.bin"),
            "wrong path: {path}"
        );

        // The bug in one line: the old code searched `0..n_gens`, so with n_gens = 1 it
        // looked only at gen 0000 and missed this file entirely.
        assert!(gen_id >= 1, "43 is far above any plausible --gens 1");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_directory_gives_none() {
        assert!(latest_checkpoint("/definitely/not/a/directory/1234").is_none());
    }

    #[test]
    fn automatic_fuel_matches_the_actual_refill_interval() {
        let lap = 2_400.0;
        let sector_tank = automatic_fuel_tank(lap, 1.0, true);
        let lap_tank = automatic_fuel_tank(lap, 1.0, false);
        assert!((lap_tank / sector_tank - N_CHECKPOINTS as f32).abs() < 1e-5);
        assert!((lap_tank - (2_400.0 / 18.75) * 0.006).abs() < 1e-6);
    }
}

/// One line describing what the elite SELECTED on top of the fly map (`--fly-log-every`).
///
/// Prints what evolution can actually change — the bindings, the command pairs, the mask
/// density and the two gains — and nothing about the map itself, which is fixed. The first
/// bindings are listed as `channel->group`; a full list of up to 192 pairs would be a wall
/// of text, and the count plus the head is what a reader compares between generations.
pub(crate) fn log_fly_elite(gen_abs: usize, block: &[f32], layout: universe::fly_map::FlyLayout) {
    use universe::fly_map::{OFF_GAIN, OFF_OUT_PAIR, OFF_SCALE, bound_channels, mask_density};
    if block.len() != layout.block_len() {
        println!("  [fly-map] gen {gen_abs} elite: no fly block for this map");
        return;
    }
    let bound = bound_channels(block, layout);
    let head: Vec<String> = bound
        .iter()
        .take(8)
        .map(|(ch, g)| format!("{ch}->{g}"))
        .collect();
    let slot = |s: usize| -> String {
        let v = block[OFF_OUT_PAIR + s];
        if v < 0.0 {
            "none".to_string()
        } else {
            format!("{}", v as u32)
        }
    };
    println!(
        "  [fly-map] gen {gen_abs} elite: {} bound channels [{}{}] · out thr={}/{} str={}/{} \
         brk={}/{} · mask {:.1}% on · gain {:.3} · scale {:.3}",
        bound.len(),
        head.join(" "),
        if bound.len() > head.len() { " ..." } else { "" },
        slot(0),
        slot(1),
        slot(2),
        slot(3),
        slot(4),
        slot(5),
        mask_density(block, layout) * 100.0,
        block[OFF_GAIN],
        block[OFF_SCALE],
    );
}

/// Cheap lookup (no `VoxelWorld` build) of what index `idx` (either `gen_abs` or
/// `idx_curriculo`, same convention `pista_da_gen` uses) would train on: returns
/// `(display_seed, change_key)`. `mundos` (`--world`/`--world-file`) wins over
/// `pistas` (`--tracks`) when both are given — composes with `--switch-on-complete`
/// exactly like `--tracks` did, via the same rotation index.
///
/// `change_key` is what the caller compares against its previous value to decide
/// whether to reload (`world_seed_atual`/`world_key_atual`): plain `seed` for the
/// `--tracks` path, or `WorldSpec::fingerprint()` for `--world` — a raw seed
/// comparison would miss a change between two specs that share a `seed` but differ in,
/// say, `width`. Kept separate from `build_world` (below) so a generation whose track
/// did not change never pays for rebuilding the 320x320 voxel grid.
pub(crate) fn peek_world(
    pistas: &[u64],
    mundos: &[universe::world_spec::WorldSpec],
    idx: usize,
) -> (u64, u64) {
    if !mundos.is_empty() {
        let spec = spec_da_gen(mundos, idx);
        (spec.seed, spec.fingerprint())
    } else {
        let seed = pista_da_gen(pistas, idx);
        (seed, seed)
    }
}

/// Builds the `VoxelWorld` for training index `idx` — see `peek_world` for the
/// (cheap) rotation rule this follows. Returns `(world, display_seed, change_key)`.
pub(crate) fn resolve_world(
    pistas: &[u64],
    mundos: &[universe::world_spec::WorldSpec],
    idx: usize,
    track_width: f32,
) -> (VoxelWorld, u64, u64) {
    if !mundos.is_empty() {
        let spec = spec_da_gen(mundos, idx);
        (
            VoxelWorld::new_from_spec(&spec),
            spec.seed,
            spec.fingerprint(),
        )
    } else {
        let seed = pista_da_gen(pistas, idx);
        (VoxelWorld::new(seed, track_width), seed, seed)
    }
}

/// Value of a `--bench-*` flag; a missing value is an error, never a default.
pub(crate) fn bench_value(args: &[String], i: usize, flag: &str) -> String {
    args.get(i).cloned().unwrap_or_else(|| {
        eprintln!("{flag} requires a value");
        crate::batch::exit(2);
    })
}

/// Ghost-bench station layout (`ghost_bench::relayout_stations`), validated as a city.
pub(crate) fn ghost_layout(
    world: &universe::world::VoxelWorld,
    stations: &[[f32; 8]],
    cfg: &ghost_bench::GhostBenchConfig,
) -> Vec<[f32; 8]> {
    let stations = ghost_bench::relayout_stations(world, stations, cfg.station_rotation)
        .unwrap_or_else(|e| {
            eprintln!("--ghost-bench station layout: {e}");
            crate::batch::exit(2);
        });
    universe::organism_scenario::validate_city(world, &stations)
        .expect("ghost bench stations must sit on connected roads");
    stations
}

