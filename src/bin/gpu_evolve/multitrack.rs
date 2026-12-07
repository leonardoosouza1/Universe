//! `--tracks-per-gen K|all` — selection on several tracks per generation.
//!
//! Without it, `--tracks a,b,c` puts ONE track under each generation (`pistas[gen % n]`)
//! and `evolve_best_genNNNN.bin` is the best on that generation's track only: the target
//! moves with the rotation and the saved champion is not a champion across tracks.
//!
//! With it, after the ordinary training pass every car is evaluated again on K tracks
//! (`tracks_for_generation`), each from the canonical start with brain and body state
//! reset (`evaluate_on_world` in main.rs, `EvalRules` with the training fuel and life
//! rules), and the SELECTION score of car i is
//!
//! ```text
//!   score_i = min over evaluated tracks t of  fitness_i(t) / lap_m(t)
//! ```
//!
//! `fitness_i(t)` is the run's `--fitness` value on track t in metres (default
//! `checkpoint`: ordered progress), after the wall/impact discount when those costs are
//! on; `lap_m(t)` is that track's lap. The unit is LAPS, so a 800 m and a 1,600 m track
//! weigh the same, and the minimum means a car is only as good as its worst track.
//! Selection, the elite and the saved champion all use this score. The ordinary pass
//! still runs (replay, `laps_genNNNN.jsonl`, the `gen N | med= max=` line describe it).

/// How many of the listed tracks each generation evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracksPerGen {
    Count(usize),
    All,
}

impl TracksPerGen {
    pub fn parse(s: &str) -> Result<TracksPerGen, String> {
        if s.trim() == "all" {
            return Ok(TracksPerGen::All);
        }
        match s.trim().parse::<usize>() {
            Ok(k) if k >= 1 => Ok(TracksPerGen::Count(k)),
            _ => Err(format!("expected K >= 1 or `all`, got `{s}`")),
        }
    }
}

/// The K tracks of a generation: a window of the list starting at the generation's
/// rotation index, so with K < n the window rotates and every track is covered.
/// K larger than the list is clamped to the list (each track once).
pub fn tracks_for_generation(pistas: &[u64], rotation_idx: usize, k: TracksPerGen) -> Vec<u64> {
    let n = pistas.len();
    if n == 0 {
        return Vec::new();
    }
    let k = match k {
        TracksPerGen::All => n,
        TracksPerGen::Count(k) => k.min(n),
    };
    (0..k).map(|j| pistas[(rotation_idx + j) % n]).collect()
}

/// `per_track[t][i]` metres of car i on track t, `lap_m[t]` that track's lap:
/// the minimum over tracks of laps (`metres / lap`).
pub fn min_laps_score(per_track: &[Vec<f64>], lap_m: &[f64]) -> Vec<f64> {
    assert_eq!(per_track.len(), lap_m.len());
    let n = per_track.first().map_or(0, Vec::len);
    (0..n)
        .map(|i| {
            per_track
                .iter()
                .zip(lap_m)
                .map(|(f, l)| f[i] / l.max(1e-9))
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}

pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

pub fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::MIN, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_k_and_all_and_refuses_zero() {
        assert_eq!(TracksPerGen::parse("all"), Ok(TracksPerGen::All));
        assert_eq!(TracksPerGen::parse("2"), Ok(TracksPerGen::Count(2)));
        assert!(TracksPerGen::parse("0").is_err());
        assert!(TracksPerGen::parse("x").is_err());
    }

    #[test]
    fn window_rotates_and_covers_every_track() {
        let p = [10u64, 20, 30];
        assert_eq!(tracks_for_generation(&p, 0, TracksPerGen::All), vec![10, 20, 30]);
        assert_eq!(tracks_for_generation(&p, 1, TracksPerGen::All), vec![20, 30, 10]);
        assert_eq!(tracks_for_generation(&p, 2, TracksPerGen::Count(2)), vec![30, 10]);
        assert_eq!(tracks_for_generation(&p, 0, TracksPerGen::Count(9)), vec![10, 20, 30]);
        let mut seen = std::collections::BTreeSet::new();
        for g in 0..3 {
            seen.extend(tracks_for_generation(&p, g, TracksPerGen::Count(1)));
        }
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn score_is_the_worst_track_in_laps() {
        // car 0: 800 m on an 800 m lap (1.0) and 800 m on a 1600 m lap (0.5) -> 0.5
        // car 1: 400 m (0.5) and 1600 m (1.0) -> 0.5; car 2: 1200 (1.5), 2400 (1.5) -> 1.5
        let per_track = vec![vec![800.0, 400.0, 1200.0], vec![800.0, 1600.0, 2400.0]];
        let s = min_laps_score(&per_track, &[800.0, 1600.0]);
        assert_eq!(s, vec![0.5, 0.5, 1.5]);
        assert_eq!(median(&s), 0.5);
        assert_eq!(max(&s), 1.5);
    }
}
