//! Exam table of one seed, the cross-seed table, the canaries and the closing gate.
//!
//! Input: `exam_table.csv` rows (`carro-vivo-bench-table-v1`, one per genome x scenario).
//! Labels written by the runner's population list: `C{r}-{group}` = elite r of a group,
//! `R1-{group}` = that group's generation-0 founder, `R0` = parked, `R2` = previous champion.
//!
//! Per scenario a group's value is the MEAN U of its k champions on that scenario; the
//! group statistics run over the scenarios of the split (paired: every row of every
//! group and reference is the same scenario list).
use std::collections::BTreeMap;

pub const R0: &str = "R0";
pub const R2: &str = "R2";
/// Pooled founders: every `R1-<group>` row together.
pub const R1: &str = "R1";
/// Brainless straight reference (review HIGH-1): throttle 1, wheel centred.
pub const R_STRAIGHT: &str = "R-reto";

#[derive(Clone, Debug)]
pub struct Row {
    pub group: String,
    pub genome: String,
    pub scenario: usize,
    pub split: String,
    pub cols: BTreeMap<String, String>,
}

impl Row {
    pub fn num(&self, col: &str) -> f64 {
        self.cols.get(col).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN)
    }
}

pub fn parse_csv(text: &str) -> Result<Vec<Row>, String> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty table")?.split(',').collect();
    lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            let v: Vec<&str> = l.split(',').collect();
            if v.len() != header.len() {
                return Err(format!("row with {} fields (header {})", v.len(), header.len()));
            }
            let cols: BTreeMap<String, String> =
                header.iter().zip(&v).map(|(h, x)| (h.to_string(), x.to_string())).collect();
            Ok(Row {
                group: cols["group"].clone(),
                genome: cols["genome"].clone(),
                scenario: cols["scenario"].parse().map_err(|_| "scenario")?,
                split: cols["split"].clone(),
                cols,
            })
        })
        .collect()
}

pub fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// Mean of the lowest ceil(10%) values ("pior 10%").
pub fn worst10(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let k = ((s.len() as f64) * 0.1).ceil().max(1.0) as usize;
    mean(&s[..k.min(s.len())])
}

pub fn sd(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return f64::NAN;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// Per-scenario vector of one column for the rows matching `pick`, averaged over the
/// matching genomes of each scenario. Scenario order = `scenarios`.
fn per_scenario(rows: &[Row], scenarios: &[usize], col: &str, pick: impl Fn(&Row) -> bool) -> Vec<f64> {
    scenarios
        .iter()
        .map(|&s| {
            let v: Vec<f64> = rows.iter().filter(|r| r.scenario == s && pick(r)).map(|r| r.num(col)).collect();
            mean(&v)
        })
        .collect()
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Line {
    pub name: String,
    pub median_u: f64,
    pub mean_u: f64,
    pub worst10_u: f64,
    pub champion1_median_u: f64,
    /// Paired: median over scenarios of (group - reference).
    pub diff_r0: f64,
    pub diff_r1: f64,
    pub diff_r2: f64,
    /// Paired against the brainless straight reference R-reto (NaN when absent).
    pub diff_straight: f64,
    pub health_rate_pct_per_h: f64,
    pub metabolic_rate_w: f64,
    pub reverse_fraction: f64,
    /// Review HIGH-1: U earned in reverse gear and metres driven in reverse (medians).
    pub u_reverse_m: f64,
    pub reverse_odometer_m: f64,
    pub gyration: f64,
    pub impact_ticks: f64,
    /// Review M-3: median U per initial body (S200 bodies 0..3), the body is a factor.
    pub u_by_body: Vec<f64>,
    /// Per-scenario U (scenario order of the table), for pairing across groups.
    pub u_per_scenario: Vec<f64>,
    /// Per-scenario health rate (%/h), for the paired health gate of the verdict.
    pub health_per_scenario: Vec<f64>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct SeedTable {
    pub split: String,
    pub scenarios: Vec<usize>,
    pub groups: Vec<Line>,
    pub references: Vec<Line>,
}

/// Number of S200 initial bodies (full, fuel 0.3, fatigue 0.7, combined).
pub const BODIES: usize = 4;

/// Statistics of one split of one seed.
pub fn seed_table(rows: &[Row], split: &str, groups: &[String]) -> SeedTable {
    let rows: Vec<Row> = rows.iter().filter(|r| r.split == split).cloned().collect();
    let mut scenarios: Vec<usize> = rows.iter().map(|r| r.scenario).collect();
    scenarios.sort_unstable();
    scenarios.dedup();
    let body_of: Vec<Option<usize>> = scenarios
        .iter()
        .map(|&s| rows.iter().find(|r| r.scenario == s).and_then(|r| r.cols.get("body")?.parse().ok()))
        .collect();
    let u = |pick: &dyn Fn(&Row) -> bool| per_scenario(&rows, &scenarios, "u_m", pick);
    let r0 = u(&|r| r.group == R0);
    let r2 = u(&|r| r.group == R2);
    let straight = u(&|r| r.group == R_STRAIGHT);
    let line = |name: &str, pick: &dyn Fn(&Row) -> bool, r1: &[f64], c1: Option<&dyn Fn(&Row) -> bool>| {
        let v = u(pick);
        let paired = |reference: &[f64]| {
            median(&v.iter().zip(reference).map(|(a, b)| a - b).collect::<Vec<_>>())
        };
        let col = |c: &str| median(&per_scenario(&rows, &scenarios, c, pick));
        let u_by_body = (0..BODIES)
            .map(|b| median(&v.iter().zip(&body_of).filter(|(_, x)| **x == Some(b)).map(|(u, _)| *u).collect::<Vec<_>>()))
            .collect();
        Line {
            name: name.into(),
            median_u: median(&v),
            mean_u: mean(&v),
            worst10_u: worst10(&v),
            champion1_median_u: c1.map_or(f64::NAN, |p| median(&u(p))),
            diff_r0: paired(&r0),
            diff_r1: paired(r1),
            diff_r2: paired(&r2),
            diff_straight: paired(&straight),
            health_rate_pct_per_h: col("health_rate_pct_per_h"),
            metabolic_rate_w: col("metabolic_rate_w"),
            reverse_fraction: col("reverse_fraction"),
            u_reverse_m: col("u_reverse_m"),
            reverse_odometer_m: col("reverse_odometer_m"),
            gyration: col("gyration"),
            impact_ticks: col("impact_ticks"),
            u_by_body,
            health_per_scenario: per_scenario(&rows, &scenarios, "health_rate_pct_per_h", pick),
            u_per_scenario: v,
        }
    };
    let r1_all = u(&|r| r.genome.starts_with("R1-"));
    let groups_out = groups
        .iter()
        .map(|g| {
            let c1 = format!("C1-{g}");
            line(g, &|r| r.group == *g, &r1_all, Some(&|r: &Row| r.genome == c1))
        })
        .collect();
    let mut references = vec![
        line(R0, &|r| r.group == R0, &r1_all, None),
        line(R1, &|r| r.genome.starts_with("R1-"), &r1_all, None),
        line(R2, &|r| r.group == R2, &r1_all, None),
    ];
    if rows.iter().any(|r| r.group == R_STRAIGHT) {
        references.push(line(R_STRAIGHT, &|r| r.group == R_STRAIGHT, &r1_all, None));
    }
    for g in groups {
        let label = format!("R1-{g}");
        let own = u(&|r| r.genome == label);
        references.push(line(&format!("R1-of-{g}"), &|r| r.genome == label, &own, None));
    }
    SeedTable { split: split.into(), scenarios, groups: groups_out, references }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Canaries {
    pub r0_mean_u: f64,
    pub best_group: String,
    pub best_group_mean_u: f64,
    /// R0 >= fraction x best group mean U.
    pub r0_too_high: bool,
    /// Pairs of groups whose exam rows are identical (every column but labels).
    pub identical_groups: Vec<(String, String)>,
    pub stop: bool,
}

pub fn canaries(rows: &[Row], table: &SeedTable, groups: &[String], fraction: f64) -> Canaries {
    let r0 = table.references.iter().find(|l| l.name == R0).map_or(f64::NAN, |l| l.mean_u);
    let best = table
        .groups
        .iter()
        .max_by(|a, b| a.mean_u.total_cmp(&b.mean_u))
        .cloned()
        .expect("at least one group");
    // A group's fingerprint: its rows sorted by (rank, scenario), numeric columns only.
    let fp = |g: &str| -> Vec<String> {
        let mut v: Vec<(String, usize, String)> = rows
            .iter()
            .filter(|r| r.group == g)
            .map(|r| {
                let rank = r.genome.split('-').next().unwrap_or("").to_string();
                let nums: Vec<&str> = r
                    .cols
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "group" | "genome" | "genome_sha256_16" | "arch"))
                    .map(|(_, v)| v.as_str())
                    .collect();
                (rank, r.scenario, nums.join(","))
            })
            .collect();
        v.sort();
        v.into_iter().map(|t| format!("{}:{}:{}", t.0, t.1, t.2)).collect()
    };
    let mut identical = Vec::new();
    for i in 0..groups.len() {
        for j in i + 1..groups.len() {
            let (a, b) = (fp(&groups[i]), fp(&groups[j]));
            if !a.is_empty() && a == b {
                identical.push((groups[i].clone(), groups[j].clone()));
            }
        }
    }
    // `!(r0 < x)` also stops on NaN and on a best group at 0 m (nothing drives).
    let r0_too_high = !(r0 < fraction * best.mean_u);
    Canaries {
        r0_mean_u: r0,
        best_group: best.name.clone(),
        best_group_mean_u: best.mean_u,
        r0_too_high,
        stop: r0_too_high || !identical.is_empty(),
        identical_groups: identical,
    }
}

/// Gate E1a for one group (medians on the split; reviews HIGH-3 and HIGH-1):
/// - R1 = the pooled founders (`R1`, mean of the six different random genomes per
///   scenario), not one founder whose median is usually 0 (12 of 13 failures were 0 = 0);
/// - U(R0) <= U(R1) < U(group) and U(group) >= m x U(R1);
/// - when the table has the brainless straight reference, U(group) > U(R-reto): a car
///   with the throttle stuck at 1 and the wheel centred must not drive as far;
/// - and the group's health rate (median %/h) is above R-reto's: going straight with the
///   brain's reverse head still earns 780 m against 315 m for R-reto by bouncing off the
///   walls (task F, `fixes2/exam-cheats-noslow`), and only the crashes give it away.
pub fn gate(table: &SeedTable, group: &str, multiple: f64) -> bool {
    let find = |n: &str| table.references.iter().chain(&table.groups).find(|l| l.name == n);
    let (Some(g), Some(r0), Some(r1)) = (find(group), find(R0), find(R1)) else {
        return false;
    };
    let beats_straight = find(R_STRAIGHT).is_none_or(|s| {
        g.median_u > s.median_u && g.health_rate_pct_per_h > s.health_rate_pct_per_h
    });
    r0.median_u <= r1.median_u && r1.median_u < g.median_u && g.median_u >= multiple * r1.median_u && beats_straight
}

/// Cross-seed line of one group on the never-seen split.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SeedSpread {
    pub name: String,
    pub median_u_per_seed: Vec<f64>,
    pub mean_of_medians: f64,
    pub sd_between_seeds: f64,
    pub min: f64,
    pub max: f64,
    pub gate_per_seed: Vec<bool>,
}

pub fn spread(tables: &[SeedTable], group: &str, multiple: f64) -> SeedSpread {
    let v: Vec<f64> = tables
        .iter()
        .map(|t| t.groups.iter().find(|l| l.name == group).map_or(f64::NAN, |l| l.median_u))
        .collect();
    SeedSpread {
        name: group.into(),
        mean_of_medians: mean(&v),
        sd_between_seeds: sd(&v),
        min: v.iter().copied().fold(f64::INFINITY, f64::min),
        max: v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        gate_per_seed: tables.iter().map(|t| gate(t, group, multiple)).collect(),
        median_u_per_seed: v,
    }
}

/// Per seed: median over scenarios of (a - b) of one per-scenario column.
fn paired_per_seed(tables: &[SeedTable], a: &str, b: &str, col: fn(&Line) -> &Vec<f64>) -> Vec<f64> {
    tables
        .iter()
        .map(|t| {
            let x = t.groups.iter().find(|l| l.name == a);
            let y = t.groups.iter().find(|l| l.name == b);
            match (x, y) {
                (Some(x), Some(y)) => median(&col(x).iter().zip(col(y)).map(|(p, q)| p - q).collect::<Vec<_>>()),
                _ => f64::NAN,
            }
        })
        .collect()
}

/// Closing rule, part that one run of seeds can read:
/// - the winner's paired U difference over the second (median over scenarios) > 0 in
///   every seed, and its mean > max(2 x between-seed SD of that difference, f x second);
/// - review HIGH-3: the winner passes the gate E1a in every seed;
/// - review M-2: health not worse beyond noise: the mean over seeds of the paired health
///   difference (%/h, winner - second) >= -2 x its between-seed SD (one seed: >= 0).
///
/// The re-run in new seeds is [`confirmation`].
#[derive(Clone, Debug, serde::Serialize)]
pub struct Verdict {
    pub winner: String,
    pub second: String,
    pub paired_diff_per_seed: Vec<f64>,
    pub positive_in_all_seeds: bool,
    pub effect: f64,
    pub threshold: f64,
    pub winner_gate_all_seeds: bool,
    pub health_diff_per_seed: Vec<f64>,
    pub health_noise: f64,
    pub health_not_worse: bool,
    pub winner_candidate: bool,
    pub note: &'static str,
}

pub fn verdict(tables: &[SeedTable], spreads: &[SeedSpread], min_effect: f64) -> Verdict {
    let mut order: Vec<&SeedSpread> = spreads.iter().collect();
    order.sort_by(|a, b| b.mean_of_medians.total_cmp(&a.mean_of_medians));
    let (w, s) = (order[0].name.clone(), order.get(1).map_or(String::new(), |x| x.name.clone()));
    let diffs = paired_per_seed(tables, &w, &s, |l| &l.u_per_scenario);
    let effect = mean(&diffs);
    let second_level = order.get(1).map_or(f64::NAN, |x| x.mean_of_medians);
    let finite_or_0 = |x: f64| if x.is_finite() { x } else { 0.0 };
    let threshold = (2.0 * finite_or_0(sd(&diffs))).max(min_effect * second_level);
    let positive = diffs.iter().all(|d| *d > 0.0);
    let winner_gate = order[0].gate_per_seed.iter().all(|g| *g) && !order[0].gate_per_seed.is_empty();
    let health = paired_per_seed(tables, &w, &s, |l| &l.health_per_scenario);
    let health_noise = 2.0 * finite_or_0(sd(&health));
    let health_not_worse = mean(&health) >= -health_noise;
    let candidate = positive && effect > threshold && winner_gate && health_not_worse;
    Verdict {
        winner: w,
        second: s,
        positive_in_all_seeds: positive,
        winner_candidate: candidate,
        effect,
        threshold,
        winner_gate_all_seeds: winner_gate,
        health_diff_per_seed: health,
        health_noise,
        health_not_worse,
        paired_diff_per_seed: diffs,
        note: "candidato: falta a re-rodada do vencedor e do 2o em 2 sementes novas (regra de fecho 3)",
    }
}

/// Closing rule part 3 (review MEDIUM-3): in the NEW seeds, the winner's paired U
/// difference over the second (named by the first verdict, not re-ranked) is > 0 in
/// every seed.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Confirmation {
    pub winner: String,
    pub second: String,
    pub paired_diff_per_seed: Vec<f64>,
    pub confirmed: bool,
}

pub fn confirmation(tables: &[SeedTable], winner: &str, second: &str) -> Confirmation {
    let d = paired_per_seed(tables, winner, second, |l| &l.u_per_scenario);
    Confirmation {
        winner: winner.into(),
        second: second.into(),
        confirmed: !d.is_empty() && d.iter().all(|x| *x > 0.0),
        paired_diff_per_seed: d,
    }
}

#[cfg(test)]
#[path = "exam_tests.rs"]
mod tests;
