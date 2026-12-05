//! carro-vivo per car × scenario table (#274, META/CARRO-BANCADA-DE-TESTES.md §5, M7).
//!
//! One row per (genome, scenario), built from the GPU counters
//! (`universe::gpu::bench_measures`) and the final organism state of the same slot.
//! Rows are keyed and sorted by (group, genome label, scenario); the GPU slot is NOT a
//! column, so moving a car to another slot cannot change any row (the shuffle test).
//! Floats are written with Rust's shortest round-trip `Display`, so the file, and its
//! sha256, are a deterministic function of the measured values.
use universe::gpu::bench_measures::*;

pub const TABLE_SCHEMA: &str = "carro-vivo-bench-table-v1";
pub const HEADER: &str = "group,genome,genome_sha256_16,arch,scenario,start,body,split,u_m,new_cells,odometer_m,gyration,impact_ticks,contact_ticks,collision_energy_j,reverse_fraction,brake_ticks,integrity_start,integrity_end,health_rate_pct_per_h,metabolic_rate_w,basal_j,motion_j,alive_ticks,ticks,survival,death_cause,death_tick,u_reverse_m,reverse_odometer_m";

/// What one slot holds this generation. `include = false` marks exam padding.
#[derive(Clone, Debug)]
pub struct SlotInfo {
    pub group: String,
    pub genome: String,
    pub genome_sha16: String,
    pub arch: String,
    pub scenario: usize,
    pub start: usize,
    pub body: Option<usize>,
    pub split: &'static str,
    pub include: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub key: (String, String, usize),
    pub u_m: f64,
    pub csv: String,
}

/// Cause read from the final body: the organism kernel kills a car when energy, water
/// or integrity reaches 0 (`organism.wgsl` end of `encode_post`).
pub fn death_cause(alive: bool, state: &[f32]) -> String {
    if alive {
        return "alive".into();
    }
    let causes: Vec<&str> = [(0, "energy"), (1, "water"), (8, "integrity")]
        .iter()
        .filter(|(slot, _)| state[*slot] <= 0.0)
        .map(|(_, name)| *name)
        .collect();
    if causes.is_empty() {
        "unknown".into()
    } else {
        causes.join("+")
    }
}

pub fn row(info: &SlotInfo, c: &[f32; COUNTER_STRIDE], state: &[f32], dt: f32) -> Row {
    let cells = c[C_CELLS];
    let u_m = cells * CELL_M;
    let ticks = c[C_TICKS];
    let alive_ticks = c[C_ALIVE_TICKS];
    let alive_end = state[29] > 0.5;
    let ratio = |a: f32, b: f32| if b > 0.0 { a / b } else { 0.0 };
    let horizon_h = ticks * dt / 3600.0;
    let integrity_end = state[8];
    let health_rate = ratio((integrity_end - c[C_INTEGRITY_START]) * 100.0, horizon_h);
    let metabolic_w = ratio(c[C_BASAL_J] + c[C_MOTION_J], alive_ticks * dt);
    let body = info.body.map_or_else(|| "-".to_string(), |b| b.to_string());
    let csv = format!(
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        info.group,
        info.genome,
        info.genome_sha16,
        info.arch,
        info.scenario,
        info.start,
        body,
        info.split,
        u_m,
        cells,
        c[C_ODOMETER_M],
        ratio(u_m, c[C_ODOMETER_M]),
        c[C_IMPACT],
        c[C_CONTACT],
        c[C_COLLISION_J],
        ratio(c[C_REVERSE], alive_ticks),
        c[C_BRAKE],
        c[C_INTEGRITY_START],
        integrity_end,
        health_rate,
        metabolic_w,
        c[C_BASAL_J],
        c[C_MOTION_J],
        alive_ticks,
        ticks,
        ratio(alive_ticks, ticks),
        death_cause(alive_end, state),
        c[C_DEATH_TICK],
        c[C_REVERSE_CELLS] * CELL_M,
        c[C_REVERSE_ODOMETER_M],
    );
    Row {
        key: (info.group.clone(), info.genome.clone(), info.scenario),
        u_m: f64::from(u_m),
        csv,
    }
}

/// Sorted CSV text (header + rows) and its sha256.
pub fn table(rows: &mut [Row]) -> (String, String) {
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    let mut text = String::from(HEADER);
    text.push('\n');
    for r in rows.iter() {
        text.push_str(&r.csv);
        text.push('\n');
    }
    let sha = crate::bench_stage::sha256_hex(text.as_bytes());
    (text, sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(genome: &str, scenario: usize) -> SlotInfo {
        SlotInfo {
            group: "G1".into(),
            genome: genome.into(),
            genome_sha16: "ab".into(),
            arch: "default".into(),
            scenario,
            start: scenario / 4,
            body: Some(scenario % 4),
            split: "train",
            include: true,
        }
    }

    #[test]
    fn formulas_match_the_design() {
        let mut c = [0.0f32; COUNTER_STRIDE];
        c[C_CELLS] = 4.0;
        c[C_TICKS] = 6400.0;
        c[C_ALIVE_TICKS] = 3200.0;
        c[C_REVERSE] = 320.0;
        c[C_BASAL_J] = 1000.0;
        c[C_MOTION_J] = 600.0;
        c[C_ODOMETER_M] = 120.0;
        c[C_INTEGRITY_START] = 1.0;
        c[C_DEATH_TICK] = 3199.0;
        c[C_REVERSE_CELLS] = 1.0;
        c[C_REVERSE_ODOMETER_M] = 22.5;
        let mut state = vec![0.0f32; 128];
        state[8] = 0.0; // died of integrity
        state[0] = 5.0;
        state[1] = 1.0;
        let r = row(&info("g", 9), &c, &state, 1.0 / 64.0);
        let fields: Vec<&str> = r.csv.split(',').collect();
        let col = |name: &str| fields[HEADER.split(',').position(|h| h == name).unwrap()];
        assert_eq!(col("u_m"), "60"); // 15 m x 4 cells
        assert_eq!(col("gyration"), "0.5"); // 60 / 120
        assert_eq!(col("reverse_fraction"), "0.1");
        // (0 - 1) * 100 % over 100 s = 1/36 h -> -3600 %/h
        let health: f32 = col("health_rate_pct_per_h").parse().unwrap();
        assert!((health + 3600.0).abs() < 0.01, "{health}");
        // 1600 J over 50 s alive -> 32 W
        let metabolic: f32 = col("metabolic_rate_w").parse().unwrap();
        assert!((metabolic - 32.0).abs() < 1e-4, "{metabolic}");
        assert_eq!(col("survival"), "0.5");
        assert_eq!(col("death_cause"), "integrity");
        assert_eq!(col("u_reverse_m"), "15", "1 cell first entered in reverse");
        assert_eq!(col("reverse_odometer_m"), "22.5");
        assert_eq!(HEADER.split(',').count(), fields.len());
    }

    #[test]
    fn row_order_in_the_file_does_not_depend_on_slot_order() {
        let c = [0.0f32; COUNTER_STRIDE];
        let state = vec![1.0f32; 128];
        let mut a = vec![row(&info("b", 1), &c, &state, 0.1), row(&info("a", 2), &c, &state, 0.1)];
        let mut b = vec![a[1].clone(), a[0].clone()];
        assert_eq!(table(&mut a), table(&mut b));
    }
}
