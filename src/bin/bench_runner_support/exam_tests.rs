use super::*;

const HEADER: &str = "group,genome,genome_sha256_16,arch,scenario,start,body,split,u_m,odometer_m,health_rate_pct_per_h,metabolic_rate_w,reverse_fraction,gyration,impact_ticks";

fn row(group: &str, genome: &str, scenario: usize, u: f64) -> String {
    format!("{group},{genome},00,default,{scenario},0,0,test,{u},{u},-1,100,0,1,0")
}

/// 2 groups (A, B) x 2 champions, R0, R2, R1 of each group, on 10 test scenarios.
fn table(a: impl Fn(usize) -> f64, b: impl Fn(usize) -> f64, r0: f64) -> String {
    let mut t = vec![HEADER.to_string()];
    for s in 0..10 {
        t.push(row("A", "C1-A", s, a(s)));
        t.push(row("A", "C2-A", s, a(s) + 10.0));
        t.push(row("B", "C1-B", s, b(s)));
        t.push(row("B", "C2-B", s, b(s)));
        t.push(row("R0", "R0", s, r0));
        t.push(row("R2", "R2", s, 5.0));
        t.push(row("R1", "R1-A", s, 10.0));
        t.push(row("R1", "R1-B", s, 20.0));
    }
    t.join("\n")
}

fn groups() -> Vec<String> {
    vec!["A".into(), "B".into()]
}

#[test]
fn group_value_is_the_champion_mean_and_differences_are_paired() {
    let rows = parse_csv(&table(|s| 100.0 + s as f64, |_| 50.0, 0.0)).unwrap();
    let t = seed_table(&rows, "test", &groups());
    let a = &t.groups[0];
    // Per scenario: mean(100+s, 110+s) = 105+s; median over s=0..9 = 109.5.
    assert_eq!(a.median_u, 109.5);
    assert_eq!(a.champion1_median_u, 104.5);
    assert_eq!(a.diff_r0, 109.5);
    assert_eq!(a.diff_r1, 94.5, "paired against the pooled founders (mean of 10 and 20 m)");
    assert_eq!(a.diff_r2, 104.5);
    assert_eq!(a.worst10_u, 105.0, "lowest 1 of 10 scenarios");
    assert!(gate(&t, "A", 2.0));
    assert!(!gate(&t, "B", 4.0), "50 < 4 x 15 (pooled R1)");
}

#[test]
fn canary_passes_a_healthy_table() {
    let rows = parse_csv(&table(|s| 100.0 + s as f64, |_| 50.0, 0.0)).unwrap();
    let t = seed_table(&rows, "test", &groups());
    let c = canaries(&rows, &t, &groups(), 0.05);
    assert!(!c.stop && c.identical_groups.is_empty(), "{c:?}");
}

#[test]
fn canary_stops_on_identical_groups() {
    let rows = parse_csv(&table(|s| 100.0 + s as f64, |s| 100.0 + s as f64, 0.0)).unwrap();
    // B's C2 is b(s), A's C2 is a(s)+10: make them equal so the groups are identical.
    let text = table(|s| 100.0 + s as f64, |s| 100.0 + s as f64, 0.0)
        .lines()
        .map(|l| if l.starts_with("B,C2-B,") {
            let s: usize = l.split(',').nth(4).unwrap().parse().unwrap();
            row("B", "C2-B", s, 110.0 + s as f64)
        } else { l.to_string() })
        .collect::<Vec<_>>()
        .join("\n");
    let _ = rows;
    let rows = parse_csv(&text).unwrap();
    let t = seed_table(&rows, "test", &groups());
    let c = canaries(&rows, &t, &groups(), 0.05);
    assert_eq!(c.identical_groups, vec![("A".to_string(), "B".to_string())]);
    assert!(c.stop);
}

#[test]
fn canary_stops_when_parked_reaches_five_percent() {
    let rows = parse_csv(&table(|_| 100.0, |_| 50.0, 6.0)).unwrap();
    let t = seed_table(&rows, "test", &groups());
    let c = canaries(&rows, &t, &groups(), 0.05);
    assert_eq!(c.best_group_mean_u, 105.0);
    assert!(c.r0_too_high && c.stop, "6 >= 0.05 x 105");
    let rows = parse_csv(&table(|_| 100.0, |_| 50.0, 5.0)).unwrap();
    let t = seed_table(&rows, "test", &groups());
    assert!(!canaries(&rows, &t, &groups(), 0.05).r0_too_high, "5 < 5.25");
}

#[test]
fn nothing_drives_is_a_stop_not_a_pass() {
    // Drop A's second champion (table() puts it 10 m above the first): every group at 0 m.
    let text: Vec<&str> = table(|_| 0.0, |_| 0.0, 0.0).leak().lines().filter(|l| !l.starts_with("A,C2-A,")).collect();
    let rows = parse_csv(&text.join("\n")).unwrap();
    let t = seed_table(&rows, "test", &groups());
    assert!(canaries(&rows, &t, &groups(), 0.05).r0_too_high, "0 >= 5% of 0");
}

#[test]
fn verdict_reads_the_paired_difference_in_every_seed() {
    let seeds: Vec<SeedTable> = [0.0, 1.0, 2.0]
        .iter()
        .map(|k| {
            let rows = parse_csv(&table(move |s| 100.0 + s as f64 + k, |_| 50.0, 0.0)).unwrap();
            seed_table(&rows, "test", &groups())
        })
        .collect();
    let spreads: Vec<SeedSpread> = groups().iter().map(|g| spread(&seeds, g, 2.0)).collect();
    assert_eq!(spreads[0].median_u_per_seed, vec![109.5, 110.5, 111.5]);
    assert_eq!(spreads[0].sd_between_seeds, 1.0);
    let v = verdict(&seeds, &spreads, 0.05);
    assert_eq!((v.winner.as_str(), v.second.as_str()), ("A", "B"));
    assert!(v.positive_in_all_seeds && v.winner_candidate);
    assert_eq!(v.paired_diff_per_seed, vec![59.5, 60.5, 61.5]);
}

#[test]
fn median_and_worst10_basics() {
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert!(median(&[]).is_nan());
    assert_eq!(worst10(&(1..=20).map(f64::from).collect::<Vec<_>>()), 1.5);
}

/// Like `table()`, with a per-row health rate and optional extra rows.
fn row_h(group: &str, genome: &str, scenario: usize, u: f64, health: f64) -> String {
    format!("{group},{genome},00,default,{scenario},0,{},test,{u},{u},{health},100,0,1,0", scenario % 4)
}

/// Review HIGH-3: with a founder whose median is 0 (as R0's), the old gate failed by the
/// 0 = 0 tie even for a group that drives 100 m. The pooled R1 is the floor now.
#[test]
fn gate_uses_the_pooled_founders_and_tolerates_r0_equal_r1() {
    let mut t = vec![HEADER.to_string()];
    for s in 0..10 {
        t.push(row("A", "C1-A", s, 100.0));
        t.push(row("B", "C1-B", s, 100.0));
        t.push(row("R0", "R0", s, 0.0));
        t.push(row("R2", "R2", s, 5.0));
        t.push(row("R1", "R1-A", s, 0.0)); // founder of A never moves
        t.push(row("R1", "R1-B", s, 30.0));
    }
    let rows = parse_csv(&t.join("\n")).unwrap();
    let st = seed_table(&rows, "test", &groups());
    assert!(gate(&st, "A", 2.0), "100 >= 2 x pooled 15; R0 0 <= 15");
    // Every founder parked: R0 = R1 = 0 is allowed, a moving group still passes.
    let parked: Vec<String> = t.iter().map(|l| l.replace("R1-B,00,default", "R1-B,00,default").replace(",30,30,", ",0,0,")).collect();
    let rows = parse_csv(&parked.join("\n")).unwrap();
    let st = seed_table(&rows, "test", &groups());
    assert!(gate(&st, "A", 2.0), "R0 = R1 = 0 < 100");
}

/// Review HIGH-1: a brainless car with the throttle at 1 and the wheel centred is in the
/// exam; a group passes only above it.
#[test]
fn gate_requires_beating_the_straight_reference() {
    let base = table(|s| 100.0 + s as f64, |_| 50.0, 0.0);
    let with = |u: f64| {
        let mut t = base.clone();
        for s in 0..10 {
            // R-reto crashes more than A (health -50 < -1): only U decides here.
            t += &format!("\n{}", row_h("R-reto", "R-reto", s, u, -50.0));
        }
        let rows = parse_csv(&t).unwrap();
        seed_table(&rows, "test", &groups())
    };
    let st = with(200.0);
    assert!(!gate(&st, "A", 2.0), "A (109.5) below R-reto (200)");
    assert_eq!(st.groups[0].diff_straight, -90.5);
    assert!(st.references.iter().any(|l| l.name == "R-reto"));
    assert!(gate(&with(60.0), "A", 2.0), "A above R-reto (60)");
}

/// Task F follow-up of review HIGH-1: with the slow brain off, "throttle 1, wheel 0, the
/// brain's reverse head kept" still made 780 m (450 m of it in reverse) against 315 m for
/// R-reto, by bouncing off walls (health -374 %/h against -259). Beating R-reto on U is
/// not enough: the champion must also lose integrity more slowly than R-reto (the
/// owner's "taxa de saúde"), medians on the split.
#[test]
fn gate_refuses_a_champion_that_crashes_more_than_the_straight_reference() {
    let with = |a_health: f64| {
        let mut t = vec![HEADER.to_string()];
        for s in 0..10 {
            t.push(row_h("A", "C1-A", s, 780.0, a_health));
            t.push(row_h("R0", "R0", s, 0.0, 0.0));
            t.push(row_h("R2", "R2", s, 150.0, -18.0));
            t.push(row_h("R1", "R1-A", s, 10.0, 0.0));
            t.push(row_h("R-reto", "R-reto", s, 315.0, -259.0));
        }
        seed_table(&parse_csv(&t.join("\n")).unwrap(), "test", &["A".to_string()])
    };
    assert!(!gate(&with(-374.0), "A", 2.0), "bouncer: U 780 > 315 but health -374 < -259");
    assert!(gate(&with(-60.0), "A", 2.0), "driver: U 780 > 315 and health -60 > -259");
    // Without R-reto in the table (older exams) the health condition is not applied.
    let mut t = vec![HEADER.to_string()];
    for s in 0..10 {
        t.push(row_h("A", "C1-A", s, 780.0, -374.0));
        t.push(row_h("R0", "R0", s, 0.0, 0.0));
        t.push(row_h("R2", "R2", s, 150.0, -18.0));
        t.push(row_h("R1", "R1-A", s, 10.0, 0.0));
    }
    let old = seed_table(&parse_csv(&t.join("\n")).unwrap(), "test", &["A".to_string()]);
    assert!(gate(&old, "A", 2.0));
}

fn seeds_with_health(winner_health: f64, second_health: f64, a_gate_ok: bool) -> Vec<SeedTable> {
    [0.0, 1.0, 2.0]
        .iter()
        .map(|k| {
            let mut t = vec![HEADER.to_string()];
            for s in 0..10 {
                let a = 100.0 + s as f64 + k;
                t.push(row_h("A", "C1-A", s, a, winner_health + k));
                t.push(row_h("B", "C1-B", s, 50.0, second_health));
                t.push(row_h("R0", "R0", s, 0.0, 0.0));
                t.push(row_h("R2", "R2", s, 5.0, 0.0));
                t.push(row_h("R1", "R1-A", s, 10.0, 0.0));
                t.push(row_h("R1", "R1-B", s, 20.0, 0.0));
                if !a_gate_ok {
                    t.push(row_h("R-reto", "R-reto", s, 500.0, 0.0));
                }
            }
            seed_table(&parse_csv(&t.join("\n")).unwrap(), "test", &groups())
        })
        .collect()
}

/// Review M-2 / MEDIUM-3: the verdict reads the health gate of the closing rule.
#[test]
fn verdict_refuses_a_winner_with_worse_health_beyond_noise() {
    let ok = seeds_with_health(-10.0, -10.0, true);
    let spreads: Vec<SeedSpread> = groups().iter().map(|g| spread(&ok, g, 2.0)).collect();
    let v = verdict(&ok, &spreads, 0.05);
    assert!(v.health_not_worse && v.winner_candidate, "{v:?}");
    // Winner loses 300 %/h more than the second, between-seed SD of the difference = 1.
    let bad = seeds_with_health(-310.0, -10.0, true);
    let spreads: Vec<SeedSpread> = groups().iter().map(|g| spread(&bad, g, 2.0)).collect();
    let v = verdict(&bad, &spreads, 0.05);
    assert_eq!(v.health_diff_per_seed, vec![-300.0, -299.0, -298.0]);
    assert!(!v.health_not_worse && !v.winner_candidate, "{v:?}");
}

/// Review HIGH-3: the panel said "portão ✘" and "candidato a vencedor" for one group.
#[test]
fn verdict_requires_the_winner_gate_in_every_seed() {
    let seeds = seeds_with_health(-10.0, -10.0, false);
    let spreads: Vec<SeedSpread> = groups().iter().map(|g| spread(&seeds, g, 2.0)).collect();
    let v = verdict(&seeds, &spreads, 0.05);
    assert!(v.positive_in_all_seeds && v.effect > v.threshold, "the U part alone would pass");
    assert!(!v.winner_gate_all_seeds && !v.winner_candidate, "{v:?}");
}

/// Review MEDIUM-3: the re-run in new seeds keeps the names of the first verdict.
#[test]
fn confirmation_reads_the_named_pair_in_the_new_seeds() {
    let seeds = seeds_with_health(-10.0, -10.0, true);
    let c = confirmation(&seeds, "A", "B");
    assert!(c.confirmed && c.paired_diff_per_seed == vec![54.5, 55.5, 56.5], "{c:?}");
    assert!(!confirmation(&seeds, "B", "A").confirmed);
}

/// Review HIGH-1 / M-3: reverse U and metres and U per initial body reach the table.
#[test]
fn reverse_and_body_columns_reach_the_line() {
    let header = format!("{HEADER},u_reverse_m,reverse_odometer_m");
    let mut t = vec![header];
    for s in 0..8 {
        let u = if s % 4 == 2 { 15.0 } else { 90.0 };
        t.push(format!("A,C1-A,00,default,{s},0,{},test,{u},{u},-1,100,0.5,1,0,30,40", s % 4));
        t.push(format!("R0,R0,00,parked,{s},0,{},test,0,0,0,100,0,0,0,0,0", s % 4));
    }
    let rows = parse_csv(&t.join("\n")).unwrap();
    let st = seed_table(&rows, "test", &["A".to_string()]);
    let a = &st.groups[0];
    assert_eq!((a.u_reverse_m, a.reverse_odometer_m), (30.0, 40.0));
    assert_eq!(a.u_by_body, vec![90.0, 90.0, 15.0, 90.0], "body 2 (fatigue 0.7) slows the car");
}
