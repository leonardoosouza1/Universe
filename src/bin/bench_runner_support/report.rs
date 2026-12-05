//! Panel inputs read from a finished seed (curves, map, replay paths, facts) and the
//! cross-seed combination.
use super::etapa::{sha256_hex, Etapa};
use super::exam::{self, Canaries, SeedTable};
use super::panel::{self, Curve, Map, Panel, Path};
use super::run::{read_json_pub as read_json, Seed};

/// Per-generation curves of every group from the stage outputs.
pub fn curves(stage_dir: &str, groups: &[String], generations: usize) -> Vec<Curve> {
    let mut c = vec![Curve::default(); groups.len()];
    for g in 0..generations {
        let gj = read_json(&format!("{stage_dir}/bench_groups_gen{g:04}.json")).ok();
        let table = std::fs::read_to_string(format!("{stage_dir}/bench_table_gen{g:04}.csv"))
            .ok()
            .and_then(|t| exam::parse_csv(&t).ok())
            .unwrap_or_default();
        for (j, name) in groups.iter().enumerate() {
            let pick = |k: &str| gj.as_ref().and_then(|v| {
                v["groups"].as_array()?.iter().find(|x| x["name"] == name.as_str())?[k].as_f64()
            });
            c[j].champion_u.push(pick("champion_score_u_m").unwrap_or(f64::NAN));
            c[j].median_u.push(pick("score_median_u_m").unwrap_or(f64::NAN));
            let col = |k: &str| exam::median(&table.iter().filter(|r| r.group == *name).map(|r| r.num(k)).collect::<Vec<_>>());
            c[j].health_rate.push(col("health_rate_pct_per_h"));
            c[j].metabolic_w.push(col("metabolic_rate_w"));
        }
    }
    c
}

pub fn map(stage_dir: &str, exam_file: &str) -> Result<Map, String> {
    let m = read_json(&format!("{stage_dir}/bench_map.json"))?;
    let x = read_json(exam_file)?;
    let pair = |v: &serde_json::Value| [v[0].as_f64().unwrap_or(0.0) as f32, v[1].as_f64().unwrap_or(0.0) as f32];
    Ok(Map {
        size: m["size"].as_u64().ok_or("map size")? as usize,
        cell_m: m["cell_m"].as_f64().ok_or("map cell")? as f32,
        road_runs: m["road_runs"].as_array().ok_or("map runs")?.iter()
            .map(|r| [r[0].as_u64().unwrap_or(0) as usize, r[1].as_u64().unwrap_or(0) as usize, r[2].as_u64().unwrap_or(0) as usize])
            .collect(),
        stations: x["world"]["stations"].as_array().ok_or("exam stations")?.iter().map(pair).collect(),
        home: pair(&x["world"]["home"]),
    })
}

/// Champion paths from the chosen-car replay (slot = replay being index), and the
/// largest relative gap between the replay path length and the table odometer.
pub fn paths(replay_dir: &str, groups: &[String], keep: &dyn Fn(&str) -> bool) -> Result<(Vec<Path>, f64, usize), String> {
    let manifest = read_json(&format!("{replay_dir}/bench_table_gen0000.json"))?;
    let table = exam::parse_csv(&std::fs::read_to_string(format!("{replay_dir}/exam_table.csv")).map_err(|e| e.to_string())?)?;
    let mut reader = universe::replay::ReplayReader::open(std::path::Path::new(&format!("{replay_dir}/gen0000.replay")))
        .map_err(|e| format!("replay: {e}"))?;
    let frames = reader.all_frames();
    let mut out = Vec::new();
    let mut worst_gap: f64 = 0.0;
    let mut checked = 0;
    for slot in manifest["slot_map"].as_array().ok_or("slot_map")? {
        let (idx, group, genome, scenario) = (
            slot[0].as_u64().unwrap_or(0) as usize,
            slot[1].as_str().unwrap_or(""),
            slot[2].as_str().unwrap_or(""),
            slot[3].as_u64().unwrap_or(0) as usize,
        );
        let Some(f) = frames.get(idx) else { continue };
        let pts: Vec<[f32; 2]> = f.iter().map(|q| [q.pos[0], q.pos[2]]).collect();
        let length: f64 = pts.windows(2).map(|w| ((w[1][0] - w[0][0]) as f64).hypot((w[1][1] - w[0][1]) as f64)).sum();
        if let Some(row) = table.iter().find(|r| r.genome == genome && r.scenario == scenario) {
            let odo = row.num("odometer_m");
            if odo > 20.0 {
                worst_gap = worst_gap.max((length - odo).abs() / odo);
                checked += 1;
            }
        }
        if keep(genome) {
            let gi = groups.iter().position(|g| g == group).unwrap_or(0);
            // Review MEDIUM-6: gear 0 is reverse in the resident gearbox; the replay
            // frame keeps the gear even though the organism path never sets the
            // legacy "reversing" safety bit, so the panel marks reverse from the gear.
            let reverse: Vec<bool> = f.iter().map(|q| q.gear == 0).step_by(4).collect();
            out.push(Path { group: gi, label: genome.into(), scenario, points: pts.into_iter().step_by(4).collect(), reverse });
        }
    }
    Ok((out, worst_gap, checked))
}

fn file_sha(path: &str) -> String {
    std::fs::read(path).map(|b| sha256_hex(&b)).unwrap_or_else(|_| "ausente".into())
}

/// Seconds per generation and car-ticks/s measured by gpu_evolve (`[taxi-runtime]`).
pub fn speed(stage_dir: &str, cars_ticks: f64) -> (usize, f64, f64) {
    let mut secs = std::collections::BTreeMap::new();
    if let Ok(dir) = std::fs::read_dir(stage_dir) {
        for d in dir.flatten() {
            let name = d.file_name().into_string().unwrap_or_default();
            if name.starts_with("stdout-gen") {
                for line in std::fs::read_to_string(d.path()).unwrap_or_default().lines() {
                    if let Some((g, s)) = super::gpu::generation_seconds(line) {
                        secs.insert(g, s);
                    }
                }
            }
        }
    }
    let v: Vec<f64> = secs.values().copied().collect();
    let med = exam::median(&v);
    (v.len(), med, cars_ticks / med)
}

pub fn seed_panel(s: &Seed, tables: &[&SeedTable], canaries: &Canaries, replay_dir: &str, generations_dir: Option<&str>) -> Result<(), String> {
    let e = s.e;
    let groups: Vec<String> = e.groups()?.into_iter().map(|g| g.name).collect();
    let stage = format!("{}/stage", s.dir);
    let m = map(&stage, &e.exam.file)?;
    let (paths, gap, checked) = paths(replay_dir, &groups, &|g| g.starts_with("C1-"))?;
    let generation_paths = generation_paths(generations_dir, &groups, &e.replay.generations)?;
    let (n, sec, rate) = speed(&stage, (e.beings() * e.ticks_per_life) as f64);
    let facts = vec![
        ("etapa".to_string(), format!("{} · sha256 {}", e.stage, s.etapa_sha)),
        ("binário".into(), format!("{} · sha256 {}", e.binary, file_sha(&e.binary))),
        ("semente".into(), s.seed.to_string()),
        ("tamanho".into(), format!("{} grupos × {} genomas × {} cenários = {} carros · {} ticks ({} s) · {} gerações",
            groups.len(), e.genomes_per_group(), e.scenarios_per_generation, e.beings(), e.ticks_per_life,
            e.ticks_per_life / 64, e.generations)),
        ("velocidade (modo fantasma, medida)".into(), format!("{} s por geração (mediana de {n}) · {} carro·ticks/s",
            panel::num(sec, 1), panel::num(rate, 0))),
        ("prova".into(), format!("{} · sha256 {}", e.exam.file, e.exam.sha256)),
        ("replay".into(), format!("{replay_dir}/gen0000.replay · comprimento do caminho × odômetro da tabela: maior diferença {}% em {checked} carros",
            panel::num(100.0 * gap, 1))),
        ("congelado".into(), e.frozen.description.join(" · ")),
        ("pré-registro".into(), format!("{} · sha256 {}", e.prereg, file_sha(&e.prereg))),
    ];
    let p = Panel {
        title: format!("{} · semente {} · bancada carro-vivo", e.stage, s.seed),
        question: e.question.clone(),
        curves: curves(&stage, &groups, e.generations),
        groups,
        tables: tables.to_vec(),
        canaries: Some(canaries),
        map: Some(&m),
        paths,
        generation_paths,
        spreads: vec![],
        verdict: None,
        facts,
    };
    std::fs::write(format!("{}/painel.html", s.dir), panel::render(&p)).map_err(|x| x.to_string())
}

/// Cross-seed table and panel from finished seed directories.
pub fn combine(e: &Etapa, etapa_sha: &str, runs: &[String], out: &str) -> Result<bool, String> {
    let groups: Vec<String> = e.groups()?.into_iter().map(|g| g.name).collect();
    let split = &e.exam.never_seen_split;
    let mut tables = Vec::new();
    let mut stop = false;
    for r in runs {
        let rows = exam::parse_csv(&std::fs::read_to_string(format!("{r}/exam_{split}.csv")).map_err(|x| format!("{r}: {x}"))?)?;
        let t = exam::seed_table(&rows, split, &groups);
        stop |= exam::canaries(&rows, &t, &groups, e.closing_rule.canary_r0_fraction).stop;
        tables.push(t);
    }
    let spreads: Vec<_> = groups.iter().map(|g| exam::spread(&tables, g, e.closing_rule.gate_champion_over_r1)).collect();
    let verdict = exam::verdict(&tables, &spreads, e.closing_rule.winner_min_effect);
    std::fs::create_dir_all(out).map_err(|x| x.to_string())?;
    std::fs::write(format!("{out}/entre-sementes.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "etapa_sha256": etapa_sha, "runs": runs, "spreads": spreads, "verdict": verdict, "any_canary_stop": stop,
    })).unwrap()).map_err(|x| x.to_string())?;
    let mut curves_all = vec![Curve::default(); groups.len()];
    if let Some(first) = runs.first() {
        curves_all = curves(&format!("{first}/stage"), &groups, e.generations);
    }
    let m = map(&format!("{}/stage", runs[0]), &e.exam.file).ok();
    let p = Panel {
        title: format!("{} · {} sementes · bancada carro-vivo", e.stage, runs.len()),
        question: e.question.clone(),
        groups,
        curves: curves_all,
        tables: vec![],
        canaries: None,
        map: m.as_ref(),
        paths: paths(&format!("{}/replay", runs[0]), &e.groups()?.into_iter().map(|g| g.name).collect::<Vec<_>>(), &|g| g.starts_with("C1-")).map(|p| p.0).unwrap_or_default(),
        generation_paths: vec![],
        spreads,
        verdict: Some(&verdict),
        facts: runs.iter().enumerate().map(|(i, r)| (format!("semente {}", i + 1), format!("{r}/painel.html"))).collect(),
    };
    std::fs::write(format!("{out}/painel.html"), panel::render(&p)).map_err(|x| x.to_string())?;
    Ok(stop)
}

/// Paths of the generation replay (review MEDIUM-4): one list per declared generation,
/// labels `gNNNN-<group>`.
pub fn generation_paths(dir: Option<&str>, groups: &[String], generations: &[usize]) -> Result<Vec<(usize, Vec<Path>)>, String> {
    let Some(dir) = dir else { return Ok(vec![]) };
    let (all, _, _) = paths(dir, groups, &|g| g.starts_with('g'))?;
    Ok(generations
        .iter()
        .map(|generation| {
            let prefix = format!("g{generation:04}-");
            (*generation, all.iter().filter(|p| p.label.starts_with(&prefix)).cloned().collect())
        })
        .collect())
}

/// Closing rule part 3 (review MEDIUM-3): if the cross-seed verdict names a candidate,
/// run the winner and the second from zero in `closing_rule.confirm_seeds` (derived stage
/// file, same world/life/exam) and check the paired difference stays > 0 in every new
/// seed. Writes `confirmacao.json` and the panel. Returns `true` on a canary STOP.
pub fn confirm(etapa_path: &str, from: &str, out: &str) -> Result<bool, String> {
    let verdict = read_json(&format!("{from}/entre-sementes.json"))?;
    let v = &verdict["verdict"];
    std::fs::create_dir_all(out).map_err(|x| x.to_string())?;
    let (winner, second) = (v["winner"].as_str().unwrap_or(""), v["second"].as_str().unwrap_or(""));
    if v["winner_candidate"] != true {
        let note = serde_json::json!({"run": false, "reason": "sem candidato a vencedor: não há re-rodada", "winner": winner, "second": second});
        std::fs::write(format!("{out}/confirmacao.json"), serde_json::to_vec_pretty(&note).unwrap()).map_err(|x| x.to_string())?;
        println!("[confirma] sem candidato a vencedor ({winner} vs {second}): nada a re-rodar");
        return Ok(false);
    }
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(etapa_path).map_err(|x| x.to_string())?).map_err(|x| x.to_string())?;
    let derived = super::etapa::derive_confirm(&raw, winner, second)?;
    let path = format!("{out}/etapa-confirma.json");
    let bytes = serde_json::to_vec_pretty(&derived).unwrap();
    match std::fs::read(&path) {
        Ok(old) if old != bytes => return Err(format!("{path} differs: another re-run lives here")),
        Ok(_) => {}
        Err(_) => std::fs::write(&path, &bytes).map_err(|x| x.to_string())?,
    }
    let (ce, sha) = Etapa::load(&path)?;
    let mut runs = Vec::new();
    for seed in &ce.seeds {
        let dir = format!("{out}/seed{seed}");
        std::fs::create_dir_all(&dir).map_err(|x| x.to_string())?;
        let dir = std::fs::canonicalize(&dir).map_err(|x| x.to_string())?.to_string_lossy().into_owned();
        let s = Seed { e: &ce, etapa_sha: sha.clone(), seed: *seed, dir: dir.clone() };
        if s.all()? {
            return Ok(true);
        }
        runs.push(dir);
    }
    let split = &ce.exam.never_seen_split;
    let groups: Vec<String> = ce.groups()?.into_iter().map(|g| g.name).collect();
    let mut tables = Vec::new();
    for r in &runs {
        let rows = exam::parse_csv(&std::fs::read_to_string(format!("{r}/exam_{split}.csv")).map_err(|x| format!("{r}: {x}"))?)?;
        tables.push(exam::seed_table(&rows, split, &groups));
    }
    let c = exam::confirmation(&tables, winner, second);
    std::fs::write(format!("{out}/confirmacao.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "run": true, "etapa_confirma_sha256": sha, "runs": runs, "confirmation": c,
    })).unwrap()).map_err(|x| x.to_string())?;
    let stop = combine(&ce, &sha, &runs, &format!("{out}/entre-sementes"))?;
    println!("[confirma] {winner} − {second} por semente nova: {:?} → {}", c.paired_diff_per_seed,
        if c.confirmed { "vitória confirmada" } else { "NÃO confirmada" });
    Ok(stop)
}
