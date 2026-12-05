//! One seed of a stage: evolve all groups (lock chunks, checkpoint, resume), exam on the
//! never-seen scenarios (and the reported splits), canaries, chosen-car replay, panel.
use std::collections::BTreeMap;
use std::time::Instant;

use super::etapa::{sha256_hex, Etapa};
use super::exam::{self, Row};
use super::gpu;

pub struct Seed<'a> {
    pub e: &'a Etapa,
    pub etapa_sha: String,
    pub seed: u64,
    pub dir: String,
}

fn say(dir: &str, msg: &str) {
    println!("{msg}");
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/runner.log")) {
        writeln!(f, "{msg}").ok();
    }
}

fn read_json(path: &str) -> Result<serde_json::Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))
}

impl Seed<'_> {
    fn stage_dir(&self) -> String {
        format!("{}/stage", self.dir)
    }

    fn tag(&self) -> String {
        format!("[{} s{}]", self.e.stage, self.seed)
    }

    /// Newest complete checkpoint: the generation it is for.
    pub fn checkpoint(&self) -> Option<usize> {
        let root = format!("{}/bench_checkpoint", self.stage_dir());
        std::fs::read_dir(&root)
            .ok()?
            .filter_map(|d| d.ok()?.file_name().into_string().ok())
            .filter_map(|n| n.strip_prefix("gen")?.parse::<usize>().ok())
            .filter(|g| std::path::Path::new(&format!("{root}/gen{g:04}/manifest.json")).exists())
            .max()
    }

    /// Evolution of every group, `generations_per_lock` generations per process.
    pub fn stage(&self) -> Result<(), String> {
        let e = self.e;
        std::fs::create_dir_all(self.stage_dir()).map_err(|x| x.to_string())?;
        let groups_path = format!("{}/stage-groups.json", self.dir);
        let groups_bytes = serde_json::to_vec_pretty(&e.groups).unwrap();
        match std::fs::read(&groups_path) {
            Ok(old) if old != groups_bytes => return Err(format!("{groups_path} differs from the stage file: another run lives here")),
            Ok(_) => {}
            Err(_) => std::fs::write(&groups_path, &groups_bytes).map_err(|x| x.to_string())?,
        }
        let mut stalls = 0;
        loop {
            let done = self.checkpoint().unwrap_or(0);
            if done >= e.generations {
                say(&self.dir, &format!("{} evolução completa: {} gerações", self.tag(), e.generations));
                return Ok(());
            }
            let chunk = e.gpu.generations_per_lock.min(e.generations - done);
            let mut args = e.common_args();
            args.extend([
                "--ghost-bench".into(), e.scenarios_per_generation.to_string(),
                "--bench-stage".into(), groups_path.clone(),
                "--beings".into(), e.beings().to_string(),
                "--seed".into(), self.seed.to_string(),
                "--bench-checkpoint".into(), "--replay-gens".into(), "none".into(),
                "--gens".into(), chunk.to_string(),
            ]);
            if done > 0 {
                args.extend(["--bench-resume".into(), format!("{}/bench_checkpoint/gen{done:04}", self.stage_dir())]);
            }
            say(&self.dir, &format!("{} gerações {done}..{} (trava da GPU)", self.tag(), done + chunk - 1));
            let log = format!("{}/stdout-gen{done:04}.log", self.stage_dir());
            let mut gen_s = BTreeMap::new();
            let tag = self.tag();
            let out = gpu::run(e, &args, &self.stage_dir(), &log, |line| {
                if let Some((g, s)) = gpu::generation_seconds(line) {
                    gen_s.insert(g, s);
                }
                if let Some(next) = gpu::checkpoint_line(line) {
                    let g = next - 1;
                    let progress = self.progress_line(g, gen_s.get(&g).copied());
                    say(&self.dir, &format!("{tag} ger {g:>3}/{} {progress}", e.generations));
                }
            })?;
            let after = self.checkpoint().unwrap_or(0);
            self.record_chunk(done, chunk, after, &out)?;
            if out.code == 75 {
                return Err("GPU lock not acquired in time (flock -E 75)".into());
            }
            if after == done {
                stalls += 1;
                say(&self.dir, &format!("{} processo saiu com rc={} sem avançar", self.tag(), out.code));
                if stalls >= 2 || out.code != 124 {
                    return Err(format!("stage process rc={} without progress; see {log}", out.code));
                }
            } else {
                stalls = 0;
                if out.code != 0 && out.code != 124 {
                    return Err(format!("stage process rc={} after gen {after}; rerun to resume", out.code));
                }
            }
        }
    }

    fn progress_line(&self, g: usize, secs: Option<f64>) -> String {
        let path = format!("{}/bench_groups_gen{g:04}.json", self.stage_dir());
        let Ok(v) = read_json(&path) else { return String::new() };
        let parts: Vec<String> = v["groups"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|x| format!("{} {:.0}", x["name"].as_str().unwrap_or("?").split('-').next().unwrap_or("?"),
                        x["champion_score_u_m"].as_f64().unwrap_or(f64::NAN)))
                    .collect()
            })
            .unwrap_or_default();
        let rate = secs.map_or(String::new(), |s| {
            format!("  {s:.1} s/ger · {:.0} carro·ticks/s", (self.e.beings() * self.e.ticks_per_life) as f64 / s)
        });
        format!("campeão U(m): {}{rate}", parts.join(" | "))
    }

    fn record_chunk(&self, from: usize, chunk: usize, after: usize, out: &gpu::Outcome) -> Result<(), String> {
        let path = format!("{}/timing.jsonl", self.dir);
        let line = serde_json::json!({"from": from, "requested": chunk, "reached": after, "rc": out.code,
            "wall_s": out.wall_s, "first_output_s": out.first_line_s});
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|x| x.to_string())?;
        writeln!(f, "{line}").map_err(|x| x.to_string())
    }

    /// Population list of the exam: top-k elites of each group (final checkpoint, copied
    /// to `champions/`), R0, R2 and the founder R1 of each group.
    pub fn exam_list(&self) -> Result<String, String> {
        let e = self.e;
        let groups = e.groups()?;
        let gpg = e.genomes_per_group();
        let ckpt = format!("{}/bench_checkpoint/gen{:04}", self.stage_dir(), e.generations);
        let dir = format!("{}/champions", self.dir);
        std::fs::create_dir_all(&dir).map_err(|x| x.to_string())?;
        let mut list = String::from("# label group arch path\n");
        for (j, g) in groups.iter().enumerate() {
            for r in 0..e.exam.champions_per_group {
                let src = format!("{ckpt}/g{:04}.bin", j * gpg + r);
                let dst = format!("{dir}/C{}-{}.bin", r + 1, g.name);
                std::fs::copy(&src, &dst).map_err(|x| format!("{src}: {x}"))?;
                list += &format!("C{}-{} {} {} {dst}\n", r + 1, g.name, g.name, g.arch);
            }
            // The elite #1 must be the genome the stage recorded as this group's champion.
            let recorded = format!("{}/bench_champions/gen{:04}-{}.bin", self.stage_dir(), e.generations - 1, g.name);
            let (a, b) = (std::fs::read(&recorded).map_err(|x| format!("{recorded}: {x}"))?, std::fs::read(format!("{dir}/C1-{}.bin", g.name)).unwrap());
            if a != b {
                return Err(format!("C1-{} differs from {recorded}: checkpoint order broken", g.name));
            }
        }
        let refs = &e.references;
        list += &format!("R0 R0 {} {}\n", refs.r0.arch, refs.r0.genome);
        list += &format!("R2 R2 {} {}\n", refs.r2.arch, refs.r2.genome);
        if let Some(r) = refs.r_straight.as_ref() {
            list += &format!("{0} {0} {1} {2}\n", exam::R_STRAIGHT, r.arch, r.genome);
        }
        let founders = std::fs::read_to_string(format!("{}/bench_founders/founders.list", self.stage_dir())).map_err(|x| x.to_string())?;
        for line in founders.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split_whitespace().collect();
            list += &format!("{} R1 {} {}\n", f[0], f[2], f[3]);
        }
        let path = format!("{}/exam-population.list", self.dir);
        std::fs::write(&path, &list).map_err(|x| x.to_string())?;
        Ok(path)
    }

    /// Exam of one split, cut into processes of at most `exam_cars_per_lock` cars.
    pub fn exam(&self, split: &str, list: &str) -> Result<Vec<Row>, String> {
        let e = self.e;
        let entries: Vec<String> = std::fs::read_to_string(list).map_err(|x| x.to_string())?
            .lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')).map(String::from).collect();
        let scenarios = exam_split_size(&e.exam.file, split)?;
        let per_proc = (e.gpu.exam_cars_per_lock / scenarios).max(1);
        let mut rows = Vec::new();
        for (k, part) in entries.chunks(per_proc).enumerate() {
            let out = format!("{}/exam/{split}-{k}", self.dir);
            let done = format!("{out}/exam_table.csv");
            if !std::path::Path::new(&format!("{out}/exam_table.json")).exists() {
                let _ = std::fs::remove_dir_all(&out);
                std::fs::create_dir_all(&out).map_err(|x| x.to_string())?;
                let sub = format!("{out}/population.list");
                std::fs::write(&sub, part.join("\n") + "\n").map_err(|x| x.to_string())?;
                let cars = part.len() * scenarios;
                let mut args = e.common_args();
                args.extend([
                    "--ghost-bench".into(), "1".into(), "--bench-eval".into(), split.into(),
                    "--bench-population".into(), sub, "--beings".into(), cars.min(e.gpu.cars_per_batch).to_string(),
                    "--seed".into(), self.seed.to_string(), "--replay-gens".into(), "none".into(),
                ]);
                say(&self.dir, &format!("{} prova {split} parte {k}: {} genomas × {scenarios} cenários = {cars} carros", self.tag(), part.len()));
                let o = gpu::run(e, &args, &out, &format!("{out}/stdout.log"), |_| {})?;
                if o.code != 0 {
                    return Err(format!("exam {split}-{k} rc={}; rerun to resume", o.code));
                }
            }
            rows.extend(exam::parse_csv(&std::fs::read_to_string(&done).map_err(|x| format!("{done}: {x}"))?)?);
        }
        rows.sort_by(|a, b| (&a.group, &a.genome, a.scenario).cmp(&(&b.group, &b.genome, b.scenario)));
        Ok(rows)
    }

    /// Replay of the chosen cars: champion #1 of each group, R0 and each group's R1, on
    /// the declared scenarios. One process, one batch, slot = being index of the replay.
    pub fn replay(&self, list: &str) -> Result<String, String> {
        let chosen: Vec<String> = std::fs::read_to_string(list).map_err(|x| x.to_string())?
            .lines()
            .filter(|l| l.starts_with("C1-") || l.starts_with("R0 ") || l.starts_with("R1-") || l.starts_with("R-reto "))
            .map(String::from)
            .collect();
        self.replay_cars(&format!("{}/replay", self.dir), chosen)
    }

    /// Review MEDIUM-4: the champion of every group at the declared stage generations
    /// (`replay.generations`, e.g. 0/30/59), plus R0 and R-reto, driven on the replay
    /// scenarios: the owner sees the evolution, not only the end. Labels `gNNNN-<group>`.
    pub fn replay_generations(&self, list: &str) -> Result<Option<String>, String> {
        let e = self.e;
        if e.replay.generations.is_empty() {
            return Ok(None);
        }
        let mut chosen = Vec::new();
        for generation in &e.replay.generations {
            for g in e.groups()? {
                let path = format!("{}/bench_champions/gen{generation:04}-{}.bin", self.stage_dir(), g.name);
                if !std::path::Path::new(&path).exists() {
                    return Err(format!("{path} missing: stage generation {generation} was not recorded"));
                }
                chosen.push(format!("g{generation:04}-{0} {0} {1} {path}", g.name, g.arch));
            }
        }
        chosen.extend(
            std::fs::read_to_string(list).map_err(|x| x.to_string())?
                .lines()
                .filter(|l| l.starts_with("R0 ") || l.starts_with("R-reto "))
                .map(String::from),
        );
        self.replay_cars(&format!("{}/replay-geracoes", self.dir), chosen).map(Some)
    }

    fn replay_cars(&self, out: &str, chosen: Vec<String>) -> Result<String, String> {
        let e = self.e;
        let out = out.to_string();
        if std::path::Path::new(&format!("{out}/exam_table.json")).exists() {
            return Ok(out);
        }
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).map_err(|x| x.to_string())?;
        let sub = format!("{out}/population.list");
        std::fs::write(&sub, chosen.join("\n") + "\n").map_err(|x| x.to_string())?;
        let ids: Vec<String> = e.replay.scenarios.iter().map(|s| s.to_string()).collect();
        let cars = chosen.len() * ids.len();
        let mut args = e.common_args();
        args.extend([
            "--ghost-bench".into(), "1".into(), "--bench-eval".into(), format!("ids:{}", ids.join(",")),
            "--bench-population".into(), sub, "--beings".into(), cars.to_string(),
            "--seed".into(), self.seed.to_string(), "--replay-gens".into(), "0".into(),
        ]);
        say(&self.dir, &format!("{} replay: {} carros escolhidos × {} cenários = {cars}", self.tag(), chosen.len(), ids.len()));
        let o = gpu::run(e, &args, &out, &format!("{out}/stdout.log"), |_| {})?;
        if o.code != 0 {
            return Err(format!("replay rc={}", o.code));
        }
        Ok(out)
    }

    /// Whole seed: stage, exam, table, canaries, replay, panel. Returns `true` on STOP.
    pub fn all(&self) -> Result<bool, String> {
        let t0 = Instant::now();
        self.stage()?;
        let list = self.exam_list()?;
        let groups: Vec<String> = self.e.groups()?.into_iter().map(|g| g.name).collect();
        let mut splits = vec![self.e.exam.never_seen_split.clone()];
        splits.extend(self.e.exam.also_report.iter().cloned());
        let mut tables = Vec::new();
        for split in &splits {
            let rows = self.exam(split, &list)?;
            let text = std::fs::read_to_string(format!("{}/exam/{split}-0/exam_table.csv", self.dir)).map_err(|x| x.to_string())?;
            let header = text.lines().next().unwrap_or("");
            let body: Vec<String> = rows.iter().map(|r| header.split(',').map(|h| r.cols[h].clone()).collect::<Vec<_>>().join(",")).collect();
            let merged = format!("{header}\n{}\n", body.join("\n"));
            std::fs::write(format!("{}/exam_{split}.csv", self.dir), &merged).map_err(|x| x.to_string())?;
            say(&self.dir, &format!("{} prova {split}: {} linhas, sha256 {}", self.tag(), rows.len(), sha256_hex(merged.as_bytes())));
            tables.push((rows.clone(), exam::seed_table(&rows, split, &groups)));
        }
        let (rows0, t0_table) = &tables[0];
        let canaries = exam::canaries(rows0, t0_table, &groups, self.e.closing_rule.canary_r0_fraction);
        std::fs::write(format!("{}/table_{}.json", self.dir, splits[0]),
            serde_json::to_vec_pretty(&serde_json::json!({"table": t0_table, "canaries": canaries})).unwrap())
            .map_err(|x| x.to_string())?;
        let replay = self.replay(&list)?;
        let replay_gens = self.replay_generations(&list)?;
        let stop = canaries.stop;
        if stop {
            std::fs::write(format!("{}/STOP", self.dir), serde_json::to_vec_pretty(&canaries).unwrap()).ok();
        }
        let tabs: Vec<&exam::SeedTable> = tables.iter().map(|t| &t.1).collect();
        super::report::seed_panel(self, &tabs, &canaries, &replay, replay_gens.as_deref())?;
        say(&self.dir, &format!("{} pronto em {:.0} s · canários: {}", self.tag(), t0.elapsed().as_secs_f64(),
            if stop { "PARE" } else { "ok" }));
        Ok(stop)
    }
}

/// Number of exam scenarios in a split (`ids:` lists count their ids).
pub fn exam_split_size(exam_file: &str, split: &str) -> Result<usize, String> {
    let v = read_json(exam_file)?;
    let all = v["scenarios"].as_array().ok_or("exam: scenarios")?;
    Ok(match split {
        "all" => all.len(),
        s if s.starts_with("ids:") => s[4..].split(',').count(),
        s => all.iter().filter(|x| x["split"] == s).count(),
    })
}

pub fn read_json_pub(path: &str) -> Result<serde_json::Value, String> {
    read_json(path)
}
