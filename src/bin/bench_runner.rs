//! carro-vivo stage runner (#274). Host only: every GPU step is a `gpu_evolve` process
//! under the shared GPU lock (`bench_runner_support/gpu.rs`).
//!
//! Owner's words: "uns 100, 200 cenários e avaliar como cada um se sai [...] vai ser o
//! mesmo mundo [...] E vários modelos ao mesmo tempo [...] Sempre o campeão ia para
//! frente e isso melhorava mais o grupo dos modelos." The stage file says what one stage
//! asks; this binary runs it, resumes it after a kill, examines it and draws the panel.
//!
//! ```text
//! bench_runner seed    --etapa F --seed S --run DIR   evolve + exam + canaries + replay + panel (resumable)
//! bench_runner combine --etapa F --runs D1,D2,D3 --out DIR   table and panel between seeds
//! bench_runner panel   --etapa F --seed S --run DIR   redraw a finished seed (no GPU)
//! bench_runner r4      --etapa F --out DIR            R4: stage binary == HEAD binary with every new flag off
//! bench_runner confirm --etapa F --from COMBINED --out DIR   re-run winner and 2nd in closing_rule.confirm_seeds
//! ```
//! Exit codes: 0 ok, 1 error (rerun resumes), 3 canary STOP.
mod bench_runner_support;

use bench_runner_support::{etapa::Etapa, exam, gpu, report, run::Seed};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn need(args: &[String], flag: &str) -> String {
    arg(args, flag).unwrap_or_else(|| {
        eprintln!("bench_runner: {flag} is required");
        std::process::exit(2);
    })
}

/// R4: the stage binary and the HEAD binary, every new flag off, same arguments: every
/// output file must have the same sha256.
fn r4(e: &Etapa, out: &str) -> Result<bool, String> {
    let r = &e.references.r4;
    let mut same = true;
    let mut lines = Vec::new();
    let dirs = [(format!("{out}/r4-head"), r.head_binary.clone()), (format!("{out}/r4-stage"), e.binary.clone())];
    for (dir, bin) in &dirs {
        if std::path::Path::new(&format!("{dir}/.done")).exists() {
            continue;
        }
        let _ = std::fs::remove_dir_all(dir);
        let mut ee = e.clone();
        ee.binary = bin.clone();
        let o = gpu::run(&ee, &r.args, dir, &format!("{dir}.log"), |_| {})?;
        if o.code != 0 {
            return Err(format!("R4 {bin} rc={}", o.code));
        }
        std::fs::write(format!("{dir}/.done"), "").ok();
    }
    let list = |d: &str| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(d).map(|it| it.flatten().filter_map(|x| x.file_name().into_string().ok())
            .filter(|n| n != ".done").collect()).unwrap_or_default();
        v.sort();
        v
    };
    let (a, b) = (list(&dirs[0].0), list(&dirs[1].0));
    if a != b {
        same = false;
        lines.push(format!("file sets differ: {a:?} vs {b:?}"));
    }
    let mut equal = 0;
    for name in &a {
        let (x, y) = (std::fs::read(format!("{}/{name}", dirs[0].0)), std::fs::read(format!("{}/{name}", dirs[1].0)));
        match (x, y) {
            (Ok(x), Ok(y)) if x == y => equal += 1,
            _ => {
                same = false;
                lines.push(format!("differs: {name}"));
            }
        }
    }
    let verdict = serde_json::json!({"identical": same, "files_equal": equal, "files": a.len(), "differences": lines,
        "head": r.head_binary, "stage": e.binary, "args": r.args});
    std::fs::write(format!("{out}/r4.json"), serde_json::to_vec_pretty(&verdict).unwrap()).map_err(|x| x.to_string())?;
    println!("[{}] R4 gene-desligado: {equal}/{} arquivos idênticos -> {}", e.stage, a.len(), if same { "ok" } else { "DIFERENTE" });
    Ok(same)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).cloned().unwrap_or_default();
    let path = need(&args, "--etapa");
    let (e, sha) = Etapa::load(&path).unwrap_or_else(|x| {
        eprintln!("bench_runner: {x}");
        std::process::exit(2);
    });
    let result: Result<bool, String> = match cmd.as_str() {
        "seed" | "panel" => {
            let seed: u64 = need(&args, "--seed").parse().unwrap_or_else(|_| std::process::exit(2));
            let dir = need(&args, "--run");
            std::fs::create_dir_all(&dir).expect("run directory");
            // Absolute: the run directory is part of every argument the fingerprint hashes.
            let dir = std::fs::canonicalize(&dir).expect("run directory").to_string_lossy().into_owned();
            let s = Seed { e: &e, etapa_sha: sha, seed, dir };
            if cmd == "seed" {
                s.all()
            } else {
                (|| {
                    let groups: Vec<String> = e.groups()?.into_iter().map(|g| g.name).collect();
                    let mut splits = vec![e.exam.never_seen_split.clone()];
                    splits.extend(e.exam.also_report.iter().cloned());
                    let mut tables = Vec::new();
                    let mut rows0 = Vec::new();
                    for (i, split) in splits.iter().enumerate() {
                        let rows = exam::parse_csv(&std::fs::read_to_string(format!("{}/exam_{split}.csv", s.dir)).map_err(|x| x.to_string())?)?;
                        tables.push(exam::seed_table(&rows, split, &groups));
                        if i == 0 {
                            rows0 = rows;
                        }
                    }
                    let c = exam::canaries(&rows0, &tables[0], &groups, e.closing_rule.canary_r0_fraction);
                    let refs: Vec<&exam::SeedTable> = tables.iter().collect();
                    let gens = format!("{}/replay-geracoes", s.dir);
                    let gens = std::path::Path::new(&gens).exists().then_some(gens);
                    report::seed_panel(&s, &refs, &c, &format!("{}/replay", s.dir), gens.as_deref())?;
                    Ok(c.stop)
                })()
            }
        }
        "combine" => {
            let runs: Vec<String> = need(&args, "--runs").split(',').map(String::from).collect();
            report::combine(&e, &sha, &runs, &need(&args, "--out"))
        }
        "r4" => r4(&e, &need(&args, "--out")).map(|same| !same),
        "confirm" => report::confirm(&path, &need(&args, "--from"), &need(&args, "--out")),
        _ => Err("command: seed | combine | panel | r4 | confirm".into()),
    };
    match result {
        Ok(false) => {}
        Ok(true) => {
            eprintln!("bench_runner: STOP (canary or R4 differs) — look for the bug before reading the table");
            std::process::exit(3);
        }
        Err(x) => {
            eprintln!("bench_runner: {x}");
            std::process::exit(1);
        }
    }
}
