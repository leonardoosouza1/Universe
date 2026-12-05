//! carro-vivo stage checkpoint (#274, META/CARRO-BANCADA-DE-TESTES.md §7 K8 / task B3).
//!
//! The stage runner holds the GPU lock for a few generations at a time, so a stage of 60
//! generations is many `gpu_evolve` processes. Between them the only state that decides
//! the next generation is the population of representatives that reproduction produced
//! (selection and mutation are pure functions of `(genomes, scores, gen_abs, --seed)`,
//! the start rotation is a function of the generation index). This module writes that
//! population after every stage generation and loads it back.
//!
//! Layout: `{out}/bench_checkpoint/gen{N:04}/` holds `g{i:04}.bin` (one representative per
//! genome, `save_genome` bytes) and `manifest.json` (schema [`SCHEMA`]): the generation `N`
//! the population is FOR, the sha256 of every file and the run fingerprint. The directory
//! is written as `gen{N:04}.tmp` and renamed, so a kill leaves either a complete
//! checkpoint or none. Only the two newest checkpoints are kept (24 MB each at 240 genomes).
use universe::gpu::evolution::Genome;

use crate::bench_stage::sha256_hex;

pub const SCHEMA: &str = "carro-vivo-bench-checkpoint-v1";
pub const DIR: &str = "bench_checkpoint";
const KEEP: usize = 2;

/// Arguments that may differ between the chunks of one stage run: storage, the number of
/// generations of this process, the checkpoint being resumed and the replay cadence.
const CHUNK_ONLY: [&str; 5] = ["--out", "--gens", "--bench-resume", "--replay-every", "--replay-gens"];

/// sha256 over the behaviour-affecting arguments plus the executable hash. Two chunks of
/// one run must have the same fingerprint; anything else is refused on resume.
pub fn fingerprint(args: &[String], executable_sha256: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if CHUNK_ONLY.contains(&args[i].as_str()) {
            i += 2;
        } else {
            kept.push(&args[i]);
            i += 1;
        }
    }
    sha256_hex(format!("{}\n{executable_sha256}", kept.join("\u{1f}")).as_bytes())
}

pub struct Ids<'a> {
    pub fingerprint: &'a str,
    pub stage_sha256: &'a str,
    pub exam_sha256: &'a str,
}

/// Write the population of generation `next_gen` (representatives, one per genome).
pub fn write(out_dir: &str, next_gen: usize, reps: &[Genome], ids: &Ids) -> Result<String, String> {
    let root = format!("{out_dir}/{DIR}");
    let fin = format!("{root}/gen{next_gen:04}");
    let tmp = format!("{fin}.tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{tmp}: {e}"))?;
    let mut files = Vec::with_capacity(reps.len());
    for (i, genome) in reps.iter().enumerate() {
        let name = format!("g{i:04}.bin");
        let path = format!("{tmp}/{name}");
        crate::save_genome(genome, &path).map_err(|e| format!("{path}: {e}"))?;
        let sha = sha256_hex(&std::fs::read(&path).map_err(|e| e.to_string())?);
        files.push(serde_json::json!([name, sha]));
    }
    let manifest = serde_json::json!({
        "schema": SCHEMA, "next_generation": next_gen, "genomes": reps.len(),
        "fingerprint": ids.fingerprint, "stage_sha256": ids.stage_sha256,
        "exam_sha256": ids.exam_sha256, "files": files,
        "order": "representative i = genome i of the stage (group i / genomes_per_group); \
                  inside each group the n_elite elites come first, best first",
    });
    std::fs::write(format!("{tmp}/manifest.json"), serde_json::to_vec_pretty(&manifest).unwrap())
        .map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&fin);
    std::fs::rename(&tmp, &fin).map_err(|e| format!("rename {tmp}: {e}"))?;
    prune(&root);
    Ok(fin)
}

/// Keep the [`KEEP`] newest complete checkpoints.
fn prune(root: &str) {
    let mut gens = complete(root);
    gens.sort_unstable();
    let drop = gens.len().saturating_sub(KEEP);
    for g in &gens[..drop] {
        let _ = std::fs::remove_dir_all(format!("{root}/gen{g:04}"));
    }
}

/// Generations with a complete (renamed) checkpoint directory.
fn complete(root: &str) -> Vec<usize> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_prefix("gen")?.parse::<usize>().ok())
        .collect()
}

/// Load a checkpoint written by [`write`]: `(next_generation, representatives)`.
/// Refuses another run's fingerprint, stage or exam, a wrong count and any file whose
/// bytes changed.
pub fn load(path: &str, ids: &Ids, genomes: usize) -> Result<(usize, Vec<Genome>), String> {
    let text = std::fs::read(format!("{path}/manifest.json")).map_err(|e| format!("{path}: {e}"))?;
    let m: serde_json::Value = serde_json::from_slice(&text).map_err(|e| format!("{path}: {e}"))?;
    let field = |k: &str| m.get(k).and_then(|v| v.as_str()).unwrap_or("");
    if field("schema") != SCHEMA {
        return Err(format!("{path}: schema `{}` (expected {SCHEMA})", field("schema")));
    }
    for (k, want) in [
        ("fingerprint", ids.fingerprint),
        ("stage_sha256", ids.stage_sha256),
        ("exam_sha256", ids.exam_sha256),
    ] {
        if field(k) != want {
            return Err(format!("{path}: {k} {} differs from this run ({want})", field(k)));
        }
    }
    let next = m["next_generation"].as_u64().ok_or("checkpoint: next_generation")? as usize;
    let files = m["files"].as_array().ok_or("checkpoint: files")?;
    if files.len() != genomes {
        return Err(format!("{path}: {} genomes, this run has {genomes}", files.len()));
    }
    let mut reps = Vec::with_capacity(files.len());
    for (i, entry) in files.iter().enumerate() {
        let (name, sha) = (entry[0].as_str().unwrap_or(""), entry[1].as_str().unwrap_or(""));
        if name != format!("g{i:04}.bin") {
            return Err(format!("{path}: file {i} is `{name}`"));
        }
        let file = format!("{path}/{name}");
        let bytes = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;
        if sha256_hex(&bytes) != sha {
            return Err(format!("{file}: sha256 differs from the manifest"));
        }
        reps.push(crate::load_genome(&file).ok_or_else(|| format!("{file}: cannot decode"))?);
    }
    Ok((next, reps))
}

/// Road voxels of the bench world as horizontal runs `[row, first_col, last_col]`
/// (inclusive). Voxel `(col, row)` is centred at `(col, row) * cell_m` metres
/// (`VoxelWorld::get_voxel_at` rounds). Read by the stage panel to draw the city.
pub fn road_map(world: &universe::world::VoxelWorld) -> serde_json::Value {
    let n = world.size;
    let mut runs = Vec::new();
    for row in 0..n {
        let mut col = 0;
        while col < n {
            if world.grid[row * n + col] != universe::world::VoxelType::Road {
                col += 1;
                continue;
            }
            let first = col;
            while col < n && world.grid[row * n + col] == universe::world::VoxelType::Road {
                col += 1;
            }
            runs.push([row, first, col - 1]);
        }
    }
    serde_json::json!({
        "schema": "carro-vivo-bench-map-v1", "size": n, "cell_m": world.cell_size,
        "voxel_centre": "(col, row) * cell_m; row = z", "road_runs": runs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn fingerprint_ignores_only_chunk_arguments() {
        let a = args(&["bin", "--seed", "1", "--gens", "5", "--out", "/a", "--ticks", "640"]);
        let b = args(&["bin", "--seed", "1", "--gens", "2", "--out", "/b", "--ticks", "640",
            "--bench-resume", "/b/x", "--replay-gens", "none"]);
        assert_eq!(fingerprint(&a, "e"), fingerprint(&b, "e"));
        let c = args(&["bin", "--seed", "2", "--gens", "5", "--out", "/a", "--ticks", "640"]);
        assert_ne!(fingerprint(&a, "e"), fingerprint(&c, "e"), "seed is behaviour");
        assert_ne!(fingerprint(&a, "e"), fingerprint(&a, "f"), "binary is behaviour");
    }

    #[test]
    fn checkpoint_round_trips_and_refuses_tampering() {
        let dir = std::env::temp_dir().join(format!("bench-ckpt-test-{}", std::process::id()));
        let out = dir.to_str().unwrap().to_string();
        let reps: Vec<Genome> = (0..3).map(|i| Genome::random(100 + i)).collect();
        let ids = Ids { fingerprint: "fp", stage_sha256: "st", exam_sha256: "ex" };
        for g in 1..=4 {
            write(&out, g, &reps, &ids).unwrap();
        }
        // Only the two newest survive.
        let mut kept = complete(&format!("{out}/{DIR}"));
        kept.sort_unstable();
        assert_eq!(kept, vec![3, 4]);
        let path = format!("{out}/{DIR}/gen0004");
        let (next, back) = load(&path, &ids, 3).unwrap();
        assert_eq!(next, 4);
        for (a, b) in reps.iter().zip(&back) {
            assert_eq!(
                universe::gpu::evolution::immutable_genome_sha256(a),
                universe::gpu::evolution::immutable_genome_sha256(b)
            );
            assert_eq!(a.tau, b.tau);
        }
        let other = Ids { fingerprint: "other", ..ids };
        assert!(load(&path, &other, 3).is_err(), "another run's checkpoint");
        assert!(load(&path, &ids, 4).is_err(), "wrong genome count");
        std::fs::write(format!("{path}/g0001.bin"), b"x").unwrap();
        assert!(load(&path, &ids, 3).err().unwrap().contains("sha256"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
