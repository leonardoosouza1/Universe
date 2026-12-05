//! One `gpu_evolve` process under the shared GPU lock (flock), capped by `timeout`,
//! real Radeon through Vulkan, output streamed to a log and scanned line by line.
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use super::etapa::Etapa;

pub struct Outcome {
    pub code: i32,
    pub wall_s: f64,
    /// Seconds until the first output line: the lock wait plus process start.
    pub first_line_s: f64,
}

/// `flock -w W -E 75 LOCK timeout CAP nice -n 5 BIN args --out OUT`; every line of the
/// child's output goes to `log` and to `on_line`.
pub fn run(e: &Etapa, args: &[String], out: &str, log: &str, mut on_line: impl FnMut(&str)) -> Result<Outcome, String> {
    std::fs::create_dir_all(out).map_err(|x| format!("{out}: {x}"))?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(log).map_err(|x| format!("{log}: {x}"))?;
    let mut argv: Vec<String> = vec![
        "-w".into(), e.gpu.lock_wait_s.to_string(), "-E".into(), "75".into(), e.gpu.lock.clone(),
        "timeout".into(), e.gpu.hold_cap_s.to_string(), "nice".into(), "-n".into(), "5".into(), e.binary.clone(),
    ];
    argv.extend(args.iter().cloned());
    argv.extend(["--out".into(), out.into()]);
    writeln!(file, "$ flock {}", argv.join(" ")).ok();
    let t0 = Instant::now();
    let mut child = Command::new("flock")
        .args(&argv)
        .env("WGPU_BACKEND", "vulkan")
        .env("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/radeon_icd.json")
        .env("MESA_VK_VERSION_OVERRIDE", "1.3")
        .env_remove("DISPLAY")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|x| format!("spawn flock: {x}"))?;
    let stderr = child.stderr.take().unwrap();
    let err_log = log.to_string();
    let err_thread = std::thread::spawn(move || {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&err_log).unwrap();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            writeln!(f, "[stderr] {line}").ok();
        }
    });
    let mut first_line_s = f64::NAN;
    for line in BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok) {
        if first_line_s.is_nan() {
            first_line_s = t0.elapsed().as_secs_f64();
        }
        writeln!(file, "{line}").ok();
        on_line(&line);
    }
    let status = child.wait().map_err(|x| x.to_string())?;
    err_thread.join().ok();
    let code = status.code().unwrap_or(-1);
    let wall_s = t0.elapsed().as_secs_f64();
    writeln!(file, "# rc={code} wall_s={wall_s:.1}").ok();
    Ok(Outcome { code, wall_s, first_line_s })
}

/// `[taxi-runtime] generation=G elapsed_seconds=X` -> (G, X).
pub fn generation_seconds(line: &str) -> Option<(usize, f64)> {
    let rest = line.trim().strip_prefix("[taxi-runtime] generation=")?;
    let (g, x) = rest.split_once(" elapsed_seconds=")?;
    Some((g.parse().ok()?, x.trim().parse().ok()?))
}

/// `[bench] checkpoint gen N -> path` -> N.
pub fn checkpoint_line(line: &str) -> Option<usize> {
    let rest = line.trim().strip_prefix("[bench] checkpoint gen")?;
    rest.split("->").next()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines_are_read_from_gpu_evolve_output() {
        assert_eq!(generation_seconds("  [taxi-runtime] generation=12 elapsed_seconds=31.7"), Some((12, 31.7)));
        assert_eq!(checkpoint_line("  [bench] checkpoint gen   13 -> /x/gen0013"), Some(13));
        assert_eq!(checkpoint_line("  [bench] gen 3 table rows=1"), None);
    }
}
