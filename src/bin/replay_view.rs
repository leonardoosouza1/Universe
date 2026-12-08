//! Export the existing binary replay as a scene with an optional measured brain trace.

use std::path::PathBuf;
use universe::replay::{PlayerOptions, ReplayReader, generate_html_player_with_options};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut replay = None;
    let mut html = None;
    let mut brain = None;
    let mut brain3d = None;
    let mut diagnostics = None;
    let mut observation = None;
    let mut native_genome = None;
    let mut native_being = None;
    let mut reconstruct_terrain = false;
    let mut allow_unverified_track = false;
    let mut track_view: Option<bool> = None;
    let mut width = 18.0_f32;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--help" {
            println!(
                "replay_view --replay FILE --html FILE [--width METRES] [--brain JSON] [--brain3d JSON] [--diagnostics JSON] [--observation observation.jsonl] [--native-genome CHECKPOINT --native-being INDEX] [--reconstruct-terrain] [--allow-unverified-track] [--track-view | --no-track-view]"
            );
            return Ok(());
        }
        if flag == "--reconstruct-terrain" {
            reconstruct_terrain = true;
            continue;
        }
        if flag == "--allow-unverified-track" {
            allow_unverified_track = true;
            continue;
        }
        if flag == "--track-view" || flag == "--no-track-view" {
            track_view = Some(flag == "--track-view");
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag.as_str() {
            "--replay" => replay = Some(PathBuf::from(value)),
            "--html" => html = Some(PathBuf::from(value)),
            "--brain" => brain = Some(PathBuf::from(value)),
            "--brain3d" => brain3d = Some(PathBuf::from(value)),
            "--diagnostics" => diagnostics = Some(PathBuf::from(value)),
            "--observation" => observation = Some(PathBuf::from(value)),
            "--native-genome" => native_genome = Some(PathBuf::from(value)),
            "--native-being" => native_being = Some(value.parse::<usize>()?),
            "--width" => width = value.parse()?,
            _ => return Err(format!("unknown argument: {flag}").into()),
        }
    }
    let replay = replay.ok_or("--replay is required")?;
    let html = html.ok_or("--html is required")?;
    let mut reader = ReplayReader::open(&replay)?;
    let mut options = PlayerOptions::from_replay(&replay, &reader.header, width)?;
    if let Some(path) = brain {
        let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        if !data["nodes"].is_array()
            || !data["edges"].is_array()
            || !data["trace"]["frames"].is_array()
        {
            return Err("brain JSON must contain nodes, edges and measured trace frames".into());
        }
        let being = data["trace"]["being"]
            .as_u64()
            .ok_or("missing trace being")?;
        if being >= reader.header.n_beings as u64 {
            return Err("trace being is outside the replay population".into());
        }
        options.brain = Some(data);
    }
    if let Some(path) = brain3d {
        options.brain3d = Some(serde_json::from_slice(&std::fs::read(path)?)?);
    }
    if let Some(path) = diagnostics {
        options.diagnostics = Some(serde_json::from_slice(&std::fs::read(path)?)?);
    }
    match (native_genome, native_being) {
        (Some(path), Some(being)) => {
            if being >= reader.header.n_beings as usize {
                return Err("--native-being is outside the replay population".into());
            }
            options.attach_native_checkpoint(&path, being)?;
        }
        (Some(_), None) => {
            return Err("--native-genome requires --native-being; checkpoint ownership cannot be inferred from a replay".into());
        }
        (None, Some(_)) => return Err("--native-being requires --native-genome".into()),
        (None, None) => {
            if options.attach_observed_genome(&replay)? {
                println!(
                    "replay_view: attached the genome recorded by the diagnostics writer for this generation/being (no --native-genome given)"
                );
            }
        }
    }
    let width = options.metadata["track_width"]
        .as_f64()
        .ok_or("missing track width")? as f32;
    if reconstruct_terrain && options.metadata.get("terrain").is_some() {
        return Err("--reconstruct-terrain refuses to overwrite existing terrain metadata".into());
    }
    let previous_no_holes = universe::world::NO_HOLES.load(std::sync::atomic::Ordering::Relaxed);
    if reconstruct_terrain {
        // Legacy recordings may be reconstructed only from an explicit no-holes setting;
        // guessing this changes the hazards while preserving the same replay frames.
        let no_holes = options.metadata["no_holes"]
            .as_bool()
            .ok_or("--reconstruct-terrain requires metadata.no_holes boolean")?;
        universe::world::NO_HOLES.store(no_holes, std::sync::atomic::Ordering::Relaxed);
    } else if let Some(no_holes) = options.metadata["no_holes"].as_bool() {
        // The rebuilt world is compared with the recorded holes below, so it is built
        // with the run's own hole settings (the centre line does not depend on them).
        universe::world::NO_HOLES.store(no_holes, std::sync::atomic::Ordering::Relaxed);
    }
    let previous_density = universe::world::hole_density();
    // `hole_density` is written only when it differs from 1 (gpu_evolve, carro C5).
    universe::world::set_hole_density(
        options.metadata["hole_density"].as_f64().unwrap_or(1.0) as f32
    );
    universe::world::PROCEDURAL_FALLBACK_USED.store(false, std::sync::atomic::Ordering::Relaxed);
    let world = {
        let _quiet = universe::world::silence_map_diag();
        universe::world::VoxelWorld::new(reader.header.world_seed, width)
    };
    universe::world::NO_HOLES.store(previous_no_holes, std::sync::atomic::Ordering::Relaxed);
    universe::world::set_hole_density(previous_density);
    // The track drawn must be the track the run drove: an older viewer that does not know a
    // track family silently fell back to another track with the same seed (visor-junto).
    let fallback =
        universe::world::PROCEDURAL_FALLBACK_USED.load(std::sync::atomic::Ordering::Relaxed);
    let track_check = match universe::replay::terrain::verify_rebuilt(&world, &options.metadata) {
        Ok(text) if fallback && text.starts_with("unverified") => {
            let why = format!(
                "seed {} was rebuilt from the unvalidated reserve candidate of procedural_waypoints and the recording holds nothing that proves it is the track the run drove",
                reader.header.world_seed
            );
            if !allow_unverified_track {
                return Err(format!("{why}; refusing to draw it (--allow-unverified-track draws it anyway, marked on the page)").into());
            }
            format!("NOT VERIFIED: {why}")
        }
        Ok(text) => text,
        Err(why) => {
            if !allow_unverified_track {
                return Err(format!(
                    "the rebuilt track of seed {} is not the recorded one: {why}; refusing to draw another track (--allow-unverified-track draws it anyway, marked on the page)",
                    reader.header.world_seed
                )
                .into());
            }
            format!("DIFFERS FROM THE RECORDING: {why}")
        }
    };
    println!("replay_view: track check: {track_check}");
    let track: Vec<[f32; 2]> = world.waypoints_world.iter().map(|p| [p.x, p.y]).collect();
    options.metadata["lap_distance"] = serde_json::json!(world.lap_distance);
    if reconstruct_terrain {
        options.metadata["terrain"] = universe::replay::terrain::snapshot(&world);
        options.metadata["terrain_provenance"] =
            serde_json::json!("reconstructed_from_seed_and_recorded_settings");
    }
    let frames = reader.all_frames();
    if let Some(path) = &observation {
        options.attach_observation(path, &frames)?;
        println!(
            "replay_view: visor panel from {} ({} samples, being {}, {} packed bytes)",
            path.display(),
            options.observation.as_ref().unwrap()["samples"],
            options.observation.as_ref().unwrap()["being"],
            options.observation.as_ref().unwrap()["blob_bytes"]
        );
        match options.attach_observed_brain_3d(path) {
            Ok(what) => println!(
                "replay_view: 3D brain view fed with the recorded genome {what}, verified against the recording"
            ),
            Err(why) => println!("replay_view: 3D brain view not fed from the observation: {why}"),
        }
    }
    // Long-track view: on by default for gauntlet tracks and for runs with a piece table;
    // other pages stay byte-identical unless `--track-view` is given.
    let seed = reader.header.world_seed;
    let auto_view = options.metadata["piece_table"].is_object()
        || replay
            .with_file_name(format!("pieces_{seed}.json"))
            .exists()
        || universe::challenge_track::gauntlet::in_band(seed);
    if track_view.unwrap_or(auto_view) {
        options.attach_track_view(&replay, &track_check)?;
        let view = options.track_view.as_ref().unwrap();
        println!(
            "replay_view: long-track view (pieces from {}, {} box events)",
            if view["piece_source"] == "" {
                "nowhere: none recorded"
            } else {
                view["piece_source"].as_str().unwrap_or("")
            },
            view["boxes"]
                .as_array()
                .map_or("no obstacles.jsonl".to_string(), |b| b.len().to_string())
        );
    }
    let labels: Vec<String> = (0..frames.len())
        .map(|id| format!("Being {id:02}"))
        .collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    if frames.iter().all(Vec::is_empty) {
        return Err("replay contains no frames".into());
    }
    generate_html_player_with_options(&track, &frames, &labels, &html, &options)?;
    println!(
        "{} · {} beings · world {} · {} Hz",
        html.display(),
        frames.len(),
        reader.header.world_seed,
        reader.header.tick_rate
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("replay_view: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
