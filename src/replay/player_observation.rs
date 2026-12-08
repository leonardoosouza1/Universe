//! Pack a `--driving-diagnostics` observation stream (`observation.jsonl`) for the
//! replay page's "visor" panel: retina, sensory wave, recorded brain stages and the
//! motor chain of the one observed being, every sampled tick.
//!
//! Nothing is derived that the recording does not hold. Retina pixels stay exact
//! (lossless run-length + second-order prediction); sensory channels stay the exact
//! i8 codes; brain stage arrays are quantised to i8 with one f32 scale per array and
//! sample (the panel prints those as approximate). Motor-chain values are copied as
//! recorded numbers.

use super::{ReplayFrame, invalid};
use serde_json::{Value, json};
use std::io::{self, BufRead};
use std::path::{Component, Path};

pub(super) const RETINA_ROWS: usize = 14;
pub(super) const RETINA_COLS: usize = 126;
const RETINA_TOTAL: usize = RETINA_ROWS * RETINA_COLS;
const WAVE: usize = 192;
/// Stage arrays in brain-graph order (`driving_diagnostics.rs` `brain_graph`).
const STAGES: [(&str, usize); 10] = [
    ("cfc_state", 96),
    ("l1_matmul", 96),
    ("l1_effective", 96),
    ("l1_to_l2", 96),
    ("l2_matmul", 48),
    ("l2_effective", 48),
    ("l2_adapted", 48),
    ("bypass_adapted", 48),
    ("final_intent", 96),
    ("l2_std", 1),
];

// ── varint / zigzag ─────────────────────────────────────────────────────────

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[cfg(test)]
fn get_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[cfg(test)]
fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Encodes one retina (1764 packed u32: material in bits 0-7, distance mm in 8-31).
///
/// Layout: material runs `(varint len, u8 material)` until 1764 pixels, then distance
/// residual runs `(varint len, varint zigzag(residual))` until 1764 pixels. The
/// prediction for pixel `(row, col)` is `2*d[col-1] - d[col-2]` (col >= 2), `d[col-1]`
/// (col 1), the pixel above (col 0, row >= 1) or 0. Lossless.
pub(super) fn encode_retina(pixels: &[u32]) -> Vec<u8> {
    assert_eq!(pixels.len(), RETINA_TOTAL);
    let mut out = Vec::new();
    let mut i = 0;
    while i < RETINA_TOTAL {
        let m = pixels[i] & 0xff;
        let mut j = i;
        while j < RETINA_TOTAL && pixels[j] & 0xff == m {
            j += 1;
        }
        put_varint(&mut out, (j - i) as u64);
        out.push(m as u8);
        i = j;
    }
    let dist: Vec<i64> = pixels.iter().map(|p| i64::from(p >> 8)).collect();
    let residual: Vec<u64> = (0..RETINA_TOTAL)
        .map(|i| zigzag(dist[i] - predict(&dist, i)))
        .collect();
    let mut i = 0;
    while i < RETINA_TOTAL {
        let mut j = i;
        while j < RETINA_TOTAL && residual[j] == residual[i] {
            j += 1;
        }
        put_varint(&mut out, (j - i) as u64);
        put_varint(&mut out, residual[i]);
        i = j;
    }
    out
}

fn predict(dist: &[i64], i: usize) -> i64 {
    let (row, col) = (i / RETINA_COLS, i % RETINA_COLS);
    match col {
        0 if row == 0 => 0,
        0 => dist[i - RETINA_COLS],
        1 => dist[i - 1],
        _ => 2 * dist[i - 1] - dist[i - 2],
    }
}

/// Inverse of [`encode_retina`]; the page carries the same algorithm in JavaScript
/// (`observation_codec.js`). `None` on any malformed stream.
#[cfg(test)]
pub(super) fn decode_retina(bytes: &[u8]) -> Option<Vec<u32>> {
    let mut at = 0;
    let mut material = Vec::with_capacity(RETINA_TOTAL);
    while material.len() < RETINA_TOTAL {
        let n = get_varint(bytes, &mut at)? as usize;
        let m = *bytes.get(at)?;
        at += 1;
        if n == 0 || material.len() + n > RETINA_TOTAL {
            return None;
        }
        material.extend(std::iter::repeat_n(u32::from(m), n));
    }
    let mut dist: Vec<i64> = Vec::with_capacity(RETINA_TOTAL);
    while dist.len() < RETINA_TOTAL {
        let n = get_varint(bytes, &mut at)? as usize;
        let r = unzigzag(get_varint(bytes, &mut at)?);
        if n == 0 || dist.len() + n > RETINA_TOTAL {
            return None;
        }
        for _ in 0..n {
            let i = dist.len();
            dist.push(predict(&dist, i) + r);
        }
    }
    (at == bytes.len()).then_some(())?;
    dist.iter()
        .zip(&material)
        .map(|(d, m)| {
            u32::try_from(*d)
                .ok()
                .filter(|d| *d < 1 << 24)
                .map(|d| d << 8 | m)
        })
        .collect()
}

/// Quantises one stage array to i8 with `scale = max|v|` (stored as f32). All-zero
/// arrays keep scale 0; the page then shows exact zeros.
pub(super) fn quantise(values: &[f32]) -> (f32, Vec<i8>) {
    let scale = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return (0.0, vec![0; values.len()]);
    }
    let q = values
        .iter()
        .map(|v| (v / scale * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(super) fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[path = "player_observation_labels.rs"]
mod labels;
#[path = "player_network.rs"]
mod network;
use labels::{channel_table, families};

// ── loading ────────────────────────────────────────────────────────────────

fn f32s(value: &Value) -> Option<Vec<f32>> {
    value
        .as_array()?
        .iter()
        .map(|v| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite()))
        .collect()
}

fn single_name(name: &str) -> bool {
    let p = Path::new(name);
    p.components().count() == 1 && p.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Describe the controller from the genome the writer saved next to the samples.
fn brain_description(dir: &Path, genome_file: Option<&str>, diag_meta: &Value) -> Value {
    let Some(name) = genome_file.filter(|n| !n.is_empty() && single_name(n)) else {
        return json!({"kind":"unknown","why":labels::NO_GENOME_NAME});
    };
    let path = dir.join(name);
    let Some(genome) = path.to_str().and_then(crate::gpu::genome_io::load_genome) else {
        return json!({"kind":"unknown","why":labels::unreadable_genome(name)});
    };
    let net = network::describe(&genome, diag_meta);
    let mut out = match &genome.modular {
        Some(m) => json!({"kind":"modular","genome":name,"describe":m.describe(),
            "inputs":m.k(),"motor_in":m.motor_in(),
            "layers":m.layers.iter().map(|l| json!({
                "kind":match l.kind { crate::gpu::modular::LayerKind::Liquid => "liquid", _ => "static" },
                "width":l.width,"tau_lo":l.tau_lo,"tau_hi":l.tau_hi})).collect::<Vec<_>>()}),
        None => json!({"kind":"native","genome":name}),
    };
    if let Some(net) = net {
        out["net"] = net;
    }
    out
}

fn read_contacts(dir: &Path, being: u64, generation: u64) -> Vec<Value> {
    let Ok(file) = std::fs::File::open(dir.join("driving.csv")) else {
        return Vec::new();
    };
    let mut lines = io::BufReader::new(file).lines();
    let Some(Ok(header)) = lines.next() else {
        return Vec::new();
    };
    let cols: Vec<&str> = header.split(',').collect();
    let at = |name: &str| cols.iter().position(|c| *c == name);
    let (Some(g), Some(b), Some(f), Some(l), Some(c), Some(e), Some(im)) = (
        at("generation"),
        at("being"),
        at("first_tick"),
        at("last_tick"),
        at("contact_ticks"),
        at("contact_events"),
        at("impact_ticks"),
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in lines.map_while(Result::ok) {
        let v: Vec<&str> = line.split(',').collect();
        let num = |k: usize| v.get(k).and_then(|s| s.parse::<u64>().ok());
        if num(g) != Some(generation) || num(b) != Some(being) {
            continue;
        }
        if let (Some(first), Some(last), Some(ct), Some(ev), Some(imp)) =
            (num(f), num(l), num(c), num(e), num(im))
        {
            if ct > 0 || imp > 0 {
                out.push(json!([first, last, ct, ev, imp]));
            }
        }
    }
    out
}

/// Reads `observation.jsonl` (plus `driving.meta.json`, `driving.csv` and the saved
/// genome when present in the same directory) and returns the page payload.
pub fn load(path: &Path, frames: &[Vec<ReplayFrame>], replay_meta: &Value) -> io::Result<Value> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let generation = replay_meta["generation"].as_u64().unwrap_or(0);
    let diag_meta: Value = match std::fs::read(dir.join("driving.meta.json")) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(invalid)?,
        Err(_) => Value::Null,
    };
    if let Some(rate) = diag_meta["tick_rate"].as_f64()
        && Some(rate) != replay_meta["tick_rate"].as_f64()
    {
        return Err(invalid("observation clock does not match the replay"));
    }
    let reader = io::BufReader::new(std::fs::File::open(path)?);
    let mut being: Option<u64> = None;
    let mut rows = Vec::new();
    let mut retina_blob = Vec::new();
    let mut retina_offsets = vec![0usize];
    let mut wave_blob: Vec<u8> = Vec::new();
    let mut stage_raw: Vec<Vec<Option<Vec<f32>>>> = vec![Vec::new(); STAGES.len()];
    let mut genome_file: Option<String> = None;
    let mut net_samples = network::Samples::default();
    let mut matched_positions = 0usize;
    let mut last_tick: Option<u64> = None;
    let mut periphery_copies_centre = true;
    // visor-junto follow-up: the 4th command (reverse) per sample, see `reverse_payload`.
    let rev_slot = replay_meta["manual_reverse_rule"]["intent_slot"]
        .as_u64()
        .unwrap_or(5) as usize;
    let mut rev_rows: Vec<Value> = Vec::new();
    let mut rev_recorded = false;
    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line)
            .map_err(|e| invalid(format!("observation line {}: {e}", line_no + 1)))?;
        if row["generation"].as_u64().unwrap_or(0) != generation {
            continue;
        }
        let tick = row["tick"]
            .as_u64()
            .ok_or_else(|| invalid("observation without tick"))?;
        let b = row["being"]
            .as_u64()
            .ok_or_else(|| invalid("observation without being"))?;
        match being {
            None => being = Some(b),
            Some(prev) if prev != b => {
                return Err(invalid(
                    "observation mixes beings; the panel follows one being",
                ));
            }
            _ => {}
        }
        if last_tick.is_some_and(|t| tick <= t) {
            return Err(invalid("observation ticks must increase"));
        }
        last_tick = Some(tick);
        if genome_file.is_none() {
            genome_file = row["genome_file"].as_str().map(str::to_owned);
        }
        net_samples.push(&row, row["genome_file"].as_str() == genome_file.as_deref());
        // The body was recorded post-physics at the same tick as the replay frame.
        let body_frames = frames
            .get(b as usize)
            .ok_or_else(|| invalid("observation being outside the replay population"))?;
        if let Ok(i) = body_frames.binary_search_by_key(&(tick as u32), |f| f.tick) {
            let f = &body_frames[i];
            for (name, actual) in [("x", f.pos[0]), ("z", f.pos[2])] {
                let expected = row["body"][name]
                    .as_f64()
                    .ok_or_else(|| invalid("observation without body position"))?;
                if (expected - f64::from(actual)).abs() > 1e-3 {
                    return Err(invalid(format!(
                        "observation body position differs from the replay at tick {tick}: wrong file for this replay?"
                    )));
                }
            }
            matched_positions += 1;
        }
        let retina: Vec<u32> = row["retina"]
            .as_array()
            .ok_or_else(|| invalid("observation without retina"))?
            .iter()
            .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("retina pixel is not a u32"))?;
        if retina.len() != RETINA_TOTAL {
            return Err(invalid("retina is not 14 x 126"));
        }
        retina_blob.extend(encode_retina(&retina));
        retina_offsets.push(retina_blob.len());
        let wave: Vec<i8> = row["wave"]
            .as_array()
            .ok_or_else(|| invalid("observation without wave"))?
            .iter()
            .map(|v| v.as_i64().and_then(|v| i8::try_from(v).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("wave value is not i8"))?;
        if wave.len() != WAVE {
            return Err(invalid("wave is not 192 channels"));
        }
        periphery_copies_centre &= wave[128..144] == wave[144..160];
        wave_blob.extend(wave.iter().map(|v| *v as u8));
        for (k, (name, len)) in STAGES.iter().enumerate() {
            let value = &row["stages"][name];
            let parsed = if *len == 1 {
                value.as_f64().map(|v| vec![v as f32])
            } else {
                f32s(value)
            };
            if parsed.as_ref().is_some_and(|v| v.len() != *len) {
                return Err(invalid(format!("stage {name} has the wrong length")));
            }
            stage_raw[k].push(parsed);
        }
        let body = &row["body"];
        {
            let mr = &body["manual_reverse"];
            rev_recorded |= mr.is_object();
            let (command, exact) = match mr["command"].as_f64() {
                Some(c) => (Some(c), true),
                None => (
                    row["stages"]["final_intent"]
                        .get(rev_slot)
                        .and_then(Value::as_f64),
                    false,
                ),
            };
            rev_rows.push(json!([
                command,
                mr["shift_timer_s"],
                mr["shift_target"],
                body["rpm_fraction"],
                exact
            ]));
        }
        let trace = &body["motor_trace"];
        let pose = &row["sensor_pose"];
        let mut packed_trace = if trace.is_object() {
            json!({
                "raw_intent": trace["raw_intent"], "after_head": trace["after_head"],
                "after_modulation": trace["after_modulation"], "steering_filtered": trace["steering_filtered"],
                "final_command": trace["final_command"], "override_cause": trace["override_cause"],
                "brake_suppression": trace["brake_suppression"], "motor_head": trace["motor_head"],
                "slow_output": trace["slow_output"]})
        } else {
            Value::Null
        };
        // Honest car (carro C2/C3): the actuator stage, only when the run had one, so pages
        // of other runs keep their bytes.
        if trace["actuator"].is_object() && packed_trace.is_object() {
            let a = &trace["actuator"];
            packed_trace["actuator"] = json!({"target": a["target"], "previous": a["previous"],
                "applied": a["applied"], "pedal_mode": a["pedal_mode"], "pedal_command": a["pedal_command"]});
        }
        rows.push(json!({
            "tick": tick,
            "pose": {"p": pose["position"], "f": pose["forward"], "r": pose["right"], "g": pose["gaze_yaw"]},
            "body": {"x": body["x"], "z": body["z"], "speed": body["speed"], "gear": body["gear"],
                "damage": body["damage"], "contact": body["contact_mask"], "impact": body["impact_mps"],
                "alive": body["alive"], "raw": body["raw_motor"], "applied": body["applied_motor"]},
            "trace": packed_trace,
            "dispatch": row["neural_dispatch"],
        }));
    }
    let being =
        being.ok_or_else(|| invalid("observation has no sample for the replay generation"))?;
    if matched_positions == 0 {
        return Err(invalid("no observation tick lines up with a replay frame"));
    }
    let n = rows.len();
    let mut blob = retina_blob;
    let wave_offset = blob.len();
    blob.extend(&wave_blob);
    let mut stages = Vec::new();
    for (k, (name, len)) in STAGES.iter().enumerate() {
        let recorded = stage_raw[k].iter().filter(|v| v.is_some()).count();
        let nonzero = stage_raw[k].iter().flatten().flatten().any(|v| *v != 0.0);
        let mut entry = json!({"name": name, "len": len, "recorded": recorded, "nonzero": nonzero});
        if recorded > 0 && nonzero {
            // Per sample: f32 scale (NaN = not recorded) then `len` i8 codes.
            entry["offset"] = json!(blob.len());
            for sample in &stage_raw[k] {
                match sample {
                    Some(values) => {
                        let (scale, q) = quantise(values);
                        blob.extend(scale.to_le_bytes());
                        blob.extend(q.iter().map(|v| *v as u8));
                    }
                    None => {
                        blob.extend(f32::NAN.to_le_bytes());
                        blob.extend(std::iter::repeat_n(0u8, *len));
                    }
                }
            }
        }
        stages.push(entry);
    }
    let mut brain = brain_description(dir, genome_file.as_deref(), &diag_meta);
    if brain["net"].is_object() {
        let genome = brain["genome"].as_str().and_then(|name| {
            dir.join(name)
                .to_str()
                .and_then(crate::gpu::genome_io::load_genome)
        });
        match genome.map(|g| net_samples.verify(&g)) {
            Some(Ok(summary)) => brain["verification"] = summary,
            Some(Err(why)) => brain["verification_refused"] = json!(why),
            None => brain["verification_refused"] = json!("genome could not be read again"),
        }
        brain["net_samples"] = net_samples.pack(&brain["net"], &mut blob);
    }
    // visor-junto follow-up: the reverse command (4th brain output under --manual-reverse).
    let reverse_on = rev_recorded
        || replay_meta["manual_reverse_rule"].is_object()
        || replay_meta["vision_channels"]["manual_reverse"].as_bool() == Some(true);
    let reverse = if reverse_on {
        let genome = brain["genome"].as_str().and_then(|name| {
            dir.join(name)
                .to_str()
                .and_then(crate::gpu::genome_io::load_genome)
        });
        reverse_payload(
            &mut brain,
            genome.as_ref(),
            rev_slot,
            &rev_rows,
            rev_recorded,
            replay_meta,
        )
    } else {
        Value::Null
    };
    // visor-junto: channels the run's flags re-purposed. The vision flags are read from the
    // replay metadata (`vision_channels`); `--engine-strain` from `honest_car`, or, for
    // recordings made before that key existed, detected: ch70 then carries the damage, so
    // its code equals round(127 x damage) on every sample (the tyre temperature it carries
    // otherwise does not track the damage).
    let vision = &replay_meta["vision_channels"];
    let strain = match replay_meta["honest_car"]["engine_strain"].as_bool() {
        Some(on) => on,
        None => {
            !rows.is_empty()
                && rows.iter().enumerate().all(|(k, r)| {
                    let damage = r["body"]["damage"]
                        .as_f64()
                        .unwrap_or(f64::NAN)
                        .clamp(0.0, 1.0);
                    let code = f64::from(wave_blob[k * WAVE + 70] as i8);
                    (code - (damage * 127.0).round()).abs() <= 1.0
                })
        }
    };
    let run_channels = labels::RunChannels {
        forward_fan: vision["forward_fan"].as_bool().unwrap_or(false),
        manual_reverse: vision["manual_reverse"].as_bool().unwrap_or(false),
        engine_strain: strain,
    };
    let mut channels = channel_table(periphery_copies_centre);
    let extra_families = labels::apply_run_channels(&mut channels, run_channels);
    let mut family_list = families();
    if let Some(list) = family_list.as_array_mut() {
        let at = list.len().saturating_sub(1); // keep "outros" last
        for (k, f) in extra_families.into_iter().enumerate() {
            list.insert(at + k, f);
        }
    }
    let pick = |key: &str| diag_meta.get(key).cloned().unwrap_or(Value::Null);
    let meta = json!({
        "fov_degrees": pick("fov_degrees"), "retina_pitch_radians": pick("retina_pitch_radians"),
        "eye_offset_m": pick("eye_offset_m"), "retina_geometry": pick("retina_geometry"),
        "sample_every": pick("sample_every"), "motor_head": pick("motor_head"),
        "retina_encoding": pick("retina_encoding"), "diagnostics_meta_present": !diag_meta.is_null(),
    });
    let mut out = json!({
        "version": 1,
        "source": path.file_name().and_then(|n| n.to_str()).unwrap_or("observation"),
        "being": being, "generation": generation, "samples": n,
        "rows": rows, "meta": meta,
        "retina": {"rows": RETINA_ROWS, "cols": RETINA_COLS, "offsets": retina_offsets},
        "wave": {"offset": wave_offset, "len": WAVE},
        "stages": stages,
        "channels": channels, "families": family_list,
        "brain": brain,
        "contacts": read_contacts(dir, being, generation),
        "blob": base64(&blob), "blob_bytes": blob.len(),
    });
    // only for runs with --manual-reverse, so every other page keeps its bytes
    if !reverse.is_null() {
        out["reverse"] = reverse;
    }
    Ok(out)
}

/// visor-junto follow-up: page data for the 4th command under `--manual-reverse` (the
/// reverse request, `race_action.wgsl` `raw_rev`). Rows: `[command, shift timer s, shift
/// target (1 = reverse), rpm fraction, exact]`; `exact` is false when the command is read
/// from the 8-bit quantised `final_intent` stage of a recording made before
/// `body.manual_reverse` existed. Also gives the drawn network its 4th output: the old
/// brain's layer-2 neuron `slot`, or the modular brain's reverse motor row.
fn reverse_payload(
    brain: &mut Value,
    genome: Option<&crate::gpu::evolution::Genome>,
    slot: usize,
    rows: &[Value],
    exact: bool,
    replay_meta: &Value,
) -> Value {
    let rule = &replay_meta["manual_reverse_rule"];
    if brain["net"].is_object() {
        match genome.and_then(|g| g.modular.as_ref()) {
            Some(m) => {
                if let Some(rev) = &m.rev {
                    brain["net"]["rev"] = json!(network::f32_b64(rev));
                }
            }
            None if genome.is_some() && slot < 48 => brain["net"]["rev_l2"] = json!(slot),
            None => {}
        }
        if brain["net"]["rev"].is_string() || brain["net"]["rev_l2"].is_number() {
            brain["net_samples"]["rev_fin"] =
                json!(rows.iter().map(|r| r[0].clone()).collect::<Vec<_>>());
        }
    }
    json!({
        "slot": slot,
        "exact": exact,
        "rule": if rule.is_object() { rule.clone() } else { Value::Null },
        "rows": rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_retina() -> Vec<u32> {
        (0..RETINA_TOTAL)
            .map(|i| {
                let (row, col) = (i / RETINA_COLS, i % RETINA_COLS);
                let material = if col < 30 {
                    2
                } else if col < 90 {
                    1
                } else {
                    0
                };
                let distance = if material == 2 {
                    14_000 + col as u32 * 97 + (col as u32 * col as u32) % 13
                } else {
                    75_000 - row as u32 * 4_000
                };
                distance << 8 | material
            })
            .collect()
    }

    #[test]
    fn retina_round_trip_is_exact_including_extremes() {
        let pixels = sample_retina();
        assert_eq!(decode_retina(&encode_retina(&pixels)).unwrap(), pixels);
        let mut extremes = vec![0u32; RETINA_TOTAL];
        extremes[0] = (1_200_000 << 8) | 4;
        extremes[1763] = 0xffff_ff03;
        extremes[900] = 7;
        assert_eq!(decode_retina(&encode_retina(&extremes)).unwrap(), extremes);
    }

    #[test]
    fn retina_stream_matches_the_golden_bytes_used_by_the_javascript_test() {
        // A constant retina: one material run and one residual run after the
        // first pixel (prediction 0 -> 1000 mm, then the pixel above / left repeats).
        let pixels = vec![(1000 << 8) | 1; RETINA_TOTAL];
        let bytes = encode_retina(&pixels);
        // material: run 1764 (varint e4 0d), material 1; distance: run 1 residual
        // zigzag(1000)=2000 (d0 0f), then run 1763 (e3 0d) residual 0.
        assert_eq!(
            bytes,
            vec![0xe4, 0x0d, 0x01, 0x01, 0xd0, 0x0f, 0xe3, 0x0d, 0x00]
        );
    }

    #[test]
    fn malformed_streams_are_rejected() {
        let good = encode_retina(&sample_retina());
        assert!(decode_retina(&good[..good.len() - 1]).is_none());
        let mut extra = good.clone();
        extra.push(0);
        assert!(decode_retina(&extra).is_none());
        assert!(decode_retina(&[0x00, 0x01]).is_none());
    }

    #[test]
    fn quantisation_keeps_sign_zero_and_peak() {
        let (scale, q) = quantise(&[0.0, -2.0, 1.0, 2.0]);
        assert_eq!(scale, 2.0);
        assert_eq!(q, vec![0, -127, 64, 127]);
        assert_eq!(quantise(&[0.0, 0.0]), (0.0, vec![0, 0]));
    }

    #[test]
    fn reverse_payload_names_the_old_brain_neuron_and_ships_the_commands() {
        let genome = crate::gpu::evolution::Genome::random(7);
        let mut brain = json!({"net": {"kind": "native"}, "net_samples": {}});
        let rows = vec![json!([0.62, 0.0, 0, 0.3, true]), json!([null, 0.1, 1, 0.2, false])];
        let meta = json!({"manual_reverse_rule": {"engage_above": 0.5}});
        let out = reverse_payload(&mut brain, Some(&genome), 5, &rows, true, &meta);
        assert_eq!(brain["net"]["rev_l2"], 5);
        assert_eq!(brain["net_samples"]["rev_fin"], json!([0.62, null]));
        assert_eq!(out["rule"]["engage_above"], 0.5);
        assert_eq!(out["rows"].as_array().unwrap().len(), 2);
        // without a genome the network gets no 4th output, the panel data stays
        let mut bare = json!({"net": {"kind": "native"}, "net_samples": {}});
        let out = reverse_payload(&mut bare, None, 5, &rows, false, &json!({}));
        assert!(bare["net"]["rev_l2"].is_null() && bare["net_samples"]["rev_fin"].is_null());
        assert!(out["rule"].is_null());
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }
}
