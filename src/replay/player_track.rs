//! Long-track view payload (visor-junto): what the page needs to show a 5 km gauntlet lap
//! in a 960 m world — the piece table (which interval of the lap is which curve type),
//! the surprise boxes of this generation (`obstacles.jsonl`, written by `--obstacles`)
//! and the text of the track identity check `replay_view` ran. Nothing is derived that
//! the run did not record: pieces and boxes are copied, the page only draws them.

use super::invalid;
use serde_json::{Value, json};
use std::io::{self, BufRead};
use std::path::Path;

/// One box event row in the page: `[car, j, x0, z0, x1, z1, tick_appear, tick_end,
/// tick_hit (-1 = none), outcome]`.
fn box_row(row: &Value) -> Option<Value> {
    let rect: Vec<f64> = row["rect_m"]
        .as_array()?
        .iter()
        .map(|v| v.as_f64().filter(|v| v.is_finite()))
        .collect::<Option<_>>()?;
    if rect.len() != 4 {
        return None;
    }
    let appear = row["tick_appear"].as_u64()?;
    let end = row["tick_end"].as_u64()?;
    if end < appear {
        return None;
    }
    Some(json!([
        row["car"].as_u64()?,
        row["j"].as_u64().unwrap_or(0),
        rect[0],
        rect[1],
        rect[2],
        rect[3],
        appear,
        end,
        row["tick_hit"].as_i64().unwrap_or(-1),
        row["outcome"].as_str().unwrap_or("")
    ]))
}

/// Reads `obstacles.jsonl` rows of `generation`; `Ok(None)` when the file is absent.
fn read_boxes(path: &Path, generation: u64) -> io::Result<Option<Vec<Value>>> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut out = Vec::new();
    for (n, line) in io::BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line)
            .map_err(|e| invalid(format!("obstacles.jsonl line {}: {e}", n + 1)))?;
        if row["gen"].as_u64() != Some(generation) {
            continue;
        }
        out.push(box_row(&row).ok_or_else(|| {
            invalid(format!(
                "obstacles.jsonl line {}: box without car/rect_m/ticks",
                n + 1
            ))
        })?);
    }
    Ok(Some(out))
}

/// Builds the payload. `meta` is the page metadata (replay sidecar merged).
pub fn load(replay: &Path, meta: &Value, check: &str) -> io::Result<Value> {
    let dir = replay.parent().unwrap_or_else(|| Path::new("."));
    let generation = meta["generation"].as_u64().unwrap_or(0);
    let seed = meta["world_seed"].as_u64().unwrap_or(0);
    // The metadata copy is preferred (written by the same run for this very replay).
    let (pieces, piece_source) = if meta["piece_table"].is_object() {
        (Value::Null, "metadata".to_string())
    } else {
        let name = format!("pieces_{seed}.json");
        match std::fs::read(dir.join(&name)) {
            Ok(bytes) => {
                let table: Value = serde_json::from_slice(&bytes).map_err(invalid)?;
                if table["seed"].as_u64() != Some(seed) || !table["intervals"].is_array() {
                    return Err(invalid(format!(
                        "{name} is not the piece table of seed {seed}"
                    )));
                }
                (table, name)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => (Value::Null, String::new()),
            Err(e) => return Err(e),
        }
    };
    let boxes = read_boxes(&dir.join("obstacles.jsonl"), generation)?;
    Ok(json!({
        "version": 1,
        "pieces": pieces,
        "piece_source": piece_source,
        "boxes": boxes,
        "check": check,
    }))
}

/// Adds the long-track view (style, data, text, script) before the final `</body>`.
pub fn inject(mut html: String, view: &Value) -> io::Result<String> {
    let at = html
        .rfind("</body>")
        .ok_or_else(|| invalid("player template has no </body>"))?;
    let block = format!(
        "<style>{}</style><script>window.REPLAY_TRACKVIEW={};</script><script>{}</script><script>{}</script>",
        include_str!("../assets/replay_player/track_view.css"),
        super::script_json(view),
        include_str!("../assets/replay_player/track_view_text_pt.js"),
        include_str!("../assets/replay_player/track_view.js"),
    );
    html.insert_str(at, &block);
    Ok(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_of_other_generations_are_skipped_and_bad_rows_refused() {
        let dir = std::env::temp_dir().join("universe_track_view_boxes");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("obstacles.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"gen":0,"car":2,"j":1,"rect_m":[1,2,3,4],"tick_appear":10,"tick_end":20,"tick_hit":15,"outcome":"hit"}"#,
                "\n",
                r#"{"gen":1,"car":0,"j":0,"rect_m":[1,2,3,4],"tick_appear":10,"tick_end":20,"outcome":"passed"}"#,
                "\n"
            ),
        )
        .unwrap();
        let rows = read_boxes(&path, 0).unwrap().unwrap();
        assert_eq!(
            rows,
            vec![json!([2, 1, 1.0, 2.0, 3.0, 4.0, 10, 20, 15, "hit"])]
        );
        assert_eq!(read_boxes(&path, 1).unwrap().unwrap()[0][8], -1);
        std::fs::write(
            &path,
            r#"{"gen":0,"car":0,"rect_m":[1,2],"tick_appear":1,"tick_end":2}"#,
        )
        .unwrap();
        assert!(read_boxes(&path, 0).is_err());
        assert!(read_boxes(&dir.join("absent.jsonl"), 0).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn piece_file_must_belong_to_the_seed() {
        let dir = std::env::temp_dir().join("universe_track_view_pieces");
        std::fs::create_dir_all(&dir).unwrap();
        let replay = dir.join("gen0000.replay");
        let meta = json!({"world_seed": 7, "generation": 0});
        assert_eq!(load(&replay, &meta, "c").unwrap()["piece_source"], "");
        std::fs::write(dir.join("pieces_7.json"), r#"{"seed":8,"intervals":[]}"#).unwrap();
        assert!(load(&replay, &meta, "c").is_err());
        std::fs::write(dir.join("pieces_7.json"), r#"{"seed":7,"intervals":[]}"#).unwrap();
        let v = load(&replay, &meta, "c").unwrap();
        assert_eq!(v["piece_source"], "pieces_7.json");
        let with_meta = json!({"world_seed": 7, "piece_table": {"intervals": []}});
        assert_eq!(
            load(&replay, &with_meta, "c").unwrap()["piece_source"],
            "metadata"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
