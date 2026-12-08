//! Lossless terrain facts needed by scene replay viewers.

use crate::world::{VoxelType, VoxelWorld};
use serde_json::{Value, json};

/// Snapshot the material cells that are hazards in the recorded world.
/// Coordinates are integer grid indices, in the same row-major order as `VoxelWorld::grid`.
pub fn snapshot(world: &VoxelWorld) -> Value {
    let hole_cells: Vec<[usize; 2]> = world
        .grid
        .iter()
        .enumerate()
        .filter_map(|(index, material)| {
            if *material == VoxelType::Hole {
                Some([index % world.size, index / world.size])
            } else {
                None
            }
        })
        .collect();
    json!({
        "schema_version": 1,
        "cell_size_m": world.cell_size,
        "grid_size": world.size,
        "alignment": "cell_center",
        "hole_cells": hole_cells,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Identity of the recorded track: sha256 of the centre line (`waypoints_world`, x then z
/// as little-endian f32 bits, in order) and of the hole cells (grid index, u32 LE each),
/// plus their counts and the lap length. The recorder writes it next to `terrain`; the
/// viewer rebuilds the world from the seed and refuses to draw a track whose identity
/// differs (an older binary that does not know the track family falls back to another
/// track: same seed, different road).
pub fn track_identity(world: &VoxelWorld) -> Value {
    use sha2::{Digest, Sha256};
    let mut line = Sha256::new();
    for p in &world.waypoints_world {
        line.update(p.x.to_bits().to_le_bytes());
        line.update(p.y.to_bits().to_le_bytes());
    }
    let mut holes = Sha256::new();
    let mut hole_count = 0usize;
    for (index, material) in world.grid.iter().enumerate() {
        if *material == VoxelType::Hole {
            holes.update((index as u32).to_le_bytes());
            hole_count += 1;
        }
    }
    json!({
        "schema_version": 1,
        "waypoints": world.waypoints_world.len(),
        "waypoints_sha256": hex(&line.finalize()),
        "lap_distance_m": world.lap_distance,
        "hole_cells": hole_count,
        "hole_cells_sha256": hex(&holes.finalize()),
    })
}

/// Compares the world the viewer rebuilt with what the run recorded. `Ok(text)` names the
/// evidence used; `Err(text)` says what differs. Evidence, strongest first:
/// `track_identity` (exact hashes), the `--piece-stats` table (lap length bit-exact and
/// waypoint count), and the recorded hole cells (same set). `Ok` with "unverified" when
/// the recording holds none of them.
pub fn verify_rebuilt(world: &VoxelWorld, meta: &Value) -> Result<String, String> {
    let mut evidence = Vec::new();
    if let Some(recorded) = meta.get("track_identity").filter(|v| v.is_object()) {
        let rebuilt = track_identity(world);
        for key in ["waypoints", "waypoints_sha256", "lap_distance_m"] {
            if recorded[key] != rebuilt[key] {
                return Err(format!(
                    "track_identity.{key}: recorded {} but the rebuilt world gives {}",
                    recorded[key], rebuilt[key]
                ));
            }
        }
        evidence.push(format!(
            "centre line sha256 {} ({} waypoints)",
            &rebuilt["waypoints_sha256"].as_str().unwrap_or("")[..12],
            rebuilt["waypoints"]
        ));
    }
    if let Some(table) = meta.get("piece_table").filter(|v| v.is_object()) {
        let lap = table["lap_m"].as_f64();
        if lap != Some(f64::from(world.lap_distance)) {
            return Err(format!(
                "piece_table.lap_m {} differs from the rebuilt lap {} m",
                table["lap_m"], world.lap_distance
            ));
        }
        let last_wp = table["intervals"]
            .as_array()
            .and_then(|a| a.iter().filter_map(|i| i["last_wp"].as_u64()).max());
        if last_wp.map(|w| w as usize + 1) != Some(world.waypoints_world.len()) {
            return Err(format!(
                "piece_table covers {} waypoints but the rebuilt track has {}",
                last_wp.map_or(0, |w| w + 1),
                world.waypoints_world.len()
            ));
        }
        evidence.push(format!(
            "piece table (lap {} m bit-exact)",
            world.lap_distance
        ));
    }
    if let Some(cells) = meta["terrain"]["hole_cells"].as_array()
        && meta["terrain_provenance"].as_str()
            != Some("reconstructed_from_seed_and_recorded_settings")
    {
        let recorded: std::collections::BTreeSet<(u64, u64)> = cells
            .iter()
            .filter_map(|c| Some((c[0].as_u64()?, c[1].as_u64()?)))
            .collect();
        let rebuilt: std::collections::BTreeSet<(u64, u64)> = world
            .grid
            .iter()
            .enumerate()
            .filter(|(_, m)| **m == VoxelType::Hole)
            .map(|(i, _)| ((i % world.size) as u64, (i / world.size) as u64))
            .collect();
        if recorded != rebuilt {
            return Err(format!(
                "recorded hole cells ({}) differ from the rebuilt world's ({}; {} in common)",
                recorded.len(),
                rebuilt.len(),
                recorded.intersection(&rebuilt).count()
            ));
        }
        if !recorded.is_empty() {
            evidence.push(format!("{} hole cells identical", recorded.len()));
        }
    }
    if evidence.is_empty() {
        Ok("unverified: the recording holds no track identity, piece table or holes".into())
    } else {
        Ok(evidence.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::snapshot;

    #[test]
    fn identity_detects_a_moved_waypoint_and_a_hole() {
        use super::{track_identity, verify_rebuilt};
        let _quiet = silence_map_diag();
        let world = VoxelWorld::new(123, 28.0);
        let id = track_identity(&world);
        assert_eq!(id["waypoints"], world.waypoints_world.len());
        let meta = serde_json::json!({"track_identity": id, "terrain": snapshot(&world),
            "terrain_provenance": "recorded_world_grid"});
        assert!(verify_rebuilt(&world, &meta).is_ok());
        let mut moved = VoxelWorld::new(123, 28.0);
        moved.waypoints_world[3].x += 0.001;
        assert!(
            verify_rebuilt(&moved, &meta)
                .unwrap_err()
                .contains("waypoints_sha256")
        );
        let mut holed = VoxelWorld::new(123, 28.0);
        let road = holed
            .grid
            .iter()
            .position(|m| *m == VoxelType::Road)
            .unwrap();
        holed.grid[road] = VoxelType::Hole;
        assert!(
            verify_rebuilt(&holed, &meta)
                .unwrap_err()
                .contains("hole cells")
        );
        assert!(
            verify_rebuilt(&world, &serde_json::json!({}))
                .unwrap()
                .starts_with("unverified")
        );
    }
    use crate::world::{VoxelType, VoxelWorld, silence_map_diag};

    #[test]
    fn snapshot_reports_actual_holes_and_schema() {
        let _quiet = silence_map_diag();
        let mut world = VoxelWorld::new(123, 28.0);
        world.grid.fill(VoxelType::Road);
        world.grid[7 * world.size + 4] = VoxelType::Hole;
        world.grid[7 * world.size + 5] = VoxelType::Hole;
        let value = snapshot(&world);
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["cell_size_m"], 3.0);
        assert_eq!(value["grid_size"], world.size);
        let cells = value["hole_cells"].as_array().unwrap();
        assert_eq!(cells.len(), 2);
        for cell in cells {
            let x = cell[0].as_u64().unwrap() as usize;
            let z = cell[1].as_u64().unwrap() as usize;
            assert_eq!(world.grid[z * world.size + x], VoxelType::Hole);
        }
    }

    #[test]
    fn no_holes_snapshot_is_empty() {
        let _quiet = silence_map_diag();
        let mut world = VoxelWorld::new(123, 28.0);
        world.grid.fill(VoxelType::Road);
        assert!(
            snapshot(&world)["hole_cells"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }
}
