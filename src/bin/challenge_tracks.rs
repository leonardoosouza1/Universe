//! `challenge_tracks` — table + top-view gallery of challenge tracks (#290).
//!
//! For each variant: generates the track, builds the same `VoxelWorld` gpu_evolve
//! builds for its seed, runs the passability gate (`validar_pista`), measures the
//! difficulty (`pista_gen::medir`) and draws the track with every piece labelled.
//!
//! ```text
//! challenge_tracks --width 28 --lap 800 --variants 1-12 --html out/pistas.html
//! challenge_tracks --drills all --widths 28,16 --lap 800 --variants 1-3 --html drills.html
//! challenge_tracks --drills all --widths 28,16 --laps 800,900 --variants 1-6 --drill-check
//! ```

use std::fmt::Write as _;

use bevy::math::Vec2;
use universe::challenge_track::{ChallengeTrack, Kind, drill, encode, strict};
use universe::pista_gen::medir;
use universe::world::{VoxelWorld, silence_map_diag, track_holes_for_seed};

fn parse_variants(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (u32, u32) = (a.trim().parse().unwrap(), b.trim().parse().unwrap());
            out.extend(a..=b);
        } else if !part.trim().is_empty() {
            out.push(part.trim().parse().unwrap());
        }
    }
    out
}

fn colour(k: Kind) -> &'static str {
    match k {
        Kind::Long => "#4fc3f7",
        Kind::Short => "#ffb74d",
        Kind::S => "#ce93d8",
        Kind::U => "#ff8a65",
        Kind::L => "#81c784",
        Kind::V => "#fff176",
        Kind::Straight => "#90a4ae",
        Kind::SChain => "#f48fb1",
        Kind::SGrow => "#80deea",
        Kind::Filler => "#78909c",
        // gauntlet kinds are drawn by `gauntlet_tracks`
        _ => "#bdbdbd",
    }
}

/// Turn side as drawn (y flipped to point up, same orientation as `replay_view`):
/// "U<" = left, "V>" = right; S shows its first bend.
fn tag(k: Kind, hand: f32) -> String {
    match k {
        Kind::Straight => k.label().to_string(),
        _ => format!("{}{}", k.label(), if hand > 0.0 { "<" } else { ">" }),
    }
}

struct Row {
    variant: u32,
    seed: u64,
    width: u32,
    strict: String,
    track: ChallengeTrack,
    defects: Vec<String>,
    holes: Vec<Vec2>,
    d_freio: f32,
    label: &'static str,
    start: Vec2,
    /// Drill rows (#292): extra header text (type, share of the lap that is the drill).
    drill_note: Option<String>,
}

fn card(r: &Row, width: f32) -> String {
    // metres, y flipped so the picture matches `replay_view` (y up)
    let flip = |p: Vec2| Vec2::new(p.x, -p.y);
    let m: Vec<Vec2> = r.track.wps_cells.iter().map(|p| flip(*p * 3.0)).collect();
    let (mut mn, mut mx) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in &m {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let pad = width + 30.0;
    let (x0, y0, w, h) = (
        mn.x - pad,
        mn.y - pad,
        mx.x - mn.x + 2.0 * pad,
        mx.y - mn.y + 2.0 * pad,
    );
    let pts = |s: &[Vec2]| {
        s.iter()
            .map(|p| format!("{:.1},{:.1}", p.x, p.y))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg viewBox="{x0:.1} {y0:.1} {w:.1} {h:.1}" width="520" height="{:.0}" style="background:#0b0e14">"##,
        520.0 * h / w
    );
    // walls, road, centre line
    let _ = write!(
        svg,
        r##"<polyline points="{}" fill="none" stroke="#5d4630" stroke-width="{:.1}" stroke-linejoin="round"/>"##,
        pts(&m),
        width + 9.0
    );
    let _ = write!(
        svg,
        r##"<polyline points="{}" fill="none" stroke="#2c3240" stroke-width="{width:.1}" stroke-linejoin="round"/>"##,
        pts(&m)
    );
    for (i, p) in r.track.pieces.iter().enumerate() {
        let seg = &m[p.first_wp..=p.last_wp];
        let _ = write!(
            svg,
            r##"<polyline points="{}" fill="none" stroke="{}" stroke-width="3.5" stroke-linecap="round"/>"##,
            pts(seg),
            colour(p.kind)
        );
        let mid = seg[seg.len() / 2];
        let _ = write!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" fill="{}" font-size="17" font-weight="700" font-family="monospace" text-anchor="middle" stroke="#0b0e14" stroke-width="4" paint-order="stroke">{}·{}</text>"##,
            mid.x,
            mid.y + 6.0,
            colour(p.kind),
            i + 1,
            tag(p.kind, p.hand)
        );
    }
    for hcell in &r.holes {
        let c = flip(*hcell * 3.0) - Vec2::new(0.0, 6.0);
        let _ = write!(
            svg,
            r##"<rect x="{:.1}" y="{:.1}" width="6" height="6" fill="#ff1744" stroke="#fff" stroke-width="0.8"/>"##,
            c.x, c.y
        );
    }
    let (a, b) = (m[0], m[1]);
    let dir = (b - a).normalize_or_zero();
    let start = flip(r.start);
    let tip = start + dir * 22.0;
    let _ = write!(
        svg,
        r##"<circle cx="{:.1}" cy="{:.1}" r="6" fill="#00e676"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#00e676" stroke-width="3"/>"##,
        start.x, start.y, start.x, start.y, tip.x, tip.y
    );
    svg.push_str("</svg>");
    let gate = if r.defects.is_empty() {
        "validar_pista OK".to_string()
    } else {
        format!("validar_pista {} defect(s)", r.defects.len())
    };
    let note = r
        .drill_note
        .as_ref()
        .map_or(String::new(), |n| format!(r##"<p class="drill">{n}</p>"##));
    format!(
        r##"<div class="card"><h3>variant {} · width {} m · seed {}</h3>{note}<p>lap {:.0} m · min radius {:.1} m · braking demand {:.0} m ({}) · holes {} · {}</p>{}</div>"##,
        r.variant,
        r.width,
        r.seed,
        r.track.lap_m,
        r.track.r_min_m,
        r.d_freio,
        r.label,
        r.holes.len(),
        gate,
        svg
    )
}


fn parse_list(s: &str) -> Vec<u32> {
    s.split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse().expect("number list"))
        .collect()
}

/// One table row + card data for (width, variant), or the rejection text.
fn build_row(width: u32, lap: u32, v: u32) -> Result<Row, String> {
    let seed = encode(width, lap, v).ok_or("out of range")?;
    build_row_seed(seed, width, v)
}

/// Same row for any band seed (legacy, family or drill).
fn build_row_seed(seed: u64, width: u32, v: u32) -> Result<Row, String> {
    let w = width as f32;
    let track = universe::world::challenge_track_for_seed(seed)?;
    let drill_note = track.drill.map(|d| {
        let (m, share) = drill::drilled_share(&track);
        let filler: f32 = track
            .pieces
            .iter()
            .filter(|p| p.kind == Kind::Filler)
            .map(|p| p.length_m)
            .sum::<f32>()
            + 0.0; // empty f32 sum is -0.0
        let what = match d.kind {
            drill::DrillKind::Mix => "named curves (all but the 2 STRAIGHT pieces)".to_string(),
            k => format!("{} × {}", drill::copies(&track), k.label()),
        };
        format!(
            "{}: drilled = {what} = {m:.0} m = <b>{:.0}% of the lap</b> · filler ring {filler:.0} m ({:.0}%) · straights/connectors/separations {:.0} m ({:.0}%)",
            d.kind.label(),
            100.0 * share,
            100.0 * filler / track.lap_m,
            track.lap_m - m - filler,
            100.0 * (track.lap_m - m - filler) / track.lap_m
        )
    });
    let world = {
        let _q = silence_map_diag();
        VoxelWorld::new(seed, w)
    };
    assert_eq!(world.waypoints_world.len(), track.wps_cells.len());
    let defects = world.validar_pista(w, world.lap_distance);
    let holes = track_holes_for_seed(seed, &track.wps_cells, w / 3.0);
    let d = medir(&track.wps_cells, w, 40.0);
    let metres: Vec<Vec2> = track.wps_cells.iter().map(|p| *p * 3.0).collect();
    let strict = match strict::check(&metres, w) {
        Ok(()) => {
            let fold = strict::tightest_fold(&metres, w).map_or("-".into(), |f| format!("{:.1}", f.0));
            format!("OK (fold {fold} m)")
        }
        Err(e) => format!("FAIL {e}"),
    };
    Ok(Row {
        variant: v,
        seed,
        width,
        start: Vec2::new(world.start_pos.x, world.start_pos.z),
        track,
        defects,
        holes,
        d_freio: d.d_freio,
        label: d.rotulo(),
        strict,
        drill_note,
    })
}

fn order_of(r: &Row) -> String {
    r.track
        .pieces
        .iter()
        .map(|p| tag(p.kind, p.hand))
        .collect::<Vec<_>>()
        .join(" ")
}

fn print_row(r: &Row) {
    let hole_txt: Vec<String> = r
        .holes
        .iter()
        .map(|h| {
            let c = *h * 3.0;
            let (k, _) = r
                .track
                .pieces
                .iter()
                .enumerate()
                .map(|(n, p)| {
                    let dmin = (p.first_wp..=p.last_wp)
                        .map(|j| (r.track.wps_cells[j] * 3.0).distance(c))
                        .fold(f32::MAX, f32::min);
                    (n, dmin)
                })
                .fold((0, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
            format!("{}·{}", k + 1, r.track.pieces[k].kind.label())
        })
        .collect();
    println!(
        "| {} | {} | {} | {} | {:.0} | {:.1} | {:.1} | {:.0} | {} | {} ({}) | {} | {} | {} |",
        r.variant,
        r.seed,
        r.width,
        r.track.attempt,
        r.track.lap_m,
        r.track.r_min_m,
        r.track.min_clearance_m,
        r.d_freio,
        r.label,
        r.holes.len(),
        hole_txt.join(" "),
        if r.defects.is_empty() {
            "OK".to_string()
        } else {
            format!(
                "{} defects: {}",
                r.defects.len(),
                r.defects[..r.defects.len().min(3)].join("; ")
            )
        },
        r.strict,
        order_of(r)
    );
}

/// Shares of one drill track: (drilled m, drilled %, filler %).
fn shares(t: &ChallengeTrack) -> (f32, f32, f32) {
    let (m, share) = drill::drilled_share(t);
    let filler: f32 = t
        .pieces
        .iter()
        .filter(|p| p.kind == Kind::Filler)
        .map(|p| p.length_m)
        .sum::<f32>()
        + 0.0; // empty f32 sum is -0.0
    (m, 100.0 * share, 100.0 * filler / t.lap_m)
}

/// FNV hash of the waypoint bits (distinct geometry).
fn geometry_hash(t: &ChallengeTrack) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for p in &t.wps_cells {
        for b in p.x.to_bits().to_le_bytes().iter().chain(p.y.to_bits().to_le_bytes().iter()) {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Straight (m) before and after every drilled copy, in lap order (cyclic: the gap
/// after the last piece runs over the closing connector and the start straight).
fn copy_gaps(t: &ChallengeTrack) -> Vec<(f32, f32)> {
    let Some(k) = t.drill.and_then(|d| d.kind.piece()) else {
        return Vec::new();
    };
    let m: Vec<Vec2> = t.wps_cells.iter().map(|p| *p * 3.0).collect();
    let arc = |i: usize, j: usize| -> f32 { (i..j).map(|q| m[q].distance(m[q + 1])).sum() };
    let n = t.pieces.len();
    let after = |a: usize| -> f32 {
        let p = &t.pieces[a];
        if a + 1 < n {
            arc(p.last_wp, t.pieces[a + 1].first_wp)
        } else {
            arc(p.last_wp, m.len() - 1) + arc(0, t.pieces[0].first_wp)
        }
    };
    (0..n)
        .filter(|&a| t.pieces[a].kind == k)
        .map(|a| (after(if a == 0 { n - 1 } else { a - 1 }), after(a)))
        .collect()
}

/// Shortest straight after a drilled copy.
fn min_separation(t: &ChallengeTrack) -> Option<f32> {
    copy_gaps(t).iter().map(|g| g.1).reduce(f32::min)
}

/// Shortest straight before a drilled copy.
fn min_before(t: &ChallengeTrack) -> Option<f32> {
    copy_gaps(t).iter().map(|g| g.0).reduce(f32::min)
}

/// `--drill-check` (#292 review H2/M4): for every (type, width, lap) how many of the
/// variants build (generator + strict gate + world gate + `validar_pista`), the copies,
/// the drilled share, the shortest separation and how many DISTINCT layouts the
/// variants give (piece order + sides, and geometry).
fn drill_check(kinds: &[drill::DrillKind], widths: &[u32], laps: &[u32], variants: &[u32]) {
    println!(
        "| type | width | lap target | built | copies | lap m | drilled % | min straight before copy m | min straight after copy m (both >= 2w) | distinct order+sides | distinct geometry | piece r_min vs half-width | rejected |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut failed = 0;
    for &k in kinds {
        for &w in widths {
            for &lap in laps {
                let mut ok = Vec::new();
                let mut bad = Vec::new();
                for &v in variants {
                    match drill::encode(k, w, lap, v)
                        .ok_or_else(|| "out of range".to_string())
                        .and_then(|seed| build_row_seed(seed, w, v))
                    {
                        Ok(r) if r.defects.is_empty() && r.strict.starts_with("OK") => ok.push(r),
                        Ok(r) => bad.push(format!("v{v}: validar_pista {} / strict {}", r.defects.len(), r.strict)),
                        Err(e) => bad.push(format!("v{v}: {e}")),
                    }
                }
                failed += bad.len();
                let copies: std::collections::BTreeSet<usize> = ok.iter().map(|r| drill::copies(&r.track)).collect();
                let pct: Vec<f32> = ok.iter().map(|r| shares(&r.track).1).collect();
                let lo = pct.iter().copied().fold(f32::MAX, f32::min);
                let hi = pct.iter().copied().fold(f32::MIN, f32::max);
                let sep = ok
                    .iter()
                    .filter_map(|r| min_separation(&r.track))
                    .fold(f32::MAX, f32::min);
                let bef = ok.iter().filter_map(|r| min_before(&r.track)).fold(f32::MAX, f32::min);
                let laps_m: Vec<f32> = ok.iter().map(|r| r.track.lap_m).collect();
                let (l0, l1) = (laps_m.iter().copied().fold(f32::MAX, f32::min), laps_m.iter().copied().fold(f32::MIN, f32::max));
                let orders: std::collections::BTreeSet<String> = ok.iter().map(order_of).collect();
                let geoms: std::collections::BTreeSet<u64> = ok.iter().map(|r| geometry_hash(&r.track)).collect();
                let radius = match k {
                    drill::DrillKind::Mix => "-".to_string(),
                    _ => {
                        let r = ok.first().map_or(0.0, |r| r.track.r_min_m);
                        format!("track r_min {r:.1} m {} half-width {:.0} m", if r > w as f32 / 2.0 { ">" } else { "<=" }, w as f32 / 2.0)
                    }
                };
                println!(
                    "| {} | {w} | {lap} | {}/{} | {:?} | {} | {} | {} | {} | {} | {} | {radius} | {} |",
                    k.label(),
                    ok.len(),
                    variants.len(),
                    copies,
                    if ok.is_empty() { "-".into() } else { format!("{l0:.0}-{l1:.0}") },
                    if ok.is_empty() { "-".into() } else { format!("{lo:.1}-{hi:.1}") },
                    if bef < f32::MAX { format!("{bef:.1}") } else { "-".into() },
                    if sep < f32::MAX { format!("{sep:.1}") } else { "-".into() },
                    orders.len(),
                    geoms.len(),
                    if bad.is_empty() { "-".to_string() } else { bad.join("; ") }
                );
            }
        }
    }
    if failed > 0 {
        eprintln!("{failed} drill seed(s) rejected");
        std::process::exit(1);
    }
}

/// `--drills all|TYPE,...` (#292): table + gallery, one row per drill type and width.
fn drill_gallery(kinds: &[drill::DrillKind], widths: &[u32], lap: u32, variants: &[u32], html: Option<String>) {
    println!(
        "| type | width | var | seed | attempt | lap m | copies | drilled m | drilled % | filler % | straight before/after each copy m | r_min m | clearance m | holes | validar_pista | strict gate | order (< left, > right, as drawn) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut rows: Vec<(u32, drill::DrillKind, Vec<(u32, Result<Row, String>)>)> = Vec::new();
    let mut rejected = 0;
    for &width in widths {
        for &k in kinds {
            let mut line = Vec::new();
            for &v in variants {
                let r = drill::encode(k, width, lap, v)
                    .ok_or_else(|| "out of range".to_string())
                    .and_then(|seed| build_row_seed(seed, width, v));
                match &r {
                    Ok(r) => {
                        let (m, share, filler) = shares(&r.track);
                        println!(
                            "| {} | {width} | {v} | {} | {} | {:.0} | {} | {m:.0} | {share:.1} | {filler:.1} | {} | {:.1} | {:.1} | {} | {} | {} | {} |",
                            k.label(),
                            r.seed,
                            r.track.attempt,
                            r.track.lap_m,
                            drill::copies(&r.track),
                            copy_gaps(&r.track).iter().map(|(b, a)| format!("{b:.0}/{a:.0}")).collect::<Vec<_>>().join(" "),
                            r.track.r_min_m,
                            r.track.min_clearance_m,
                            r.holes.len(),
                            if r.defects.is_empty() { "OK".into() } else { format!("{} defects", r.defects.len()) },
                            r.strict,
                            order_of(r)
                        );
                    }
                    Err(e) => {
                        rejected += 1;
                        println!("| {} | {width} | {v} | {:?} | REJECTED: {e} |", k.label(), drill::encode(k, width, lap, v));
                    }
                }
                line.push((v, r));
            }
            rows.push((width, k, line));
        }
    }
    if let Some(path) = html {
        let mut page = String::from(
            r##"<!DOCTYPE html><html><head><meta charset="utf-8"><title>Drill tracks</title><style>
body{background:#0b0e14;color:#e6edf3;font-family:sans-serif;margin:16px}
.row{display:flex;gap:14px;margin-bottom:14px;flex-wrap:wrap}
.card{background:#141a24;border:1px solid #2c3240;border-radius:8px;padding:10px;width:540px}
h1{font-size:21px}h2{font-size:18px;margin:20px 0 6px;color:#ffd54f}h3{margin:2px 0;font-size:15px}p{margin:4px 0 8px;font-size:14px;color:#d7dde4}
p.drill{color:#f0f4f8;font-size:15px}b{color:#ffd54f}h1.w{color:#80d8ff;border-top:2px solid #2c3240;padding-top:14px}
.leg span{display:inline-block;margin-right:14px;font-weight:700;font-family:monospace;font-size:15px}</style></head><body>"##,
        );
        let wtxt: Vec<String> = widths.iter().map(|w| format!("{w} m")).collect();
        let _ = write!(
            page,
            "<h1>Drill tracks (#292, generator v3) · widths {} · target lap {lap} m · one curve type per track, every copy isolated</h1>",
            wtxt.join(" and ")
        );
        page.push_str(r##"<p class="leg">"##);
        for k in [
            Kind::Long,
            Kind::Short,
            Kind::S,
            Kind::U,
            Kind::L,
            Kind::V,
            Kind::SChain,
            Kind::SGrow,
            Kind::Filler,
            Kind::Straight,
        ] {
            let _ = write!(page, r##"<span style="color:{}">{}</span>"##, colour(k), k.label());
        }
        let _ = write!(
            page,
            r##"<span style="color:#ff1744">■ hole</span><span style="color:#00e676">● start →</span></p>
<p><b>Generator v3.</b> Turning drills LONG, L, SHORT and V have NO filler: the lap's 360° is made by the drilled piece itself — polygon corners all to one side (LONG and L: 4, V: 3, SHORT: 6) — plus left/right jog pairs on the sides. U (out-and-back switchback pairs: two hairpins alone make parallel legs the closure cannot solve) and the S-type drills (S, S-CHAIN, S-GROW, net zero turn) keep the same filler ring (4 arcs, radius {:.0} m, 90° each). <b>Every copy has a straight of at least {:.0} × the width BEFORE and AFTER it</b> (56 m at width 28, 32 m at width 16): two copies, or a copy and a ring arc, never touch. N is the most copies that fit the lap at that width. Seed = 5_900_000_000 + type×10_000_000 + width×100_000 + lap×100 + variant (type 0 MIX, 1 LONG, 2 SHORT, 3 S, 4 U, 5 L, 6 V, 7 S-CHAIN, 8 S-GROW). MIX = the existing 12-piece set (control). Number = piece order along the lap; "&lt;" first bend to the left, "&gt;" right, as drawn. LONG r 45 m 90° · SHORT r 14 m 60° · L r 10 m 90° · V r 8 m 120° · U 180° (r grows with width) · S r 20 m 60° + 10 m + r 20 m 60° · S-CHAIN = {} S in a row · S-GROW = r 14 m 60° + 10 m + r 45 m 60° (starts tight, ends long). Recommended width for SHORT, L and V: 16 m — at 28 m the half-width (14 m) is at or above their radius and the corner can be cut.</p>"##,
            drill::FILLER_RADIUS_M,
            drill::SEPARATION_WIDTHS,
            drill::S_CHAIN_LEN
        );
        let mut current_w = 0;
        for (w, k, line) in &rows {
            if *w != current_w {
                current_w = *w;
                let _ = write!(page, r##"<h1 class="w">Width {w} m</h1>"##);
            }
            let copies: std::collections::BTreeSet<usize> = line
                .iter()
                .filter_map(|(_, r)| r.as_ref().ok().map(|r| drill::copies(&r.track)))
                .collect();
            let count = match k {
                drill::DrillKind::Mix => "12 pieces of the existing set".to_string(),
                k => format!("{:?} × {}{}", copies, k.label(), if k.ring_corners() > 0 { " (corners + jogs, no filler)" } else { " + filler ring" }),
            };
            let _ = write!(page, r##"<h2>{} · width {w} m · {count}</h2><div class="row">"##, k.label());
            for (v, r) in line {
                match r {
                    Ok(r) => page.push_str(&card(r, *w as f32)),
                    Err(e) => {
                        let _ = write!(
                            page,
                            r##"<div class="card"><h3>variant {v}</h3><p>REJECTED: {e}</p></div>"##
                        );
                    }
                }
            }
            page.push_str("</div>");
        }
        page.push_str("</body></html>\n");
        std::fs::write(&path, page).expect("write html");
        eprintln!("wrote {path}");
    }
    if rejected > 0 {
        eprintln!("{rejected} drill seed(s) rejected");
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut widths, mut lap, mut variants, mut html) = (vec![28u32], 800u32, (1..=12).collect(), None);
    let mut drills: Option<Vec<drill::DrillKind>> = None;
    let (mut laps, mut drill_check_on): (Option<Vec<u32>>, bool) = (None, false);
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--drills" => {
                drills = Some(if v == "all" {
                    drill::ALL.to_vec()
                } else {
                    v.split(',')
                        .map(|t| {
                            drill::DrillKind::parse(t).unwrap_or_else(|| {
                                eprintln!("unknown drill type {t}");
                                std::process::exit(2)
                            })
                        })
                        .collect()
                })
            }
            "--width" => widths = vec![v.parse().expect("--width")],
            "--widths" => widths = parse_list(&v),
            "--lap" => lap = v.parse().expect("--lap"),
            "--variants" => variants = parse_variants(&v),
            "--html" => html = Some(v),
            "--laps" => laps = Some(parse_list(&v)),
            "--drill-check" => {
                drill_check_on = true;
                i += 1;
                continue;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    if let Some(kinds) = drills {
        if drill_check_on {
            let laps = laps.unwrap_or_else(|| vec![lap]);
            return drill_check(&kinds, &widths, &laps, &variants);
        }
        return drill_gallery(&kinds, &widths, lap, &variants, html);
    }
    println!(
        "| var | seed | width | attempt | lap m | r_min m | clearance m | d_freio m | difficulty | holes | validar_pista | strict gate | order (< left, > right, as drawn) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    // rows[v_idx][w_idx]
    let mut rows: Vec<Vec<Option<Row>>> = Vec::new();
    for &v in &variants {
        let mut line = Vec::new();
        for &width in &widths {
            match build_row(width, lap, v) {
                Ok(r) => {
                    print_row(&r);
                    line.push(Some(r));
                }
                Err(e) => {
                    let seed = encode(width, lap, v).map_or("-".into(), |s| s.to_string());
                    println!("| {v} | {seed} | {width} | - | - | - | - | - | - | - | REJECTED: {e} | | |");
                    line.push(None);
                }
            }
        }
        rows.push(line);
    }
    if widths.len() > 1 {
        // same layout across widths? (A2): piece order and sides per width
        println!();
        let head: Vec<String> = widths.iter().map(|w| format!("order at w{w}")).collect();
        println!("| var | {} | same order+sides at every width |", head.join(" | "));
        println!("|---|{}---|", "---|".repeat(widths.len()));
        for (vi, line) in rows.iter().enumerate() {
            let orders: Vec<String> = line
                .iter()
                .map(|r| r.as_ref().map_or("REJECTED".into(), order_of))
                .collect();
            let same = line.iter().all(Option::is_some) && orders.iter().all(|o| *o == orders[0]);
            println!(
                "| {} | {} | {} |",
                variants[vi],
                orders.join(" | "),
                if same { "yes" } else { "NO" }
            );
        }
    }
    if let Some(path) = html {
        let mut page = String::from(
            r##"<!DOCTYPE html><html><head><meta charset="utf-8"><title>Challenge tracks</title><style>
body{background:#0b0e14;color:#e6edf3;font-family:sans-serif;margin:16px}
.grid{display:flex;flex-wrap:wrap;gap:14px}.row{display:flex;gap:14px;margin-bottom:14px;flex-wrap:wrap}
.card{background:#141a24;border:1px solid #2c3240;border-radius:8px;padding:10px;width:540px}
h1{font-size:20px}h2{font-size:17px;margin:18px 0 6px;color:#ffd54f}h3{margin:2px 0;font-size:15px}p{margin:4px 0 8px;font-size:13px;color:#c9d1d9}
.leg span{display:inline-block;margin-right:14px;font-weight:700;font-family:monospace}</style></head><body>"##,
        );
        let wtxt: Vec<String> = widths.iter().map(|w| format!("{w} m")).collect();
        let _ = write!(
            page,
            "<h1>Challenge tracks · width {} · target lap {lap} m · same piece set, order and side drawn by the seed</h1>",
            wtxt.join(" next to ")
        );
        page.push_str(r##"<p class="leg">"##);
        for k in [
            Kind::Long,
            Kind::Short,
            Kind::S,
            Kind::U,
            Kind::L,
            Kind::V,
            Kind::Straight,
        ] {
            let _ = write!(
                page,
                r##"<span style="color:{}">{}</span>"##,
                colour(k),
                k.label()
            );
        }
        page.push_str(
            r##"<span style="color:#ff1744">■ hole</span><span style="color:#00e676">● start →</span></p>
<p>Number = piece order along the lap. "&lt;" turns left, "&gt;" right, as drawn; on S it is the first bend. Brown band = wall (4.5 m each side). LONG r 45 m 90° · SHORT r 14 m 60° · L r 10 m 90° · V r 8 m 120° · U 180° (r grows with width) · S two bends r 20 m 60° · STRAIGHT 40 m. Variants 500+ are the FAMILY sub-band: one layout, the same order and sides at widths 28, 24, 20 and 16 m.</p>"##,
        );
        let multi = widths.len() > 1;
        if !multi {
            page.push_str(r##"<div class="grid">"##);
        }
        for (vi, line) in rows.iter().enumerate() {
            if multi {
                let orders: Vec<Option<String>> = line.iter().map(|r| r.as_ref().map(order_of)).collect();
                let same = orders.iter().all(|o| o.is_some() && *o == orders[0]);
                let _ = write!(
                    page,
                    r##"<h2>variant {} · {}</h2><div class="row">"##,
                    variants[vi],
                    if same { "same order and sides at every width" } else { "DIFFERENT layout across widths" }
                );
            }
            for (wi, r) in line.iter().enumerate() {
                match r {
                    Some(r) => page.push_str(&card(r, r.width as f32)),
                    None => {
                        let _ = write!(
                            page,
                            r##"<div class="card"><h3>variant {} · width {} m</h3><p>REJECTED</p></div>"##,
                            variants[vi], widths[wi]
                        );
                    }
                }
            }
            if multi {
                page.push_str("</div>");
            }
        }
        if !multi {
            page.push_str("</div>");
        }
        page.push_str("</body></html>\n");
        std::fs::write(&path, page).expect("write html");
        eprintln!("wrote {path}");
    }
}
