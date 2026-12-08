//! Gauntlet track gallery (#311/#312): generates every requested seed through the same
//! path gpu_evolve uses (`world::challenge_track_for_seed`, world gate included), times
//! it, and writes `gauntlet.json` (rows with difficulty summaries), `difficulty.tsv` and
//! a dark HTML gallery (owner-facing, Portuguese labels) into `--out`.
//!
//! Usage: gauntlet_tracks --widths 10,12,16 --laps 30,50 --variants 1-12 [--holes 3]
//!        --out DIR [--html-name galeria.html]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

use universe::challenge_track::gauntlet::{self, PIECE_TYPES, encode, holes};
use universe::challenge_track::{ChallengeTrack, Kind};

fn parse_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            out.extend(a.trim().parse::<u32>().unwrap()..=b.trim().parse::<u32>().unwrap());
        } else if !part.trim().is_empty() {
            out.push(part.trim().parse().unwrap());
        }
    }
    out
}

fn colour(k: Kind) -> &'static str {
    match k {
        Kind::Straight => "#90a4ae",
        Kind::SChain => "#f48fb1",
        Kind::U => "#ff8a65",
        Kind::V => "#fff176",
        Kind::L => "#81c784",
        Kind::Chicane => "#ba68c8",
        Kind::DecRadius => "#4dd0e1",
        Kind::IncRadius => "#4fc3f7",
        Kind::Sweeper => "#aed581",
        Kind::Kink => "#ffd54f",
        Kind::Close => "#e0e0e0",
        _ => "#bdbdbd",
    }
}

// check-language: off
fn nome(k: Kind) -> &'static str {
    match k {
        Kind::Straight => "reta",
        Kind::SChain => "S em sequência",
        Kind::U => "U (180°)",
        Kind::V => "V / grampo (150-170°)",
        Kind::L => "L (90°)",
        Kind::Chicane => "chicane",
        Kind::DecRadius => "raio decrescente",
        Kind::IncRadius => "raio crescente",
        Kind::Sweeper => "curva longa rápida",
        Kind::Kink => "dobra (10-25°)",
        Kind::Close => "fechamento (Dubins)",
        _ => "outro",
    }
}
// check-language: on

struct Row {
    seed: u64,
    width: u32,
    lap_hm: u32,
    variant: u32,
    ms: f64,
    track: Result<ChallengeTrack, String>,
}

fn svg(t: &ChallengeTrack) -> String {
    let w_cells = t.seed.width_m as f32 / 3.0;
    // the whole 320 x 320-cell world (960 m) at one fixed scale, so tracks compare
    let mut s = String::new();
    let _ = write!(
        s,
        "<svg viewBox='10 -310 300 300' width='520' height='520' style='background:#0c0e11'>"
    );
    let pl = |a: usize, b: usize| -> String {
        t.wps_cells[a..=b].iter().map(|p| format!("{:.2},{:.2}", p.x, -p.y)).collect::<Vec<_>>().join(" ")
    };
    let n = t.wps_cells.len() - 1;
    // road (asphalt) and walls
    let _ = write!(
        s,
        "<polyline points='{}' fill='none' stroke='#5d4037' stroke-width='{:.2}' stroke-linejoin='round'/>",
        pl(0, n),
        w_cells + 3.0
    );
    let _ = write!(
        s,
        "<polyline points='{}' fill='none' stroke='#37474f' stroke-width='{:.2}' stroke-linejoin='round'/>",
        pl(0, n),
        w_cells
    );
    for p in &t.pieces {
        let _ = write!(
            s,
            "<polyline points='{}' fill='none' stroke='{}' stroke-width='{:.2}' stroke-linejoin='round'/>",
            pl(p.first_wp, p.last_wp),
            colour(p.kind),
            (w_cells * 0.45).max(1.2)
        );
    }
    for h in holes::holes_cells(t.world_seed, &t.wps_cells, t.seed.width_m as f32) {
        let _ = write!(s, "<rect x='{:.2}' y='{:.2}' width='2' height='2' fill='#ff1744' stroke='#000' stroke-width='0.3'/>", h.x - 0.5, -(h.y + 1.5));
    }
    // start: dot + arrow along the first segment
    let (a, b) = (t.wps_cells[0], t.wps_cells[1]);
    let st = (a + b) * 0.5;
    let d = (b - a).normalize_or_zero() * 10.0;
    let _ = write!(
        s,
        "<circle cx='{:.2}' cy='{:.2}' r='3' fill='#00e676'/><line x1='{:.2}' y1='{:.2}' x2='{:.2}' y2='{:.2}' stroke='#00e676' stroke-width='1.5'/>",
        st.x, -st.y, st.x, -st.y, st.x + d.x, -(st.y + d.y)
    );
    // piece numbers
    for (i, p) in t.pieces.iter().enumerate() {
        let q = t.wps_cells[(p.first_wp + p.last_wp) / 2];
        let _ = write!(s, "<text x='{:.1}' y='{:.1}' fill='#ffffff' font-size='5'>{}</text>", q.x + 2.0, -q.y - 2.0, i + 1);
    }
    s.push_str("</svg>");
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut widths, mut laps, mut variants) = (vec![12u32], vec![30u32], (1..=12).collect::<Vec<u32>>());
    let (mut holes_km, mut out, mut html_name) = (3u32, String::new(), "galeria.html".to_string());
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--widths" => widths = parse_list(&v),
            "--laps" => laps = parse_list(&v),
            "--variants" => variants = parse_list(&v),
            "--holes" => holes_km = v.parse().expect("--holes"),
            "--out" => out = v,
            "--html-name" => html_name = v,
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    if out.is_empty() {
        eprintln!("--out DIR is required");
        std::process::exit(2);
    }
    std::fs::create_dir_all(&out).expect("create --out");
    let mut rows = Vec::new();
    for &w in &widths {
        for &lap in &laps {
            for &v in &variants {
                let Some(seed) = encode(w, lap, holes_km, v) else {
                    eprintln!("width {w} lap {lap} hm variant {v}: out of range");
                    std::process::exit(2);
                };
                let t0 = Instant::now();
                let track = universe::world::challenge_track_for_seed(seed);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                rows.push(Row { seed, width: w, lap_hm: lap, variant: v, ms, track });
            }
        }
    }
    // summary per (width, lap)
    let mut tsv = String::from(
        "seed\twidth_m\tlap_target_m\tvariant\tok\tms\tlap_m\tpieces\tcurves\tcurves_per_km\tmin_radius_m\tmean_radius_m\tmax_straight_m\tholes\tholes_per_km\tv_min_kmh\tv_mean_kmh\tsequence\n",
    );
    let mut json_rows = Vec::new();
    let mut groups: BTreeMap<(u32, u32), (u32, u32, f64, f64)> = BTreeMap::new();
    for r in &rows {
        let g = groups.entry((r.width, r.lap_hm)).or_insert((0, 0, 0.0, 0.0));
        g.1 += 1;
        g.2 += r.ms;
        g.3 = g.3.max(r.ms);
        match &r.track {
            Ok(t) => {
                g.0 += 1;
                let d = gauntlet::difficulty(t).unwrap();
                let _ = writeln!(
                    tsv,
                    "{}\t{}\t{}\t{}\tyes\t{:.0}\t{:.0}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.0}\t{}\t{:.2}\t{:.0}\t{:.0}\t{}",
                    r.seed, r.width, r.lap_hm * 100, r.variant, r.ms, d.lap_m, d.pieces, d.curves, d.curves_per_km,
                    d.min_radius_m, d.mean_radius_m, d.max_straight_m, d.holes, d.holes_per_km, d.v_min_kmh,
                    d.v_mean_kmh, d.sequence.join(",")
                );
                json_rows.push(serde_json::json!({"seed": r.seed, "variant": r.variant, "ok": true, "ms": r.ms,
                    "attempt": t.attempt, "difficulty": d, "bends": t.gauntlet.as_ref().unwrap().bends}));
            }
            Err(e) => {
                let _ = writeln!(tsv, "{}\t{}\t{}\t{}\tno\t{:.0}\t\t\t\t\t\t\t\t\t\t\t\t{e}", r.seed, r.width, r.lap_hm * 100, r.variant, r.ms);
                json_rows.push(serde_json::json!({"seed": r.seed, "variant": r.variant, "ok": false, "ms": r.ms, "error": e}));
            }
        }
    }
    println!("== generation (world gate included) ==");
    for ((w, lap), (ok, n, tot, max)) in &groups {
        println!("width {w:>2} m  lap {:>4} m  ok {ok}/{n}  mean {:.0} ms  max {:.0} ms", lap * 100, tot / *n as f64, max);
    }
    // variety per (width, lap): distinct sequences and type prevalence
    println!("== variety ==");
    for (w, lap) in groups.keys() {
        let set: Vec<&ChallengeTrack> = rows
            .iter()
            .filter(|r| r.width == *w && r.lap_hm == *lap)
            .filter_map(|r| r.track.as_ref().ok())
            .collect();
        let seqs: BTreeSet<Vec<&str>> = set.iter().map(|t| t.pieces.iter().map(|p| p.kind.label()).collect()).collect();
        let prevalence: Vec<String> = PIECE_TYPES
            .iter()
            .map(|k| format!("{}={}", k.label(), set.iter().filter(|t| t.pieces.iter().any(|p| p.kind == *k)).count()))
            .collect();
        println!("width {w:>2} m lap {:>4} m: {} tracks, {} distinct sequences; present in: {}", lap * 100, set.len(), seqs.len(), prevalence.join(" "));
    }
    std::fs::write(format!("{out}/difficulty.tsv"), &tsv).unwrap();
    std::fs::write(format!("{out}/gauntlet.json"), serde_json::to_string_pretty(&json_rows).unwrap()).unwrap();
    std::fs::write(format!("{out}/{html_name}"), html(&rows, holes_km)).unwrap();
    println!("wrote {out}/difficulty.tsv, {out}/gauntlet.json, {out}/{html_name}");
}

// check-language: off
fn html(rows: &[Row], holes_km: u32) -> String {
    let mut h = String::from(
        "<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Pistas gauntlet</title><style>\
         body{background:#111418;color:#e8eaed;font-family:sans-serif;margin:16px}\
         h1{font-size:22px}h2{font-size:17px;margin:22px 0 8px;color:#ffd54f}\
         .grid{display:flex;flex-wrap:wrap;gap:14px}\
         .card{background:#1b1f24;border:1px solid #333;border-radius:8px;padding:8px;display:flex;gap:10px}\
         .num{font-size:13px;line-height:1.45;min-width:250px}.num b{color:#fff}\
         .seq{font-size:11px;color:#b0bec5;max-width:250px;word-wrap:break-word}\
         .leg span{display:inline-block;margin:2px 10px 2px 0;font-size:13px}\
         .leg i{display:inline-block;width:22px;height:8px;margin-right:5px;vertical-align:middle}\
         .bad{color:#ff8a80}</style></head><body>",
    );
    let _ = write!(
        h,
        "<h1>Pistas gauntlet — longas, estreitas, sequência de curvas sorteada por semente</h1>\
         <p>Cada desenho é a pista inteira vista de cima (mundo de 960 m). Cor = tipo de peça; marrom = parede; \
         quadrado vermelho = buraco (bloco de 6 m, mata no contato); ponto verde + traço = largada e sentido. \
         Buracos: {holes_km} por km (largura mínima 10 m). Velocidade-limite de cada curva: v = √(μ·g·r), μ = 1,6.</p><div class='leg'>"
    );
    for k in PIECE_TYPES.iter().chain([Kind::Close].iter()) {
        let _ = write!(h, "<span><i style='background:{}'></i>{}</span>", colour(*k), nome(*k));
    }
    h.push_str("</div>");
    let mut last = None;
    for r in rows {
        if last != Some((r.width, r.lap_hm)) {
            if last.is_some() {
                h.push_str("</div>");
            }
            let n = rows.iter().filter(|x| x.width == r.width && x.lap_hm == r.lap_hm).count();
            let ok = rows.iter().filter(|x| x.width == r.width && x.lap_hm == r.lap_hm && x.track.is_ok()).count();
            let _ = write!(h, "<h2>Largura {} m · volta-alvo {:.1} km · {ok}/{n} geradas e validadas</h2><div class='grid'>", r.width, r.lap_hm as f32 / 10.0);
            last = Some((r.width, r.lap_hm));
        }
        match &r.track {
            Ok(t) => {
                let d = gauntlet::difficulty(t).unwrap();
                let seq: Vec<String> = t.pieces.iter().enumerate().map(|(i, p)| format!("{}·{}", i + 1, p.kind.label())).collect();
                let _ = write!(
                    h,
                    "<div class='card'>{}<div class='num'><b>semente {}</b> (variante {})<br>volta: <b>{:.2} km</b> · largura <b>{} m</b><br>\
                     peças: <b>{}</b> · curvas: <b>{}</b> (<b>{:.1}</b>/km)<br>raio mínimo <b>{:.1} m</b> · raio médio <b>{:.0} m</b><br>\
                     maior reta <b>{:.0} m</b><br>buracos <b>{}</b> ({:.1}/km)<br>curva mais lenta <b>{:.0} km/h</b> · média das curvas <b>{:.0} km/h</b><br>\
                     tempo de geração {:.0} ms (tentativa {})<div class='seq'>{}</div></div></div>",
                    svg(t), r.seed, r.variant, d.lap_m / 1000.0, d.width_m, d.pieces, d.curves, d.curves_per_km, d.min_radius_m,
                    d.mean_radius_m, d.max_straight_m, d.holes, d.holes_per_km, d.v_min_kmh, d.v_mean_kmh, r.ms, t.attempt, seq.join(" ")
                );
            }
            Err(e) => {
                let _ = write!(h, "<div class='card'><div class='num bad'><b>semente {}</b> recusada<br>{}</div></div>", r.seed, e);
            }
        }
    }
    h.push_str("</div></body></html>");
    h
}
// check-language: on
