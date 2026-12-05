//! Static, self-contained HTML panel of a stage run (M9): no external script, font or
//! image; dark background, light high-contrast text; Portuguese, little text.
use super::exam::{Canaries, Line, SeedSpread, SeedTable, Verdict};

pub const PALETTE: [&str; 8] = ["#4cc9f0", "#ff4f9a", "#ffd166", "#06d6a0", "#ff9f43", "#c3a6ff", "#ff6b6b", "#9be15d"];

pub fn color(i: usize) -> &'static str {
    PALETTE[i % PALETTE.len()]
}

/// Per-generation series of one group.
#[derive(Clone, Debug, Default)]
pub struct Curve {
    pub champion_u: Vec<f64>,
    pub median_u: Vec<f64>,
    pub health_rate: Vec<f64>,
    pub metabolic_w: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Path {
    pub group: usize,
    pub label: String,
    pub scenario: usize,
    pub points: Vec<[f32; 2]>,
    /// Per point: the car was in reverse gear (review MEDIUM-6).
    pub reverse: Vec<bool>,
}

pub struct Map {
    pub size: usize,
    pub cell_m: f32,
    pub road_runs: Vec<[usize; 3]>,
    pub stations: Vec<[f32; 2]>,
    pub home: [f32; 2],
}

pub struct Panel<'a> {
    pub title: String,
    pub question: String,
    pub groups: Vec<String>,
    pub curves: Vec<Curve>,
    pub tables: Vec<&'a SeedTable>,
    pub canaries: Option<&'a Canaries>,
    pub map: Option<&'a Map>,
    pub paths: Vec<Path>,
    /// Review MEDIUM-4: champion paths at the declared stage generations.
    pub generation_paths: Vec<(usize, Vec<Path>)>,
    pub spreads: Vec<SeedSpread>,
    pub verdict: Option<&'a Verdict>,
    pub facts: Vec<(String, String)>,
}

pub fn num(x: f64, decimals: usize) -> String {
    if !x.is_finite() {
        return "—".into();
    }
    format!("{x:.decimals$}").replace('.', ",")
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Line chart, one series per group. NaN points are gaps.
fn chart(title: &str, unit: &str, series: &[(String, &str, Vec<f64>)]) -> String {
    let (w, h, l, r, t, b) = (560.0, 230.0, 58.0, 12.0, 26.0, 30.0);
    let n = series.iter().map(|s| s.2.len()).max().unwrap_or(0);
    let vals = series.iter().flat_map(|s| s.2.iter().copied()).filter(|v| v.is_finite());
    let (mut lo, mut hi) = vals.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
    if !lo.is_finite() {
        (lo, hi) = (0.0, 1.0);
    }
    if lo > 0.0 && lo < 0.5 * hi {
        lo = 0.0;
    }
    if hi - lo < 1e-9 {
        hi = lo + 1.0;
    }
    let x = |i: usize| l + (w - l - r) * if n > 1 { i as f64 / (n - 1) as f64 } else { 0.5 };
    let y = |v: f64| t + (h - t - b) * (1.0 - (v - lo) / (hi - lo));
    let mut s = format!(r#"<svg viewBox="0 0 {w} {h}" class="chart"><text x="{l}" y="16" class="ct">{}</text>"#, esc(title));
    for k in 0..=4 {
        let v = lo + (hi - lo) * k as f64 / 4.0;
        s += &format!(r#"<line x1="{l}" x2="{}" y1="{y}" y2="{y}" class="grid"/><text x="{}" y="{}" class="ax" text-anchor="end">{}</text>"#,
            w - r, l - 4.0, y(v) + 4.0, num(v, if hi - lo < 10.0 { 1 } else { 0 }), y = y(v));
    }
    s += &format!(r#"<text x="{}" y="{}" class="ax" text-anchor="end">{}</text>"#, w - r, h - 6.0, esc(unit));
    let step = (n / 6).max(1);
    for i in (0..n).step_by(step) {
        s += &format!(r#"<text x="{}" y="{}" class="ax" text-anchor="middle">{i}</text>"#, x(i), h - b + 14.0);
    }
    for (name, col, v) in series {
        let mut d = String::new();
        let mut pen = false;
        for (i, p) in v.iter().enumerate() {
            if p.is_finite() {
                d += &format!("{}{:.1},{:.1} ", if pen { "L" } else { "M" }, x(i), y(*p));
                pen = true;
            } else {
                pen = false;
            }
        }
        s += &format!(r#"<path d="{d}" stroke="{col}" class="ln"><title>{}</title></path>"#, esc(name));
        if v.len() == 1 && v[0].is_finite() {
            s += &format!(r#"<circle cx="{}" cy="{}" r="3" fill="{col}"/>"#, x(0), y(v[0]));
        }
    }
    s + "</svg>"
}

fn legend(groups: &[String]) -> String {
    let items: String = groups
        .iter()
        .enumerate()
        .map(|(i, g)| format!(r#"<span class="lg"><i style="background:{}"></i>{}</span>"#, color(i), esc(g)))
        .collect();
    format!(r#"<div class="legend">{items}</div>"#)
}

/// Owner-facing name of a reference line.
fn ref_label(name: &str) -> String {
    match name {
        "R0" => "R0 parado".into(),
        "R1" => "R1 (fundadores aleatórios, conjunto: régua do portão)".into(),
        "R2" => "R2 campeão anterior (s77)".into(),
        "R-reto" => "R-reto (sem cérebro: acelerador 1, volante reto; o portão exige campeão com U maior e saúde melhor)".into(),
        other => other.into(),
    }
}

fn table_html(t: &SeedTable, groups: &[String], with_refs: bool) -> String {
    let mut s = String::from(
        "<table><tr><th>grupo</th><th>U mediana (m)</th><th>pior 10%</th><th>campeão 1</th>\
         <th>− R0</th><th>− R1</th><th>− R2</th><th>− R-reto</th><th>saúde %/h</th><th>metabolismo W</th>\
         <th>batidas (ticks)</th><th>ré</th><th>U de ré (m)</th><th>m de ré</th><th>giro</th>\
         <th>U por corpo: cheio · comb 0,3 · cansaço 0,7 · tudo</th></tr>",
    );
    let row = |l: &Line, c: &str, name: &str| {
        format!(
            r#"<tr><td><i class="sw" style="background:{c}"></i>{}</td><td class="big">{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>"#,
            esc(name), num(l.median_u, 0), num(l.worst10_u, 0), num(l.champion1_median_u, 0),
            num(l.diff_r0, 0), num(l.diff_r1, 0), num(l.diff_r2, 0), num(l.diff_straight, 0),
            num(l.health_rate_pct_per_h, 1), num(l.metabolic_rate_w, 0), num(l.impact_ticks, 0),
            num(l.reverse_fraction, 2), num(l.u_reverse_m, 0), num(l.reverse_odometer_m, 0), num(l.gyration, 2),
            l.u_by_body.iter().map(|u| num(*u, 0)).collect::<Vec<_>>().join(" · ")
        )
    };
    for l in &t.groups {
        let i = groups.iter().position(|g| *g == l.name).unwrap_or(0);
        s += &row(l, color(i), &l.name);
    }
    if with_refs {
        for l in t.references.iter().filter(|l| !l.name.starts_with("R1-of-")) {
            s += &row(l, "#9aa4b2", &ref_label(&l.name)).replace("<tr>", r#"<tr class="ref">"#);
        }
    }
    s + "</table>"
}

fn city(map: &Map, paths: &[Path], class: &str) -> String {
    let extent = map.size as f32 * map.cell_m;
    let c = map.cell_m;
    let mut s = format!(r##"<svg viewBox="0 0 {extent} {extent}" class="{class}"><rect width="{extent}" height="{extent}" fill="#151a22"/>"##);
    for [row, a, b] in &map.road_runs {
        s += &format!(r##"<rect x="{}" y="{}" width="{}" height="{c}" fill="#3a4250"/>"##,
            (*a as f32 - 0.5) * c, (*row as f32 - 0.5) * c, (*b - *a + 1) as f32 * c);
    }
    for p in paths {
        let pts: String = p.points.iter().map(|q| format!("{:.1},{:.1} ", q[0], q[1])).collect();
        s += &format!(r#"<polyline points="{pts}" stroke="{}" class="path"><title>{} · cenário {}</title></polyline>"#,
            color(p.group), esc(&p.label), p.scenario);
        // Reverse gear: white dots on the path ("dava ré").
        for (q, r) in p.points.iter().zip(&p.reverse) {
            if *r {
                s += &format!(r##"<circle cx="{:.1}" cy="{:.1}" r="4" fill="#ffffff"/>"##, q[0], q[1]);
            }
        }
        if let Some(q) = p.points.first() {
            s += &format!(r#"<circle cx="{:.1}" cy="{:.1}" r="7" fill="none" stroke="{}" stroke-width="3"/>"#, q[0], q[1], color(p.group));
        }
    }
    for (i, st) in map.stations.iter().enumerate() {
        s += &format!(r##"<rect x="{}" y="{}" width="22" height="22" fill="#ffd400" stroke="#000"/><text x="{}" y="{}" class="mk">P{i}</text>"##,
            st[0] - 11.0, st[1] - 11.0, st[0] + 14.0, st[1] + 6.0);
    }
    s += &format!(r##"<circle cx="{}" cy="{}" r="13" fill="#2ec4ff" stroke="#fff" stroke-width="3"/><text x="{}" y="{}" class="mk">casa</text>"##,
        map.home[0], map.home[1], map.home[0] - 60.0, map.home[1] + 6.0);
    s + "</svg>"
}

pub fn render(p: &Panel) -> String {
    let g = &p.groups;
    let series = |f: &dyn Fn(&Curve) -> Vec<f64>| -> Vec<(String, &'static str, Vec<f64>)> {
        p.curves.iter().enumerate().map(|(i, c)| (g[i].clone(), color(i), f(c))).collect()
    };
    let mut body = format!("<h1>{}</h1><p class=\"q\">{}</p>", esc(&p.title), esc(&p.question));
    if let Some(c) = p.canaries {
        let ok = !c.stop;
        body += &format!(
            r#"<div class="{}">{} · R0 = {} m ({}% do melhor grupo, limite 5%) · grupos idênticos: {}</div>"#,
            if ok { "ok" } else { "stop" },
            if ok { "CANÁRIOS OK" } else { "PARE: CANÁRIO DISPAROU" },
            num(c.r0_mean_u, 1),
            num(100.0 * c.r0_mean_u / c.best_group_mean_u, 1),
            if c.identical_groups.is_empty() { "nenhum".to_string() } else {
                c.identical_groups.iter().map(|(a, b)| format!("{a} = {b}")).collect::<Vec<_>>().join(", ")
            }
        );
    }
    body += &legend(g);
    body += r#"<h2>Aprendizado por geração</h2><div class="row">"#;
    body += &chart("U do campeão de cada grupo", "m úteis · geração", &series(&|c| c.champion_u.clone()));
    body += &chart("U mediano do grupo", "m úteis · geração", &series(&|c| c.median_u.clone()));
    body += "</div><h2>Taxa de saúde e taxa metabólica (mediana do grupo)</h2><div class=\"row\">";
    body += &chart("taxa de saúde", "% por hora · geração", &series(&|c| c.health_rate.clone()));
    body += &chart("taxa metabólica", "W · geração", &series(&|c| c.metabolic_w.clone()));
    body += "</div>";
    for (k, t) in p.tables.iter().enumerate() {
        let title = if k == 0 { "Prova: cenários nunca vistos" } else { "Cenários de treino (à parte)" };
        body += &format!("<h2>{title} <small>({} cenários · valor do grupo = média dos campeões)</small></h2>", t.scenarios.len());
        body += &table_html(t, g, true);
    }
    if !p.spreads.is_empty() {
        body += "<h2>Entre sementes (prova nunca vista)</h2><table><tr><th>grupo</th><th>mediana por semente</th><th>média</th><th>desvio</th><th>portão E1a</th></tr>";
        for (i, s) in p.spreads.iter().enumerate() {
            body += &format!(r#"<tr><td><i class="sw" style="background:{}"></i>{}</td><td>{}</td><td class="big">{}</td><td>{}</td><td>{}</td></tr>"#,
                color(i), esc(&s.name),
                s.median_u_per_seed.iter().map(|v| num(*v, 0)).collect::<Vec<_>>().join(" · "),
                num(s.mean_of_medians, 0), num(s.sd_between_seeds, 1),
                s.gate_per_seed.iter().map(|b| if *b { "✔" } else { "✘" }).collect::<String>());
        }
        body += "</table>";
    }
    if let Some(v) = p.verdict {
        let why = if v.winner_candidate {
            "candidato a vencedor (falta re-rodada em 2 sementes novas)"
        } else if !v.winner_gate_all_seeds {
            "sem vencedor: o 1º não passa o portão E1a em todas as sementes"
        } else if !v.health_not_worse {
            "sem vencedor: a saúde do 1º é pior que a do 2º além do ruído"
        } else {
            "sem vencedor: platô ou ruído"
        };
        body += &format!(r#"<div class="{}">1º {} · 2º {} · diferença pareada por semente: {} m · efeito {} m vs limite {} m · portão do 1º: {} · saúde 1º − 2º por semente: {} %/h (ruído {}) → {why}</div>"#,
            if v.winner_candidate { "ok" } else { "warn" }, esc(&v.winner), esc(&v.second),
            v.paired_diff_per_seed.iter().map(|d| num(*d, 0)).collect::<Vec<_>>().join(" · "),
            num(v.effect, 0), num(v.threshold, 0),
            if v.winner_gate_all_seeds { "✔" } else { "✘" },
            v.health_diff_per_seed.iter().map(|d| num(*d, 0)).collect::<Vec<_>>().join(" · "),
            num(v.health_noise, 0));
    }
    if let Some(m) = p.map {
        body += "<h2>Cidade vista de cima: caminhos dos campeões (P = posto, azul = casa, ○ = largada, ponto branco = de ré)</h2>";
        body += &city(m, &p.paths, "city");
        if !p.generation_paths.is_empty() {
            body += "<h2>Evolução: o campeão de cada grupo nas gerações escolhidas, nos mesmos cenários</h2><div class=\"row\">";
            for (generation, paths) in &p.generation_paths {
                body += &format!("<div><h3>geração {generation}</h3>{}</div>", city(m, paths, "city small"));
            }
            body += "</div>";
        }
    }
    if !p.facts.is_empty() {
        body += "<h2>Registro</h2><table class=\"facts\">";
        for (k, v) in &p.facts {
            body += &format!("<tr><th>{}</th><td>{}</td></tr>", esc(k), esc(v));
        }
        body += "</table>";
    }
    format!(
        "<!DOCTYPE html><html lang=\"pt-BR\"><head><meta charset=\"utf-8\"><title>{}</title><style>{CSS}</style></head><body>{body}</body></html>\n",
        esc(&p.title)
    )
}

const CSS: &str = "body{background:#0b0f14;color:#f0f3f6;font:15px/1.45 system-ui,sans-serif;margin:24px;max-width:1500px}\
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:26px 0 8px;color:#fff}small{color:#c9d1d9;font-weight:400}\
.q{color:#dfe6ee;margin:0 0 12px}.row{display:flex;flex-wrap:wrap;gap:16px}\
.chart{width:560px;height:230px;background:#121821;border:1px solid #2b3440}.ct{fill:#fff;font-size:14px;font-weight:600}\
.ax{fill:#c9d1d9;font-size:11px}.grid{stroke:#2b3440;stroke-width:1}.ln{fill:none;stroke-width:2.4}\
table{border-collapse:collapse;margin:6px 0}th,td{border:1px solid #2b3440;padding:4px 9px;text-align:right}\
th{background:#1a2230;color:#fff}td:first-child,th:first-child{text-align:left}.big{font-weight:700;color:#fff}\
tr.ref td{color:#b8c2cc;font-style:italic}.sw{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:-1px}\
.legend{margin:8px 0}.lg{margin-right:16px;white-space:nowrap}.lg i{display:inline-block;width:22px;height:4px;margin-right:6px;vertical-align:4px}\
.ok,.stop,.warn{padding:8px 12px;margin:8px 0;font-weight:700;border-radius:4px}.ok{background:#0f3d24;color:#b9f6ca}\
.stop{background:#5c1010;color:#ffd6d6}.warn{background:#4a3b00;color:#ffe9a8}\
.city{width:760px;height:760px;border:1px solid #2b3440}.small{width:480px;height:480px}h3{font-size:15px;margin:10px 0 4px}.path{fill:none;stroke-width:4;stroke-opacity:.9}\
.mk{fill:#fff;font-size:26px;font-weight:700}.facts th{text-align:left}.facts td{text-align:left;font-family:monospace;font-size:12px}";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_is_self_contained_and_draws_every_part() {
        let map = Map { size: 4, cell_m: 3.0, road_runs: vec![[1, 0, 3]], stations: vec![[3.0, 3.0]], home: [9.0, 3.0] };
        let p = Panel {
            title: "E1 · semente 1".into(),
            question: "qual τ?".into(),
            groups: vec!["A".into(), "B".into()],
            curves: vec![
                Curve { champion_u: vec![1.0, 2.0], median_u: vec![0.5, 1.0], health_rate: vec![-1.0, -2.0], metabolic_w: vec![100.0, 90.0] },
                Curve { champion_u: vec![1.5, f64::NAN], ..Default::default() },
            ],
            tables: vec![],
            canaries: None,
            map: Some(&map),
            paths: vec![Path { group: 1, label: "C1-B".into(), scenario: 16, points: vec![[0.0, 3.0], [6.0, 3.0]], reverse: vec![false, true] }],
            generation_paths: vec![(30, vec![Path { group: 0, label: "g0030-A".into(), scenario: 16, points: vec![[3.0, 3.0]], reverse: vec![false] }])],
            spreads: vec![],
            verdict: None,
            facts: vec![("binário".into(), "sha".into())],
        };
        let html = render(&p);
        for forbidden in ["<script", "src=", "href=", "@import", "url(", "http"] {
            assert!(!html.contains(forbidden), "external reference `{forbidden}`");
        }
        assert!(html.contains("background:#0b0f14") && html.contains("color:#f0f3f6"));
        assert!(html.contains("taxa de saúde") && html.contains("taxa metabólica"));
        assert!(html.contains(r#"<polyline points="0.0,3.0 6.0,3.0 ""#) && html.contains(color(1)));
        assert!(html.contains(">P0<") && html.contains(">casa<"));
        assert!(html.contains(r##"<circle cx="6.0" cy="3.0" r="4" fill="#ffffff"/>"##), "reverse point marked");
        assert!(html.contains("geração 30") && html.contains("g0030-A"), "generation replay drawn");
        assert_eq!(num(1234.5, 1), "1234,5");
        assert_eq!(num(f64::NAN, 0), "—");
    }
}
