//! Modular brain tool (#290): grow a trained modular genome by one born-silent layer,
//! and inspect / compare / poke modular genomes.
//!
//! ```text
//! mod_plug info  FILE
//! mod_plug plug  IN OUT --add liquid:8:32-512|static:16 [--in-sigma S] [--seed N]
//! mod_plug poke  IN OUT motor:K:J=V | mbias:K=V | rev:J=V | layer:L:in:N:J=V | layer:L:rec:N:M=V | layer:L:b:N=V
//! mod_plug diff  A B
//! mod_plug count --inputs LIST [--layers SPEC]
//! ```
//! `plug` prints the prefix hash of the old stack in both files and fails if they differ.

use universe::gpu::evolution::Genome;
use universe::gpu::genome_io::{load_genome, save_genome};
use universe::gpu::modular::{LayerSpec, ModularBrain, N_MOTOR, parse_inputs};

fn die(msg: &str) -> ! {
    eprintln!("mod_plug: {msg}");
    std::process::exit(2);
}

fn load(path: &str) -> Genome {
    load_genome(path).unwrap_or_else(|| die(&format!("cannot load genome {path}")))
}

fn modular(g: &Genome, path: &str) -> ModularBrain {
    g.modular
        .clone()
        .unwrap_or_else(|| die(&format!("{path} carries no modular brain")))
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .map(|i| args.get(i + 1).map(String::as_str).unwrap_or_else(|| die(&format!("{name} needs a value"))))
}

fn legacy_counts(g: &Genome) -> Vec<(&'static str, usize)> {
    vec![
        ("l1", g.l1.len()),
        ("l2", g.l2.len()),
        ("kan_knots", 3 * g.kan_knots[0].len()),
        ("slow", g.slow.len()),
        ("tau", g.tau.len()),
        ("sensors", g.sensors.len()),
        ("neuron_alpha", g.neuron_alpha.len()),
        ("neuron_period_l1", g.neuron_period_l1.len()),
        ("neuron_threshold_l1", g.neuron_threshold_l1.len()),
        ("neuron_activation", g.neuron_activation.len()),
        ("gates_w", g.gates_w.len()),
        ("hip", g.hip.len()),
        ("fly", g.fly.len()),
    ]
}

fn info(path: &str) {
    let g = load(path);
    let legacy = legacy_counts(&g);
    let total: usize = legacy.iter().map(|x| x.1).sum();
    println!("file: {path}");
    println!(
        "legacy genome numbers: total={total} ({})",
        legacy
            .iter()
            .map(|(n, c)| format!("{n}={c}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "legacy brain weights used on the race path (l1+l2+slow+kan): {}",
        g.l1.len() + g.l2.len() + g.slow.len() + 3 * g.kan_knots[0].len()
    );
    match g.modular.as_ref() {
        None => println!("modular: none"),
        Some(m) => {
            println!("modular: {}", m.describe());
            for (l, ly) in m.layers.iter().enumerate() {
                println!(
                    "  layer {l}: {:?} width={} in_dim={} w_in={} w_rec={} bias={} tau={}",
                    ly.kind,
                    ly.width,
                    m.in_dim(l),
                    ly.w_in.len(),
                    ly.w_rec.len(),
                    ly.bias.len(),
                    ly.tau.len()
                );
            }
            println!("  motor: {} x {} + bias {}", N_MOTOR, m.motor_in(), N_MOTOR);
            for d in 0..=m.layers.len() {
                println!("  prefix_hash({d}) = {}", m.prefix_hash(d));
            }
        }
    }
}

fn plug(args: &[String]) {
    let (inp, out) = (&args[0], &args[1]);
    let spec = LayerSpec::parse(opt(args, "--add").unwrap_or_else(|| die("plug needs --add")))
        .unwrap_or_else(|e| die(&e));
    let in_sigma: f32 = opt(args, "--in-sigma")
        .map(|v| v.parse().unwrap_or_else(|_| die("bad --in-sigma")))
        .unwrap_or(1.0);
    let seed: u64 = opt(args, "--seed")
        .map(|v| v.parse().unwrap_or_else(|_| die("bad --seed")))
        .unwrap_or(1);
    let mut g = load(inp);
    let old = modular(&g, inp);
    let new = old.plug(&spec, in_sigma, seed).unwrap_or_else(|e| die(&e));
    let n_old = old.layers.len();
    g.modular = Some(new);
    save_genome(&g, out).unwrap_or_else(|e| die(&format!("save {out}: {e}")));
    // Re-read what was written: the proof is about the file, not the memory.
    let back = load(out);
    let back_m = modular(&back, out);
    let h_old = old.prefix_hash(n_old);
    let h_new = back_m.prefix_hash(n_old);
    println!("in : {}", old.describe());
    println!("out: {}", back_m.describe());
    println!("old-stack prefix_hash({n_old}) in  = {h_old}");
    println!("old-stack prefix_hash({n_old}) out = {h_new}");
    let legacy_same = back.l1 == g.l1 && back.l2 == g.l2 && back.slow == g.slow;
    let mi = back_m.motor_in();
    let c0 = old.motor_in();
    let zero_cols = (0..N_MOTOR).all(|k| back_m.motor[k * mi + c0..(k + 1) * mi].iter().all(|&w| w == 0.0));
    println!("new motor columns all zero: {zero_cols}; legacy blocks unchanged: {legacy_same}");
    if h_old != h_new || !zero_cols || !legacy_same {
        die("PLUG PROOF FAILED");
    }
    println!("PLUG OK");
}

fn poke(args: &[String]) {
    let (inp, out, target) = (&args[0], &args[1], &args[2]);
    let mut g = load(inp);
    let mut m = modular(&g, inp);
    let (lhs, val) = target.split_once('=').unwrap_or_else(|| die("poke needs TARGET=VALUE"));
    let val: f32 = val.parse().unwrap_or_else(|_| die("bad value"));
    let p: Vec<usize> = lhs
        .split(':')
        .filter_map(|s| s.parse().ok())
        .collect();
    let kind = lhs.split(':').collect::<Vec<_>>();
    // visao: `rev:J=V` pokes the reverse motor row (J < motor_in: weight, J == motor_in:
    // bias), adding the born-silent row first when the brain has none.
    if kind.first() == Some(&"rev") {
        m = m.with_reverse_row();
    }
    let mi = m.motor_in();
    let slot: &mut f32 = match kind.as_slice() {
        ["motor", _, _] => &mut m.motor[p[0] * mi + p[1]],
        ["mbias", _] => &mut m.motor_bias[p[0]],
        ["rev", _] => &mut m.rev.as_mut().unwrap()[p[0]],
        ["layer", _, "in", _, _] => {
            let d = m.in_dim(p[0]);
            &mut m.layers[p[0]].w_in[p[1] * d + p[2]]
        }
        ["layer", _, "rec", _, _] => {
            let w = m.layers[p[0]].width;
            &mut m.layers[p[0]].w_rec[p[1] * w + p[2]]
        }
        ["layer", _, "b", _] => &mut m.layers[p[0]].bias[p[1]],
        _ => die("unknown poke target"),
    };
    println!("poke {lhs}: {} -> {val}", *slot);
    *slot = val;
    g.modular = Some(m);
    save_genome(&g, out).unwrap_or_else(|e| die(&format!("save {out}: {e}")));
}

fn diff(a: &str, b: &str) {
    let (ga, gb) = (load(a), load(b));
    let (ma, mb) = (modular(&ga, a), modular(&gb, b));
    if !ma.same_shape(&mb) {
        die("different shapes");
    }
    let cmp = |x: &[f32], y: &[f32]| -> (usize, usize, f32) {
        let n = x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        let nz = y.iter().filter(|v| **v != 0.0).count();
        let mx = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        (n, nz, mx)
    };
    let line = |name: String, x: &[f32], y: &[f32]| {
        let (n, nz, mx) = cmp(x, y);
        println!("{name:<24} changed {n:>6}/{:<6} nonzero_in_B {nz:>6} max|d| {mx:.5}", x.len());
    };
    for (l, (la, lb)) in ma.layers.iter().zip(&mb.layers).enumerate() {
        line(format!("layer{l}.w_in"), &la.w_in, &lb.w_in);
        line(format!("layer{l}.w_rec"), &la.w_rec, &lb.w_rec);
        line(format!("layer{l}.bias"), &la.bias, &lb.bias);
        line(format!("layer{l}.tau"), &la.tau, &lb.tau);
    }
    let mi = ma.motor_in();
    let mut seg = vec![("x".to_string(), 0usize, ma.k())];
    for l in 0..ma.layers.len() {
        seg.push((format!("layer{l}"), ma.in_dim(l), ma.in_dim(l + 1)));
    }
    for (name, c0, c1) in seg {
        let pick = |m: &ModularBrain| -> Vec<f32> {
            (0..N_MOTOR).flat_map(|k| m.motor[k * mi + c0..k * mi + c1].to_vec()).collect()
        };
        line(format!("motor<-{name}"), &pick(&ma), &pick(&mb));
    }
    line("motor.bias".into(), &ma.motor_bias, &mb.motor_bias);
    // #292: the legacy blocks too. The fixed KAN motor head (`kan_knots`) and the sensor
    // gains sit on the modular car's motor path, so a "frozen" modular stack only means
    // frozen behaviour if these did not move either.
    let legacy = |g: &Genome| -> Vec<(&'static str, Vec<f32>)> {
        vec![
            ("legacy.kan_knots", g.kan_knots.iter().flatten().copied().collect()),
            ("legacy.sensors", g.sensors.clone()),
            ("legacy.l1", g.l1.clone()),
            ("legacy.l2", g.l2.clone()),
            ("legacy.slow", g.slow.clone()),
            ("legacy.tau", g.tau.clone()),
            ("legacy.gates_w", g.gates_w.clone()),
            // #292 review M2: every other gene block the genome carries
            ("legacy.neuron_alpha", g.neuron_alpha.clone()),
            ("legacy.neuron_period_l1", g.neuron_period_l1.clone()),
            ("legacy.neuron_threshold", g.neuron_threshold_l1.clone()),
            ("legacy.neuron_activation", g.neuron_activation.clone()),
            ("body", g.body.0.to_vec()),
            ("hip", g.hip.clone()),
            ("lifetime", g.lifetime.0.to_vec()),
            ("fly", g.fly.clone()),
        ]
    };
    let mut outside = 0usize;
    for ((name, x), (_, y)) in legacy(&ga).into_iter().zip(legacy(&gb)) {
        if x.len() == y.len() {
            outside += cmp(&x, &y).0;
            line(name.to_string(), &x, &y);
        } else {
            outside += 1;
            println!("{name:<24} length {} -> {}", x.len(), y.len());
        }
    }
    // the modular part below the plugged block (layers < plugged_at, motor columns of
    // x and of those layers): what `--mod-mutate new` must leave alone
    let frozen_modular = {
        let p = ma.plugged_at as usize;
        let mut n = 0usize;
        for l in 0..p.min(ma.layers.len()) {
            let (la, lb) = (&ma.layers[l], &mb.layers[l]);
            n += cmp(&la.w_in, &lb.w_in).0 + cmp(&la.w_rec, &lb.w_rec).0;
            n += cmp(&la.bias, &lb.bias).0 + cmp(&la.tau, &lb.tau).0;
        }
        let c1 = ma.in_dim(p.min(ma.layers.len()));
        let pick = |m: &ModularBrain| -> Vec<f32> {
            (0..N_MOTOR).flat_map(|k| m.motor[k * mi..k * mi + c1].to_vec()).collect()
        };
        n + cmp(&pick(&ma), &pick(&mb)).0 + cmp(&ma.motor_bias, &mb.motor_bias).0
    };
    println!(
        "WHOLE-GENOME FREEZE (everything except layers >= plugged_at {} and their motor \
         columns): {} changed number(s) -> {}",
        ma.plugged_at,
        outside + frozen_modular,
        if outside + frozen_modular == 0 { "FROZEN" } else { "NOT FROZEN" }
    );
    for d in 0..=ma.layers.len() {
        println!(
            "prefix_hash({d}) {}",
            if ma.prefix_hash(d) == mb.prefix_hash(d) { "same" } else { "DIFFERENT" }
        );
    }
}

fn count(args: &[String]) {
    let inputs = parse_inputs(opt(args, "--inputs").unwrap_or_else(|| die("count needs --inputs")))
        .unwrap_or_else(|e| die(&e));
    let specs = LayerSpec::parse_list(opt(args, "--layers").unwrap_or("")).unwrap_or_else(|e| die(&e));
    let m = ModularBrain::random(&inputs, &specs, 1).unwrap_or_else(|e| die(&e));
    println!("{}", m.describe());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("plug") if args.len() >= 3 => plug(&args[1..]),
        Some("poke") if args.len() == 4 => poke(&args[1..]),
        Some("diff") if args.len() == 3 => diff(&args[1], &args[2]),
        Some("count") => count(&args[1..]),
        _ => {
            eprintln!(
                "usage:\n  mod_plug info FILE\n  mod_plug plug IN OUT --add SPEC [--in-sigma S] [--seed N]\n  \
                 mod_plug poke IN OUT TARGET=VALUE\n  mod_plug diff A B\n  mod_plug count --inputs LIST [--layers SPEC]"
            );
            std::process::exit(2);
        }
    }
}
