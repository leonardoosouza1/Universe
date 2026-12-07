//! The initial population: random genomes or the champion of `--resume`, bench seeding,
//! body / fly / modular-brain blocks, the τ bank and the region masks; then the checkpoint
//! identity (frozen arguments + executable sha256), bench resume and `EvoParams`. Moved
//! verbatim from `run()` (modsplit step 4).

#[allow(unused_imports)]
use crate::cli::Cli;
#[allow(unused_imports)]
use crate::setup::*;
#[allow(unused_imports)]
use crate::*;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::time::Instant;

/// What `initial_genomes` hands to the rest of the run.
pub(crate) struct Population {
    pub(crate) elite_carregado_do_checkpoint: bool,
    pub(crate) genomes: Vec<Genome>,
}

/// Initial genomes (random, `--resume` champion mix, or bench), school replicas, body
/// reset, and a usable fly selection for every being.
pub(crate) fn initial_genomes(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan) -> Population {
    let Cli { evolving_body, mascara_regioes, n_seres, ref out_dir, pop_seed, retomar, retomar_mix, school_eval_starts, .. } = *cli;
    let BenchPlan { ref mut bench, .. } = *su_bench;
    let SchoolPlan { genome_count, .. } = *su_school;
    // ── Genomas iniciais ───────────────────────────────────────────────────────
    // P1.8, achado "--retomar + --tau-hetero descarta o τ evoluído do campeão":
    // `true` só quando `genomes[0]` é o clone EXATO de um `.bin` carregado do disco
    // (linha "elite exato" abaixo) — usado mais abaixo pra NÃO sobrescrever o τ
    // desse slot específico com `randomize_tau` (τ muta incondicionalmente em
    // `evolve()`, então o τ de um campeão de várias gerações já passou por
    // seleção real; os demais slots, mesmo vindos do campeão, são filhos
    // ATENUADOS — não "exatos" — então ganhar τ heterogêneo neles é consistente
    // com o resto do design de `--retomar-mix`).
    let mut elite_carregado_do_checkpoint = false;
    let mut genomes: Vec<Genome> = if retomar {
        let latest = latest_checkpoint(&out_dir);
        if let Some((gen_id, path)) = latest {
            println!("Retomando a partir de gen {:4}: {}", gen_id, path);
            if let Some(best) = load_genome(&path) {
                elite_carregado_do_checkpoint = true;
                // Semente a população a partir do melhor genoma + variações.
                let mut pop = Vec::with_capacity(n_seres);
                pop.push(best.clone()); // elite exato
                // ── COMO OS FILHOS DO CAMPEÃO NASCEM ────────────────────────────
                //
                // Leonardo: *"faça uma mutação superleve nos outros carros, nada de 70/30,
                // mais algo de 85/15 para preservar mais o campeão — só que sem pesos
                // aleatórios, pode ser pesos zerados."*
                //
                // Duas mudanças, e a segunda importa mais que a primeira:
                //
                // 1. A proporção passa a ser parâmetro (`--retomar-mix`, padrão 0,85). O
                //    70/30 anterior custava caro: o campeão recarregado rendia ~1.076 m
                //    contra 4.223 m do original, o que inviabilizava reavaliar o campeão
                //    puro e contaminou a curva de ablação desta sessão.
                //
                // 2. O que entra na mistura deixa de ser ruído e passa a ser ZERO. A
                //    diferença é de natureza, não de grau: misturar com um genoma aleatório
                //    empurra cada peso na direção de um valor SORTEADO — é adicionar um
                //    cérebro estranho ao do pai. Misturar com zero apenas ATENUA o peso
                //    (`w · 0,85`), preservando a direção do vetor e reduzindo o ganho.
                //    O filho fica sendo o mesmo cérebro, mais tímido — nada é inventado.
                //    Cosseno com o pai permanece 1,0 por construção; só a norma cai.
                //
                // A diversidade da população passa a vir da mutação gaussiana normal ao
                // longo das gerações, não de um chute inicial que destrói o que foi ganho.
                let mix = retomar_mix.clamp(0.0, 1.0);
                println!(
                    "  filhos do campeão: {:.0}% do pai + {:.0}% zero (atenuação, sem ruído)",
                    mix * 100.0,
                    (1.0 - mix) * 100.0
                );
                while pop.len() < n_seres {
                    let mut filho = best.clone();
                    for w in filho.l1.iter_mut() {
                        *w *= mix;
                    }
                    for w in filho.l2.iter_mut() {
                        *w *= mix;
                    }
                    pop.push(filho);
                }
                pop
            } else {
                eprintln!(
                    "[ERROR] --resume: invalid checkpoint {path}; refusing to substitute a random population."
                );
                crate::batch::exit(1);
            }
        } else {
            // Hard error, not a fallback. Silently swapping the requested champion for a
            // random population is what made a day of measurements meaningless on
            // 2026-08-25: the run reports normally, the numbers look plausible, and
            // nothing in the output says the brain under test is not the one asked for.
            eprintln!(
                "[ERRO] --resume: no evolve_best_gen*.bin found in {out_dir}\n\
                 [ERRO] Refusing to fall back to a random population — that would report\n\
                 [ERRO] plausible numbers for a brain you did not ask for.\n\
                 [ERRO] Copy the checkpoint into the directory, or drop --resume."
            );
            crate::batch::exit(1);
        }
    } else {
        // População aleatória do zero.
        // Seed = índice do ser (determinístico e diverso).
        (0..n_seres)
            .map(|i| Genome::random(population_seed_for(pop_seed, i)))
            .collect()
    };

    if let Some(b) = bench.as_mut() {
        // Stage: random founders, τ seeded per group, K replicas. Population/exam: the
        // loaded genomes exactly as `load_genome` returns them (same parser as --resume).
        genomes = b.founders(&genomes, pop_seed, &out_dir, mascara_regioes);
        assert_eq!(genomes.len(), n_seres, "bench population size");
    }
    if school_eval_starts > 1 {
        let founders = genomes[..genome_count].to_vec();
        genomes = school_batch::expand_replicas(&founders, school_eval_starts);
    }

    if !evolving_body && genomes.iter().any(|g| g.body != Default::default()) {
        println!(
            "  [body] inherited body genes are preserved but inactive; use --evolving-body to express them"
        );
    }

    // ── FLY MAP: give every being a usable selection ──────────────────────────
    //
    // A genome that came off disk carries no `fly` block at all (a checkpoint written
    // before this feature) or one sized for another map. Either way it packs as INERT —
    // every channel unbound, so the map would command exactly zero for the whole battery
    // and the log would show a dead population with no stated reason. Reseeding at birth
    // values is the honest fix, and it is announced: the rest of that genome is the
    // champion's, only the selection is new.
    if let Some(l) = universe::fly_map::layout() {
        let mut reseeded = 0usize;
        for i in 0..genomes.len() {
            if genomes[i].fly.len() != l.block_len() {
                genomes[i].fly = universe::fly_map::birth_block(population_seed_for(pop_seed, i));
                reseeded += 1;
            }
        }
        if reseeded > 0 {
            println!(
                "  [fly-map] {reseeded}/{} genomes carried no fly block for this map \
                 (checkpoint from before it, or another map) — reseeded at birth values",
                genomes.len()
            );
        }
    }

    Population { elite_carregado_do_checkpoint, genomes }
}

/// Modular brain (#290) blocks and their GPU upload, intent dump, the τ bank (`--tau-hetero`),
/// seeded τ for the bench, and the region masks.
pub(crate) fn brain_blocks(cli: &mut Cli, su_bench: &mut BenchPlan, su_ctx: &mut GpuSetup, su_pop: &mut Population) {
    let Cli { ecology_on, evolve_learning, evolving_body, lifetime_flags, mascara_regioes, ref mod_inputs, mod_intent_dump, ref mod_layers, mod_only_new, mod_p, mod_sigma, n_seres, organism_taxi, ref out_dir, pop_seed, research_mutation, retomar, retomar_mix, tau_hetero, tau_semeado, .. } = *cli;
    let BenchPlan { ref bench, .. } = *su_bench;
    let GpuSetup { ref mut ctx, .. } = *su_ctx;
    let Population { elite_carregado_do_checkpoint, ref mut genomes, .. } = *su_pop;
    // ── Modular brain (#290) ───────────────────────────────────────────────────
    // `--mod-inputs`/`--mod-layers` give every genome a fresh modular brain; a genome
    // loaded with one (`--resume` of a v6 file) keeps its own. Either way, when the
    // population carries it, it replaces the fast and slow brains on the race path.
    universe::gpu::modular::set_mutation(mod_p, mod_sigma, mod_only_new);
    if mod_inputs.is_some() || mod_layers.is_some() {
        let inputs = universe::gpu::modular::parse_inputs(
            mod_inputs.as_deref().unwrap_or("walls,speed"),
        )
        .unwrap_or_else(|e| {
            eprintln!("--mod-inputs: {e}");
            crate::batch::exit(2);
        });
        let specs = universe::gpu::modular::LayerSpec::parse_list(
            mod_layers.as_deref().unwrap_or(""),
        )
        .unwrap_or_else(|e| {
            eprintln!("--mod-layers: {e}");
            crate::batch::exit(2);
        });
        for (i, g) in genomes.iter_mut().enumerate() {
            if g.modular.is_some() {
                eprintln!(
                    "[ERROR] genome {i} already carries a modular brain; drop --mod-inputs/--mod-layers \
                     (grow it with mod_plug instead)"
                );
                crate::batch::exit(2);
            }
            let seed = population_seed_for(pop_seed, i);
            g.modular = Some(
                universe::gpu::modular::ModularBrain::random(&inputs, &specs, seed)
                    .unwrap_or_else(|e| {
                        eprintln!("modular brain: {e}");
                        crate::batch::exit(2);
                    }),
            );
        }
    }
    if genomes.iter().any(|g| g.modular.is_some()) {
        let template = genomes[0].modular.clone().unwrap_or_else(|| {
            eprintln!("[ERROR] modular brain present in some genomes but not in genome 0");
            crate::batch::exit(2);
        });
        if genomes
            .iter()
            .any(|g| !g.modular.as_ref().is_some_and(|m| m.same_shape(&template)))
        {
            eprintln!("[ERROR] every genome must carry a modular brain of the same shape");
            crate::batch::exit(2);
        }
        let conflict = if organism_taxi || ecology_on {
            Some("organism/ecology paths")
        } else if bench.is_some() {
            Some("--bench-*")
        } else if research_mutation.scope() != universe::gpu::evolution::MutationScope::Legacy {
            Some("--mutation-profile other than legacy")
        } else if ctx.brain_control_direct || universe::fly_map::layout().is_some() {
            Some("fly map brains")
        } else {
            None
        };
        if let Some(c) = conflict {
            eprintln!("[ERROR] the modular brain runs only on the race path; it conflicts with {c}");
            crate::batch::exit(2);
        }
        // #292 review M2/M3: `--mod-mutate new` promises that only the plugged block
        // changes. Refuse every opt-in mechanism that would move something else the car
        // uses, and refuse it when there is no plugged block (it used to mean "all").
        if mod_only_new {
            let leaks: Vec<&str> = [
                (evolving_body, "--evolving-body (body genes mutate and change the physics)"),
                (
                    universe::gpu::evolution::SENSORS_EVOLVE_ON.load(Ordering::Relaxed),
                    "--evolving-sensors (curvature horizons change the frozen stack's inputs)",
                ),
                (
                    hippocampus_on()
                        || universe::gpu::evolution::HIPPOCAMPUS_MUTATE_ON.load(Ordering::Relaxed),
                    "--hippocampus-sector (hip genes and hip_bias add to the modular command)",
                ),
                (
                    evolve_learning || lifetime_flags & 6 != 0,
                    "--evolve-learning / --development / --evolving-topology (lifetime genes mutate)",
                ),
                (
                    retomar && retomar_mix < 1.0,
                    "--resume-mix below 1 (scales the resumed children's l1/l2)",
                ),
            ]
            .iter()
            .filter(|(on, _)| *on)
            .map(|(_, what)| *what)
            .collect();
            if !leaks.is_empty() {
                eprintln!(
                    "[ERROR] --mod-mutate new freezes the whole genome except the plugged block; \
                     it cannot run with {}",
                    leaks.join(", ")
                );
                crate::batch::exit(1);
            }
            if (template.plugged_at as usize) >= template.layers.len() {
                eprintln!(
                    "[ERROR] --mod-mutate new: the genome has no plugged block (plugged_at {} of \
                     {} layers): nothing would be new. Plug one with mod_plug, or use \
                     --mod-mutate all",
                    template.plugged_at,
                    template.layers.len()
                );
                crate::batch::exit(1);
            }
            universe::gpu::evolution::FREEZE_LEGACY_BLOCKS.store(true, Ordering::Relaxed);
            println!(
                "  [modular] --mod-mutate new: legacy blocks (l1, l2, gates_w, slow, tau, \
                 P1.7 neuron banks) frozen; only layers >= {} and their motor columns mutate",
                template.plugged_at
            );
        }
        println!(
            "  [modular] {} | mutate p={mod_p} sigma={mod_sigma} scope={}",
            template.describe(),
            if mod_only_new { "new" } else { "all" }
        );
        ctx.modular = Some(universe::gpu::modular::ModularGpu::new(
            ctx.device.clone(),
            ctx.queue.clone(),
            n_seres.max(genomes.len()),
            &template,
        ));
    }
    if mod_only_new && ctx.modular.is_none() {
        eprintln!(
            "[ERROR] --mod-mutate new needs a population with a modular brain and a plugged \
             block (--resume of a mod_plug seed)"
        );
        crate::batch::exit(1);
    }
    if mod_intent_dump {
        std::fs::create_dir_all(&out_dir).expect("create output directory");
        let path = format!("{out_dir}/mod_intents.bin");
        ctx.mod_intent_dump = Some(std::io::BufWriter::new(
            std::fs::File::create(&path).expect("create mod_intents.bin"),
        ));
    }

    // Banco de τ heterogêneo: aplicado DEPOIS de montar a população, em qualquer um dos
    // caminhos acima (aleatória, de checkpoint, mista). Um sorteio por ser — τ é parte do
    // genoma desde o nascimento e daí em diante só muda por mutação e seleção.
    //
    // A semente é derivada da mesma função dos pesos, mas com um deslocamento, senão o
    // banco de τ do ser i seria função da mesma sequência que gerou seus pesos.
    if tau_hetero {
        // Pula o índice 0 quando ele é o "elite exato" vindo de checkpoint —
        // sobrescrever o τ dele quebraria a garantia de clone exato e descartaria
        // τ que já passou por seleção real em gerações anteriores (ver doc de
        // `elite_carregado_do_checkpoint` acima).
        let start = if elite_carregado_do_checkpoint { 1 } else { 0 };
        if elite_carregado_do_checkpoint {
            println!(
                "  [tau-hetero] preservando τ evoluído do elite exato (slot 0) — \
                      banco novo só nos demais {} slots",
                n_seres.saturating_sub(1)
            );
        }
        for (i, g) in genomes.iter_mut().enumerate().skip(start) {
            g.randomize_tau(population_seed_for(pop_seed, i).wrapping_add(0x7A11_0000));
        }
    }

    // Parâmetros evolutivos: configuráveis via CLI, default conservador.
    if tau_semeado && bench.is_some() {
        // The bench owns τ: the stage seeds it per group, loaded genomes keep their own.
        println!("  [tau-seeded] skipped: carro-vivo bench owns the τ bank (stage groups / loaded genomes)");
    } else if tau_semeado && !elite_carregado_do_checkpoint {
        // `tau` follows sensory channels, not the four L1 neuron regions. Seed response
        // bandwidth by signal physics: fast control/proximity, intermediate vision and
        // slow homeostasis. Evolution keeps refining every value from this birth prior.
        for (gi, g) in genomes.iter_mut().enumerate() {
            g.seed_sensory_taus(pop_seed, gi);
        }
        println!(
            "  [tau-seeded] sensory bandwidth prior: control/proximity 0.05-0.40s · vision 0.05-0.80s · homeostasis 0.50-4.00s"
        );
    } else if tau_semeado {
        // A resumed population already inherited a selected time-scale bank. Re-seeding
        // every slot here used to replace that learned organ with eight unrelated banks
        // before generation zero, so an apparent controller comparison was actually a
        // tau randomisation experiment. `--tau-seeded` is a birth prior, not a reset.
        println!("  [tau-seeded] preserving the selected tau bank of the resumed population");
    }
    if mascara_regioes {
        for g in genomes.iter_mut() {
            universe::gpu::evolution::aplicar_mascara_regioes(g);
        }
        println!(
            "  [mascara] regiões DIRIGIDAS ativas (4 blocos de 24: visão/parede/corpo/associativo)"
        );
    }
    // Freeze behaviour-affecting arguments. Only storage/resume controls may differ.
}

/// What `checkpoint_identity` hands to the rest of the run.
pub(crate) struct CheckpointIdentity {
    pub(crate) bench_fingerprint: String,
    pub(crate) bench_rotation_offset: usize,
    pub(crate) checkpoint_config: serde_json::Value,
    pub(crate) evo_params: EvoParams,
}

/// Frozen behaviour-affecting arguments, the executable sha256, `--resume-state`, bench
/// resume / fingerprint and `EvoParams`.
pub(crate) fn checkpoint_identity(cli: &mut Cli, su_bench: &mut BenchPlan, su_school: &mut SchoolPlan, su_pop: &mut Population) -> CheckpointIdentity {
    let Cli { ref args, ref bench_resume, congela_l2_cegas, evo_fly_p_bind, evo_fly_p_off, evo_fly_p_on, evo_fly_sigma, evo_hip_p, evo_hip_sigma, evo_n_elite, evo_p_mutate, evo_sigma, evo_tourney, ref mut gen_offset, mascara_regioes, n_seres, organism_taxi, ref resume_state, retomar, .. } = *cli;
    let BenchPlan { ref bench, .. } = *su_bench;
    let SchoolPlan { motor_p_mutate, motor_sigma, .. } = *su_school;
    let Population { ref mut genomes, .. } = *su_pop;
    let mut checkpoint_args = Vec::new();
    let mut arg_index = 1;
    while arg_index < args.len() {
        if ["--out", "--resume-state", "--snapshot-every"].contains(&args[arg_index].as_str()) {
            arg_index += 2;
        } else {
            checkpoint_args.push(args[arg_index].clone());
            arg_index += 1;
        }
    }
    // Hash the actual executable, not an incomplete source allowlist. Use the
    // optimized system utility: hashing a debug binary in debug Rust was costly.
    let executable = std::env::current_exe().expect("running executable identity");
    let hash_output = std::process::Command::new("sha256sum")
        .arg(&executable)
        .output()
        .expect("sha256sum is required for executable provenance");
    assert!(
        hash_output.status.success(),
        "cannot hash running executable"
    );
    let implementation_sha256 = String::from_utf8(hash_output.stdout)
        .expect("hash encoding")
        .split_whitespace()
        .next()
        .expect("missing executable hash")
        .to_owned();
    assert!(
        implementation_sha256.len() == 64
            && implementation_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid executable hash"
    );
    let checkpoint_config = serde_json::json!({"scenario":"organism-taxi-v1", "arguments":checkpoint_args,
        "beings":n_seres, "tick_rate":64,"implementation_identity":"executable-sha256-v1","implementation_sha256":implementation_sha256});
    if let Some(path) = resume_state.as_ref() {
        if retomar {
            panic!("--resume-state and DNA --resume are distinct and mutually exclusive");
        }
        let (_, generation, saved_config) =
            organism_checkpoint::load_metadata(std::path::Path::new(path))
                .expect("checkpoint manifest invalid");
        assert_eq!(
            saved_config, checkpoint_config,
            "checkpoint configuration mismatch"
        );
        *genomes = organism_checkpoint::load_genomes(std::path::Path::new(path))
            .expect("checkpoint DNA invalid");
        assert_eq!(genomes.len(), n_seres, "checkpoint population mismatch");
        *gen_offset = generation;
    }
    // carro-vivo stage chunks: fingerprint of this run, and resume of the population the
    // previous chunk produced. The start rotation continues with the absolute index.
    let bench_fingerprint = bench_checkpoint::fingerprint(&args, &implementation_sha256);
    let mut bench_rotation_offset = 0usize;
    if let (Some(path), Some(b)) = (bench_resume.as_ref(), bench.as_ref()) {
        let ids = b.checkpoint_ids(&bench_fingerprint);
        let (next_gen, reps) = bench_checkpoint::load(path, &ids, n_seres / b.k)
            .unwrap_or_else(|e| {
                eprintln!("--bench-resume: {e}");
                crate::batch::exit(2);
            });
        *genomes = school_batch::expand_replicas(&reps, b.k);
        *gen_offset = next_gen;
        bench_rotation_offset = next_gen;
        println!("  [bench] resumed stage at generation {next_gen} from {path}");
    }
    let evo_params = EvoParams {
        p_mutate: evo_p_mutate,
        sigma: evo_sigma,
        motor_p_mutate,
        motor_sigma,
        hip_p: evo_hip_p,
        hip_sigma: evo_hip_sigma,
        fly_p_bind: evo_fly_p_bind,
        fly_p_off: evo_fly_p_off,
        fly_p_on: evo_fly_p_on,
        fly_sigma: evo_fly_sigma,
        freeze_tau: false,
        n_elite: evo_n_elite,
        tournament_k: evo_tourney,
        congela_l2_cegas,
        mascara_regioes,
        // 5 linhas lidas só quando o câmbio neural dá leitor ao intent[3]/[4];
        // travado/auto: 3 (throttle/steer/brake).
        l2_linhas_lidas: if organism_taxi {
            if statics::organism_powertrain_v2() {
                10
            } else {
                9
            }
        } else if CAMBIO_MODO.load(Ordering::Relaxed) == 2 {
            5
        } else {
            3
        },
    };

    CheckpointIdentity { bench_fingerprint, bench_rotation_offset, checkpoint_config, evo_params }
}

