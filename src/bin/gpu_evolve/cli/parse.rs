//! argv -> `Cli`: the argument loop of the former `run()`, unchanged in order. Each
//! argument is resolved to its canonical name (`cli_flags::resolve`, warns once per
//! deprecated alias) and offered to the arm groups of `arms_1.rs`/`arms_2.rs`; only
//! `--help` and unknown arguments are handled here.

use super::{Cli, arms_1, arms_2};
#[allow(unused_imports)]
use crate::*;

/// Parses one scenario's argv. `None` means `--help` was printed and the run ends.
pub(crate) fn parse(argv: &Vec<String>) -> Option<Cli> {
    let args: Vec<String> = argv.clone();
    let mut c = Cli::defaults();
    {
        let mut i = 1;
        while i < args.len() {
            // Every arm below matches the CANONICAL English name, once, from
            // `cli_flags::FLAGS`. `resolve` maps a deprecated spelling onto it and warns
            // once per alias, so a battery request already in the queue keeps working
            // without this loop carrying two literals per flag. Reject unknown
            // arguments so experimental configurations cannot silently change.
            let raw = args[i].as_str();
            let arg = cli_flags::resolve(raw).map_or(raw, |f| f.name);
            let consumed = arms_1::group_1(&mut c, &args, i, arg)
                .or_else(|| arms_1::group_2(&mut c, &args, i, arg))
                .or_else(|| arms_1::group_3(&mut c, &args, i, arg))
                .or_else(|| arms_1::group_4(&mut c, &args, i, arg))
                .or_else(|| arms_2::group_5(&mut c, &args, i, arg))
                .or_else(|| arms_2::group_6(&mut c, &args, i, arg))
                .or_else(|| arms_2::group_7(&mut c, &args, i, arg));
            if let Some(next) = consumed {
                i = next;
            } else {
                match arg {
                    "--help" => {
                        for flag in cli_flags::FLAGS {
                            println!(
                                "{}{}  {}",
                                flag.name,
                                if flag.takes_value { " VALUE" } else { "" },
                                flag.help
                            );
                        }
                        return None;
                    }
                    _ => {
                        eprintln!("ERROR unknown argument {raw}; use --help for supported flags");
                        crate::batch::exit(2);
                    }
                }
            }
            i += 1;
        }
    }

    c.args = args;
    Some(c)
}
