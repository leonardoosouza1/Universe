//! gputick S6: per-thread output sink for the `println!`/`eprintln!` shadows in `main.rs`.

use std::cell::RefCell;
use std::io::Write;

thread_local! {
    static SINK: RefCell<Option<std::io::BufWriter<std::fs::File>>> = const { RefCell::new(None) };
}

/// Routes this thread's prints into `path` (a scenario's `stdout.log`).
pub fn set_file(path: &std::path::Path) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    SINK.with(|s| *s.borrow_mut() = Some(std::io::BufWriter::new(f)));
    Ok(())
}

/// Flushes and closes this thread's file.
pub fn close() {
    SINK.with(|s| {
        if let Some(mut w) = s.borrow_mut().take() {
            let _ = w.flush();
        }
    });
}

pub fn write(err: bool, args: std::fmt::Arguments<'_>) {
    let done = SINK.with(|s| {
        if let Some(w) = s.borrow_mut().as_mut() {
            let _ = w.write_fmt(args);
            true
        } else {
            false
        }
    });
    if !done {
        if err {
            let _ = std::io::stderr().write_fmt(args);
        } else {
            let _ = std::io::stdout().write_fmt(args);
        }
    }
}
