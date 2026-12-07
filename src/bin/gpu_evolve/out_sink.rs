//! gputick S6: per-thread output sink for the `println!`/`eprintln!` shadows in `main.rs`.
//!
//! gputick S6c (review M1): the sink is line-flushed (`LineWriter`), so a scenario that ends
//! through `batch::exit` or a panic leaves every complete line in its `stdout.log`; and every
//! `eprintln!` of a scenario thread is also written, labelled with the scenario, to the real
//! process stderr (the batch log), so errors survive in both places.

use std::cell::RefCell;
use std::io::Write;

thread_local! {
    static SINK: RefCell<Option<std::io::LineWriter<std::fs::File>>> = const { RefCell::new(None) };
}

/// Routes this thread's prints into `path` (a scenario's `stdout.log`).
pub fn set_file(path: &std::path::Path) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    SINK.with(|s| *s.borrow_mut() = Some(std::io::LineWriter::new(f)));
    Ok(())
}

/// Flushes this thread's file (partial last line included).
pub fn flush() {
    SINK.with(|s| {
        if let Ok(mut b) = s.try_borrow_mut() {
            if let Some(w) = b.as_mut() {
                let _ = w.flush();
            }
        }
    });
}

/// Flushes and closes this thread's file.
pub fn close() {
    SINK.with(|s| {
        if let Some(mut w) = s.borrow_mut().take() {
            let _ = w.flush();
        }
    });
}

/// Writes into this thread's file only (no-op without one). Used by the batch panic hook.
pub fn write_sink_only(args: std::fmt::Arguments<'_>) {
    SINK.with(|s| {
        if let Ok(mut b) = s.try_borrow_mut() {
            if let Some(w) = b.as_mut() {
                let _ = w.write_fmt(args);
                let _ = w.flush();
            }
        }
    });
}

pub fn write(err: bool, args: std::fmt::Arguments<'_>) {
    let done = SINK.with(|s| {
        if let Some(w) = s.borrow_mut().as_mut() {
            let _ = w.write_fmt(args);
            if err {
                let _ = w.flush();
            }
            true
        } else {
            false
        }
    });
    if done && err {
        let name = std::thread::current().name().unwrap_or("scenario").to_string();
        let _ = std::io::stderr().write_fmt(format_args!("[{name}] {args}"));
    }
    if !done {
        if err {
            let _ = std::io::stderr().write_fmt(args);
        } else {
            let _ = std::io::stdout().write_fmt(args);
        }
    }
}
