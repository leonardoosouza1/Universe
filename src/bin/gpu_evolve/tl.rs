//! gputick S6: per-thread ("per-scenario") process flags.
//!
//! `statics.rs` keeps the run configuration in process globals. With several scenarios
//! running in one process (one thread each, `--batch`), every scenario must see its OWN
//! values (e.g. the fuel tank resized per track, peak-speed telemetry, curriculum
//! ceilings). These wrappers keep the `load`/`store`/`swap` API of the std atomics but
//! store the value per thread, keyed by the static's address; a thread that never stored
//! a value reads the compile-time default. A single-scenario run has one thread, so its
//! behaviour is unchanged.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

thread_local! {
    static SLOTS: RefCell<HashMap<usize, u64>> = RefCell::new(HashMap::new());
}

fn get(key: usize, default: u64) -> u64 {
    SLOTS.with(|s| s.borrow().get(&key).copied().unwrap_or(default))
}
fn set(key: usize, v: u64) {
    SLOTS.with(|s| {
        s.borrow_mut().insert(key, v);
    });
}

macro_rules! tl_type {
    ($name:ident, $t:ty, $to:expr, $from:expr) => {
        pub struct $name {
            default: $t,
        }
        impl $name {
            pub const fn new(v: $t) -> Self {
                Self { default: v }
            }
            fn key(&self) -> usize {
                self as *const Self as usize
            }
            pub fn load(&self, _o: Ordering) -> $t {
                let to: fn($t) -> u64 = $to;
                let from: fn(u64) -> $t = $from;
                from(get(self.key(), to(self.default)))
            }
            pub fn store(&self, v: $t, _o: Ordering) {
                let to: fn($t) -> u64 = $to;
                set(self.key(), to(v));
            }
            pub fn swap(&self, v: $t, o: Ordering) -> $t {
                let old = self.load(o);
                self.store(v, o);
                old
            }
        }
    };
}

tl_type!(TlBool, bool, |v| v as u64, |u| u != 0);
tl_type!(TlU32, u32, |v| v as u64, |u| u as u32);
tl_type!(TlI64, i64, |v| v as u64, |u| u as i64);
