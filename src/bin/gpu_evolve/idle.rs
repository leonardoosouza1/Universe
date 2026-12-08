//! junto-fix #317 (owner, literal): "eu acho que precisa implementar melhor o sistema de treino,
//! pq bate e fica parado, tem que ter um time que se o modelo não fizer nada, vai para a proxima
//! geração, pq nem ré o carro deu...".
//!
//! T1 `--idle-timeout S` (opt-in): a per-car "stuck clock". junto-fix F1: by default it counts
//! DOING NOTHING (speed below `STILL_SPEED_MPS`, see `step_still`); the paragraph below is the
//! `--idle-mode progress` rule. Progress is the car's BEST-SO-FAR
//! unwrapped racing-line arc since the start of the pass, so backing off a few metres to get
//! free and then going on is not punished. Each tick the clock counts up; it restarts when the
//! best progress passes the last anchor by `--idle-min-progress M` (default 5 m). When it
//! reaches S seconds the car is retired: its life is set to 0 at the start of the tick (the
//! same life every path uploads to the GPU), it keeps what it achieved, and the population
//! record says `idle_retired`. The clock is SENSED (#303): ch75 (junto-fix F2; was ch124) carries the fraction of the
//! window already used, `floor(127 * ticks / window)` (`gpu::vision` slot 26, published by
//! `vision_publish.wgsl`; replaces the stagnation signal, which this clock supersedes;
//! see vision.rs).
//!
//! The clock is host arithmetic on every path (like `stagnation_ticks`), computed from the pose
//! every path already holds on the host at the start of a tick; the GPU part is the published
//! byte, compared under `--shadow-host-check` (family `vision.idle`, inject `idle`).
//!
//! T2 `--end-when-all-dead`: a pass whose cars are all dead/retired stops there.

use std::sync::atomic::Ordering;

use universe::simulation::racing_line::RacingLine;

/// Seconds of the window (0 = off).
pub static IDLE_TIMEOUT_S: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
pub static IDLE_MIN_SET: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static IDLE_MIN_PROGRESS_M: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
pub const DEFAULT_MIN_PROGRESS_M: f32 = 5.0;
/// T2: end a pass when every car is dead or retired.
pub static END_WHEN_ALL_DEAD: crate::tl::TlBool = crate::tl::TlBool::new(false);

pub fn idle_on() -> bool {
    IDLE_TIMEOUT_S.load(Ordering::Relaxed) > 0.0
}
pub fn end_when_all_dead() -> bool {
    END_WHEN_ALL_DEAD.load(Ordering::Relaxed)
}
pub fn min_progress_m() -> f64 {
    if IDLE_MIN_SET.load(Ordering::Relaxed) {
        f64::from(IDLE_MIN_PROGRESS_M.load(Ordering::Relaxed))
    } else {
        f64::from(DEFAULT_MIN_PROGRESS_M)
    }
}
/// Window in ticks at 64 Hz (at least 1).
pub fn window_ticks() -> u32 {
    ((IDLE_TIMEOUT_S.load(Ordering::Relaxed) * 64.0).round() as u32).max(1)
}

/// One car's clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IdleClock {
    last_s: Option<f32>,
    /// Unwrapped arc progress since the pass start (m).
    pub prog: f64,
    /// Best `prog` so far.
    pub best: f64,
    /// `best` when the clock last restarted.
    pub anchor: f64,
    /// Ticks since the last restart.
    pub ticks: u32,
    pub retired: bool,
}

impl IdleClock {
    /// One tick with the car's arc position `s` on a line of length `total` (m). Returns
    /// true when the car is retired by this tick.
    pub fn step(&mut self, s: f32, total: f64, min_m: f64, window: u32) -> bool {
        if self.retired {
            return false;
        }
        if let Some(ls) = self.last_s {
            let mut ds = f64::from(s) - f64::from(ls);
            if ds > total * 0.5 {
                ds -= total;
            } else if ds < -total * 0.5 {
                ds += total;
            }
            self.prog += ds;
        }
        self.last_s = Some(s);
        if self.prog > self.best {
            self.best = self.prog;
        }
        if self.best >= self.anchor + min_m {
            self.anchor = self.best;
            self.ticks = 0;
            return false;
        }
        self.ticks += 1;
        if self.ticks >= window {
            self.retired = true;
            return true;
        }
        false
    }

    /// Fraction of the window used, in [0, 1] (1 once retired).
    pub fn fraction(&self, window: u32) -> f32 {
        if self.retired {
            1.0
        } else {
            (self.ticks as f32 / window.max(1) as f32).min(1.0)
        }
    }
}

/// Arc position of a car on the racing line (m).
pub fn arc_of(line: &RacingLine, x: f32, z: f32) -> Option<f32> {
    let v = bevy::math::Vec2::new(x, z);
    let p = line.project_at(v)?;
    let i = p.segment;
    let seg = (line.arc[i + 1] - line.arc[i]).max(1e-4);
    Some(line.arc[i] + p.t * seg)
}

/// Byte of ch75 for a fraction (vision.rs `idle_code`).
pub fn code(f: f32) -> i32 {
    universe::gpu::vision::idle_code(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_car_that_advances_never_times_out() {
        let mut c = IdleClock::default();
        for t in 0..10_000u32 {
            assert!(!c.step(t as f32 * 0.2, 1e6, 5.0, 512));
        }
        assert!(c.ticks < 30, "{c:?}");
    }

    #[test]
    fn a_parked_car_is_retired_after_exactly_the_window() {
        let mut c = IdleClock::default();
        let mut retired_at = None;
        for t in 0..2000u32 {
            if c.step(100.0, 1e6, 5.0, 512) {
                retired_at = Some(t);
            }
        }
        // tick 0 sets the anchor (best 0 >= 0 + 5? no): counts from tick 0
        assert_eq!(retired_at, Some(511));
        assert!(c.retired && c.fraction(512) == 1.0);
    }

    #[test]
    fn backing_off_and_going_on_is_not_punished_by_the_reverse() {
        // drive to 300 m, hit the wall, back off 4 m, then drive on: the clock only counts
        // the time without NEW best progress (+5 m), never the metres given back
        let mut c = IdleClock::default();
        let mut s = 0.0f32;
        for _ in 0..1500 {
            s += 0.2;
            c.step(s, 1e6, 5.0, 512);
        }
        let anchor_ticks = c.ticks;
        let best_before = c.best;
        for _ in 0..64 {
            c.step(s, 1e6, 5.0, 512); // stopped at the wall 1 s
        }
        for _ in 0..80 {
            s -= 0.05;
            c.step(s, 1e6, 5.0, 512); // reverse 4 m
        }
        assert_eq!(c.best, best_before, "best never decreases");
        assert!(!c.retired);
        assert_eq!(c.ticks, anchor_ticks + 144);
        for _ in 0..200 {
            s += 0.1;
            c.step(s, 1e6, 5.0, 512); // forward 20 m: passes the anchor + 5
        }
        assert!(c.ticks < 100 && !c.retired, "{c:?}");
    }

    #[test]
    fn wraps_across_the_lap_end() {
        let mut c = IdleClock::default();
        c.step(999.0, 1000.0, 5.0, 512);
        c.step(4.5, 1000.0, 5.0, 512);
        assert!((c.prog - 5.5).abs() < 1e-3 && c.ticks == 0, "{c:?}");
    }

    #[test]
    fn fraction_and_code() {
        let mut c = IdleClock::default();
        c.ticks = 256;
        assert_eq!(c.fraction(512), 0.5);
        assert_eq!(code(0.5), 63);
        assert_eq!(code(1.0), 127);
        assert_eq!(code(0.0), 0);
    }
}

/// junto-fix F1 (owner: "se o modelo não fizer nada, vai para a próxima geração"): the default
/// clock counts DOING NOTHING — ticks with horizontal speed below `STILL_SPEED_MPS`; any real
/// motion (forward, reversing, sliding) resets it. `--idle-mode progress` keeps the old rule
/// (no new best centre-line progress), which also retired cars that were reversing out of
/// trouble (review: recover pilot retired at 3.7 m/s in reverse).
pub const STILL_SPEED_MPS: f32 = 0.3;
pub static IDLE_MODE_PROGRESS: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn mode_progress() -> bool {
    IDLE_MODE_PROGRESS.load(Ordering::Relaxed)
}

impl IdleClock {
    /// One tick of the "doing nothing" clock at horizontal speed `speed` (m/s). Returns true
    /// when the car is retired by this tick (exactly `window` consecutive still ticks).
    pub fn step_still(&mut self, speed: f32, window: u32) -> bool {
        if self.retired {
            return false;
        }
        if speed < STILL_SPEED_MPS {
            self.ticks += 1;
            if self.ticks >= window {
                self.retired = true;
                return true;
            }
        } else {
            self.ticks = 0;
        }
        false
    }
}

#[cfg(test)]
mod still_tests {
    use super::*;

    #[test]
    fn a_reversing_car_is_never_retired_and_a_parked_car_is_at_exactly_the_window() {
        // the review's case: reversing at 3.7 m/s for 30 s (no new best progress) stays alive
        let mut c = IdleClock::default();
        for _ in 0..(30 * 64) {
            assert!(!c.step_still(3.7, 512));
        }
        assert_eq!(c.ticks, 0);
        // stop -> shift (0.3 s) -> reverse -> stop -> shift -> forward: the clock only runs
        // while still and restarts at every motion
        let mut c = IdleClock::default();
        let plan: [(f32, u32); 6] = [(0.0, 300), (2.0, 200), (0.1, 30), (1.5, 400), (0.0, 400), (5.0, 50)];
        for (v, n) in plan {
            for _ in 0..n {
                assert!(!c.step_still(v, 512));
            }
        }
        // parked: retired on tick 512 exactly
        let mut c = IdleClock::default();
        let mut at = None;
        for t in 1..=600u32 {
            if c.step_still(0.0, 512) {
                at = Some(t);
            }
        }
        assert_eq!(at, Some(512));
        // creeping below the threshold counts as still
        let mut c = IdleClock::default();
        for _ in 0..511 {
            assert!(!c.step_still(0.29, 512));
        }
        assert!(c.step_still(0.29, 512));
    }
}
