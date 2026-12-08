//! junto7 (owner, literal, 12-08): "SE ESTÁ ACELERANDO E FREIANDO E O MOTOR ESTÁ SUPERQUENTE, A
//! VIDA DEVE CAIR MUITO RAPIDO ASSIM SE FICAR 5 SEGUNDOS NISSO O CARRO JÁ TEM QUE MORRER".
//!
//! `--abuse-kill-s S` (opt-in): a tick in the ABUSE state (applied throttle |thr| > 0.1 AND
//! applied brake > 0.1 AND engine above its derate temperature, 105 C) drains
//! `life_capacity / (S * 64)` of life AND lowers the life ceiling by the same amount for the
//! rest of the pass, so S seconds accumulated in that state kill the car whatever it earns in
//! between (with `--life-earn` life can be refilled; the ceiling cannot). Death cause `abuse`.
//!
//! `--overheat-kill-s S` (lead SUGGESTION, opt-in, independent): a tick with the engine at or
//! above 140 C, whatever the pedals, does the same with its own S. Death cause `overheat`.
//!
//! Nothing automatic acts on the car: the commands stay the brain's; the consequence is a
//! life cost, and life is sensed (ch67 = life / capacity), as are the pedals it applied and
//! the engine temperature (ch71).
//!
//! Host arithmetic at the start of `Context::tick_body`, right after the idle clocks, on the
//! state every path committed at the end of the previous tick (`states[i].phys`: applied
//! throttle, applied brake, engine temperature) and on the life every path uploads to the
//! GPU: the GPU-chain path, the fused path and the two-submission path see the same life.

use std::sync::atomic::Ordering;

/// Seconds of accumulated abuse that kill (0 = off).
pub static ABUSE_KILL_S: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
/// Seconds of accumulated overheat that kill (0 = off).
pub static OVERHEAT_KILL_S: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();

/// Pedal thresholds of the abuse state (applied values).
pub const PEDAL_ON: f32 = 0.1;
/// Engine derate temperature (physics `engine_temp > 105.0` starts the thermal derate).
pub const DERATE_C: f32 = 105.0;
/// Overheat threshold of `--overheat-kill-s`.
pub const OVERHEAT_C: f32 = 140.0;

pub fn abuse_on() -> bool {
    ABUSE_KILL_S.load(Ordering::Relaxed) > 0.0
}
pub fn overheat_on() -> bool {
    OVERHEAT_KILL_S.load(Ordering::Relaxed) > 0.0
}
pub fn on() -> bool {
    abuse_on() || overheat_on()
}
/// Ticks (64 Hz) of a window of `s` seconds, at least 1.
pub fn window(s: f32) -> u32 {
    ((s * 64.0).round() as u32).max(1)
}

pub fn is_abuse(throttle: f32, brake: f32, engine_c: f32) -> bool {
    throttle.abs() > PEDAL_ON && brake > PEDAL_ON && engine_c > DERATE_C
}
pub fn is_overheat(engine_c: f32) -> bool {
    engine_c >= OVERHEAT_C
}

/// Death causes written to the population record, the laps ledger and the logs.
pub const CAUSE_ABUSE: &str = "abuse";
pub const CAUSE_OVERHEAT: &str = "overheat";

/// One car's account for one pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AbuseClock {
    /// Ticks spent in the abuse state while alive.
    pub abuse_ticks: u32,
    /// Ticks spent at/above `OVERHEAT_C` while alive.
    pub overheat_ticks: u32,
    /// Life ceiling lost so far (life ticks).
    pub ceiling_loss: f64,
    /// Death cause, when this clock killed the car.
    pub cause: Option<&'static str>,
    /// Tick index at which it killed the car.
    pub died_tick: Option<usize>,
}

impl AbuseClock {
    /// One tick of a live car: `capacity` is the nominal life capacity (`life_cap()`),
    /// `(abuse_s, overheat_s)` the windows (0 = that rule off). Returns the cause when
    /// this tick kills the car (life set to 0).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        throttle: f32,
        brake: f32,
        engine_c: f32,
        capacity: f64,
        abuse_s: f32,
        overheat_s: f32,
        life: &mut f64,
        tick: usize,
    ) -> Option<&'static str> {
        if self.cause.is_some() || !(*life > 0.0) {
            return None;
        }
        let cap = capacity.max(1.0);
        let mut killed = None;
        if abuse_s > 0.0 && is_abuse(throttle, brake, engine_c) {
            let w = window(abuse_s);
            let d = cap / f64::from(w);
            self.abuse_ticks += 1;
            *life -= d;
            self.ceiling_loss += d;
            if self.abuse_ticks >= w {
                killed = Some(CAUSE_ABUSE);
            }
        }
        if overheat_s > 0.0 && is_overheat(engine_c) {
            let w = window(overheat_s);
            let d = cap / f64::from(w);
            self.overheat_ticks += 1;
            *life -= d;
            self.ceiling_loss += d;
            if killed.is_none() && self.overheat_ticks >= w {
                killed = Some(CAUSE_OVERHEAT);
            }
        }
        if self.ceiling_loss > 0.0 {
            *life = life.min(cap - self.ceiling_loss);
        }
        if killed.is_none() && !(*life > 0.0) && self.ceiling_loss > 0.0 {
            // the drain of this tick emptied it
            killed = Some(if abuse_s > 0.0 && is_abuse(throttle, brake, engine_c) { CAUSE_ABUSE } else { CAUSE_OVERHEAT });
        }
        if killed.is_some() {
            *life = 0.0;
            self.cause = killed;
            self.died_tick = Some(tick);
        }
        killed
    }
}

/// Per-pass totals of a set of clocks: (abuse deaths, overheat deaths).
pub fn deaths(clocks: &[AbuseClock]) -> (usize, usize) {
    (
        clocks.iter().filter(|c| c.cause == Some(CAUSE_ABUSE)).count(),
        clocks.iter().filter(|c| c.cause == Some(CAUSE_OVERHEAT)).count(),
    )
}

/// The `[abuse]` line of one pass.
pub fn pass_line(kind: &str, track: u64, clocks: &[AbuseClock]) -> String {
    let (a, o) = deaths(clocks);
    let max_abuse = clocks.iter().map(|c| c.abuse_ticks).max().unwrap_or(0);
    let max_hot = clocks.iter().map(|c| c.overheat_ticks).max().unwrap_or(0);
    format!(
        "[abuse] pass {kind} track {track} abuse_deaths {a} overheat_deaths {o} max_abuse_s {:.2} max_overheat_s {:.2}",
        max_abuse as f64 / 64.0,
        max_hot as f64 / 64.0
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_seconds_of_abuse_kill_a_full_life() {
        let mut c = AbuseClock::default();
        let mut life = 20_000.0;
        let mut died = None;
        for t in 0..1000 {
            life -= 1.0; // the ordinary life tick
            if c.step(1.0, 0.5, 150.0, 20_000.0, 5.0, 0.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
        // 320 ticks of drain of 62.5 plus 1/tick: dies when life reaches 0 (tick ~316) or
        // at the 320th abuse tick at the latest.
        let d = died.expect("must die");
        assert!(d <= 319, "{d}");
        assert_eq!(c.cause, Some(CAUSE_ABUSE));
        assert_eq!(life, 0.0);
    }

    #[test]
    fn refilled_life_still_dies_after_the_window() {
        let mut c = AbuseClock::default();
        let mut life: f64 = 640.0;
        let mut died = None;
        for t in 0..10_000 {
            life = (life + 50.0).min(640.0); // earns far more than the drain
            if c.step(-0.8, 0.2, 110.0, 640.0, 5.0, 0.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
        assert_eq!(died, Some(319));
    }

    #[test]
    fn one_pedal_or_cool_engine_costs_nothing() {
        let mut c = AbuseClock::default();
        let mut life = 1000.0;
        for t in 0..5000 {
            assert!(c.step(1.0, 0.0, 150.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
            assert!(c.step(1.0, 0.5, 105.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
            assert!(c.step(0.05, 0.9, 150.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(life, 1000.0);
        assert_eq!(c.abuse_ticks, 0);
    }

    #[test]
    fn overheat_is_independent_of_the_pedals() {
        let mut c = AbuseClock::default();
        let mut life = 5000.0;
        let mut died = None;
        for t in 0..10_000 {
            if c.step(0.0, 0.0, 140.0, 5000.0, 0.0, 10.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
        assert_eq!(died, Some(639));
        assert_eq!(c.cause, Some(CAUSE_OVERHEAT));
    }
}
