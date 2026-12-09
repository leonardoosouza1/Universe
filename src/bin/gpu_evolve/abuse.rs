//! junto7 (owner, literal, 12-08): "SE ESTÁ ACELERANDO E FREIANDO E O MOTOR ESTÁ SUPERQUENTE, A
//! VIDA DEVE CAIR MUITO RAPIDO ASSIM SE FICAR 5 SEGUNDOS NISSO O CARRO JÁ TEM QUE MORRER".
//!
//! `--abuse-kill-s S` (opt-in). A tick is in the ABUSE state when the brain ASKS for both
//! pedals (commanded |throttle| > 0.1 AND commanded brake > 0.1: the command after the head,
//! before the actuator lag) AND both are APPLIED (> 0.1) AND the engine is above its derate
//! temperature (105 C). A clean switch from throttle to brake never asks for both, so the
//! actuator lag of that switch costs nothing (round 2, review finding 2).
//!
//! The abuse counter rises one tick per abuse tick and, outside the state, decays one tick for
//! every `CLEAN_TICKS_PER_DECAY` (4) clean ticks, consecutive or not (junto9, review finding 2:
//! the old 1-for-1 decay made any duty cycle up to 50 % immortal). Net drift per tick is
//! `duty - (1 - duty) / 4`, so any abuse duty above 20 % reaches the window and dies; pedals
//! alternated every tick die in ~13 s with full earning (~10 s without); a short overlap is
//! still forgiven over time. Each abuse tick drains
//! `life_capacity / (S * 64)` of life (never refunded), and the life ceiling is
//! `capacity * (1 - counter / (S * 64))`: it follows the counter, so it comes back as the
//! counter decays. When the counter reaches `S * 64` the car dies (cause `abuse`).
//!
//! `--overheat-kill-s S` (lead SUGGESTION, opt-in, independent): engine at or above 140 C,
//! whatever the pedals, same counter rule with its own S. Death cause `overheat`.
//!
//! Nothing automatic acts on the car: the commands stay the brain's; the consequence is a
//! life cost, and life is sensed (ch67 = life / capacity), as are the pedals it applied and
//! the engine temperature (ch71).
//!
//! Host arithmetic at the start of `Context::tick_body`, right after the idle clocks, on the
//! state every path committed at the end of the previous tick (`states[i].phys`: applied
//! pedals, engine temperature; `Context::abuse_cmd`: the command of that tick) and on the life
//! every path uploads to the GPU: GPU-chain, fused and two-submission paths see the same life.

use std::sync::atomic::Ordering;

/// Seconds of sustained abuse that kill (0 = off).
pub static ABUSE_KILL_S: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
/// Seconds of sustained overheat that kill (0 = off).
pub static OVERHEAT_KILL_S: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();

/// Pedal thresholds of the abuse state (commanded and applied values).
pub const PEDAL_ON: f32 = 0.1;
/// Engine derate temperature (physics `engine_temp > 105.0` starts the thermal derate).
pub const DERATE_C: f32 = 105.0;
/// Overheat threshold of `--overheat-kill-s`.
pub const OVERHEAT_C: f32 = 140.0;
/// junto9: clean ticks that forgive one tick of a counter (abuse and overheat alike).
pub const CLEAN_TICKS_PER_DECAY: u32 = 4;

/// One clean tick of a counter: the integer sub-counter collects clean ticks while the counter
/// is above 0 and every `CLEAN_TICKS_PER_DECAY` of them take one tick off. At 0 both stay 0.
fn forgive(counter: &mut u32, clean: &mut u32) {
    if *counter == 0 {
        *clean = 0;
        return;
    }
    *clean += 1;
    if *clean >= CLEAN_TICKS_PER_DECAY {
        *clean = 0;
        *counter -= 1;
    }
}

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

/// `cmd` = commanded (throttle, brake), `app` = applied (throttle, brake).
pub fn is_abuse(cmd: [f32; 2], app: [f32; 2], engine_c: f32) -> bool {
    cmd[0].abs() > PEDAL_ON
        && cmd[1] > PEDAL_ON
        && app[0].abs() > PEDAL_ON
        && app[1] > PEDAL_ON
        && engine_c > DERATE_C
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
    /// Current (decaying) abuse counter, ticks.
    pub abuse_counter: u32,
    /// Current (decaying) overheat counter, ticks.
    pub overheat_counter: u32,
    /// junto9: clean ticks collected toward the next abuse-counter decrement.
    pub abuse_clean: u32,
    /// junto9: clean ticks collected toward the next overheat-counter decrement.
    pub overheat_clean: u32,
    /// Total ticks spent in the abuse state while alive (report only).
    pub abuse_ticks: u32,
    /// Total ticks at/above `OVERHEAT_C` while alive (report only).
    pub overheat_ticks: u32,
    /// Death cause, when this clock killed the car.
    pub cause: Option<&'static str>,
    /// Tick index at which it killed the car.
    pub died_tick: Option<usize>,
}

impl AbuseClock {
    /// One tick: `capacity` is the nominal life capacity (`life_cap()`), `(abuse_s,
    /// overheat_s)` the windows (0 = that rule off). Returns the cause when this tick kills the
    /// car (life set to 0).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        cmd: [f32; 2],
        app: [f32; 2],
        engine_c: f32,
        capacity: f64,
        abuse_s: f32,
        overheat_s: f32,
        life: &mut f64,
        tick: usize,
    ) -> Option<&'static str> {
        if self.cause.is_some() {
            if *life > 0.0 {
                // review finding 5: a car alive again in this slot (ecology rebirth) is a new
                // car with a fresh account.
                *self = AbuseClock::default();
            } else {
                return None;
            }
        }
        if !(*life > 0.0) {
            return None;
        }
        let cap = capacity.max(1.0);
        let mut killed = None;
        let mut ceiling = cap;
        if abuse_s > 0.0 {
            let w = window(abuse_s);
            if is_abuse(cmd, app, engine_c) {
                self.abuse_counter += 1;
                self.abuse_ticks += 1;
                *life -= cap / f64::from(w);
                if self.abuse_counter >= w {
                    killed = Some(CAUSE_ABUSE);
                }
            } else {
                forgive(&mut self.abuse_counter, &mut self.abuse_clean);
            }
            ceiling -= cap * f64::from(self.abuse_counter) / f64::from(w);
        }
        if overheat_s > 0.0 {
            let w = window(overheat_s);
            if is_overheat(engine_c) {
                self.overheat_counter += 1;
                self.overheat_ticks += 1;
                *life -= cap / f64::from(w);
                if killed.is_none() && self.overheat_counter >= w {
                    killed = Some(CAUSE_OVERHEAT);
                }
            } else {
                forgive(&mut self.overheat_counter, &mut self.overheat_clean);
            }
            ceiling -= cap * f64::from(self.overheat_counter) / f64::from(w);
        }
        if ceiling < cap {
            *life = life.min(ceiling);
        }
        if killed.is_none() && !(*life > 0.0) {
            // the drain or the ceiling of this tick emptied it
            killed = Some(if self.abuse_counter > 0 && abuse_s > 0.0 && is_abuse(cmd, app, engine_c) {
                CAUSE_ABUSE
            } else if self.overheat_counter > 0 {
                CAUSE_OVERHEAT
            } else {
                CAUSE_ABUSE
            });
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

    const BOTH: ([f32; 2], [f32; 2]) = ([1.0, 0.5], [1.0, 0.5]);

    #[test]
    fn sustained_abuse_kills_within_the_window() {
        let mut c = AbuseClock::default();
        let mut life = 20_000.0;
        let mut died = None;
        for t in 0..1000 {
            life -= 1.0; // the ordinary life tick
            if c.step(BOTH.0, BOTH.1, 150.0, 20_000.0, 5.0, 0.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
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
            if c.step([-0.8, 0.2], [-0.8, 0.2], 110.0, 640.0, 5.0, 0.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
        assert_eq!(died, Some(319));
    }

    #[test]
    fn a_clean_switch_is_not_abuse_even_with_the_actuator_lag() {
        // full throttle -> full brake under --honest-car rates (5/s throttle down, 6.67/s
        // brake up): the applied pedals overlap for ~11 ticks, the command never asks both.
        let mut c = AbuseClock::default();
        let mut life = 1000.0;
        let (mut thr, mut brk) = (1.0f32, 0.0f32);
        let (st, sb) = (5.0f32 / 64.0, 6.67f32 / 64.0);
        let mut overlap = 0;
        for t in 0..200 {
            let cmd = [0.0, 1.0];
            thr = (thr - st).max(0.0);
            brk = (brk + sb).min(1.0);
            overlap += u32::from(thr > 0.1 && brk > 0.1);
            assert!(c.step(cmd, [thr, brk], 130.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert!(overlap >= 10, "{overlap}");
        assert_eq!(c.abuse_ticks, 0);
        assert_eq!(life, 1000.0);
    }

    #[test]
    fn the_counter_forgives_and_the_ceiling_comes_back() {
        let mut c = AbuseClock::default();
        let mut life = 640.0;
        // 4 s of abuse, 10 s clean, 4 s of abuse again: never 5 s sustained -> alive.
        for t in 0..256 {
            assert!(c.step(BOTH.0, BOTH.1, 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(c.abuse_counter, 256);
        let drained = 640.0 - life;
        assert!((drained - 512.0).abs() < 1e-9, "{drained}");
        // 256 counter ticks x 4 clean ticks each = 1024 clean ticks (16 s) to forgive them all
        for t in 0..1023 {
            life = (life + 2.0).min(640.0);
            assert!(c.step([1.0, 0.0], [1.0, 0.0], 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(c.abuse_counter, 1, "one clean tick short");
        for t in 1023..1024 {
            life = (life + 2.0).min(640.0);
            assert!(c.step([1.0, 0.0], [1.0, 0.0], 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(c.abuse_counter, 0);
        assert_eq!(life, 640.0, "ceiling back, life re-earned");
        for t in 0..256 {
            assert!(c.step(BOTH.0, BOTH.1, 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert!(life > 0.0);
    }

    /// Runs `pattern(t)` (true = abuse tick) with life refilled to the cap every tick (earning
    /// far above the drain), so only the counter can kill. Returns the death tick.
    fn run_duty(pattern: impl Fn(usize) -> bool, ticks: usize, refill: bool) -> (Option<usize>, AbuseClock) {
        let mut c = AbuseClock::default();
        let mut life: f64 = 640.0;
        for t in 0..ticks {
            if refill {
                life = (life + 50.0).min(640.0);
            }
            let (cmd, app) = if pattern(t) { BOTH } else { ([1.0, 0.0], [1.0, 0.0]) };
            if c.step(cmd, app, 150.0, 640.0, 5.0, 0.0, &mut life, t).is_some() {
                return (Some(t), c);
            }
            assert!(c.abuse_counter <= window(5.0));
            assert!(c.abuse_clean < CLEAN_TICKS_PER_DECAY);
        }
        (None, c)
    }

    #[test]
    fn full_duty_dies_at_exactly_s_times_64_ticks() {
        // S = 5: the 320th abuse tick (index 319) kills, with or without earning.
        assert_eq!(run_duty(|_| true, 10_000, true).0, Some(5 * 64 - 1));
        assert_eq!(run_duty(|_| true, 10_000, false).0, Some(5 * 64 - 1));
    }

    #[test]
    fn pedals_alternated_every_tick_die() {
        // abuse on even ticks: after abuse tick 2k the counter is k+1 - floor(k/4); it reaches
        // 320 at k = 425 -> tick 850 (13.3 s) when earning refills the drain.
        let (d, c) = run_duty(|t| t % 2 == 0, 100_000, true);
        assert_eq!(d, Some(850));
        assert_eq!(c.cause, Some(CAUSE_ABUSE));
        // without earning the drain (cap / 320 per abuse tick) empties life at the 320th
        // abuse tick -> tick 638 (10.0 s).
        assert_eq!(run_duty(|t| t % 2 == 0, 100_000, false).0, Some(638));
    }

    #[test]
    fn any_duty_above_twenty_percent_dies_and_at_or_below_never() {
        assert!(run_duty(|t| t % 4 == 0, 1_000_000, true).0.is_some(), "25 %");
        assert!(run_duty(|t| t % 3 == 0, 1_000_000, true).0.is_some(), "33 %");
        assert_eq!(run_duty(|t| t % 5 == 0, 1_000_000, true).0, None, "20 %");
        let (d, c) = run_duty(|t| t % 10 == 0, 1_000_000, true);
        assert_eq!(d, None, "10 %");
        assert!(c.abuse_counter <= 1);
    }

    #[test]
    fn the_counter_is_never_negative_and_a_clean_overlap_is_forgiven() {
        let mut c = AbuseClock::default();
        let mut life = 640.0;
        // clean from the start: counter and sub-counter stay 0
        for t in 0..100 {
            assert!(c.step([1.0, 0.0], [1.0, 0.0], 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
            assert_eq!((c.abuse_counter, c.abuse_clean), (0, 0));
        }
        // a throttle->brake switch whose commands overlap 3 ticks, then clean driving:
        // the counter goes back to 0 after 12 clean ticks and never below.
        for t in 0..3 {
            assert!(c.step(BOTH.0, BOTH.1, 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(c.abuse_counter, 3);
        for t in 0..12 {
            assert!(c.step([0.0, 1.0], [0.0, 1.0], 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
        }
        assert_eq!(c.abuse_counter, 0);
        for t in 0..1000 {
            assert!(c.step([0.0, 1.0], [0.0, 1.0], 150.0, 640.0, 5.0, 0.0, &mut life, t).is_none());
            assert_eq!((c.abuse_counter, c.abuse_clean), (0, 0));
        }
        // drained life stays drained: 3 abuse ticks cost 3 * 640/320 = 6, never refunded
        assert_eq!(life, 634.0);
    }

    #[test]
    fn overheat_forgives_at_the_same_rate() {
        let mut c = AbuseClock::default();
        let mut life = 1.0e9;
        for t in 0..8 {
            c.step([0.0, 0.0], [0.0, 0.0], 150.0, 1.0e9, 0.0, 10.0, &mut life, t);
        }
        assert_eq!(c.overheat_counter, 8);
        for t in 0..31 {
            c.step([0.0, 0.0], [0.0, 0.0], 90.0, 1.0e9, 0.0, 10.0, &mut life, t);
        }
        assert_eq!(c.overheat_counter, 1);
        c.step([0.0, 0.0], [0.0, 0.0], 90.0, 1.0e9, 0.0, 10.0, &mut life, 0);
        assert_eq!(c.overheat_counter, 0);
    }

    #[test]
    fn one_pedal_or_cool_engine_costs_nothing() {
        let mut c = AbuseClock::default();
        let mut life = 1000.0;
        for t in 0..5000 {
            assert!(c.step([1.0, 0.0], [1.0, 0.0], 150.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
            assert!(c.step(BOTH.0, BOTH.1, 105.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
            assert!(c.step([0.05, 0.9], [0.05, 0.9], 150.0, 1000.0, 5.0, 0.0, &mut life, t).is_none());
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
            if c.step([0.0, 0.0], [0.0, 0.0], 140.0, 5000.0, 0.0, 10.0, &mut life, t).is_some() {
                died = Some(t);
                break;
            }
        }
        assert_eq!(died, Some(639));
        assert_eq!(c.cause, Some(CAUSE_OVERHEAT));
    }

    #[test]
    fn a_reborn_car_gets_a_fresh_account() {
        let mut c = AbuseClock::default();
        let mut life = 100.0;
        while c.step(BOTH.0, BOTH.1, 150.0, 100.0, 1.0, 0.0, &mut life, 0).is_none() {}
        assert_eq!(c.cause, Some(CAUSE_ABUSE));
        let mut reborn = 100.0;
        assert!(c.step([1.0, 0.0], [1.0, 0.0], 90.0, 100.0, 1.0, 0.0, &mut reborn, 1).is_none());
        assert_eq!(c.cause, None);
        assert_eq!(c.abuse_ticks, 0);
    }
}
