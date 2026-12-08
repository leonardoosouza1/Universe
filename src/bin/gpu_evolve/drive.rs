//! Owner decisions of 2026-12-08 (junto-fix, both opt-in; all off = bit-identical).
//!
//! R1 `--reverse-by-throttle` (literal: "as redes não entende acelerar e frear, entende negativo
//! e positivo ... o mais rapido e certeiro é aceitar o valor negativo como ré"; correction: "a
//! rede pode sim pedir ré se o carro está se movendo ... eu quero a rede o mais livre
//! possível ... ela precisa errar"). The throttle output is signed: `sp = head(raw0) + 0.5 slow0
//! + hip` (the throttle before its clamp to [0, cap]). `sp < 0` asks for reverse and `sp > 0`
//! for forward, at ANY speed; exactly 0 asks nothing (`--reverse-deadzone X`, default 0, is a
//! comparison arm). The only rule is the car's: a change of direction passes through neutral
//! (no drive) for the shift time (0.3 s) and no new shift starts before it ends. Drive is |sp|
//! in the engaged direction, even against the motion (the tyres then slip and slow the car:
//! physics, no hidden cut or brake). The brake is the brake pedal only; the only coupling of
//! the pedals is the #313 engine strain.
//!
//! R2 `--gearbox-road` (literal: "a terceira marcha ... até uns 60 kmh, a quarta marcha vai até
//! 100km/h mas com o rpm alto, para chegar a 120 km/h ... já seria a quinta marcha"; forward
//! gears stay automatic). Five forward gears (internal 2..6) with the ratios below (final drive
//! 3.7, wheel 0.33 m, redline 8500 rpm: speed at redline = 293.739 m/s / (ratio x 3.7)), chosen
//! by SPEED, not engine rpm (the launch clutch makes engine rpm read 8750 at 15 km/h, which made
//! today's box hunt 2<->3 five times in the first 3 s): up at 85 % of the gear's redline speed,
//! down when the speed falls below 70 % of the LOWER gear's redline speed (hysteresis), with
//! the existing 0.35 s cooldown. Ceiling 6 (all five gears).

use std::sync::atomic::Ordering;

pub static REVERSE_BY_THROTTLE: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static GEARBOX_ROAD: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub fn reverse_by_throttle() -> bool {
    REVERSE_BY_THROTTLE.load(Ordering::Relaxed)
}
pub fn gearbox_road() -> bool {
    GEARBOX_ROAD.load(Ordering::Relaxed)
}

/// `--reverse-deadzone X` (lead suggestion, comparison arm only): |sp| <= X asks for no
/// direction. Default 0: only an output of exactly 0 asks for nothing.
pub static DEADZONE: crate::statics::AtomicF32 = crate::statics::AtomicF32::new();
pub fn deadzone() -> f32 {
    DEADZONE.load(Ordering::Relaxed)
}

/// R1 direction state of one tick (race_action.wgsl `rbt` branch, same comparisons). State:
/// gear of the physics input, shift timer (s), shift target (1 = reverse). The signed throttle
/// asks for a direction at ANY speed; the only rule is the car's: a change passes through
/// neutral (gear 1, no drive) for `shift_time` and no new shift starts before it ends.
/// Forward keeps the existing floor (gear >= 2) and the one-step downshift below 3 m/s.
pub fn rbt_step(gear: u32, timer: f32, target: u32, speed: f32, sp: f32, dz: f32, shift_time: f32, dt: f32) -> (u32, f32, u32) {
    let (mut gear, mut timer, mut target) = (gear, timer, target);
    if timer > 0.0 {
        timer = (timer - dt).max(0.0);
        gear = if timer <= 0.0 { if target == 1 { 0 } else { 2 } } else { 1 };
    } else if gear == 0 {
        if sp > dz {
            target = 0;
            timer = shift_time;
            gear = if timer > 0.0 { 1 } else { 2 };
        }
    } else if sp < 0.0 - dz {
        target = 1;
        timer = shift_time;
        gear = if timer > 0.0 { 1 } else { 0 };
    } else {
        if gear <= 1 {
            gear = 2;
        }
        if gear > 2 && speed < 3.0 {
            gear -= 1;
        }
    }
    (gear, timer, target)
}

/// R1 applied throttle target in `gear` (0 reverse, 1 neutral, >= 2 forward): the engaged
/// direction takes |sp|; the other sign (and neutral) drives nothing. Nothing here brakes.
pub fn throttle(sp: f32, gear: u32, cap: f32) -> f32 {
    // F5: `max(0)` first drops a NaN (f32::max returns the other operand), as the GPU `rmax`.
    if gear == 0 { (0.0 - sp).max(0.0).clamp(0.0, cap) } else { sp.max(0.0).clamp(0.0, cap) }
}

/// R2 forward ratios of internal gears 2..=6 (physics_a.wgsl `gear_ratio_road`).
pub const ROAD_RATIOS: [f32; 5] = [9.5, 5.95, 4.35, 2.7, 1.95];
/// Upshift speed (m/s) of internal gear g = 2..=5: 85 % of its redline speed; junto-fix F3: 4th
/// (internal 5) holds to 95 % of its redline, 100.6 km/h ("a quarta marcha vai até 100km/h mas
/// com o rpm alto"; 5th is needed above, "para chegar a 120 km/h ... já seria a quinta").
pub const ROAD_UP: [f32; 4] = [7.103, 11.341, 15.513, 27.933];
/// Fraction of the redline speed at which each gear shifts up (F3: 4th at 0.95).
pub const ROAD_UP_FRACTION: [f32; 4] = [0.85, 0.85, 0.85, 0.95];
/// Downshift speed (m/s) of internal gear g = 3..=6: 70 % of gear g-1's redline speed.
pub const ROAD_DOWN: [f32; 4] = [5.850, 9.340, 12.775, 20.580];
pub const ROAD_CEILING: u32 = 6;

/// R2 shift request for a forward gear (race_action.wgsl road branch): +1, -1 or 0.
pub fn road_request(gear: u32, speed: f32, ceiling: u32) -> i32 {
    if gear < 2 {
        return 0;
    }
    if gear < ceiling && gear <= 5 && speed >= ROAD_UP[(gear - 2) as usize] {
        1
    } else if gear > 2 && speed < ROAD_DOWN[(gear - 3) as usize] {
        -1
    } else {
        0
    }
}

/// junto-fix F3: the forward gear that matches `speed` when forward (re)engages from neutral or
/// reverse (race_action.wgsl `road_engage`), instead of always 1st.
pub fn engage_gear(speed: f32, ceiling: u32) -> u32 {
    let mut g = 2u32;
    for _ in 0..4 {
        if g < ceiling && g <= 5 && speed >= ROAD_UP[(g - 2) as usize] {
            g += 1;
        }
    }
    g
}

/// Forward gear number for the records: -1 reverse, 0 neutral, 1.. forward.
pub fn forward_gear(internal: u32) -> i32 {
    match internal {
        0 => -1,
        1 => 0,
        g => g as i32 - 1,
    }
}

/// Speed (m/s) at `rpm` in a gear of ratio `ratio` (final drive 3.7, wheel 0.33 m).
pub fn speed_at(rpm: f32, ratio: f32) -> f32 {
    rpm * std::f32::consts::TAU / 60.0 * 0.33 / (ratio * 3.7)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rbt_asks_at_any_speed_and_only_zero_holds() {
        let dt = 1.0 / 64.0;
        // moving forward at 20 m/s, any negative output starts the shift (no speed gate)
        let (g, t, tg) = rbt_step(4, 0.0, 0, 20.0, -0.01, 0.0, 0.3, dt);
        assert_eq!((g, tg), (1, 1));
        assert!(t > 0.0);
        // exactly 0 asks nothing
        assert_eq!(rbt_step(4, 0.0, 0, 20.0, 0.0, 0.0, 0.3, dt), (4, 0.0, 0));
        assert_eq!(rbt_step(0, 0.0, 1, 5.0, 0.0, 0.0, 0.3, dt), (0, 0.0, 1));
        // with the comparison dead zone 0.15, -0.1 asks nothing
        assert_eq!(rbt_step(4, 0.0, 0, 20.0, -0.1, 0.15, 0.3, dt), (4, 0.0, 0));
    }

    #[test]
    fn negative_throttle_drives_backwards_and_nothing_brakes() {
        assert_eq!(throttle(-0.8, 3, 1.0), 0.0, "forward gear: the negative half drives nothing");
        assert_eq!(throttle(0.7, 3, 1.0), 0.7);
        assert_eq!(throttle(-0.8, 0, 1.0), 0.8);
        assert_eq!(throttle(0.7, 0, 1.0), 0.0);
        assert_eq!(throttle(-0.8, 1, 1.0), 0.0, "neutral never drives");
        assert_eq!(throttle(-2.0, 0, 0.6), 0.6, "the cap holds");
    }

    /// Every change of direction passes through neutral for the full shift time, and a new
    /// shift cannot start before the current one ends (an output flipping sign every tick).
    #[test]
    fn no_direct_change_full_neutral_and_no_restart_mid_shift() {
        let dt = 1.0 / 64.0;
        let (mut g, mut t, mut tg) = (2u32, 0.0f32, 0u32);
        let mut neutral_run = 0;
        let mut runs = Vec::new();
        for k in 0..400 {
            let sp = if k % 2 == 0 { 0.6 } else { -0.6 };
            let before = g;
            (g, t, tg) = rbt_step(g, t, tg, 8.0, sp, 0.0, 0.3, dt);
            assert!(!(before >= 2 && g == 0) && !(before == 0 && g >= 2), "direct change at {k}");
            if g == 1 {
                neutral_run += 1;
            } else if neutral_run > 0 {
                runs.push(neutral_run);
                neutral_run = 0;
            }
        }
        assert!(!runs.is_empty() && runs.iter().all(|r| *r >= 19), "{runs:?}");
        let _ = tg;
    }

    #[test]
    fn wgsl_carries_the_same_rules_and_tables() {
        let ra = include_str!("../../gpu/race_action.wgsl");
        assert!(ra.contains("switch g { case 2u: {return 7.103;} case 3u: {return 11.341;} case 4u: {return 15.513;} default: {return 27.933;} }"));
        assert!(ra.contains("switch g { case 3u: {return 5.85;} case 4u: {return 9.34;} case 5u: {return 12.775;} default: {return 20.58;} }"));
        assert!(ra.contains("} else if (sp < p.hip_zero - p.rev_pedal) {"));
        assert!(ra.contains("if (sp > p.rev_pedal) {"));
        assert!(ra.contains("if (gear == 0u) { thr = rclamp(rmax(p.hip_zero - sp, 0.0), 0.0, throttle_cap); }"));
        assert_eq!(throttle(f32::NAN, 0, 1.0), 0.0, "F5: NaN drives nothing in reverse");
        assert_eq!(throttle(f32::NAN, 3, 1.0), 0.0);
        let pa = include_str!("../../gpu/physics_a.wgsl");
        assert!(pa.contains("case 2u:{return 9.5;}") && pa.contains("case 3u:{return 5.95;} case 4u:{return 4.35;} case 5u:{return 2.7;}") && pa.contains("default:{return 1.95;}"));
        assert_eq!(ROAD_RATIOS, [9.5, 5.95, 4.35, 2.7, 1.95]);
        assert_eq!(ROAD_UP, [7.103, 11.341, 15.513, 27.933]);
        assert_eq!(ROAD_DOWN, [5.85, 9.34, 12.775, 20.58]);
    }

    /// Review M3 (5th unreachable on the GPU survived every test): the exact WGSL shift and engage
    /// conditions are pinned and the host model of them reaches 5th (internal 6) and comes back.
    #[test]
    fn road_box_reaches_fifth_on_the_pinned_wgsl_conditions() {
        let ra = include_str!("../../gpu/race_action.wgsl");
        assert!(ra.contains("if (gear >= 2u && gear < teto && gear <= 5u && r.speed >= road_up(gear)) {"));
        assert!(ra.contains("} else if (gear > 2u && r.speed < road_down(gear)) {"));
        assert!(ra.contains("if (g < teto && g <= 5u && v >= road_up(g)) { g = g + 1u; }"));
        assert!(ra.contains("if ((p.honest & HONEST_ROAD_GEARBOX) != 0u && gear == 2u && gear_in <= 1u) {"));
        let mut g = 2u32;
        for k in 0..2000 {
            let v = k as f32 * 0.025; // 0 -> 50 m/s
            let r = road_request(g, v, ROAD_CEILING);
            g = (g as i32 + r) as u32;
        }
        assert_eq!(g, 6, "5th forward gear reached");
        assert_eq!(road_request(6, 30.0, ROAD_CEILING), 0, "5th is the top");
        assert_eq!(road_request(5, 27.0, ROAD_CEILING), 0, "4th holds to 100 km/h");
        assert_eq!(road_request(5, 27.94, ROAD_CEILING), 1);
        assert_eq!(road_request(6, 20.0, ROAD_CEILING), -1);
        // F3: re-engaging forward matches the speed
        assert_eq!(engage_gear(0.0, 6), 2);
        assert_eq!(engage_gear(16.7, 6), 5, "60 km/h is above 3rd's upshift (15.5 m/s): 4th forward = internal 5");
        assert_eq!(engage_gear(10.0, 6), 3);
        assert_eq!(engage_gear(40.0, 6), 6);
        assert_eq!(engage_gear(40.0, 4), 4, "ceiling holds");
    }

    #[test]
    fn road_ratios_match_the_owner_speeds() {
        let red: Vec<f32> = ROAD_RATIOS.iter().map(|r| speed_at(8500.0, *r) * 3.6).collect();
        // 3rd forward (index 2) tops out around 60 km/h, 4th about 100 at high rpm, 5th > 120
        assert!((60.0..70.0).contains(&red[2]), "{red:?}");
        assert!((100.0..110.0).contains(&red[3]), "{red:?}");
        assert!(red[4] > 130.0, "{red:?}");
        for k in 0..4 {
            let up = speed_at(8500.0 * ROAD_UP_FRACTION[k], ROAD_RATIOS[k]);
            assert!((up - ROAD_UP[k]).abs() < 0.01, "up {k}: {up}");
            let down = 0.70 * speed_at(8500.0, ROAD_RATIOS[k]);
            assert!((down - ROAD_DOWN[k]).abs() < 0.01, "down {k}: {down}");
            assert!(ROAD_DOWN[k] < ROAD_UP[k], "hysteresis");
        }
    }

    #[test]
    fn road_box_has_hysteresis_and_no_hunting() {
        // speed sweeps up and down slowly: each gear boundary is crossed once each way
        let mut g = 2u32;
        let mut shifts = 0;
        let mut v = 0.0f32;
        for k in 0..4000 {
            v = if k < 2000 { k as f32 * 0.02 } else { (4000 - k) as f32 * 0.02 };
            let r = road_request(g, v, ROAD_CEILING);
            if r != 0 {
                g = (g as i32 + r) as u32;
                shifts += 1;
            }
        }
        assert_eq!(shifts, 8, "4 up + 4 down");
        assert_eq!(g, 2);
        let _ = v;
        // a speed jittering around an upshift point shifts once
        let mut g = 3u32;
        let mut n = 0;
        for k in 0..200 {
            let v = ROAD_UP[1] + if k % 2 == 0 { 0.3 } else { -0.3 };
            let r = road_request(g, v, ROAD_CEILING);
            if r != 0 {
                g = (g as i32 + r) as u32;
                n += 1;
            }
        }
        assert_eq!(n, 1);
        assert_eq!(forward_gear(0), -1);
        assert_eq!(forward_gear(1), 0);
        assert_eq!(forward_gear(6), 5);
    }
}

/// junto-fix K4 (review 2): the speed forward re-engage uses: 0 when the car rolls backward
/// (vel·fwd < 0; it would otherwise pick a high forward gear), else `speed` (race_action.wgsl
/// `engage_speed`, same operations).
pub fn engage_speed(vel: [f32; 3], fwd: [f32; 3], speed: f32) -> f32 {
    let vl = vel[0] * fwd[0] + vel[2] * fwd[2];
    if vl < 0.0 { 0.0 } else { speed }
}

#[cfg(test)]
mod k4_tests {
    use super::*;

    #[test]
    fn k4_rolling_backward_re_engages_first() {
        // 15 m/s backward: 1st (internal 2), not 4th
        let v = engage_speed([0.0, 0.0, -15.0], [0.0, 0.0, 1.0], 15.0);
        assert_eq!(engage_gear(v, 6), 2);
        // the same speed forward keeps the F3 rule
        let v = engage_speed([0.0, 0.0, 15.0], [0.0, 0.0, 1.0], 15.0);
        assert_eq!(engage_gear(v, 6), 4);
    }
}
