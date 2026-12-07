//! carro (front "carro", 2026-12-07): an honest car body. Every switch is per scenario
//! (thread-local, `tl`), off by default; with all of them off nothing here runs.
//!
//! * C1 `--no-control-damage`: the hidden D4 damage (rpm excess, wall close) is gone and
//!   damage never scales throttle or steering.
//! * C2 `--steer-rate`, `--throttle-rate`, `--brake-rate` (units per second): the brain sets
//!   a TARGET, the actuator moves toward it at most `rate * dt` per tick.
//! * C3 `--single-pedal`: one pedal axis, `pedal = throttle - brake`; throttle and brake are
//!   never both pressed. The "brake ignored below 2 m/s" gate is removed.
//! * C4 `--impact-life-cost`, `--hole-life-cost`, `--no-life-regen`, `--damage-kills`,
//!   `--hole-physics`: hits and holes hurt permanently, damage >= 1 kills, holes skid,
//!   pull and drag the car.
//!
//! The pure functions below are the host reference of the WGSL in `race_action.wgsl`
//! (actuators), `race_body.wgsl` (life capacity) and `physics_b.wgsl` (hole side); the
//! shadow check compares them bit for bit.

use crate::statics::AtomicF32;
use std::sync::atomic::Ordering;

pub static NO_CONTROL_DAMAGE: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static SINGLE_PEDAL: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// Actuator rates, units of travel per second (0 = no limit).
pub static STEER_RATE: AtomicF32 = AtomicF32::new();
pub static THROTTLE_RATE: AtomicF32 = AtomicF32::new();
pub static BRAKE_RATE: AtomicF32 = AtomicF32::new();
/// Life (ticks) lost per kJ dissipated in a wall impact (0 = off).
pub static IMPACT_LIFE_COST: AtomicF32 = AtomicF32::new();
/// `--hole-life-cost F`: fraction of the life capacity lost per hole contact episode.
pub static HOLE_LIFE_SET: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static HOLE_LIFE_FRACTION: AtomicF32 = AtomicF32::new();
/// Hits (impact life cost, holes) also lower the life capacity: earned life can never
/// buy them back.
pub static NO_LIFE_REGEN: crate::tl::TlBool = crate::tl::TlBool::new(false);
/// Damage >= 1 sets life to 0 (also the D4 path).
pub static DAMAGE_KILLS: crate::tl::TlBool = crate::tl::TlBool::new(false);
pub static HOLE_PHYSICS: crate::tl::TlBool = crate::tl::TlBool::new(false);

/// `--honest-car` defaults (also printed at start-up).
pub const DEFAULT_STEER_RATE: f32 = 2.0;
pub const DEFAULT_THROTTLE_RATE: f32 = 5.0;
pub const DEFAULT_BRAKE_RATE: f32 = 6.67;
pub const DEFAULT_IMPACT_LIFE_COST: f32 = 4.0;

pub fn no_control_damage() -> bool {
    NO_CONTROL_DAMAGE.load(Ordering::Relaxed)
}
pub fn single_pedal() -> bool {
    SINGLE_PEDAL.load(Ordering::Relaxed)
}
pub fn no_life_regen() -> bool {
    NO_LIFE_REGEN.load(Ordering::Relaxed)
}
pub fn damage_kills() -> bool {
    DAMAGE_KILLS.load(Ordering::Relaxed)
}
pub fn hole_physics() -> bool {
    HOLE_PHYSICS.load(Ordering::Relaxed)
}
/// Life ticks per joule (`--impact-life-cost` is per kJ). 0 = off.
pub fn impact_life_per_j() -> f64 {
    IMPACT_LIFE_COST.load(Ordering::Relaxed) as f64 / 1000.0
}
/// Fraction of the life capacity one hole contact episode costs (today 1/3).
pub fn hole_life_fraction() -> f64 {
    if HOLE_LIFE_SET.load(Ordering::Relaxed) {
        HOLE_LIFE_FRACTION.load(Ordering::Relaxed) as f64
    } else {
        crate::survival::HOLE_DAMAGE_FRACTION
    }
}
/// Any actuator rate limit or the single pedal is on (the actuator stage runs).
pub fn actuators_on() -> bool {
    single_pedal()
        || STEER_RATE.load(Ordering::Relaxed) > 0.0
        || THROTTLE_RATE.load(Ordering::Relaxed) > 0.0
        || BRAKE_RATE.load(Ordering::Relaxed) > 0.0
}
/// The brain senses the applied throttle on ch120 (memory0, temporal slot 7) while the
/// actuator stage runs; applied steer (ch121) and brake (ch122) were already sensed.
pub fn pedal_sense_on() -> bool {
    actuators_on()
}
/// Any switch of this front is on (start-up line, conflict checks).
pub fn any_on() -> bool {
    no_control_damage()
        || actuators_on()
        || IMPACT_LIFE_COST.load(Ordering::Relaxed) > 0.0
        || HOLE_LIFE_SET.load(Ordering::Relaxed)
        || no_life_regen()
        || damage_kills()
        || hole_physics()
}

/// `RaceParams::honest` bits for this scenario (0 = historical path).
pub fn race_bits() -> u32 {
    use universe::gpu::race_action::{HONEST_ACTUATORS, HONEST_NO_DAMAGE, HONEST_SINGLE_PEDAL};
    (no_control_damage() as u32) * HONEST_NO_DAMAGE
        | (single_pedal() as u32) * HONEST_SINGLE_PEDAL
        | (actuators_on() as u32) * HONEST_ACTUATORS
}

/// Value of a numeric flag of this front: a finite number >= 0, else exit 2.
pub fn parse_value(name: &str, v: Option<&String>) -> f32 {
    match v.and_then(|v| v.parse::<f32>().ok()) {
        Some(v) if v >= 0.0 && v.is_finite() => v,
        _ => {
            eprintln!("ERROR {name} needs a finite number >= 0");
            crate::batch::exit(2)
        }
    }
}

/// Travel used when a rate is 0 (no limit): every actuator range is at most 2 wide, so a
/// step of 4 always lands exactly on the target (no infinity reaches the GPU uniform).
pub const NO_LIMIT_STEP: f32 = 4.0;
/// Per-tick travel of one actuator: `rate * dt` (f32), [`NO_LIMIT_STEP`] when the rate is 0.
pub fn step_of(rate: f32, dt: f32) -> f32 {
    if rate > 0.0 { rate * dt } else { NO_LIMIT_STEP }
}
/// (throttle, steer, brake) steps for this tick.
pub fn steps(dt: f32) -> [f32; 3] {
    [
        step_of(THROTTLE_RATE.load(Ordering::Relaxed), dt),
        step_of(STEER_RATE.load(Ordering::Relaxed), dt),
        step_of(BRAKE_RATE.load(Ordering::Relaxed), dt),
    ]
}

/// WGSL `rmax` (race_action.wgsl): a NaN operand is dropped, otherwise `b > a ? b : a`.
/// Written out because `f32::max` leaves the sign of `max(-0.0, 0.0)` unspecified and the
/// GPU keeps `a` (measured: -0.0 vs +0.0 broke the shadow check).
pub fn rmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if b > a { b } else { a }
}
/// WGSL `rmin`.
pub fn rmin(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if b < a { b } else { a }
}

/// Moves `cur` toward `tgt` by at most `step` (WGSL `toward`, same comparisons).
pub fn toward(cur: f32, tgt: f32, step: f32) -> f32 {
    if tgt > cur { rmin(cur + step, tgt) } else { rmax(cur - step, tgt) }
}

/// C3: one pedal axis. Returns the (throttle, brake) targets: only one is non-zero.
pub fn single_pedal_targets(thr: f32, brake: f32) -> (f32, f32) {
    let pedal = thr - brake;
    (rmax(pedal, 0.0), rmax(0.0 - pedal, 0.0))
}

/// C2 (+C3): one tick of the actuators. `prev` and the result are (throttle, steer, brake)
/// as the physics receives them; `tgt` is the command after the C3 arbitration.
/// With the single pedal the foot is on one side of the axis: while the brake pedal is
/// still pressed (or the throttle is released and braking is asked) only the brake moves,
/// otherwise only the throttle moves. Crossing from one pedal to the other therefore
/// passes through zero (at most one tick with both at 0).
pub fn actuate(prev: [f32; 3], tgt: [f32; 3], step: [f32; 3], single: bool) -> [f32; 3] {
    let steer = toward(prev[1], tgt[1], step[1]);
    let (thr, brk) = if single {
        if prev[2] > 0.0 || (prev[0] <= 0.0 && tgt[2] > 0.0) {
            (0.0, toward(prev[2], tgt[2], step[2]))
        } else {
            (toward(prev[0], tgt[0], step[0]), 0.0)
        }
    } else {
        (toward(prev[0], tgt[0], step[0]), toward(prev[2], tgt[2], step[2]))
    };
    [thr, steer, brk]
}

/// `BodyParams::honest_life` bits for this scenario (0 = historical path).
pub fn life_bits() -> u32 {
    use universe::gpu::race_action::{HONEST_CAP_LOSS, HONEST_DAMAGE_KILLS};
    (no_life_regen() as u32) * HONEST_CAP_LOSS | (damage_kills() as u32) * HONEST_DAMAGE_KILLS
}

/// `--impact-life-cost` (host reference of `race_body.wgsl` race_post): life lost for an
/// impact that dissipated `energy_j`; with `--no-life-regen` the capacity drops as much.
pub fn impact_life(energy_j: f32, life: &mut f64, cap_loss: &mut f64) {
    let k = impact_life_per_j();
    if k > 0.0 && energy_j > 0.0 && *life > 0.0 {
        let cost = energy_j as f64 * k;
        *life = (*life - cost).max(0.0);
        if no_life_regen() {
            *cap_loss += cost;
        }
    }
}

/// Hole contact (`survival::apply_hole_contact`, whose cost is `capacity * fraction`);
/// with `--no-life-regen` the capacity drops by the same amount, for good.
pub fn hole_contact(
    life: &mut f64,
    cooldown: &mut u32,
    on_hole: bool,
    capacity: f64,
    cap_loss: &mut f64,
) -> bool {
    let hit = crate::survival::apply_hole_contact(life, cooldown, on_hole, capacity);
    if hit && no_life_regen() {
        *cap_loss += capacity.max(1.0) * hole_life_fraction();
    }
    hit
}

/// Life capacity after permanent losses (`--no-life-regen`): `cap - loss`, floored at 0.
pub fn effective_capacity(cap: f64, loss: f64) -> f64 {
    if no_life_regen() { (cap - loss).max(0.0) } else { cap }
}

// `--hole-physics` constants (WGSL `physics_b.wgsl`, same values; the physics kernels have
// no host mirror, so a unit test pins the WGSL text to these and to `hole_side`).
/// `--hole-physics` constants (WGSL `physics_b.wgsl`, same values).
/// Grip multiplier while the car centre is over a hole cell (skid).
#[cfg_attr(not(test), allow(dead_code))]
pub const HOLE_GRIP: f32 = 0.4;
/// Horizontal drag `a = -k v` (1/s): 4 m/s^2 at 20 m/s.
#[cfg_attr(not(test), allow(dead_code))]
pub const HOLE_DRAG: f32 = 0.2;
/// Yaw angular acceleration toward the hole's side (rad/s^2), while over the hole.
#[cfg_attr(not(test), allow(dead_code))]
pub const HOLE_YAW_ACC: f32 = 1.0;
/// Front wheel angle pulled toward the hole's side (rad, ~2.9 deg), while over the hole.
#[cfg_attr(not(test), allow(dead_code))]
pub const HOLE_STEER_PULL: f32 = 0.05;

/// Deterministic side (+1 / -1) of the hole pull, from the hole cell and the car slot
/// (WGSL `hole_side`, same integer hash, no RNG).
#[cfg_attr(not(test), allow(dead_code))]
pub fn hole_side(cell_x: i32, cell_z: i32, being: u32) -> f32 {
    let h = (cell_x as u32).wrapping_mul(73_856_093)
        ^ (cell_z as u32).wrapping_mul(19_349_663)
        ^ being.wrapping_mul(83_492_791);
    if (h >> 7) & 1 == 1 { 1.0 } else { -1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toward_moves_at_most_one_step_and_lands_on_target() {
        assert_eq!(toward(0.0, 1.0, 0.25), 0.25);
        assert_eq!(toward(0.9, 1.0, 0.25), 1.0);
        assert_eq!(toward(0.0, -1.0, 0.25), -0.25);
        assert_eq!(toward(-0.9, -1.0, 0.25), -1.0);
        assert_eq!(toward(0.3, 0.3, 0.25), 0.3);
        assert_eq!(toward(0.3, -0.7, NO_LIMIT_STEP), -0.7);
        assert_eq!(toward(-1.0, 1.0, NO_LIMIT_STEP), 1.0);
        assert_eq!(toward(0.3, f32::NAN, 0.25), 0.3f32 - 0.25f32);
    }

    #[test]
    fn steering_lock_to_lock_takes_one_second_at_rate_two() {
        let s = step_of(2.0, 1.0 / 64.0);
        assert_eq!(s, 0.03125);
        let mut x = -1.0f32;
        let mut ticks = 0;
        while x < 1.0 {
            let nx = toward(x, 1.0, s);
            assert!(nx - x <= s);
            x = nx;
            ticks += 1;
        }
        assert_eq!(ticks, 64);
    }

    #[test]
    fn single_pedal_never_presses_both() {
        assert_eq!(single_pedal_targets(0.9, 0.3), (0.9f32 - 0.3f32, 0.0));
        assert_eq!(single_pedal_targets(0.2, 0.7).0, 0.0);
        assert!((single_pedal_targets(0.2, 0.7).1 - 0.5).abs() < 1e-6);
        let step = [step_of(5.0, 1.0 / 64.0), step_of(2.0, 1.0 / 64.0), step_of(6.67, 1.0 / 64.0)];
        let mut s = [0.0f32, 0.0, 0.0];
        let mut seed = 12345u32;
        for _ in 0..200_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let a = (seed >> 8) as f32 / 16_777_216.0;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let b = (seed >> 8) as f32 / 16_777_216.0;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let c = (seed >> 8) as f32 / 8_388_608.0 - 1.0;
            let (t, k) = single_pedal_targets(a, b);
            let n = actuate(s, [t, c, k], step, true);
            assert!(!(n[0] > 0.0 && n[2] > 0.0), "both pedals {n:?}");
            assert!((n[0] - s[0]).abs() <= step[0] + f32::EPSILON);
            assert!((n[1] - s[1]).abs() <= step[1] + f32::EPSILON);
            assert!((n[2] - s[2]).abs() <= step[2] + f32::EPSILON);
            s = n;
        }
    }

    #[test]
    fn pedal_crossing_passes_through_zero() {
        let step = [0.078125, 0.03125, 0.1];
        // braking 0.15 → throttle asked: brake releases first, throttle waits.
        let a = actuate([0.0, 0.0, 0.15], [0.6, 0.0, 0.0], step, true);
        assert_eq!(a[0], 0.0);
        assert!((a[2] - 0.05).abs() < 1e-7);
        let b = actuate(a, [0.6, 0.0, 0.0], step, true);
        assert_eq!(b, [0.0, 0.0, 0.0]);
        let c = actuate(b, [0.6, 0.0, 0.0], step, true);
        assert_eq!(c, [0.078125, 0.0, 0.0]);
    }

    #[test]
    fn hole_side_is_deterministic_and_balanced() {
        let mut plus = 0;
        for x in 0..40 {
            for z in 0..40 {
                let s = hole_side(x, z, 3);
                assert_eq!(s, hole_side(x, z, 3));
                assert!(s == 1.0 || s == -1.0);
                plus += (s > 0.0) as i32;
            }
        }
        assert!((600..1000).contains(&plus), "{plus}");
    }

    #[test]
    fn wgsl_hole_physics_matches_the_host_constants() {
        let w = include_str!("../../gpu/physics_b.wgsl");
        for (name, v) in [
            ("HOLE_GRIP", HOLE_GRIP),
            ("HOLE_DRAG", HOLE_DRAG),
            ("HOLE_YAW_ACC", HOLE_YAW_ACC),
            ("HOLE_STEER_PULL", HOLE_STEER_PULL),
        ] {
            let pre = format!("const {name}: f32 = ");
            let line = w.lines().find(|l| l.starts_with(&pre)).unwrap_or_else(|| panic!("{name}"));
            let val: f32 = line[pre.len()..].split(';').next().unwrap().trim().parse().unwrap();
            assert_eq!(val, v, "{name}");
        }
        assert!(w.contains("let h = (u32(x) * 73856093u) ^ (u32(z) * 19349663u) ^ (being * 83492791u);"));
        assert!(w.contains("return select(-1.0, 1.0, ((h >> 7u) & 1u) == 1u);"));
        assert!(w.contains("if (grid[u32(z * n + x)] != 3u) { return 0.0; }"));
    }

    #[test]
    fn wgsl_actuator_matches_the_host_rule() {
        let w = include_str!("../../gpu/race_action.wgsl");
        assert!(w.contains("if (tgt > cur) { return rmin(cur + step, tgt); }"));
        assert!(w.contains("return rmax(cur - step, tgt);"));
        assert!(w.contains("if (prev_brk > 0.0 || (prev_thr <= 0.0 && t_brk > 0.0)) {"));
    }

    #[test]
    fn hole_contact_lowers_the_capacity_only_with_no_regen() {
        let (mut life, mut cd, mut loss) = (3000.0, 0u32, 0.0);
        assert!(hole_contact(&mut life, &mut cd, true, 3840.0, &mut loss));
        assert!((life - 1720.0).abs() < 1e-9);
        assert_eq!(loss, 0.0);
        NO_LIFE_REGEN.store(true, Ordering::Relaxed);
        let (mut life, mut cd, mut loss) = (3000.0, 0u32, 0.0);
        assert!(hole_contact(&mut life, &mut cd, true, 3840.0, &mut loss));
        assert!((loss - 1280.0).abs() < 1e-9);
        assert!((effective_capacity(3840.0, loss) - 2560.0).abs() < 1e-9);
        IMPACT_LIFE_COST.store(4.0, Ordering::Relaxed);
        let mut l2 = 2000.0;
        impact_life(250_000.0, &mut l2, &mut loss);
        assert_eq!(l2, 1000.0);
        assert!((loss - 2280.0).abs() < 1e-9);
        NO_LIFE_REGEN.store(false, Ordering::Relaxed);
        IMPACT_LIFE_COST.store(0.0, Ordering::Relaxed);
    }
}
