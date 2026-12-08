//! Steering helpers of the gauntlet growth engine: Dubins closing words, connector
//! lengths, shuffling and the return-phase piece choice.

use std::f32::consts::TAU;

use bevy::math::Vec2;

use super::super::super::Kind;
use super::super::coin;
use crate::pista_gen::Rng;

/// CSC Dubins words from (p0, th0) to (p1, th1): (signed first turn, line, signed second
/// turn), radians, positive = left.
pub(super) fn dubins(p0: Vec2, th0: f32, p1: Vec2, th1: f32, r: f32) -> Vec<(f32, f32, f32)> {
    let left = |t: f32| Vec2::new(-t.sin(), t.cos());
    let pos = |x: f32| x.rem_euclid(TAU);
    let ang = |v: Vec2| v.y.atan2(v.x);
    let mut out = Vec::new();
    let v = (p1 + left(th1) * r) - (p0 + left(th0) * r); // LSL
    out.push((pos(ang(v) - th0), v.length(), pos(th1 - ang(v))));
    let v = (p1 - left(th1) * r) - (p0 - left(th0) * r); // RSR
    out.push((-pos(th0 - ang(v)), v.length(), -pos(ang(v) - th1)));
    let v = (p1 - left(th1) * r) - (p0 + left(th0) * r); // LSR
    if v.length() >= 2.0 * r {
        let l = (v.length_squared() - 4.0 * r * r).sqrt();
        let phi = ang(v) + (2.0 * r).atan2(l);
        out.push((pos(phi - th0), l, -pos(phi - th1)));
    }
    let v = (p1 + left(th1) * r) - (p0 - left(th0) * r); // RSL
    if v.length() >= 2.0 * r {
        let l = (v.length_squared() - 4.0 * r * r).sqrt();
        let phi = ang(v) - (2.0 * r).atan2(l);
        out.push((-pos(th0 - phi), l, pos(th1 - phi)));
    }
    out
}

pub(super) fn connector(rng: &mut Rng) -> f32 {
    let u = rng.proximo();
    if u < 0.2 {
        0.0
    } else if u < 0.7 {
        rng.faixa(4.0, 12.0)
    } else {
        rng.faixa(12.0, 30.0)
    }
}

pub(super) fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = (rng.proximo() * (i + 1) as f32) as usize % (i + 1);
        v.swap(i, j);
    }
}

/// Return-phase candidates: types whose turn can cut the heading error `e` (radians).
pub(super) fn return_candidates(e: f32, rng: &mut Rng) -> Vec<(Kind, f32, Option<f32>)> {
    let ed = e.abs().to_degrees();
    let hand = if e > 0.0 { 1.0 } else if e < 0.0 { -1.0 } else { coin(rng) };
    let mut v: Vec<(Kind, f32, Option<f32>)> = if ed < 20.0 {
        vec![(Kind::Straight, 1.0, None), (Kind::SChain, coin(rng), None), (Kind::Chicane, coin(rng), None), (Kind::Kink, hand, Some(ed))]
    } else if ed < 60.0 {
        vec![(Kind::Sweeper, hand, Some(ed)), (Kind::Kink, hand, Some(ed)), (Kind::SChain, hand, None), (Kind::DecRadius, hand, Some(ed))]
    } else if ed < 130.0 {
        vec![(Kind::L, hand, Some(ed)), (Kind::Sweeper, hand, Some(ed)), (Kind::DecRadius, hand, Some(ed)), (Kind::IncRadius, hand, Some(ed))]
    } else {
        vec![(Kind::U, hand, None), (Kind::V, hand, Some(ed)), (Kind::DecRadius, hand, Some(ed)), (Kind::IncRadius, hand, Some(ed)), (Kind::L, hand, Some(ed))]
    };
    shuffle(&mut v, rng);
    v
}

