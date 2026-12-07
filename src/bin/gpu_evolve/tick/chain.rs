//! GPU post-tick chain, host side: `shadow_chain` recomputes the former main.rs chain on the host
//! for one car of one fused tick and compares it bit for bit with the GPU result (under
//! `--shadow-host-check`). Moved verbatim from `main.rs` (modsplit step 9).

#[allow(unused_imports)]
use crate::*;

/// gputick S4b (review M1): the main.rs post-tick chain recomputed on the host, on copies,
/// for one car of one fused tick, compared bit for bit with the GPU result (`c`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn shadow_chain(
    ctx: &GpuCtx,
    world: &universe::world::VoxelWorld,
    portais: &[f32],
    c: &context::ChainOut,
    i: usize,
    tick: usize,
    ld: f32,
    prog_prev: f32,
    prog_acum: f64,
    best: f64,
    checkpoint: u32,
    voltas: u32,
    state: &types::BeingState,
    life_capacity: f64,
) {
    use context::shadow_eq;
    use universe::gpu::race_action::{BODY_HOLE, BODY_LAP, BODY_SECTOR};
    let b = c.body[i];
    let p1 = state.phys.pos;
    let cur = world.get_track_progress(p1[0], p1[2]);
    let mut d = cur - prog_prev;
    if d < -ld * 0.5 {
        d += ld;
    } else if d > ld * 0.5 {
        d -= ld;
    }
    let avanco = d.clamp(-ld * 0.1, ld * 0.1);
    let pa = prog_acum + avanco as f64;
    shadow_eq(tick, i, "progress", u64::from(b.cur.to_bits()), u64::from(cur.to_bits()));
    shadow_eq(tick, i, "avanco", u64::from(b.avanco.to_bits()), u64::from(avanco.to_bits()));
    shadow_eq(tick, i, "prog_acum", c.prog_acum[i].to_bits(), pa.to_bits());
    let mut life = state.life_left;
    let mut cd = state.hole_cooldown_ticks;
    let mut probe = state.clone();
    let (vox, _) = joy_update(ctx, &mut probe);
    let hole = survival::apply_hole_contact(&mut life, &mut cd, vox == 3, life_capacity);
    shadow_eq(tick, i, "hole_hit", u64::from(b.flags & BODY_HOLE != 0), u64::from(hole));
    shadow_eq(tick, i, "hole_cooldown", u64::from(b.hole_cooldown), u64::from(cd));
    let (setor, total) = if PORTAL_CURVA.load(Ordering::Relaxed) {
        (
            portais.iter().filter(|&&p| cur >= p).count().saturating_sub(1) as u32,
            portais.len() as u32,
        )
    } else {
        (sector_of(cur, ld), N_CHECKPOINTS)
    };
    let mut cp = checkpoint;
    let mut v = voltas;
    let mut fuel = state.fuel;
    let (mut sector, mut lap) = (false, false);
    if setor == cp % total.max(1) {
        cp += 1;
        sector = true;
        if cp % total.max(1) == 0 {
            v += 1;
            lap = true;
            if v % REFUEL_LAPS.load(Ordering::Relaxed) == 0 {
                fuel = state.fuel_capacity;
            }
        }
    }
    shadow_eq(tick, i, "sector_event", u64::from(b.flags & BODY_SECTOR != 0), u64::from(sector));
    if sector {
        shadow_eq(tick, i, "sector_index", u64::from(b.setor), u64::from(setor));
    }
    shadow_eq(tick, i, "lap_event", u64::from(b.flags & BODY_LAP != 0), u64::from(lap));
    shadow_eq(tick, i, "checkpoint", u64::from(b.checkpoint), u64::from(cp));
    shadow_eq(tick, i, "laps", u64::from(b.voltas), u64::from(v));
    let mut best2 = best;
    let ganho = LIFE_EARN.load(Ordering::Relaxed);
    if ganho > 0.0 {
        let earned = survival::life_gain_from_new_progress(pa, &mut best2, ganho as f64);
        life = (life + earned).min(life_cap() as f64);
    }
    shadow_eq(tick, i, "best_progress", c.best[i].to_bits(), best2.to_bits());
    shadow_eq(tick, i, "life_after_chain", c.life[i].to_bits(), life.to_bits());
    shadow_eq(tick, i, "fuel_after_chain", c.fuel[i].to_bits(), fuel.to_bits());
}
