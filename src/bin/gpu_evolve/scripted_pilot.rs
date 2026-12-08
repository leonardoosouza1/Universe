//! `--scripted-pilot NAME[:k=v,...]` — DIAGNOSTIC INSTRUMENT, never a driving aid.
//!
//! Positive control of the honest car: a hand-written rule replaces the brain's motor
//! outputs (throttle, steer, brake and the manual-reverse command) on every live car.
//! The rule's ONLY input is the 192-byte sensory wave the brain receives that tick
//! ([`step`] takes `&[i8; WAVE]`, its own parameters and its own memory, which is built
//! only from earlier waves and its own earlier outputs). It has no access to the track
//! polyline, positions or physics state. Its four numbers are written where the brain's
//! raw intents are (`intents[i][0..3]` and `intents[i][MANUAL_REVERSE_INTENT]`), so they
//! go through the same honest-car chain as the brain's: linear head, two pedals, brake to
//! zero, actuator rate limits, the manual-reverse rule and the automatic gearbox.
//!
//! The run is refused with evolution (`--gens` > 1) and needs `--forward-fan` and
//! `--manual-reverse` (the channels the rule reads). Off = nothing here runs.
//!
//! Parameters: `name:key=value,key=value`; a value may be a list `a|b|c`, then car `i`
//! takes element `i % len` (a sweep inside one run).
//!
//! Wave channels read (gpu::vision, gpu::perception):
//! fan 144..159 at (-45 + 6k) deg, centre 125 (0 deg), side 92 (-67.5) / 93 (+67.5),
//! rear 61 (180) / 62 (-150) / 63 (+150), 89 reverse state, 91 signed speed (4 codes per
//! m/s), 56..59 material at 0/3/8/20 m straight ahead (hole = -127).

use std::collections::BTreeMap;
use std::io::Write;

pub const WAVE: usize = 192;
const FAN0: usize = 144;
const CH_CENTRE: usize = 125;
const CH_SIDE_L: usize = 92;
const CH_SIDE_R: usize = 93;
const CH_REAR: usize = 61;
const CH_DIR: usize = 89;
const CH_SPEED: usize = 91;
const CH_MAT: usize = 56;
const FAN_H: f32 = 150.0;
const REAR_H: f32 = 40.0;

/// Distance (m) of a log code (the centre of the code's bin; 127 = at or past `h`).
pub fn code_dist(code: i8, h: f32) -> f32 {
    let k = code.max(0) as f32;
    if k >= 127.0 {
        return h;
    }
    let l = (1.0 + h * 0.5).ln();
    2.0 * ((k * l / 127.0).exp() - 1.0)
}

/// What the rule reads, decoded from the wave (nothing else).
#[derive(Clone, Copy, Debug, Default)]
pub struct Sense {
    pub fan: [f32; 16],
    pub centre: f32,
    pub side_l: f32,
    pub side_r: f32,
    pub rear: [f32; 3],
    pub v: f32,
    pub dir: i8,
    pub mat: [i8; 4],
    /// Applied pedals as sensed (ch120 throttle, ch122 brake), one tick late.
    pub thr_app: f32,
    pub brk_app: f32,
}

pub fn decode(w: &[i8; WAVE]) -> Sense {
    let mut fan = [0.0f32; 16];
    for (k, f) in fan.iter_mut().enumerate() {
        *f = code_dist(w[FAN0 + k], FAN_H);
    }
    Sense {
        fan,
        centre: code_dist(w[CH_CENTRE], FAN_H),
        side_l: code_dist(w[CH_SIDE_L], FAN_H),
        side_r: code_dist(w[CH_SIDE_R], FAN_H),
        rear: [
            code_dist(w[CH_REAR], REAR_H),
            code_dist(w[CH_REAR + 1], REAR_H),
            code_dist(w[CH_REAR + 2], REAR_H),
        ],
        v: w[CH_SPEED] as f32 / 4.0,
        dir: w[CH_DIR],
        mat: [w[CH_MAT], w[CH_MAT + 1], w[CH_MAT + 2], w[CH_MAT + 3]],
        thr_app: w[120].max(0) as f32 / 127.0,
        brk_app: w[122].max(0) as f32 / 127.0,
    }
}

fn fan_angle(k: usize) -> f32 {
    (-45.0 + 6.0 * k as f32).to_radians()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// P1: target speed from the free distance ahead, steer to the open gap.
    Cautious,
    /// P2: P1 plus a reverse manoeuvre when stuck.
    Recover,
    /// P3: negative control, throttle 1 always, P1 steering, never brakes.
    Full,
    /// Constant-command / speed-hold probe for car measurements.
    Probe,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub kind: Kind,
    pub name: String,
    pub params: BTreeMap<String, Vec<f32>>,
}

impl Spec {
    pub fn parse(s: &str) -> Result<Spec, String> {
        let (name, rest) = match s.split_once(':') {
            Some((a, b)) => (a, b),
            None => (s, ""),
        };
        let kind = match name {
            "cautious" | "p1" => Kind::Cautious,
            "recover" | "p2" => Kind::Recover,
            "full" | "p3" => Kind::Full,
            "probe" => Kind::Probe,
            _ => return Err(format!("unknown scripted pilot '{name}' (cautious|recover|full|probe)")),
        };
        let mut params = BTreeMap::new();
        for kv in rest.split(',').filter(|x| !x.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("bad parameter '{kv}' (key=value)"))?;
            if !KNOWN.contains(&k) {
                return Err(format!("unknown scripted-pilot parameter '{k}'; known: {}", KNOWN.join(",")));
            }
            let vals: Result<Vec<f32>, _> = v.split('|').map(|x| x.parse::<f32>()).collect();
            let vals = vals.map_err(|_| format!("bad value in '{kv}'"))?;
            if vals.is_empty() || vals.iter().any(|x| !x.is_finite()) {
                return Err(format!("bad value in '{kv}'"));
            }
            params.insert(k.to_string(), vals);
        }
        Ok(Spec { kind, name: name.to_string(), params })
    }

    fn get(&self, car: usize, k: &str, default: f32) -> f32 {
        self.params.get(k).map(|v| v[car % v.len()]).unwrap_or(default)
    }

    pub fn params_for(&self, car: usize) -> Params {
        let d = Params::default();
        Params {
            ab: self.get(car, "ab", d.ab),
            margin: self.get(car, "margin", d.margin),
            vmax: self.get(car, "vmax", d.vmax),
            vmin: self.get(car, "vmin", d.vmin),
            alat: self.get(car, "alat", d.alat),
            kp: self.get(car, "kp", d.kp),
            ff: self.get(car, "ff", d.ff),
            kb: self.get(car, "kb", d.kb),
            hyst: self.get(car, "hyst", d.hyst),
            ks: self.get(car, "ks", d.ks),
            kc: self.get(car, "kc", d.kc),
            ssign: self.get(car, "ssign", d.ssign),
            gapfrac: self.get(car, "gapfrac", d.gapfrac),
            look: self.get(car, "look", d.look),
            stuck_t: self.get(car, "stuck_t", d.stuck_t),
            back_t: self.get(car, "back_t", d.back_t),
            back_thr: self.get(car, "back_thr", d.back_thr),
            v: self.get(car, "v", d.v),
            thr: self.get(car, "thr", d.thr),
            hold: self.get(car, "hold", d.hold),
            act: self.get(car, "act", d.act),
            lock: self.get(car, "lock", d.lock),
            hole: self.get(car, "hole", d.hole),
            half: self.get(car, "half", d.half),
        }
    }
}

const KNOWN: &[&str] = &[
    "ab", "margin", "vmax", "vmin", "alat", "kp", "ff", "kb", "hyst", "ks", "kc", "ssign",
    "gapfrac", "look", "stuck_t", "back_t", "back_thr", "v", "thr", "hold", "act", "lock", "hole", "half",
];

/// Rule parameters (one car). Units: m, m/s, m/s^2, s; commands in [-1, 1].
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Braking deceleration the rule plans with (m/s^2).
    pub ab: f32,
    /// Distance kept to the first obstacle ahead when stopped (m).
    pub margin: f32,
    pub vmax: f32,
    pub vmin: f32,
    /// Lateral acceleration the rule plans corners with (m/s^2).
    pub alat: f32,
    /// Throttle per m/s below the target, and feed-forward throttle per m/s of target.
    pub kp: f32,
    pub ff: f32,
    /// Brake per m/s above target + hysteresis (m/s).
    pub kb: f32,
    pub hyst: f32,
    /// Steering gain per radian of aim angle, centring gain, steering sign.
    pub ks: f32,
    pub kc: f32,
    pub ssign: f32,
    /// Rays within this fraction of the longest one form the open gap.
    pub gapfrac: f32,
    /// Lookahead cap for the corner radius estimate (m).
    pub look: f32,
    /// P2: seconds stuck before the manoeuvre; seconds of backing; reverse throttle.
    pub stuck_t: f32,
    pub back_t: f32,
    pub back_thr: f32,
    /// Probe: target speed (0 = fixed throttle `thr`), hold seconds, action
    /// (0 none, 1 full brake, 2 steering `lock` at held speed, 3 coast).
    pub v: f32,
    pub thr: f32,
    pub hold: f32,
    pub act: f32,
    pub lock: f32,
    /// 1 = slow down when ch57/58 shows a hole straight ahead (P1/P2).
    pub hole: f32,
    /// Half-width of the straight corridor that counts as "the way ahead" (m).
    pub half: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            ab: 9.0,
            margin: 5.0,
            vmax: 22.0,
            vmin: 3.0,
            alat: 7.0,
            kp: 0.4,
            ff: 0.02,
            kb: 0.5,
            hyst: 0.5,
            ks: 1.5,
            kc: 0.3,
            ssign: -1.0,
            gapfrac: 0.85,
            look: 40.0,
            stuck_t: 1.5,
            back_t: 1.5,
            back_thr: 0.5,
            v: 0.0,
            thr: 0.0,
            hold: 2.0,
            act: 0.0,
            lock: 1.0,
            hole: 0.0,
            half: 1.3,
        }
    }
}

/// Rule memory (one car): only earlier waves and the rule's own outputs feed it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mem {
    pub mode: u8,
    pub t_mode: f32,
    pub t_stuck: f32,
    pub side: f32,
    pub manoeuvres: u32,
    pub phase_t: f32,
    pub last_thr: f32,
}

/// One tick of the rule. Out: [throttle, steer, brake, reverse] raw intents, plus the
/// rule's internal numbers for the log (free distance, target speed, aim angle).
#[derive(Clone, Copy, Debug, Default)]
pub struct Out {
    pub cmd: [f32; 4],
    pub free: f32,
    pub vt: f32,
    pub aim: f32,
    pub mode: u8,
}

pub const MODE_DRIVE: u8 = 0;
pub const MODE_STOP: u8 = 1;
pub const MODE_ENGAGE: u8 = 2;
pub const MODE_BACK: u8 = 3;
pub const MODE_STOP2: u8 = 4;
pub const MODE_RELEASE: u8 = 5;
pub const MODE_PROBE_ACT: u8 = 8;

const DT: f32 = 1.0 / 64.0;
const REV_ON: f32 = 1.0;
const REV_OFF: f32 = -1.0;

/// Free distance in a straight corridor of half-width 1.3 m, the open-gap angle and
/// a lookahead distance along it.
fn geometry(s: &Sense, p: &Params) -> (f32, f32, f32) {
    let half = p.half;
    let mut free = s.centre;
    for k in 0..16 {
        let a = fan_angle(k);
        let lat = s.fan[k] * a.sin().abs();
        if lat <= half {
            free = free.min(s.fan[k] * a.cos());
        }
    }
    // Conservative smoothing: a ray only counts as open as its neighbours.
    let mut sm = [0.0f32; 17];
    // index 16 = the centre ray placed between fan 7 and 8 (both at +-3 deg).
    for k in 0..16 {
        let lo = if k > 0 { s.fan[k - 1] } else { s.fan[k] };
        let hi = if k < 15 { s.fan[k + 1] } else { s.fan[k] };
        sm[k] = s.fan[k].min(lo).min(hi);
    }
    sm[16] = s.centre.min(s.fan[7]).min(s.fan[8]);
    let best = sm.iter().cloned().fold(0.0f32, f32::max);
    let thr = best * p.gapfrac;
    let (mut sum_a, mut sum_w) = (0.0f32, 0.0f32);
    for k in 0..17 {
        if sm[k] >= thr {
            let a = if k == 16 { 0.0 } else { fan_angle(k) };
            sum_a += a;
            sum_w += 1.0;
        }
    }
    let aim = if sum_w > 0.0 { sum_a / sum_w } else { 0.0 };
    let look = best.min(p.look).max(1.0);
    (free, aim, look)
}

/// Steering toward the open gap plus side-wall centring (P1/P2/P3 share it).
fn steer_rule(s: &Sense, p: &Params, aim: f32) -> f32 {
    let c = (s.side_r - s.side_l) / (s.side_r + s.side_l).max(1.0);
    (p.ssign * (p.ks * aim + p.kc * c)).clamp(-1.0, 1.0)
}

/// Target speed: stop within the free distance, and corner within `alat`.
fn target_speed(p: &Params, free: f32, aim: f32, look: f32) -> f32 {
    let room = (free - p.margin).max(0.0);
    let v_stop = (2.0 * p.ab * room).sqrt();
    let sa = aim.abs().sin();
    let v_corner = if sa > 1e-3 { (p.alat * look / (2.0 * sa)).sqrt() } else { f32::INFINITY };
    let v = v_stop.min(v_corner).min(p.vmax);
    // The crawl floor only applies with room ahead: never push into a wall.
    if room > 2.0 { v.max(p.vmin) } else { v }
}

/// Two pedals, never pressed together: a pedal is only pressed once the other one is
/// sensed released (ch120 / ch122), so the rate limits never overlap them.
fn speed_pedals(p: &Params, s: &Sense, v: f32, vt: f32) -> (f32, f32) {
    if v > vt + p.hyst {
        let b = (p.kb * (v - vt)).clamp(0.0, 1.0);
        if s.thr_app > 0.01 { (-1.0, -1.0) } else { (-1.0, b) }
    } else {
        let t = (p.ff * vt + p.kp * (vt - v)).clamp(0.0, 1.0);
        if s.brk_app > 0.01 { (-1.0, -1.0) } else { (t, -1.0) }
    }
}

/// THE RULE. Inputs: this tick's wave (the 192 bytes the brain receives), the rule's
/// parameters and memory. Nothing else.
pub fn step(kind: Kind, p: &Params, m: &mut Mem, wave: &[i8; WAVE]) -> Out {
    let s = decode(wave);
    let (free, aim, look) = geometry(&s, p);
    let steer = steer_rule(&s, p, aim);
    let mut vt = target_speed(p, free, aim, look);
    if p.hole > 0.0 && (s.mat[1] == -127 || s.mat[2] == -127) {
        vt = vt.min(p.vmin);
    }
    let v = s.v;
    let mut out = Out { free, vt, aim, mode: m.mode, ..Out::default() };
    match kind {
        Kind::Full => {
            out.cmd = [1.0, steer, -1.0, REV_OFF];
        }
        Kind::Cautious => {
            let (t, b) = speed_pedals(p, &s, v, vt);
            out.cmd = [t, steer, b, REV_OFF];
        }
        Kind::Recover => {
            m.t_mode += DT;
            match m.mode {
                MODE_DRIVE => {
                    let (t, b) = speed_pedals(p, &s, v, vt);
                    out.cmd = [t, steer, b, REV_OFF];
                    // Stuck: asking to move, not moving, and something close ahead or at
                    // the sides (a car wedged against a wall).
                    let near = free < p.margin + 1.0 || s.fan[0] < 1.5 || s.fan[15] < 1.5 || s.side_l < 1.0 || s.side_r < 1.0;
                    if near && v.abs() < 2.0 {
                        m.t_stuck += DT;
                    } else {
                        m.t_stuck = 0.0;
                    }
                    if m.t_stuck >= p.stuck_t {
                        // Nose should swing toward the side with more room.
                        let l: f32 = s.fan[..8].iter().sum::<f32>() + s.side_l;
                        let r: f32 = s.fan[8..].iter().sum::<f32>() + s.side_r;
                        m.side = if r >= l { 1.0 } else { -1.0 };
                        m.mode = MODE_STOP;
                        m.t_mode = 0.0;
                        m.t_stuck = 0.0;
                        m.manoeuvres += 1;
                    }
                }
                MODE_STOP => {
                    let b = if s.thr_app > 0.01 { -1.0 } else { 1.0 };
                    out.cmd = [-1.0, 0.0, b, REV_ON];
                    if s.dir == 127 {
                        m.mode = MODE_BACK;
                        m.t_mode = 0.0;
                    } else if m.t_mode > 3.0 {
                        m.mode = MODE_DRIVE; // gave up: the rule could not engage reverse
                        m.t_mode = 0.0;
                    }
                }
                MODE_BACK => {
                    // Reversing with the wheel to the opposite side swings the nose to `side`.
                    let st = (-p.ssign * m.side).clamp(-1.0, 1.0);
                    let t = if s.brk_app > 0.01 { -1.0 } else { p.back_thr };
                    out.cmd = [t, st, -1.0, REV_ON];
                    let rear_min = s.rear[0].min(s.rear[1]).min(s.rear[2]);
                    if m.t_mode >= p.back_t || rear_min < 1.5 || v < -4.0 {
                        m.mode = MODE_STOP2;
                        m.t_mode = 0.0;
                    }
                }
                _ => {
                    // STOP2 / RELEASE: brake, ask for forward, wait for the gear.
                    let b = if s.thr_app > 0.01 { -1.0 } else { 1.0 };
                    out.cmd = [-1.0, 0.0, b, REV_OFF];
                    if s.dir == 0 && m.t_mode > 0.1 {
                        m.mode = MODE_DRIVE;
                        m.t_mode = 0.0;
                    } else if m.t_mode > 3.0 {
                        m.mode = MODE_DRIVE;
                        m.t_mode = 0.0;
                    }
                }
            }
            out.mode = m.mode;
        }
        Kind::Probe => {
            // Phase 0: reach and hold the speed (or a fixed throttle); then act.
            let pst = if p.act == 2.0 && m.mode == MODE_PROBE_ACT { p.lock } else { steer };
            let (mut t, mut b) = if p.v > 0.0 {
                speed_pedals(p, &s, v, p.v)
            } else {
                (p.thr, -1.0)
            };
            if m.mode != MODE_PROBE_ACT {
                let ready = if p.v > 0.0 { (v - p.v).abs() < 0.3 } else { true };
                if ready {
                    m.phase_t += DT;
                } else if p.v > 0.0 {
                    m.phase_t = 0.0;
                }
                if p.act > 0.0 && m.phase_t >= p.hold {
                    m.mode = MODE_PROBE_ACT;
                    m.t_mode = 0.0;
                }
            } else {
                m.t_mode += DT;
                if p.act == 1.0 {
                    t = -1.0;
                    b = if s.thr_app > 0.01 { -1.0 } else { 1.0 };
                } else if p.act == 3.0 {
                    t = -1.0;
                    b = -1.0;
                }
            }
            out.cmd = [t, pst, b, REV_OFF];
            out.mode = m.mode;
            out.vt = p.v;
        }
    }
    m.last_thr = out.cmd[0];
    out
}

/// Harness-side truth recorded next to the rule's numbers (never read by the rule).
pub struct Truth {
    pub alive: bool,
    pub applied: [f32; 3],
    pub gear: u32,
    pub speed: f32,
    pub v_long: f32,
    pub pos: [f32; 2],
    pub fwd: [f32; 2],
    pub av_y: f32,
    pub rpm: f32,
    pub life: f64,
    pub damage: f32,
    pub fuel: f64,
    pub holes: u32,
    pub impacts: u32,
    pub energy: f64,
    pub prog: f64,
}

/// Runner owned by the GPU context: spec, per-car memory and the per-tick log.
pub struct Runner {
    pub spec: Spec,
    pub mem: Vec<Mem>,
    pub params: Vec<Params>,
    pub last: Vec<Out>,
    pub last_wave: Vec<[i8; WAVE]>,
    pub log: Option<std::io::BufWriter<std::fs::File>>,
    pub log_every: usize,
}

impl Runner {
    pub fn new(spec: Spec, log_path: Option<&str>, log_every: usize) -> Result<Runner, String> {
        let log = match log_path {
            Some(p) if log_every > 0 => {
                let f = std::fs::File::create(p).map_err(|e| format!("{p}: {e}"))?;
                let mut w = std::io::BufWriter::new(f);
                let _ = writeln!(
                    w,
                    "tick,car,alive,mode,cmd_thr,cmd_steer,cmd_brake,cmd_rev,free,vt,aim_deg,centre,fan_min,fan_max,side_l,side_r,rear0,v91,dir89,m56,m57,m58,m59,app_thr,app_steer,app_brake,gear,speed,v_long,x,z,fx,fz,av_y,rpm,life,damage,fuel,holes,impacts,energy,prog"
                );
                Some(w)
            }
            _ => None,
        };
        Ok(Runner { spec, mem: Vec::new(), params: Vec::new(), last: Vec::new(), last_wave: Vec::new(), log, log_every })
    }

    /// Runs the rule for every car. `waves[i]` is car i's wave of this tick.
    pub fn decide(&mut self, waves: &[[i8; WAVE]]) -> Vec<[f32; 4]> {
        let n = waves.len();
        if self.mem.len() != n {
            self.mem = vec![Mem::default(); n];
            self.params = (0..n).map(|i| self.spec.params_for(i)).collect();
            self.last = vec![Out::default(); n];
        }
        self.last_wave = waves.to_vec();
        (0..n)
            .map(|i| {
                let o = step(self.spec.kind, &self.params[i], &mut self.mem[i], &waves[i]);
                self.last[i] = o;
                o.cmd
            })
            .collect()
    }

    pub fn log_row(&mut self, tick: usize, car: usize, t: &Truth) {
        if self.log_every == 0 || tick % self.log_every != 0 || car >= self.last.len() {
            return;
        }
        let o = self.last[car];
        let s = decode(&self.last_wave[car]);
        let fmin = s.fan.iter().cloned().fold(f32::INFINITY, f32::min);
        let fmax = s.fan.iter().cloned().fold(0.0f32, f32::max);
        let w = &self.last_wave[car];
        if let Some(lw) = self.log.as_mut() {
            let _ = writeln!(
                lw,
                "{tick},{car},{},{},{:.4},{:.4},{:.4},{:.1},{:.2},{:.2},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{},{},{},{:.4},{:.4},{:.4},{},{:.3},{:.3},{:.2},{:.2},{:.4},{:.4},{:.4},{:.0},{:.1},{:.4},{:.5},{},{},{:.1},{:.2}",
                t.alive as u8, o.mode, o.cmd[0], o.cmd[1], o.cmd[2], o.cmd[3], o.free, o.vt, o.aim.to_degrees(),
                s.centre, fmin, fmax, s.side_l, s.side_r, s.rear[0], w[CH_SPEED], w[CH_DIR],
                w[CH_MAT], w[CH_MAT + 1], w[CH_MAT + 2], w[CH_MAT + 3],
                t.applied[0], t.applied[1], t.applied[2], t.gear, t.speed, t.v_long, t.pos[0], t.pos[1],
                t.fwd[0], t.fwd[1], t.av_y, t.rpm, t.life, t.damage, t.fuel, t.holes, t.impacts, t.energy, t.prog
            );
        }
    }

    pub fn flush(&mut self) {
        if let Some(w) = self.log.as_mut() {
            let _ = w.flush();
        }
    }

    pub fn manoeuvres(&self) -> Vec<u32> {
        self.mem.iter().map(|m| m.manoeuvres).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave_open() -> [i8; WAVE] {
        let mut w = [0i8; WAVE];
        for k in 0..16 {
            w[FAN0 + k] = 60;
        }
        w[CH_CENTRE] = 127;
        w[FAN0 + 7] = 127;
        w[FAN0 + 8] = 127;
        w[CH_SIDE_L] = 40;
        w[CH_SIDE_R] = 40;
        w
    }

    #[test]
    fn code_dist_inverts_the_log_code() {
        for d in [0.5f32, 2.0, 10.0, 50.0, 120.0] {
            let c = universe::gpu::vision::log_code(d, 150.0);
            let back = code_dist(c as i8, 150.0);
            assert!((back - d).abs() <= 0.06 * d + 0.15, "d {d} code {c} back {back}");
        }
        assert_eq!(code_dist(127, 150.0), 150.0);
    }

    #[test]
    fn rule_is_a_pure_function_of_the_wave() {
        let p = Spec::parse("recover").unwrap().params_for(0);
        let w = wave_open();
        let (mut a, mut b) = (Mem::default(), Mem::default());
        for _ in 0..200 {
            let x = step(Kind::Recover, &p, &mut a, &w);
            let y = step(Kind::Recover, &p, &mut b, &w);
            assert_eq!(x.cmd, y.cmd);
        }
    }

    #[test]
    fn open_road_accelerates_and_wall_ahead_brakes() {
        let p = Spec::parse("cautious").unwrap().params_for(0);
        let mut m = Mem::default();
        let mut w = wave_open();
        let o = step(Kind::Cautious, &p, &mut m, &w);
        assert!(o.cmd[0] > 0.0 && o.cmd[2] < 0.0);
        // wall 3 m ahead at 15 m/s
        for k in 0..16 {
            w[FAN0 + k] = 20;
        }
        w[CH_CENTRE] = 20;
        w[CH_SPEED] = 60;
        let o = step(Kind::Cautious, &p, &mut m, &w);
        assert!(o.cmd[2] > 0.0 && o.cmd[0] <= 0.0, "{:?}", o);
    }

    #[test]
    fn sweep_lists_go_to_cars_in_turn() {
        let s = Spec::parse("cautious:vmax=10|20|30,ks=2").unwrap();
        assert_eq!(s.params_for(0).vmax, 10.0);
        assert_eq!(s.params_for(4).vmax, 20.0);
        assert_eq!(s.params_for(5).ks, 2.0);
        assert!(Spec::parse("cautious:nope=1").is_err());
        assert!(Spec::parse("fly").is_err());
    }
}
