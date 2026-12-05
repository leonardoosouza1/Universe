// Resident native action mapper. This is a direct port of native_action.rs:
// KAN head -> slow/hip modulation -> arbitration/clamps -> steer smoothing.
struct Params {
  n: u32,
  flags: u32, // bits0..4: linear/signed throttle/low-speed brake/exclusive/signed brake; bit5: brake priority
  steering_alpha: f32,
  slow_steering_authority: f32,
  gearbox_mode: u32,
  gear_cap: u32,
  dt: f32,
  _pad: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> intent: array<f32>;
@group(0) @binding(2) var<storage, read> slow: array<f32>;
@group(0) @binding(3) var<storage, read> heads: array<f32>;
@group(0) @binding(4) var<storage, read_write> previous_steer: array<f32>;
@group(0) @binding(5) var<storage, read> hip_bias: array<f32>;
struct GearState { cooldown: f32, prev_up: f32, prev_down: f32, gear: u32 };
@group(0) @binding(6) var<storage, read_write> gear_state: array<GearState>;
@group(0) @binding(7) var<storage, read_write> physics: array<f32>;

@group(0) @binding(8) var<storage,read_write> trace:array<f32>;

const INTENT_STRIDE: u32 = 96u;
const SLOW_STRIDE: u32 = 3u;
const HEAD_STRIDE: u32 = 36u;
const KNOTS: u32 = 12u;
const DOMAIN: f32 = 2.0;
const SLOW_BRAKE_AUTHORITY: f32 = 0.8;
const PHYSICS_STRIDE: u32 = 92u;
const FLAG_ALLOW_LOW_SPEED_BRAKE: u32 = 4u;
const FLAG_EXCLUSIVE_PEDALS: u32 = 8u;
// Signed brake head: the negative half of the fast brake logit is no longer
// clipped away but pushed into the exclusive net as extra drive, so every
// mutation of the brake row moves the applied command (no dead zone). The
// slow-brain inhibition path stays rectified and is never vetoed by it.
const FLAG_SIGNED_BRAKE: u32 = 16u;
// Per-car physics config bit 20 (physics.rs BENCH_PARKED_FLAG): the parked
// reference R0 of the carro-vivo bench. Applied throttle is forced to 0; the
// brain still runs and steering/brake/gearbox are untouched.
const BENCH_PARKED_BIT: u32 = 1048576u;
// Per-car physics config bit 21 (physics.rs BENCH_STRAIGHT_FLAG): the brainless
// "straight" reference of the carro-vivo bench (review HIGH-1). Throttle 1, brake 0,
// wheel centred, no reverse request, no neural shift, starter always requested.
// The brain still runs; none of its motor rows reaches the body.
const BENCH_STRAIGHT_BIT: u32 = 2097152u;

fn spline(b: u32, output: u32, x: f32) -> f32 {
  let xc = clamp(x, -DOMAIN, DOMAIN);
  let fpos = ((xc + DOMAIN) / (2.0 * DOMAIN)) * f32(KNOTS - 1u);
  let i0 = u32(floor(fpos));
  let i1 = min(i0 + 1u, KNOTS - 1u);
  let frac = fpos - f32(i0);
  let base = b * HEAD_STRIDE + output * KNOTS;
  return clamp(heads[base + i0] + (heads[base + i1] - heads[base + i0]) * frac, -1.0, 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= p.n) { return; }
  let ib = b * INTENT_STRIDE;
  let sb = b * SLOW_STRIDE;
  let pb = b * PHYSICS_STRIDE;
  let hb = b * 3u;
  let after0 = select(spline(b, 0u, intent[ib]), clamp(intent[ib], -1.0, 1.0), (p.flags & 1u) != 0u);
  let after1 = select(spline(b, 1u, intent[ib + 1u]), clamp(intent[ib + 1u], -1.0, 1.0), (p.flags & 1u) != 0u);
  let after2 = select(spline(b, 2u, intent[ib + 2u]), clamp(intent[ib + 2u], -1.0, 1.0), (p.flags & 1u) != 0u);
  let slow_inhibition = max(slow[sb + 1u], 0.0);
  let throttle_cap = 1.0 - slow_inhibition * SLOW_BRAKE_AUTHORITY;
  let throttle_base = select(max(after0, 0.0), after0, (p.flags & 2u) != 0u);
  let throttle_before_arbitration = clamp(throttle_base + slow[sb] * 0.5 + hip_bias[hb], 0.0, throttle_cap);
  let steer = clamp(after1 + slow[sb + 2u] * p.slow_steering_authority + hip_bias[hb + 1u], -1.0, 1.0);
  let fast_brake_raw = after2 + hip_bias[hb + 2u];
  let fast_brake = max(fast_brake_raw, 0.0);
  let signed_brake = (p.flags & FLAG_SIGNED_BRAKE) != 0u;
  let drive_from_brake_head = select(0.0, max(-fast_brake_raw, 0.0), signed_brake);
  let brake_before_gate = min(fast_brake + slow_inhibition * SLOW_BRAKE_AUTHORITY, 1.0);
  let speed = length(vec2<f32>(physics[pb], physics[pb + 2u]));
  // Legacy mode suppresses the brake below 2 m/s. The scenario-only flag
  // removes that suppression so a taxi can finish braking below 0.5 m/s.
  let suppress_low_speed = select(
    speed < 2.0,
    false,
    (p.flags & FLAG_ALLOW_LOW_SPEED_BRAKE) != 0u,
  );
  // Throttle and brake are antagonistic commands for the same longitudinal
  // degree of freedom.  Taxi mode resolves them as a signed net drive, which
  // preserves both neural outputs without allowing the body to press both pedals.
  // Legacy callers retain the historical independent-pedal behaviour.
  let exclusive = (p.flags & FLAG_EXCLUSIVE_PEDALS) != 0u;
  let longitudinal = throttle_before_arbitration + drive_from_brake_head - brake_before_gate;
  var throttle = select(throttle_before_arbitration, clamp(longitudinal, 0.0, throttle_cap), exclusive);
  var brake_arbitrated = select(brake_before_gate, max(-longitudinal, 0.0), exclusive);
  if ((p.flags & 32u) != 0u) {
    // A request above numerical zero owns the longitudinal actuator. This
    // epsilon excludes spline roundoff at zero, not a learned braking threshold.
    let requested_brake = brake_before_gate > 0.000001;
    throttle = select(throttle_before_arbitration, 0.0, requested_brake);
    brake_arbitrated = select(0.0, brake_before_gate, requested_brake);
  }
  if ((bitcast<u32>(physics[pb + 87u]) & BENCH_PARKED_BIT) != 0u) { throttle = 0.0; }
  let straight = (bitcast<u32>(physics[pb + 87u]) & BENCH_STRAIGHT_BIT) != 0u;
  if (straight) { throttle = 1.0; brake_arbitrated = 0.0; }
  let steer_applied = select(steer, 0.0, straight);
  let reverse_request = select(intent[ib + 8u], 0.0, straight);
  let shift_up = select(intent[ib + 3u], 0.0, straight);
  let shift_down = select(intent[ib + 4u], 0.0, straight);
  let brake = select(brake_arbitrated, 0.0, brake_arbitrated <= 0.0 || suppress_low_speed);
  let filtered = clamp(previous_steer[b] * (1.0 - p.steering_alpha) + steer_applied * p.steering_alpha, -1.0, 1.0);
  physics[pb + 51u] = throttle;
  physics[pb + 53u] = filtered;
  physics[pb + 52u] = brake;
  previous_steer[b] = filtered;
  let tr=b*16u;
  trace[tr]=after0;trace[tr+1u]=after1;trace[tr+2u]=after2;
  trace[tr+3u]=throttle;trace[tr+4u]=steer_applied;trace[tr+5u]=brake_before_gate;
  trace[tr+6u]=speed;trace[tr+7u]=filtered;
  trace[tr+8u]=select(0.0,1.0,suppress_low_speed && brake_before_gate>0.0);
  for(var k=9u;k<16u;k++){trace[tr+k]=0.0;}
  trace[tr+10u]=throttle_before_arbitration;
  trace[tr+11u]=max(0.0,brake_before_gate-brake_arbitrated);


  let powertrain_v2 = (bitcast<u32>(physics[pb+87u]) & 8192u) != 0u;
  if (powertrain_v2) {
    // Request is overwritten every tick; only body pre can authorize paid cranking.
    physics[pb+83u] = select(0.0,1.0,select(intent[ib+9u], 1.0, straight)>0.5);
    trace[tr+9u] = physics[pb+83u];
  }
  // Resident gearbox state mirrors context.rs: automatic thresholds are 85%/30%
  // RPM, engagement requires >3.5 m/s, and each change locks the box for 0.35 s.
  // Neural rows 3/4 are edge-triggered. Action row 8 is the explicit near-stop
  // reverse request; it never reverses a moving vehicle.
  if (p.gearbox_mode != 0u) {
    var gs = gear_state[b];
    let rpm = max(0.0, physics[pb + 49u]);
    let max_rpm = max(1.0, physics[pb + 50u]);
    let near_stop = speed < 0.5;
    let previous_gear = gs.gear;
    let cranking = powertrain_v2 && physics[pb+58u] > 0.0;
    if (near_stop && !cranking && reverse_request > 0.5) {
      gs.gear = 0u;
    } else if (near_stop && !cranking && reverse_request <= 0.5 && gs.gear == 0u) {
      gs.gear = 2u;
    }
    gs.cooldown = max(0.0, gs.cooldown - p.dt);
    if (gs.cooldown <= 0.0 && !cranking && !(near_stop && reverse_request > 0.5)) {
      let engaged = gs.gear >= 2u && speed > 3.5;
      var request: i32 = 0;
      let automatic = !powertrain_v2 || p.gearbox_mode == 1u;
      if (automatic && engaged && rpm > max_rpm * 0.85 && gs.gear < p.gear_cap) {
        request = 1;
      } else if (automatic && (engaged || powertrain_v2) && rpm < max_rpm * 0.30 && gs.gear > 2u) {
        request = -1;
      } else if (p.gearbox_mode == 2u && (engaged || powertrain_v2)) {
        if (shift_up > 0.5 && gs.prev_up <= 0.5 && gs.gear < p.gear_cap) {
          request = 1;
        } else if (shift_down > 0.5 && gs.prev_down <= 0.5 && gs.gear > 2u) {
          request = -1;
        }
      }
      if (request != 0) {
        gs.gear = u32(clamp(i32(gs.gear) + request, 2, i32(p.gear_cap)));
        gs.cooldown = 0.35;
      }
      gs.prev_up = shift_up;
      gs.prev_down = shift_down;
    }
    if (powertrain_v2 && gs.gear != previous_gear) {
      gs.cooldown = 0.35;
      physics[pb+56u] = 0.35;
    }
    physics[pb + 55u] = bitcast<f32>(gs.gear);
    gear_state[b] = gs;
  }
}
