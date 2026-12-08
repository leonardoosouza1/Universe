// Kernel B: tyre loop (Pacejka) — deliberately lean to fit in the registers.
//
// Root cause of the original crash: the physics_b.wgsl shader combined tyres + collision + integration
// in a single kernel with ~30 local variables per Pacejka iteration added to 5 arrays of 4
// floats each (om, tire_temps, slip_ratios, slip_angles, nl) — total ~70 f32 + vec3 forces
// + torques_y + the rest. RDNA2's ACO/NIR compiler cannot spill to local
// memory and crashes with SIGSEGV.
//
// Solution: extract ONLY the Pacejka loop into this kernel. The output (MidState2, 64 bytes)
// carries forces + torques + updated omegas + slip for Kernel C to finish.

struct CarInput {
    vel:        vec3<f32>,
    av_y:       f32,
    wheels:     array<vec4<f32>, 8>,
    pos:        vec3<f32>,
    _pad_pos:   f32,
    fwd:        vec3<f32>,
    _pad_fwd:   f32,
    lat:        vec3<f32>,
    _pad_lat:   f32,
    max_torque:      f32,
    current_rpm:     f32,
    max_rpm:         f32,
    throttle:        f32,
    brake_cmd:       f32,
    steer:           f32,
    drive_torque_out:f32,
    current_gear:    u32,
    shift_timer:     f32,
    is_stalled:      u32,
    starter_timer:   f32,
    flywheel_inertia:f32,
    engine_temp:     f32,
    oil_temp:        f32,
    mass:            f32,
    drag_coeff:      f32,
    wheel_base:      f32,
    cg_height:       f32,
    track_width:     f32,
    lsd_lock_ratio:  f32,
    brake_torque_max:f32,
    drivetrain:      u32,
    mu_peak:             f32,
    cornering_stiffness: f32,
    wheel_radius:        f32,
    wheel_inertia:       f32,
    optimal_temp:        f32,
    susp_stiffness:  f32,
    susp_damping:    f32,
    susp_rest:       f32,
    susp_max_travel: f32,
    _pad_before_wind: f32,
    wind:            vec3<f32>,
    _pad_wind:       f32,
    terrain_grip:    f32,
    env_grip:        f32,
    aquaplaning:     f32,
    config_flags:    u32,
    dt:              f32,
    _pad_dt:         f32,
}

// Kernel A's intermediate buffer — same layout as physics_a.wgsl
struct MidState {
    normal_loads:    vec4<f32>,  // 16
    susp_comps:      vec4<f32>,  // 16
    prev_comps:      vec4<f32>,  // 16
    current_rpm:     f32,        //  4
    drive_torque:    f32,        //  4
    drive_torque_out:f32,        //  4
    shift_timer:     f32,        //  4
    is_stalled:      u32,        //  4
    starter_timer:   f32,        //  4
    engine_temp:     f32,        //  4
    oil_temp:        f32,        //  4
    omegas:          vec4<f32>,  // 16
    forces:          vec3<f32>,  // 12
    _pad_f:          f32,        //  4
    torques_y:       f32,        //  4
    yaw_inertia:     f32,        //  4
    tcs_fraction: f32, // acquired controller gain, owned by kernel A
    tcs_initialized: u32,  //  8
    // Total: 128 bytes
}

// Kernel B's intermediate buffer — produced here, consumed by Kernel C.
// Keeps the MINIMUM needed for the integration. 64 bytes, stride=64.
struct MidState2 {
    forces:      vec3<f32>,   // 12  — tyre forces + partial forces from Kernel A
    torques_y:   f32,         //  4  — accumulated yaw torque
    omegas:      vec4<f32>,   // 16  — omegas updated post-braking
    slip_r:      vec4<f32>,   // 16  — slip ratios (to update wheels on output)
    slip_a:      vec4<f32>,   // 16  — slip angles (same)
    // Total: 64 bytes
}

struct WorldParams {
    grid_size: u32,
    n_beings:  u32,
    cell_size: f32,
    _pad:      f32,
    // D5 (ladder): climate — see physics.rs::set_clima. Neutral defaults.
    clima_mu:   f32,
    vento_x:    f32,
    vento_z:    f32,
    clima_freq: f32,
}

@group(0) @binding(0) var<uniform>             params: WorldParams;
@group(0) @binding(1) var<storage, read>       grid:   array<u32>;  // not used in this kernel, kept for uniform layout
@group(0) @binding(2) var<storage, read>       hmap:   array<f32>;  // same
@group(0) @binding(3) var<storage, read>       input:  array<CarInput>;
@group(0) @binding(4) var<storage, read>       mid:    array<MidState>;
@group(0) @binding(5) var<storage, read_write> mid2:   array<MidState2>;

fn flag(flags: u32, bit: u32) -> bool { return (flags>>bit&1u)!=0u; }

// carro --hole-physics (config bit 14). Host mirror of the constants and of the side:
// src/bin/gpu_evolve/honest_car.rs (HOLE_*, hole_side). Only active over a hole cell.
const HOLE_GRIP: f32 = 0.4;          // grip multiplier (skid)
const HOLE_DRAG: f32 = 0.5;          // horizontal drag a = -k v (1/s): 12.5 m/s^2 at 25 m/s
const HOLE_YAW_ACC: f32 = 3.0;       // yaw angular acceleration toward the side (rad/s^2)
const HOLE_STEER_PULL: f32 = 0.08;   // front wheel angle pulled toward the side (rad; a negative
                                     // wheel angle yaws +av_y, so the pull is -side: same way as the kick)
fn hole_cell_round(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }
// 0 = not over a hole; +1 / -1 = deterministic yaw side (+1 = +av_y, counter-clockwise from above) from the hole cell and the car slot.
fn hole_side(wx: f32, wz: f32, being: u32) -> f32 {
    let x = i32(hole_cell_round(wx / params.cell_size));
    let z = i32(hole_cell_round(wz / params.cell_size));
    let n = i32(params.grid_size);
    if (x < 0 || x >= n || z < 0 || z >= n) { return 0.0; }
    if (grid[u32(z * n + x)] != 3u) { return 0.0; }
    let h = (u32(x) * 73856093u) ^ (u32(z) * 19349663u) ^ (being * 83492791u);
    return select(-1.0, 1.0, ((h >> 7u) & 1u) == 1u);
}

// Opt-in backward Euler solve of the stiff wheel angular equation. The chassis
// velocity and normal load remain fixed during this tyre solve. Return force in
// the rolling/lateral frame and the slip used by that same force evaluation.
fn tyre_at(omega:f32, cf:f32, lateral:f32, radius:f32, capacity:f32)->vec3<f32> {
    let rolling=omega*radius;
    let slip=clamp((rolling-cf)/max(abs(rolling),max(abs(cf),0.5)),-1.0,1.0);
    let longitudinal=capacity*sin(1.5*atan(10.0*slip));
    let scale=min(1.0,capacity/max(length(vec2<f32>(longitudinal,lateral)),0.001));
    return vec3<f32>(longitudinal*scale,lateral*scale,slip);
}

fn implicit_wheel_stage(omega:f32, drive:f32, brake:f32, cf:f32, lateral:f32,
                  radius:f32, inertia:f32, capacity:f32, dt:f32)->vec4<f32> {
    let h=dt/max(inertia,0.001);
    let at_zero=tyre_at(0.0,cf,lateral,radius,capacity);
    let free_at_zero=omega+h*(drive-radius*at_zero.x);
    // Coulomb brake impulse may hold zero; it cannot reverse a wheel by itself.
    if(abs(free_at_zero)<=h*brake) {
        return vec4<f32>(0.0,at_zero);
    }
    let direction=sign(free_at_zero);
    let bound=abs(omega)+h*(abs(drive)+radius*capacity+brake)+0.001;
    var lo=select(-bound,0.0,direction>0.0);
    var hi=select(0.0,bound,direction>0.0);
    for(var iteration=0u;iteration<20u;iteration++) {
        let trial=(lo+hi)*0.5;
        let force=tyre_at(trial,cf,lateral,radius,capacity);
        let residual=trial-omega-h*(drive-radius*force.x-brake*direction);
        if(residual>0.0){hi=trial;}else{lo=trial;}
    }
    let next=(lo+hi)*0.5;
    return vec4<f32>(next,tyre_at(next,cf,lateral,radius,capacity));
}

fn implicit_wheel(omega:f32, drive:f32, brake:f32, cf:f32, lateral:f32,
                  radius:f32, inertia:f32, capacity:f32, dt:f32)->vec4<f32> {
    let first=implicit_wheel_stage(omega,drive,brake,cf,lateral,radius,inertia,capacity,dt*0.5);
    let second=implicit_wheel_stage(first.x,drive,brake,cf,lateral,radius,inertia,capacity,dt*0.5);
    // Integrate the transmitted impulse, not just the final substep force.
    return vec4<f32>(second.x,(first.yz+second.yz)*0.5,second.w);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let being = gid.x;
    if (being >= params.n_beings) { return; }

    let c = input[being];
    let m = mid[being];
    let dt_safe = max(c.dt, 0.001);

    let speed   = length(c.vel);
    let fwd     = c.fwd;
    let hwb     = c.wheel_base * 0.5;
    let htw     = c.track_width * 0.5;
    let fwd_vel = dot(c.vel, fwd);
    let lat_vel = dot(c.vel, c.lat);
    // D5: local μ by position (deterministic slippery stretches). freq=0 → 1.0.
    var mu_local: f32 = 1.0;
    if (params.clima_freq > 0.0) {
        mu_local = params.clima_mu + (1.0 - params.clima_mu) * 0.5
                   * (1.0 + sin(c.pos.x * params.clima_freq) * cos(c.pos.z * params.clima_freq));
    } else if (params.clima_mu < 1.0) {
        mu_local = params.clima_mu;
    }
    var hside = 0.0;
    if (flag(c.config_flags, 14u)) { hside = hole_side(c.pos.x, c.pos.z, being); }
    let hole_on = hside != 0.0;
    let mu_raw = c.mu_peak * c.terrain_grip * c.env_grip * mu_local;
    let mu_base = select(mu_raw, mu_raw * HOLE_GRIP, hole_on);
    let lsd_gate= clamp(speed / 5.0, 0.0, 1.0);
    let dtq     = m.drive_torque;
    let aqua    = c.aquaplaning;

    // Loads the partial forces from Kernel A (gravity + suspension + aero)
    var forces    = m.forces;
    var torques_y = m.torques_y;

    // Wheel positions
    let wlp = array<f32,4>(hwb, hwb, -hwb, -hwb);
    let wtp = array<f32,4>(-htw, htw, -htw, htw);

    // Torque distribution — identical to the old Kernel B
    // Uses MidState's omegas (already updated by the starter in Kernel A)
    var wt = array<f32,4>(0.0, 0.0, 0.0, 0.0);
    switch c.drivetrain {
        case 0u: { wt[0]=dtq*0.5; wt[1]=dtq*0.5; }
        case 1u: {
            let dw = abs(m.omegas.w - m.omegas.z);
            let lf = clamp(c.lsd_lock_ratio*dw*0.5, 0.0, 0.4);
            let sl = 0.5 + lf*sign(m.omegas.w - m.omegas.z);
            wt[2]=dtq*sl; wt[3]=dtq*(1.0-sl);
        }
        default: { wt[0]=dtq*0.25; wt[1]=dtq*0.25; wt[2]=dtq*0.25; wt[3]=dtq*0.25; }
    }

    let bt      = c.brake_cmd * c.brake_torque_max;
    let bpw     = array<f32,4>(bt*0.30, bt*0.30, bt*0.20, bt*0.20);

    var msd: f32;
    if (speed < 15.0) { msd = 35.0; }
    else              { msd = max(35.0 - (speed-15.0)*0.4, 12.0); }
    let msr = msd * 0.017453292519943295;

    // Mutable omegas (read from MidState, updated by the loop)
    var om  = array<f32,4>(m.omegas.x, m.omegas.y, m.omegas.z, m.omegas.w);
    var sr4 = array<f32,4>(0.0, 0.0, 0.0, 0.0);  // output slip ratios
    var sa4 = array<f32,4>(0.0, 0.0, 0.0, 0.0);  // output slip angles

    // --- Pacejka loop: 4 wheels ---
    // ATTENTION: per-iteration variables deliberately minimal to reduce register
    // pressure. Each variable used once, no retention between iterations.

    // Wheel 0 (FL)
    {
        let i = 0u;
        let load = max(m.normal_loads.x, 10.0);
        var tf: f32 = 1.0;
        if (flag(c.config_flags,1u)) { tf = clamp(1.0-abs(c.wheels[1].x-c.optimal_temp)*0.5, 0.7, 1.0); }
        let mu  = mu_base * tf;
        let wls = om[i] * c.wheel_radius;
        let rfwd = fwd_vel + c.av_y * wtp[i];
        let rlat = lat_vel - c.av_y * wlp[i];
        let ws  = select(c.steer * msr, c.steer * msr - hside * HOLE_STEER_PULL, hole_on);
        let cs  = cos(ws); let ss = sin(ws);
        let cf  = rfwd*cs + rlat*ss;
        let cl  = -rfwd*ss + rlat*cs;
        let vr  = max(abs(wls), max(abs(cf), 0.5));
        let slr = clamp((wls-cf)/vr, -1.0, 1.0);
        let fl  = load * mu * sin(1.5 * atan(10.0*slr));
        var sa: f32 = 0.0; var fla: f32;
        if (abs(cf) > 0.5) { sa = atan2(cl, abs(cf)); fla = load*mu*sin(1.35*atan(12.0*sa)); }
        else                { fla = clamp(cl*load*mu*2.0, -load*mu, load*mu); }
        let mf = mu*load; let comb = length(vec2<f32>(fl, fla));
        var fll: f32; var flal: f32;
        if (comb>mf && comb>0.001) { let sc=mf/comb; fll=fl*sc; flal=fla*sc; }
        else { fll=fl; flal=fla; }
        var no = om[i] + (wt[i]-fll*c.wheel_radius)/c.wheel_inertia * dt_safe;
        let brk = bpw[i];
        if (brk > 0.0) {
            let st=abs(no)*c.wheel_inertia/dt_safe; var ab: f32;
            if (flag(c.config_flags,5u)){ab=min(brk,st);}else{ab=brk;}
            if (no>0.0){no-=(ab/c.wheel_inertia)*dt_safe;}else if (no<0.0){no+=(ab/c.wheel_inertia)*dt_safe;}
        }
        var recorded_slip = slr;
        if (flag(c.config_flags,11u)) {
            let solved=implicit_wheel(om[i],wt[i],brk,cf,fla,c.wheel_radius,c.wheel_inertia,mf,dt_safe);
            no=solved.x;fll=solved.y;flal=solved.z;recorded_slip=solved.w;
        }
        om[i] = no;
        sr4[i] = recorded_slip; sa4[i] = sa;
        // Velocity is R(-steer)*v_body. Lateral force opposes slip, so
        // R(steer)*[fll,-flal] must be the inverse transform. The legacy
        // sine signs let lateral drag add forward work while coasting.
        let chl = select(fll*cs - flal*ss, fll*cs + flal*ss, flag(c.config_flags,10u));
        let chla = select(fll*ss + flal*cs, flal*cs - fll*ss, flag(c.config_flags,10u));
        forces    += fwd*chl*aqua - c.lat*chla*aqua;
        torques_y += chla*wlp[i]*aqua + chl*wtp[i]*0.005*lsd_gate;
    }

    // Wheel 1 (FR)
    {
        let i = 1u;
        let load = max(m.normal_loads.y, 10.0);
        var tf: f32 = 1.0;
        if (flag(c.config_flags,1u)) { tf = clamp(1.0-abs(c.wheels[3].x-c.optimal_temp)*0.5, 0.7, 1.0); }
        let mu  = mu_base * tf;
        let wls = om[i] * c.wheel_radius;
        let rfwd = fwd_vel + c.av_y * wtp[i];
        let rlat = lat_vel - c.av_y * wlp[i];
        let ws  = select(c.steer * msr, c.steer * msr - hside * HOLE_STEER_PULL, hole_on);
        let cs  = cos(ws); let ss = sin(ws);
        let cf  = rfwd*cs + rlat*ss;
        let cl  = -rfwd*ss + rlat*cs;
        let vr  = max(abs(wls), max(abs(cf), 0.5));
        let slr = clamp((wls-cf)/vr, -1.0, 1.0);
        let fl  = load * mu * sin(1.5 * atan(10.0*slr));
        var sa: f32 = 0.0; var fla: f32;
        if (abs(cf) > 0.5) { sa = atan2(cl, abs(cf)); fla = load*mu*sin(1.35*atan(12.0*sa)); }
        else                { fla = clamp(cl*load*mu*2.0, -load*mu, load*mu); }
        let mf = mu*load; let comb = length(vec2<f32>(fl, fla));
        var fll: f32; var flal: f32;
        if (comb>mf && comb>0.001) { let sc=mf/comb; fll=fl*sc; flal=fla*sc; }
        else { fll=fl; flal=fla; }
        var no = om[i] + (wt[i]-fll*c.wheel_radius)/c.wheel_inertia * dt_safe;
        let brk = bpw[i];
        if (brk > 0.0) {
            let st=abs(no)*c.wheel_inertia/dt_safe; var ab: f32;
            if (flag(c.config_flags,5u)){ab=min(brk,st);}else{ab=brk;}
            if (no>0.0){no-=(ab/c.wheel_inertia)*dt_safe;}else if (no<0.0){no+=(ab/c.wheel_inertia)*dt_safe;}
        }
        var recorded_slip = slr;
        if (flag(c.config_flags,11u)) {
            let solved=implicit_wheel(om[i],wt[i],brk,cf,fla,c.wheel_radius,c.wheel_inertia,mf,dt_safe);
            no=solved.x;fll=solved.y;flal=solved.z;recorded_slip=solved.w;
        }
        om[i] = no;
        sr4[i] = recorded_slip; sa4[i] = sa;
        let chl = select(fll*cs - flal*ss, fll*cs + flal*ss, flag(c.config_flags,10u));
        let chla = select(fll*ss + flal*cs, flal*cs - fll*ss, flag(c.config_flags,10u));
        forces    += fwd*chl*aqua - c.lat*chla*aqua;
        torques_y += chla*wlp[i]*aqua + chl*wtp[i]*0.005*lsd_gate;
    }

    // Wheel 2 (RL)
    {
        let i = 2u;
        let load = max(m.normal_loads.z, 10.0);
        var tf: f32 = 1.0;
        if (flag(c.config_flags,1u)) { tf = clamp(1.0-abs(c.wheels[5].x-c.optimal_temp)*0.5, 0.7, 1.0); }
        let mu  = mu_base * tf;
        let wls = om[i] * c.wheel_radius;
        let rfwd = fwd_vel + c.av_y * wtp[i];
        let rlat = lat_vel - c.av_y * wlp[i];
        // Rear wheels: no steering (select returns 0.0 when i >= 2)
        let cs  = 1.0; let ss = 0.0;
        let cf  = rfwd; let cl = rlat;
        let vr  = max(abs(wls), max(abs(cf), 0.5));
        let slr = clamp((wls-cf)/vr, -1.0, 1.0);
        let fl  = load * mu * sin(1.5 * atan(10.0*slr));
        var sa: f32 = 0.0; var fla: f32;
        if (abs(cf) > 0.5) { sa = atan2(cl, abs(cf)); fla = load*mu*sin(1.35*atan(12.0*sa)); }
        else                { fla = clamp(cl*load*mu*2.0, -load*mu, load*mu); }
        let mf = mu*load; let comb = length(vec2<f32>(fl, fla));
        var fll: f32; var flal: f32;
        if (comb>mf && comb>0.001) { let sc=mf/comb; fll=fl*sc; flal=fla*sc; }
        else { fll=fl; flal=fla; }
        var no = om[i] + (wt[i]-fll*c.wheel_radius)/c.wheel_inertia * dt_safe;
        let brk = bpw[i];
        if (brk > 0.0) {
            let st=abs(no)*c.wheel_inertia/dt_safe; var ab: f32;
            if (flag(c.config_flags,5u)){ab=min(brk,st);}else{ab=brk;}
            if (no>0.0){no-=(ab/c.wheel_inertia)*dt_safe;}else if (no<0.0){no+=(ab/c.wheel_inertia)*dt_safe;}
        }
        var recorded_slip = slr;
        if (flag(c.config_flags,11u)) {
            let solved=implicit_wheel(om[i],wt[i],brk,cf,fla,c.wheel_radius,c.wheel_inertia,mf,dt_safe);
            no=solved.x;fll=solved.y;flal=solved.z;recorded_slip=solved.w;
        }
        om[i] = no;
        sr4[i] = recorded_slip; sa4[i] = sa;
        // cs=1, ss=0 → chl=fll, chla=flal
        forces    += fwd*fll*aqua - c.lat*flal*aqua;
        torques_y += flal*wlp[i]*aqua + fll*wtp[i]*0.005*lsd_gate;
    }

    // Wheel 3 (RR)
    {
        let i = 3u;
        let load = max(m.normal_loads.w, 10.0);
        var tf: f32 = 1.0;
        if (flag(c.config_flags,1u)) { tf = clamp(1.0-abs(c.wheels[7].x-c.optimal_temp)*0.5, 0.7, 1.0); }
        let mu  = mu_base * tf;
        let wls = om[i] * c.wheel_radius;
        let rfwd = fwd_vel + c.av_y * wtp[i];
        let rlat = lat_vel - c.av_y * wlp[i];
        // Rear wheels: no steering
        let cs  = 1.0; let ss = 0.0;
        let cf  = rfwd; let cl = rlat;
        let vr  = max(abs(wls), max(abs(cf), 0.5));
        let slr = clamp((wls-cf)/vr, -1.0, 1.0);
        let fl  = load * mu * sin(1.5 * atan(10.0*slr));
        var sa: f32 = 0.0; var fla: f32;
        if (abs(cf) > 0.5) { sa = atan2(cl, abs(cf)); fla = load*mu*sin(1.35*atan(12.0*sa)); }
        else                { fla = clamp(cl*load*mu*2.0, -load*mu, load*mu); }
        let mf = mu*load; let comb = length(vec2<f32>(fl, fla));
        var fll: f32; var flal: f32;
        if (comb>mf && comb>0.001) { let sc=mf/comb; fll=fl*sc; flal=fla*sc; }
        else { fll=fl; flal=fla; }
        var no = om[i] + (wt[i]-fll*c.wheel_radius)/c.wheel_inertia * dt_safe;
        let brk = bpw[i];
        if (brk > 0.0) {
            let st=abs(no)*c.wheel_inertia/dt_safe; var ab: f32;
            if (flag(c.config_flags,5u)){ab=min(brk,st);}else{ab=brk;}
            if (no>0.0){no-=(ab/c.wheel_inertia)*dt_safe;}else if (no<0.0){no+=(ab/c.wheel_inertia)*dt_safe;}
        }
        var recorded_slip = slr;
        if (flag(c.config_flags,11u)) {
            let solved=implicit_wheel(om[i],wt[i],brk,cf,fla,c.wheel_radius,c.wheel_inertia,mf,dt_safe);
            no=solved.x;fll=solved.y;flal=solved.z;recorded_slip=solved.w;
        }
        om[i] = no;
        sr4[i] = recorded_slip; sa4[i] = sa;
        // cs=1, ss=0 → chl=fll, chla=flal
        forces    += fwd*fll*aqua - c.lat*flal*aqua;
        torques_y += flal*wlp[i]*aqua + fll*wtp[i]*0.005*lsd_gate;
    }

    // carro --hole-physics: drag and a yaw kick while over the hole.
    if (hole_on) {
        forces -= vec3<f32>(c.vel.x, 0.0, c.vel.z) * (c.mass * HOLE_DRAG);
        let yi = select(c.mass * 2.0, m.yaw_inertia, m.yaw_inertia > 0.0);
        torques_y += hside * HOLE_YAW_ACC * yi;
    }

    // Writes MidState2 for Kernel C
    var m2: MidState2;
    m2.forces   = forces;
    m2.torques_y= torques_y;
    m2.omegas   = vec4<f32>(om[0], om[1], om[2], om[3]);
    m2.slip_r   = vec4<f32>(sr4[0], sr4[1], sr4[2], sr4[3]);
    m2.slip_a   = vec4<f32>(sa4[0], sa4[1], sa4[2], sa4[3]);
    mid2[being] = m2;
}
