// visao step B: retina without obstacle boxes (every dispatcher except gpu_evolve).
var<private> obst_being: u32 = 0u;
fn obst_cell(x: i32, z: i32) -> bool { return false; }
