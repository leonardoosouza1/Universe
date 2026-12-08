// visao step B: per-car obstacle box seen by the retina (gpu_evolve's RETINA_SHADER_OBST).
// Binding 4: one vec4<i32> per car = (cx0, cz0, cx1, cz1) grid cells, inclusive; checked
// only when `params._pad1 == 1u`. Every grid lookup of the retina treats a box cell as
// wall (2), so the DDA, the ground intercept and the road-view tracer see it.
@group(0) @binding(4) var<storage, read> obst_boxes: array<vec4<i32>>;
var<private> obst_being: u32 = 0u;
fn obst_cell(x: i32, z: i32) -> bool {
    if (params._pad1 != 1u) { return false; }
    let b = obst_boxes[obst_being];
    return x >= b.x && x <= b.z && z >= b.y && z <= b.w;
}
