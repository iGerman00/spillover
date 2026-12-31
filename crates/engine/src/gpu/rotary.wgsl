// Turns queries and keys by their place in the sequence.
// Channels between rows of a frame, and between frames.
struct P { rows: u32, stride: u32, step: u32, leap: u32, heads: u32, head: u32, by_band: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> table: array<vec4<F>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let i = id.x + wg.y * 2097152u;
    let h = p.head / 4u;
    let turned = 2u * p.heads * h;
    let row = i / turned;
    if row >= p.rows { return; }
    let place = select(row / p.stride, row % p.stride, p.by_band == 1u);
    let t = vec4<f32>(table[place * h + i % h]);
    let at = (row % p.stride * p.step + row / p.stride * p.leap) / 4u + i % turned;
    let v = vec4<f32>(y[at]);
    y[at] = vec4<F>(vec4<f32>(v.x * t.x - v.y * t.y, v.x * t.y + v.y * t.x, v.z * t.z - v.w * t.w, v.z * t.w + v.w * t.z));
}
