// Rows of `n` channels, brought to unit size (or zero mean and unit deviation).
// A workgroup takes eight rows and reads each side by side, then adds up in two
// steps.
struct P { rows: u32, n: u32, x_at: u32, y_at: u32, eps: f32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> scale: array<vec4<F>>;
//?LAYER @group(0) @binding(2) var<storage, read> shift: array<vec4<F>>;
//?COPY @group(0) @binding(3) var<storage, read> x: array<vec4<F>>;

const AT_ONCE = 8u;
const PARTS = GROUP / AT_ONCE;
// Sum and sum of squares.
var<workgroup> lanes: array<vec2<f32>, GROUP * AT_ONCE>;
var<workgroup> parts: array<vec2<f32>, GROUP>;

@compute @workgroup_size(GROUP)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    let n = p.n / 4u;
    let first = (id.x + id.y * 32768u) * AT_ONCE;
    // Above 32768 workgroups some are left over. They start past the end and get no rows.
    let rows = min(AT_ONCE, p.rows - min(first, p.rows));
    for (var r = 0u; r < rows; r++) {
        let start = p.x_at / 4u + (first + r) * n;
        var sum = vec2<f32>();
        for (var i = me; i < n; i += GROUP) {
            let v = vec4<f32>(SOURCE[start + i]);
            sum += vec2<f32>(dot(v, vec4<f32>(1.0)), dot(v, v));
        }
        lanes[r * GROUP + me] = sum;
    }
    workgroupBarrier();
    {
        let r = me % AT_ONCE;
        var sum = vec2<f32>();
        if r < rows {
            for (var i = 0u; i < AT_ONCE; i++) { sum += lanes[r * GROUP + me / AT_ONCE * AT_ONCE + i]; }
        }
        parts[me] = sum;
    }
    workgroupBarrier();
    for (var r = 0u; r < rows; r++) {
        var sum = vec2<f32>();
        for (var i = 0u; i < PARTS; i++) { sum += parts[r + i * AT_ONCE]; }
        sum /= f32(p.n);
        var mean = 0.0;
        //?LAYER mean = sum.x;
        let k = inverseSqrt(sum.y - mean * mean + p.eps);
        let start = p.x_at / 4u + (first + r) * n;
        let to = p.y_at / 4u + (first + r) * n;
        for (var i = me; i < n; i += GROUP) {
            var v = (vec4<f32>(SOURCE[start + i]) - mean) * k * vec4<f32>(scale[i]);
            //?LAYER v += vec4<f32>(shift[i]);
            y[to + i] = vec4<F>(v);
        }
    }
}
