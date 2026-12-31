// As matmul_plain.wgsl, for GPUs that like more at a time: every invocation makes 16
// rows by 4 columns of the result. The sums of a few more would leave too few registers
// for invocations to take turns while they wait for memory.
//
// Weights lie in panels of eight columns of the result, turned, see `matrix` in mod.rs.

struct P {
    rows: u32,
    x_at: u32,
    y_at: u32,
    n_in: u32,
    n_out: u32,
    stride: u32,
    x_stride: u32,
    // Channels from one row to the next.
    x_step: u32,
    // The first row, and where rows and columns of the result go, see `Into` in mod.rs.
    first: u32,
    y_stride: u32,
    y_step: u32,
    y_leap: u32,
}
var<immediate> p: P;

@group(0) @binding(0) var<storage, read> x: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<F>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> b: array<vec4<F>>;

@compute @workgroup_size(COLS / 4u, ROWS / 16u)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) me: vec3<u32>) {
    let col = id.x * COLS + me.x * 4u;
    let row = (id.y + id.z * 32768u) * ROWS + me.y * 16u;
    if row >= p.rows || col >= p.n_out { return; }
    var sums: array<vec4<f32>, 16>;
    for (var r = 0u; r < 16u; r++) { sums[r] = vec4<f32>(); }
    let m = p.n_in / 4u / TAPS;
    let w0 = col / 8u * 8u * (p.n_in / 4u) + col % 8u;
    let step = p.x_step / 4u;
    for (var tap = 0u; tap < TAPS; tap++) {
        var from_row: array<u32, 4>;
        for (var q = 0u; q < 4u; q++) { from_row[q] = p.x_at / 4u + place(row + 4u * q, tap) * step; }
        // Four steps are read at once: much of the time goes into waiting for memory.
        for (var k = 0u; k < m; k += 4u) {
            var left: array<array<vec4<F>, 16>, 4>;
            var right: array<mat4x4<F>, 4>;
            for (var i = 0u; i < 4u; i++) {
                for (var r = 0u; r < 16u; r++) { left[i][r] = x[from_row[r / 4u] + r % 4u * step + k + i]; }
            }
            for (var i = 0u; i < 4u; i++) { right[i] = columns_of(w0 + (tap * m + k + i) * 8u); }
            for (var i = 0u; i < 4u; i++) {
                for (var r = 0u; r < 16u; r++) { sums[r] += vec4<f32>(row_of(left[i][r], right[i])); }
            }
        }
    }
    for (var r = 0u; r < 16u; r++) { store(row + r, col, sums[r]); }
}

fn columns_of(at: u32) -> mat4x4<F> { return mat4x4<F>(w[at], w[at + 1u], w[at + 2u], w[at + 3u]); }

// A row times every column of t, in the order drivers take for a * transpose(t). Written out,
// packed 16-bit maths can add to two sums at a time.
fn row_of(a: vec4<F>, t: mat4x4<F>) -> vec4<F> {
    return fma(vec4<F>(a.x), t[0], fma(vec4<F>(a.y), t[1], fma(vec4<F>(a.z), t[2], a.w * t[3])));
}

fn store(row: u32, col: u32, sum: vec4<f32>) {
    if row >= p.rows { return; }
    var v = sum;
    //?BIAS v += vec4<f32>(b[col / 4u]);
    //?GELU v = gelu4(v);
    let to = p.first + row;
    let at = (p.y_at + to % p.y_stride * p.y_step + to / p.y_stride * p.y_leap + col) / 4u;
    //?ADD v += vec4<f32>(y[at]);
    y[at] = vec4<F>(v);
}

// Where the neighbour `tap` of cell `row` lies in x.
fn place(row: u32, tap: u32) -> u32 {
    //?CONV return (row / p.stride + tap / 3u) * p.x_stride + row % p.stride + tap % 3u;
    //?FLAT return row;
}
