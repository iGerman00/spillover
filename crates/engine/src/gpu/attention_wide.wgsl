// As attention.wgsl, for GPUs that like more at a time: 64 queries at a time, so that keys and
// values are read a quarter as often, and every invocation multiplies eight queries by eight
// keys. Spans and the order of all sums are those of attention.wgsl, and so are the results.

struct P {
    queries: u32,
    keys: u32,
    heads: u32,
    // First place, and steps per batch, per head and per row.
    q: vec4<u32>,
    k: vec4<u32>,
    v: vec4<u32>,
    o: vec4<u32>,
    g: vec4<u32>,
    bias_rows: u32,
    bias_cols: u32,
    scale: f32,
}
var<immediate> p: P;

@group(0) @binding(0) var<storage, read> q: array<vec4<F>>;
@group(0) @binding(1) var<storage, read> kv: array<vec4<F>>;
@group(0) @binding(2) var<storage, read_write> o: array<vec4<F>>;
//?BIAS @group(0) @binding(3) var<storage, read> bias: array<vec4<F>>;
//?GATE @group(0) @binding(4) var<storage, read> gate: array<F>;
//?GAIN @group(0) @binding(5) var<storage, read> gain: array<F>;

const QUERIES = 64u;
const FOURS = SPAN / 4u;
// By query, then key: scores, then shares in their place. Shares of 16 bits fill half of it,
// and one number for the whole query lies behind the first four. 16 KB in all, so that four
// groups fit into the memory of a compute unit of AMD's, which take turns while they wait.
var<workgroup> score: array<vec4<f32>, QUERIES * FOURS>;

// Eight queries by PART channels of the result for every invocation.
const PARTS = QUERIES / 8u;
const PART = HEAD / 4u / BESIDE;

@compute @workgroup_size(TEAM)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    let first = id.x * QUERIES;
    let place = vec4<u32>(1u, id.z, id.y, 0u);
    let q0 = (dot(p.q, place) + first * p.q.w) / 4u;
    let k0 = dot(p.k, place) / 4u;
    let v0 = dot(p.v, place) / 4u;
    let qs = p.q.w / 4u;
    let ks = p.k.w / 4u;
    let vs = p.v.w / 4u;
    let row = me / BESIDE * 8u;
    let lane = me % BESIDE * PART;
    var found: array<array<vec4<f32>, PART>, 8>;
    for (var r = 0u; r < 8u; r++) { for (var c = 0u; c < PART; c++) { found[r][c] = vec4<f32>(); } }
    var top = -1e30;
    var sum_all = 0.0;

    for (var j0 = 0u; j0 < p.keys; j0 += SPAN) {
        let n = min(SPAN, p.keys - j0);
        workgroupBarrier();
        for (var i = me; i < QUERIES * SPAN / 64u; i += TEAM) {
            let r = i / 8u * 8u;
            let j = i % 8u * 8u;
            if first + r >= p.queries { continue; }
            let a = q0 + r * qs;
            let b = k0 + (j0 + j) * ks;
            var s00 = mat4x4<f32>();
            var s01 = mat4x4<f32>();
            var s10 = mat4x4<f32>();
            var s11 = mat4x4<f32>();
            // Two steps are read at once: most of the time goes into waiting for memory.
            for (var c = 0u; c < HEAD / 4u && j < n; c += 2u) {
                let q0 = array(queries(a + c, qs), queries(a + c + 1u, qs));
                let q1 = array(queries(a + 4u * qs + c, qs), queries(a + 4u * qs + c + 1u, qs));
                let k0 = array(keys(b + c, ks), keys(b + c + 1u, ks));
                let k1 = array(keys(b + 4u * ks + c, ks), keys(b + 4u * ks + c + 1u, ks));
                s00 += product(q0[0], k0[0]);
                s01 += product(q0[0], k1[0]);
                s10 += product(q1[0], k0[0]);
                s11 += product(q1[0], k1[0]);
                s00 += product(q0[1], k0[1]);
                s01 += product(q0[1], k1[1]);
                s10 += product(q1[1], k0[1]);
                s11 += product(q1[1], k1[1]);
            }
            // Keys past the end score so little that their shares are 0. Telling them apart later,
            // for a whole row at once, took more scalar registers than there are, and with spilled
            // ones Mesa 26.3 got some sums wrong.
            let past0 = j + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(n);
            let past1 = j + vec4<u32>(4u, 5u, 6u, 7u) >= vec4<u32>(n);
            for (var l = 0u; l < 4u; l++) {
                let at = (r + l) * FOURS + j / 4u;
                score[at] = select(s00[l], vec4<f32>(-1e30), past0);
                score[at + 1u] = select(s01[l], vec4<f32>(-1e30), past1);
                score[at + 4u * FOURS] = select(s10[l], vec4<f32>(-1e30), past0);
                score[at + 4u * FOURS + 1u] = select(s11[l], vec4<f32>(-1e30), past1);
            }
        }
        workgroupBarrier();
        if me < QUERIES && first + me < p.queries {
            // Read all at once, or every read would be waited for.
            var s: array<vec4<f32>, FOURS>;
            for (var l = 0u; l < FOURS; l++) { s[l] = scored(id.y, first, me, j0, 4u * l); }
            var high = vec4<f32>(-1e30);
            for (var l = 0u; l < FOURS; l++) { high = max(high, s[l]); }
            let t = max(top, max(max(high.x, high.y), max(high.z, high.w)));
            let less = exp(top - t);
            top = t;
            var sum = vec4<f32>();
            for (var l = 0u; l < FOURS; l++) {
                s[l] = exp(s[l] - top);
                sum += s[l];
            }
            for (var l = 0u; l < FOURS; l++) { put(me * FOURS + l, s[l]); }
            put_aside(me, less);
            var all = sum_all * less;
            all += sum.x;
            all += sum.y;
            all += sum.z;
            all += sum.w;
            sum_all = all;
        }
        workgroupBarrier();
        if me < PARTS * BESIDE && first + row < p.queries {
            var s: array<array<vec4<f32>, PART>, 8>;
            for (var r = 0u; r < 8u; r++) { for (var c = 0u; c < PART; c++) { s[r][c] = vec4<f32>(); } }
            // Eight values are read at once. Those past the end count nothing.
            for (var j = 0u; j < n; j += 8u) {
                var v: array<array<vec4<f32>, PART>, 8>;
                for (var l = 0u; l < 8u; l++) {
                    let at = v0 + (j0 + min(j + l, n - 1u)) * vs + lane;
                    for (var c = 0u; c < PART; c++) { v[l][c] = vec4<f32>(kv[at + c]); }
                }
                var e: array<array<vec4<f32>, 2>, 8>;
                for (var r = 0u; r < 8u; r++) { for (var l = 0u; l < 2u; l++) { e[r][l] = share((row + r) * FOURS + j / 4u + l); } }
                for (var l = 0u; l < 8u; l++) {
                    for (var c = 0u; c < PART; c++) {
                        for (var r = 0u; r < 8u; r++) { s[r][c] += e[r][l / 4u][l % 4u] * v[l][c]; }
                    }
                }
            }
            for (var r = 0u; r < 8u; r++) {
                let less = put_by(row + r);
                for (var c = 0u; c < PART; c++) { found[r][c] = found[r][c] * less + s[r][c]; }
            }
        }
    }

    workgroupBarrier();
    if me < QUERIES { put_aside(me, sum_all); }
    workgroupBarrier();
    if me >= PARTS * BESIDE { return; }
    let last = first + row;
    var all: array<f32, 8>;
    for (var r = 0u; r < 8u; r++) { all[r] = put_by(row + r); }
    //?GAIN let more = f32(gain[id.y]);
    //?GAIN var own: array<array<vec4<f32>, PART>, 8>;
    //?GAIN for (var r = 0u; r < 8u; r++) { for (var c = 0u; c < PART; c++) { own[r][c] = vec4<f32>(kv[v0 + (last + r) * vs + lane + c]); } }
    //?GATE var open: array<f32, 8>;
    //?GATE for (var r = 0u; r < 8u; r++) { open[r] = f32(gate[dot(p.g, place) + (last + r) * p.g.w]); }
    for (var r = 0u; r < 8u; r++) {
        for (var c = 0u; c < PART; c++) {
            var value = found[r][c] / all[r];
            //?GAIN value += more * own[r][c];
            //?GATE value *= sigmoid(open[r]);
            if last + r < p.queries { o[(dot(p.o, place) + (last + r) * p.o.w) / 4u + lane + c] = vec4<F>(value); }
        }
    }
}

// Scores of query `me` of this group and four keys from `j0 + j`.
fn scored(head: u32, first: u32, me: u32, j0: u32, j: u32) -> vec4<f32> {
    var s = score[me * FOURS + j / 4u] * p.scale;
    //?BIAS s += vec4<f32>(bias[((head * p.bias_rows + first + me) * p.bias_cols + j0 + j) / 4u]);
    return s;
}

// Shares of four keys, and the number put aside for a query.
fn put(at: u32, e: vec4<f32>) { let v = bitcast<vec2<f32>>(vec4<f16>(e)); score[at] = vec4<f32>(v, 0.0, 0.0); }
fn share(at: u32) -> vec4<f32> { return vec4<f32>(bitcast<vec4<f16>>(score[at].xy)); }
fn put_aside(row: u32, v: f32) { score[row * FOURS].z = v; }
fn put_by(row: u32) -> f32 { return score[row * FOURS].z; }

// The same four channels of four queries, or keys.
fn queries(at: u32, step: u32) -> mat4x4<F> { return mat4x4<F>(q[at], q[at + step], q[at + 2u * step], q[at + 3u * step]); }
fn keys(at: u32, step: u32) -> mat4x4<F> { return mat4x4<F>(kv[at], kv[at + step], kv[at + 2u * step], kv[at + 3u * step]); }

// Every row of a times every row of c.
fn product(a: mat4x4<F>, c: mat4x4<F>) -> mat4x4<f32> {
    return mat4x4<f32>(vec4<f32>(a[0] * c), vec4<f32>(a[1] * c), vec4<f32>(a[2] * c), vec4<f32>(a[3] * c));
}
