//! Puts shaders together: number types, sizes, optional lines, and the parts
//! that use matrix units, written out tile by tile.

use std::fmt::Write;

use wgpu::CooperativeScalarType::{F16, F32};

/// What the GPU can do that the shaders care about.
#[derive(Debug, Clone, Copy)]
pub struct Abilities {
    /// 16-bit floats.
    pub half: bool,
    /// Side of the square tiles its matrix units multiply, and whether they add up in 32 bits.
    pub tile: Option<(u32, bool)>,
    /// Whether tiles are read from arrays of single numbers. Metal cannot read them from
    /// arrays of four, and counts the steps between rows in single numbers.
    pub single: bool,
    /// Invocations that work on a tile together.
    pub together: u32,
    /// Side of the square blocks a workgroup multiplies.
    pub block: u32,
    /// Whether subgroups can be told apart, which the lean shaders need.
    pub teams: bool,
    /// How to use them, if they are faster.
    pub product: Option<Product>,
    pub look: Option<Look>,
    /// Whether 16 rows and 64 queries at a time are faster than fewer, with weights and rows
    /// laid out for that.
    pub wide: bool,
}

/// A way to multiply matrices with `matmul_lean.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Product {
    /// Part of the result every subgroup makes.
    pub rows: u32,
    pub cols: u32,
    /// Subgroups that share a workgroup, below and beside each other.
    pub down: u32,
    pub across: u32,
    /// Tiles read from a row at a time. Caches are small, and a row is not in them for long.
    pub step: u32,
}

impl Product {
    pub const fn new(rows: u32, cols: u32, down: u32, across: u32, step: u32) -> Self {
        Self { rows, cols, down, across, step }
    }

    /// For results of any width.
    pub const NARROW: Self = Self::new(32, 16, 1, 1, 4);

    pub const ALL: [Self; 3] = [Self::new(32, 32, 1, 1, 4), Self::new(32, 32, 2, 1, 4), Self::new(32, 16, 2, 2, 4)];
}

/// A way to look at keys with `attention_lean.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Look {
    /// Keys at a time.
    pub span: u32,
    /// Subgroups that share a workgroup, with 16 queries each.
    pub teams: u32,
    /// Whether queries stay in registers instead of being read for every span.
    pub hold: bool,
}

impl Look {
    const fn new(span: u32, teams: u32, hold: bool) -> Self {
        Self { span, teams, hold }
    }

    pub const ALL: [Self; 3] = [Self::new(32, 1, false), Self::new(32, 1, true), Self::new(64, 1, true)];
}

impl Abilities {
    pub fn of(adapter: &wgpu::Adapter) -> Self {
        // For trying what other GPUs do: "single" reads tiles as Metal does, "half" gives up
        // matrix units, anything else 16-bit floats as well.
        let plain = std::env::var("SPILLOVER_PLAIN").ok();
        let has = |f| adapter.features().contains(f);
        let half = has(wgpu::Features::SHADER_F16) && plain.as_deref().is_none_or(|p| p == "half" || p == "single");
        let info = adapter.get_info();
        let metal = info.backend == wgpu::Backend::Metal;
        // Other GPUs in Macs claim to have matrix units, too.
        let fit = !metal || info.name.starts_with("Apple");
        let mut tile = None;
        if half && fit && plain.as_deref().is_none_or(|p| p == "single") && has(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
            let all = adapter.cooperative_matrix_properties();
            for (size, wide) in [(16, true), (16, false), (8, true), (8, false)] {
                let sum = if wide { F32 } else { F16 };
                if tile.is_none() && all.iter().any(|p| (p.m_size, p.n_size, p.k_size) == (size, size, size) && p.ab_type == F16 && p.cr_type == sum) {
                    tile = Some((size, wide));
                }
            }
        }
        // Tiles are shared by a subgroup, which has to fill a workgroup.
        let together = match tile {
            // They are 32 on all of Apple's, which wgpu does not know.
            Some(_) if metal => 32,
            Some(_) => info.subgroup_max_size.clamp(16, 128),
            None => 64,
        };
        // Only a wish: they are used if they turn out right and faster. Other vendors keep what they
        // had, as nobody tried. SPILLOVER_WIDE is for trying it elsewhere (1), or without (0).
        let wide = match std::env::var("SPILLOVER_WIDE").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => info.vendor == 0x1002,
        };
        let wide = wide && half && tile.is_none() && adapter.limits().max_compute_workgroup_storage_size >= 16384;
        let single = metal || plain.as_deref() == Some("single");
        let teams = single && tile.is_some() && has(wgpu::Features::SUBGROUP);
        Self { half, tile, single, together, block: 64, teams, product: None, look: None, wide }.sized()
    }

    /// Without matrix units or wide kernels.
    pub fn plain(self) -> Self {
        Self { tile: None, together: 64, teams: false, product: None, look: None, wide: false, ..self }.sized()
    }

    /// Metal gets small blocks, as all sums of a block have to fit into registers.
    fn sized(self) -> Self {
        Self { block: if self.tile.is_some() && self.single { 32 } else { 64 }, ..self }
    }
}

fn source(kernel: &str) -> &'static str {
    match kernel {
        "matmul" => include_str!("matmul.wgsl"),
        "matmul_plain" => include_str!("matmul_plain.wgsl"),
        "matmul_wide" => include_str!("matmul_wide.wgsl"),
        "matmul_lean" => include_str!("matmul_lean.wgsl"),
        "attention" => include_str!("attention.wgsl"),
        "attention_wide" => include_str!("attention_wide.wgsl"),
        "attention_lean" => include_str!("attention_lean.wgsl"),
        "norm" => include_str!("norm.wgsl"),
        "rotary" => include_str!("rotary.wgsl"),
        "halve" => include_str!("halve.wgsl"),
        "silu" => include_str!("silu.wgsl"),
        "slide" => include_str!("slide.wgsl"),
        "border" => include_str!("border.wgsl"),
        "pool" => include_str!("pool.wgsl"),
        "between" => include_str!("between.wgsl"),
        "blend" => include_str!("blend.wgsl"),
        "spread" => include_str!("spread.wgsl"),
        "stretch" => include_str!("stretch.wgsl"),
        "thin" => include_str!("thin.wgsl"),
        _ => unreachable!("there is no kernel {kernel}"),
    }
}

pub fn build(kernel: &str, flags: &[&str], numbers: &[(&str, u32)], able: &Abilities) -> String {
    let number = |name: &str| numbers.iter().find(|(n, _)| *n == name).map_or(0, |(_, v)| *v);
    let uses_tiles = able.tile.is_some() && matches!(kernel, "matmul" | "attention" | "matmul_lean" | "attention_lean");
    let mut flags = flags.to_vec();
    flags.push(if uses_tiles { "TILES" } else { "PLAIN" });
    flags.push(if uses_tiles && able.single { "SINGLE" } else { "FOURS" });
    let per = if able.single { "" } else { " / 4u" };
    let mut out = String::new();
    if able.half {
        out += "enable f16;\n";
    }
    if uses_tiles {
        out += "enable wgpu_cooperative_matrix;\n";
    }
    out += if able.half { "alias F = f16;\n" } else { "alias F = f32;\n" };
    out += if able.half && !able.tile.is_none_or(|t| t.1) { "alias R = f16;\n" } else { "alias R = f32;\n" };
    let _ = writeln!(out, "const GROUP = {}u;", able.together);
    for (name, value) in numbers {
        let _ = writeln!(out, "const {name} = {value}u;");
    }
    if let Some((tile, _)) = able.tile {
        let _ = writeln!(out, "const TILE = {tile}u;");
    }
    out += include_str!("common.wgsl");
    let place = if flags.contains(&"COPY") { "x" } else { "y" };
    for line in source(kernel).lines() {
        let bare = line.trim_start();
        if let Some(rest) = bare.strip_prefix("//?") {
            let (flag, code) = rest.split_once(' ').unwrap_or((rest, ""));
            if flags.contains(&flag) {
                out += code;
            }
        } else if let Some(part) = bare.strip_prefix("//#") {
            if let (true, Some((tile, _))) = (uses_tiles, able.tile) {
                let lean = kernel.ends_with("_lean");
                out += &match part {
                    "MULTIPLY" if lean => product_lean(tile, number("ROWS"), number("COLS"), number("STEP")),
                    "SCORES" if lean => scores_lean(tile, number("HEAD"), number("HOLD") > 0),
                    "GATHER" if lean => gather_lean(tile, number("HEAD")),
                    "START" => {
                        let held = if number("HOLD") > 0 { queries(tile, number("HEAD")) } else { String::new() };
                        sums(16 / tile, number("HEAD") / tile, tile) + &held
                    }
                    "SHRINK" => shrink(tile, number("HEAD")),
                    "PUT" => put_look(tile, number("HEAD")),
                    "MULTIPLY" => product(tile, number("ROWS"), number("COLS"), flags.contains(&"CONV"), per),
                    "SCORES" => scores(tile, number("HEAD"), per),
                    "GATHER" => gather(tile, number("HEAD"), per),
                    _ => unreachable!("there is no part {part}"),
                };
            }
        } else {
            out += line;
        }
        out.push('\n');
    }
    let out = out.replace("SOURCE", place);
    if able.half { out } else { unpacked(&out) }
}

/// The same shader for GPUs without 16-bit floats, which are then stored in pairs: every
/// access to a tensor unpacks or packs them.
fn unpacked(shader: &str) -> String {
    let mut out = String::from(
        "fn fetch(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }\n\
         fn fetch_one(v: u32, i: u32) -> f32 { return unpack2x16float(v)[i % 2u]; }\n\
         fn keep(v: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw)); }\n",
    );
    let (mut fours, mut ones) = (Vec::new(), Vec::new());
    for line in shader.lines() {
        let name = |l: &'static str| line.strip_suffix(l).filter(|l| l.trim_start().starts_with("@group")).and_then(|l| l.rsplit(' ').next());
        if let Some(name) = name(": array<vec4<F>>;") {
            fours.push(name);
            out += &line.replace("vec4<F>", "vec2<u32>");
        } else if let Some(name) = name(": array<F>;") {
            ones.push(name);
            out += &line.replace("array<F>", "array<u32>");
        } else {
            out += &accesses(line, &fours, &ones);
        }
        out.push('\n');
    }
    out
}

fn accesses(code: &str, fours: &[&str], ones: &[&str]) -> String {
    let part_of_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::new();
    let mut rest = code;
    while let Some(open) = rest.find('[') {
        let before = &rest[..open];
        let start = before.rfind(|c| !part_of_name(c)).map_or(0, |i| i + 1);
        let name = &before[start..];
        let known = !before[..start].ends_with('.') && (fours.contains(&name) || ones.contains(&name));
        if !known {
            out += &rest[..=open];
            rest = &rest[open + 1..];
            continue;
        }
        let mut depth = 0;
        let close = rest[open..].find(|c| {
            depth += (c == '[') as i32 - (c == ']') as i32;
            depth == 0
        });
        let close = open + close.expect("brackets close on their line");
        let place = accesses(&rest[open + 1..close], fours, ones);
        out += &before[..start];
        rest = &rest[close + 1..];
        if ones.contains(&name) {
            out += &format!("fetch_one({name}[({place}) / 2u], {place})");
        } else if let Some(value) = rest.strip_prefix(" = ") {
            let end = value.find(';').expect("statements end on their line");
            out += &format!("{name}[{place}] = keep({})", accesses(&value[..end], fours, ones));
            rest = &value[end..];
        } else {
            out += &format!("fetch({name}[{place}])");
        }
    }
    out + rest
}

/// A matrix for sums, starting at zero.
fn zero(name: &str, t: u32) -> String {
    format!("var {name} = coop_mat{t}x{t}<R, C>();\n")
}

/// Matrices for all sums of a block.
fn sums(down: u32, across: u32, t: u32) -> String {
    (0..down).flat_map(|r| (0..across).map(move |c| zero(&format!("c{r}_{c}"), t))).collect()
}

/// Leaves two tiles at a time, side by side, in `tiles`, and has `what` done with them.
fn leave(down: u32, across: u32, t: u32, back: bool, what: impl Fn(u32, u32, u32) -> String) -> String {
    let mut s = String::new();
    for r in 0..down {
        for c in (0..across).step_by(2) {
            let count = 2.min(across - c);
            for i in 0..count {
                let _ = writeln!(s, "coopStoreT(c{r}_{}, &tiles[own + {}u], {t}u);", c + i, i * t * t);
            }
            let _ = writeln!(s, "workgroupBarrier();\n{}\nworkgroupBarrier();", what(r, c, count));
            for i in (0..count).filter(|_| back) {
                let _ = writeln!(s, "c{r}_{} = coopLoadT<coop_mat{t}x{t}<R, C>>(&tiles[own + {}u], {t}u);", c + i, i * t * t);
            }
        }
    }
    s
}

fn product_lean(t: u32, rows: u32, cols: u32, step: u32) -> String {
    let (down, across) = (rows / t, cols / t);
    let mut s = sums(down, across, t);
    s += "let n = p.n_in / TAPS;\nfor (var tap = 0u; tap < TAPS; tap++) {\n";
    for r in 0..down {
        let _ = writeln!(s, "let x{r} = place(row + {}u, tap);", r * t);
    }
    s += "let w0 = col * p.n_in + tap * n;\nvar k = 0u;\n";
    // What is left when rows do not divide into so many tiles is read tile by tile.
    for step in if step > 1 { vec![step, 1] } else { vec![1] } {
        let _ = writeln!(s, "for (; k + {0}u <= n; k += {0}u) {{", step * t);
        for r in 0..down {
            for i in 0..step {
                let _ = writeln!(s, "let a{r}_{i} = coopLoadT<coop_mat{t}x{t}<F, A>>(&x[x{r} + k + {}u], n);", i * t);
            }
        }
        for c in 0..across {
            for i in 0..step {
                let _ = writeln!(s, "let b{c}_{i} = coopLoad<coop_mat{t}x{t}<F, B>>(&w[w0 + {}u * p.n_in + k + {}u], p.n_in);", c * t, i * t);
            }
        }
        for i in 0..step {
            for r in 0..down {
                for c in 0..across {
                    let _ = writeln!(s, "c{r}_{c} = coopMultiplyAdd(a{r}_{i}, b{c}_{i}, c{r}_{c});");
                }
            }
        }
        s += "}\n";
    }
    s += "}\n";
    s + &leave(down, across, t, false, |r, c, count| format!("put(own, lane, row + {}u, col + {}u, {count}u);", r * t, c * t))
}

fn queries(t: u32, head: u32) -> String {
    let mut s = String::new();
    for r in 0..16 / t {
        for c in 0..head / t {
            let _ = writeln!(s, "let q{r}_{c} = coopLoadT<coop_mat{t}x{t}<F, A>>(&q[q0 + {}u * p.q.w + {}u], p.q.w);", r * t, c * t);
        }
    }
    s
}

fn scores_lean(t: u32, head: u32, held: bool) -> String {
    let mut s = String::from("{\n");
    if !held {
        s += &queries(t, head);
    }
    let _ = writeln!(s, "for (var j = 0u; j < n; j += {t}u) {{\nlet at = k0 + (j0 + j) * p.k.w;");
    for r in 0..16 / t {
        s += &zero(&format!("s{r}"), t);
    }
    for c in 0..head / t {
        let _ = writeln!(s, "let b{c} = coopLoad<coop_mat{t}x{t}<F, B>>(&kv[at + {}u], p.k.w);", c * t);
        for r in 0..16 / t {
            let _ = writeln!(s, "s{r} = coopMultiplyAdd(q{r}_{c}, b{c}, s{r});");
        }
    }
    for r in 0..16 / t {
        let _ = writeln!(s, "coopStore(s{r}, &score[spans + j * 16u + {}u], 16u);", r * t);
    }
    s + "}\n}\n"
}

fn gather_lean(t: u32, head: u32) -> String {
    let mut s = format!("for (var j = 0u; j < n; j += {t}u) {{\nlet at = v0 + (j0 + j) * p.v.w;\n");
    for r in 0..16 / t {
        let _ = writeln!(s, "let a{r} = coopLoad<coop_mat{t}x{t}<F, A>>(&prob[spans + j * 16u + {}u], 16u);", r * t);
    }
    for c in 0..head / t {
        let _ = writeln!(s, "let b{c} = coopLoadT<coop_mat{t}x{t}<F, B>>(&kv[at + {}u], p.v.w);", c * t);
        for r in 0..16 / t {
            let _ = writeln!(s, "c{r}_{c} = coopMultiplyAdd(a{r}, b{c}, c{r}_{c});");
        }
    }
    s + "}\n"
}

fn shrink(t: u32, head: u32) -> String {
    leave(16 / t, head / t, t, true, |r, _, count| format!("fade(own, lane, rows + {}u, {count}u);", r * t))
}

fn put_look(t: u32, head: u32) -> String {
    leave(16 / t, head / t, t, false, |r, c, count| format!("put(id, own, lane, first, rows, {}u, {}u, v0, {count}u);", r * t, c * t))
}

fn product(t: u32, rows: u32, cols: u32, conv: bool, per: &str) -> String {
    let mut s = String::new();
    let (down, across) = (rows / t, cols / t);
    for r in 0..down {
        for c in 0..across {
            s += &zero(&format!("c{r}_{c}"), t);
        }
    }
    s += "let n = p.n_in / TAPS;\nfor (var tap = 0u; tap < TAPS; tap++) {\n";
    for r in 0..down {
        let _ = if conv {
            writeln!(s, "let r{r} = row + {}u; let x{r} = ((r{r} / p.stride + tap / 3u) * p.x_stride + r{r} % p.stride + tap % 3u) * n;", r * t)
        } else {
            writeln!(s, "let x{r} = p.x_at + (row + {}u) * n;", r * t)
        };
    }
    let _ = writeln!(s, "for (var k = 0u; k < n; k += {t}u) {{");
    for r in 0..down {
        let _ = writeln!(s, "let a{r} = coopLoadT<coop_mat{t}x{t}<F, A>>(&x[(x{r} + k){per}], n{per});");
    }
    for c in 0..across {
        let _ = writeln!(s, "let b{c} = coopLoad<coop_mat{t}x{t}<F, B>>(&w[((col + {}u) * p.n_in + tap * n + k){per}], p.n_in{per});", c * t);
    }
    for r in 0..down {
        for c in 0..across {
            let _ = writeln!(s, "c{r}_{c} = coopMultiplyAdd(a{r}, b{c}, c{r}_{c});");
        }
    }
    s += "}\n}\n";
    for r in 0..down {
        for c in 0..across {
            let _ = writeln!(s, "coopStoreT(c{r}_{c}, &block[{}u{per}], COLS{per});", (r * cols + c) * t);
        }
    }
    s
}

fn scores(t: u32, head: u32, per: &str) -> String {
    let mut s = String::from("{\n");
    for r in 0..16 / t {
        for c in 0..head / t {
            let _ = writeln!(s, "let a{r}_{c} = coopLoadT<coop_mat{t}x{t}<F, A>>(&q[(q0 + {}u * p.q.w + {}u){per}], p.q.w{per});", r * t, c * t);
        }
    }
    let _ = writeln!(s, "for (var j = 0u; j < n; j += {t}u) {{\nlet at = k0 + (j0 + j) * p.k.w;");
    for r in 0..16 / t {
        s += &zero(&format!("c{r}"), t);
    }
    for c in 0..head / t {
        let _ = writeln!(s, "let b{c} = coopLoad<coop_mat{t}x{t}<F, B>>(&kv[(at + {}u){per}], p.k.w{per});", c * t);
        for r in 0..16 / t {
            let _ = writeln!(s, "c{r} = coopMultiplyAdd(a{r}_{c}, b{c}, c{r});");
        }
    }
    for r in 0..16 / t {
        let _ = writeln!(s, "coopStore(c{r}, &score[j * 16u + {}u], 16u);", r * t);
    }
    s + "}\n}\n"
}

fn gather(t: u32, head: u32, per: &str) -> String {
    let mut s = String::from("{\n");
    for r in 0..16 / t {
        for c in 0..head / t {
            s += &zero(&format!("c{r}_{c}"), t);
        }
    }
    let _ = writeln!(s, "for (var j = 0u; j < n; j += {t}u) {{\nlet at = v0 + (j0 + j) * p.v.w;");
    for r in 0..16 / t {
        let _ = writeln!(s, "let a{r} = coopLoad<coop_mat{t}x{t}<F, A>>(&prob[j * 16u + {}u], 16u);", r * t);
    }
    for c in 0..head / t {
        let _ = writeln!(s, "let b{c} = coopLoadT<coop_mat{t}x{t}<F, B>>(&kv[(at + {}u){per}], p.v.w{per});", c * t);
        for r in 0..16 / t {
            let _ = writeln!(s, "c{r}_{c} = coopMultiplyAdd(a{r}, b{c}, c{r}_{c});");
        }
    }
    s += "}\n";
    for r in 0..16 / t {
        for c in 0..head / t {
            let _ = writeln!(s, "coopStoreT(c{r}_{c}, &part[{}u * HEAD + {}u], HEAD);", r * t, c * t);
        }
    }
    s + "}\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::back::{hlsl, msl, spv};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    const KERNELS: &[(&str, &[&[&str]])] = &[
        ("matmul", &[&["FLAT"], &["FLAT", "BIAS", "ADD"], &["FLAT", "BIAS", "GELU"], &["CONV", "BIAS"]]),
        ("matmul_plain", &[&["FLAT"], &["FLAT", "BIAS", "ADD"], &["FLAT", "BIAS", "GELU"], &["CONV", "BIAS"]]),
        ("attention", &[&[], &["BIAS"], &["GATE"], &["GATE", "GAIN"]]),
        ("matmul_lean", &[&["FLAT"], &["FLAT", "BIAS", "ADD"], &["FLAT", "BIAS", "GELU"], &["CONV", "BIAS"]]),
        ("matmul_wide", &[&["FLAT"], &["FLAT", "BIAS", "ADD"], &["FLAT", "BIAS", "GELU"], &["CONV", "BIAS"]]),
        ("attention_wide", &[&[], &["BIAS"], &["GATE"], &["GATE", "GAIN"]]),
        ("attention_lean", &[&[], &["BIAS"], &["GATE"], &["GATE", "GAIN"]]),
        ("norm", &[&[], &["LAYER"], &["COPY"], &["LAYER", "COPY"]]),
        ("rotary", &[&[]]),
        ("halve", &[&["GATEVALUE"], &["VALUEGATE"], &["GLU"]]),
        ("silu", &[&[]]),
        ("slide", &[&[]]),
        ("border", &[&[]]),
        ("pool", &[&[]]),
        ("between", &[&[]]),
        ("blend", &[&[]]),
        ("spread", &[&[]]),
        ("stretch", &[&[]]),
        ("thin", &[&[]]),
    ];

    /// Every shader has to be valid, and translate for every system, on GPUs with
    /// and without matrix units and 16-bit floats.
    #[test]
    fn shaders_translate_everywhere() {
        let gpus = [
            Abilities { half: true, tile: Some((16, true)), single: false, together: 32, block: 64, teams: false, product: None, look: None, wide: false },
            Abilities { half: true, tile: Some((16, false)), single: false, together: 64, block: 64, teams: false, product: None, look: None, wide: false },
            Abilities { half: true, tile: Some((8, true)), single: true, together: 32, block: 32, teams: false, product: None, look: None, wide: false },
            Abilities { half: true, tile: Some((8, false)), single: true, together: 32, block: 32, teams: false, product: None, look: None, wide: false },
            Abilities { half: true, tile: None, single: true, together: 64, block: 64, teams: false, product: None, look: None, wide: false },
            Abilities { half: true, tile: None, single: false, together: 64, block: 64, teams: false, product: None, look: None, wide: true },
            Abilities { half: false, tile: None, single: false, together: 64, block: 64, teams: false, product: None, look: None, wide: false },
        ];
        for able in &gpus {
            for (kernel, variants) in KERNELS {
                let lean = kernel.ends_with("_lean");
                if lean && !(able.single && able.tile.is_some()) || (*kernel == "matmul" && able.tile.is_none()) || (*kernel == "matmul_plain" && able.tile.is_some()) || (kernel.ends_with("_wide") && !able.wide) {
                    continue;
                }
                for flags in *variants {
                    for head in if kernel.starts_with("attention") { &[32, 64, 80][..] } else { &[0] } {
                        let taps = if flags.contains(&"CONV") { 9 } else { 1 };
                        for step in if lean { &[1, 4][..] } else { &[1] } {
                            let mut numbers = vec![("ROWS", 32), ("COLS", 32), ("TAPS", taps), ("HEAD", *head), ("SPAN", 256), ("TEAM", 80), ("BESIDE", if *head > 32 { head / 8 } else { 8 })];
                            if lean {
                                numbers.extend([("DOWN", 2), ("ACROSS", 2), ("STEP", *step), ("TEAMS", 2), ("HOLD", *step / 4)]);
                            }
                            let text = build(kernel, flags, &numbers, able);
                            let name = format!("{kernel} {flags:?} {step} {able:?}");
                            let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                            let info = Validator::new(ValidationFlags::all(), Capabilities::all())
                                .validate(&module)
                                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                            spv::write_vec(&module, &info, &spv::Options { lang_version: (1, 6), ..Default::default() }, None).unwrap_or_else(|e| panic!("{name}: {e}"));
                            let metal = msl::Options { lang_version: (3, 0), fake_missing_bindings: true, zero_initialize_workgroup_memory: false, ..Default::default() };
                            let (text, _) = msl::write_string(&module, &info, &metal, &Default::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
                            // Where to put them for `check-metal.py`.
                            if let Some(folder) = std::env::var_os("SPILLOVER_METAL").filter(|_| able.single) {
                                let file = format!("{kernel}{step}-{}-{head}-{}.metal", flags.join("-"), able.tile.map_or("plain".into(), |t| format!("{}{}", t.0, t.1)));
                                std::fs::write(std::path::Path::new(&folder).join(file), text).unwrap();
                            }
                            if able.tile.is_none() {
                                let mut out = String::new();
                                let options = hlsl::Options {
                                    shader_model: hlsl::ShaderModel::V6_2,
                                    fake_missing_bindings: true,
                                    immediates_target: Some(Default::default()),
                                    ..Default::default()
                                };
                                hlsl::Writer::new(&mut out, &options, &Default::default()).write(&module, &info, None).unwrap_or_else(|e| panic!("{name}: {e}"));
                            }
                        }
                    }
                }
            }
        }
    }
}
