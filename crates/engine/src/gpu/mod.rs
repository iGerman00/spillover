//! The networks on the GPU, in 16-bit floats where the GPU has them.
//!
//! The shaders are written once, in WGSL, and `wgpu` runs them on Vulkan, Metal
//! and Direct3D 12. Matrix products use the matrix units of recent GPUs
//! ("cooperative matrices"); GPUs without them get plain shaders.

mod shader;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::Error;
use crate::checkpoint::Floats;
use crate::model::{BINS, FEATURES, PATCHES};
use crate::net::{Activation, Adapter, Axis, Backend, Block, Conv, Downsample, GatedConv, Grid, Linear, Norm, Rotary, Spectral, TILE, pad};

pub use shader::Abilities;
use shader::{Look, Product};

/// Bytes of a stored number. GPUs that cannot calculate with 16 bits unpack them.
const NUMBER: u64 = 2;
/// Room after every tensor, since blocks of a product may reach past its last row.
const SLACK: u64 = 16 * 8192 * 4;
/// Largest tensor made between two layers of a feed-forward network.
const SLICE: u64 = 192 << 20;
/// Seconds one submission may take at most. Longer ones make the desktop stutter, and
/// Windows resets a GPU that is busy for two.
const TURN: f64 = 0.1;

/// Channels left free after every row that only matrices read, and after queries, keys and
/// values, whose heads should start where cache lines do.
const ROOM: usize = 32;
const SEQUENCE_ROOM: usize = 64;

/// Where rows of a product go. `at` is the first place, and rows are cells of a grid:
/// `step` channels lie between neighbours in a frame of `stride` cells, `leap` between
/// frames.
#[derive(Clone, Copy)]
struct Into {
    at: usize,
    stride: usize,
    step: usize,
    leap: usize,
}

impl Into {
    /// Rows `step` channels apart.
    fn rows(at: usize, step: usize) -> Self {
        Self { at, stride: 1, step: 0, leap: step }
    }

    /// Where row `row` goes.
    fn place(self, row: usize) -> usize {
        self.at + row % self.stride * self.step + row / self.stride * self.leap
    }
}

type Shelf = Rc<RefCell<Vec<wgpu::Buffer>>>;

/// Memory for activations. It goes back on the shelf when dropped.
pub struct Tensor {
    /// May be larger than was asked for.
    buffer: wgpu::Buffer,
    count: usize,
    shelf: Shelf,
}

impl Drop for Tensor {
    fn drop(&mut self) {
        self.shelf.borrow_mut().push(self.buffer.clone());
    }
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    able: Abilities,
    pipelines: RefCell<HashMap<String, wgpu::ComputePipeline>>,
    shelf: Shelf,
    commands: RefCell<Option<wgpu::CommandEncoder>>,
    waiting: Cell<u32>,
    /// Bytes of weights on their way to the GPU.
    travelling: Cell<usize>,
    /// Kernels run since this was opened, if its driver minds. See [`Backend::worked`].
    runs: Option<Cell<u32>>,
    /// Multiplications recorded since the last submission, and how many fit into a [`TURN`].
    work: Cell<f64>,
    turn: Cell<f64>,
    /// What fits while the GPU is cool, which is the most there ever is.
    cool: Cell<f64>,
    lost: Arc<std::sync::Mutex<Option<String>>>,
    /// Bytes of its own memory, if it has some and says how much.
    pub memory: Option<u64>,
    /// Time per kernel, when asked for with SPILLOVER_PROFILE.
    profile: Option<RefCell<HashMap<String, (u32, Duration)>>>,
}

// SAFETY: the `Rc`s are reachable only through the `Gpu` and its tensors, which
// always move between threads together, inside one `Splitter`.
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Send for Tensor {}

/// Every way to reach a GPU that will do, the best first, and what people know it by. One GPU
/// may have several drivers.
fn adapters() -> Vec<(wgpu::Adapter, String)> {
    let mut all = pollster::block_on(wgpu::Instance::default().enumerate_adapters(wgpu::Backends::PRIMARY));
    // Part of the name of the one to use, for trying things.
    let wish = std::env::var("SPILLOVER_GPU").ok().map(|w| w.to_lowercase());
    all.retain(|a| {
        let info = a.get_info();
        let wanted = wish.as_ref().map_or(info.device_type != wgpu::DeviceType::Cpu, |w| info.name.to_lowercase().contains(w));
        wanted && a.features().contains(wgpu::Features::IMMEDIATES)
    });
    all.sort_by_key(|a| {
        let info = a.get_info();
        let kind = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 2,
            wgpu::DeviceType::IntegratedGpu => 1,
            _ => 0,
        };
        // Those of the same kind go by their slots, which stay the same.
        (std::cmp::Reverse((kind, a.features().contains(wgpu::Features::SHADER_F16), info.backend == wgpu::Backend::Vulkan)), info.device_pci_bus_id)
    });
    // Vulkan lists a GPU twice if its driver is installed twice.
    all.dedup_by(|a, b| {
        let (a, b) = (a.get_info(), b.get_info());
        a.backend == wgpu::Backend::Vulkan && !a.device_pci_bus_id.is_empty() && (a.backend, a.name, a.device_pci_bus_id) == (b.backend, b.name, b.device_pci_bus_id)
    });
    let kinds: Vec<_> = all.iter().map(|a| (a.get_info().name, a.get_info().backend)).collect();
    all.into_iter().zip(numbered(&kinds)).collect()
}

/// Names that differ even for two of the same GPU, which every way to reach them lists apart.
fn numbered(kinds: &[(String, wgpu::Backend)]) -> Vec<String> {
    let earlier = |i: usize| kinds[..i].iter().filter(|k| **k == kinds[i]).count();
    (0..kinds.len()).map(|i| if earlier(i) == 0 { kinds[i].0.clone() } else { format!("{} ({})", kinds[i].0, earlier(i) + 1) }).collect()
}

/// Names of the GPUs here, the best first.
pub fn gpus() -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (_, name) in adapters() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

impl Gpu {
    /// The GPU of this name, or else the best one, and its name.
    pub fn open(name: Option<&str>) -> Result<(Self, String), Error> {
        let mut adapters = adapters();
        let place = adapters.iter().position(|(_, n)| Some(n.as_str()) == name).unwrap_or(0);
        let (adapter, name) = (place < adapters.len())
            .then(|| adapters.swap_remove(place))
            .ok_or_else(|| Error::Gpu(if cfg!(target_os = "linux") { "no Vulkan driver for one was found" } else { "none was found" }.into()))?;
        let info = adapter.get_info();
        let able = Abilities::of(&adapter);
        if talks() {
            eprintln!("{name}, {:?}, {} {}", info.backend, info.driver, info.driver_info);
            eprintln!("16-bit floats: {}, matrix units: {}, wide kernels: {}", able.half, able.tile.is_some(), if able.wide { "to be tried" } else { "not for this one" });
        }
        let mut features = wgpu::Features::IMMEDIATES;
        if able.half {
            features |= wgpu::Features::SHADER_F16;
        }
        if able.tile.is_some() {
            features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        }
        if able.teams {
            features |= wgpu::Features::SUBGROUP;
        }
        let limits = adapter.limits();
        let watched = info.backend == wgpu::Backend::Vulkan && info.vendor == 0x10de;
        // SAFETY: cooperative matrices are used only as their documentation describes.
        let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Spillover"),
            required_features: features,
            required_limits: limits,
            experimental_features: experimental,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| Error::Gpu(e.to_string()))?;
        let lost = Arc::new(std::sync::Mutex::new(None));
        let note = lost.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            note.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e.to_string());
        }));
        let mut gpu = Self {
            device,
            queue,
            able,
            pipelines: Default::default(),
            shelf: Default::default(),
            commands: Default::default(),
            waiting: Cell::new(0),
            travelling: Cell::new(0),
            runs: watched.then(Cell::default),
            work: Cell::new(0.0),
            turn: Cell::new(f64::MAX),
            cool: Cell::new(f64::MAX),
            lost,
            memory: memory(&adapter),
            profile: std::env::var_os("SPILLOVER_PROFILE").map(|_| Default::default()),
        };
        gpu.prove(&name)?;
        gpu.tune(&name);
        // Few enough multiplications for the slowest.
        let speed = gpu.speed(0.004);
        gpu.turn.set(speed * TURN);
        gpu.cool.set(speed * TURN);
        Ok((gpu, name))
    }

    /// Tries the shaders on a few numbers. Matrix units that fail or give wrong answers are
    /// not used, and a GPU whose plain shaders do is not used at all.
    fn prove(&mut self, name: &str) -> Result<(), Error> {
        let best = self.able;
        self.able = best.plain();
        let right = self.sample();
        let trouble = self.trouble();
        if let Some(e) = trouble {
            return Err(Error::Gpu(e));
        }
        if best.tile.is_none() {
            if best.wide {
                self.widen(name);
            }
            return Ok(());
        }
        self.able = best;
        // Shaders of the same name differ between the two.
        self.pipelines.borrow_mut().clear();
        let found = self.sample();
        let near = right.iter().zip(&found).all(|(r, f)| (r - f).abs() <= 0.02 * r.abs().max(1.0));
        let trouble = self.trouble();
        if trouble.is_some() || !near {
            if std::env::var_os("SPILLOVER_PROFILE").is_some() {
                eprintln!("Matrix units do not work: {}", trouble.as_deref().unwrap_or("wrong answers"));
            }
            *self.lost.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.able = best.plain();
            self.pipelines.borrow_mut().clear();
        }
        Ok(())
    }

    /// Goes over to the wide kernels if they give the right answers here and are faster.
    fn widen(&mut self, name: &str) {
        /// What came of it on which GPU, for the next time a model is loaded.
        static FOUND: std::sync::Mutex<Option<(String, bool)>> = std::sync::Mutex::new(None);
        let mut known = FOUND.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, good)) = known.as_ref().filter(|k| k.0 == name) {
            self.able.wide = *good;
            return;
        }
        let speak = self.profile.take();
        let right = self.rehearse();
        self.able.wide = true;
        let found = self.rehearse();
        let near = right.iter().zip(&found).all(|(r, f)| (r - f).abs() <= 0.02 * r.abs().max(1.0));
        let trouble = self.trouble().or((!near).then(|| "wrong answers".into()));
        *self.lost.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let mut times = [f64::MAX; 2];
        if trouble.is_none() {
            // GPUs that rest take a while to wake up, so the fastest of some rounds counts.
            for _ in 0..4 {
                for (wide, time) in [false, true].into_iter().zip(&mut times) {
                    self.able.wide = wide;
                    *time = time.min(self.stopwatch());
                }
            }
        }
        // A wish is a wish, but never for wrong answers.
        self.able.wide = trouble.is_none() && (times[1] < times[0] || std::env::var_os("SPILLOVER_WIDE").is_some());
        if speak.is_some() || talks() {
            match trouble {
                Some(e) => eprintln!("Wide kernels do not work: {e}"),
                None => eprintln!("Wide kernels take {:.1} ms instead of {:.1}", times[1] * 1e3, times[0] * 1e3),
            }
        }
        *known = Some((name.to_string(), self.able.wide));
        self.profile = speak;
    }

    /// Seconds for a product and an attention as large as those in the networks.
    fn stopwatch(&self) -> f64 {
        const REPEATS: usize = 3;
        let (rows, n_in, n_out) = (256, 1024, 4096);
        let l = Linear { w: self.matrix(vec![0.0; n_in * n_out].into(), n_in), b: None, n_in, n_out };
        let (near, far) = (self.pitch(n_in), self.pitch(n_out));
        let (x, y) = (self.tensor(rows * near), self.tensor(rows * far));
        let (heads, head, keys) = (8, 64, 512);
        let width = 3 * heads * head + if self.able.wide { SEQUENCE_ROOM } else { 0 };
        let kv = self.tensor(keys * width);
        let part = |i: usize| [i * heads * head, 0, head, width];
        let a = Attention { queries: keys, keys, heads, batches: 1, head, true_head: head, q: part(0), k: part(1), v: part(2), o: [0, 0, head, self.pitch(heads * head)], g: [0; 4], bias: (0, 0) };
        let mut took = f64::MAX;
        // The first one has to be translated.
        for _ in 0..2 {
            self.finish();
            let one = Instant::now();
            for _ in 0..REPEATS {
                self.linear(&l, &x, 0, &y, Into::rows(0, far), rows, near, false, false);
                self.attention(a, &kv.buffer, &kv, &y, None, None, None);
            }
            self.finish();
            took = took.min(one.elapsed().as_secs_f64());
        }
        took
    }

    /// Answers of small layers built like those of the networks, with work cut into pieces. All
    /// that wide kernels do differently has a part in them.
    fn rehearse(&self) -> Vec<f32> {
        let turn = self.turn.replace(4e6);
        let grid = Grid { frames: 70, bands: 20 };
        let numbers = |count: usize, step: usize| -> Vec<f32> { (0..count).map(|i| ((i * step + i / 251) % 251) as f32 / 125.0 - 1.0).collect() };
        let some = |count: usize, step: usize| self.weights(numbers(count, step).into());
        let linear = |n_in: usize, n_out: usize, bias: bool| {
            // Sums stay as small as they are in the networks.
            let small = 1.5 / (n_in as f32).sqrt();
            let w: Vec<f32> = numbers(n_in * n_out, 37).iter().map(|v| v * small).collect();
            Linear { w: self.matrix(w.into(), n_in), b: bias.then(|| some(n_out, 11)), n_in, n_out }
        };
        let norm = |dim: usize, shift: bool| Norm { scale: self.weights(numbers(dim, 29).iter().map(|v| 1.0 + 0.3 * v).collect::<Vec<_>>().into()), shift: shift.then(|| some(dim, 17)), dim, eps: 1e-5 };
        // Rows of what is real.
        let real = |x: &Tensor, dim: usize, grid: Grid| -> Vec<f32> {
            let all = self.read(x, grid.rows() * dim);
            all.chunks(grid.stride() * dim).take(grid.frames).flat_map(|f| &f[..grid.bands * dim]).copied().collect()
        };
        let mut out = Vec::new();
        // The first kind is that of the separators, the second and third are those of the encoders.
        for (separator, head) in [(true, 64), (false, 64), (false, 80)] {
            let (heads, dim) = (2, 2 * head);
            let block = Block {
                dim,
                heads,
                head,
                norm_attention: norm(dim, !separator),
                qkv: linear(dim, 3 * dim, !separator),
                gate: separator.then(|| linear(dim, TILE, true)),
                value_gain: separator.then(|| some(TILE, 7)),
                out: linear(dim, dim, !separator),
                conv: separator.then(|| GatedConv {
                    norm_in: norm(dim, false),
                    proj_in: linear(dim, 2 * dim, true),
                    conv: Conv { w: some(3 * dim, 13), b: some(dim, 19), dim, kernel: 3 },
                    norm_out: norm(dim, false),
                    proj_out: linear(dim, dim, true),
                }),
                norm_feed: norm(dim, !separator),
                feed_in: linear(dim, 4 * dim, true),
                feed_out: linear(if separator { 4 * dim } else { 2 * dim }, dim, true),
                activation: if separator { Activation::Gelu } else { Activation::GateValue },
                norm: separator.then(|| norm(dim, false)),
            };
            let turns: Vec<f32> = (0..grid.frames * head / 2).flat_map(|i| [(i as f32 * 0.1).cos(), (i as f32 * 0.1).sin()]).collect();
            let rotary = Rotary { table: self.weights(turns.into()), positions: grid.frames };
            let mut x = self.upload(&numbers(grid.rows() * dim, 71));
            for axis in [Axis::Time, Axis::Band] {
                self.block(&mut x, grid, axis, &block, &rotary);
                out.extend(real(&x, dim, grid));
            }
        }
        let (dim, heads, wide, queries) = (64, 2, 32, 24);
        let x = self.upload(&numbers(grid.rows() * dim, 71));
        let y = self.conv(&x, grid, &linear(9 * dim, dim, true));
        out.extend(real(&y, dim, grid));
        let spectral = Spectral {
            dim,
            heads,
            head: wide,
            wide,
            queries,
            keys: grid.bands,
            query: some(heads * pad(queries) * wide, 23),
            bias: some(heads * pad(queries) * pad(grid.bands), 31),
            norm: norm(dim, false),
            key_value: linear(dim, 2 * heads * wide, false),
            out: linear(heads * wide, dim, false),
            norm_feed: norm(dim, false),
            feed_in: linear(dim, 4 * dim, true),
            feed_out: linear(2 * dim, dim, true),
        };
        let y = self.spectral(y, grid, &spectral);
        out.extend(real(&y, dim, Grid { frames: grid.frames, bands: queries }));
        self.turn.set(turn);
        out
    }

    /// Finds the fastest of the lean shaders that give the right answers here. Which one that
    /// is depends on caches and registers, of which GPUs do not tell.
    fn tune(&mut self, name: &str) {
        type Best = (Option<Product>, Option<Look>);
        /// What was found on which GPU, for the next time a model is loaded.
        static FOUND: std::sync::Mutex<Option<(String, Best)>> = std::sync::Mutex::new(None);
        if !self.able.teams {
            return;
        }
        let mut known = FOUND.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, best)) = known.as_ref().filter(|k| k.0 == name) {
            (self.able.product, self.able.look) = *best;
            return;
        }
        /// Rounds, of which the fastest counts. GPUs that rest take a while to wake up.
        const ROUNDS: usize = 4;
        /// Enough that waiting for the answer hardly counts.
        const REPEATS: usize = 3;
        let right = self.sample();
        let speak = self.profile.take();
        // For trying them one by one: places in the lists, as in "4,1".
        let wish = std::env::var("SPILLOVER_LEAN").ok();
        let wish: Option<Vec<usize>> = wish.map(|w| w.split(',').filter_map(|n| n.parse().ok()).collect());
        let trials: Vec<(Option<Product>, Option<Look>)> =
            std::iter::once((None, None)).chain(Product::ALL.map(|p| (Some(p), None))).chain(Look::ALL.map(|l| (None, Some(l)))).collect();
        let mut times = vec![[f64::MAX; 2]; trials.len()];
        for (trial, time) in trials.iter().zip(&mut times) {
            (self.able.product, self.able.look) = *trial;
            let found = self.sample();
            let near = right.iter().zip(&found).all(|(r, f)| (r - f).abs() <= 0.02 * r.abs().max(1.0));
            if let Some(e) = self.trouble().or((!near).then(|| "wrong answers".into())) {
                *self.lost.lock().unwrap_or_else(|e| e.into_inner()) = None;
                time[0] = f64::INFINITY;
                if speak.is_some() {
                    eprintln!("{trial:?} does not work: {e}");
                }
            }
        }
        // Too large for caches, as in the networks.
        let l = Linear { w: self.weights(vec![0.0; 1024 * 4096].into()), b: None, n_in: 1024, n_out: 4096 };
        let (x, y) = (self.tensor(256 * 1024), self.tensor(256 * 4096));
        let (heads, head, keys) = (8, 64, 512);
        let kv = self.tensor(keys * 3 * heads * head);
        let part = |i: usize| [i * heads * head, 0, head, 3 * heads * head];
        for _ in 0..ROUNDS {
            for (trial, time) in trials.iter().zip(&mut times).filter(|(_, t)| t[0] != f64::INFINITY) {
                (self.able.product, self.able.look) = *trial;
                if trial.1.is_none() {
                    let one = Instant::now();
                    for _ in 0..REPEATS {
                        self.linear(&l, &x, 0, &y, Into::rows(0, 4096), 256, 1024, false, false);
                    }
                    self.finish();
                    time[0] = time[0].min(one.elapsed().as_secs_f64());
                }
                if trial.0.is_none() {
                    let one = Instant::now();
                    let o = [0, 0, head, heads * head];
                    let a = Attention { queries: keys, keys, heads, batches: 1, head, true_head: head, q: part(0), k: part(1), v: part(2), o, g: [0; 4], bias: (0, 0) };
                    for _ in 0..REPEATS {
                        self.attention(a, &kv.buffer, &kv, &y, None, None, None);
                    }
                    self.finish();
                    time[1] = time[1].min(one.elapsed().as_secs_f64());
                }
            }
        }
        if speak.is_some() {
            for (trial, time) in trials.iter().zip(&times) {
                let speed = |work: usize, t: f64| {
                    if t < f64::MAX { format!("{:5.0} G/s", work as f64 / t / 1e9) } else { "    -    ".into() }
                };
                eprintln!("{} products, {} attention: {trial:?}", speed(REPEATS * 256 * 1024 * 4096, time[0]), speed(REPEATS * keys * keys * heads * head * 2, time[1]));
            }
        }
        let best = |i: usize| (0..trials.len()).min_by(|a, b| times[*a][i].total_cmp(&times[*b][i])).unwrap_or(0);
        (self.able.product, self.able.look) = match &wish {
            Some(w) => (w.first().and_then(|i| Product::ALL.get(*i)).copied(), w.get(1).and_then(|i| Look::ALL.get(*i)).copied()),
            None => (trials[best(0)].0, trials[best(1)].1),
        };
        *known = Some((name.to_string(), (self.able.product, self.able.look)));
        self.profile = speak;
    }

    /// Answers of the kernels that use matrix units.
    fn sample(&self) -> Vec<f32> {
        const N: usize = 64;
        // Enough for several spans of keys.
        const M: usize = 160;
        let numbers = |count: usize, step: usize| -> Vec<f32> { (0..count).map(|i| ((i * step) % 251) as f32 / 125.0 - 1.0).collect() };
        // Sums stay as small as they are in the networks.
        let small: Vec<f32> = numbers(3 * N * N, 37).iter().map(|v| v / 8.0).collect();
        let l = Linear { w: self.matrix(small.into(), N), b: Some(self.weights(numbers(3 * N, 11).into())), n_in: N, n_out: 3 * N };
        let x = self.upload(&numbers(M * N, 71));
        let y = self.tensor(M * 3 * N);
        self.linear(&l, &x, 0, &y, Into::rows(0, 3 * N), M, N, false, false);
        let mut out = self.read(&y, M * 3 * N);
        // Queries, keys and values lie side by side, one head of 32 each, twice.
        let z = self.tensor(M * N);
        let part = |i: usize| [i * N, 0, N / 2, 3 * N];
        let a = Attention { queries: M, keys: M, heads: 2, batches: 1, head: N / 2, true_head: N / 2, q: part(0), k: part(1), v: part(2), o: [0, 0, N / 2, N], g: [0; 4], bias: (0, 0) };
        self.attention(a, &y.buffer, &y, &z, None, None, None);
        out.extend(self.read(&z, M * N));
        out
    }

    /// Multiplications per second in the products that make up most of the work, tried for
    /// about this many seconds.
    pub fn speed(&self, seconds: f64) -> f64 {
        const N: usize = 1024;
        let l = Linear { w: self.matrix(vec![0.0; N * N].into(), N), b: None, n_in: N, n_out: N };
        let most = 4096;
        let wide = self.pitch(N);
        let (x, y) = (self.tensor(most * wide), self.tensor(most * wide));
        let mut rows = 64;
        // The first one has to be translated.
        self.linear(&l, &x, 0, &y, Into::rows(0, wide), rows, wide, false, false);
        self.finish();
        let started = Instant::now();
        loop {
            let one = Instant::now();
            self.linear(&l, &x, 0, &y, Into::rows(0, wide), rows, wide, false, false);
            self.finish();
            let took = one.elapsed().as_secs_f64();
            if started.elapsed().as_secs_f64() > seconds {
                return (rows * N * N) as f64 / took;
            }
            // Large enough that waiting for the answer does not count.
            if took < 0.02 {
                rows = (rows * 2).min(most);
            }
        }
    }

    /// Notes work about to be recorded, and first sends off what is there if both together
    /// would take too long.
    fn pace(&self, work: f64) {
        if self.work.get() + work > self.turn.get() {
            self.submit();
        }
        self.work.set(self.work.get() + work);
    }

    /// Room for `count` numbers: the smallest buffer on the shelf that is large enough.
    fn tensor(&self, count: usize) -> Tensor {
        let size = (count as u64 * NUMBER + SLACK).next_multiple_of(1 << 16);
        let found = {
            let mut shelf = self.shelf.borrow_mut();
            let best = shelf.iter().enumerate().filter(|(_, b)| b.size() >= size).min_by_key(|(_, b)| b.size()).map(|(i, _)| i);
            best.map(|i| shelf.swap_remove(i))
        };
        let buffer = found.unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        Tensor { buffer, count, shelf: self.shelf.clone() }
    }

    /// `values` as the GPU stores them.
    fn fill(&self, values: &[f32], to: &mut [u8]) {
        const PART: usize = 1 << 16;
        to.par_chunks_mut(PART * 2).zip(values.par_chunks(PART)).for_each(|(to, from)| match bytemuck::try_cast_slice_mut::<u8, f16>(&mut to[..from.len() * 2]) {
            Ok(to) => to.convert_from_f32_slice(from),
            Err(_) => to.as_chunks_mut::<2>().0.iter_mut().zip(from).for_each(|(t, f)| t.copy_from_slice(&f16::from_f32(*f).to_le_bytes())),
        });
    }

    fn upload(&self, values: &[f32]) -> Tensor {
        let t = self.tensor(values.len());
        // Work that still uses this memory was recorded earlier and must run first.
        self.submit();
        let size = values.len() as u64 * NUMBER;
        if let Some(mut view) = std::num::NonZeroU64::new(size.next_multiple_of(4)).and_then(|n| self.queue.write_buffer_with(&t.buffer, 0, n)) {
            let mut bytes = vec![0u8; view.len()];
            self.fill(values, &mut bytes);
            view.copy_from_slice(&bytes);
        }
        t
    }

    fn submit(&self) {
        self.waiting.set(0);
        self.work.set(0.0);
        if let Some(c) = self.commands.borrow_mut().take() {
            self.queue.submit([c.finish()]);
        }
    }

    fn run(&self, kernel: &str, flags: &[&str], numbers: &[(&str, u32)], buffers: &[(u32, &wgpu::Buffer)], params: &[u32], groups: (u32, u32, u32)) {
        let key = format!("{kernel} {flags:?} {numbers:?}");
        let started = self.profile.as_ref().map(|_| {
            self.finish();
            Instant::now()
        });
        let mut pipelines = self.pipelines.borrow_mut();
        let pipeline = pipelines.entry(key.clone()).or_insert_with(|| {
            let source = shader::build(kernel, flags, numbers, &self.able);
            let module = wgpu::ShaderModuleDescriptor { label: Some(kernel), source: wgpu::ShaderSource::Wgsl(source.into()) };
            // SAFETY: all loops end, no divisor is zero, and all places lie in the
            // tensors or the slack behind them.
            let module = unsafe { self.device.create_shader_module_trusted(module, wgpu::ShaderRuntimeChecks::unchecked()) };
            for m in pollster::block_on(module.get_compilation_info()).messages {
                *self.lost.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{key}: {} at {:?}", m.message, m.location));
            }
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
                cache: None,
            })
        });
        let entries: Vec<_> = buffers.iter().map(|(binding, b)| wgpu::BindGroupEntry { binding: *binding, resource: b.as_entire_binding() }).collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        {
            let mut commands = self.commands.borrow_mut();
            let commands = commands.get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(params));
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        drop(pipelines);
        // Short submissions leave the desktop room to draw.
        self.waiting.set(self.waiting.get() + 1);
        if let Some(runs) = &self.runs {
            runs.set(runs.get() + 1);
        }
        if self.waiting.get() >= 12 {
            self.submit();
        }
        if let (Some(profile), Some(started)) = (&self.profile, started) {
            self.finish();
            let mut profile = profile.borrow_mut();
            let entry = profile.entry(key).or_default();
            entry.0 += 1;
            entry.1 += started.elapsed();
        }
    }

    /// Waits until everything sent off is done.
    fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    fn finish(&self) {
        self.submit();
        self.wait();
    }

    /// A kernel that gives each of `count` items one invocation.
    fn each(&self, kernel: &str, flags: &[&str], buffers: &[(u32, &wgpu::Buffer)], params: &[u32], count: usize) {
        let groups = (count as u32).div_ceil(64);
        self.run(kernel, flags, &[], buffers, params, (groups.min(32768), groups.div_ceil(32768), 1));
    }

    /// Channels from one row to the next in tensors that only matrices read. Rows whose
    /// distance is a multiple of a large power of two all lie in the same few channels of
    /// the memory, which then has to serve one after the other. Only the wide kernels allow it.
    fn pitch(&self, n: usize) -> usize {
        if self.able.wide { n + ROOM } else { n }
    }

    /// `rows` rows from place `from` of `x` through a matrix, into `y`. Rows of `x` are
    /// `step` channels apart.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, l: &Linear<wgpu::Buffer>, x: &Tensor, from: usize, y: &Tensor, to: Into, rows: usize, step: usize, add: bool, gelu: bool) {
        let most = ((self.turn.get() / (l.n_in * l.n_out) as f64) as usize / 64 * 64).max(64);
        for first in (0..rows).step_by(most) {
            self.multiply(l, x, y, [most.min(rows - first), from + first * step, 1, 0, step, first], to, add, gelu, &["FLAT"]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn multiply(&self, l: &Linear<wgpu::Buffer>, x: &Tensor, y: &Tensor, [count, x_at, stride, x_stride, x_step, first]: [usize; 6], to: Into, add: bool, gelu: bool, extra: &[&str]) {
        // Only the wide kernel knows rows with room in between.
        let packed = [count, x_at, to.place(first), l.n_in, l.n_out, stride, x_stride].map(|v| v as u32);
        let mut flags = extra.to_vec();
        let mut buffers = vec![(0, &x.buffer), (1, &l.w), (2, &y.buffer)];
        if let Some(b) = &l.b {
            flags.push("BIAS");
            buffers.push((3, b));
        }
        if add {
            flags.push("ADD");
        }
        if gelu {
            flags.push("GELU");
        }
        let taps = if extra.contains(&"CONV") { 9 } else { 1 };
        if let Some(best) = self.able.product {
            let fits = |p: &Product| (l.n_out as u32).is_multiple_of(p.cols * p.across);
            let Product { rows, cols, down, across, step } = Some(best).filter(fits).unwrap_or(Product::NARROW);
            let deep = (count as u32).div_ceil(rows * down);
            let numbers = [("ROWS", rows), ("COLS", cols), ("DOWN", down), ("ACROSS", across), ("STEP", step), ("TAPS", taps)];
            self.pace(count as f64 * (l.n_in * l.n_out) as f64);
            self.run("matmul_lean", &flags, &numbers, &buffers, &packed, ((l.n_out as u32).div_ceil(cols * across), deep.min(32768), deep.div_ceil(32768)));
            return;
        }
        let (rows, cols) = if self.able.tile.is_some() {
            let side = self.able.block as usize;
            (side, if l.n_out.is_multiple_of(side) { side } else { 16 })
        } else {
            (64, 64)
        };
        let down = (count as u32).div_ceil(rows as u32);
        self.pace(count as f64 * (l.n_in * l.n_out) as f64);
        let numbers = [("ROWS", rows as u32), ("COLS", cols as u32), ("TAPS", taps)];
        let groups = (l.n_out.div_ceil(cols) as u32, down.min(32768), down.div_ceil(32768));
        if self.able.wide {
            let params = [count, x_at, to.at, l.n_in, l.n_out, stride, x_stride, x_step, first, to.stride, to.step, to.leap].map(|v| v as u32);
            self.run("matmul_wide", &flags, &numbers, &buffers, &params, groups);
        } else {
            self.run(if self.able.tile.is_some() { "matmul" } else { "matmul_plain" }, &flags, &numbers, &buffers, &packed, groups);
        }
    }

    /// Where queries, keys and values of a grid go, and the numbers that takes. The wide kernels
    /// find sequences along time side by side.
    fn lie(&self, heads: usize, head: usize, axis: Axis, stride: usize, frames: usize) -> (Into, usize) {
        let width = 3 * heads * head + if self.able.wide { SEQUENCE_ROOM } else { 0 };
        let (step, leap) = if self.able.wide && axis == Axis::Time { (frames * width, width) } else { (width, stride * width) };
        (Into { at: 0, stride, step, leap }, stride * frames * width)
    }

    /// Normalises `rows` rows from place `from` of `x` to the start of `y`, where they are
    /// `step` channels apart.
    fn normal(&self, norm: &Norm<wgpu::Buffer>, x: Option<(&Tensor, usize)>, y: &Tensor, step: usize, rows: usize) {
        let mut flags = Vec::new();
        let mut buffers = vec![(0, &y.buffer), (1, &norm.scale)];
        if let Some(shift) = &norm.shift {
            flags.push("LAYER");
            buffers.push((2, shift));
        }
        if let Some((x, _)) = x {
            flags.push("COPY");
            buffers.push((3, &x.buffer));
        }
        let from = x.map_or(0, |x| x.1);
        let groups = (rows as u32).div_ceil(8);
        self.run("norm", &flags, &[], &buffers, &[rows as u32, norm.dim as u32, from as u32, step as u32, norm.eps.to_bits()], (groups.min(32768), groups.div_ceil(32768), 1));
    }

    /// `steps` are the channels from one row to the next in `x` and in what comes out.
    fn gate(&self, kind: &str, x: &Tensor, rows: usize, width: usize, steps: (usize, usize)) -> Tensor {
        let count = rows * width / 2;
        let y = self.tensor(rows * steps.1);
        self.each("halve", &[kind], &[(0, &y.buffer), (1, &x.buffer)], &[count / 4, width / 2, steps.0, steps.1].map(|v| v as u32), count / 4);
        y
    }

    fn silu(&self, x: &Tensor, count: usize) {
        self.each("silu", &[], &[(0, &x.buffer)], &[count as u32 / 4], count / 4);
    }

    /// Adds a feed-forward network to `rows` rows of `x`, some at a time.
    #[allow(clippy::too_many_arguments)]
    fn feed(&self, norm: &Norm<wgpu::Buffer>, up: &Linear<wgpu::Buffer>, kind: Activation, down: &Linear<wgpu::Buffer>, x: &Tensor, rows: usize) {
        let dim = norm.dim;
        let (near, wide) = (self.pitch(dim), self.pitch(up.n_out));
        let most = (SLICE / (wide as u64 * NUMBER)) as usize / 32 * 32;
        for first in (0..rows).step_by(most) {
            let rows = most.min(rows - first);
            let a = self.tensor(rows * near);
            self.normal(norm, Some((x, first * dim)), &a, near, rows);
            let b = self.tensor(rows * wide);
            self.linear(up, &a, 0, &b, Into::rows(0, wide), rows, near, false, kind == Activation::Gelu);
            drop(a);
            let half = self.pitch(down.n_in);
            let b = match kind {
                Activation::Gelu => b,
                Activation::GateValue => self.gate("GATEVALUE", &b, rows, up.n_out, (wide, half)),
                Activation::ValueGate => self.gate("VALUEGATE", &b, rows, up.n_out, (wide, half)),
            };
            self.linear(down, &b, 0, x, Into::rows(first * dim, dim), rows, half, true, false);
        }
    }

    fn slide(&self, conv: &Conv<wgpu::Buffer>, x: &Tensor, grid: Grid, stride: usize, step: usize) -> Tensor {
        let frames = grid.frames.div_ceil(step);
        let count = pad(frames) * stride * conv.dim;
        let y = self.tensor(count);
        let params = [grid.frames, stride, conv.dim, conv.kernel, step, frames].map(|v| v as u32);
        self.each("slide", &[], &[(0, &y.buffer), (1, &x.buffer), (2, &conv.w), (3, &conv.b)], &params, count / 4);
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, a: Attention, q: &wgpu::Buffer, kv: &Tensor, y: &Tensor, bias: Option<&wgpu::Buffer>, gate: Option<&Tensor>, gain: Option<&wgpu::Buffer>) {
        let mut flags = Vec::new();
        let mut buffers = vec![(0, q), (1, &kv.buffer), (2, &y.buffer)];
        if let Some(b) = bias {
            flags.push("BIAS");
            buffers.push((3, b));
        }
        if let Some(b) = gate {
            flags.push("GATE");
            buffers.push((4, &b.buffer));
        }
        if let Some(b) = gain {
            flags.push("GAIN");
            buffers.push((5, b));
        }
        let mut params = [0u32; 27];
        params[..3].copy_from_slice(&[a.queries, a.keys, a.heads].map(|v| v as u32));
        params[24..].copy_from_slice(&[a.bias.0 as u32, a.bias.1 as u32, (1.0 / (a.true_head as f32).sqrt()).to_bits()]);
        // Short spans keep the scores close to the highest one, where 16 bits are
        // most exact, and were also the fastest.
        let span = 64;
        // Scores, then sums of values.
        let work = (a.queries * a.keys * a.heads * a.head * 2) as f64;
        let most = ((self.turn.get() / work) as usize).max(1);
        for first in (0..a.batches).step_by(most) {
            let batches = most.min(a.batches - first);
            for (to, mut place) in params[4..24].as_chunks_mut::<4>().0.iter_mut().zip([a.q, a.k, a.v, a.o, a.g]) {
                place[0] += first * place[1];
                *to = place.map(|v| v as u32);
            }
            self.pace(work * batches as f64);
            let queries = a.queries as u32;
            if let Some(Look { span, teams, hold }) = self.able.look {
                let groups = (queries.div_ceil(16 * teams), a.heads as u32, batches as u32);
                self.run("attention_lean", &flags, &[("HEAD", a.head as u32), ("SPAN", span), ("TEAMS", teams), ("HOLD", hold as u32)], &buffers, &params, groups);
                continue;
            }
            if self.able.wide {
                let team = 64.max(a.head as u32);
                let numbers = [("HEAD", a.head as u32), ("SPAN", span), ("TEAM", team), ("BESIDE", if a.head >= 64 { a.head as u32 / 8 } else { a.head as u32 / 4 })];
                self.run("attention_wide", &flags, &numbers, &buffers, &params, (queries.div_ceil(64), a.heads as u32, batches as u32));
                continue;
            }
            let groups = (queries.div_ceil(16), a.heads as u32, batches as u32);
            self.run("attention", &flags, &[("HEAD", a.head as u32), ("SPAN", span)], &buffers, &params, groups);
        }
    }
}

/// Whether to say what is found out about the GPU, for reports.
fn talks() -> bool {
    std::env::var_os("SPILLOVER_SAY").is_some()
}

/// Bytes of memory on a graphics card. SPILLOVER_MEMORY, in GB, pretends that it has less.
fn memory(adapter: &wgpu::Adapter) -> Option<u64> {
    if let Some(wish) = std::env::var("SPILLOVER_MEMORY").ok().and_then(|v| v.parse::<f64>().ok()) {
        return Some((wish * 1e9) as u64);
    }
    if adapter.get_info().device_type != wgpu::DeviceType::DiscreteGpu {
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        // SAFETY: the adapter is only asked, and nothing of it is kept.
        let adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
        // SAFETY: as above.
        let all = unsafe { adapter.shared_instance().raw_instance().get_physical_device_memory_properties(adapter.raw_physical_device()) };
        // Heaps on the card have the lowest flag. Some cards show a small part of it as another heap.
        all.memory_heaps[..all.memory_heap_count as usize].iter().filter(|h| h.flags.as_raw() & 1 != 0).map(|h| h.size).max()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    None
}

/// Places are given as [first, step per batch, step per head, step per row].
#[derive(Clone, Copy)]
struct Attention {
    queries: usize,
    keys: usize,
    heads: usize,
    batches: usize,
    head: usize,
    true_head: usize,
    q: [usize; 4],
    k: [usize; 4],
    v: [usize; 4],
    o: [usize; 4],
    g: [usize; 4],
    bias: (usize, usize),
}

impl Backend for Gpu {
    type W = wgpu::Buffer;
    type T = Tensor;

    fn trouble(&self) -> Option<String> {
        self.lost.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn retune(&self) {
        self.finish();
        let fits = self.speed(0.004) * TURN;
        let cool = self.cool.get();
        // Left alone if it is about as fast, as sizes also decide how sums are rounded.
        self.turn.set(if fits > cool / 1.5 { cool } else { fits.max(cool / 32.0) });
    }

    fn clear(&self) {
        self.finish();
        self.shelf.borrow_mut().clear();
        // Only now nothing uses the buffers any more.
        self.wait();
    }

    fn worked(&self) -> u32 {
        self.runs.as_ref().map_or(0, Cell::get)
    }

    fn report(&self) {
        if let Some(profile) = &self.profile {
            let mut all: Vec<_> = profile.borrow_mut().drain().collect();
            all.sort_by_key(|(_, (_, t))| std::cmp::Reverse(*t));
            for (name, (n, t)) in all {
                eprintln!("{:8.2} ms {n:5}x {name}", t.as_secs_f64() * 1e3);
            }
        }
    }

    fn weights(&self, values: Floats) -> wgpu::Buffer {
        let mut bytes = vec![0u8; (values.len() * NUMBER as usize).next_multiple_of(16)];
        self.fill(&values, &mut bytes);
        // They travel through other buffers, which take up memory until they have arrived.
        self.travelling.set(self.travelling.get() + bytes.len());
        if self.travelling.get() > 128 << 20 {
            self.submit();
            self.queue.submit([]);
            self.wait();
            self.travelling.set(bytes.len());
        }
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE })
    }

    fn matrix(&self, values: Floats, n_in: usize) -> wgpu::Buffer {
        if !self.able.wide {
            return self.weights(values);
        }
        // Eight rows at a time, in blocks of four by four that are turned: what one invocation
        // reads next to each other lies next to each other, and four sums grow with every
        // vector it reads.
        let mut panels = vec![0f32; values.len()];
        panels.par_chunks_mut(8 * n_in).zip(values.par_chunks(8 * n_in)).for_each(|(to, from)| {
            for (i, v) in to.iter_mut().enumerate() {
                let (out, channel) = (i / 16 % 2 * 4 + i % 4, i / 32 * 4 + i / 4 % 4);
                *v = from[out * n_in + channel];
            }
        });
        self.weights(panels.into())
    }

    fn embed(&self, patches: &[f32], linear: &Linear<wgpu::Buffer>, norm: &Norm<wgpu::Buffer>) -> Tensor {
        let rows = patches.len() / linear.n_in;
        let x = self.upload(patches);
        let y = self.tensor(pad(rows) * linear.n_out);
        self.linear(linear, &x, 0, &y, Into::rows(0, linear.n_out), rows, linear.n_in, false, false);
        self.normal(norm, None, &y, linear.n_out, rows);
        y
    }

    fn norm(&self, x: &mut Tensor, norm: &Norm<wgpu::Buffer>) {
        self.normal(norm, None, x, norm.dim, x.count / norm.dim);
    }

    fn block(&self, x: &mut Tensor, grid: Grid, axis: Axis, b: &Block<wgpu::Buffer>, rotary: &Rotary<wgpu::Buffer>) {
        let (dim, heads, head) = (b.dim, b.heads, b.head);
        // A lone sequence is packed.
        let stride = if grid.bands == 1 { 1 } else { grid.stride() };
        // Frames that only fill the tensor up are not computed.
        let rows = if self.able.wide { grid.frames } else { pad(grid.frames) } * stride;
        let (near, wide) = (self.pitch(dim), self.pitch(heads * head));
        let a = self.tensor(rows * near);
        self.normal(&b.norm_attention, Some((x, 0)), &a, near, rows);
        // Steps from one sequence to the next, and along a sequence, in rows.
        let (n, batches, next, along) = if axis == Axis::Time { (grid.frames, grid.bands, 1, stride) } else { (grid.bands, grid.frames, stride, 1) };
        let (lie, size) = self.lie(heads, head, axis, stride, pad(grid.frames));
        let qkv = self.tensor(size);
        self.linear(&b.qkv, &a, 0, &qkv, lie, rows, near, false, false);
        let gates = b.gate.as_ref().map(|g| {
            let gates = self.tensor(rows * g.n_out);
            self.linear(g, &a, 0, &gates, Into::rows(0, g.n_out), rows, near, false, false);
            gates
        });
        drop(a);
        let real = if axis == Axis::Time { grid.frames * stride } else { rows };
        let real = if axis == Axis::Band { grid.frames * stride } else { real };
        let params = [real, stride, lie.step, lie.leap, heads, head, (axis == Axis::Band) as usize].map(|v| v as u32);
        self.each("rotary", &[], &[(0, &qkv.buffer), (1, &rotary.table)], &params, real * 2 * heads * head / 4);
        let y = self.tensor(rows * wide);
        let (per_batch, per_row) = if axis == Axis::Time { (lie.step, lie.leap) } else { (lie.leap, lie.step) };
        let part = |i: usize| [i * heads * head, per_batch, head, per_row];
        let gated = b.gate.as_ref().map_or(0, |g| g.n_out);
        self.attention(
            Attention {
                queries: n,
                keys: n,
                heads,
                batches,
                head,
                true_head: head,
                q: part(0),
                k: part(1),
                v: part(2),
                o: [0, next * wide, head, along * wide],
                g: [0, next * gated, 1, along * gated],
                bias: (0, 0),
            },
            &qkv.buffer,
            &qkv,
            &y,
            None,
            gates.as_ref(),
            b.value_gain.as_ref(),
        );
        drop((qkv, gates));
        self.linear(&b.out, &y, 0, x, Into::rows(0, dim), rows, wide, true, false);
        drop(y);
        if let Some(c) = &b.conv {
            let wide = self.pitch(2 * dim);
            let a = self.tensor(rows * near);
            self.normal(&c.norm_in, Some((x, 0)), &a, near, rows);
            let two = self.tensor(rows * wide);
            self.linear(&c.proj_in, &a, 0, &two, Into::rows(0, wide), rows, near, false, false);
            drop(a);
            let a = self.gate("GLU", &two, rows, 2 * dim, (wide, dim));
            drop(two);
            let a = self.slide(&c.conv, &a, grid, stride, 1);
            self.normal(&c.norm_out, None, &a, dim, rows);
            self.silu(&a, rows * dim);
            self.linear(&c.proj_out, &a, 0, x, Into::rows(0, dim), rows, dim, true, false);
        }
        self.feed(&b.norm_feed, &b.feed_in, b.activation, &b.feed_out, x, rows);
        if let Some(norm) = &b.norm {
            self.normal(norm, None, x, dim, rows);
        }
        self.submit();
    }

    fn features(&self, steps: usize, layers: usize) -> Tensor {
        self.tensor(steps * layers * FEATURES)
    }

    fn pool(&self, x: &Tensor, dim: usize, features: &mut Tensor, steps: usize, layer: usize, layers: usize) {
        let group = dim * PATCHES / FEATURES;
        self.each("pool", &[], &[(0, &features.buffer), (1, &x.buffer)], &[steps, layer, layers, group].map(|v| v as u32), steps * FEATURES / 4);
    }

    fn interpolate(&self, features: &Tensor, steps: usize, layers: usize, at: &[(u32, f32)]) -> Tensor {
        let places: Vec<[f32; 2]> = at.iter().map(|(i, f)| [*i as f32, *f]).collect();
        let places = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&places), usage: wgpu::BufferUsages::STORAGE });
        let y = self.tensor(at.len() * layers * FEATURES);
        self.each("between", &[], &[(0, &y.buffer), (1, &features.buffer), (2, &places)], &[at.len(), layers, steps].map(|v| v as u32), at.len() * layers);
        y
    }

    fn adapt(&self, features: &Tensor, frames: usize, stride: usize, a: &Adapter<wgpu::Buffer>) -> Tensor {
        let dim = a.proj_out.n_out;
        let mixed = self.tensor(pad(frames) * FEATURES);
        self.each("blend", &[], &[(0, &mixed.buffer), (1, &features.buffer), (2, &a.weight), (3, &a.bias)], &[frames, stride, a.layers].map(|v| v as u32), frames * FEATURES / 4);
        let x = self.tensor(pad(frames) * dim);
        self.linear(&a.proj_in, &mixed, 0, &x, Into::rows(0, dim), frames, FEATURES, false, true);
        let y = self.tensor(pad(frames) * dim);
        self.linear(&a.proj_out, &x, 0, &y, Into::rows(0, dim), frames, dim, false, false);
        self.slide(&a.conv, &y, Grid { frames, bands: 1 }, 1, 1)
    }

    fn spectrum(&self, spectrum: &[f32]) -> Tensor {
        self.upload(spectrum)
    }

    fn conv(&self, x: &Tensor, grid: Grid, conv: &Linear<wgpu::Buffer>) -> Tensor {
        let dim = conv.n_in / 9;
        let stride = grid.stride();
        let wide = stride + TILE;
        let count = (grid.frames + 2) * wide * dim;
        let near = self.tensor(count);
        let params = [grid.frames, grid.bands, stride, wide, dim].map(|v| v as u32);
        self.each("border", &[], &[(0, &near.buffer), (1, &x.buffer)], &params, count / 4);
        let y = self.tensor(grid.rows() * conv.n_out);
        self.multiply(conv, &near, &y, [grid.frames * stride, 0, stride, wide, dim, 0], Into::rows(0, conv.n_out), false, false, &["CONV"]);
        y
    }

    fn spectral(&self, x: Tensor, grid: Grid, a: &Spectral<wgpu::Buffer>) -> Tensor {
        let (dim, stride, width) = (a.dim, grid.stride(), a.heads * a.wide);
        let (near, both, back) = (self.pitch(dim), self.pitch(2 * width), self.pitch(width));
        let out = Grid { frames: grid.frames, bands: a.queries };
        let y = self.tensor(out.rows() * dim);
        // Some frames at a time, as keys and values are large.
        let most = ((SLICE / (stride as u64 * both as u64 * NUMBER)) as usize / 2 * 2).max(2);
        for first in (0..grid.frames).step_by(most) {
            let frames = most.min(grid.frames - first);
            let rows = frames * stride;
            let n = self.tensor(rows * near);
            self.normal(&a.norm, Some((&x, first * stride * dim)), &n, near, rows);
            let kv = self.tensor(rows * both);
            self.linear(&a.key_value, &n, 0, &kv, Into::rows(0, both), rows, near, false, false);
            drop(n);
            let found = self.tensor(frames * out.stride() * back);
            self.attention(
                Attention {
                    queries: a.queries,
                    keys: a.keys,
                    heads: a.heads,
                    batches: frames,
                    head: a.wide,
                    true_head: a.head,
                    q: [0, 0, pad(a.queries) * a.wide, a.wide],
                    k: [0, stride * both, 2 * a.wide, both],
                    v: [a.wide, stride * both, 2 * a.wide, both],
                    o: [0, out.stride() * back, a.wide, back],
                    g: [0; 4],
                    bias: (pad(a.queries), pad(a.keys)),
                },
                &a.query,
                &kv,
                &found,
                Some(&a.bias),
                None,
                None,
            );
            drop(kv);
            self.linear(&a.out, &found, 0, &y, Into::rows(first * out.stride() * dim, dim), frames * out.stride(), back, false, false);
        }
        drop(x);
        self.feed(&a.norm_feed, &a.feed_in, Activation::ValueGate, &a.feed_out, &y, grid.frames * out.stride());
        self.submit();
        y
    }

    fn read(&self, x: &Tensor, len: usize) -> Vec<f32> {
        let size = (len as u64 * NUMBER).next_multiple_of(4);
        let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.commands
            .borrow_mut()
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()))
            .copy_buffer_to_buffer(&x.buffer, 0, &copy, 0, size);
        self.submit();
        let (done, wait) = mpsc::channel();
        copy.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = done.send(r.is_ok());
        });
        self.wait();
        let mut out = vec![0f32; len];
        if wait.recv() != Ok(true) {
            self.lost.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert("it stopped answering".into());
            return out;
        }
        let view = match copy.slice(..).get_mapped_range() {
            Ok(view) => view,
            Err(_) => return out,
        };
        let halves: &[f16] = bytemuck::cast_slice(&view);
        out.par_chunks_mut(1 << 16).zip(halves.par_chunks(1 << 16)).for_each(|(o, h)| h[..o.len()].convert_to_f32_slice(o));
        out
    }

    fn add_everywhere(&self, x: &mut Tensor, row: &wgpu::Buffer, dim: usize) {
        let count = x.count / 4;
        self.each("spread", &[], &[(0, &x.buffer), (1, row)], &[u32::MAX, 1, dim as u32, 0], count);
    }

    fn add_rows(&self, x: &mut Tensor, grid: Grid, dim: usize, rows: &Tensor, count: usize) {
        let count = count.min(grid.frames);
        self.each("spread", &[], &[(0, &x.buffer), (1, &rows.buffer)], &[count, grid.stride(), dim, 1].map(|v| v as u32), count * grid.stride() * dim / 4);
    }

    fn downsample(&self, x: &Tensor, grid: Grid, down: &Downsample<wgpu::Buffer>) -> Tensor {
        let short = Grid { frames: grid.frames.div_ceil(2), bands: grid.bands };
        let mixed = self.slide(&down.conv, x, grid, grid.stride(), 2);
        let y = self.tensor(short.rows() * down.conv.dim);
        let rows = short.frames * grid.stride();
        self.linear(&down.proj, &mixed, 0, &y, Into::rows(0, down.conv.dim), rows, down.conv.dim, false, false);
        self.normal(&down.norm, None, &y, down.conv.dim, rows);
        self.silu(&y, rows * down.conv.dim);
        y
    }

    fn upsample(&self, x: &Tensor, skip: &Tensor, grid: Grid, proj: &Linear<wgpu::Buffer>) -> Tensor {
        let row = grid.stride() * proj.n_out;
        let y = self.tensor(grid.rows() * proj.n_out);
        self.each("stretch", &[], &[(0, &y.buffer), (1, &x.buffer)], &[grid.frames, row, grid.frames.div_ceil(2) - 1].map(|v| v as u32), grid.frames * row / 4);
        self.linear(proj, skip, 0, &y, Into::rows(0, proj.n_out), grid.frames * grid.stride(), proj.n_in, true, false);
        y
    }

    fn thin(&self, x: &Tensor, grid: Grid, dim: usize, step: usize) -> Tensor {
        let few = Grid { frames: grid.frames.div_ceil(step), bands: grid.bands };
        let row = grid.stride() * dim;
        let y = self.tensor(few.rows() * dim);
        self.each("thin", &[], &[(0, &y.buffer), (1, &x.buffer)], &[few.frames, row, step].map(|v| v as u32), few.frames * row / 4);
        y
    }
}

const _: () = assert!(BINS < 1040);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twins_get_numbers() {
        use wgpu::Backend::{Dx12, Vulkan};
        let kinds = [("A", Vulkan), ("A", Vulkan), ("B", Vulkan), ("A", Dx12), ("A", Dx12)].map(|(n, b)| (n.to_string(), b));
        assert_eq!(numbered(&kinds), ["A", "A (2)", "B", "A", "A (2)"]);
    }
}
