//! The networks, once for every backend: which weights there are, and the order
//! of the steps. How a step is computed is up to the [`Backend`].
//!
//! Activations are rows of channels. Rows form a grid of time frames by bands,
//! and every size is rounded up to a multiple of [`TILE`], because matrix units
//! in GPUs work on tiles of that size.

use crate::Error;
use crate::checkpoint::{Checkpoint, Floats};
use crate::model::{BINS, EncoderShape, FEATURES, HEAD, PATCH, PATCHES, SeparatorShape};

pub const TILE: usize = 16;

pub fn pad(n: usize) -> usize {
    n.next_multiple_of(TILE)
}

/// Rows of a tensor: `frames` by `bands`, stored as `pad(frames)` by `pad(bands)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub frames: usize,
    pub bands: usize,
}

impl Grid {
    pub fn stride(self) -> usize {
        pad(self.bands)
    }

    pub fn rows(self) -> usize {
        pad(self.frames) * self.stride()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Time,
    Band,
}

/// Row-major [n_out, n_in], both multiples of [`TILE`].
pub struct Linear<W> {
    pub w: W,
    pub b: Option<W>,
    pub n_in: usize,
    pub n_out: usize,
}

pub struct Norm<W> {
    pub scale: W,
    pub shift: Option<W>,
    pub dim: usize,
    pub eps: f32,
}

pub struct Conv<W> {
    /// [channels, kernel]
    pub w: W,
    pub b: W,
    pub dim: usize,
    pub kernel: usize,
}

pub struct GatedConv<W> {
    pub norm_in: Norm<W>,
    pub proj_in: Linear<W>,
    pub conv: Conv<W>,
    pub norm_out: Norm<W>,
    pub proj_out: Linear<W>,
}

pub struct Block<W> {
    pub dim: usize,
    pub heads: usize,
    pub head: usize,
    pub norm_attention: Norm<W>,
    pub qkv: Linear<W>,
    pub gate: Option<Linear<W>>,
    pub value_gain: Option<W>,
    pub out: Linear<W>,
    pub conv: Option<GatedConv<W>>,
    pub norm_feed: Norm<W>,
    pub feed_in: Linear<W>,
    pub feed_out: Linear<W>,
    pub activation: Activation,
    pub norm: Option<Norm<W>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    /// Halves the width: SiLU of the first half times the second.
    GateValue,
    /// Halves the width: the first half times SiLU of the second.
    ValueGate,
}

/// Learned queries that look at all the bands of a frame.
pub struct Spectral<W> {
    pub dim: usize,
    pub heads: usize,
    /// Width of a head, and the same rounded up.
    pub head: usize,
    pub wide: usize,
    pub queries: usize,
    pub keys: usize,
    /// [heads, pad(queries), wide]
    pub query: W,
    /// [heads, pad(queries), pad(keys)]
    pub bias: W,
    pub norm: Norm<W>,
    pub key_value: Linear<W>,
    pub out: Linear<W>,
    pub norm_feed: Norm<W>,
    pub feed_in: Linear<W>,
    pub feed_out: Linear<W>,
}

pub struct Adapter<W> {
    pub layers: usize,
    /// [layers, features]
    pub weight: W,
    pub bias: W,
    pub proj_in: Linear<W>,
    pub proj_out: Linear<W>,
    pub conv: Conv<W>,
}

pub struct Downsample<W> {
    pub conv: Conv<W>,
    pub proj: Linear<W>,
    pub norm: Norm<W>,
}

/// Cosine and sine for every position and pair of channels, [positions, head / 2, 2].
pub struct Rotary<W> {
    pub table: W,
    pub positions: usize,
}

pub struct Encoder<W> {
    pub shape: EncoderShape,
    pub embed: Linear<W>,
    pub embed_norm: Norm<W>,
    pub blocks: Vec<Block<W>>,
    pub norm: Norm<W>,
}

pub struct Separator<W> {
    pub shape: SeparatorShape,
    /// A 3x3 convolution, as nine matrices side by side: time first, then band.
    pub conv_in: Linear<W>,
    pub norm_in: Norm<W>,
    pub squeeze: Spectral<W>,
    pub conv_bands: Linear<W>,
    pub norm_bands: Norm<W>,
    pub pass: Vec<W>,
    pub adapters: Vec<Adapter<W>>,
    pub layers: Vec<[Block<W>; 2]>,
    pub down: Vec<Downsample<W>>,
    pub up: Vec<Linear<W>>,
    pub band_rotary: Rotary<W>,
    pub conv_back: Linear<W>,
    pub expand: Spectral<W>,
    pub conv_out: Linear<W>,
}

/// Computes the steps of the networks.
pub trait Backend {
    /// Weights.
    type W;
    /// Activations.
    type T;

    fn weights(&self, values: Floats) -> Self::W;
    /// Weights of a [`Linear`], row-major [n_out, n_in], in the order the backend likes best.
    fn matrix(&self, values: Floats, _n_in: usize) -> Self::W {
        self.weights(values)
    }
    /// What went wrong so far, such as running out of memory.
    fn trouble(&self) -> Option<String> {
        None
    }
    /// Fits the size of the work handed over at once to how fast the device is now. Heat can
    /// make it several times slower than it was at the start.
    fn retune(&self) {}
    /// Gives back memory that is only kept to be used again.
    fn clear(&self) {}
    /// Kernels run so far on a device that should be replaced after too many of them.
    fn worked(&self) -> u32 {
        0
    }
    /// Prints how long each kind of step took, if that was measured.
    fn report(&self) {}

    /// Embeds mel patches [tokens, 64].
    fn embed(&self, patches: &[f32], linear: &Linear<Self::W>, norm: &Norm<Self::W>) -> Self::T;
    fn norm(&self, x: &mut Self::T, norm: &Norm<Self::W>);
    fn block(&self, x: &mut Self::T, grid: Grid, axis: Axis, block: &Block<Self::W>, rotary: &Rotary<Self::W>);

    /// Room for the encoder's features, [steps, layers, FEATURES].
    fn features(&self, steps: usize, layers: usize) -> Self::T;
    /// Averages groups of channels of `x` into layer `layer` of `features`.
    fn pool(&self, x: &Self::T, dim: usize, features: &mut Self::T, steps: usize, layer: usize, layers: usize);
    /// Features between the steps `at` lie on, layer-normalised.
    fn interpolate(&self, features: &Self::T, steps: usize, layers: usize, at: &[(u32, f32)]) -> Self::T;
    /// One row for each of `grid.frames`, taken every `stride` frames of `features`.
    fn adapt(&self, features: &Self::T, frames: usize, stride: usize, adapter: &Adapter<Self::W>) -> Self::T;

    /// `spectrum` is [pad(frames), pad(BINS), n_in / 9].
    fn spectrum(&self, spectrum: &[f32]) -> Self::T;
    fn conv(&self, x: &Self::T, grid: Grid, conv: &Linear<Self::W>) -> Self::T;
    /// Attention over the bands and feed-forward layer; returns rows for `grid.frames` by `queries`.
    fn spectral(&self, x: Self::T, grid: Grid, spectral: &Spectral<Self::W>) -> Self::T;
    fn read(&self, x: &Self::T, len: usize) -> Vec<f32>;

    fn add_everywhere(&self, x: &mut Self::T, row: &Self::W, dim: usize);
    /// Adds row t of `rows` to every band of frame t, for the first `count` frames.
    fn add_rows(&self, x: &mut Self::T, grid: Grid, dim: usize, rows: &Self::T, count: usize);
    fn downsample(&self, x: &Self::T, grid: Grid, down: &Downsample<Self::W>) -> Self::T;
    /// Doubles the frames of `x` to those of `skip`, whose projection is added.
    fn upsample(&self, x: &Self::T, skip: &Self::T, grid: Grid, proj: &Linear<Self::W>) -> Self::T;
    /// Every `step`th frame of `x`.
    fn thin(&self, x: &Self::T, grid: Grid, dim: usize, step: usize) -> Self::T;
}

struct Loader<'a, B: Backend> {
    file: &'a Checkpoint,
    on: &'a B,
}

impl<B: Backend> Loader<'_, B> {
    fn vector(&self, name: &str, n: usize) -> Result<B::W, Error> {
        Ok(self.on.weights(padded(self.file.get(name, &[n])?, 1, n)))
    }

    fn linear(&self, name: &str, n_in: usize, n_out: usize) -> Result<Linear<B::W>, Error> {
        let w = padded(self.file.get(&format!("{name}.weight"), &[n_out, n_in])?, n_out, n_in);
        self.biased(name, w, pad(n_in), n_out)
    }

    fn biased(&self, name: &str, w: Floats, n_in: usize, n_out: usize) -> Result<Linear<B::W>, Error> {
        let bias = format!("{name}.bias");
        let b = if self.file.has(&bias) { Some(self.vector(&bias, n_out)?) } else { None };
        Ok(Linear { w: self.on.matrix(w, n_in), b, n_in, n_out: pad(n_out) })
    }

    /// [out, in, 3, 3] becomes [out, 9, in].
    fn conv2(&self, name: &str, n_in: usize, n_out: usize) -> Result<Linear<B::W>, Error> {
        let w = self.file.get(&format!("{name}.weight"), &[n_out, n_in, 3, 3])?;
        let wide = 9 * pad(n_in);
        let mut out = vec![0f32; pad(n_out) * wide];
        for (o, w) in w.chunks(9 * n_in).enumerate() {
            for (i, w) in w.chunks(9).enumerate() {
                for (k, w) in w.iter().enumerate() {
                    out[o * wide + k * pad(n_in) + i] = *w;
                }
            }
        }
        self.biased(name, out.into(), wide, n_out)
    }

    fn conv1(&self, name: &str, dim: usize, kernel: usize) -> Result<Conv<B::W>, Error> {
        let w = self.file.get(&format!("{name}.weight"), &[dim, 1, kernel])?;
        // [kernel, channels], so that channels lie side by side.
        let turned: Vec<f32> = (0..kernel * dim).map(|i| w[i % dim * kernel + i / dim]).collect();
        Ok(Conv { w: self.on.weights(turned.into()), b: self.vector(&format!("{name}.bias"), dim)?, dim, kernel })
    }

    fn rms(&self, name: &str, dim: usize, eps: f32) -> Result<Norm<B::W>, Error> {
        Ok(Norm { scale: self.vector(&format!("{name}.weight"), dim)?, shift: None, dim, eps })
    }

    fn layer_norm(&self, name: &str, dim: usize) -> Result<Norm<B::W>, Error> {
        let shift = Some(self.vector(&format!("{name}.bias"), dim)?);
        Ok(Norm { scale: self.vector(&format!("{name}.weight"), dim)?, shift, dim, eps: 1e-5 })
    }

    fn block(&self, name: &str, s: &SeparatorShape, kernel: usize) -> Result<Block<B::W>, Error> {
        let (dim, wide) = (s.dim, s.heads * HEAD);
        let n = |part: &str| format!("{name}.{part}");
        let conv = if kernel > 0 {
            Some(GatedConv {
                norm_in: self.rms(&n("conv.norm_in"), dim, TINY)?,
                proj_in: self.linear(&n("conv.proj_in"), dim, 2 * dim)?,
                conv: self.conv1(&n("conv.conv"), dim, kernel)?,
                norm_out: self.rms(&n("conv.norm_out"), dim, TINY)?,
                proj_out: self.linear(&n("conv.proj_out"), dim, dim)?,
            })
        } else {
            None
        };
        let value_gain = if s.value_gain {
            Some(self.on.weights(padded(self.file.get(&n("attention.value_gain"), &[s.heads, 1, 1])?, 1, s.heads)))
        } else {
            None
        };
        Ok(Block {
            dim,
            heads: s.heads,
            head: HEAD,
            norm_attention: self.rms(&n("attention.norm"), dim, TINY)?,
            qkv: self.linear(&n("attention.qkv"), dim, 3 * wide)?,
            gate: Some(self.linear(&n("attention.gate"), dim, s.heads)?),
            value_gain,
            out: self.linear(&n("attention.out"), wide, dim)?,
            conv,
            norm_feed: self.rms(&n("feed_forward.0"), dim, TINY)?,
            feed_in: self.linear(&n("feed_forward.1"), dim, 4 * dim)?,
            feed_out: self.linear(&n("feed_forward.3"), 4 * dim, dim)?,
            activation: Activation::Gelu,
            norm: Some(self.rms(&n("norm"), dim, TINY)?),
        })
    }

    fn encoder_block(&self, name: &str, s: &EncoderShape) -> Result<Block<B::W>, Error> {
        let dim = s.dim;
        let n = |part: &str| format!("{name}.{part}");
        Ok(Block {
            dim,
            heads: s.heads,
            head: dim / s.heads,
            norm_attention: self.layer_norm(&n("attention_norm"), dim)?,
            qkv: self.linear(&n("qkv"), dim, 3 * dim)?,
            gate: None,
            value_gain: None,
            out: self.linear(&n("attention_out"), dim, dim)?,
            conv: None,
            norm_feed: self.layer_norm(&n("feed_forward_norm"), dim)?,
            feed_in: self.linear(&n("feed_forward_in"), dim, 8 * dim)?,
            feed_out: self.linear(&n("feed_forward_out"), 4 * dim, dim)?,
            activation: Activation::GateValue,
            norm: None,
        })
    }

    fn spectral(&self, name: &str, s: &SeparatorShape, queries: usize, keys: usize) -> Result<Spectral<B::W>, Error> {
        let (dim, heads) = (s.spectral_dim, s.spectral_heads);
        let head = dim / heads;
        let wide = pad(head);
        let n = |part: &str| format!("{name}.{part}");
        let query = self.file.get(&n("queries"), &[heads, queries, head])?;
        let mut q = vec![0f32; heads * pad(queries) * wide];
        for h in 0..heads {
            for i in 0..queries {
                let from = (h * queries + i) * head;
                q[(h * pad(queries) + i) * wide..][..head].copy_from_slice(&query[from..from + head]);
            }
        }
        let bias = self.file.get(&n("bias"), &[heads, queries, keys])?;
        let mut b = vec![0f32; heads * pad(queries) * pad(keys)];
        for (i, row) in bias.chunks(keys).enumerate() {
            let at = i / queries * pad(queries) + i % queries;
            b[at * pad(keys)..][..keys].copy_from_slice(row);
        }
        // Heads get their rounded width: rows of the projection to keys and
        // values, and columns of the projection back, move apart.
        let kv = self.file.get(&n("key_value.weight"), &[2 * dim, dim])?;
        let mut wide_kv = vec![0f32; 2 * heads * wide * dim];
        for (i, row) in kv.chunks(dim).enumerate() {
            wide_kv[(i / head * wide + i % head) * dim..][..dim].copy_from_slice(row);
        }
        let back = self.file.get(&n("out.weight"), &[dim, dim])?;
        let mut wide_back = vec![0f32; dim * heads * wide];
        for (i, w) in back.iter().enumerate() {
            let (o, i) = (i / dim, i % dim);
            wide_back[o * heads * wide + i / head * wide + i % head] = *w;
        }
        let w = |v: Vec<f32>| self.on.weights(v.into());
        Ok(Spectral {
            dim,
            heads,
            head,
            wide,
            queries,
            keys,
            query: w(q),
            bias: w(b),
            norm: self.rms(&n("norm"), dim, 1e-6)?,
            key_value: Linear { w: self.on.matrix(wide_kv.into(), dim), b: None, n_in: dim, n_out: 2 * heads * wide },
            out: Linear { w: self.on.matrix(wide_back.into(), heads * wide), b: None, n_in: heads * wide, n_out: dim },
            norm_feed: self.rms(&n("feed_forward_norm"), dim, 1e-6)?,
            feed_in: self.linear(&n("feed_forward_in"), dim, 4 * dim)?,
            feed_out: self.linear(&n("feed_forward_out"), 2 * dim, dim)?,
        })
    }

    fn adapter(&self, name: &str, s: &SeparatorShape) -> Result<Adapter<B::W>, Error> {
        let n = |part: &str| format!("{name}.{part}");
        Ok(Adapter {
            layers: s.feature_layers,
            weight: self.on.weights(self.file.get(&n("layer_weight"), &[s.feature_layers, FEATURES])?),
            bias: self.vector(&n("layer_bias"), FEATURES)?,
            proj_in: self.linear(&n("proj_in"), FEATURES, s.dim)?,
            proj_out: self.linear(&n("proj_out"), s.dim, s.dim)?,
            conv: self.conv1(&n("conv"), s.dim, 3)?,
        })
    }
}

/// `x`, [rows, columns], with both rounded up. Untouched if they already are.
fn padded(x: Floats, rows: usize, columns: usize) -> Floats {
    let wide = pad(columns);
    let tall = if rows == 1 { 1 } else { pad(rows) };
    if (tall, wide) == (rows, columns) {
        return x;
    }
    let mut out = vec![0f32; tall * wide];
    for (o, x) in out.chunks_mut(wide).zip(x.chunks(columns)) {
        o[..columns].copy_from_slice(x);
    }
    out.into()
}

const TINY: f32 = 1e-24;

fn rotary<B: Backend>(on: &B, positions: usize, pairs: usize, angle: impl Fn(usize, usize) -> f64) -> Rotary<B::W> {
    let table: Vec<f32> = (0..positions * pairs)
        .flat_map(|i| {
            let (sin, cos) = angle(i / pairs, i % pairs).sin_cos();
            [cos as f32, sin as f32]
        })
        .collect();
    Rotary { table: on.weights(table.into()), positions }
}

fn sequence_rotary<B: Backend>(on: &B, positions: usize) -> Rotary<B::W> {
    rotary(on, positions, HEAD / 2, |p, i| p as f64 * 10000f64.powf(-2.0 * i as f64 / HEAD as f64))
}

impl<W> Encoder<W> {
    pub fn load<B: Backend<W = W>>(file: &Checkpoint, shape: EncoderShape, on: &B) -> Result<Self, Error> {
        let l = Loader { file, on };
        let cells = PATCH.0 * PATCH.1;
        let embed = file.get("patch_embedding.weight", &[shape.dim, 1, PATCH.0, PATCH.1])?;
        Ok(Self {
            shape,
            embed: l.biased("patch_embedding", embed, cells, shape.dim)?,
            embed_norm: l.layer_norm("patch_norm", shape.dim)?,
            blocks: (0..shape.depth).map(|i| l.encoder_block(&format!("blocks.{i}"), &shape)).collect::<Result<_, _>>()?,
            norm: l.layer_norm("norm", shape.dim)?,
        })
    }

    /// Positions on the grid of steps by patches: 1 to 112 turns along either side.
    pub fn rotary<B: Backend<W = W>>(&self, on: &B, steps: usize) -> Rotary<W> {
        let quarter = self.shape.dim / self.shape.heads / 4;
        let place = |i: usize, n: usize| if n < 2 { -1.0 } else { 2.0 * i as f64 / (n - 1) as f64 - 1.0 };
        rotary(on, steps * PATCHES, 2 * quarter, |p, i| {
            let along = if i < quarter { place(p / PATCHES, steps) } else { place(p % PATCHES, PATCHES) };
            along * std::f64::consts::PI * 112f64.powf((i % quarter) as f64 / (quarter - 1) as f64)
        })
    }

    /// Features of every layer, for the separator frames in `at`.
    pub fn run<B: Backend<W = W>>(&self, on: &B, mel: &[f32], rotary: &Rotary<W>, at: &[(u32, f32)], stop: &dyn Fn() -> bool) -> Option<B::T> {
        let steps = rotary.positions / PATCHES;
        let mut patches = vec![0f32; steps * PATCHES * PATCH.0 * PATCH.1];
        for (token, patch) in patches.chunks_mut(PATCH.0 * PATCH.1).enumerate() {
            let (step, band) = (token / PATCHES, token % PATCHES);
            for (t, row) in patch.chunks_mut(PATCH.1).enumerate() {
                let from = (step * PATCH.0 + t) * PATCHES * PATCH.1 + band * PATCH.1;
                row.copy_from_slice(&mel[from..from + PATCH.1]);
            }
        }
        let layers = self.blocks.len() + 1;
        let grid = Grid { frames: steps * PATCHES, bands: 1 };
        let mut x = on.embed(&patches, &self.embed, &self.embed_norm);
        let mut features = on.features(steps, layers);
        on.pool(&x, self.shape.dim, &mut features, steps, 0, layers);
        for (i, block) in self.blocks.iter().enumerate() {
            if stop() {
                return None;
            }
            on.block(&mut x, grid, Axis::Time, block, rotary);
            if i + 1 == self.blocks.len() {
                on.norm(&mut x, &self.norm);
            }
            on.pool(&x, self.shape.dim, &mut features, steps, i + 1, layers);
        }
        Some(on.interpolate(&features, steps, layers, at))
    }
}

/// What the separator would answer if it stopped here.
pub struct Peek {
    /// Layers done, of all layers.
    pub layer: usize,
    pub layers: usize,
    /// Song frames per frame of the masks.
    pub step: usize,
    pub frames: usize,
    /// As returned by [`Separator::run`].
    pub masks: Vec<f32>,
}

impl<W> Separator<W> {
    pub fn load<B: Backend<W = W>>(file: &Checkpoint, shape: SeparatorShape, on: &B) -> Result<Self, Error> {
        let l = Loader { file, on };
        let channels = 4 * shape.inputs();
        let (dim, narrow) = (shape.dim, shape.spectral_dim);
        let levels = shape.strides.iter().max().map_or(0, |s| s.ilog2() as usize);
        let pass = if shape.passes > 0 {
            let all = file.get("pass_embedding", &[shape.passes, dim])?;
            all.chunks(dim).map(|p| on.weights(p.to_vec().into())).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            shape,
            conv_in: l.conv2("encoder.conv_in", channels, narrow)?,
            norm_in: l.rms("encoder.norm_in", narrow, 1e-6)?,
            squeeze: l.spectral("encoder.attention", &shape, shape.bands, BINS)?,
            conv_bands: l.conv2("encoder.conv_out", narrow, dim)?,
            norm_bands: l.rms("encoder.norm_out", dim, 1e-6)?,
            pass,
            adapters: (0..9).map(|i| l.adapter(&format!("adapters.{i}"), &shape)).collect::<Result<_, _>>()?,
            layers: (0..8)
                .map(|i| Ok([l.block(&format!("layers.{i}.time"), &shape, shape.conv_kernel)?, l.block(&format!("layers.{i}.band"), &shape, 0)?]))
                .collect::<Result<_, Error>>()?,
            down: (0..levels)
                .map(|i| {
                    let n = format!("downsample.{i}");
                    Ok(Downsample {
                        conv: l.conv1(&format!("{n}.conv"), dim, 5)?,
                        proj: l.linear(&format!("{n}.proj"), dim, dim)?,
                        norm: l.rms(&format!("{n}.norm"), dim, TINY)?,
                    })
                })
                .collect::<Result<_, Error>>()?,
            up: (0..levels).map(|i| l.linear(&format!("upsample.{i}.proj"), dim, dim)).collect::<Result<_, _>>()?,
            band_rotary: sequence_rotary(on, shape.bands),
            conv_back: l.conv2("decoder.conv_in", dim, narrow)?,
            expand: l.spectral("decoder.attention", &shape, BINS, shape.bands)?,
            conv_out: l.conv2("decoder.conv_out", narrow, channels * shape.outputs())?,
        })
    }

    pub fn time_rotary<B: Backend<W = W>>(&self, on: &B, frames: usize) -> Rotary<W> {
        sequence_rotary(on, frames)
    }

    /// The residuals that carry the encoder's features into every layer.
    pub fn adapt<B: Backend<W = W>>(&self, on: &B, features: &B::T, frames: usize) -> Vec<(B::T, usize)> {
        let strides = std::iter::once(1).chain(self.shape.strides);
        self.adapters
            .iter()
            .zip(strides)
            .map(|(a, stride)| {
                let count = frames.div_ceil(stride);
                (on.adapt(features, count, stride, a), count)
            })
            .collect()
    }

    /// Masks for `spectrum`, [pad(frames), pad(BINS), channels in], as
    /// [pad(frames), pad(BINS), pad(channels out)]. Channels out are ordered as
    /// [real or imaginary, output, input, left or right].
    ///
    /// `peek` sees the answer the network has after each layer, for every
    /// `thin`th frame.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: Backend<W = W>>(
        &self,
        on: &B,
        spectrum: &[f32],
        frames: usize,
        residuals: &[(B::T, usize)],
        pass: usize,
        rotary: &Rotary<W>,
        thin: usize,
        peek: &mut dyn FnMut(Peek),
        stop: &dyn Fn() -> bool,
    ) -> Option<Vec<f32>> {
        let s = &self.shape;
        let mut grid = Grid { frames, bands: BINS };
        let mut x = on.conv(&on.spectrum(spectrum), grid, &self.conv_in);
        on.norm(&mut x, &self.norm_in);
        x = on.spectral(x, grid, &self.squeeze);
        grid.bands = s.bands;
        x = on.conv(&x, grid, &self.conv_bands);
        on.norm(&mut x, &self.norm_bands);
        if !self.pass.is_empty() {
            on.add_everywhere(&mut x, &self.pass[pass.min(self.pass.len() - 1)], s.dim);
        }
        on.add_rows(&mut x, grid, s.dim, &residuals[0].0, residuals[0].1);

        let layers = self.layers.len();
        let mut skips: Vec<(B::T, Grid)> = Vec::new();
        let mut stride = 1;
        for (i, [time, band]) in self.layers.iter().enumerate() {
            if thin > 0 {
                let step = (thin / stride).max(1);
                let few = Grid { frames: grid.frames.div_ceil(step), bands: grid.bands };
                let masks = if step > 1 { self.masks(on, &on.thin(&x, grid, s.dim, step), few) } else { self.masks(on, &x, few) };
                peek(Peek { layer: i, layers, step: step * stride, frames: few.frames, masks });
            }
            if stop() {
                return None;
            }
            let next = s.strides[i];
            if next > stride {
                let shorter = on.downsample(&x, grid, &self.down[skips.len()]);
                skips.push((std::mem::replace(&mut x, shorter), grid));
                grid.frames = grid.frames.div_ceil(2);
            } else if next < stride {
                let (skip, longer) = skips.pop().expect("strides rise before they fall");
                x = on.upsample(&x, &skip, longer, &self.up[skips.len()]);
                grid = longer;
            }
            stride = next;
            on.block(&mut x, grid, Axis::Time, time, rotary);
            on.block(&mut x, grid, Axis::Band, band, &self.band_rotary);
            on.add_rows(&mut x, grid, s.dim, &residuals[i + 1].0, residuals[i + 1].1);
        }
        Some(self.masks(on, &x, grid))
    }

    fn masks<B: Backend<W = W>>(&self, on: &B, x: &B::T, grid: Grid) -> Vec<f32> {
        let y = on.conv(x, grid, &self.conv_back);
        let y = on.spectral(y, grid, &self.expand);
        let grid = Grid { frames: grid.frames, bands: BINS };
        on.read(&on.conv(&y, grid, &self.conv_out), grid.rows() * self.conv_out.n_out)
    }
}
