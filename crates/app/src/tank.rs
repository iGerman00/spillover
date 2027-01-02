//! A glass tank of liquids, one per stem, that takes the place of a meter.
//!
//! The liquid is a few hundred drops that push each other apart (double density
//! relaxation, after Clavet, Beaudoin and Poulin, 2005). Bass is the heaviest and vocals
//! the lightest, so whatever the music stirs up settles into layers again.

use eframe::egui::{self, Align2, Color32, ColorImage, CornerRadius, Painter, Pos2, Rect, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2, pos2, vec2};

use crate::lanes::MAX_STEMS;
use crate::theme::*;

/// Drops in a full tank.
const FULL: usize = 860;
/// Physics steps per second.
const PACE: f32 = 120.0;
/// How far drops feel each other, in points. All speeds are points per step.
const REACH: f32 = 8.0;
const GRAVITY: f32 = 0.045;
const REST: f32 = 2.3;
const PRESSURE: f32 = 0.075;
const NEAR: f32 = 0.16;
const FASTEST: f32 = 3.0;
/// How heavy the liquids are. Lanes past the first four only matter once a song has them.
const WEIGHT: [f32; MAX_STEMS] = [0.70, 0.90, 1.0, 0.80, 0.85, 0.55, 0.75, 0.65];
/// How far a drop is seen.
const BLOB: f32 = 6.0;

#[derive(Clone, Copy)]
struct Drop {
    at: Vec2,
    v: Vec2,
    stem: usize,
}

/// What reaches the tank from outside during a frame.
#[derive(Default)]
pub struct Stir {
    /// Drops there should be of each liquid, as parts of a full tank.
    pub amounts: [f32; MAX_STEMS],
    /// How loud each stem is, 0..=1.
    pub levels: [f32; MAX_STEMS],
    /// How far the tank itself moved, in points.
    pub moved: Vec2,
    /// Where the pointer is inside, and how far it moved.
    pub pointer: Option<(Vec2, Vec2)>,
}

pub struct Tank {
    drops: Vec<Drop>,
    size: Vec2,
    /// Steps owed.
    time: f32,
    /// Steps since anything last happened.
    calm: u32,
    heard: [f32; MAX_STEMS],
    speed: Vec2,
    chance: u32,
    texture: Option<TextureHandle>,
    /// What the texture shows is out of date.
    stale: bool,
}

impl Default for Tank {
    fn default() -> Self {
        Self { drops: Vec::new(), size: Vec2::ZERO, time: 0.0, calm: 0, heard: [0.0; MAX_STEMS], speed: Vec2::ZERO, chance: 0x2545_F491, texture: None, stale: true }
    }
}

impl Tank {
    fn random(&mut self) -> f32 {
        self.chance ^= self.chance << 13;
        self.chance ^= self.chance >> 17;
        self.chance ^= self.chance << 5;
        self.chance as f32 / u32::MAX as f32
    }

    /// Lets `dt` seconds pass. Says whether anything still moves.
    pub fn flow(&mut self, dt: f32, size: Vec2, stir: &Stir, reduced: bool) -> bool {
        if dt == 0.0 {
            // The same moment, laid out again.
            return !self.asleep();
        }
        if self.size != size {
            (self.size, self.calm, self.stale) = (size, 0, true);
        }
        let want = stir.amounts.map(|a| (a * FULL as f32).round() as usize);
        if reduced {
            self.lay(want);
            return false;
        }
        let mut have = [0usize; MAX_STEMS];
        self.drops.iter().for_each(|d| have[d.stem] += 1);
        // The tank jerks one way, the liquid stays behind.
        let speed = stir.moved / (dt * PACE).max(0.1);
        let jerk = (speed - self.speed).clamp(Vec2::splat(-2.0), Vec2::splat(2.0)) * 0.6;
        self.speed = speed;
        let kicks: [f32; MAX_STEMS] = std::array::from_fn(|s| (stir.levels[s] - self.heard[s] - 0.05).max(0.0));
        // Falls more slowly than it rises, so that only new hits count.
        self.heard = std::array::from_fn(|s| stir.levels[s].max(self.heard[s] - dt * 1.6));
        let touched = stir.pointer.is_some_and(|(_, by)| by.length() > 0.2);
        if have != want || jerk.length() > 0.02 || touched || kicks.iter().any(|k| *k > 0.0) {
            self.calm = 0;
        }
        if self.asleep() || (self.drops.is_empty() && want == [0; MAX_STEMS]) {
            return false;
        }
        self.disturb(jerk, kicks, stir.pointer);
        self.time = (self.time + dt * PACE).min(6.0);
        while self.time >= 1.0 {
            self.time -= 1.0;
            self.trade(want);
            self.step(want == [0; MAX_STEMS]);
            self.calm += 1;
        }
        self.stale = true;
        true
    }

    fn asleep(&self) -> bool {
        self.calm > 8 * PACE as u32
    }

    /// Layers without any movement.
    fn lay(&mut self, want: [usize; MAX_STEMS]) {
        let mut have = [0usize; MAX_STEMS];
        self.drops.iter().for_each(|d| have[d.stem] += 1);
        if have == want && self.calm > 0 {
            return;
        }
        self.drops.clear();
        let gap = 3.15;
        let across = (self.size.x / gap) as usize;
        for stem in heaviest_first() {
            for _ in 0..want[stem] {
                let i = self.drops.len();
                let at = vec2((i % across.max(1)) as f32 + 0.5, 0.0) * gap;
                self.drops.push(Drop { at: vec2(at.x, self.size.y - gap * (0.5 + (i / across.max(1)) as f32)), v: Vec2::ZERO, stem });
            }
        }
        (self.calm, self.stale) = (1, true);
    }

    /// Pushes from outside.
    fn disturb(&mut self, jerk: Vec2, kicks: [f32; MAX_STEMS], pointer: Option<(Vec2, Vec2)>) {
        // Every hit comes from somewhere along the floor.
        let from: [f32; MAX_STEMS] = std::array::from_fn(|_| self.random() * self.size.x);
        for d in &mut self.drops {
            d.v -= jerk;
            let k = kicks[d.stem];
            if k > 0.0 {
                let off = (d.at.x - from[d.stem]) / 22.0;
                let push = k * (-off * off).exp();
                d.v += vec2(off * push * 1.6, -push * 3.4);
            }
            if let Some((at, by)) = pointer {
                let near = (1.0 - (d.at - at).length() / 16.0).max(0.0);
                d.v += (by * 0.35).clamp(Vec2::splat(-2.5), Vec2::splat(2.5)) * near;
            }
        }
    }

    /// Pours in what is missing and lets out what is too much, a drop at a time.
    fn trade(&mut self, want: [usize; MAX_STEMS]) {
        let mut have = [0usize; MAX_STEMS];
        self.drops.iter().for_each(|d| have[d.stem] += 1);
        if want == [0; MAX_STEMS] {
            // The plug is out.
            let hole = vec2(self.size.x / 2.0, self.size.y);
            for _ in 0..6 {
                if let Some(i) = self.drops.iter().position(|d| (d.at - hole).length() < 8.0) {
                    self.drops.swap_remove(i);
                }
            }
            return;
        }
        for stem in 0..MAX_STEMS {
            if have[stem] > want[stem] {
                let nth = (self.random() * have[stem] as f32) as usize;
                if let Some(i) = self.drops.iter().enumerate().filter(|(_, d)| d.stem == stem).nth(nth).map(|(i, _)| i) {
                    self.drops.swap_remove(i);
                }
            }
        }
        for _ in 0..5 {
            let short: [usize; MAX_STEMS] = std::array::from_fn(|s| want[s].saturating_sub(have[s]));
            let all: usize = short.iter().sum();
            if all == 0 {
                return;
            }
            let mut pick = (self.random() * all as f32) as usize;
            let stem = (0..MAX_STEMS).find(|s| if pick < short[*s] { true } else { pick -= short[*s]; false }).unwrap_or(0);
            let at = vec2(spout(self.size) + (self.random() - 0.5) * 7.0, 1.0);
            if self.drops.iter().all(|d| (d.at - at).length() > 2.2) {
                let v = vec2((self.random() - 0.5) * 0.1, 1.5);
                self.drops.push(Drop { at, v, stem });
                have[stem] += 1;
            }
        }
    }

    fn step(&mut self, draining: bool) {
        let drops = &mut self.drops;
        // Neighbours are found by going along x.
        drops.sort_unstable_by(|a, b| a.at.x.total_cmp(&b.at.x));
        let n = drops.len();
        let mut pairs: Vec<(u32, u32, f32)> = Vec::with_capacity(n * 10);
        for i in 0..n {
            for j in i + 1..n {
                let d = drops[j].at - drops[i].at;
                if d.x >= REACH {
                    break;
                }
                let l = d.length_sq();
                if l < REACH * REACH {
                    pairs.push((i as u32, j as u32, 1.0 - l.sqrt() / REACH));
                }
            }
        }
        let was: Vec<Vec2> = drops.iter().map(|d| d.at).collect();

        // Light ones rise among heavy ones, and neighbours drag each other along.
        let mut around: Vec<(f32, f32)> = drops.iter().map(|d| (WEIGHT[d.stem], 1.0)).collect();
        for (i, j, q) in &pairs {
            let (i, j) = (*i as usize, *j as usize);
            for (a, b) in [(i, j), (j, i)] {
                around[a].0 += q * WEIGHT[drops[b].stem];
                around[a].1 += q;
            }
            let drag = (drops[j].v - drops[i].v) * (0.05 * q);
            drops[i].v += drag;
            drops[j].v -= drag;
        }
        // Once nothing disturbs it any more, it comes to rest for good.
        let tired = 0.003 + 0.12 * ((self.calm as f32 / PACE - 4.0) / 3.0).clamp(0.0, 1.0);
        let hole = vec2(self.size.x / 2.0, self.size.y);
        for (d, (weight, sum)) in drops.iter_mut().zip(&around) {
            let lift = (WEIGHT[d.stem] - weight / sum) * 6.0;
            d.v.y += GRAVITY * (1.0 + lift);
            if draining {
                let to = hole - d.at;
                d.v.x += to.x.signum() * 0.004;
            }
            d.v *= 1.0 - tired;
            let speed = d.v.length();
            if speed > FASTEST {
                d.v *= FASTEST / speed;
            }
            d.at += d.v;
        }

        // Pressure, from how crowded it is where they have moved to.
        let mut crowd = vec![(0f32, 0f32); n];
        for (i, j, q) in &mut pairs {
            let d = drops[*j as usize].at - drops[*i as usize].at;
            *q = (1.0 - d.length() / REACH).max(0.0);
            for k in [*i, *j] {
                crowd[k as usize].0 += *q * *q;
                crowd[k as usize].1 += *q * *q * *q;
            }
        }
        // Walls count as more of the same, or the liquid would climb them.
        let size = self.size;
        let walls = |at: Vec2| [(at.x, vec2(1.0, 0.0)), (size.x - at.x, vec2(-1.0, 0.0)), (size.y - at.y, vec2(0.0, -1.0))].map(|(far, way)| ((1.0 - 2.0 * far.max(0.0) / REACH).max(0.0), way));
        for (d, c) in drops.iter().zip(&mut crowd) {
            for (q, _) in walls(d.at) {
                c.0 += 1.6 * q * q;
                c.1 += 1.6 * q * q * q;
            }
        }
        for (d, c) in drops.iter_mut().zip(&crowd) {
            for (q, way) in walls(d.at) {
                d.at += way * ((PRESSURE * (c.0 - REST).max(0.0) * q + NEAR * c.1 * q * q) * 0.8);
            }
        }
        for (i, j, q) in &pairs {
            let (i, j) = (*i as usize, *j as usize);
            if *q <= 0.0 {
                continue;
            }
            let d = drops[j].at - drops[i].at;
            let l = d.length();
            // Two in the same place part in any direction.
            let way = if l > 1e-3 { d / l } else { Vec2::angled((i * 7 + j) as f32) };
            // Pulling would leave holes near walls, so there is hardly any.
            let press = PRESSURE * ((crowd[i].0 - REST).max(-0.4) + (crowd[j].0 - REST).max(-0.4)) / 2.0;
            let near = NEAR * (crowd[i].1 + crowd[j].1) / 2.0;
            let push = way * ((press * q + near * q * q) / 2.0);
            drops[i].at -= push;
            drops[j].at += push;
        }
        let wall = 1.2;
        for (d, was) in drops.iter_mut().zip(was) {
            d.at = d.at.clamp(vec2(wall, wall - 6.0), self.size - Vec2::splat(wall));
            d.v = d.at - was;
        }
    }

    /// The liquid, seen against a light. `clear` is how strictly the colours keep apart.
    fn picture(&self, [wide, high]: [usize; 2], clear: f32, colors: &[Color32]) -> ColorImage {
        let scale = wide as f32 / self.size.x;
        let mut field = vec![[0f32; MAX_STEMS]; wide * high];
        let r = BLOB * scale;
        for d in &self.drops {
            let c = d.at * scale;
            let (x0, x1) = ((c.x - r).max(0.0) as usize, ((c.x + r) as usize + 1).min(wide));
            let (y0, y1) = ((c.y - r).max(0.0) as usize, ((c.y + r).max(0.0) as usize + 1).min(high));
            for y in y0..y1 {
                for x in x0..x1 {
                    let l = (vec2(x as f32 + 0.5, y as f32 + 0.5) - c).length_sq() / (r * r);
                    if l < 1.0 {
                        field[y * wide + x][d.stem] += 0.6 * (1.0 - l) * (1.0 - l);
                    }
                }
            }
        }
        let sum = |i: usize| field[i].iter().sum::<f32>();
        const EDGE: f32 = 0.42;
        let pixels = (0..wide * high)
            .map(|i| {
                let all = sum(i);
                let cover = ((all - EDGE) * 2.8 * scale + 0.5).clamp(0.0, 1.0);
                if cover == 0.0 {
                    return Color32::TRANSPARENT;
                }
                let (mut rgb, mut weights) = ([0f32; 3], 0.0);
                for (f, c) in field[i].iter().zip(colors) {
                    let w = (f / all).powf(clear);
                    weights += w;
                    for (to, v) in rgb.iter_mut().zip([c.r(), c.g(), c.b()]) {
                        *to += w * v as f32;
                    }
                }
                // Bright where it meets the air from below, deeper towards the floor.
                let step = (1.5 * scale) as usize + 1;
                let over = if i >= step * wide { sum(i - step * wide) } else { all };
                let skin = ((all - over) * 1.1).clamp(0.0, 1.0) * (1.0 - (all - EDGE) / 1.6).clamp(0.0, 1.0);
                let deep = 0.98 - 0.30 * (i / wide) as f32 / high as f32;
                let c = rgb.map(|v| (v / weights * deep) as u8);
                shade(Color32::from_rgb(c[0], c[1], c[2]), 0.55 * skin).gamma_multiply(cover)
            })
            .collect();
        ColorImage::new([wide, high], pixels)
    }

    /// The tank in `rect`, which is a little larger than the liquid's own space. `sure`
    /// muddles the colours while the network is undecided, and is written on the glass.
    pub fn draw(&mut self, p: &Painter, rect: Rect, light_on: f32, clear: f32, sure: Option<f32>, colors: &[Color32]) {
        let bezel = CornerRadius::same(7);
        p.rect_filled(rect.translate(vec2(0.0, 1.0)), bezel, light(30));
        p.rect_filled(rect, bezel, Color32::from_rgb(0x16, 0x17, 0x18));
        let glass = inside(rect);
        let p = &p.with_clip_rect(glass.intersect(p.clip_rect()));
        let back = |t: f32| mix(Color32::from_rgb(0x1B, 0x1E, 0x20), Color32::from_rgb(0x4A, 0x50, 0x50), t * (0.35 + 0.65 * light_on));
        let mut m = egui::Mesh::default();
        for (at, t) in [(glass.left_top(), 0.35), (glass.right_top(), 0.35), (glass.right_bottom(), 1.0), (glass.left_bottom(), 1.0)] {
            m.colored_vertex(at, back(t));
        }
        m.add_triangle(0, 1, 2);
        m.add_triangle(0, 2, 3);
        p.add(egui::Shape::mesh(m));

        let scale = p.pixels_per_point();
        let pixels = [(glass.width() * scale).round() as usize, (glass.height() * scale).round() as usize];
        if self.size != Vec2::ZERO && (self.stale || self.texture.as_ref().is_none_or(|t| t.resolution() != pixels)) {
            let picture = self.picture(pixels, clear, colors);
            match &mut self.texture {
                Some(t) => t.set(picture, TextureOptions::LINEAR),
                None => self.texture = Some(p.ctx().load_texture("tank", picture, TextureOptions::LINEAR)),
            }
            self.stale = false;
        }
        if let Some(t) = &self.texture {
            let tint = shade(Color32::WHITE, -0.28 * (1.0 - light_on));
            p.image(t.id(), glass, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
        }

        // Marks as on a measuring jug.
        for i in 1..8 {
            let y = glass.bottom() - glass.height() * i as f32 / 8.0;
            let long = if i % 2 == 0 { 9.0 } else { 5.0 };
            p.hline(glass.left()..=glass.left() + long, y, Stroke::new(1.0, light(90)));
        }
        // The spout.
        let x = glass.left() + spout(glass.size());
        let pipe = Rect::from_min_max(pos2(x - 6.5, glass.top() - 4.0), pos2(x + 6.5, glass.top() + 3.5));
        p.rect_filled(pipe, 1, shade(CAP, 0.1));
        p.vline(x - 3.5, pipe.y_range(), Stroke::new(1.5, light(80)));
        // Reflections.
        let shine = |from: f32, to: f32, alpha: u8| {
            let slant = 9.0;
            let points: Vec<Pos2> = vec![pos2(from + slant, glass.top()), pos2(to + slant, glass.top()), pos2(to - slant, glass.bottom()), pos2(from - slant, glass.bottom())];
            p.add(egui::Shape::convex_polygon(points, light(alpha), Stroke::NONE));
        };
        shine(glass.left() + 22.0, glass.left() + 36.0, 15);
        shine(glass.left() + 41.0, glass.left() + 45.0, 11);
        p.rect_stroke(glass, 4, Stroke::new(1.0, light(34)), StrokeKind::Inside);
        if let Some(sure) = sure {
            let at = pos2(glass.left() + 15.0, glass.top() + 10.0);
            let words = format!("{:.0}% SURE", sure * 100.0);
            p.text(at + vec2(0.0, 1.0), Align2::LEFT_CENTER, &words, legend(12.5), dark(150));
            p.text(at, Align2::LEFT_CENTER, words, legend(12.5), LEGEND);
        }
    }

    /// The liquids look different although none of them moved.
    pub fn repaint(&mut self) {
        self.stale = true;
    }
}

/// Where the liquid is in a tank of this outline.
pub fn inside(rect: Rect) -> Rect {
    rect.shrink(6.0)
}

fn spout(size: Vec2) -> f32 {
    size.x * 0.78
}

fn heaviest_first() -> [usize; MAX_STEMS] {
    let mut all = std::array::from_fn(|i| i);
    all.sort_by(|a, b| WEIGHT[*b].total_cmp(&WEIGHT[*a]));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Vec2 = vec2(140.0, 66.0);

    fn run(tank: &mut Tank, stir: &Stir, seconds: f32) -> bool {
        (0..(seconds * 60.0) as usize).fold(true, |_, _| tank.flow(1.0 / 60.0, SIZE, stir, false))
    }

    fn save(tank: &Tank, name: &str) {
        let Ok(folder) = std::env::var("TANK_SHOTS") else { return };
        let i = tank.picture([560, 264], 3.0, &STEMS);
        let mut out = b"P6 560 264 255\n".to_vec();
        i.pixels().iter().for_each(|c| out.extend([c.r(), c.g(), c.b()]));
        std::fs::write(format!("{folder}/{name}.ppm"), out).unwrap();
    }

    /// Parts of a full tank for the first four lanes, and none for the rest.
    fn parts(four: [f32; 4]) -> [f32; MAX_STEMS] {
        std::array::from_fn(|i| four.get(i).copied().unwrap_or(0.0))
    }

    #[test]
    fn liquids_settle_into_layers_and_drain() {
        let mut tank = Tank::default();
        let mut stir = Stir { amounts: parts([0.2, 0.3, 0.2, 0.3]), ..Default::default() };
        run(&mut tank, &stir, 1.0);
        save(&tank, "a-pouring");
        run(&mut tank, &stir, 5.0);
        save(&tank, "b-poured");
        stir.levels = parts([0.0, 0.9, 0.0, 0.0]);
        run(&mut tank, &stir, 0.12);
        save(&tank, "c-hit");
        stir.levels = [0.0; MAX_STEMS];
        assert!(!run(&mut tank, &stir, 14.0), "it comes to rest");
        save(&tank, "d-rest");
        assert_eq!(tank.drops.len(), FULL);
        assert!(tank.drops.iter().all(|d| d.at.x >= 0.0 && d.at.x <= SIZE.x && d.at.y <= SIZE.y));
        let height = |s: usize| {
            let of: Vec<f32> = tank.drops.iter().filter(|d| d.stem == s).map(|d| SIZE.y - d.at.y).collect();
            of.iter().sum::<f32>() / of.len() as f32
        };
        let present: Vec<usize> = heaviest_first().into_iter().filter(|s| tank.drops.iter().any(|d| d.stem == *s)).collect();
        assert_eq!(present.len(), 4);
        let heights: Vec<f32> = present.iter().map(|s| height(*s)).collect();
        eprintln!("{heights:?} top {}", tank.drops.iter().map(|d| SIZE.y - d.at.y).fold(0.0, f32::max));
        assert!(heights.is_sorted(), "{heights:?}");
        // One stem goes, the others stay.
        stir.amounts[1] = 0.0;
        run(&mut tank, &stir, 3.0);
        save(&tank, "e-muted");
        assert!(tank.drops.iter().all(|d| d.stem != 1));
        stir.amounts = [0.0; MAX_STEMS];
        run(&mut tank, &stir, 0.5);
        save(&tank, "f-draining");
        assert!(!run(&mut tank, &stir, 12.0));
        assert!(tank.drops.is_empty(), "{} left", tank.drops.len());
    }

    #[test]
    fn reduced_motion_lays_still_layers() {
        let mut tank = Tank::default();
        let stir = Stir { amounts: parts([0.2, 0.3, 0.2, 0.3]), ..Default::default() };
        assert!(!tank.flow(0.016, SIZE, &stir, true));
        assert_eq!(tank.drops.len(), FULL);
    }

    #[test]
    fn piano_and_rest_have_liquids_of_their_own() {
        let mut tank = Tank::default();
        let colors: Vec<Color32> = crate::lanes::piano().iter().map(|l| l.color).collect();
        let mut stir = Stir { amounts: parts([0.15, 0.2, 0.2, 0.15]), ..Default::default() };
        stir.amounts[4] = 0.3;
        run(&mut tank, &stir, 8.0);
        assert_eq!(tank.drops.len(), FULL);
        for stem in 0..5 {
            assert!(tank.drops.iter().any(|d| d.stem == stem), "no liquid for stem {stem}");
        }
        assert!(tank.drops.iter().all(|d| d.stem < 5));
        // A tank of rest alone is drawn in the rest colour: cool, not warm.
        let mut tank = Tank::default();
        let mut rest_only = Stir { amounts: parts([0.0; 4]), ..Default::default() };
        rest_only.amounts[4] = 0.9;
        run(&mut tank, &rest_only, 8.0);
        assert!(tank.drops.len() > 400 && tank.drops.iter().all(|d| d.stem == 4));
        let cool = |picture: &ColorImage| {
            picture.pixels().iter().filter(|c| c.a() > 0 && c.g() as u16 > c.r() as u16 + 20 && c.b() as u16 > c.r() as u16 + 20).count()
        };
        assert!(cool(&tank.picture([280, 132], 3.0, &colors)) > 50, "rest is not drawn in its own colour");
        // Without the fifth colour there is nothing to draw it with.
        assert_eq!(cool(&tank.picture([280, 132], 3.0, &STEMS)), 0);
        // Letting the piano go leaves rest behind.
        let mut tank = Tank::default();
        let mut both = Stir { amounts: parts([0.15, 0.2, 0.2, 0.15]), ..Default::default() };
        both.amounts[4] = 0.3;
        run(&mut tank, &both, 8.0);
        both.amounts[3] = 0.0;
        run(&mut tank, &both, 3.0);
        assert!(tank.drops.iter().all(|d| d.stem != 3));
        assert!(tank.drops.iter().any(|d| d.stem == 4));
    }
}
