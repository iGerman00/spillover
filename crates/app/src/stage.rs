//! The middle of the window: the song, the lens over the part being worked on, and
//! the lanes its lamps fall into.

use std::time::Instant;

use eframe::egui::{self, Align2, Color32, CornerRadius, CursorIcon, Mesh, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo, Role, lerp, pos2, vec2};
use spillover_engine::Model;
use spillover_models as models;

use crate::app::{App, COLUMN, Progress, State};
use crate::bank::{Bank, PEAK};
use crate::lanes;
use crate::lens::{Lens, PITCHES, Spark, TIMES};
use crate::motion::{Feel, QUICK, SMOOTH};
use crate::theme::*;
use crate::widgets::{Tip, icons, lamp_button, slider};

/// Width of the controls beside each lane, and of the space beside the song above them.
const CONTROLS: f32 = 238.0;
/// Seconds a lamp falls, and by how much the last one of a batch sets out later.
const FALL: f32 = 0.62;
const SPREAD: f32 = 0.16;

/// Lamps on their way down.
pub struct Spill {
    sparks: Vec<Spark>,
    /// Where in the song the first column of the matrix was, and how much one column is, in frames.
    start: f32,
    column: f32,
    /// Columns by which the picture was still on its way when they let go.
    away: f32,
    born: Instant,
}

/// Part of a lane that lamps are about to land in, in frames.
pub struct Growth {
    start: f32,
    end: f32,
    /// Up to here there was a draft before.
    known: f32,
    born: Instant,
}

impl Spill {
    pub fn new(sparks: Vec<Spark>, start: i64, away: f32) -> Self {
        Self { sparks, start: start as f32, column: COLUMN as f32, away, born: Instant::now() }
    }

    pub fn over(&self) -> bool {
        self.born.elapsed().as_secs_f32() > FALL + SPREAD
    }
}

impl Growth {
    pub fn new(start: usize, frames: usize, known: usize) -> Self {
        Self { start: start as f32, end: (start + frames) as f32, known: known as f32, born: Instant::now() }
    }

    pub fn over(&self) -> bool {
        self.born.elapsed().as_secs_f32() > FALL + SPREAD + 0.5
    }

    /// Height of the lane at `frame`, and how much of the lamps has arrived, 0..=1, if this
    /// growth is about it.
    fn at(&self, frame: f32, age: f32) -> Option<(f32, f32)> {
        if frame < self.start || frame >= self.end {
            return None;
        }
        let along = (frame - self.start) / (self.end - self.start);
        let t = ((age - FALL * 0.9 - SPREAD * along) / 0.3).clamp(0.0, 1.0);
        // A little too high first, like something poured in.
        Some((if frame < self.known { 1.0 + t * (1.0 - t) } else { t * (1.0 + 0.5 * (1.0 - t)) }, t))
    }
}

/// Bars three points apart. `look` gives the height factor and colour at a frame.
fn wave(p: &Painter, rect: Rect, peaks: &[f32], frames: usize, look: impl Fn(f32) -> (f32, Color32)) {
    if frames == 0 || rect.height() < 4.0 {
        return;
    }
    let pitch = 3.0;
    let count = (rect.width() / pitch) as usize;
    let mid = rect.center().y;
    let mut mesh = Mesh::default();
    for i in 0..count {
        let at = |i: usize| i as f32 / count as f32 * frames as f32;
        let (from, to) = (at(i) as usize / PEAK, (at(i + 1) as usize).div_ceil(PEAK));
        let Some(peak) = peaks.get(from..to.clamp(from + 1, peaks.len().max(from + 1))) else { break };
        // An average, as the loudest moments of a finished song are all the same.
        let peak = peak.iter().sum::<f32>() / peak.len() as f32;
        let (grown, color) = look(at(i));
        // Bent so that tails stay visible.
        let h = (peak.min(1.0).powf(0.7) * rect.height() * 0.5 * grown).min(rect.height() * 0.5).max(0.7 * grown.min(1.0));
        if h > 0.0 {
            let x = rect.left() + i as f32 * pitch;
            mesh.add_colored_rect(Rect::from_min_max(pos2(x, mid - h), pos2(x + 2.0, mid + h)), color);
        }
    }
    p.add(Shape::mesh(mesh));
}

impl App {
    pub fn stage(&mut self, ui: &mut Ui, body: Rect, frame: &eframe::Frame) {
        let working = self.shown_is_working();
        let finished = matches!(self.shown().map(|s| &s.state), Some(State::Done(_)));
        let new = self.is_new();
        let scale = ui.ctx().pixels_per_point();

        // The welcome takes the place of everything but the lens.
        let strip = Rect::from_min_max(body.min + vec2(CONTROLS, 0.0), pos2(body.right(), body.top() + 46.0));
        let above = self.motion.to("strip", if new { 0.0 } else { 66.0 }, SMOOTH);
        let count = self.shown().map_or(lanes::standard().len(), |s| s.lanes.len()).max(1);
        let below = if new { 330.0 } else { count as f32 * 38.0 + (count - 1) as f32 * 6.0 + 30.0 };
        let top = body.top() + above;
        let matrix = Lens::fit(Rect::from_min_max(pos2(body.left() + 7.0, top + 7.0), pos2(body.right() - 7.0, body.bottom() - below - 23.0)), scale);
        let full = matrix.expand(6.0);
        let well = full.with_max_y(full.bottom() + 10.0);
        // Closes like a shutter when the lamps are hidden. The welcome needs them.
        let hidden = self.settings.hide_lamps && !new;
        let open = self.motion.to("lamps", if hidden { 0.0 } else { 1.0 }, SMOOTH).clamp(0.0, 1.0);
        let lanes = Rect::from_min_max(pos2(body.left(), lerp(top..=well.bottom() + 30.0, open)), body.max);
        let well = well.with_max_y((lanes.top() - 30.0).max(well.top()));
        let visible = well.height() > 8.0;

        // What the lens looks at.
        let again = finished && !self.greets();
        let at = self.playhead as f32 / COLUMN as f32;
        let page = self.page(at);
        let view = match &self.run {
            Some(r) if working && r.count > 0 => Some((r.start as f32, r.len as f32)),
            _ if finished && visible => Some((page * COLUMN as f32, (TIMES as i64 * COLUMN) as f32)),
            _ => None,
        };
        if !new {
            self.strip(ui, strip);
            if let Some(view) = view {
                self.beam(ui.painter(), strip, visible.then_some(well), view);
            }
        }
        if visible {
            self.lamps(ui, matrix, well, page, again, working);
        }
        if new {
            self.welcome(ui, Rect::from_min_max(pos2(body.left(), well.bottom() + 14.0), body.max));
            return;
        }

        let height = ((lanes.height() - (count - 1) as f32 * 6.0) / count as f32).max(0.0);
        let rows: Vec<Rect> = (0..count).map(|i| Rect::from_min_size(lanes.min + vec2(0.0, i as f32 * (height + 6.0)), vec2(lanes.width(), height))).collect();
        for (i, row) in rows.iter().copied().enumerate() {
            self.lane(ui, i, row, frame);
        }
        self.card(ui, if hidden { lanes } else { matrix });
        if !hidden {
            self.fall(ui.painter(), matrix, &rows);
        }
    }

    /// The lens with its lamps, of which only what lies in `well` shows.
    fn lamps(&mut self, ui: &mut Ui, matrix: Rect, well: Rect, page: f32, again: bool, working: bool) {
        let at = self.playhead as f32 / COLUMN as f32;
        self.surface.well(ui.painter(), well, 6);
        let p = ui.painter().with_clip_rect(well.shrink(1.0));
        let strength = self.motion.to("lens light", if self.covered() { 0.25 } else { 1.0 }, QUICK);
        // The whole picture comes up once the last lamps have fallen.
        let up = self.motion.from("again", 0.0, (again && self.spills.is_empty()) as u8 as f32, Feel(7.0, 1.0));
        if again {
            let audible = lanes::audible(&self.gains());
            let left = self.motion.to(("page", self.shown_id()), page, SMOOTH).max(0.0);
            let playing = self.motion.to("sweep", self.player.playing() as u8 as f32, SMOOTH);
            // Apart, as the song holds the film.
            if let Some(film) = self.lent_film() {
                self.lens.replay(&film, left, at, playing, audible);
                self.return_film(film);
            }
        }
        self.lens.draw(&p, matrix, if again { strength * up } else { strength }, again);
        if again {
            self.seek_in_lens(ui, matrix.intersect(well), page);
        }
        self.steps(&p, Rect::from_min_max(pos2(matrix.left(), matrix.bottom() + 3.0), pos2(matrix.right(), matrix.bottom() + 8.0)), working);
    }

    /// The first column of the film to show when column `at` plays. Pages turn as a whole,
    /// and the last one is full.
    fn page(&self, at: f32) -> f32 {
        let columns = self.shown().map_or(0, |s| s.film.columns());
        let turned = (at / TIMES as f32).floor() * TIMES as f32;
        turned.min(columns.saturating_sub(TIMES) as f32).max(0.0)
    }

    fn seek_in_lens(&mut self, ui: &mut Ui, matrix: Rect, page: f32) {
        let r = ui.interact(matrix, egui::Id::unique("lens"), Sense::click());
        if let (true, Some(at)) = (r.clicked(), r.interact_pointer_pos()) {
            let column = page + (at.x - matrix.left()) / matrix.width() * TIMES as f32;
            self.player.seek((column * COLUMN as f32).max(0.0) as usize);
        }
        r.on_hover_cursor(CursorIcon::PointingHand);
    }

    /// The whole song, in line with its stems. A bracket holds the part being worked on.
    fn strip(&mut self, ui: &mut Ui, rect: Rect) {
        self.surface.well(ui.painter(), rect, 5);
        ui.painter().text(pos2(rect.left() - CONTROLS + 24.0, rect.center().y), Align2::LEFT_CENTER, "Song", body(14.5), LEGEND);
        // As wide as all the controls of a stem.
        let line = Rect::from_center_size(pos2(rect.left() - CONTROLS + 156.0, rect.center().y), vec2(140.0, 24.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(line).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            let volume = slider(ui, &mut self.motion, 138.0, &mut self.settings.volume, 0.8, "Volume", LEGEND);
            if volume.changed() {
                self.player.set_volume(self.settings.volume);
            }
            volume.tip("Volume");
        });
        let inner = strip_wave(rect);
        let Some(song) = self.shown() else { return };
        let frames = song.frames;
        if frames == 0 {
            return;
        }
        let played = self.playhead as f32;
        wave(ui.painter(), inner, &song.peaks, frames, |f| (1.0, if f < played { LAMP } else { QUIET }));
        self.playhead(ui.painter(), inner, frames);
        self.seekable(ui, "strip", inner, frames);
    }

    fn playhead(&self, p: &Painter, inner: Rect, frames: usize) {
        let at = self.playhead;
        if at > 0.0 && frames > 0 {
            let x = lerp(inner.x_range(), (at as f32 / frames as f32).min(1.0));
            p.vline(x, inner.y_range().expand(4.0), Stroke::new(1.5, Color32::WHITE));
        }
    }

    fn seekable(&mut self, ui: &mut Ui, id: impl std::hash::Hash + std::fmt::Debug, inner: Rect, frames: usize) -> egui::Response {
        let r = ui.interact(inner, egui::Id::unique(("seek", id)), Sense::click_and_drag());
        r.widget_info(|| WidgetInfo::labeled(Role::Slider, true, "Place in the song"));
        if (r.clicked() || r.dragged())
            && let Some(at) = r.interact_pointer_pos()
        {
            let t = ((at.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            self.player.seek((t * frames as f32) as usize);
        }
        if let Some(at) = r.hover_pos() {
            ui.painter().vline(at.x, inner.y_range(), Stroke::new(1.0, light(60)));
        }
        r.on_hover_cursor(CursorIcon::PointingHand)
    }

    /// The bracket on the strip, and light from there down to the lens.
    fn beam(&mut self, p: &Painter, strip: Rect, well: Option<Rect>, (start, len): (f32, f32)) {
        let Some(frames) = self.shown().map(|s| s.frames as f32).filter(|f| *f > 0.0) else { return };
        let inner = strip_wave(strip);
        let place = |f: f32| lerp(inner.x_range(), (f / frames).clamp(0.0, 1.0));
        let left = self.motion.to("beam left", place(start), Feel(20.0, 1.0));
        let right = self.motion.to("beam right", place(start + len), Feel(20.0, 1.0)).max(left + 3.0);
        let bracket = Rect::from_x_y_ranges(left..=right, strip.y_range().shrink(3.0));
        p.rect_filled(bracket, 2, LAMP.gamma_multiply(0.14));
        p.rect_stroke(bracket, 2, Stroke::new(1.4, LAMP), StrokeKind::Inside);
        let (a, b) = (LAMP.gamma_multiply(0.30), LAMP.gamma_multiply(0.03));
        let Some(well) = well.filter(|_| !flat()) else { return };
        let mut m = Mesh::default();
        for (at, c) in [(pos2(left, strip.bottom()), a), (pos2(right, strip.bottom()), a), (pos2(well.right() - 4.0, well.top()), b), (pos2(well.left() + 4.0, well.top()), b)] {
            m.colored_vertex(at, c);
        }
        m.add_triangle(0, 1, 2);
        m.add_triangle(0, 2, 3);
        p.add(Shape::mesh(m));
    }

    /// One small lamp per layer of the networks, lit up to where the work is.
    fn steps(&self, p: &Painter, rect: Rect, working: bool) {
        let Some(Progress { step, steps, heard, large, .. }) = self.run.as_ref().filter(|r| working && r.steps > 0).map(|r| r.progress()) else { return };
        // The first one is the encoder, which only listens.
        let count = steps + 1;
        let width = rect.width() / count as f32;
        for i in 0..count {
            let on = if i == 0 { heard } else { i <= step };
            let color = match large {
                true if i > 0 => STEMS[(i - 1) * 3 / steps],
                _ => LEGEND,
            };
            let gap = (width * 0.2).min(3.0);
            let r = Rect::from_x_y_ranges(rect.left() + i as f32 * width + gap..=rect.left() + (i + 1) as f32 * width - gap, rect.y_range().shrink(1.0));
            p.rect_filled(r, 1, if on { color.gamma_multiply(0.9) } else { light(16) });
        }
    }

    /// Whether something is written over the matrix.
    fn covered(&self) -> bool {
        self.asks_for_model() || self.shown().is_some_and(|s| matches!(s.state, State::Failed(_)))
    }

    /// Whatever stands between the song and its stems: a missing model, or trouble.
    fn card(&mut self, ui: &mut Ui, over: Rect) {
        if !self.covered() {
            return;
        }
        let rect = Rect::from_center_size(over.center(), vec2(430.0, 134.0));
        let p = &ui.painter().clone();
        if !flat() {
            p.add(egui::Shadow { offset: [0, 6], blur: 22, spread: 0, color: dark(150) }.as_shape(rect, CornerRadius::same(7)));
        }
        p.rect_filled(rect, 7, ui.visuals().window_fill);
        p.rect_stroke(rect, 7, ui.visuals().window_stroke, StrokeKind::Inside);
        let title = |text: &str| p.text(rect.center_top() + vec2(0.0, 28.0), Align2::CENTER_CENTER, text, body(17.0), LEGEND);
        let words = |text: String| {
            let mut job = egui::text::LayoutJob::simple(text, body(13.0), QUIET, rect.width() - 40.0);
            job.halign = egui::Align::Center;
            job.wrap.max_rows = 2;
            let words = p.layout_job(job);
            p.galley(rect.center_top() + vec2(0.0, 44.0), words, QUIET);
        };
        let buttons = Rect::from_center_size(pos2(rect.center().x, rect.bottom() - 28.0), vec2(200.0, 32.0));
        if self.download.is_some() {
            title("Fetching the network");
            self.progress(ui, Rect::from_min_size(rect.left_top() + vec2(24.0, 46.0), vec2(rect.width() - 48.0, 38.0)));
            if self.button_at(ui, buttons, "Cancel", false) {
                self.download = None;
            }
        } else if let Some(State::Failed(e)) = self.shown().map(|s| s.state.clone()) {
            title(if e.is_empty() { "Stopped" } else { "That did not work" });
            words(if e.is_empty() { "Nothing was saved.".into() } else { e });
            if self.button_at(ui, buttons, "Try again", true) {
                self.retry();
            }
        } else {
            let model = self.settings.model();
            let other = if model == Model::Large { Model::Small } else { Model::Large };
            title(&format!("{} is not on this computer yet", model.title()));
            words(self.unfetched.clone().unwrap_or_else(|| format!("{}, downloaded once.", crate::setup::gigabytes(models::bytes(&self.missing)))));
            let ready = self.lacks[Model::ALL.iter().position(|m| *m == other).unwrap_or(0)].is_empty();
            let left = Rect::from_min_size(buttons.min - vec2(60.0, 0.0), vec2(155.0, 32.0));
            if self.button_at(ui, if ready { left } else { buttons }, "Download", true) {
                self.fetch_model(ui.ctx());
            }
            if ready && self.button_at(ui, left.translate(vec2(165.0, 0.0)), &format!("Use {} instead", other.title()), false) {
                self.choose_model(other);
            }
        }
    }

    pub fn button_at(&mut self, ui: &mut Ui, rect: Rect, text: &str, lit: bool) -> bool {
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| lamp_button(ui, &mut self.motion, rect.size(), text, lit, LAMP).clicked()).inner
    }

    fn lane(&mut self, ui: &mut Ui, i: usize, row: Rect, frame: &eframe::Frame) {
        let Some(spec) = self.shown().and_then(|s| s.lanes.get(i)).copied() else { return };
        let (color, name) = (spec.color, spec.label);
        let controls = Rect::from_min_max(row.min, pos2(row.left() + CONTROLS, row.bottom()));
        let well = Rect::from_min_max(pos2(controls.right(), row.top()), row.max);
        self.surface.well(ui.painter(), well, 5);

        // The name, with a lamp that follows the sound.
        let level = self.motion.to(("level", i), self.levels[i], Feel(30.0, 1.0)).clamp(0.0, 1.0);
        let lamp = pos2(controls.left() + 10.0, controls.center().y);
        let audible = self.gains().get(i).is_some_and(|g| *g > 0.0);
        if level > 0.02 && !flat() {
            ui.painter().add(egui::Shadow { offset: [0, 0], blur: 12, spread: 1, color: color.gamma_multiply(0.7 * level) }.as_shape(Rect::from_center_size(lamp, vec2(9.0, 9.0)), CornerRadius::same(5)));
        }
        if !flat() {
            ui.painter().circle_filled(lamp, 5.5, dark(110));
        }
        ui.painter().circle_filled(lamp, 4.5, if audible { mix(shade(color, -0.35), shade(color, 0.25), level) } else { shade(color, -0.75) });
        ui.painter().text(pos2(lamp.x + 14.0, lamp.y), Align2::LEFT_CENTER, name, body(14.5), if audible { LEGEND } else { FAINT });

        let line = Rect::from_center_size(pos2(controls.left() + 156.0, controls.center().y), vec2(140.0, 24.0));
        let (mut changed, mut solo) = (false, None);
        ui.scope_builder(egui::UiBuilder::new().max_rect(line).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let m = &mut self.motion;
            let mut strip = self.mixer[i];
            let r = lamp_button(ui, m, vec2(24.0, 22.0), "M", strip.mute, RED);
            r.widget_info(|| WidgetInfo::selected(Role::Button, true, strip.mute, format!("Mute {name}")));
            if r.tip(format!("Mute {}", name.to_lowercase())).clicked() {
                strip.mute = !strip.mute;
            }
            let r = lamp_button(ui, m, vec2(24.0, 22.0), "S", strip.solo, LAMP);
            r.widget_info(|| WidgetInfo::selected(Role::Button, true, strip.solo, format!("Solo {name}")));
            let held = if cfg!(target_os = "macos") { "Cmd" } else { "Ctrl" };
            if r.tip(format!("Solo {} ({})\n{held}-click for nothing but {0}", name.to_lowercase(), i + 1)).clicked() {
                solo = Some(ui.input(|i| i.modifiers.command));
            }
            slider(ui, m, 80.0, &mut strip.level, 1.0, &format!("Level of {name}"), color).tip("For listening and for the saved mix. The stem files stay as they are. Double-click for full.");
            changed = strip != self.mixer[i];
            self.mixer[i] = strip;
        });
        if changed {
            self.apply_mixer();
        }
        if let Some(only) = solo {
            self.solo(i, only);
        }

        let piano = self.piano_split_state();
        let split_button = (i == 3 && piano.is_some()).then(|| Rect::from_center_size(pos2(well.right() - 92.0, well.center().y), vec2(124.0, 24.0)));
        let inner = match split_button {
            Some(button) => Rect::from_min_max(lane_wave(well).min, pos2(button.left() - 8.0, lane_wave(well).bottom())),
            None => lane_wave(well),
        };
        let Some(song) = self.shown() else { return };
        let (frames, done) = (song.frames, matches!(song.state, State::Done(_)));
        let gain = self.gains().get(i).copied().unwrap_or(0.0);
        let settled = song.settled as f32;
        let ages: Vec<(&Growth, f32)> = song.growing.iter().map(|g| (g, g.born.elapsed().as_secs_f32())).collect();
        let (still, hidden) = (self.motion.reduced, self.settings.hide_lamps);
        // Height of the lane at a frame, and how much of it is split for good, 0..=1. Parts
        // overlap, and the latest lamps count.
        let known = |f: f32| {
            let (grown, landed) = if still { (1.0, 1.0) } else { ages.iter().rev().find_map(|(g, age)| g.at(f, *age)).unwrap_or((1.0, 1.0)) };
            // A draft is where lamps landed: the network will hear this again.
            if f < settled { (grown, landed) } else { (if hidden { 0.0 } else { grown }, 0.0) }
        };
        let p = ui.painter();
        // Peaks of stems are lower than those of songs, and lanes are all about seeing them.
        wave(p, inner, &song.stems[i], frames, |f| {
            let (grown, split) = known(f);
            // The colour of the song above, until there is a stem to hear.
            let c = if gain == 0.0 { mix(shade(QUIET, -0.72), shade(color, -0.72), split) } else { mix(QUIET, shade(color, -0.12), split) };
            (grown * (0.35 + 0.65 * gain.sqrt()), c)
        });
        self.playhead(p, inner, frames);
        let split = |at: Pos2| known((at.x - inner.left()) / inner.width() * frames as f32).1 > 0.5;
        let waits = frames > 0 && ui.input(|i| i.pointer.hover_pos()).is_some_and(|at| !split(at));
        let r = self.seekable(ui, i, inner, frames);
        if waits {
            r.on_hover_text_at_pointer("Not split yet, plays the original song");
        }

        if done {
            let grip = Rect::from_center_size(pos2(well.right() - 15.0, well.center().y), vec2(18.0, 26.0));
            let r = ui.interact(grip, egui::Id::unique(("grip", i)), Sense::drag());
            r.widget_info(|| WidgetInfo::labeled(Role::Button, true, format!("Drag {name} to another program")));
            let p = ui.painter();
            p.rect_filled(grip, 4, shade(cap_face(), if r.hovered() { 0.12 } else { -0.1 }));
            icons::grip(p, grip.center(), LEGEND);
            if r.drag_started() {
                self.drag_out(&[i], frame);
            }
            r.on_hover_cursor(CursorIcon::Grab).tip(format!("Drag {} into another program", name.to_lowercase()));
        }

        if let Some(rect) = split_button {
            let splitting = piano == Some(true);
            let label = if splitting { "Splitting piano..." } else { "Split Piano" };
            let help = if splitting { "The piano is being split out of Other" } else { "Split the piano out of Other into Piano and Rest" };
            let clicked = ui
                .add_enabled_ui(!splitting, |ui| {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| lamp_button(ui, &mut self.motion, rect.size(), label, false, LAMP).tip(help).clicked()).inner
                })
                .inner;
            if clicked {
                let ctx = ui.ctx().clone();
                if let Some(id) = self.shown_id() {
                    self.split_piano(&ctx, id);
                }
            }
        }
    }

    /// Lamps leave the matrix, squeeze together and land where they belong in the song.
    /// Those of a stem nobody hears just go out.
    fn fall(&self, p: &Painter, matrix: Rect, rows: &[Rect]) {
        let Some(song) = self.shown().filter(|s| s.frames > 0) else { return };
        let frames = song.frames as f32;
        let cell = vec2(matrix.width() / TIMES as f32, matrix.height() / PITCHES as f32);
        let gains = self.gains();
        let mut mesh = Mesh::default();
        for spill in &self.spills {
            let age = spill.born.elapsed().as_secs_f32();
            for s in &spill.sparks {
                let frame = spill.start + s.time * spill.column;
                let jitter = (s.time * 12.9 + s.pitch * 78.2).sin() * 0.5 + 0.5;
                // Low ones let go first, as if the bottom had opened.
                let wait = SPREAD * (0.5 * jitter + 0.5 * s.pitch / PITCHES as f32);
                let t = ((age - wait) / FALL).max(0.0);
                if t >= 1.0 {
                    continue;
                }
                // The model's Other is heard through both Piano and Rest, so its lamps go to both.
                let Some(lane) = lanes::landing(s.stem, s.time, s.pitch, &song.lanes) else { continue };
                let color = song.lanes[lane].color;
                let from: Pos2 = pos2((matrix.left() + (s.time + spill.away + 0.5) * cell.x).min(matrix.right()), matrix.bottom() - (s.pitch + 0.5) * cell.y);
                if !gains.get(lane).is_some_and(|g| *g > 0.0) {
                    let color = color.gamma_multiply(0.6 * s.glow * (1.0 - 2.5 * t).max(0.0));
                    mesh.add_colored_rect(Rect::from_center_size(from, vec2(1.0, 1.0) * cell.min_elem() * 0.85), color);
                    continue;
                }
                let Some(row) = rows.get(lane).copied() else { continue };
                let inner = lane_wave(Rect::from_min_max(pos2(row.left() + CONTROLS, row.top()), row.max));
                let to = pos2(lerp(inner.x_range(), (frame / frames).clamp(0.0, 1.0)), row.center().y + (s.pitch / PITCHES as f32 - 0.5) * -0.5 * row.height());
                // First sideways into the funnel, then ever faster down.
                let ease = t * t * (3.0 - 2.0 * t);
                let at = pos2(lerp(from.x..=to.x, ease), lerp(from.y..=to.y, t * t));
                let size = lerp(cell.min_elem() * 0.85..=1.8, ease) * 0.5;
                let color = color.gamma_multiply((0.35 + 0.65 * s.glow) * (1.0 - (t - 0.85).max(0.0) * 5.0));
                mesh.add_colored_rect(Rect::from_center_size(at, vec2(2.0, 2.0 + 2.5 * t) * size), color);
            }
        }
        p.add(Shape::mesh(mesh));
    }
}

/// Where the waveform goes in a lane. The end belongs to the handle.
fn lane_wave(well: Rect) -> Rect {
    Rect::from_min_max(well.min + vec2(8.0, 5.0), well.max - vec2(30.0, 5.0))
}

/// The same for the song above, so that every moment lies over itself in the stems.
fn strip_wave(well: Rect) -> Rect {
    Rect::from_x_y_ranges(lane_wave(well).x_range(), well.y_range().shrink(6.0))
}

/// Minutes and seconds.
pub fn clock(frames: usize) -> String {
    let s = frames / Bank::RATE as usize;
    format!("{}:{:02}", s / 60, s % 60)
}
