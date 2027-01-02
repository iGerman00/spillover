use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, CursorIcon, Key, Modifiers, Rect, Sense, Stroke, StrokeKind, Ui, WidgetInfo, Role, pos2, vec2};
use spillover_engine::model::Weights;
use spillover_engine::{Machine, Model, Quality, is_supported};
use spillover_models::{self as models, Download};

use crate::bank::{Bank, PEAK};
use crate::burn::Burn;
use crate::desktop::{Desktop, News};
use crate::genie::Genie;
use crate::glyphs::Glyphs;
use crate::job::{Note, Order, Wake, Worker};
use crate::lanes::{self, LaneSpec, MAX_STEMS};
use crate::lens::{Film, Lens, TIMES};
use crate::litter::Litter;
use crate::motion::{Feel, Motion, QUICK};
use crate::export::{self, Format, Mix, MixStem};
use crate::piano;
use crate::player::{Player, gain};
use crate::settings::{self, Place, Settings};
use crate::stage::{Growth, Spill, clock};
use crate::tank::{self, Stir, Tank};
use crate::theme::*;
use crate::update::{self, Updates};
use crate::widgets::{Dial, Tip, icon_button, icons, lamp_button, meter, switch};

/// Frames of the song per column of the lens.
pub const COLUMN: i64 = 4 * spillover_engine::model::HOP as i64;
/// Most lamps that fall at a time.
const SPARKS: usize = 3000;
/// Bytes of sound kept for songs that are not on show, so that going back to them is instant.
const KEPT: usize = 1 << 30;

#[derive(Clone, PartialEq)]
pub enum State {
    Waiting,
    Working,
    /// Its stems are in this folder.
    Done(PathBuf),
    /// With what went wrong, or nothing if it was stopped on purpose.
    Failed(String),
}

/// Stems from before a song was split again, with what they were made by.
type Earlier = (PathBuf, Option<(Model, Quality)>, Film);

pub struct Song {
    id: usize,
    path: PathBuf,
    pub name: String,
    pub state: State,
    /// What it was split with.
    made: Option<(Model, Quality)>,
    /// The stems from before it was split again, to go back to.
    earlier: Option<Earlier>,
    /// What the lens showed while it was split.
    pub film: Film,
    /// When it was last on show.
    seen: Instant,
    pub frames: usize,
    pub peaks: Vec<f32>,
    /// Loudest samples of each stem in its own lane, in the order of `lanes`.
    pub stems: Vec<Vec<f32>>,
    /// The stems the song has, in the order they are shown.
    pub lanes: Vec<LaneSpec>,
    /// Frames whose stems are final, and those there is at least a draft of.
    pub settled: usize,
    drafted: usize,
    pub growing: Vec<Growth>,
    bank: Option<Arc<Bank>>,
    reopening: bool,
}

impl Song {
    fn forget(&mut self) {
        self.peaks.clear();
        self.film = Film::default();
        self.stems = vec![Vec::new(); self.lanes.len()];
        self.growing.clear();
        (self.settled, self.drafted) = (0, 0);
        self.frames = 0;
        self.bank = None;
    }
}

/// The song being split.
pub struct Run {
    id: usize,
    loading: bool,
    stopping: bool,
    device: String,
    large: bool,
    index: usize,
    pub count: usize,
    pub start: i64,
    pub len: usize,
    step: usize,
    pub steps: usize,
    heard: bool,
    began: Option<Instant>,
    /// Columns by which the chunk starts before the song.
    early: usize,
}

#[derive(Clone, Copy)]
pub struct Progress {
    pub step: usize,
    pub steps: usize,
    pub heard: bool,
    pub large: bool,
}

impl Run {
    pub fn progress(&self) -> Progress {
        Progress { step: self.step, steps: self.steps, heard: self.heard, large: self.large }
    }

    /// Seconds to go, once there is something to go by.
    fn left(&self) -> Option<f32> {
        let done = self.index as f32 + self.step as f32 / self.steps.max(1) as f32;
        let spent = self.began?.elapsed().as_secs_f32();
        (done > 0.9).then(|| spent / done * (self.count as f32 - done))
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Strip {
    pub level: f32,
    pub mute: bool,
    pub solo: bool,
}

enum Choice {
    Songs(Vec<PathBuf>),
    Output(PathBuf),
    Models(PathBuf),
    Mix(Mix, PathBuf),
    Nothing,
}

pub struct App {
    pub settings: Settings,
    saved: Settings,
    last_save: Instant,
    pub surface: Surface,
    pub motion: Motion,
    pub player: Player,
    pub lens: Lens,
    updates: Updates,
    tank: Tank,
    /// What the tank holds of each stem, and of which moment that is.
    mixture: ((usize, usize, usize), [f32; MAX_STEMS]),
    /// Where the window was.
    window_at: Option<egui::Pos2>,
    worker: Worker,
    desktop: Desktop,
    /// Piano splits on their way, and where each song's word of them will come from.
    piano: Vec<(usize, Receiver<(usize, piano::Outcome)>)>,
    songs: Vec<Song>,
    shown: Option<usize>,
    next_id: usize,
    pub run: Option<Run>,
    pub spills: Vec<Spill>,
    pub mixer: Vec<Strip>,
    pub levels: [f32; MAX_STEMS],
    /// Weights the chosen model still lacks, and those each one does.
    pub missing: Vec<Weights>,
    pub lacks: [Vec<Weights>; 2],
    /// Where they are, and how many bytes they take up.
    kept: (PathBuf, u64),
    /// Whether the window had the focus. Networks may be deleted while it does not.
    focused: bool,
    /// With when it began, and how much was there already.
    pub download: Option<(Download, Instant, u64)>,
    /// Why the last download failed.
    pub unfetched: Option<String>,
    /// How fast this computer is, on which device.
    pub machine: Option<(Place, Machine)>,
    pub measuring: Option<Receiver<(Place, Machine)>>,
    /// The GPUs here, once the settings were opened, and whoever is looking for them.
    gpus: Option<Vec<String>>,
    counting: Option<Receiver<Vec<String>>>,
    /// Networks on their way to another folder, and whether they arrived.
    moving: Option<Receiver<Result<PathBuf, String>>>,
    burn: Burn,
    genie: Genie,
    glyphs: Glyphs,
    litter: Litter,
    /// Play as soon as the song is open.
    eager: bool,
    /// Where the song plays. The player only says so every now and then.
    pub playhead: f64,
    choice: Option<Receiver<Choice>>,
    /// A mix being saved, and what came of it in words.
    saving: Option<Receiver<String>>,
    message: Option<(String, Instant)>,
    /// What the idle matrix says.
    sign: Option<&'static str>,
    hovering: bool,
    dragging: bool,
    let_go: bool,
    silent_since: Option<Instant>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, settings: Settings, songs: Vec<PathBuf>) -> Self {
        let surface = Surface::install(&cc.egui_ctx, settings.boring);
        let ctx = cc.egui_ctx.clone();
        let wake: Wake = Arc::new(move || ctx.request_repaint());
        models::keep_in(settings.models.clone());
        let mut app = Self {
            lens: Lens::new(&cc.egui_ctx),
            updates: Updates::default(),
            tank: Tank::default(),
            mixture: Default::default(),
            window_at: None,
            worker: Worker::new(wake.clone()),
            desktop: Desktop::new(cc, wake),
            piano: Vec::new(),
            motion: Motion::new(settings.reduce_motion),
            player: Player::new(settings.volume),
            missing: Vec::new(),
            lacks: Default::default(),
            kept: Default::default(),
            focused: false,
            saved: settings.clone(),
            settings,
            last_save: Instant::now(),
            surface,
            songs: Vec::new(),
            shown: None,
            next_id: 0,
            run: None,
            spills: Vec::new(),
            mixer: vec![Strip { level: 1.0, mute: false, solo: false }; lanes::standard().len()],
            levels: [0.0; MAX_STEMS],
            download: None,
            unfetched: None,
            machine: None,
            measuring: None,
            gpus: None,
            counting: None,
            moving: None,
            burn: Burn::default(),
            genie: Genie::default(),
            glyphs: Glyphs::default(),
            litter: Litter::default(),
            eager: false,
            playhead: 0.0,
            choice: None,
            saving: None,
            message: None,
            sign: None,
            hovering: false,
            dragging: false,
            let_go: false,
            silent_since: None,
        };
        app.look_for_models();
        app.add(songs);
        app
    }

    pub fn shown(&self) -> Option<&Song> {
        self.shown.and_then(|id| self.songs.iter().find(|s| s.id == id))
    }

    fn song(&mut self, id: usize) -> Option<&mut Song> {
        self.songs.iter_mut().find(|s| s.id == id)
    }

    pub fn shown_id(&self) -> Option<usize> {
        self.shown
    }

    /// Whether the lens has something to say.
    pub fn greets(&self) -> bool {
        self.sign.is_some()
    }

    /// The film of the song on show, to be given back.
    pub fn lent_film(&mut self) -> Option<Film> {
        let id = self.shown?;
        self.song(id).map(|s| std::mem::take(&mut s.film))
    }

    pub fn return_film(&mut self, film: Film) {
        if let Some(s) = self.shown.and_then(|id| self.song(id)) {
            s.film = film;
        }
    }

    pub fn shown_is_working(&self) -> bool {
        self.run.as_ref().is_some_and(|r| Some(r.id) == self.shown)
    }

    /// Whether songs wait for nothing but the model.
    pub fn asks_for_model(&self) -> bool {
        !self.missing.is_empty() && self.run.is_none() && self.shown().is_none_or(|s| s.state == State::Waiting)
    }

    /// Whether there is no model at all yet.
    pub fn is_new(&self) -> bool {
        self.asks_for_model() && self.lacks.iter().all(|l| !l.is_empty())
    }

    pub fn look_for_models(&mut self) {
        self.lacks = Model::ALL.map(models::missing);
        self.missing = models::missing(self.settings.model());
        self.kept = models::kept();
    }

    fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), Instant::now()));
    }

    // ---- songs

    /// Takes songs, and the songs directly inside folders.
    fn add(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        let mut found = Vec::new();
        let mut refused = None;
        for p in paths {
            if p.is_dir() {
                let mut inside: Vec<PathBuf> = std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file() && is_supported(p)).collect();
                inside.sort();
                if inside.is_empty() {
                    refused = Some(p);
                }
                found.extend(inside);
            } else if is_supported(&p) {
                found.push(p);
            } else {
                refused = Some(p);
            }
        }
        if let Some(p) = refused {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            self.say(if p.is_dir() { format!("No songs in {name}") } else { format!("{name} is not a sound Spillover can read") });
        }
        let mut first = None;
        for path in found {
            let id = match self.songs.iter().find(|s| s.path == path) {
                Some(s) => s.id,
                None => {
                    let id = self.next_id;
                    self.next_id += 1;
                    let lanes = lanes::standard();
                    let stems = vec![Vec::new(); lanes.len()];
                    self.songs.push(Song {
                        id,
                        name: path.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
                        path,
                        state: State::Waiting,
                        made: None,
                        earlier: None,
                        film: Film::default(),
                        seen: Instant::now(),
                        frames: 0,
                        peaks: Vec::new(),
                        stems,
                        lanes,
                        settled: 0,
                        drafted: 0,
                        growing: Vec::new(),
                        bank: None,
                        reopening: false,
                    });
                    id
                }
            };
            first = first.or(Some(id));
        }
        // A song at work stays in view; more songs just queue up.
        if let Some(id) = first
            && !self.shown_is_working()
        {
            self.show(id);
        }
    }

    fn show(&mut self, id: usize) {
        if self.shown == Some(id) {
            return;
        }
        self.shown = Some(id);
        self.eager = false;
        self.spills.clear();
        self.trim();
        let (count, bank, reopen) = {
            let Some(song) = self.songs.iter_mut().find(|s| s.id == id) else { return };
            song.seen = Instant::now();
            let mut reopen = None;
            if let State::Done(folder) = &song.state
                && song.bank.is_none()
                && !song.reopening
            {
                song.reopening = true;
                reopen = Some((song.path.clone(), folder.clone()));
            }
            (song.lanes.len(), song.bank.clone(), reopen)
        };
        if let Some((path, folder)) = reopen {
            self.worker.reopen(id, path, folder);
        }
        self.fit_mixer(count);
        self.player.load(bank);
    }

    /// Sound takes a lot of memory: what was not looked at for longest lets go of it.
    fn trim(&mut self) {
        let working = self.run.as_ref().map(|r| r.id);
        let mut idle: Vec<&mut Song> = self.songs.iter_mut().filter(|s| Some(s.id) != self.shown && Some(s.id) != working && s.bank.is_some()).collect();
        idle.sort_by_key(|s| std::cmp::Reverse(s.seen));
        let mut sum = 0;
        for s in idle {
            sum += s.bank.as_ref().map_or(0, |b| b.size());
            if sum > KEPT {
                s.bank = None;
            }
        }
    }

    /// Takes a song off the list, whatever it is up to. Its files stay.
    fn remove(&mut self, ctx: &egui::Context, id: usize) {
        if self.run.as_ref().is_some_and(|r| r.id == id) {
            self.stop();
        }
        self.litter.toss(ctx, &self.motion, id);
        let Some(i) = self.songs.iter().position(|s| s.id == id) else { return };
        self.songs.remove(i);
        if self.shown == Some(id) {
            self.shown = None;
            self.spills.clear();
            self.player.load(None);
            if let Some(next) = self.songs.get(i.min(self.songs.len().saturating_sub(1))).map(|s| s.id) {
                self.show(next);
            }
        }
    }

    /// Back to an empty window.
    fn clear(&mut self, ctx: &egui::Context) {
        let all: Vec<usize> = self.songs.iter().map(|s| s.id).collect();
        // Nothing gets opened just to be closed again.
        self.shown = None;
        self.spills.clear();
        self.player.load(None);
        for id in all {
            self.remove(ctx, id);
        }
    }

    /// Plays or pauses, or does so once the song is open.
    fn play(&mut self) {
        match self.shown() {
            Some(s) if s.reopening => self.eager = !self.eager,
            _ => self.player.toggle(),
        }
    }

    pub fn retry(&mut self) {
        let Some(id) = self.shown else { return };
        self.player.load(None);
        if let Some(s) = self.song(id) {
            let film = std::mem::take(&mut s.film);
            s.lanes = lanes::standard();
            s.forget();
            if let State::Done(folder) = std::mem::replace(&mut s.state, State::Waiting) {
                s.earlier = Some((folder, s.made, film));
            }
        }
        self.look_for_models();
    }

    fn stop(&mut self) {
        self.worker.stop();
        if let Some(r) = &mut self.run {
            r.stopping = true;
        }
    }

    /// Gives the worker the next song, if it is free and has a model.
    fn feed(&mut self) {
        if self.run.is_some() || !self.missing.is_empty() || self.moving.is_some() {
            return;
        }
        let Some(i) = self.songs.iter().position(|s| s.state == State::Waiting) else { return };
        // Follow the work, unless someone is busy with another song.
        let watching = self.shown().is_some_and(|s| s.id != self.songs[i].id && matches!(s.state, State::Done(_))) && (self.player.playing() || self.player.position() > 0);
        let (model, quality) = (self.settings.model(), self.settings.quality());
        let song = &mut self.songs[i];
        song.forget();
        song.state = State::Working;
        song.made = Some((model, quality));
        let id = song.id;
        self.worker.split(Order { id, song: song.path.clone(), model, quality, place: self.settings.place(), lamps: !self.settings.hide_lamps, turns: self.settings.turns, output: self.settings.output.clone() });
        self.run = Some(Run {
            id,
            loading: false,
            stopping: false,
            device: String::new(),
            large: model == Model::Large,
            index: 0,
            count: 0,
            start: 0,
            len: 0,
            step: 0,
            steps: 0,
            heard: false,
            began: None,
            early: 0,
        });
        self.lens.clear();
        if !watching {
            self.show(id);
        }
    }

    fn hear(&mut self, id: usize, note: Note) {
        let shown = self.shown == Some(id);
        match note {
            Note::Loading => {
                if let Some(r) = &mut self.run {
                    r.loading = true;
                }
            }
            Note::Opened { bank, peaks, device } => {
                if let Some(r) = &mut self.run {
                    r.loading = false;
                    r.device = device;
                }
                let count = bank.stems();
                if let Some(s) = self.song(id) {
                    s.frames = bank.frames();
                    s.peaks = peaks;
                    s.bank = Some(bank.clone());
                    s.lanes = lanes::standard();
                    s.stems = vec![Vec::new(); s.lanes.len()];
                    (s.settled, s.drafted) = (0, 0);
                }
                if shown {
                    self.fit_mixer(count);
                    self.player.load(Some(bank));
                }
            }
            Note::Chunk { index, count, start, len, mix } => {
                let Some(r) = &mut self.run else { return };
                // The first chunks may start before the song. The matrix does not: it waits at
                // the beginning until they have caught up.
                let early = (-start).max(0);
                let (start, len) = (start + early, if early > 0 { TIMES * COLUMN as usize } else { len });
                r.early = (early / COLUMN) as usize;
                let moved = if index == 0 { TIMES as i64 } else { (start - r.start) / COLUMN };
                (r.index, r.count, r.start, r.len) = (index, count, start, len);
                (r.step, r.heard) = (0, false);
                r.began.get_or_insert_with(Instant::now);
                self.lens.advance(moved.max(0) as usize);
                self.lens.hear(&mix);
            }
            Note::Heard => {
                if let Some(r) = &mut self.run {
                    r.heard = true;
                }
            }
            Note::Look { looks, step, steps } => {
                let Some(r) = &mut self.run else { return };
                (r.step, r.steps) = (step, steps);
                self.lens.think(&looks, step as f32 / steps as f32, r.early);
            }
            Note::Settled { start, frames, peaks, ahead, draft } => {
                let still = self.motion.reduced || self.settings.hide_lamps;
                if let Some(s) = self.song(id) {
                    for (all, (new, draft)) in s.stems.iter_mut().zip(peaks.into_iter().zip(draft)) {
                        all.truncate(start / PEAK);
                        all.extend(new);
                        all.extend(draft);
                    }
                    if shown && !still {
                        s.growing.push(Growth::new(start, frames + ahead, s.drafted));
                    }
                    s.settled = start + frames;
                    s.drafted = s.settled + ahead;
                }
                let Some(r) = &self.run else { return };
                let place = |f: i64| ((f - r.start) / COLUMN).clamp(0, TIMES as i64) as usize;
                let columns = place(start as i64)..place((start + frames + ahead) as i64);
                let mut gone = Film::default();
                let film = self.songs.iter_mut().find(|s| s.id == id).map_or(&mut gone, |s| &mut s.film);
                let sparks = self.lens.spill(columns, if shown && !still { SPARKS } else { 1 }, film, start / COLUMN as usize);
                if shown && !still {
                    self.spills.push(Spill::new(sparks, r.start, self.lens.away()));
                }
            }
            Note::Saved { folder } => {
                let spent = self.run.take().and_then(|r| r.began).map(|b| b.elapsed().as_secs_f32());
                if let Some(s) = self.songs.iter_mut().find(|s| s.id == id) {
                    s.state = State::Done(folder);
                    s.earlier = None;
                    let length = s.frames as f32 / Bank::RATE as f32;
                    // Short ones say little about long ones.
                    if let (Some(spent), Some((model, quality)), true) = (spent, s.made, length > 45.0) {
                        self.settings.speeds.insert(self.settings.kind(model, quality), spent / length);
                    }
                }
                self.trim();
            }
            Note::Reopened { bank, peaks, stems, lanes } => {
                let count = lanes.len();
                if let Some(s) = self.song(id) {
                    s.reopening = false;
                    s.lanes = lanes;
                    (s.frames, s.settled, s.drafted) = (bank.frames(), bank.frames(), bank.frames());
                    (s.peaks, s.stems) = (peaks, stems);
                    s.growing.clear();
                    if shown {
                        s.bank = Some(bank.clone());
                    }
                }
                if shown {
                    self.fit_mixer(count);
                    self.player.load(Some(bank));
                    if std::mem::take(&mut self.eager) {
                        self.player.toggle();
                    }
                }
            }
            Note::Failed(e) => self.end(id, State::Failed(e)),
            Note::Stopped => self.end(id, State::Failed(String::new())),
        }
    }

    fn end(&mut self, id: usize, state: State) {
        if self.run.as_ref().is_some_and(|r| r.id == id) {
            self.run = None;
        }
        self.spills.clear();
        self.lens.clear();
        if self.shown == Some(id) {
            self.player.load(None);
        }
        let Some(s) = self.song(id) else { return };
        s.reopening = false;
        s.forget();
        s.state = state;
        if let Some((folder, made, film)) = s.earlier.take() {
            let trouble = match std::mem::replace(&mut s.state, State::Done(folder)) {
                State::Failed(e) if !e.is_empty() => Some(e),
                _ => None,
            };
            (s.made, s.film) = (made, film);
            if let Some(e) = trouble {
                self.say(e);
            }
            if self.shown == Some(id) {
                self.shown = None;
                self.show(id);
            }
        }
    }

    pub fn fetch_model(&mut self, ctx: &egui::Context) {
        let ctx = ctx.clone();
        let d = Download::start(self.settings.model(), move || ctx.request_repaint());
        let first = d.kept;
        self.download = Some((d, Instant::now(), first));
        self.unfetched = None;
    }

    pub fn choose_model(&mut self, model: Model) {
        self.settings.large = model == Model::Large;
        self.look_for_models();
    }

    // ---- the mixer

    /// How loud each stem is, after mute and solo. One for each lane.
    pub fn gains(&self) -> Vec<f32> {
        let solo = self.mixer.iter().any(|s| s.solo);
        self.mixer.iter().map(|s| if s.mute || (solo && !s.solo) { 0.0 } else { gain(s.level) }).collect()
    }

    /// Makes room for `count` lanes, keeping the settings of those that were there. Where a
    /// four-stem song meets a split one, Other has become Piano, so those lanes begin afresh.
    fn fit_mixer(&mut self, count: usize) {
        let count = count.clamp(1, MAX_STEMS);
        let was = self.mixer.len();
        let fresh = Strip { level: 1.0, mute: false, solo: false };
        self.mixer.resize(count, fresh);
        if (was <= 4) != (count <= 4) {
            if count > 3 {
                self.mixer[3] = fresh;
            }
            if count > 4 {
                self.mixer[4] = fresh;
            }
        }
        self.mixture = ((usize::MAX, usize::MAX, usize::MAX), [0.0; MAX_STEMS]);
        self.spills.clear();
        self.apply_mixer();
    }

    /// Soloes a stem. `only` it, if asked, or none if it is that already.
    pub fn solo(&mut self, i: usize, only: bool) {
        if i >= self.mixer.len() {
            return;
        }
        let on = !self.mixer[i].solo || only && self.mixer.iter().filter(|s| s.solo).count() > 1;
        if only {
            self.mixer.iter_mut().for_each(|s| s.solo = false);
        }
        self.mixer[i].solo = on;
        if on {
            self.mixer[i].mute = false;
        }
        self.apply_mixer();
    }

    pub fn apply_mixer(&self) {
        let gains = self.gains();
        self.player.set_gains(&gains);
    }

    // ---- other programs

    pub fn drag_out(&mut self, stems: &[usize], frame: &eframe::Frame) {
        let Some((State::Done(folder), lanes)) = self.shown().map(|s| (&s.state, &s.lanes)) else { return };
        let paths: Vec<PathBuf> = stems.iter().filter_map(|i| lanes.get(*i)).map(|lane| lane.path(folder)).filter(|p| p.exists()).collect();
        if paths.is_empty() {
            self.say("The files are no longer there");
            return;
        }
        match self.desktop.drag(frame, &paths) {
            Ok(()) => {
                self.dragging = true;
                self.let_go = true;
            }
            Err(e) => self.say(format!("Could not start dragging: {e}")),
        }
    }

    /// Shows a dialog without holding up the window.
    fn ask(&mut self, ctx: &egui::Context, dialog: impl FnOnce() -> Choice + Send + 'static) {
        if self.choice.is_some() {
            return;
        }
        let (tell, hear) = channel();
        self.choice = Some(hear);
        let ctx = ctx.clone();
        let show = move || {
            let _ = tell.send(dialog());
            ctx.request_repaint();
        };
        // macOS only allows dialogs on the main thread.
        if cfg!(target_os = "macos") {
            show();
        } else {
            std::thread::spawn(show);
        }
    }

    fn choose_songs(&mut self, ctx: &egui::Context) {
        self.ask(ctx, || {
            let dialog = rfd::FileDialog::new().set_title("Choose songs to split").add_filter("Sounds", spillover_engine::decode::EXTENSIONS);
            dialog.pick_files().map_or(Choice::Nothing, Choice::Songs)
        });
    }

    fn choose_mix(&mut self, ctx: &egui::Context, format: Format) {
        let Some((State::Done(folder), name)) = self.shown().map(|s| (s.state.clone(), s.name.clone())) else { return };
        let gains = self.gains();
        let stems: Vec<MixStem> = self.shown().map(|s| s.lanes.iter().zip(&gains).map(|(lane, gain)| MixStem::new(lane, &folder, *gain)).collect()).unwrap_or_default();
        let mix = Mix { folder, stems, format };
        self.ask(ctx, move || {
            let name = format!("{}.{}", export::title(&name, &mix.stems), format.extension());
            let dialog = rfd::FileDialog::new().set_title("Save the mix").set_directory(&mix.folder).set_file_name(name).add_filter(format.name(), &[format.extension()]);
            dialog.save_file().map_or(Choice::Nothing, |p| Choice::Mix(mix, p))
        });
    }

    /// Takes the networks along to another folder, without holding up the window.
    fn move_models(&mut self, ctx: &egui::Context, to: PathBuf) {
        if self.run.is_some() || self.download.is_some() || self.moving.is_some() {
            self.say("The networks are in use. Try again when they are not.");
            return;
        }
        let (tell, hear) = channel();
        self.moving = Some(hear);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tell.send(models::take_to(&to).map(|()| to));
            ctx.request_repaint();
        });
    }

    fn save_mix(&mut self, ctx: &egui::Context, mix: Mix, path: PathBuf) {
        let (tell, hear) = channel();
        self.saving = Some(hear);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let words = match export::save(&mix, &path) {
                Ok((path, down)) => {
                    let quieter = if down > 0.05 { format!(", {down:.1} dB quieter so that it does not clip") } else { String::new() };
                    format!("Saved {}{quieter}", path.file_name().unwrap_or_default().to_string_lossy())
                }
                Err(e) => format!("The mix could not be saved: {e}"),
            };
            let _ = tell.send(words);
            ctx.request_repaint();
        });
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::O)) {
            self.choose_songs(ctx);
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::W))
            && let Some(id) = self.shown
        {
            self.remove(ctx, id);
        }
        // Focused controls and open menus keep their keys.
        if ctx.memory(|m| m.focused().is_some()) || egui::Popup::is_any_open(ctx) {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space)) {
            self.play();
        }
        let digits = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9];
        let count = self.shown().map_or(self.mixer.len(), |s| s.lanes.len()).min(MAX_STEMS);
        for (i, key) in digits.into_iter().enumerate().take(count) {
            for only in [true, false] {
                if ctx.input_mut(|i| i.consume_key(if only { Modifiers::COMMAND } else { Modifiers::NONE }, key)) {
                    self.solo(i, only);
                }
            }
        }
        for (key, by) in [(Key::ArrowLeft, -5i64), (Key::ArrowRight, 5)] {
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, key))
                && let Some(frames) = self.shown().map(|s| s.frames)
            {
                let at = self.player.position() as i64 + by * Bank::RATE as i64;
                self.player.seek(at.clamp(0, frames as i64) as usize);
            }
        }
    }

    // ---- the window

    fn top_bar(&mut self, ui: &mut Ui, bar: Rect) {
        const MODEL: f32 = 158.0;
        let ctx = ui.ctx().clone();
        let left = bar.with_max_x(bar.left() + 104.0);
        if self.button_at(ui, left, "Open songs", false) {
            self.choose_songs(&ctx);
        }
        let right = Rect::from_min_max(pos2(bar.right() - MODEL - 44.0, bar.top()), bar.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(right).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            let r = icon_button(ui, &mut self.motion, vec2(36.0, 32.0), "Settings", false, LAMP, icons::sliders);
            if update::newer(&self.settings.latest, update::HERE) {
                ui.painter().circle_filled(r.rect.right_top() + vec2(-5.0, 5.0), 3.0, LAMP);
            }
            self.settings_menu(&r);
            let what = format!("{}, {} quality", self.settings.model().title(), self.settings.quality().name());
            let r = lamp_button(ui, &mut self.motion, vec2(MODEL, 32.0), &what, false, LAMP).tip("How songs are split");
            let popup = egui::Popup::menu(&r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).gap(6.0).align(egui::RectAlign::BOTTOM_END);
            let shown = popup.show(|ui| {
                const WIDTH: f32 = 520.0;
                ui.set_width(WIDTH);
                egui::Frame::new().inner_margin(6).show(ui, |ui| {
                    ui.label(egui::RichText::new("How to split the next songs").font(legend(12.5)).color(QUIET));
                    ui.add_enabled_ui(self.download.is_none(), |ui| self.choices(ui, WIDTH - 12.0));
                });
            });
            self.genie.pop(&mut self.motion, &r, shown);
        });
        let middle = Rect::from_min_max(pos2(left.right() + 12.0, bar.top()), pos2(right.left() - 12.0, bar.bottom()));
        if self.songs.is_empty() {
            let words = "Drop a song anywhere to take it apart";
            ui.painter().text(middle.left_center(), Align2::LEFT_CENTER, words, body(17.0), QUIET);
        } else {
            self.tabs(ui, middle);
        }
    }

    fn settings_menu(&mut self, r: &egui::Response) {
        let popup = egui::Popup::menu(r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).gap(6.0).align(egui::RectAlign::BOTTOM_END);
        let shown = popup.show(|ui| {
            const WIDTH: f32 = 300.0;
            ui.set_width(WIDTH);
            ui.label(egui::RichText::new("Stems go to").font(legend(12.5)).color(QUIET));
            ui.horizontal(|ui| {
                path(ui, WIDTH - 88.0, &self.settings.output);
                if lamp_button(ui, &mut self.motion, vec2(80.0, 28.0), "Change", false, LAMP).clicked() {
                    self.ask(ui.ctx(), || rfd::FileDialog::new().set_title("Where should stems go?").pick_folder().map_or(Choice::Nothing, Choice::Output));
                }
            });
            let (folder, bytes) = &self.kept.clone();
            let title = if *bytes > 0 { format!("Networks take up {} in", crate::setup::gigabytes(*bytes)) } else { "Networks go to".into() };
            ui.label(egui::RichText::new(title).font(legend(12.5)).color(QUIET));
            ui.horizontal(|ui| {
                path(ui, WIDTH - 152.0, folder);
                if lamp_button(ui, &mut self.motion, vec2(56.0, 28.0), "Open", false, LAMP).tip("Delete the ones you do not need. They can be downloaded again.").clicked() {
                    let folder = folder.clone();
                    // In a thread, as some desktops take their time to answer.
                    std::thread::spawn(move || {
                        let _ = std::fs::create_dir_all(&folder);
                        opener::open(folder)
                    });
                }
                let free = self.run.is_none() && self.download.is_none() && self.moving.is_none();
                let text = if self.moving.is_some() { "Moving…" } else { "Change" };
                let r = ui.add_enabled_ui(free, |ui| lamp_button(ui, &mut self.motion, vec2(80.0, 28.0), text, false, LAMP)).inner;
                if r.on_disabled_hover_text("Not while they are in use").tip("The networks move along").clicked() {
                    self.ask(ui.ctx(), || rfd::FileDialog::new().set_title("Where should networks be kept?").pick_folder().map_or(Choice::Nothing, Choice::Models));
                }
            });
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Piano splitting").font(legend(12.5)).color(QUIET));
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Program").font(body(12.5)).color(QUIET)).on_hover_text("audio-separator, or the full path to it");
                ui.add(egui::TextEdit::singleline(&mut self.settings.separator_cmd).hint_text(settings::SEPARATOR).desired_width(WIDTH - 96.0).font(body(13.0)));
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Piano model").font(body(12.5)).color(QUIET)).on_hover_text("The audio-separator model that splits the Other stem");
                ui.add(egui::TextEdit::singleline(&mut self.settings.piano_model).hint_text(settings::PIANO_MODEL).desired_width(WIDTH - 96.0).font(body(13.0)));
            });
            ui.add_space(4.0);
            switch(ui, &mut self.motion, WIDTH, &mut self.settings.cpu, "Leave the GPU alone").tip("Splits on the processor instead, which takes much longer.");
            ui.add_enabled_ui(!self.settings.cpu, |ui| {
                self.which_gpu(ui, WIDTH);
                self.memory(ui, WIDTH);
            });
            if switch(ui, &mut self.motion, WIDTH, &mut self.settings.reduce_motion, "Reduce motion").changed() {
                self.motion.reduced = self.settings.reduce_motion;
            }
            switch(ui, &mut self.motion, WIDTH, &mut self.settings.hide_lamps, "Hide the lamps").tip("Leaves only the waveforms.");
            let boring = switch(ui, &mut self.motion, WIDTH, &mut self.settings.boring, "I am boring (OLED black)").tip("Flat and black, without the metal, paper and glass.");
            self.burn.warm(ui.ctx());
            if boring.changed() && !self.motion.reduced {
                self.burn.light(!self.settings.boring, boring.rect.right_center() - vec2(27.0, 0.0));
            }
            ui.add_space(6.0);
            ui.separator();
            switch(ui, &mut self.motion, WIDTH, &mut self.settings.updates, "Look for updates").tip("Asks GitHub once a day whether there is a newer Spillover. Nothing about you or your songs is sent, and nothing is installed.");
            self.version(ui);
            let credit = ui.add(egui::Label::new(egui::RichText::new("The networks are Stem Fission by Facebook Research").small().color(LAMP)).sense(Sense::click()));
            if credit.on_hover_cursor(CursorIcon::PointingHand).clicked() {
                let _ = opener::open_browser("https://github.com/facebookresearch/stem-fission");
            }
        });
        self.genie.pop(&mut self.motion, r, shown);
    }

    /// The choice of GPU, where there is one.
    fn which_gpu(&mut self, ui: &mut Ui, width: f32) {
        let Some(gpus) = self.gpus.clone() else {
            if self.counting.is_none() {
                let (tell, hear) = channel();
                self.counting = Some(hear);
                let ctx = ui.ctx().clone();
                std::thread::spawn(move || {
                    let _ = tell.send(spillover_engine::gpus());
                    ctx.request_repaint();
                });
            }
            return;
        };
        if gpus.len() < 2 {
            return;
        }
        ui.label(egui::RichText::new("Split on").font(legend(12.5)).color(QUIET));
        // One that is gone counts as no choice, here and in the engine.
        let chosen = self.settings.gpu.clone().filter(|g| gpus.contains(g));
        for gpu in std::iter::once(None).chain(gpus.into_iter().map(Some)) {
            let name = gpu.as_deref().unwrap_or("Automatic");
            if lamp_button(ui, &mut self.motion, vec2(width, 28.0), name, chosen == gpu, LAMP).clicked() {
                self.settings.gpu = gpu;
            }
        }
        ui.add_space(4.0);
    }

    /// Whether the networks take turns on the GPU.
    fn memory(&mut self, ui: &mut Ui, width: f32) {
        ui.label(egui::RichText::new("Graphics memory").font(legend(12.5)).color(QUIET));
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (name, turns) in [("Automatic", None), ("Load all", Some(false)), ("Take turns", Some(true))] {
                if lamp_button(ui, &mut self.motion, vec2((width - 12.0) / 3.0, 28.0), name, self.settings.turns == turns, LAMP).clicked() {
                    self.settings.turns = turns;
                }
            }
        });
        let model = self.settings.model();
        let needs = |turns| format!("{} needs about {}.", model.title(), crate::setup::gigabytes(model.uses(turns)));
        let help = match self.settings.turns {
            None => "Loads all networks, or lets them take turns if memory is short. The stems are the same.".into(),
            Some(false) => format!("Every network stays on the GPU, which is fastest. {}", needs(false)),
            Some(true) => format!("Networks take turns on the GPU, which is slower. The stems are the same. {}", needs(true)),
        };
        // Always two lines, so that nothing jumps.
        let (rect, _) = ui.allocate_exact_size(vec2(width, 34.0), Sense::hover());
        ui.painter().galley(rect.min, ui.painter().layout(help, body(12.5), QUIET, width), QUIET);
        ui.add_space(4.0);
    }

    /// This version, and the way to a newer one.
    fn version(&mut self, ui: &mut Ui) {
        const BUTTON: egui::Vec2 = vec2(92.0, 26.0);
        ui.horizontal(|ui| {
            let newer = update::newer(&self.settings.latest, update::HERE);
            let state = match self.updates.last {
                _ if self.updates.asking() => ", asking GitHub…",
                _ if newer => "",
                Some(update::Outcome::Current) => ", up to date",
                Some(update::Outcome::Unreachable) => ", no answer",
                _ => "",
            };
            ui.label(egui::RichText::new(format!("Spillover {}{state}", update::HERE)).font(legend(12.5)).color(QUIET));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if newer {
                    let text = format!("Get {}", self.settings.latest);
                    if lamp_button(ui, &mut self.motion, BUTTON, &text, true, LAMP).tip("Opens the download page").clicked() && opener::open_browser(update::PAGE).is_err() {
                        self.say(format!("Could not open {}", update::PAGE));
                    }
                } else if lamp_button(ui, &mut self.motion, BUTTON, "Check now", false, LAMP).clicked() {
                    self.ask_for_updates(ui.ctx());
                }
            });
        });
    }

    fn ask_for_updates(&mut self, ctx: &egui::Context) {
        let ctx = ctx.clone();
        self.updates.ask(move || ctx.request_repaint());
    }

    fn look_for_updates(&mut self, ctx: &egui::Context) {
        if let Some(version) = self.updates.heard() {
            if update::newer(&version, update::HERE) && version != self.settings.latest {
                self.say(format!("Spillover {version} is out. Get it from the settings."));
            }
            self.settings.latest = version;
        }
        let now = update::now();
        if self.settings.updates && update::due(self.settings.asked, now) {
            // Counts even without an answer, so that being offline does not mean asking all day.
            self.settings.asked = now;
            self.ask_for_updates(ctx);
        }
    }

    /// A strip of paper tape for every song, as on a mixing desk, and a button to sweep them away.
    fn tabs(&mut self, ui: &mut Ui, bar: Rect) {
        let (mut show, mut remove) = (None, None);
        const CLEAR: f32 = 58.0;
        let room = bar.width() - CLEAR - 12.0;
        let widest = if self.songs.len() == 1 { room - 62.0 } else { 190.0 };
        // Everything is laid out from the left, so the button follows the last song.
        let names: Vec<Arc<egui::Galley>> = self
            .songs
            .iter()
            .map(|s| {
                let on = self.shown == Some(s.id);
                let ink = if flat() { if on { LEGEND } else { QUIET } } else { INK };
                let mut job = egui::text::LayoutJob::simple_singleline(s.name.clone(), body(13.5), ink);
                job.wrap = egui::text::TextWrapping::truncate_at_width(widest);
                ui.painter().layout_job(job)
            })
            .collect();
        let taken: f32 = names.iter().map(|n| n.size().x + 50.0 + 6.0).sum::<f32>();
        let list = Rect::from_min_size(bar.min, vec2(taken.min(room), bar.height()));
        ui.scope_builder(egui::UiBuilder::new().max_rect(list), |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (s, name) in self.songs.iter().zip(names) {
                        let on = self.shown == Some(s.id);
                        let (space, r) = ui.allocate_exact_size(vec2(name.size().x + 50.0, bar.height()), Sense::click());
                        r.widget_info(|| WidgetInfo::selected(Role::Button, true, on, &s.name));
                        if on && self.motion.moving() && self.songs.len() > 1 && !ui.clip_rect().contains_rect(space) && s.seen.elapsed() < Duration::from_millis(300) {
                            r.scroll_to_me(None);
                        }
                        let rect = space.shrink2(vec2(2.0, 2.0));
                        let lit = self.motion.to(("tab", s.id), on as u8 as f32, QUICK).clamp(0.0, 1.0);
                        let p = ui.painter().clone();
                        let from = p.add(egui::Shape::Noop);
                        tape(&p, &self.surface, rect, lit, r.hovered());
                        if r.has_focus() {
                            p.rect_stroke(rect, 3, Stroke::new(1.5, LAMP), StrokeKind::Outside);
                        }
                        let lamp = match &s.state {
                            State::Waiting => shade(CAP, 0.1),
                            State::Working => {
                                let t = ui.input(|i| i.time) as f32;
                                mix(shade(LAMP, -0.5), LAMP, if self.motion.reduced { 1.0 } else { 0.5 + 0.5 * (t * 5.0).sin() })
                            }
                            State::Done(_) => PLAY,
                            State::Failed(_) => RED,
                        };
                        let at = rect.left_center() + vec2(14.0, 0.0);
                        if !flat() {
                            p.circle_filled(at, 5.0, INK);
                        }
                        p.circle_filled(at, 3.8, lamp);
                        p.galley(pos2(rect.left() + 25.0, rect.center().y - name.size().y / 2.0), name, INK);
                        let x = Rect::from_center_size(rect.right_center() - vec2(12.0, 0.0), vec2(20.0, 24.0));
                        let r = r.on_hover_text(match &s.state {
                            State::Waiting => "Waiting",
                            State::Working => "Being split",
                            State::Done(_) => "Split",
                            State::Failed(e) if e.is_empty() => "Stopped",
                            State::Failed(e) => e,
                        });
                        let away = ui.interact(x, egui::Id::unique(("remove", s.id)), Sense::click());
                        away.widget_info(|| WidgetInfo::labeled(Role::Button, true, format!("Close {}", s.name)));
                        let ink = if flat() { LEGEND } else { INK };
                        icons::cross(&p, x.center(), ink.gamma_multiply(if away.hovered() { 1.0 } else if r.hovered() || on { 0.55 } else { 0.25 }));
                        if !flat() {
                            self.litter.keep(&p, from, s.id, rect, ui.clip_rect());
                        }
                        let help = if s.state == State::Working { "Stop and close" } else { "Close. Its files stay." };
                        if away.tip(help).clicked() || r.middle_clicked() {
                            remove = Some(s.id);
                        } else if r.clicked() {
                            show = Some(s.id);
                        }
                    }
                });
            });
        });
        let sweep = Rect::from_min_size(pos2(list.right() + 6.0, bar.top()), vec2(CLEAR, bar.height()));
        let clear = ui.scope_builder(egui::UiBuilder::new().max_rect(sweep), |ui| lamp_button(ui, &mut self.motion, sweep.size(), "Clear", false, LAMP)).inner;
        if clear.tip("Close every song and start afresh. All files stay.").clicked() {
            self.clear(ui.ctx());
        } else if let Some(id) = remove {
            self.remove(ui.ctx(), id);
        } else if let Some(id) = show {
            self.show(id);
        }
    }

    /// Two lines on what is going on.
    fn status(&self) -> (String, String) {
        if let Some((m, _)) = &self.message {
            return (m.clone(), String::new());
        }
        if let Some(r) = self.run.as_ref().filter(|r| Some(r.id) == self.shown) {
            let left = r.left().map(|s| if s < 60.0 { format!(", {} s left", s.ceil()) } else { format!(", {} min left", (s / 60.0).ceil()) });
            let first = match r {
                _ if r.stopping => "Stopping".into(),
                _ if r.loading => "Loading the model".into(),
                _ if r.count == 0 => "Reading the song".into(),
                _ if r.index + 1 == r.count && r.step == r.steps => "Saving".into(),
                _ => format!("Part {} of {}{}", r.index + 1, r.count, left.unwrap_or_default()),
            };
            return (first, r.device.clone());
        }
        match self.shown() {
            None => (String::new(), "Vocals, drums, bass and everything else, each in its own file".into()),
            Some(s) => match (&s.state, s.made) {
                (State::Done(_), _) if s.reopening => ("Opening".into(), String::new()),
                (State::Done(f), made) => {
                    let with = made.map_or(String::new(), |(m, q)| format!("{}, {} quality", m.title(), q.name()));
                    (format!("Saved in {}", tilde(f)), with)
                }
                (State::Waiting, _) if self.download.is_some() => ("Waiting for the download".into(), String::new()),
                (State::Waiting, _) if !self.missing.is_empty() => ("Waiting for a network".into(), String::new()),
                (State::Waiting, _) => ("Waiting for its turn".into(), String::new()),
                _ => (String::new(), String::new()),
            },
        }
    }

    fn deck(&mut self, ui: &mut Ui, bar: Rect, frame: &eframe::Frame) {
        let dial_size = vec2(152.0, bar.height());
        let dial_at = Rect::from_min_size(pos2(bar.right() - dial_size.x, bar.top()), dial_size);
        let working = self.shown_is_working();
        let playing = self.player.playing();
        if !self.settings.boring || self.burn.burning() {
            self.liquids(ui, dial_at, working || playing);
        }
        if flat() {
            let dial = if working && !playing { Dial::Sure(self.lens.sure) } else { Dial::Level(self.player.level_db()) };
            ui.scope_builder(egui::UiBuilder::new().max_rect(dial_at), |ui| meter(ui, &mut self.motion, dial_size, dial, working || playing));
        }

        let left = Rect::from_min_max(bar.min, pos2(dial_at.left() - 14.0, bar.max.y));
        let (first, second) = self.status();
        let done = matches!(self.shown().map(|s| &s.state), Some(State::Done(_)));
        let has_sound = self.shown().is_some_and(|s| s.bank.is_some() || s.reopening);
        let playing = playing || self.eager;
        ui.scope_builder(egui::UiBuilder::new().max_rect(left).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            ui.add_enabled_ui(has_sound, |ui| {
                let icon = if playing { icons::pause } else { icons::play };
                if icon_button(ui, &mut self.motion, vec2(58.0, 44.0), if playing { "Pause (Space)" } else { "Play (Space)" }, playing, PLAY, icon).clicked() {
                    self.play();
                }
            });
            ui.add_space(4.0);
            let frames = self.shown().map_or(0, |s| s.frames);
            let (time, _) = ui.allocate_exact_size(vec2(64.0, 44.0), Sense::hover());
            if frames > 0 {
                ui.painter().text(time.left_center() - vec2(0.0, 9.0), Align2::LEFT_CENTER, clock(self.player.position().min(frames)), legend(21.0), LEGEND);
                ui.painter().text(time.left_center() + vec2(0.0, 12.0), Align2::LEFT_CENTER, clock(frames), legend(13.0), QUIET);
            }

            let changed = self.shown().is_some_and(|s| s.made.is_some_and(|m| m != (self.settings.model(), self.settings.quality())));
            let lanes_shown = self.shown().map_or(0, |s| s.lanes.len());
            let drag_label = if lanes_shown == 4 { "Drag all four".to_string() } else { format!("Drag all {lanes_shown}") };
            let buttons = if done { 88.0 + 88.0 + 100.0 + if changed { 94.0 } else { 0.0 } } else if working { 84.0 } else { 0.0 };
            let (words, _) = ui.allocate_exact_size(vec2((ui.available_width() - buttons).max(0.0), 44.0), Sense::hover());
            let p = ui.painter();
            let line = |text: String, font, color, y: f32| {
                if words.width() < 40.0 {
                    return;
                }
                let mut job = egui::text::LayoutJob::simple_singleline(text, font, color);
                job.wrap = egui::text::TextWrapping::truncate_at_width(words.width());
                let g = p.layout_job(job);
                p.galley(pos2(words.left(), words.center().y + y - g.size().y / 2.0), g, color);
            };
            let both = !first.is_empty() && !second.is_empty();
            line(first, body(14.5), LEGEND, if both { -10.0 } else { 0.0 });
            line(second, body(12.5), QUIET, if both { 10.0 } else { 0.0 });

            if working {
                let stopping = self.run.as_ref().is_some_and(|r| r.stopping);
                ui.add_enabled_ui(!stopping, |ui| {
                    if lamp_button(ui, &mut self.motion, vec2(76.0, 32.0), "Stop", false, RED).clicked() {
                        self.stop();
                    }
                });
            } else if done {
                if changed && lamp_button(ui, &mut self.motion, vec2(86.0, 32.0), "Split again", true, LAMP).tip("With the model and quality chosen now. The files you have stay.").clicked() {
                    self.retry();
                }
                if lamp_button(ui, &mut self.motion, vec2(80.0, 32.0), "Show files", false, LAMP).clicked() {
                    self.reveal();
                }
                self.mix_menu(ui);
                let r = lamp_button(ui, &mut self.motion, vec2(92.0, 32.0), &drag_label, false, LAMP);
                let held = ui.interact(r.rect, r.id.with("held"), Sense::drag());
                if held.drag_started() {
                    let all: Vec<usize> = (0..lanes_shown).collect();
                    self.drag_out(&all, frame);
                }
                held.on_hover_cursor(CursorIcon::Grab).tip("Drag all stems into another program");
            }
        });
    }

    /// The button that saves what is heard, and its choice of formats.
    fn mix_menu(&mut self, ui: &mut Ui) {
        const WIDTH: f32 = 250.0;
        let silent = self.gains().iter().all(|g| *g == 0.0);
        let free = self.saving.is_none() && self.choice.is_none() && !silent;
        let text = if self.saving.is_some() { "Saving…" } else { "Save mix" };
        let r = ui.add_enabled_ui(free, |ui| lamp_button(ui, &mut self.motion, vec2(80.0, 32.0), text, false, LAMP)).inner;
        let r = r.on_disabled_hover_text(if silent { "All stems are silent" } else { "One moment" });
        let popup = egui::Popup::menu(&r).gap(6.0).align(egui::RectAlign::TOP_END);
        let mut chosen = None;
        let shown = popup.show(|ui| {
            ui.set_width(WIDTH);
            ui.label(egui::RichText::new("The stems as they are set, in one file").font(legend(12.5)).color(QUIET));
            for format in Format::ALL {
                ui.horizontal(|ui| {
                    if lamp_button(ui, &mut self.motion, vec2(70.0, 28.0), format.name(), false, LAMP).clicked() {
                        chosen = Some(format);
                    }
                    ui.label(egui::RichText::new(format.about()).font(body(12.5)).color(QUIET));
                });
            }
        });
        self.genie.pop(&mut self.motion, &r, shown);
        if let Some(format) = chosen {
            self.choose_mix(ui.ctx(), format);
        }
    }

    // ---- piano

    /// Whether a song's Other stem is being split into piano and the rest right now.
    pub fn splitting_piano(&self, id: usize) -> bool {
        self.piano.iter().any(|(song, _)| *song == id)
    }

    /// Whether the shown song's Other can be split into piano and rest, and whether that is
    /// already under way. Nothing when the button has no place.
    pub fn piano_split_state(&self) -> Option<bool> {
        let song = self.shown()?;
        let standard = song.lanes.len() == 4 && song.lanes.get(3).is_some_and(|l| l.file == "other");
        (matches!(song.state, State::Done(_)) && standard).then(|| self.splitting_piano(song.id))
    }

    /// Starts splitting the Other stem of a song on a thread of its own.
    pub fn split_piano(&mut self, ctx: &egui::Context, id: usize) {
        if self.splitting_piano(id) {
            return;
        }
        let Some(song) = self.songs.iter().find(|s| s.id == id) else { return };
        let State::Done(folder) = &song.state else { return };
        if song.lanes.len() != 4 || song.lanes.get(3).is_none_or(|l| l.file != "other") {
            return;
        }
        let (command, model) = (self.settings.separator_cmd.trim(), self.settings.piano_model.trim());
        let request = piano::Request {
            id,
            song: song.path.clone(),
            folder: folder.clone(),
            command: if command.is_empty() { settings::SEPARATOR.into() } else { command.to_string() },
            model: if model.is_empty() { settings::PIANO_MODEL.into() } else { model.to_string() },
        };
        let wake = ctx.clone();
        let hear = piano::start(request, move || wake.request_repaint());
        self.piano.push((id, hear));
        ctx.request_repaint();
    }

    fn piano_heard(&mut self, id: usize, outcome: piano::Outcome) {
        match outcome {
            piano::Outcome::Done { folder, bank, peaks, stems } => {
                let Some(song) = self.song(id) else { return };
                // The song may have been closed or split again into another folder while the separator worked.
                if !matches!(&song.state, State::Done(here) if *here == folder) || song.lanes.len() != 4 || bank.stems() != 5 || stems.len() != 5 {
                    return;
                }
                song.lanes = lanes::piano();
                song.stems = stems;
                song.peaks = peaks;
                song.frames = bank.frames();
                (song.settled, song.drafted) = (bank.frames(), bank.frames());
                song.growing.clear();
                song.bank = Some(bank.clone());
                if self.shown == Some(id) {
                    self.spills.clear();
                    // Vocals, drums and bass keep their strips. Piano and rest begin at full.
                    let fresh = Strip { level: 1.0, mute: false, solo: false };
                    self.mixer.resize(5, fresh);
                    self.mixer[3] = fresh;
                    self.mixer[4] = fresh;
                    self.mixture = ((usize::MAX, usize::MAX, usize::MAX), [0.0; MAX_STEMS]);
                    self.apply_mixer();
                    self.player.replace_bank(bank);
                }
            }
            piano::Outcome::Failed(e) => {
                // The four stems still stand. Say what went wrong if the song is still there
                // to be split; a song closed in the meantime has nobody to tell.
                if self.songs.iter().any(|s| s.id == id && matches!(s.state, State::Done(_)) && s.lanes.len() == 4) {
                    self.say(e);
                }
            }
        }
    }

    /// How much of each stem there is around the playhead, as parts of a full tank.
    fn mixture(&mut self) -> [f32; MAX_STEMS] {
        const MOST: f32 = 0.92;
        let Some(song) = self.shown().filter(|s| s.frames > 0) else { return [0.0; MAX_STEMS] };
        let playing = self.player.playing() || self.playhead > 0.0;
        // Once a second is often enough.
        let second = if playing { self.playhead as usize / Bank::RATE as usize + 1 } else { 0 };
        let moment = (song.id, song.drafted.max(song.settled), second);
        if self.mixture.0 != moment {
            let around = |all: &[f32]| {
                let mean = |part: &[f32]| part.iter().sum::<f32>() / part.len().max(1) as f32;
                let here = second * 100;
                let near = all.get(here.saturating_sub(250).min(all.len())..(here + 250).min(all.len())).unwrap_or_default();
                if playing && !near.is_empty() { 0.3 * mean(all) + 0.7 * mean(near) } else { mean(all) }
            };
            let loud: [f32; MAX_STEMS] = std::array::from_fn(|i| song.stems.get(i).map_or(0.0, |s| around(s)));
            let all = loud.iter().sum::<f32>().max(1e-6);
            let filled = moment.1 as f32 / song.frames as f32;
            // In steps, so that small changes do not keep the taps running.
            let shares = loud.map(|l| (l / all * filled * MOST * 40.0).round() / 40.0);
            self.mixture = (moment, shares);
        }
        let gains = self.gains();
        std::array::from_fn(|i| self.mixture.1[i] * gains.get(i).copied().unwrap_or(0.0))
    }

    /// The tank, stirred by the music, the pointer and whoever shakes the window.
    fn liquids(&mut self, ui: &mut Ui, rect: Rect, awake: bool) {
        let glass = tank::inside(rect);
        let r = ui.interact(rect, egui::Id::unique("tank"), Sense::hover());
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, "Tank of all stems"));
        let dt = self.motion.dt();
        let at = ui.input(|i| i.viewport().outer_rect).map(|r| r.min);
        let moved = if dt > 0.0 { self.window_at.zip(at).map_or(egui::Vec2::ZERO, |(old, new)| new - old) } else { egui::Vec2::ZERO };
        if dt > 0.0 {
            self.window_at = at;
        }
        let pointer = r.hover_pos().map(|p| (p - glass.min, ui.input(|i| i.pointer.delta())));
        let stir = Stir { amounts: self.mixture(), levels: self.levels, moved, pointer };
        if self.tank.flow(dt, glass.size(), &stir, self.motion.reduced) {
            self.redraw(ui.ctx());
        }
        if flat() {
            return;
        }
        let bulb = self.motion.to("bulb", awake as u8 as f32, Feel(9.0, 1.0)).clamp(0.0, 1.0);
        let sure = self.shown_is_working().then_some(self.lens.sure);
        let clear = self.motion.to("clear", sure.map_or(3.5, |s| 0.8 + 3.0 * s), Feel(8.0, 1.0));
        if self.motion.moving() && sure.is_some() {
            self.tank.repaint();
        }
        let colors: Vec<egui::Color32> = self.shown().map_or_else(|| lanes::standard().iter().map(|l| l.color).collect(), |s| s.lanes.iter().map(|l| l.color).collect());
        self.tank.draw(ui.painter(), rect, bulb, clear, sure, &colors);
        let help = if sure.is_some() { "The liquids stay murky while the network is unsure who plays what." } else { "How much there is of each stem right now. Goes well with a stir." };
        r.tip(help);
    }

    fn reveal(&mut self) {
        let Some(State::Done(folder)) = self.shown().map(|s| s.state.clone()) else { return };
        // In a thread, as some desktops take their time to answer.
        if folder.is_dir() {
            std::thread::spawn(move || opener::open(folder));
        } else {
            self.say("The files are no longer there");
        }
    }

    /// The matrix greets when there is nothing to do.
    fn greet(&mut self) {
        let hovering = self.hovering;
        let sign = match self.shown().map(|s| &s.state) {
            _ if hovering && self.run.is_none() => Some("LET GO"),
            _ if self.is_new() => Some("HELLO"),
            None => Some("DROP A SONG"),
            Some(State::Working) if self.run.as_ref().is_some_and(|r| r.loading) => Some("LOADING"),
            _ => None,
        };
        if sign == self.sign {
            return;
        }
        match sign {
            Some(text) => {
                // Each word in the colours of the stems.
                let place = |i: usize| text[..i].bytes().filter(|b| *b != b' ').count() % 4;
                self.lens.write(text, place);
            }
            // The first part of a song may be on show already.
            None if self.run.as_ref().is_none_or(|r| r.count == 0) => self.lens.clear(),
            None => {}
        }
        self.sign = sign;
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Some((id, note)) = self.worker.note() {
            self.hear(id, note);
        }
        while let Some(news) = self.desktop.news() {
            match news {
                News::Hover(on) => self.hovering = on && !self.dragging,
                News::Dropped(paths) => {
                    self.hovering = false;
                    if !self.dragging {
                        self.add(paths);
                    }
                }
                News::DragEnded => self.dragging = false,
            }
        }
        let (dropped, over) = ctx.input(|i| {
            let paths: Vec<PathBuf> = i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect();
            (paths, !i.raw.hovered_files.is_empty())
        });
        if !cfg!(target_os = "linux") {
            self.hovering = over && !self.dragging;
        }
        if !dropped.is_empty() && !self.dragging {
            self.hovering = false;
            self.add(dropped);
        }
        if let Some(choice) = self.choice.as_ref().and_then(|c| c.try_recv().ok()) {
            self.choice = None;
            match choice {
                Choice::Songs(p) => self.add(p),
                Choice::Output(p) => self.settings.output = p,
                Choice::Models(p) => self.move_models(ctx, p),
                Choice::Mix(mix, path) => self.save_mix(ctx, mix, path),
                Choice::Nothing => {}
            }
        }
        match self.saving.as_ref().map(|s| s.try_recv()) {
            Some(Ok(words)) => {
                self.saving = None;
                self.say(words);
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.saving = None;
                self.say("The mix could not be saved");
            }
            _ => {}
        }
        if let Some(found) = self.counting.as_ref().and_then(|c| c.try_recv().ok()) {
            (self.gpus, self.counting) = (Some(found), None);
        }
        if let Some(Ok(end)) = self.moving.as_ref().map(|m| m.try_recv()) {
            self.moving = None;
            match end {
                Ok(folder) => {
                    models::keep_in(Some(folder.clone()));
                    self.settings.models = Some(folder);
                    self.say("Networks are kept in the new folder now");
                }
                Err(e) => self.say(format!("The networks stay where they are: {e}")),
            }
            self.look_for_models();
        }
        match self.measuring.as_ref().map(|m| m.try_recv()) {
            Some(Ok(found)) => (self.machine, self.measuring) = (Some(found), None),
            Some(Err(TryRecvError::Disconnected)) => self.measuring = None,
            _ => {}
        }
        let mut i = 0;
        while i < self.piano.len() {
            let heard = self.piano[i].1.try_recv();
            match heard {
                Ok((id, outcome)) => {
                    self.piano.remove(i);
                    self.piano_heard(id, outcome);
                }
                Err(TryRecvError::Empty) => i += 1,
                Err(TryRecvError::Disconnected) => {
                    let (id, _) = self.piano.remove(i);
                    self.piano_heard(id, piano::Outcome::Failed("The piano splitter stopped without an answer".into()));
                }
            }
        }
        if let Some((d, ..)) = &self.download {
            ctx.request_repaint_after(Duration::from_millis(100));
            if let Some(end) = d.ended() {
                self.download = None;
                self.look_for_models();
                match end {
                    Ok(()) if self.songs.is_empty() => self.say("Ready. Drop a song anywhere."),
                    Ok(()) => {}
                    Err(e) => self.unfetched = Some(e),
                }
            }
        }
        self.feed();
        self.player.tick();
        if let Some(e) = self.player.error.take() {
            self.say(e);
        }
        if self.message.as_ref().is_some_and(|(_, t)| t.elapsed() > Duration::from_secs(6)) {
            self.message = None;
        }
        let peaks = self.player.peaks();
        for (level, peak) in self.levels.iter_mut().zip(peaks) {
            *level = peak.sqrt().min(1.0);
        }
        self.spills.retain(|s| !s.over());
        for s in &mut self.songs {
            s.growing.retain(|g| !g.over());
        }
    }

    /// Fetches letters for names in scripts the built-in fonts lack.
    fn spell(&mut self, ctx: &egui::Context) {
        self.songs.iter().for_each(|s| self.glyphs.look(&s.name));
        self.glyphs.look(&self.settings.output.to_string_lossy());
        if let Some((m, _)) = &self.message {
            self.glyphs.look(m);
        }
        self.glyphs.tend(ctx);
    }

    /// Keeps the playhead gliding.
    fn follow(&mut self, dt: f32) {
        let real = self.player.position() as f64;
        let rate = Bank::RATE as f64;
        if self.player.playing() {
            self.playhead += dt as f64 * rate;
        }
        let off = real - self.playhead;
        // The player speaks up a few dozen times a second.
        self.playhead += if off.abs() > 0.2 * rate || !self.player.playing() { off } else { off * (dt as f64 * 4.0).min(1.0) };
    }

    /// Asks for the next frame of something that moves.
    fn redraw(&self, ctx: &egui::Context) {
        // macOS ends the whole app if drawing fails, which happened on a hot MacBook. So draw
        // half as often there while the GPU has work.
        if cfg!(target_os = "macos") && self.run.is_some() && !self.settings.cpu {
            ctx.request_repaint_after(Duration::from_millis(30));
        } else {
            ctx.request_repaint();
        }
    }

    fn keep_moving(&mut self, ctx: &egui::Context, lens: bool) {
        let growing = self.shown().is_some_and(|s| !s.growing.is_empty());
        let blinking = self.run.is_some() && !self.motion.reduced;
        if self.player.playing() {
            self.silent_since = None;
            self.redraw(ctx);
        } else if self.shown().is_some_and(|s| s.bank.is_some()) {
            let since = *self.silent_since.get_or_insert_with(Instant::now);
            if since.elapsed() > Duration::from_millis(400) {
                self.player.sleep();
            } else {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
        }
        if lens || growing || !self.spills.is_empty() || self.motion.moving() {
            self.redraw(ctx);
        } else if blinking {
            ctx.request_repaint_after(Duration::from_millis(50));
        } else if self.run.is_some() || self.message.is_some() {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        if self.settings != self.saved {
            if self.last_save.elapsed() > Duration::from_secs(1) {
                self.save();
            } else {
                ctx.request_repaint_after(Duration::from_secs(1));
            }
        }
    }

    fn save(&mut self) {
        if let Err(e) = self.settings.save(&settings::config_file()) {
            self.say(format!("Settings cannot be saved: {e}"));
        }
        self.saved = self.settings.clone();
        self.last_save = Instant::now();
    }
}

/// A strip of paper tape, torn off at both ends.
fn tape(p: &egui::Painter, surface: &Surface, rect: Rect, lit: f32, hover: bool) {
    if flat() {
        p.rect_filled(rect, 4, mix(plate(), cap_face(), lit.max(if hover { 0.5 } else { 0.0 })));
        return;
    }
    let color = shade(sheet(), -0.34 + 0.34 * lit + if hover { 0.08 * (1.0 - lit) } else { 0.0 });
    let strip = |offset: egui::Vec2, color| {
        let r = rect.shrink2(vec2(3.0, 0.0)).translate(offset);
        let mut m = egui::Mesh::default();
        m.add_colored_rect(r, color);
        let teeth = 6;
        let step = r.height() / teeth as f32;
        for i in 0..teeth {
            let y = r.top() + i as f32 * step;
            for (x, out) in [(r.left(), -1.0), (r.right(), 1.0)] {
                let first = m.vertices.len() as u32;
                // Not two teeth are alike.
                let long = 1.6 + 1.5 * ((i * 7 + (out > 0.0) as usize * 3) % 5) as f32 / 4.0;
                for at in [pos2(x, y), pos2(x + out * long, y + step * 0.5), pos2(x, y + step)] {
                    m.colored_vertex(at, color);
                }
                m.add_triangle(first, first + 1, first + 2);
            }
        }
        p.add(egui::Shape::mesh(m));
    };
    strip(vec2(1.0, 2.0), dark(80));
    strip(egui::Vec2::ZERO, color);
    surface.grain(p, rect.shrink2(vec2(3.0, 0.0)), 0.5);
}

/// A folder in a row of the settings, all of it when pointed at.
fn path(ui: &mut Ui, width: f32, folder: &Path) {
    let row = egui::Layout::left_to_right(egui::Align::Center);
    ui.allocate_ui_with_layout(vec2(width, 28.0), row, |ui| {
        ui.set_min_size(vec2(width, 28.0));
        ui.add(egui::Label::new(tilde(folder)).truncate()).on_hover_text(folder.display().to_string());
    });
}

fn tilde(path: &Path) -> String {
    match dirs::home_dir().and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) if !cfg!(windows) => format!("~/{}", rest.display()),
        _ => path.display().to_string(),
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        // egui may lay a frame out twice; time passes only once.
        let second = ctx.current_pass_index() > 0;
        let dt = if second { 0.0 } else { ctx.input(|i| i.stable_dt).min(0.05) };
        self.motion.begin(dt);
        let look = self.burn.look(self.settings.boring, second, dt);
        self.genie.changing = self.burn.burning();
        if look != flat() {
            Surface::dress(ctx, look);
            ui.set_style(ctx.global_style());
        }
        self.poll(ctx);
        self.greet();
        self.keys(ctx);
        self.spell(ctx);
        self.look_for_updates(ctx);
        let focused = ctx.input(|i| i.focused);
        if focused && !self.focused {
            self.look_for_models();
        }
        self.focused = focused;
        self.follow(dt);
        let lens = self.lens.step(dt, self.motion.reduced || self.settings.hide_lamps);

        let full = ui.max_rect();
        self.surface.plate(ui.painter(), full);
        let inner = full.shrink(12.0);
        self.top_bar(ui, Rect::from_min_size(inner.min, vec2(inner.width(), 32.0)));
        let top = inner.top() + 42.0;
        let deck = Rect::from_min_max(pos2(inner.left(), inner.bottom() - 78.0), inner.max);
        self.stage(ui, Rect::from_min_max(pos2(inner.left(), top), pos2(inner.right(), deck.top() - 12.0)), frame);
        self.deck(ui, deck, frame);

        let over = self.motion.to("drop", self.hovering as u8 as f32, QUICK).clamp(0.0, 1.0);
        if over > 0.01 {
            ui.painter().rect_stroke(full.shrink(3.0), 8, Stroke::new(3.0, LAMP.gamma_multiply(over)), StrokeKind::Inside);
        }
        if self.dragging {
            ctx.set_cursor_icon(CursorIcon::Grabbing);
        }
        let size = full.size();
        if ctx.input(|i| i.viewport().maximized != Some(true) && i.viewport().fullscreen != Some(true)) && size.x >= settings::LEAST[0] && size.y >= settings::LEAST[1] {
            self.settings.window = [size.x, size.y];
        }
        self.litter.tend(ctx, &self.motion);
        self.burn.draw(ctx, second);
        self.keep_moving(ctx, lens);
    }

    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        plate().to_normalized_gamma_f32()
    }

    fn raw_input_hook(&mut self, _: &egui::Context, raw: &mut egui::RawInput) {
        // Another program gets the release that ends a drag, so say it here.
        if std::mem::take(&mut self.let_go) {
            raw.events.push(egui::Event::PointerButton { pos: pos2(-1.0, -1.0), button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
            raw.events.push(egui::Event::PointerGone);
        }
    }

    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        self.desktop.close();
        let _ = self.settings.save(&settings::config_file());
        self.download = None;
        if let Some(saving) = self.saving.take() {
            let _ = saving.recv_timeout(Duration::from_secs(20));
        }
        // Leaving in the middle of work on the GPU can upset its driver.
        if self.run.is_some() {
            self.worker.stop();
            let since = Instant::now();
            while since.elapsed() < Duration::from_secs(4) {
                if matches!(self.worker.note(), Some((_, Note::Stopped | Note::Saved { .. } | Note::Failed(_)))) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
