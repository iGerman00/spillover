//! The thread that splits songs, and what it says about them.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use spillover_engine::{Audio, Error, Event, Look, Model, Options, Quality, Splitter, Stem, decode, dsp, folder_name, wav};
use spillover_models as models;

use crate::bank::{Bank, Filler, peaks};
use crate::lanes::{self, LaneSpec};
use crate::settings::Place;

/// The model leaves memory after this long without work.
const IDLE: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct Order {
    pub id: usize,
    pub song: PathBuf,
    pub model: Model,
    pub quality: Quality,
    pub place: Place,
    /// Whether anyone watches the lamps.
    pub lamps: bool,
    pub turns: Option<bool>,
    pub output: PathBuf,
}

pub enum Note {
    /// The model is on its way into memory.
    Loading,
    /// The song is read; its stems will appear in the bank.
    Opened { bank: Arc<Bank>, peaks: Vec<f32>, device: String },
    Chunk { index: usize, count: usize, start: i64, len: usize, mix: Look },
    Heard,
    Look { looks: Vec<Look>, step: usize, steps: usize },
    /// Peaks of the next stretch of all stems, and of what is known beyond it.
    Settled { start: usize, frames: usize, peaks: Vec<Vec<f32>>, ahead: usize, draft: Vec<Vec<f32>> },
    Saved { folder: PathBuf },
    /// A finished song, back from its files, with the stems those files hold.
    Reopened { bank: Arc<Bank>, peaks: Vec<f32>, stems: Vec<Vec<f32>>, lanes: Vec<LaneSpec> },
    Failed(String),
    Stopped,
}

pub type Wake = Arc<dyn Fn() + Send + Sync>;

pub struct Worker {
    orders: Sender<Order>,
    notes: Receiver<(usize, Note)>,
    say: Sender<(usize, Note)>,
    /// Raised to end the song being split.
    stop: Arc<Mutex<Arc<AtomicBool>>>,
    wake: Wake,
}

impl Worker {
    pub fn new(wake: Wake) -> Self {
        let (orders, inbox) = channel();
        let (say, notes) = channel();
        let stop = Arc::new(Mutex::new(Arc::new(AtomicBool::new(false))));
        let (tell, flag, w) = (say.clone(), stop.clone(), wake.clone());
        std::thread::Builder::new().name("splitter".into()).spawn(move || run(&inbox, &tell, &flag, &w)).expect("the system can start threads");
        Self { orders, notes, say, stop, wake }
    }

    pub fn split(&self, order: Order) {
        // A fresh flag, so an old wish to stop does not reach the new song.
        *self.stop.lock().unwrap_or_else(|e| e.into_inner()) = Arc::default();
        let _ = self.orders.send(order);
    }

    pub fn stop(&self) {
        self.stop.lock().unwrap_or_else(|e| e.into_inner()).store(true, Relaxed);
    }

    pub fn note(&self) -> Option<(usize, Note)> {
        self.notes.try_recv().ok()
    }

    /// Reads the stems of a finished song back in.
    pub fn reopen(&self, id: usize, song: PathBuf, folder: PathBuf) {
        let (say, wake) = (self.say.clone(), self.wake.clone());
        std::thread::spawn(move || {
            let note = reopen(&song, &folder).unwrap_or_else(|e| Note::Failed(e.to_string()));
            let _ = say.send((id, note));
            wake();
        });
    }
}

fn run(inbox: &Receiver<Order>, say: &Sender<(usize, Note)>, stop: &Mutex<Arc<AtomicBool>>, wake: &Wake) {
    let mut loaded: Option<Loaded> = None;
    loop {
        let order = match inbox.recv_timeout(IDLE) {
            Ok(o) => o,
            Err(RecvTimeoutError::Timeout) => {
                loaded = None;
                match inbox.recv() {
                    Ok(o) => o,
                    Err(_) => return,
                }
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let flag = stop.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let tell = |note| {
            let _ = say.send((order.id, note));
            wake();
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(&order, &mut loaded, &flag, &tell)));
        tell(match result {
            Ok(Ok(folder)) => Note::Saved { folder },
            Ok(Err(Error::Stopped)) => Note::Stopped,
            Ok(Err(e)) => {
                if matches!(e, Error::Gpu(_)) {
                    // Whatever upset the GPU, start afresh next time.
                    loaded = None;
                }
                Note::Failed(e.to_string())
            }
            Err(_) => {
                loaded = None;
                Note::Failed("Something went wrong inside Spillover".into())
            }
        });
    }
}

pub(crate) fn at_bank_rate(a: &Audio) -> [Vec<f32>; 2] {
    a.channels.each_ref().map(|c| dsp::resample(c, a.rate, Bank::RATE, dsp::FINE))
}

/// A splitter, and what it was loaded for.
type Loaded = ((Model, Place, Option<bool>, Vec<PathBuf>), Splitter);

fn split(order: &Order, loaded: &mut Option<Loaded>, stop: &AtomicBool, tell: &dyn Fn(Note)) -> Result<PathBuf, Error> {
    let stopped = || stop.load(Relaxed);
    let song = decode(&order.song)?;
    if song.is_empty() {
        return Err(Error::Empty);
    }
    let kind = (order.model, order.place.clone(), order.turns, models::folders());
    if loaded.as_ref().is_none_or(|(k, _)| *k != kind) {
        tell(Note::Loading);
        // Free the old one first: both may not fit.
        *loaded = None;
        let options = Options { model: order.model, device: order.place.0, gpu: order.place.1.clone(), stems: Stem::ALL.to_vec(), turns: order.turns };
        let splitter = Splitter::load(&kind.3, &options)?;
        *loaded = Some((kind, splitter));
    }
    let (_, splitter) = loaded.as_mut().expect("just loaded");
    if stopped() {
        return Err(Error::Stopped);
    }
    let own = at_bank_rate(&song);
    let bank = Arc::new(Bank::new(&own, Stem::ALL.len()));
    let device = match &splitter.trouble {
        Some(e) => format!("{}, as the GPU failed: {}", splitter.device, e.split_whitespace().collect::<Vec<_>>().join(" ")),
        None => splitter.device.clone(),
    };
    tell(Note::Opened { bank: bank.clone(), peaks: peaks(&own), device });
    drop(own);
    let mut filler = Filler::new(bank);
    let mut hear = |event| {
        tell(match event {
            Event::Chunk { index, count, start, len, mix } => Note::Chunk { index, count, start, len, mix },
            Event::Heard => Note::Heard,
            Event::Look { looks, step, steps, .. } => Note::Look { looks, step, steps },
            Event::Done { start, stems, ahead } => {
                let (sure, draft) = (in_order(&stems), in_order(&ahead));
                filler.push(sure.iter().copied());
                let ahead_peaks = draft.iter().map(|s| peaks(s)).collect();
                Note::Settled { start, frames: sure[0][0].len(), peaks: sure.iter().map(|s| peaks(s)).collect(), ahead: draft[0][0].len(), draft: ahead_peaks }
            }
        });
    };
    let stems = splitter.split(&song, order.quality, order.lamps, &mut hear, &stopped)?;
    let folder = make_folder(&order.output, &folder_name(&order.song, order.model, order.quality))?;
    for (stem, sound) in &stems {
        wav::save(&stem_file(&folder, *stem), sound, song.rate)?;
    }
    Ok(folder)
}

fn in_order(stems: &[(Stem, [Vec<f32>; 2])]) -> [&[Vec<f32>; 2]; 4] {
    Stem::ALL.map(|stem| stems.iter().find(|(s, _)| *s == stem).map(|(_, s)| s).expect("all stems were asked for"))
}

pub fn stem_file(folder: &Path, stem: Stem) -> PathBuf {
    folder.join(stem.name()).with_extension("wav")
}

/// A new folder. Stems from an earlier run stay as they are.
fn make_folder(output: &Path, name: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(output)?;
    for n in 1.. {
        let folder = output.join(if n == 1 { name.to_string() } else { format!("{name} {n}") });
        match std::fs::create_dir(&folder) {
            Ok(()) => return Ok(folder),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 1000 => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!("the loop returns")
}

/// Which stems a finished folder holds: the piano split when both of its halves are there.
pub fn saved_lanes(folder: &Path) -> Vec<LaneSpec> {
    let split = lanes::piano();
    if split.iter().all(|lane| lane.path(folder).is_file()) { split } else { lanes::standard() }
}

/// A finished song read back from its folder.
pub(crate) struct Reread {
    pub bank: Arc<Bank>,
    pub peaks: Vec<f32>,
    /// Peaks of each stem, in the order of `lanes`.
    pub stems: Vec<Vec<f32>>,
    pub lanes: Vec<LaneSpec>,
}

fn reopen(song: &Path, folder: &Path) -> Result<Note, Error> {
    let Reread { bank, peaks, stems, lanes } = load_bank(song, folder)?;
    Ok(Note::Reopened { bank, peaks, stems, lanes })
}

/// Reads a finished song and the stems its folder holds into a bank of their own.
pub(crate) fn load_bank(song: &Path, folder: &Path) -> Result<Reread, Error> {
    let lanes = saved_lanes(folder);
    let read = |path: &Path| Ok::<_, Error>(at_bank_rate(&decode(path)?));
    // All of them at once, as someone is waiting.
    let (own, stems) = std::thread::scope(|s| {
        let song = s.spawn(|| read(song));
        let stems: Vec<_> = lanes.iter().map(|lane| s.spawn(move || read(&lane.path(folder)))).collect();
        let lost = |_| Err(Error::Decode("its reader gave up".into()));
        let stems = stems.into_iter().map(|t| t.join().unwrap_or_else(lost)).collect::<Vec<Result<_, Error>>>();
        (song.join().unwrap_or_else(lost), stems)
    });
    let own = own?;
    let mut stems = stems.into_iter().collect::<Result<Vec<_>, Error>>()?;
    for s in &mut stems {
        s.iter_mut().for_each(|c| c.resize(own[0].len(), 0.0));
    }
    let bank = Arc::new(Bank::new(&own, stems.len()));
    bank.fill(&stems);
    let stem_peaks = stems.iter().map(peaks).collect();
    Ok(Reread { bank, peaks: peaks(&own), stems: stem_peaks, lanes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earlier_stems_are_never_overwritten() {
        let out = std::env::temp_dir().join(format!("spillover-folders-{}", std::process::id()));
        let name = folder_name(Path::new("/music/My song...mp3"), Model::Small, Quality::Medium);
        assert_eq!(make_folder(&out, &name).unwrap(), out.join("My song.. (Small, high)"));
        assert_eq!(make_folder(&out, &name).unwrap(), out.join("My song.. (Small, high) 2"));
        std::fs::remove_dir_all(out).unwrap();
    }

    #[test]
    fn a_folder_reopens_in_the_layout_its_files_make() {
        let out = std::env::temp_dir().join(format!("spillover-reopen-{}", std::process::id()));
        std::fs::create_dir_all(&out).unwrap();
        let touch = |lane: &LaneSpec| std::fs::write(lane.path(&out), b"wav").unwrap();
        let four = lanes::standard();
        four.iter().for_each(touch);
        assert_eq!(saved_lanes(&out), four);
        // Half a split is not a split.
        touch(&lanes::piano()[3]);
        assert_eq!(saved_lanes(&out), four);
        touch(&lanes::piano()[4]);
        assert_eq!(saved_lanes(&out), lanes::piano());
        // Even with other.wav still there, a split folder opens in five lanes.
        assert_eq!(saved_lanes(&out).iter().map(|l| l.file).collect::<Vec<_>>(), ["vocals", "drums", "bass", "piano", "rest"]);
        std::fs::remove_dir_all(out).unwrap();
    }
}
