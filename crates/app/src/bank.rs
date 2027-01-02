//! The sound of one song and its stems, readable while it is still being filled.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Release};

use crate::lanes::MAX_STEMS;

/// Frames per block.
const BLOCK: usize = 8192;
/// Stems may briefly be louder than a file can hold; this leaves room for them.
const SCALE: f32 = 16_384.0;

type Block = OnceLock<Box<[[i16; 2]]>>;

/// One recording at [`Bank::RATE`], filled from the start on.
struct Tape {
    blocks: Vec<Block>,
}

impl Tape {
    fn new(frames: usize) -> Self {
        Self { blocks: (0..frames.div_ceil(BLOCK)).map(|_| OnceLock::new()).collect() }
    }

    fn at(&self, frame: usize) -> [f32; 2] {
        self.blocks
            .get(frame / BLOCK)
            .and_then(|b| b.get())
            .and_then(|b| b.get(frame % BLOCK))
            .map_or([0.0; 2], |s| s.map(|v| v as f32 / SCALE))
    }
}

pub struct Bank {
    song: Tape,
    stems: Vec<Tape>,
    frames: usize,
    /// Frames for which every stem is there.
    ready: AtomicU64,
}

impl Bank {
    pub const RATE: u32 = spillover_engine::model::RATE;

    /// A bank with the song itself, and room for `stems` stems that are not filled yet.
    pub fn new(song: &[Vec<f32>; 2], stems: usize) -> Self {
        assert!((1..=MAX_STEMS).contains(&stems), "a song has one to {MAX_STEMS} stems, not {stems}");
        let frames = song[0].len();
        let bank = Self {
            song: Tape::new(frames),
            stems: (0..stems).map(|_| Tape::new(frames)).collect(),
            frames,
            ready: AtomicU64::new(0),
        };
        for (i, block) in bank.song.blocks.iter().enumerate() {
            let range = i * BLOCK..((i + 1) * BLOCK).min(frames);
            let _ = block.set(pack(&song[0][range.clone()], &song[1][range]));
        }
        bank
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// How many stems the bank has room for.
    pub fn stems(&self) -> usize {
        self.stems.len()
    }

    /// Bytes it takes in memory once it is full.
    pub fn size(&self) -> usize {
        self.frames * size_of::<[i16; 2]>() * (1 + self.stems.len())
    }

    pub fn ready(&self) -> usize {
        self.ready.load(Acquire) as usize
    }

    pub fn song(&self, frame: usize) -> [f32; 2] {
        self.song.at(frame)
    }

    pub fn stem(&self, stem: usize, frame: usize) -> [f32; 2] {
        self.stems.get(stem).map_or([0.0; 2], |tape| tape.at(frame))
    }

    /// Fills every stem at once from finished recordings, each at least as long as the song.
    /// For banks that are handed out only once they are whole.
    pub fn fill(&self, stems: &[[Vec<f32>; 2]]) {
        assert_eq!(stems.len(), self.stems.len(), "one recording per stem");
        for (tape, sound) in self.stems.iter().zip(stems) {
            assert!(sound[0].len() >= self.frames && sound[1].len() >= self.frames, "a stem is shorter than its song");
            for (i, block) in tape.blocks.iter().enumerate() {
                let range = i * BLOCK..((i + 1) * BLOCK).min(self.frames);
                let _ = block.set(pack(&sound[0][range.clone()], &sound[1][range]));
            }
        }
        self.ready.store(self.frames as u64, Release);
    }
}

fn pack(left: &[f32], right: &[f32]) -> Box<[[i16; 2]]> {
    left.iter().zip(right).map(|(l, r)| [*l, *r].map(|v| (v * SCALE).round() as i16)).collect()
}

/// Fills a bank from stretches of any length that follow each other.
pub struct Filler {
    bank: std::sync::Arc<Bank>,
    waiting: Vec<[Vec<f32>; 2]>,
    block: usize,
}

impl Filler {
    pub fn new(bank: std::sync::Arc<Bank>) -> Self {
        let count = bank.stems.len();
        Self { bank, waiting: (0..count).map(|_| Default::default()).collect(), block: 0 }
    }

    /// The next stretch of every stem, all equally long.
    pub fn push<'a>(&mut self, stems: impl ExactSizeIterator<Item = &'a [Vec<f32>; 2]>) {
        assert_eq!(stems.len(), self.waiting.len(), "one stretch per stem");
        for (waiting, new) in self.waiting.iter_mut().zip(stems) {
            for (w, n) in waiting.iter_mut().zip(new) {
                w.extend_from_slice(n);
            }
        }
        while self.block * BLOCK < self.bank.frames {
            let size = BLOCK.min(self.bank.frames - self.block * BLOCK);
            if self.waiting.iter().flatten().any(|w| w.len() < size) {
                return;
            }
            for (tape, waiting) in self.bank.stems.iter().zip(&mut self.waiting) {
                let _ = tape.blocks[self.block].set(pack(&waiting[0][..size], &waiting[1][..size]));
                waiting.iter_mut().for_each(|w| drop(w.drain(..size)));
            }
            self.block += 1;
            self.bank.ready.store((self.block * BLOCK).min(self.bank.frames) as u64, Release);
        }
    }
}

/// Loudest sample in every hundredth of a second.
pub const PEAK: usize = Bank::RATE as usize / 100;

pub fn peaks(sound: &[Vec<f32>; 2]) -> Vec<f32> {
    let loudest = |c: &[f32]| c.iter().fold(0f32, |m, x| m.max(x.abs()));
    sound[0].chunks(PEAK).zip(sound[1].chunks(PEAK)).map(|(l, r)| loudest(l).max(loudest(r))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn ramp(frames: usize, k: f32) -> [Vec<f32>; 2] {
        let c: Vec<f32> = (0..frames).map(|i| k * i as f32 / frames as f32).collect();
        [c.clone(), c]
    }

    #[test]
    fn uneven_stretches_come_back_in_place() {
        let frames = BLOCK * 2 + 777;
        let bank = Arc::new(Bank::new(&ramp(frames, 1.0), 4));
        assert_eq!(bank.stems(), 4);
        assert_eq!(bank.size(), frames * size_of::<[i16; 2]>() * 5);
        let stems = [ramp(frames, 0.1), ramp(frames, 0.2), ramp(frames, 0.3), ramp(frames, 0.4)];
        let mut filler = Filler::new(bank.clone());
        let mut at = 0;
        for size in [100, BLOCK, 5000, frames] {
            let end = (at + size).min(frames);
            let part = stems.each_ref().map(|s| s.each_ref().map(|c| c[at..end].to_vec()));
            filler.push(part.iter());
            assert!(bank.ready() <= end);
            at = end;
        }
        assert_eq!(bank.ready(), frames);
        for i in [0, BLOCK - 1, BLOCK, frames - 1] {
            assert!((bank.song(i)[0] - i as f32 / frames as f32).abs() < 1e-4);
            assert!((bank.stem(3, i)[1] - 0.4 * i as f32 / frames as f32).abs() < 1e-4);
        }
        assert_eq!(bank.stem(0, frames), [0.0; 2]);
        assert_eq!(bank.stem(4, 0), [0.0; 2]);
    }

    #[test]
    fn five_stems_fill_and_come_back_whole() {
        let frames = BLOCK + 5;
        let mixes = [0.1, 0.2, 0.3, 0.4, 0.5];
        let stems: Vec<_> = mixes.iter().map(|k| ramp(frames, *k)).collect();
        let bank = Arc::new(Bank::new(&ramp(frames, 1.0), 5));
        assert_eq!(bank.stems(), 5);
        assert_eq!(bank.size(), frames * size_of::<[i16; 2]>() * 6);
        let mut filler = Filler::new(bank.clone());
        for range in [0..100, 100..frames] {
            let part: Vec<[Vec<f32>; 2]> = stems.iter().map(|s| s.each_ref().map(|c| c[range.clone()].to_vec())).collect();
            filler.push(part.iter());
        }
        assert_eq!(bank.ready(), frames);
        for (stem, k) in mixes.iter().enumerate() {
            for i in [0, 99, 100, BLOCK - 1, BLOCK, frames - 1] {
                assert!((bank.stem(stem, i)[0] - k * i as f32 / frames as f32).abs() < 1e-4, "stem {stem} at {i}");
            }
        }
        // A whole song can be put in at once, and nothing lies past its stems.
        let done = Arc::new(Bank::new(&ramp(frames, 1.0), 5));
        done.fill(&stems);
        assert_eq!(done.ready(), frames);
        for stem in 0..5 {
            assert_eq!(done.stem(stem, frames - 1)[0], bank.stem(stem, frames - 1)[0]);
        }
        assert_eq!(done.stem(5, 0), [0.0; 2]);
        assert_eq!(done.stem(0, frames), [0.0; 2]);
    }

    #[test]
    fn banks_hold_up_to_the_most_stems() {
        let frames = 100;
        let bank = Bank::new(&ramp(frames, 1.0), MAX_STEMS);
        assert_eq!(bank.stems(), MAX_STEMS);
        assert_eq!(bank.size(), frames * size_of::<[i16; 2]>() * (1 + MAX_STEMS));
    }

    #[test]
    #[should_panic(expected = "a song has one to 8 stems")]
    fn empty_banks_are_refused() {
        let _ = Bank::new(&ramp(100, 1.0), 0);
    }

    #[test]
    #[should_panic(expected = "a song has one to 8 stems")]
    fn banks_beyond_the_limit_are_refused() {
        let _ = Bank::new(&ramp(100, 1.0), MAX_STEMS + 1);
    }
}
