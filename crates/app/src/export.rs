//! Saves the mix as it is heard: the stems of a song, each as loud as its fader says.

use std::fs::File;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use flacenc::component::BitRepr;
use flacenc::error::Verify;
use mp3lame_encoder::{Bitrate, Builder, DualPcm, FlushGap, Quality};
use spillover_engine::{Error, decode, dsp, wav};

use crate::lanes::LaneSpec;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Format {
    Wav,
    Flac,
    Mp3,
}

impl Format {
    pub const ALL: [Self; 3] = [Self::Wav, Self::Flac, Self::Mp3];

    pub fn name(self) -> &'static str {
        match self {
            Self::Wav => "WAV",
            Self::Flac => "FLAC",
            Self::Mp3 => "MP3",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Self::Wav => "32-bit float, like the stems",
            Self::Flac => "24-bit",
            Self::Mp3 => "320 kbit/s",
        }
    }
}

/// One stem of a mix: what it is called, where its sound is, and how loud it is.
#[derive(Debug, Clone, PartialEq)]
pub struct MixStem {
    pub label: String,
    pub path: PathBuf,
    pub gain: f32,
}

impl MixStem {
    pub fn new(lane: &LaneSpec, folder: &Path, gain: f32) -> Self {
        Self { label: lane.label.to_lowercase(), path: lane.path(folder), gain }
    }
}

/// A mix to be saved.
pub struct Mix {
    pub folder: PathBuf,
    pub stems: Vec<MixStem>,
    pub format: Format,
}

/// What to call a song with some stems left out.
pub fn title(song: &str, stems: &[MixStem]) -> String {
    let names = |on: bool| stems.iter().filter(|s| (s.gain > 0.0) == on).map(|s| s.label.to_lowercase()).collect::<Vec<_>>();
    let (heard, silent) = (names(true), names(false));
    match silent.as_slice() {
        [] => format!("{song} (mix)"),
        [one] if one == "vocals" => format!("{song} (instrumental)"),
        [one] => format!("{song} (no {one})"),
        _ => format!("{song} ({})", heard.join(", ")),
    }
}

/// `path` with the ending of its format. Never another file that is there already, as
/// nobody was asked about that one.
fn ending(path: &Path, format: Format) -> PathBuf {
    let right = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(format.extension()));
    if right(path) {
        return path.into();
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let numbered = |n: usize| path.with_file_name(if n == 1 { format!("{name}.{}", format.extension()) } else { format!("{name} {n}.{}", format.extension()) });
    (1..).map(numbered).find(|p| !p.exists()).expect("some number is free")
}

/// Mixes and writes. Gives back where to, and by how many decibels it had to be turned
/// down to fit into the format.
pub fn save(mix: &Mix, path: &Path) -> Result<(PathBuf, f32), Error> {
    let path = ending(path, mix.format);
    let (mut sound, rate) = blend(mix)?;
    let mut down = 0.0;
    let peak = sound.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    if mix.format != Format::Wav && peak > 1.0 {
        sound.iter_mut().flatten().for_each(|v| *v /= peak);
        down = 20.0 * peak.log10();
    }
    // Written beside the target, then swapped in, so that no half a file is left.
    let part = path.with_file_name(format!("{}.part", path.file_name().unwrap_or_default().to_string_lossy()));
    let written = match mix.format {
        Format::Wav => wav::save(&part, &sound, rate).map_err(Error::Io),
        Format::Flac => flac(&sound, rate).and_then(|bytes| Ok(std::fs::write(&part, bytes)?)),
        Format::Mp3 => mp3(&part, &sound, rate),
    };
    let done = written.and_then(|()| Ok(std::fs::rename(&part, &path)?));
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done.map(|()| (path, down))
}

fn blend(mix: &Mix) -> Result<([Vec<f32>; 2], u32), Error> {
    let mut sum: [Vec<f32>; 2] = Default::default();
    let mut rate = 0;
    for stem in &mix.stems {
        if stem.gain == 0.0 {
            continue;
        }
        let sound = decode(&stem.path)?;
        rate = sound.rate;
        for (sum, new) in sum.iter_mut().zip(&sound.channels) {
            sum.resize(sum.len().max(new.len()), 0.0);
            sum.iter_mut().zip(new).for_each(|(s, n)| *s += n * stem.gain);
        }
    }
    if sum[0].is_empty() { Err(Error::Empty) } else { Ok((sum, rate)) }
}

fn flac(sound: &[Vec<f32>; 2], rate: u32) -> Result<Vec<u8>, Error> {
    const BITS: usize = 24;
    let bad = |e: String| Error::Io(std::io::Error::other(e));
    let whole = |v: f32| ((v as f64 * (1 << 23) as f64).round() as i32).clamp(-(1 << 23), (1 << 23) - 1);
    let samples: Vec<i32> = sound[0].iter().zip(&sound[1]).flat_map(|(l, r)| [whole(*l), whole(*r)]).collect();
    let config = flacenc::config::Encoder::default().into_verified().map_err(|(_, e)| bad(e.to_string()))?;
    let source = flacenc::source::MemSource::from_samples(&samples, 2, BITS, rate as usize);
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size).map_err(|e| bad(e.to_string()))?;
    // It counts the shorter last block, which by the format does not count. Some readers mind.
    stream.stream_info_mut().set_block_sizes(config.block_size, config.block_size).map_err(|e| bad(e.to_string()))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream.write(&mut sink).map_err(|e| bad(e.to_string()))?;
    Ok(sink.into_inner())
}

/// The nearest rate an MP3 can have.
fn mp3_rate(rate: u32) -> u32 {
    match rate {
        8000 | 11_025 | 12_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000 => rate,
        r if r % 11_025 == 0 => 44_100,
        _ => 48_000,
    }
}

fn mp3(path: &Path, sound: &[Vec<f32>; 2], rate: u32) -> Result<(), Error> {
    let bad = |e: String| Error::Io(std::io::Error::other(e));
    let to = mp3_rate(rate);
    let sound = sound.each_ref().map(|c| dsp::resample(c, rate, to, dsp::FINE));
    let builder = Builder::new().ok_or_else(|| bad("there is not enough memory".into()))?;
    let set = || builder.with_num_channels(2)?.with_sample_rate(to)?.with_brate(Bitrate::Kbps320)?.with_quality(Quality::NearBest)?.with_to_write_vbr_tag(true)?.build();
    let mut encoder = set().map_err(|e| bad(e.to_string()))?;
    let mut file = File::create(path)?;
    let mut bytes = Vec::new();
    const PIECE: usize = 1 << 16;
    for (left, right) in sound[0].chunks(PIECE).zip(sound[1].chunks(PIECE)) {
        bytes.clear();
        // As much as LAME may need, by its manual.
        bytes.reserve(PIECE * 5 / 4 + 7200);
        encoder.encode_to_vec(DualPcm { left, right }, &mut bytes).map_err(|e| bad(e.to_string()))?;
        file.write_all(&bytes)?;
    }
    bytes.clear();
    bytes.reserve(7200);
    encoder.flush_to_vec::<FlushGap>(&mut bytes).map_err(|e| bad(e.to_string()))?;
    file.write_all(&bytes)?;
    // The first frame was left free for the exact length, which is only known now.
    bytes.clear();
    bytes.reserve(encoder.lame_tag_size());
    if encoder.lame_tag_encode_to_vec(&mut bytes).is_some() {
        file.rewind()?;
        file.write_all(&bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes;
    use std::f32::consts::TAU;

    const RATE: u32 = 44_100;

    fn tone(hertz: f32, loud: f32) -> [Vec<f32>; 2] {
        let c: Vec<f32> = (0..RATE * 2).map(|i| loud * (TAU * hertz * i as f32 / RATE as f32).sin()).collect();
        [c.clone(), c.iter().map(|v| -v).collect()]
    }

    fn mixer(lanes: &[LaneSpec], folder: &Path, gains: &[f32], format: Format) -> Mix {
        let stems = lanes.iter().zip(gains).map(|(lane, gain)| MixStem::new(lane, folder, *gain)).collect();
        Mix { folder: folder.into(), stems, format }
    }

    fn titled(lanes: &[LaneSpec], gains: &[f32]) -> String {
        title("S", &mixer(lanes, Path::new(""), gains, Format::Wav).stems)
    }

    #[test]
    fn mixes_come_back_as_they_were_heard() {
        let folder = std::env::temp_dir().join(format!("spillover-mix-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let four = lanes::standard();
        let stems = [tone(300.0, 0.4), tone(500.0, 0.4), tone(700.0, 0.9), tone(900.0, 0.9)];
        for (lane, sound) in four.iter().zip(&stems) {
            wav::save(&lane.path(&folder), sound, RATE).unwrap();
        }
        for format in Format::ALL {
            for (gains, loud) in [([0.0, 1.0, 0.5, 0.0], false), ([0.0, 0.0, 1.0, 1.0], true)] {
                let mix = mixer(&four, &folder, &gains, format);
                let (path, down) = save(&mix, &folder.join("My song v1.2")).unwrap();
                assert_eq!(path.extension().unwrap(), format.extension());
                assert_eq!(down > 0.0, loud && format != Format::Wav);
                let back = decode(&path).unwrap();
                assert_eq!((back.rate, back.len()), (RATE, stems[0][0].len()), "{format:?}");
                let scale = 10f32.powf(-down / 20.0);
                let near = if format == Format::Mp3 { 0.01 } else { 1e-6 };
                for i in 5000..80_000 {
                    for c in 0..2 {
                        let want = scale * (0..4).map(|s| gains[s] * stems[s][c][i]).sum::<f32>();
                        assert!((back.channels[c][i] - want).abs() < near, "{format:?} {i}: {} {want}", back.channels[c][i]);
                    }
                }
            }
        }
        // Nothing was replaced, and nothing half done is left.
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 4 + 6);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn five_stems_are_all_that_a_piano_mix_contains() {
        let folder = std::env::temp_dir().join(format!("spillover-piano-mix-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let five = lanes::piano();
        let stems = [tone(300.0, 0.1), tone(500.0, 0.1), tone(600.0, 0.1), tone(700.0, 0.2), tone(800.0, 0.05)];
        for (lane, sound) in five.iter().zip(&stems) {
            wav::save(&lane.path(&folder), sound, RATE).unwrap();
        }
        // Other is not part of a split song: a stray other.wav must not be mixed in.
        wav::save(&folder.join("other.wav"), &tone(900.0, 0.5), RATE).unwrap();
        let gains = [0.0, 0.0, 0.0, 1.0, 1.0];
        let mix = mixer(&five, &folder, &gains, Format::Wav);
        assert_eq!(title("Split song", &mix.stems), "Split song (piano, rest)");
        let (path, down) = save(&mix, &folder.join("Split song")).unwrap();
        assert_eq!(name(&path), "Split song.wav");
        assert_eq!(down, 0.0);
        let back = decode(&path).unwrap();
        assert_eq!((back.rate, back.len()), (RATE, stems[0][0].len()));
        for i in 5000..80_000 {
            for c in 0..2 {
                let want = stems[3][c][i] + stems[4][c][i];
                assert!((back.channels[c][i] - want).abs() < 1e-6, "{i}: {} {want}", back.channels[c][i]);
            }
        }
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 6 + 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    fn name(path: &Path) -> String {
        path.file_name().unwrap().to_string_lossy().into_owned()
    }

    #[test]
    fn titles_say_what_is_left() {
        let four = lanes::standard();
        let all = [([1.0, 1.0, 1.0, 1.0], "S (mix)"), ([0.0, 1.0, 0.2, 1.0], "S (instrumental)"), ([1.0, 0.0, 1.0, 1.0], "S (no drums)"), ([1.0, 0.0, 1.0, 0.0], "S (vocals, bass)")];
        for (gains, name) in all {
            assert_eq!(titled(&four, &gains), name);
        }
        let five = lanes::piano();
        let split = [
            ([1.0, 1.0, 1.0, 1.0, 1.0], "S (mix)"),
            ([0.0, 1.0, 1.0, 1.0, 1.0], "S (instrumental)"),
            ([0.0, 0.0, 0.0, 1.0, 0.0], "S (piano)"),
            ([1.0, 1.0, 1.0, 0.0, 1.0], "S (no piano)"),
            ([1.0, 0.0, 0.0, 1.0, 0.0], "S (vocals, piano)"),
            ([1.0, 1.0, 1.0, 0.0, 0.0], "S (vocals, drums, bass)"),
            ([1.0, 1.0, 1.0, 1.0, 0.0], "S (no rest)"),
            ([0.5, 0.0, 0.0, 0.0, 0.5], "S (vocals, rest)"),
        ];
        for (gains, name) in split {
            assert_eq!(titled(&five, &gains), name);
        }
    }
}
