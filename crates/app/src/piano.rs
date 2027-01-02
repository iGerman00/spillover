//! Splits the Other stem into Piano and the rest with an outside `audio-separator` program.
//! Everything slow happens on a thread of its own; the interface hears back through a channel.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

use spillover_engine::{Audio, decode, dsp, wav};

use crate::bank::Bank;
use crate::job::{self, Reread};

/// Where the separator writes while it works. Removed however the split ends.
const SCRATCH: &str = ".piano_split_tmp";
/// No console window flashes up on Windows.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// What one split needs to know.
pub struct Request {
    pub id: usize,
    pub song: PathBuf,
    pub folder: PathBuf,
    pub command: String,
    pub model: String,
}

/// How a split ended.
pub enum Outcome {
    /// The song, whole again, with its five stems in `folder`.
    Done { folder: PathBuf, bank: Arc<Bank>, peaks: Vec<f32>, stems: Vec<Vec<f32>> },
    Failed(String),
}

/// Starts a split on a thread of its own. The outcome comes back through the receiver.
pub fn start(request: Request, wake: impl Fn() + Send + Sync + 'static) -> Receiver<(usize, Outcome)> {
    let (tell, hear) = channel();
    let id = request.id;
    std::thread::Builder::new()
        .name("piano".into())
        .spawn(move || {
            let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(&request))) {
                Ok(Ok(Reread { bank, peaks, stems, .. })) => Outcome::Done { folder: request.folder.clone(), bank, peaks, stems },
                Ok(Err(e)) => Outcome::Failed(e),
                Err(_) => Outcome::Failed("Something went wrong while splitting the piano".into()),
            };
            let _ = tell.send((id, outcome));
            wake();
        })
        .expect("the system can start threads");
    hear
}

/// The separator's scratch folder, which takes itself away.
struct Scratch(PathBuf);

impl Scratch {
    fn make(folder: &Path) -> std::io::Result<Self> {
        let scratch = Self(folder.join(SCRATCH));
        if scratch.0.exists() {
            fs::remove_dir_all(&scratch.0)?;
        }
        fs::create_dir_all(&scratch.0)?;
        Ok(scratch)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// What the separator wrote that matters.
#[derive(Debug, PartialEq)]
struct Outputs {
    piano: String,
    residual: Option<String>,
}

fn is_wav(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"))
}

fn tidy(raw: &str) -> String {
    raw.to_lowercase().replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The stem tags a name carries, written in parentheses, tidied for comparison.
fn tags(name: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = name;
    while let Some(start) = rest.find('(') {
        let after = &rest[start + 1..];
        let Some(end) = after.find(')') else { break };
        found.push(tidy(&after[..end]));
        rest = &after[end + 1..];
    }
    found
}

/// Which of the separator's files is the piano and which, if any, is the rest of the Other
/// stem. Parenthesized stem tags decide when there are any, so a model whose own name holds
/// "piano" cannot turn its other outputs into piano; otherwise the whole name is judged.
fn classify(files: &[String]) -> Result<Outputs, String> {
    let mut wavs: Vec<&String> = files.iter().filter(|f| is_wav(f)).collect();
    wavs.sort();
    let named: Vec<(&String, Vec<String>)> = wavs.iter().map(|f| (*f, tags(f))).collect();
    let tagged = named.iter().any(|(_, t)| !t.is_empty());
    let (mut piano, mut residual) = (Vec::new(), Vec::new());
    if tagged {
        for (file, names) in &named {
            let has = |wanted: &str| names.iter().any(|n| n == wanted);
            if has("piano") {
                piano.push(*file);
            } else if has("no piano") || has("instrumental") {
                residual.push(*file);
            }
        }
    } else {
        for file in &wavs {
            let lower = file.to_lowercase();
            let without = ["no piano", "no_piano", "instrumental"].iter().any(|n| lower.contains(n));
            if lower.contains("piano") && !without {
                piano.push(*file);
            } else if without {
                residual.push(*file);
            }
        }
    }
    if piano.is_empty() {
        let wrote = if wavs.is_empty() { "nothing".to_string() } else { wavs.iter().map(|f| f.as_str()).collect::<Vec<_>>().join(", ") };
        return Err(format!("No piano stem was found. The separator wrote: {wrote}"));
    }
    if piano.len() > 1 {
        let names = piano.iter().map(|f| f.as_str()).collect::<Vec<_>>().join(", ");
        return Err(format!("More than one piano stem was found: {names}"));
    }
    Ok(Outputs { piano: piano[0].clone(), residual: residual.first().map(|f| (*f).clone()) })
}

/// What is left of `other` when `piano` is taken out of it. The rest is as long as the other
/// stem: piano that ends early counts as silence, and piano past its end is let go.
fn subtract(other: &Audio, piano: &Audio) -> [Vec<f32>; 2] {
    let mut rest = other.channels.clone();
    let resampled = (piano.rate != other.rate).then(|| piano.channels.each_ref().map(|c| dsp::resample(c, piano.rate, other.rate, dsp::FINE)));
    for (c, rest) in rest.iter_mut().enumerate() {
        let taken: &[f32] = resampled.as_ref().map_or(&piano.channels[c], |r| &r[c]);
        for (r, p) in rest.iter_mut().zip(taken) {
            *r -= p;
        }
    }
    rest
}

fn part(path: &Path) -> PathBuf {
    path.with_file_name(format!("{}.part", path.file_name().unwrap_or_default().to_string_lossy()))
}

/// Puts piano.wav and rest.wav into the song folder, each written whole beside its name and
/// then moved into place. other.wav is only ever read.
fn install(folder: &Path, scratch: &Path, outputs: &Outputs) -> Result<(), String> {
    let piano_dst = folder.join("piano.wav");
    let rest_dst = folder.join("rest.wav");
    let (piano_part, rest_part) = (part(&piano_dst), part(&rest_dst));
    let prepared = (|| -> Result<(), String> {
        fs::copy(scratch.join(&outputs.piano), &piano_part).map_err(|e| format!("Could not keep the piano stem: {e}"))?;
        match &outputs.residual {
            Some(residual) => {
                fs::copy(scratch.join(residual), &rest_part).map_err(|e| format!("Could not keep the rest of the song: {e}"))?;
            }
            None => {
                let other = decode(&folder.join("other.wav")).map_err(|e| format!("Could not read other.wav to work out the rest: {e}"))?;
                if other.is_empty() {
                    return Err("other.wav has no sound in it".into());
                }
                let piano = decode(&scratch.join(&outputs.piano)).map_err(|e| format!("Could not read the piano back: {e}"))?;
                let rest = subtract(&other, &piano);
                wav::save(&rest_part, &rest, other.rate).map_err(|e| format!("Could not write the rest of the song: {e}"))?;
            }
        }
        Ok(())
    })();
    if let Err(e) = prepared {
        let _ = fs::remove_file(&piano_part);
        let _ = fs::remove_file(&rest_part);
        return Err(e);
    }
    match fs::rename(&rest_part, &rest_dst).and_then(|()| fs::rename(&piano_part, &piano_dst)) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&piano_part);
            let _ = fs::remove_file(&rest_part);
            Err(format!("Could not put the split stems in place: {e}"))
        }
    }
}

/// The last few words of a long complaint, on one line.
fn tail(text: &str) -> String {
    const MOST: usize = 300;
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.chars().count() <= MOST {
        joined
    } else {
        let cut: String = joined.chars().rev().take(MOST).collect::<Vec<_>>().into_iter().rev().collect();
        format!("…{cut}")
    }
}

fn complaint(command: &str, status: &impl std::fmt::Display, stdout: &[u8], stderr: &[u8]) -> String {
    let (out, err) = (String::from_utf8_lossy(stdout), String::from_utf8_lossy(stderr));
    let words = if err.trim().is_empty() { tail(&out) } else { tail(&err) };
    if words.is_empty() {
        format!("'{command}' could not split the piano ({status})")
    } else {
        format!("'{command}' could not split the piano ({status}): {words}")
    }
}

fn split(request: &Request) -> Result<Reread, String> {
    let other = request.folder.join("other.wav");
    if !other.is_file() {
        return Err("This song has no other.wav to split".into());
    }
    let scratch = Scratch::make(&request.folder).map_err(|e| format!("Could not make room for the piano split: {e}"))?;
    let mut command = Command::new(&request.command);
    command
        .arg(&other)
        .arg("-m")
        .arg(&request.model)
        .arg("--output_dir")
        .arg(scratch.path())
        .arg("--output_format")
        .arg("WAV")
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let result = command.output().map_err(|e| match e.kind() {
        ErrorKind::NotFound => format!("Could not run '{}'. Install python-audio-separator or set its path in Settings.", request.command),
        _ => format!("Could not run '{}': {e}", request.command),
    })?;
    if !result.status.success() {
        return Err(complaint(&request.command, &result.status, &result.stdout, &result.stderr));
    }
    let mut files: Vec<String> = fs::read_dir(scratch.path())
        .map_err(|e| format!("Could not look at what the separator wrote: {e}"))?
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    let outputs = classify(&files)?;
    install(&request.folder, scratch.path(), &outputs)?;
    let loaded = job::load_bank(&request.song, &request.folder).map_err(|e| format!("The piano was split, but the song could not be read back: {e}"))?;
    if loaded.lanes.len() != 5 {
        return Err("The split stems could not be opened as five lanes".into());
    }
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn temp(name: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("spillover-piano-{name}-{}-{n}", std::process::id()))
    }

    fn audio(rate: u32, left: &[f32], right: &[f32]) -> Audio {
        Audio { rate, channels: [left.to_vec(), right.to_vec()] }
    }

    #[test]
    fn two_stem_outputs_give_piano_and_residual() {
        let out = classify(&names(&["song_(Piano)_model.wav", "song_(No Piano)_model.wav"])).unwrap();
        assert_eq!(out.piano, "song_(Piano)_model.wav");
        assert_eq!(out.residual.as_deref(), Some("song_(No Piano)_model.wav"));
        let out = classify(&names(&["song_(no_piano)_m.wav", "song_(PIANO)_m.wav"])).unwrap();
        assert_eq!((out.piano.as_str(), out.residual.as_deref()), ("song_(PIANO)_m.wav", Some("song_(no_piano)_m.wav")));
        let out = classify(&names(&["song_(instrumental)_m.wav", "song_(piano)_m.wav"])).unwrap();
        assert_eq!((out.piano.as_str(), out.residual.as_deref()), ("song_(piano)_m.wav", Some("song_(instrumental)_m.wav")));
    }

    #[test]
    fn six_stem_outputs_use_piano_and_leave_the_rest_to_subtraction() {
        let files = names(&[
            "song_(Vocals)_htdemucs_6s.wav",
            "song_(Drums)_htdemucs_6s.wav",
            "song_(Bass)_htdemucs_6s.wav",
            "song_(Guitar)_htdemucs_6s.wav",
            "song_(Piano)_htdemucs_6s.wav",
            "song_(Other)_htdemucs_6s.wav",
        ]);
        let out = classify(&files).unwrap();
        assert_eq!(out.piano, "song_(Piano)_htdemucs_6s.wav");
        assert_eq!(out.residual, None);
    }

    #[test]
    fn a_model_name_with_piano_does_not_make_other_stems_piano() {
        let files = names(&["song_(Piano)_roformer_piano.wav", "song_(No Piano)_roformer_piano.wav"]);
        let out = classify(&files).unwrap();
        assert_eq!(out.piano, "song_(Piano)_roformer_piano.wav");
        assert_eq!(out.residual.as_deref(), Some("song_(No Piano)_roformer_piano.wav"));
        // The residual has "piano" in its name twice, yet is never the piano.
        assert_ne!(out.residual.as_deref(), Some(out.piano.as_str()));

        // A model whose name holds "piano" gives other stems no piano tag at all.
        let files = names(&["song_(Other)_roformer_piano.wav", "song_(Vocals)_roformer_piano.wav"]);
        let err = classify(&files).unwrap_err();
        assert!(err.contains("No piano"), "{err}");
        assert!(err.contains("song_(Other)_roformer_piano.wav") && err.contains("song_(Vocals)_roformer_piano.wav"), "{err}");

        // Only the (Piano) output is piano; the (Other) one stays out of both, so the rest is subtracted.
        let files = names(&["song_(Piano)_bs_roformer_piano.wav", "song_(Other)_bs_roformer_piano.wav"]);
        let out = classify(&files).unwrap();
        assert_eq!((out.piano.as_str(), out.residual), ("song_(Piano)_bs_roformer_piano.wav", None));
    }

    #[test]
    fn without_tags_the_whole_name_is_judged() {
        let out = classify(&names(&["vocals.wav", "piano.wav", "no_piano.wav", "notes.txt"])).unwrap();
        assert_eq!((out.piano.as_str(), out.residual.as_deref()), ("piano.wav", Some("no_piano.wav")));
        let out = classify(&names(&["Song Piano.wav", "Song Instrumental.wav"])).unwrap();
        assert_eq!((out.piano.as_str(), out.residual.as_deref()), ("Song Piano.wav", Some("Song Instrumental.wav")));
        let out = classify(&names(&["song_piano_roformer.wav", "song_no_piano_roformer.wav"])).unwrap();
        assert_eq!((out.piano.as_str(), out.residual.as_deref()), ("song_piano_roformer.wav", Some("song_no_piano_roformer.wav")));
    }

    #[test]
    fn a_missing_piano_lists_what_was_written() {
        let written = ["song_(Vocals)_m.wav", "song_(Drums)_m.wav", "song_(Guitar)_m.wav"];
        let err = classify(&names(&written)).unwrap_err();
        assert!(err.contains("No piano"), "{err}");
        for name in written {
            assert!(err.contains(name), "{err}");
        }
        let err = classify(&[]).unwrap_err();
        assert!(err.contains("nothing"), "{err}");
        // A piano-looking name without parentheses is still judged by its words.
        assert!(classify(&names(&["song_piano_roformer.wav"])).is_ok());
    }

    #[test]
    fn only_wav_files_count() {
        let out = classify(&names(&["song_(Piano)_m.wav.part", "song_(Piano)_m.WAV", "song_(Guitar)_m.wav", "readme.txt"])).unwrap();
        assert_eq!(out.piano, "song_(Piano)_m.WAV");
        assert_eq!(out.residual, None);
        // A parenthesised tag decides even when "piano" fills the rest of the name.
        assert!(classify(&names(&["song_(Other)_piano_model.wav"])).is_err());
    }

    #[test]
    fn the_rest_is_the_other_stem_minus_the_piano() {
        let other = Audio { rate: 44_100, channels: [vec![0.5, -0.25, 0.75, 0.125], vec![0.1, 0.2, 0.3, 0.4]] };
        let piano = Audio { rate: 44_100, channels: [vec![0.25, -0.25, 0.125, 0.0625], vec![0.1, 0.0, 0.1, 0.05]] };
        let (other_before, piano_before) = (other.clone(), piano.clone());
        let rest = subtract(&other, &piano);
        assert_eq!(rest[0], [0.25, 0.0, 0.625, 0.0625]);
        for c in 0..2 {
            assert_eq!(rest[c].len(), other.channels[c].len());
            for i in 0..rest[c].len() {
                assert_eq!(rest[c][i], other.channels[c][i] - piano.channels[c][i], "{c} {i}");
            }
        }
        // Neither input was changed.
        assert_eq!(other.channels, other_before.channels);
        assert_eq!(piano.channels, piano_before.channels);
    }

    #[test]
    fn subtraction_aligns_lengths_and_rates() {
        let other = Audio { rate: 48_000, channels: [vec![0.5, 0.25, 0.125, -0.5], vec![0.0, 0.25, 0.5, 0.75]] };
        // Piano ends early: what is past its end is all other.
        let short = Audio { rate: 48_000, channels: [vec![0.125, 0.25], vec![0.0, 0.125]] };
        let rest = subtract(&other, &short);
        assert_eq!(rest[0], [0.375, 0.0, 0.125, -0.5]);
        assert_eq!(rest[1], [0.0, 0.125, 0.5, 0.75]);
        // Piano runs long: it is let go at the end of the other stem.
        let long = Audio { rate: 48_000, channels: [vec![0.5; 6], vec![0.125; 6]] };
        let rest = subtract(&other, &long);
        assert_eq!(rest[0], [0.0, -0.25, -0.375, -1.0]);
        assert_eq!(rest[1], [-0.125, 0.125, 0.375, 0.625]);
        assert_eq!(rest[0].len(), other.len());

        // Another rate: the piano is brought to the rate of the other stem first.
        let frames = 4800;
        let song = Audio { rate: 48_000, channels: [vec![0.5; frames], vec![-0.25; frames]] };
        let zeros = Audio { rate: 44_100, channels: [vec![0.0; 4410], vec![0.0; 4410]] };
        let rest = subtract(&song, &zeros);
        assert_eq!(rest[0], song.channels[0]);
        assert_eq!(rest[1], song.channels[1]);
        let quiet = Audio { rate: 44_100, channels: [vec![0.25; 4410], vec![-0.125; 4410]] };
        let rest = subtract(&song, &quiet);
        assert_eq!(rest[0].len(), frames);
        for i in 300..frames - 300 {
            assert!((rest[0][i] - 0.25).abs() < 1e-3 && (rest[1][i] + 0.125).abs() < 1e-3, "at {i}: {} {}", rest[0][i], rest[1][i]);
        }
    }

    #[test]
    fn the_scratch_folder_goes_however_the_split_ends() {
        let folder = temp("scratch");
        fs::create_dir_all(&folder).unwrap();
        let dir = folder.join(SCRATCH);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("stale.wav"), b"from a crash").unwrap();
        {
            let scratch = Scratch::make(&folder).unwrap();
            assert!(scratch.path().is_dir());
            assert_eq!(fs::read_dir(scratch.path()).unwrap().count(), 0);
            fs::write(scratch.path().join("song_(Piano)_m.wav"), b"new").unwrap();
            assert!(scratch.path().is_dir());
        }
        assert!(!dir.exists());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_split_keeps_other_untouched_and_writes_both_stems_atomically() {
        let folder = temp("install");
        fs::create_dir_all(&folder).unwrap();
        let rate = 44_100;
        let frames = 64;
        let other = audio(rate, &vec![0.5; frames], &vec![-0.25; frames]);
        wav::save(&folder.join("other.wav"), &other.channels, rate).unwrap();
        let other_bytes = fs::read(folder.join("other.wav")).unwrap();
        let scratch = folder.join(SCRATCH);
        fs::create_dir_all(&scratch).unwrap();
        // A piano a little shorter than the song, with no residual file of its own.
        let piano = audio(rate, &vec![0.125; frames - 16], &vec![-0.125; frames - 16]);
        wav::save(&scratch.join("song_(Piano)_m.wav"), &piano.channels, rate).unwrap();
        let outputs = classify(&names(&["song_(Piano)_m.wav"])).unwrap();
        install(&folder, &scratch, &outputs).unwrap();
        let got_piano = decode(&folder.join("piano.wav")).unwrap();
        assert_eq!((got_piano.rate, got_piano.len()), (rate, frames - 16));
        let got_rest = decode(&folder.join("rest.wav")).unwrap();
        assert_eq!((got_rest.rate, got_rest.len()), (rate, frames));
        for i in 0..frames {
            for c in 0..2 {
                let p = if i < frames - 16 { piano.channels[c][i] } else { 0.0 };
                assert_eq!(got_rest.channels[c][i], other.channels[c][i] - p, "rest {c} {i}");
            }
        }
        assert_eq!(fs::read(folder.join("other.wav")).unwrap(), other_bytes);
        // No half-written file is left behind, and the scratch files stay in scratch.
        let left: Vec<String> = fs::read_dir(&folder).unwrap().filter_map(Result::ok).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert!(left.iter().all(|n| !n.ends_with(".part")), "{left:?}");
        for name in ["piano.wav", "rest.wav", "other.wav"] {
            assert!(left.iter().any(|n| n == name), "{name} missing from {left:?}");
        }
        // Doing it again replaces the pair, still without touching the song.
        install(&folder, &scratch, &outputs).unwrap();
        assert_eq!(decode(&folder.join("piano.wav")).unwrap().len(), frames - 16);
        assert_eq!(decode(&folder.join("rest.wav")).unwrap().channels, got_rest.channels);
        assert_eq!(fs::read(folder.join("other.wav")).unwrap(), other_bytes);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn an_explicit_residual_is_kept_as_it_is() {
        let folder = temp("residual");
        fs::create_dir_all(&folder).unwrap();
        let rate = 48_000;
        let scratch = folder.join(SCRATCH);
        fs::create_dir_all(&scratch).unwrap();
        let piano = audio(rate, &[0.25; 32], &[-0.25; 32]);
        let residual = audio(rate, &[0.5; 32], &[-0.5; 32]);
        wav::save(&scratch.join("song_(Piano)_m.wav"), &piano.channels, rate).unwrap();
        wav::save(&scratch.join("song_(No Piano)_m.wav"), &residual.channels, rate).unwrap();
        let outputs = classify(&names(&["song_(Piano)_m.wav", "song_(No Piano)_m.wav"])).unwrap();
        install(&folder, &scratch, &outputs).unwrap();
        assert_eq!(decode(&folder.join("rest.wav")).unwrap().channels, residual.channels);
        assert_eq!(decode(&folder.join("piano.wav")).unwrap().channels, piano.channels);
        // Only the two stems are added; other.wav was never there and never made.
        fs::remove_dir_all(&scratch).unwrap();
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_separator_that_cannot_be_started_says_how_to_fix_it() {
        let dir = temp("missing-cmd");
        fs::create_dir_all(&dir).unwrap();
        let other = audio(44_100, &[0.1, 0.2], &[0.1, 0.2]);
        wav::save(&dir.join("other.wav"), &other.channels, 44_100).unwrap();
        let request = Request {
            id: 1,
            song: dir.join("song.wav"),
            folder: dir.clone(),
            command: "spillover-definitely-no-such-separator".into(),
            model: "htdemucs_6s.yaml".into(),
        };
        let err = split(&request).err().expect("a missing program cannot work");
        assert_eq!(err, "Could not run 'spillover-definitely-no-such-separator'. Install python-audio-separator or set its path in Settings.");
        // The scratch folder did not stay behind.
        assert!(!dir.join(SCRATCH).exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failures_and_fallbacks_do_not_need_a_separator() {
        let dir = temp("no-other");
        fs::create_dir_all(&dir).unwrap();
        let request = Request { id: 1, song: dir.join("song.wav"), folder: dir.clone(), command: "unused".into(), model: "unused".into() };
        assert!(split(&request).err().is_some_and(|e| e.contains("no other.wav")));
        assert!(!dir.join(SCRATCH).exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failures_keep_the_tail_of_what_the_separator_said() {
        let noisy = format!("{}the real reason\n", "warning ".repeat(100));
        let said = complaint("audio-separator", &"exit code: 3", b"", noisy.as_bytes());
        assert!(said.contains("exit code: 3") && said.ends_with("the real reason"), "{said}");
        // Only the end is kept, not the whole flood.
        assert!(said.chars().count() < 380, "{} chars", said.chars().count());
        assert!(!said.contains(&"warning ".repeat(40)));
        // With nothing on stderr, what was printed out is used.
        let said = complaint("audio-separator", &"exit code: 1", b"out of memory\n", b"");
        assert!(said.ends_with("out of memory"), "{said}");
        assert_eq!(tail("  a  b \n c "), "a b c");
        let indicated = tail(&"x".repeat(400));
        assert!(indicated.starts_with('…') && indicated.chars().count() == 301);
    }
}
