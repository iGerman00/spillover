//! Which stems a song shows, in the order they sit on the stage.

use std::path::{Path, PathBuf};

use eframe::egui::Color32;

use crate::theme::LAMP;

/// The most stems one song may show at once.
pub const MAX_STEMS: usize = 8;

/// One stem of a song: what it is called, the file it lives in, and its colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneSpec {
    pub label: &'static str,
    /// The file in the song folder, without `.wav`.
    pub file: &'static str,
    pub color: Color32,
}

impl LaneSpec {
    pub fn path(&self, folder: &Path) -> PathBuf {
        folder.join(self.file).with_extension("wav")
    }
}

const VOCALS: LaneSpec = LaneSpec { label: "Vocals", file: "vocals", color: LAMP };
const DRUMS: LaneSpec = LaneSpec { label: "Drums", file: "drums", color: Color32::from_rgb(0xE2, 0x5B, 0x45) };
const BASS: LaneSpec = LaneSpec { label: "Bass", file: "bass", color: Color32::from_rgb(0x58, 0x9F, 0xE0) };
const OTHER: LaneSpec = LaneSpec { label: "Other", file: "other", color: Color32::from_rgb(0x74, 0xC0, 0x72) };
const PIANO: LaneSpec = LaneSpec { label: "Piano", file: "piano", color: Color32::from_rgb(0xC9, 0x83, 0xF0) };
const REST: LaneSpec = LaneSpec { label: "Rest", file: "rest", color: Color32::from_rgb(0x4F, 0xD1, 0xC5) };

/// Vocals, drums, bass and everything else.
pub fn standard() -> Vec<LaneSpec> {
    vec![VOCALS, DRUMS, BASS, OTHER]
}

/// What a standard song becomes once its Other stem is split into piano and the rest.
pub fn piano() -> Vec<LaneSpec> {
    vec![VOCALS, DRUMS, BASS, PIANO, REST]
}

/// Where a lamp of the four-stem model lands among `lanes`, if it has a place there.
/// The model's Other is what Piano and Rest are made of, so its lamps go to both.
pub fn landing(model_stem: usize, time: f32, pitch: f32, lanes: &[LaneSpec]) -> Option<usize> {
    match model_stem {
        0..=2 => (model_stem < lanes.len()).then_some(model_stem),
        3 if lanes.get(4).is_some_and(|l| l.file == REST.file) => Some(3 + (((time as usize).wrapping_add(pitch as usize)) & 1)),
        3 => (lanes.len() > 3).then_some(3),
        _ => None,
    }
}

/// Who of the model's four stems can be heard, with Other heard through Piano or Rest.
pub fn audible(gains: &[f32]) -> [bool; 4] {
    let on = |i: usize| gains.get(i).is_some_and(|g| *g > 0.0);
    let other = if gains.len() >= 5 { on(3) || on(4) } else { on(3) };
    [on(0), on(1), on(2), other]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme;

    #[test]
    fn layouts_keep_the_old_colours_and_add_their_own() {
        let four = standard();
        assert_eq!(four.iter().map(|l| l.label).collect::<Vec<_>>(), ["Vocals", "Drums", "Bass", "Other"]);
        assert_eq!(four.iter().map(|l| l.color).collect::<Vec<_>>(), theme::STEMS.to_vec());
        let five = piano();
        assert_eq!(five[..3], four[..3]);
        assert_eq!(five.iter().map(|l| l.file).collect::<Vec<_>>(), ["vocals", "drums", "bass", "piano", "rest"]);
        let colors: Vec<_> = five.iter().map(|l| l.color).collect();
        assert!(colors.iter().enumerate().all(|(i, c)| !colors[..i].contains(c)));
        assert!(five.len() <= MAX_STEMS);
        assert_eq!(five[4].path(Path::new("songs/a")), PathBuf::from("songs/a/rest.wav"));
    }

    #[test]
    fn lamps_land_in_piano_and_rest_when_there_are_two_of_them() {
        let four = standard();
        assert_eq!(landing(3, 0.0, 0.0, &four), Some(3));
        let five = piano();
        assert_eq!(landing(3, 1.0, 1.0, &five), Some(3));
        assert_eq!(landing(3, 1.0, 0.0, &five), Some(4));
        assert_eq!(landing(1, 0.0, 0.0, &five), Some(1));
        assert_eq!(landing(3, 0.0, 0.0, &[]), None);
        assert_eq!(landing(3, 0.0, 0.0, &four[..3]), None);
        assert_eq!(audible(&[1.0, 1.0, 1.0, 0.0]), [true, true, true, false]);
        assert_eq!(audible(&[1.0, 1.0, 1.0, 0.0, 0.5]), [true, true, true, true]);
        assert_eq!(audible(&[1.0, 1.0, 1.0, 0.0, 0.0]), [true, true, true, false]);
    }
}
