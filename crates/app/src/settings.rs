use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use spillover_engine::{Device, Model, Quality};

pub const LEAST: [f32; 2] = [820.0, 640.0];
/// The program that splits Other into piano and the rest, if it is on the path.
pub const SEPARATOR: &str = "audio-separator";
/// The separator model for the piano.
pub const PIANO_MODEL: &str = "htdemucs_6s.yaml";

pub type Place = (Device, Option<String>);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub large: bool,
    /// Place in [`Quality::ALL`], or what the model does best by default.
    pub quality: Option<usize>,
    /// Use the processor even if there is a GPU.
    pub cpu: bool,
    /// Name of the GPU to use, if not left to the engine.
    pub gpu: Option<String>,
    /// Where networks are kept, if not in the usual folder.
    pub models: Option<PathBuf>,
    /// Whether networks take turns on the GPU, if not left to the engine.
    pub turns: Option<bool>,
    /// Where stems go; a folder per song is made inside.
    pub output: PathBuf,
    /// The audio-separator program, or the full path to it.
    pub separator_cmd: String,
    /// The audio-separator model that splits the Other stem.
    pub piano_model: String,
    pub reduce_motion: bool,
    /// Leave only the waveforms.
    pub hide_lamps: bool,
    /// Flat and black.
    pub boring: bool,
    /// Seconds of work per second of song, as measured, by [`Settings::kind`].
    pub speeds: BTreeMap<String, f32>,
    pub volume: f32,
    pub window: [f32; 2],
    /// Ask GitHub once a day for a newer version.
    pub updates: bool,
    /// When that was last done, in seconds since 1970.
    pub asked: u64,
    /// The newest version it named.
    pub latest: String,
}

impl Default for Settings {
    fn default() -> Self {
        let music = dirs::audio_dir().or_else(dirs::home_dir).unwrap_or_else(std::env::temp_dir);
        Self { large: false, quality: None, cpu: false, gpu: None, models: None, turns: None, output: music.join("Spillover"), separator_cmd: SEPARATOR.into(), piano_model: PIANO_MODEL.into(), reduce_motion: false, hide_lamps: false, boring: false, speeds: BTreeMap::new(), volume: 0.8, window: [1080.0, 760.0], updates: true, asked: 0, latest: String::new() }
    }
}

pub fn config_file() -> PathBuf {
    dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("Spillover").join("settings.json")
}

impl Settings {
    pub fn model(&self) -> Model {
        if self.large { Model::Large } else { Model::Small }
    }

    pub fn quality(&self) -> Quality {
        let model = self.model();
        self.quality.and_then(|i| Quality::ALL.get(i).copied()).map_or(model.default_quality(), |q| model.quality(q))
    }

    /// Where the speed of this kind of work is kept.
    pub fn kind(&self, model: Model, quality: Quality) -> String {
        let on = match (self.cpu, self.turns) {
            (true, _) => "CPU",
            (_, Some(true)) => "GPU in turns",
            _ => "GPU",
        };
        let which = self.gpu.as_ref().filter(|_| !self.cpu).map_or(String::new(), |g| format!(" {g}"));
        format!("{} {} {on}{which}", model.title(), quality.name())
    }

    pub fn device(&self) -> Device {
        if self.cpu { Device::Cpu } else { Device::Auto }
    }

    /// What to work on: the kind of device, and which one.
    pub fn place(&self) -> Place {
        (self.device(), self.gpu.clone().filter(|_| !self.cpu))
    }

    pub fn load(path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else { return Self::default() };
        match serde_json::from_str::<Self>(&text) {
            Ok(mut s) => {
                s.volume = s.volume.clamp(0.0, 1.0);
                s.window = [s.window[0].clamp(LEAST[0], 8000.0), s.window[1].clamp(LEAST[1], 8000.0)];
                s
            }
            Err(_) => {
                // Keep the unreadable file for the person to recover from.
                let _ = std::fs::rename(path, path.with_extension("unreadable.json"));
                Self::default()
            }
        }
    }

    /// Written beside the target, then swapped in, so a crash cannot leave half a file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let temp = path.with_extension("tmp");
        std::fs::write(&temp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(temp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_settings_learn_the_piano_fields() {
        let old = r#"{"large":true,"output":"/music/Spillover","volume":0.5}"#;
        let found: Settings = serde_json::from_str(old).unwrap();
        assert_eq!((found.separator_cmd.as_str(), found.piano_model.as_str()), (SEPARATOR, PIANO_MODEL));
        assert!(found.large && found.volume == 0.5);
        let edited = Settings {
            separator_cmd: r"C:\venv\Scripts\audio-separator.exe".into(),
            piano_model: "piano_mel_band_roformer.ckpt".into(),
            ..Settings::default()
        };
        let back: Settings = serde_json::from_str(&serde_json::to_string(&edited).unwrap()).unwrap();
        assert_eq!(back, edited);
    }
}
