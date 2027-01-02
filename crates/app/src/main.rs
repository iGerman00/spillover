#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod bank;
mod burn;
mod desktop;
mod export;
mod genie;
mod glyphs;
mod haze;
mod job;
mod lanes;
mod lens;
mod litter;
mod motion;
mod piano;
mod player;
mod settings;
mod setup;
mod stage;
mod tank;
mod theme;
mod update;
mod widgets;

use eframe::egui;

fn main() -> eframe::Result {
    let settings = settings::Settings::load(&settings::config_file());
    let songs = std::env::args_os().skip(1).filter_map(|p| std::path::absolute(p).ok()).filter(|p| p.exists()).collect();
    // On Macs, nothing given means that the Dock keeps the icon of the bundle, which has the
    // margin that icons have there.
    let icon = if cfg!(target_os = "macos") { None } else { eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).ok() };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Spillover")
            .with_app_id("spillover")
            .with_icon(icon.unwrap_or_default())
            .with_inner_size(settings.window)
            .with_min_inner_size(settings::LEAST)
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Glow,
        multisampling: 4,
        persist_window: false,
        ..Default::default()
    };
    eframe::run_native("Spillover", options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, settings, songs)))))
}
