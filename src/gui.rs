//! The caption window: an always-on-top, see-through strip of captions and
//! translations, with a settings panel to choose what to listen to and
//! which languages to translate into.

use std::num::NonZeroU16;
use std::path::PathBuf;

use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, unbounded};
use eframe::egui::{self, Color32, RichText};

use crate::capture::{self, Source, SourceKind};
use crate::models::{ModelStore, OpusSize};
use crate::session::{LiveSession, TranslateSettings, Update};
use crate::transcribe::Tuning;
use crate::transcript::Transcript;
use crate::translate::{Engine, GemmaSettings, Lang, Languages, OpusSettings, Partials};

/// How many settled lines to keep on screen and in memory.
const KEEP_LINES: usize = 200;

/// Runs the window until it is closed. Must be called on the main thread.
/// `play` replaces live audio with a WAV file, for trying the app out.
/// `settings` fills in the settings panel.
pub fn run(store: ModelStore, settings: TranslateSettings, play: Option<PathBuf>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("livecap")
            .with_inner_size([760.0, 300.0])
            .with_min_inner_size([360.0, 140.0])
            .with_always_on_top()
            .with_transparent(true),
        #[cfg(target_os = "macos")]
        event_loop_builder: Some(Box::new(macos::accessory_app)),
        ..Default::default()
    };
    eframe::run_native("livecap", options, Box::new(|cc| Ok(Box::new(App::new(cc, store, settings, play)))))
        .map_err(|e| anyhow!("could not open the window: {e}"))
}

/// The settings as edited in the panel. Checked only when a session starts.
struct Form {
    /// A file to play instead of live audio, from the command line.
    play: Option<PathBuf>,
    source: SourceKind,
    /// `None` means the system default.
    device: Option<String>,
    from: String,
    to: String,
    engine: Engine,
    partials: Partials,
    opus_size: OpusSize,
}

impl Form {
    fn validate(&self) -> Result<(Source, TranslateSettings)> {
        let from: Lang = self.from.trim().parse().map_err(|e: String| anyhow!(e))?;
        let to = self
            .to
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<Lang>().map_err(|e| anyhow!(e)))
            .collect::<Result<Vec<_>>>()?;
        let translate = TranslateSettings {
            languages: Languages::new(from, to)?,
            engine: self.engine,
            partials: self.partials,
            opus: OpusSettings { size: self.opus_size, threads: NonZeroU16::new(2).expect("2 is not 0") },
            gemma: GemmaSettings { threads: NonZeroU16::new(4).expect("4 is not 0") },
        };
        let source = match &self.play {
            Some(path) => Source::File(path.clone()),
            None => Source::new(self.source, self.device.clone()),
        };
        Ok((source, translate))
    }
}

/// How the captions look. Can change while a session runs.
struct Look {
    font_size: f32,
    /// Background opacity, 0 to 1.
    opacity: f32,
    show_original: bool,
    always_on_top: bool,
}

/// A session that has been started and not yet reported that it stopped.
struct Active {
    /// `None` once stop has been asked for; updates keep arriving until `Stopped`.
    session: Option<LiveSession>,
    updates: Receiver<Update>,
    status: Status,
}

enum Status {
    Loading,
    Listening { device: String },
    Stopping,
}

struct App {
    store: ModelStore,
    form: Form,
    look: Look,
    /// Devices for the chosen source kind, the default first.
    devices: Vec<String>,
    active: Option<Active>,
    transcript: Transcript,
    /// Target languages of the latest session, in the order they were asked for.
    languages: Vec<Lang>,
    /// Notes and the last error, shown under the toolbar.
    messages: Vec<String>,
    show_settings: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, store: ModelStore, settings: TranslateSettings, play: Option<PathBuf>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        #[cfg(target_os = "macos")]
        macos::show_on_all_spaces(cc);
        let form = Form {
            play,
            source: SourceKind::System,
            device: None,
            from: settings.languages.from().to_string(),
            to: settings.languages.to().iter().map(Lang::to_string).collect::<Vec<_>>().join(", "),
            engine: settings.engine,
            partials: settings.partials,
            opus_size: settings.opus.size,
        };
        let autostart = form.play.is_some();
        let mut app = Self {
            store,
            form,
            look: Look { font_size: 22.0, opacity: 0.75, show_original: true, always_on_top: true },
            devices: Vec::new(),
            active: None,
            transcript: Transcript::new(KEEP_LINES),
            languages: Vec::new(),
            messages: Vec::new(),
            show_settings: true,
        };
        app.refresh_devices();
        if autostart {
            app.start(&cc.egui_ctx);
        }
        app
    }

    fn refresh_devices(&mut self) {
        match capture::device_names(self.form.source) {
            Ok(names) => self.devices = names,
            Err(e) => self.messages.push(format!("Could not list devices: {e:#}")),
        }
        if self.form.device.as_ref().is_some_and(|d| !self.devices.contains(d)) {
            self.form.device = None;
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        self.messages.clear();
        let (source, translate) = match self.form.validate() {
            Ok(v) => v,
            Err(e) => return self.messages.push(format!("{e:#}")),
        };
        let languages = translate.languages.to().to_vec();
        let tuning = Tuning::default();
        let (tx, updates) = unbounded();
        let repaint = ctx.clone();
        let started = LiveSession::start(self.store.clone(), source, translate, tuning, move |u| {
            let _ = tx.send(u);
            repaint.request_repaint();
        });
        match started {
            Ok(session) => {
                self.transcript.clear();
                self.languages = languages;
                self.active = Some(Active { session: Some(session), updates, status: Status::Loading });
                self.show_settings = false;
            }
            Err(e) => self.messages.push(format!("{e:#}")),
        }
    }

    fn stop(&mut self) {
        if let Some(active) = &mut self.active
            && let Some(session) = active.session.take()
        {
            session.stop();
            active.status = Status::Stopping;
        }
    }

    /// Applies whatever the session has reported since the last frame.
    fn drain_updates(&mut self) {
        let Some(active) = &mut self.active else { return };
        let mut ended = false;
        for update in active.updates.try_iter() {
            match update {
                Update::Note(note) => self.messages.push(note),
                Update::Listening { device } => {
                    if active.session.is_some() {
                        active.status = Status::Listening { device };
                    }
                }
                Update::Event(event) => self.transcript.apply(&event),
                Update::Stopped { dropped_buffers } => {
                    if dropped_buffers > 0 {
                        self.messages.push(format!(
                            "{dropped_buffers} audio buffers were dropped because recognition fell behind."
                        ));
                    }
                    ended = true;
                }
                Update::Failed(e) => {
                    self.messages.push(e);
                    ended = true;
                }
            }
        }
        if ended {
            self.active = None;
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            match &self.active {
                None => {
                    if ui.button("▶ Start").clicked() {
                        self.start(ui.ctx());
                    }
                }
                Some(Active { session: Some(_), .. }) => {
                    if ui.button("■ Stop").clicked() {
                        self.stop();
                    }
                }
                Some(Active { session: None, .. }) => {
                    ui.add_enabled(false, egui::Button::new("■ Stop"));
                }
            }
            ui.toggle_value(&mut self.show_settings, "⚙ Settings");
            if ui.button("Clear").clicked() {
                self.transcript.clear();
            }
            let status = match self.active.as_ref().map(|a| &a.status) {
                None => "Stopped".to_owned(),
                Some(Status::Loading) => "Loading models…".to_owned(),
                Some(Status::Listening { device }) => format!("Listening to {device}"),
                Some(Status::Stopping) => "Finishing translations…".to_owned(),
            };
            ui.label(RichText::new(status).weak());
        });
        for message in &self.messages {
            ui.label(RichText::new(message).color(Color32::from_rgb(255, 190, 90)));
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let idle = self.active.is_none();
        ui.add_enabled_ui(idle, |ui| {
            ui.heading("Listen to");
            if let Some(path) = &self.form.play {
                ui.label(format!("Playing {}", path.display()));
            }
            let before = self.form.source;
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.form.source, SourceKind::System, "System audio");
                ui.radio_value(&mut self.form.source, SourceKind::Mic, "Microphone");
            });
            if self.form.source != before {
                self.form.device = None;
                self.refresh_devices();
            }
            ui.horizontal(|ui| {
                let shown = self.form.device.clone().unwrap_or_else(|| "System default".into());
                egui::ComboBox::from_id_salt("device").selected_text(shown).width(220.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.form.device, None, "System default");
                    for name in &self.devices {
                        ui.selectable_value(&mut self.form.device, Some(name.clone()), name);
                    }
                });
                if ui.small_button("⟳").on_hover_text("Look for devices again").clicked() {
                    self.refresh_devices();
                }
            });

            ui.separator();
            ui.heading("Translate");
            egui::Grid::new("translate").num_columns(2).show(ui, |ui| {
                ui.label("Spoken language");
                ui.add(egui::TextEdit::singleline(&mut self.form.from).desired_width(60.0));
                ui.end_row();
                ui.label("Into");
                ui.add(egui::TextEdit::singleline(&mut self.form.to).hint_text("e.g. fr, es").desired_width(140.0));
                ui.end_row();
                ui.label("Engine");
                engine_choice(ui, "engine", &mut self.form.engine);
                ui.end_row();
                ui.label("While speaking");
                let shown = match self.form.partials {
                    Partials::Off => "Don't translate",
                    Partials::Auto => "Automatic",
                    Partials::With(e) => engine_name(e),
                };
                egui::ComboBox::from_id_salt("partials").selected_text(shown).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.form.partials, Partials::Auto, "Automatic");
                    for e in engines() {
                        ui.selectable_value(&mut self.form.partials, Partials::With(e), engine_name(e));
                    }
                    ui.selectable_value(&mut self.form.partials, Partials::Off, "Don't translate")
                        .on_hover_text("Translate only finished sentences");
                });
                ui.end_row();
                ui.label("Opus-MT size");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.form.opus_size, OpusSize::Big, "Big");
                    ui.radio_value(&mut self.form.opus_size, OpusSize::Base, "Base");
                });
                ui.end_row();
            });
        });

        ui.separator();
        ui.heading("Look");
        ui.add(egui::Slider::new(&mut self.look.font_size, 12.0..=48.0).text("Text size"));
        ui.add(egui::Slider::new(&mut self.look.opacity, 0.0..=1.0).text("Background"));
        ui.checkbox(&mut self.look.show_original, "Show the original as well as translations");
        if ui.checkbox(&mut self.look.always_on_top, "Keep on top of other windows").changed() {
            let level =
                if self.look.always_on_top { egui::WindowLevel::AlwaysOnTop } else { egui::WindowLevel::Normal };
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
        }
    }

    fn captions(&self, ui: &mut egui::Ui) {
        let size = self.look.font_size;
        let original = |text: &str| RichText::new(text).size(size).color(Color32::WHITE);
        let translation = |text: String| RichText::new(text).size(size * 0.9).color(Color32::from_rgb(140, 210, 255));
        let failed = |text: String| RichText::new(text).size(size * 0.6).color(Color32::from_rgb(255, 150, 120));
        let live = |text: String| RichText::new(text).size(size * 0.9).color(Color32::from_gray(170)).italics();

        egui::ScrollArea::vertical().auto_shrink(false).stick_to_bottom(true).show(ui, |ui| {
            for line in self.transcript.lines() {
                if self.look.show_original || line.translations.is_empty() {
                    ui.label(original(line.caption.text.as_str()));
                }
                let in_order = self.languages.iter().filter_map(|l| line.translations.get_key_value(l));
                for (lang, outcome) in in_order {
                    match outcome {
                        Ok(text) => ui.label(translation(format!("{lang}  {text}"))),
                        Err(e) => ui.label(failed(format!("{lang}  translation failed: {e}"))),
                    };
                }
                ui.add_space(size * 0.4);
            }
            if let Some(l) = self.transcript.live() {
                if self.look.show_original || l.translations.is_empty() {
                    ui.label(live(l.caption.text.to_string()));
                }
                for (lang, text) in self.languages.iter().filter_map(|lang| l.translations.get_key_value(lang)) {
                    ui.label(live(format!("{lang}  {text}")));
                }
            }
        });
    }
}

fn engines() -> Vec<Engine> {
    vec![
        #[cfg(target_os = "macos")]
        Engine::Apple,
        Engine::OpusMt,
        Engine::Gemma,
    ]
}

fn engine_name(engine: Engine) -> &'static str {
    match engine {
        #[cfg(target_os = "macos")]
        Engine::Apple => "Apple Translation",
        Engine::OpusMt => "Opus-MT",
        Engine::Gemma => "TranslateGemma",
    }
}

fn engine_choice(ui: &mut egui::Ui, id: &str, engine: &mut Engine) {
    egui::ComboBox::from_id_salt(id).selected_text(engine_name(*engine)).show_ui(ui, |ui| {
        for e in engines() {
            ui.selectable_value(engine, e, engine_name(e));
        }
    });
}

impl eframe::App for App {
    /// See-through: the panels paint their own, adjustable background.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_updates();
        let alpha = (self.look.opacity * 255.0).round() as u8;
        let background = Color32::from_black_alpha(alpha);

        egui::Panel::top("toolbar")
            .frame(egui::Frame::new().fill(background).inner_margin(6.0))
            .show(ui, |ui| self.toolbar(ui));
        if self.show_settings {
            egui::Panel::left("settings")
                .frame(egui::Frame::new().fill(Color32::from_black_alpha(alpha.max(200))).inner_margin(8.0))
                .resizable(false)
                .show(ui, |ui| egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui)));
        }
        egui::CentralPanel::no_frame()
            .frame(egui::Frame::new().fill(background).inner_margin(10.0))
            .show(ui, |ui| self.captions(ui));
    }

    /// Lets a running session wind down before the process ends. GPU
    /// translators must be freed before the process exits, or llama.cpp aborts.
    fn on_exit(&mut self) {
        self.stop();
        let Some(active) = self.active.take() else { return };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while let Ok(update) = active.updates.recv_deadline(deadline) {
            if matches!(update, Update::Stopped { .. } | Update::Failed(_)) {
                break;
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    unsafe extern "C" {
        /// In swift/Window.swift.
        fn livecap_show_on_all_spaces(view: *mut std::ffi::c_void);
    }

    /// An accessory app, like most overlays: no Dock icon or menu bar. macOS
    /// only lets an accessory app's windows follow the user onto every Space
    /// and over full-screen apps.
    pub fn accessory_app(builder: &mut winit::event_loop::EventLoopBuilder<eframe::UserEvent>) {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        builder.with_activation_policy(ActivationPolicy::Accessory);
    }

    /// Keeps the window on every Space and over full-screen apps; winit can
    /// float a window but not that. Runs on the main thread, as AppKit needs.
    pub fn show_on_all_spaces(cc: &eframe::CreationContext<'_>) {
        if let Ok(handle) = cc.window_handle()
            && let RawWindowHandle::AppKit(appkit) = handle.as_raw()
        {
            // SAFETY: the handle names a live NSView of our window, and this is
            // the main thread (eframe calls the app's constructor there).
            unsafe { livecap_show_on_all_spaces(appkit.ns_view.as_ptr()) }
        }
    }
}
