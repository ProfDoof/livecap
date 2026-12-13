//! The caption window: an always-on-top, see-through strip of captions and
//! translations, with a settings panel to choose what to listen to and
//! which languages to translate into, and which models to download.

mod models_panel;

use std::num::NonZeroU16;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, unbounded};
use eframe::egui::{self, Color32, RichText};

use crate::capture::{self, Pace, Source, SourceKind};
use crate::models::{ModelStore, OpusSize};
use crate::session::{LiveSession, TranslateSettings, Update};
use crate::transcribe::Tuning;
use crate::transcript::Transcript;
use crate::translate::{Engine, GemmaSettings, Lang, Languages, OpusSettings, Partials};
use models_panel::ModelsPanel;

/// How many settled lines to keep on screen and in memory.
const KEEP_LINES: NonZeroUsize = NonZeroUsize::new(200).unwrap();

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
            Some(path) => Source::File { path: path.clone(), pace: Pace::Live },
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
    /// Follow the user onto every Space, or stay on one.
    #[cfg(target_os = "macos")]
    all_spaces: bool,
}

/// A session that has been started and not yet reported that it stopped.
struct Active {
    updates: Receiver<Update>,
    status: Status,
}

/// Where a session is. It holds the session until stop is asked for, so
/// only a running session can be stopped.
enum Status {
    Loading(LiveSession),
    Listening { session: LiveSession, device: String },
    /// Stop was asked for; updates keep arriving until `Stopped`.
    Stopping,
}

impl Status {
    fn is_running(&self) -> bool {
        !matches!(self, Self::Stopping)
    }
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
    models: ModelsPanel,
    /// The Spaces setting the window was last given; `None` before the first frame.
    #[cfg(target_os = "macos")]
    spaces_applied: Option<bool>,
    /// What the menu bar menu last showed: (running, every Space).
    #[cfg(target_os = "macos")]
    menu_shown: Option<(bool, bool)>,
    /// Whether the window was last shown or hidden; `None` before the first frame.
    #[cfg(target_os = "macos")]
    window_shown: Option<bool>,
    /// Quit was chosen from the menu bar, so closing the window must not be stopped.
    #[cfg(target_os = "macos")]
    quitting: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, store: ModelStore, settings: TranslateSettings, play: Option<PathBuf>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        #[cfg(target_os = "macos")]
        macos::install_menu_bar(&cc.egui_ctx);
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
            models: ModelsPanel::new(store.clone(), &cc.egui_ctx),
            store,
            form,
            look: Look {
                font_size: 22.0,
                opacity: 0.75,
                show_original: true,
                always_on_top: true,
                #[cfg(target_os = "macos")]
                all_spaces: false,
            },
            #[cfg(target_os = "macos")]
            spaces_applied: None,
            #[cfg(target_os = "macos")]
            menu_shown: None,
            #[cfg(target_os = "macos")]
            window_shown: None,
            #[cfg(target_os = "macos")]
            quitting: false,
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
        if !self.models.has_speech() {
            self.show_settings = true;
            return self.messages.push("Download speech recognition under Models first.".into());
        }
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
                self.active = Some(Active { updates, status: Status::Loading(session) });
                self.show_settings = false;
            }
            Err(e) => self.messages.push(format!("{e:#}")),
        }
    }

    fn stop(&mut self) {
        if let Some(active) = &mut self.active {
            match std::mem::replace(&mut active.status, Status::Stopping) {
                Status::Loading(session) | Status::Listening { session, .. } => session.stop(),
                Status::Stopping => {}
            }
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
                    // Unless stop was asked for while loading.
                    active.status = match std::mem::replace(&mut active.status, Status::Stopping) {
                        Status::Loading(session) => Status::Listening { session, device },
                        other => other,
                    };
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
                    // Keeps the window open (see `menu_bar`) so the error is seen.
                    self.show_settings = true;
                    ended = true;
                }
            }
        }
        if ended {
            self.active = None;
        }
    }

    /// Acts on menu bar clicks, and keeps the menu and window in step with the settings.
    #[cfg(target_os = "macos")]
    fn menu_bar(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        use macos::MenuAction;
        for action in macos::take_menu_actions() {
            match action {
                MenuAction::ToggleCaptions => match &self.active {
                    None => self.start(ctx),
                    Some(Active { status, .. }) if status.is_running() => self.stop(),
                    Some(_) => {} // already stopping
                },
                MenuAction::MoveHere => macos::move_here(frame),
                MenuAction::ToggleAllSpaces => self.look.all_spaces = !self.look.all_spaces,
                MenuAction::Settings => {
                    self.show_settings = true;
                    macos::move_here(frame);
                }
                MenuAction::Quit => {
                    self.quitting = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        // The window's close button puts the app away rather than quitting it:
        // it stops captions and closes settings, which hides the window below.
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.stop();
            self.show_settings = false;
        }
        let all = self.look.all_spaces;
        if self.spaces_applied != Some(all) {
            macos::set_all_spaces(frame, all);
            self.spaces_applied = Some(all);
        }
        let shown = (self.active.as_ref().is_some_and(|a| a.status.is_running()), all);
        if self.menu_shown != Some(shown) {
            macos::update_menu_bar(shown.0, shown.1);
            self.menu_shown = Some(shown);
        }
        // With the menu bar icon to bring it back, the window only needs to be
        // seen while there are captions to show or settings to change.
        let wanted = self.active.is_some() || self.show_settings;
        if self.window_shown != Some(wanted) {
            macos::set_shown(frame, wanted);
            self.window_shown = Some(wanted);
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
                Some(Active { status, .. }) if status.is_running() => {
                    if ui.button("■ Stop").clicked() {
                        self.stop();
                    }
                }
                Some(_) => {
                    ui.add_enabled(false, egui::Button::new("■ Stop"));
                }
            }
            ui.toggle_value(&mut self.show_settings, "⚙ Settings");
            if ui.button("Clear").clicked() {
                self.transcript.clear();
            }
            let status = match self.active.as_ref().map(|a| &a.status) {
                None => "Stopped".to_owned(),
                Some(Status::Loading(_)) => "Loading models…".to_owned(),
                Some(Status::Listening { device, .. }) => format!("Listening to {device}"),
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
        self.models.ui(ui, &self.form.from, &self.form.to, self.active.is_some());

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
        #[cfg(target_os = "macos")]
        ui.checkbox(&mut self.look.all_spaces, "Show on every Space")
            .on_hover_text("Follow you to every desktop. Otherwise, use the menu bar icon to bring it to you.");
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

    /// Everything that is not drawing. eframe runs this even while the window
    /// is on another Space or covered, when `ui` is skipped, so menu bar
    /// clicks and captions are handled at once rather than when it is next seen.
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.drain_updates();
        self.models.poll();
        #[cfg(target_os = "macos")]
        self.menu_bar(ctx, frame);
        #[cfg(not(target_os = "macos"))]
        let _ = (ctx, frame);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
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
        self.models.cancel_all();
        self.stop();
        // Wait for the session to end, however long loading takes: it frees
        // the translators before it says so, and a llama.cpp model still alive
        // at exit aborts in Metal's cleanup. The channel also closes when the
        // session's thread ends, so this cannot wait for ever on a finished one.
        let Some(active) = self.active.take() else { return };
        while let Ok(update) = active.updates.recv() {
            if matches!(update, Update::Stopped { .. } | Update::Failed(_)) {
                break;
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    //! The menu bar icon and Spaces, through swift/Window.swift. AppKit wants
    //! all of this on the main thread, where eframe runs the app.

    use std::sync::{Mutex, OnceLock};

    use eframe::egui;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    unsafe extern "C" {
        fn livecap_set_all_spaces(view: *mut std::ffi::c_void, all: bool);
        fn livecap_move_here(view: *mut std::ffi::c_void);
        fn livecap_set_shown(view: *mut std::ffi::c_void, shown: bool);
        fn livecap_menu_bar_install(callback: extern "C" fn(i32));
        fn livecap_menu_bar_update(running: bool, all_spaces: bool);
    }

    /// A menu bar menu choice. The numbers match `MenuAction` in Window.swift.
    #[derive(Clone, Copy, Debug)]
    pub enum MenuAction {
        ToggleCaptions,
        MoveHere,
        ToggleAllSpaces,
        Settings,
        Quit,
    }

    impl MenuAction {
        fn from_swift(n: i32) -> Option<Self> {
            Some(match n {
                1 => Self::ToggleCaptions,
                2 => Self::MoveHere,
                3 => Self::ToggleAllSpaces,
                4 => Self::Settings,
                5 => Self::Quit,
                _ => return None,
            })
        }
    }

    static ACTIONS: Mutex<Vec<MenuAction>> = Mutex::new(Vec::new());
    static REPAINT: OnceLock<egui::Context> = OnceLock::new();

    extern "C" fn menu_clicked(n: i32) {
        if let Some(action) = MenuAction::from_swift(n) {
            ACTIONS.lock().unwrap().push(action);
            if let Some(ctx) = REPAINT.get() {
                ctx.request_repaint();
            }
        }
    }

    /// No Dock icon or app menu, like most overlays: the menu bar icon stands
    /// in for them. macOS only lets an accessory app follow the user onto
    /// every Space and over full-screen apps.
    pub fn accessory_app(builder: &mut winit::event_loop::EventLoopBuilder<eframe::UserEvent>) {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        builder.with_activation_policy(ActivationPolicy::Accessory);
    }

    pub fn install_menu_bar(ctx: &egui::Context) {
        let _ = REPAINT.set(ctx.clone());
        // SAFETY: called on the main thread; the callback lives for the whole program.
        unsafe { livecap_menu_bar_install(menu_clicked) }
    }

    /// Menu choices made since the last call, oldest first.
    pub fn take_menu_actions() -> Vec<MenuAction> {
        std::mem::take(&mut *ACTIONS.lock().unwrap())
    }

    pub fn update_menu_bar(running: bool, all_spaces: bool) {
        // SAFETY: called on the main thread.
        unsafe { livecap_menu_bar_update(running, all_spaces) }
    }

    pub fn set_all_spaces(frame: &eframe::Frame, all: bool) {
        with_view(frame, |view| unsafe { livecap_set_all_spaces(view, all) });
    }

    pub fn set_shown(frame: &eframe::Frame, shown: bool) {
        with_view(frame, |view| unsafe { livecap_set_shown(view, shown) });
    }

    pub fn move_here(frame: &eframe::Frame) {
        with_view(frame, |view| unsafe { livecap_move_here(view) });
    }

    /// Runs `f` with the window's NSView. SAFETY for callers: the pointer
    /// names a live NSView of our window, and this is the main thread.
    fn with_view(frame: &eframe::Frame, f: impl FnOnce(*mut std::ffi::c_void)) {
        if let Ok(handle) = frame.window_handle()
            && let RawWindowHandle::AppKit(appkit) = handle.as_raw()
        {
            f(appkit.ns_view.as_ptr());
        }
    }
}
