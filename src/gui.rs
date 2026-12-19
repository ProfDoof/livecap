//! The caption window: an always-on-top, see-through strip of captions and
//! translations, with a settings panel to choose what to listen to and
//! which languages to translate into, and which models to download. In
//! "Speak for me" mode it instead translates the microphone and speaks it
//! into a virtual microphone, showing what was heard and said.

mod lang_pick;
mod models_page;

use std::num::{NonZeroU16, NonZeroUsize};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{self, Color32, RichText};

use crate::capture::{self, Pace, Source, SourceKind};
use crate::models::{Model, ModelStore, OpusSize};
use crate::models::{NonCommercialUse, Terms};
use crate::recording::{self, Recent};
use crate::session::{LiveSession, TranslateOverrides, TranslateSettings, Update, default_engine};
use crate::speak::{self, SpeakSession, VoiceChoice};
use crate::transcribe::{Recognizer, Suggestion, Tuning};
use crate::transcript::Transcript;
use crate::translate::{Engine, GemmaSettings, Lang, Languages, OpusSettings, Partials};
use models_page::{ModelsPage, Request, Setup, SetupOutcome, Shared, Tab};

/// How many settled lines to keep on screen and in memory.
const KEEP_LINES: NonZeroUsize = NonZeroUsize::new(200).unwrap();

/// Shows an error in a dialog, for when there is no terminal to print it to.
/// Must be called on the main thread.
pub fn show_error(message: &str) {
    #[cfg(target_os = "macos")]
    macos::show_error(message);
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (text, caption) = (wide(message), wide("livecap could not start"));
        // SAFETY: both strings are NUL-terminated and outlive the call.
        unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), MB_OK | MB_ICONERROR) };
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = message;
}

/// Shows a file in Finder or Explorer; failing to is not worth reporting.
fn reveal(path: &std::path::Path) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    // explorer.exe reads its command line by hand and wants the path quoted
    // after the comma; Rust's own quoting would wrap the whole argument.
    #[cfg(windows)]
    let _ = {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("explorer").raw_arg(format!("/select,\"{}\"", path.display())).spawn()
    };
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = path;
}

/// Runs the window until it is closed. Must be called on the main thread.
/// `play` replaces live audio with a WAV file, for trying the app out.
/// The settings panel starts from the settings saved last time, with
/// `overrides` from the command line replacing what they give.
pub fn run(store: ModelStore, overrides: TranslateOverrides, play: Option<PathBuf>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("livecap")
            .with_inner_size([760.0, 300.0])
            .with_min_inner_size([360.0, 140.0])
            .with_always_on_top()
            .with_transparent(true),
        #[cfg(target_os = "macos")]
        event_loop_builder: Some(Box::new(macos::accessory_app)),
        // For trying a build beside the installed app without the two
        // overwriting each other's settings.
        persistence_path: std::env::var_os("LIVECAP_SETTINGS_FILE").map(PathBuf::from),
        ..Default::default()
    };
    eframe::run_native("livecap", options, Box::new(|cc| Ok(Box::new(App::new(cc, store, &overrides, play)))))
        .map_err(|e| anyhow!("could not open the window: {e}"))
}

/// Keys in eframe's settings file. Changing what they hold in a way old files
/// cannot be read as makes those settings fall back to defaults.
const FORM_KEY: &str = "livecap.form";
const LOOK_KEY: &str = "livecap.look";

/// What the window does when started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum Mode {
    /// Caption and translate what is heard.
    #[default]
    Captions,
    /// Translate the microphone and speak it into a virtual microphone.
    Speak,
}

/// The "Speak for me" settings, kept apart from the caption settings so
/// switching modes loses neither.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct SpeakForm {
    /// `None` means the system default microphone.
    mic: Option<String>,
    /// `None` until one is chosen, as for `to`.
    #[serde(with = "saved_langs::one")]
    from: Option<Lang>,
    #[serde(with = "saved_langs::one")]
    to: Option<Lang>,
    #[serde(deserialize_with = "lenient")]
    engine: Engine,
    /// `None` until one is chosen, or chosen for the user: the most natural
    /// installed voice for the language that is allowed.
    #[serde(serialize_with = "save_voice", deserialize_with = "load_voice")]
    voice: Option<VoiceChoice>,
    /// The virtual microphone to speak into.
    output: Option<String>,
}

impl Default for SpeakForm {
    fn default() -> Self {
        Self { mic: None, from: "en".parse().ok(), to: "es".parse().ok(), engine: default_engine(), voice: None, output: None }
    }
}

/// Saves a voice as text, such as `piper:es_ES-davefx-medium`, or "" for none.
fn save_voice<S: serde::Serializer>(voice: &Option<VoiceChoice>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&voice.as_ref().map(VoiceChoice::to_string).unwrap_or_default())
}

/// Reads a saved voice. One saved by an older livecap (a Supertonic number),
/// or no longer installed or offered, becomes `None`, to be chosen again, so
/// the rest of the settings are kept rather than all reset.
fn load_voice<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<VoiceChoice>, D::Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Saved {
        Text(String),
        Other(serde::de::IgnoredAny),
    }
    Ok(match <Saved as serde::Deserialize>::deserialize(d)? {
        Saved::Text(text) => text.parse().ok(),
        Saved::Other(_) => None,
    })
}

impl SpeakForm {
    fn target(&self) -> Result<Lang> {
        self.to.clone().context("choose a language to speak in")
    }

    /// The translation settings, and the device to speak into.
    fn validate(&self) -> Result<(TranslateSettings, String)> {
        let from = self.from.clone().context("choose the language you speak")?;
        let to = self.target()?;
        let output = self.output.clone().context("choose a virtual microphone to speak into")?;
        let translate = TranslateSettings {
            languages: Languages::new(from, [to])?,
            engine: self.engine,
            partials: Partials::Off,
            ..TranslateSettings::default()
        };
        Ok((translate, output))
    }
}

/// The settings as edited in the panel. Checked only when a session starts.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Form {
    #[serde(deserialize_with = "lenient")]
    mode: Mode,
    speak: SpeakForm,
    /// The user says they use livecap only for non-commercial purposes, which
    /// non-commercial voices need.
    non_commercial: bool,
    /// What turns speech into text, for captions and speaking alike. One
    /// that is not downloaded gives way to one that is.
    #[serde(deserialize_with = "lenient")]
    recognizer: Recognizer,
    /// A file to play instead of live audio, from the command line. Never saved.
    #[serde(skip)]
    play: Option<PathBuf>,
    #[serde(deserialize_with = "lenient")]
    source: SourceKind,
    /// `None` means the system default. Kept while the device is not
    /// connected, so unplugging it does not forget the choice.
    device: Option<String>,
    /// `None` until one is chosen.
    #[serde(with = "saved_langs::one")]
    from: Option<Lang>,
    #[serde(with = "saved_langs::many")]
    to: Vec<Lang>,
    #[serde(deserialize_with = "lenient")]
    engine: Engine,
    #[serde(deserialize_with = "lenient")]
    partials: Partials,
    #[serde(deserialize_with = "lenient")]
    opus_size: OpusSize,
    /// CPU threads per language, from the command line. Never saved.
    #[serde(skip)]
    opus_threads: NonZeroU16,
    #[serde(skip)]
    gemma_threads: NonZeroU16,
}

impl Default for Form {
    fn default() -> Self {
        let defaults = TranslateSettings::default();
        Self {
            mode: Mode::Captions,
            speak: SpeakForm::default(),
            non_commercial: false,
            recognizer: Recognizer::Parakeet,
            play: None,
            source: SourceKind::default(),
            device: None,
            from: Some(defaults.languages.from().clone()),
            to: Vec::new(),
            engine: defaults.engine,
            partials: defaults.partials,
            opus_size: defaults.opus.size,
            opus_threads: defaults.opus.threads,
            gemma_threads: defaults.gemma.threads,
        }
    }
}

impl Form {
    /// Replaces whatever the command line gave. A saved target that is now
    /// the spoken language is dropped, so `--from` alone cannot leave a form
    /// that will not start.
    fn apply(&mut self, overrides: &TranslateOverrides) {
        if let Some(to) = &overrides.to {
            self.to = to.clone();
        }
        if let Some(from) = &overrides.from {
            if overrides.to.is_none() {
                self.to.retain(|lang| lang != from);
            }
            self.from = Some(from.clone());
        }
        if let Some(engine) = overrides.engine {
            self.engine = engine;
        }
        if let Some(partials) = overrides.partials {
            self.partials = partials;
        }
        if let Some(size) = overrides.opus_size {
            self.opus_size = size;
        }
        if let Some(threads) = overrides.opus_threads {
            self.opus_threads = threads;
        }
        if let Some(threads) = overrides.gemma_threads {
            self.gemma_threads = threads;
        }
    }

    /// What to save: `loaded`, the settings read at launch, with the changes
    /// the user made since `launched`, the form after the command line's
    /// flags. A flag's value is saved only once the user changes it.
    fn to_save(&self, loaded: &Form, launched: &Form) -> Form {
        fn keep<T: Clone + PartialEq>(now: &T, launched: &T, loaded: &T) -> T {
            if now == launched { loaded } else { now }.clone()
        }
        Form {
            from: keep(&self.from, &launched.from, &loaded.from),
            to: keep(&self.to, &launched.to, &loaded.to),
            engine: keep(&self.engine, &launched.engine, &loaded.engine),
            partials: keep(&self.partials, &launched.partials, &loaded.partials),
            opus_size: keep(&self.opus_size, &launched.opus_size, &loaded.opus_size),
            ..self.clone()
        }
    }

    /// `connected` lists the devices there are now: a chosen device that is
    /// missing gives way to the system default for this session.
    fn validate(&self, connected: &[String]) -> Result<(Source, TranslateSettings)> {
        let from = self.from.clone().ok_or_else(|| anyhow!("Choose the spoken language first."))?;
        let translate = TranslateSettings {
            languages: Languages::new(from, self.to.clone())?,
            engine: self.engine,
            partials: self.partials,
            opus: OpusSettings { size: self.opus_size, threads: self.opus_threads },
            gemma: GemmaSettings { threads: self.gemma_threads },
        };
        let source = match &self.play {
            Some(path) => Source::File { path: path.clone(), pace: Pace::Live },
            None => Source::new(self.source, self.device.clone().filter(|d| connected.contains(d))),
        };
        Ok((source, translate))
    }

    /// The chosen device, if it is not connected now.
    fn missing_device<'a>(&'a self, connected: &[String]) -> Option<&'a str> {
        self.device.as_deref().filter(|d| self.play.is_none() && !connected.iter().any(|c| c == d))
    }
}

/// Reads one saved value; one that can no longer be read, such as an engine
/// since renamed, becomes its default rather than failing the whole group.
/// eframe saves in RON, so the value is taken as RON text and read again.
fn lenient<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned + Default,
{
    let raw: Box<ron::value::RawValue> = serde::Deserialize::deserialize(d)?;
    Ok(raw.into_rust().unwrap_or_default())
}

/// How the captions look. Can change while a session runs.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Look {
    font_size: f32,
    /// Background opacity, 0 to 1.
    opacity: f32,
    show_original: bool,
    always_on_top: bool,
    /// Hide the window whenever nothing is running and settings are closed.
    /// Off by default: a window that vanishes on Stop looks like a crash.
    hide_when_idle: bool,
    /// Follow the user onto every Space, or stay on one.
    #[cfg(target_os = "macos")]
    all_spaces: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            font_size: 22.0,
            opacity: 0.75,
            show_original: true,
            always_on_top: true,
            hide_when_idle: false,
            #[cfg(target_os = "macos")]
            all_spaces: false,
        }
    }
}

/// A session that has been started and not yet reported that it stopped.
struct Active {
    updates: Receiver<Update>,
    status: Status,
}

/// A running session of either mode.
enum Running {
    Captions(LiveSession),
    Speaking(SpeakSession),
}

impl Running {
    fn stop(&self) {
        match self {
            Self::Captions(s) => s.stop(),
            // The session's thread outlives it here, so only the phrase being
            // heard is finished; a new session never speaks over the old one.
            Self::Speaking(s) => s.interrupt(),
        }
    }
}

/// Where a session is. It holds the session until stop is asked for, so
/// only a running session can be stopped.
enum Status {
    Loading(Running),
    Listening {
        session: Running,
        device: String,
    },
    /// Stop was asked for; updates keep arriving until `Stopped`.
    Stopping,
}

impl Status {
    fn is_running(&self) -> bool {
        !matches!(self, Self::Stopping)
    }

    fn speaking(&self) -> Option<&SpeakSession> {
        match self {
            Self::Loading(Running::Speaking(s)) | Self::Listening { session: Running::Speaking(s), .. } => Some(s),
            _ => None,
        }
    }
}

/// What the menu bar menu (macOS) or tray menu (Windows) shows.
#[cfg(any(target_os = "macos", windows))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct MenuState {
    running: bool,
    #[cfg(target_os = "macos")]
    all_spaces: bool,
    speak_mode: bool,
    /// `Some` while speaking: whether it is muted.
    muted: Option<bool>,
}

struct App {
    store: ModelStore,
    form: Form,
    /// The form as read at launch, and as the command line left it: what
    /// [`Form::to_save`] needs to keep the command line's flags out of the
    /// saved settings.
    loaded: Form,
    launched: Form,
    look: Look,
    /// Devices for the chosen source kind, the default first.
    devices: Vec<String>,
    /// Microphones and output devices, for speaking; virtual microphones first.
    mics: Vec<String>,
    outputs: Vec<String>,
    /// The macOS voices, looked up with the devices.
    system_voices: Vec<VoiceChoice>,
    /// Messages from work done off the main thread, such as a voice preview.
    notes: (Sender<String>, Receiver<String>),
    /// A voice preview is playing.
    previewing: Arc<std::sync::atomic::AtomicBool>,
    active: Option<Active>,
    transcript: Transcript,
    /// Target languages of the latest session, in the order they were asked for.
    languages: Vec<Lang>,
    /// Notes and the last error, shown under the toolbar.
    messages: Vec<String>,
    /// The latest session's last minute of audio, kept after it ends so it
    /// can still be saved, until the next session starts.
    recent: Option<Arc<Recent>>,
    show_settings: bool,
    models: ModelsPage,
    /// The first launch's choice of language packs, shown in place of the
    /// captions until speech recognition is installed or it is skipped.
    setup: Option<Setup>,
    /// The Spaces setting the window was last given; `None` before the first frame.
    #[cfg(target_os = "macos")]
    spaces_applied: Option<bool>,
    /// What the menu bar menu last showed.
    #[cfg(target_os = "macos")]
    menu_shown: Option<MenuState>,
    /// Whether the window was last shown or hidden; `None` before the first frame.
    #[cfg(any(target_os = "macos", windows))]
    window_shown: Option<bool>,
    /// The user put the window away with its close button; the menu bar or
    /// tray brings it back.
    #[cfg(any(target_os = "macos", windows))]
    put_away: bool,
    /// Quit was chosen from the menu bar or tray, so closing the window must not be stopped.
    #[cfg(any(target_os = "macos", windows))]
    quitting: bool,
    /// The notification area icon. Without it, closing the window quits.
    #[cfg(windows)]
    tray: Option<windows::Tray>,
    /// What the tray last showed; `None` before the first frame.
    #[cfg(windows)]
    tray_shown: Option<MenuState>,
}

impl App {
    /// Settings saved last time, with `overrides` from the command line on top.
    fn new(cc: &eframe::CreationContext<'_>, store: ModelStore, overrides: &TranslateOverrides, play: Option<PathBuf>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        #[cfg(target_os = "macos")]
        macos::install_menu_bar(&cc.egui_ctx);
        #[cfg(windows)]
        let tray = windows::Tray::new(&cc.egui_ctx);
        // Unreadable or missing settings fall back to defaults.
        let loaded: Form = cc.storage.and_then(|s| eframe::get_value(s, FORM_KEY)).unwrap_or_default();
        let mut form = loaded.clone();
        form.apply(overrides);
        form.play = play;
        let launched = form.clone();
        let look: Look = cc.storage.and_then(|s| eframe::get_value(s, LOOK_KEY)).unwrap_or_default();
        if !look.always_on_top {
            cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(egui::WindowLevel::Normal));
        }
        let autostart = form.play.is_some();
        let models = ModelsPage::new(store.clone(), &cc.egui_ctx);
        let mut app = Self {
            setup: (!models.has_speech()).then(Setup::new),
            models,
            store,
            form,
            loaded,
            launched,
            look,
            #[cfg(target_os = "macos")]
            spaces_applied: None,
            #[cfg(target_os = "macos")]
            menu_shown: None,
            #[cfg(any(target_os = "macos", windows))]
            window_shown: None,
            #[cfg(any(target_os = "macos", windows))]
            put_away: false,
            #[cfg(any(target_os = "macos", windows))]
            quitting: false,
            #[cfg(windows)]
            tray_shown: None,
            devices: Vec::new(),
            mics: Vec::new(),
            outputs: Vec::new(),
            system_voices: Vec::new(),
            notes: unbounded(),
            previewing: Arc::default(),
            active: None,
            transcript: Transcript::new(KEEP_LINES),
            languages: Vec::new(),
            messages: Vec::new(),
            recent: None,
            show_settings: true,
            #[cfg(windows)]
            tray: None,
        };
        #[cfg(windows)]
        match tray {
            Ok(tray) => app.tray = Some(tray),
            Err(e) => app.messages.push(format!("Could not add the notification area icon: {e:#}")),
        }
        app.refresh_devices();
        if autostart {
            app.start(&cc.egui_ctx);
        }
        app
    }

    fn refresh_devices(&mut self) {
        self.system_voices = speak::system_voices();
        // The natural voices first: Premium, then Enhanced, then the rest.
        self.system_voices.sort_by_key(VoiceChoice::preference);
        match capture::device_names(self.form.source) {
            Ok(names) => self.devices = names,
            Err(e) => self.messages.push(format!("Could not list devices: {e:#}")),
        }
        match capture::device_names(SourceKind::Mic) {
            Ok(names) => self.mics = names,
            Err(e) => self.messages.push(format!("Could not list microphones: {e:#}")),
        }
        // Output devices are what system-audio capture lists.
        match capture::device_names(SourceKind::System) {
            Ok(mut names) => {
                names.sort_by_key(|n| !speak::is_virtual_mic(n));
                self.outputs = names;
            }
            Err(e) => self.messages.push(format!("Could not list output devices: {e:#}")),
        }
        // A chosen device that is not connected is kept, and shown as such:
        // it may only be unplugged. Only an output never chosen is filled in.
        let speak = &mut self.form.speak;
        if speak.output.is_none() {
            speak.output = self.outputs.iter().find(|n| speak::is_virtual_mic(n)).cloned();
        }
    }

    /// Starts captions. Whatever stops them from starting is shown in the
    /// settings, which also brings the window up when started from the tray
    /// or menu bar.
    fn start(&mut self, ctx: &egui::Context) {
        self.messages.clear();
        // The first launch's screen hides the captions, so show it instead.
        if self.setup.is_some() {
            self.show_settings = true;
            return;
        }
        if !self.models.has_speech() {
            self.open_models();
            return self.messages.push("Download speech recognition under Models first.".into());
        }
        let (tx, updates) = unbounded();
        let repaint = ctx.clone();
        let out = move |u| {
            let _ = tx.send(u);
            repaint.request_repaint();
        };
        let started = match self.form.mode {
            Mode::Captions => self.start_captions(out),
            Mode::Speak => self.start_speaking(out),
        };
        match started {
            Ok((session, languages)) => {
                self.transcript.clear();
                self.languages = languages;
                self.recent = Some(match &session {
                    Running::Captions(s) => s.recent(),
                    Running::Speaking(s) => s.recent(),
                });
                self.active = Some(Active { updates, status: Status::Loading(session) });
                self.show_settings = false;
            }
            Err(e) => {
                self.show_settings = true;
                self.messages.push(format!("{e:#}"));
            }
        }
    }

    /// The file given on the command line, if any, in place of live audio.
    fn played(&self) -> Option<Source> {
        self.form.play.as_ref().map(|path| Source::File { path: path.clone(), pace: Pace::Live })
    }

    fn start_captions(&self, out: impl Fn(Update) + Send + Sync + 'static) -> Result<(Running, Vec<Lang>)> {
        let (source, translate) = self.form.validate(&self.devices)?;
        if let Some(device) = self.form.missing_device(&self.devices) {
            self.notes.0.send(format!("{device} is not connected, so the system default is used.")).ok();
        }
        let languages = translate.languages.to().to_vec();
        let tuning = self.tuning(translate.languages.from())?;
        let session = LiveSession::start(self.store.clone(), source, translate, tuning, out)?;
        Ok((Running::Captions(session), languages))
    }

    /// Whether a voice is installed (a downloaded one, or on the Mac its own),
    /// which "Speak for me" needs.
    fn can_speak(&self) -> bool {
        self.models.has_voice() || !self.system_voices.is_empty()
    }

    fn start_speaking(&self, out: impl Fn(Update) + Send + Sync + 'static) -> Result<(Running, Vec<Lang>)> {
        let speak = &self.form.speak;
        let (translate, output) = speak.validate()?;
        if self.played().is_none() && !self.outputs.contains(&output) {
            bail!("{output} is not connected: connect it, or choose another device to speak into");
        }
        let languages = translate.languages.to().to_vec();
        let mic = match &speak.mic {
            Some(mic) if !self.mics.contains(mic) && self.played().is_none() => {
                self.notes.0.send(format!("{mic} is not connected, so the system default microphone is used.")).ok();
                None
            }
            mic => mic.clone(),
        };
        let source = self.played().unwrap_or_else(|| Source::new(SourceKind::Mic, mic));
        let tuning = self.tuning(translate.languages.from())?;
        let to = &languages[0];
        let voice = self.voice_to_use(to).with_context(|| format!("no voice for {to} is installed and allowed: open Models"))?;
        let session = SpeakSession::start(
            self.store.clone(),
            source,
            translate,
            tuning,
            speak::VoiceSettings { choice: voice, permit: self.permit(), threads: speak::VOICE_THREADS },
            &output,
            out,
        )?;
        if !speak::is_virtual_mic(&session.output) {
            self.notes.0.send(format!("{} does not look like a virtual microphone, so a meeting app cannot hear it.", session.output)).ok();
        }
        Ok((Running::Speaking(session), languages))
    }

    /// The user's word that they use livecap only non-commercially, if they gave it.
    fn permit(&self) -> Option<NonCommercialUse> {
        self.form.non_commercial.then(NonCommercialUse::agreed_by_user)
    }

    /// The installed voices that can speak `to`, the most natural first (see
    /// `VoiceChoice::preference`).
    fn voices_for(&self, to: Option<&Lang>) -> Vec<VoiceChoice> {
        let Some(to) = to else { return Vec::new() };
        let mut voices = speak::voices(self.models.installed(), &self.system_voices);
        voices.retain(|v| v.speaks(to));
        voices.sort_by_key(VoiceChoice::preference);
        voices
    }

    /// The voice that speaks `to`: the one chosen while it is installed, speaks
    /// it and is allowed; otherwise, or until one is chosen, the most natural
    /// one that is allowed.
    fn voice_to_use(&self, to: &Lang) -> Option<VoiceChoice> {
        speak::voice_to_use(self.form.speak.voice.as_ref(), &self.voices_for(Some(to)), to, self.permit().as_ref())
    }

    /// Plays the voice in use on this computer's speakers or headphones.
    fn preview_voice(&self) {
        match self.form.speak.target() {
            Ok(lang) => match self.voice_to_use(&lang) {
                Some(voice) => self.preview(voice, lang),
                None => drop(self.notes.0.send(format!("No voice for {lang} is installed and allowed: open Models."))),
            },
            Err(e) => drop(self.notes.0.send(format!("{e:#}"))),
        }
    }

    /// Plays `voice` speaking `lang` on this computer's speakers or headphones.
    fn preview(&self, voice: VoiceChoice, lang: Lang) {
        use std::sync::atomic::Ordering;
        let (store, notes, previewing) = (self.store.clone(), self.notes.0.clone(), self.previewing.clone());
        let permit = self.permit();
        previewing.store(true, Ordering::Relaxed);
        let spawned = std::thread::Builder::new().name("preview".into()).spawn(move || {
            if let Err(e) = speak::preview(&store, &lang, voice, permit) {
                let _ = notes.send(format!("Could not preview the voice: {e:#}"));
            }
            previewing.store(false, Ordering::Relaxed);
        });
        if spawned.is_err() {
            self.previewing.store(false, Ordering::Relaxed);
        }
    }

    fn speaking(&self) -> Option<&SpeakSession> {
        self.active.as_ref().and_then(|a| a.status.speaking())
    }

    /// For the Mac menu bar and the Windows tray; the window's own button
    /// reads the state for its label.
    #[cfg(any(target_os = "macos", windows))]
    fn toggle_mute(&self) {
        if let Some(s) = self.speaking() {
            s.set_muted(!s.is_muted());
        }
    }

    /// Saves the last minute of audio into the recordings folder and shows
    /// the file, or says why it could not, in the settings, which also brings
    /// the window up when saved from the tray or menu bar.
    fn save_recording(&mut self) {
        let saved = match &self.recent {
            None => Err(anyhow!("there is no audio to save until captions have been started")),
            Some(recent) => recording::default_dir().and_then(|dir| recent.save(&dir)),
        };
        match saved {
            Ok(wav) => {
                self.messages.push(format!("Saved the last minute of audio to {}", wav.display()));
                reveal(&wav);
            }
            Err(e) => {
                self.show_settings = true;
                self.messages.push(format!("Could not save the audio: {e:#}"));
            }
        }
    }

    fn stop(&mut self) {
        if let Some(active) = &mut self.active {
            match std::mem::replace(&mut active.status, Status::Stopping) {
                // A speaking session finishes the phrase being heard on its own thread.
                Status::Loading(session) | Status::Listening { session, .. } => session.stop(),
                Status::Stopping => {}
            }
        }
    }

    /// Applies whatever the session has reported since the last frame.
    fn drain_updates(&mut self) {
        self.messages.extend(self.notes.1.try_iter());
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
                        self.messages.push(format!("{dropped_buffers} audio buffers were dropped because recognition fell behind."));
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
                    None => {
                        self.put_away = false;
                        self.start(ctx);
                    }
                    Some(Active { status, .. }) if status.is_running() => self.stop(),
                    Some(_) => {} // already stopping
                },
                MenuAction::MoveHere => {
                    self.put_away = false;
                    macos::move_here(frame);
                }
                MenuAction::ToggleAllSpaces => self.look.all_spaces = !self.look.all_spaces,
                MenuAction::Settings => {
                    self.put_away = false;
                    self.show_settings = true;
                    macos::move_here(frame);
                }
                MenuAction::SaveRecording => self.save_recording(),
                MenuAction::ToggleMute => self.toggle_mute(),
                MenuAction::Models => self.open_models(),
                MenuAction::Quit => {
                    self.quitting = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        // The window's close button puts the app away rather than quitting it:
        // it stops captions and hides the window, until the user brings it back.
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.stop();
            self.show_settings = false;
            self.models.open = false;
            self.put_away = true;
        }
        let all = self.look.all_spaces;
        if self.spaces_applied != Some(all) {
            macos::set_all_spaces(frame, all);
            self.spaces_applied = Some(all);
        }
        let shown = MenuState {
            running: self.active.as_ref().is_some_and(|a| a.status.is_running()),
            all_spaces: all,
            speak_mode: self.form.mode == Mode::Speak,
            muted: self.speaking().map(SpeakSession::is_muted),
        };
        if self.menu_shown != Some(shown) {
            macos::update_menu_bar(shown);
            self.menu_shown = Some(shown);
        }
        let wanted = self.window_wanted();
        if self.window_shown != Some(wanted) {
            macos::set_shown(frame, wanted);
            self.window_shown = Some(wanted);
        }
    }

    /// Acts on tray icon clicks, and keeps the tray and window in step, as
    /// `menu_bar` does on macOS.
    #[cfg(windows)]
    fn tray(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        use windows::TrayAction;
        windows::remember_window(frame);
        if self.tray.is_none() {
            return;
        }
        for action in windows::take_tray_actions() {
            // `act` already showed the window for these.
            if matches!(action, TrayAction::Settings | TrayAction::Models | TrayAction::ToggleCaptions) {
                self.window_shown = Some(true);
            }
            match action {
                TrayAction::ToggleCaptions => match &self.active {
                    None => {
                        self.put_away = false;
                        self.start(ctx);
                    }
                    Some(Active { status, .. }) if status.is_running() => self.stop(),
                    Some(_) => {} // already stopping
                },
                TrayAction::Settings => {
                    self.put_away = false;
                    self.show_settings = true;
                }
                TrayAction::SaveRecording => self.save_recording(),
                TrayAction::ToggleMute => self.toggle_mute(),
                TrayAction::Models => self.open_models(),
                TrayAction::Quit => {
                    self.quitting = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        // The window's close button puts the app away rather than quitting it:
        // it stops captions and hides the window, until the user brings it back.
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.stop();
            self.show_settings = false;
            self.models.open = false;
            self.put_away = true;
        }
        let shown = MenuState {
            running: self.active.as_ref().is_some_and(|a| a.status.is_running()),
            speak_mode: self.form.mode == Mode::Speak,
            muted: self.speaking().map(SpeakSession::is_muted),
        };
        if self.tray_shown != Some(shown)
            && let Some(tray) = &self.tray
        {
            tray.show(shown);
            self.tray_shown = Some(shown);
        }
        let wanted = self.window_wanted();
        if self.window_shown != Some(wanted) {
            if wanted {
                windows::set_shown(true);
            } else {
                windows::hide_into(self.tray.as_ref().and_then(windows::Tray::rect));
            }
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
            if let Some(s) = self.speaking() {
                let muted = s.is_muted();
                let label = if muted { "🔈 Unmute" } else { "🔇 Mute" };
                if ui.button(label).on_hover_text("Stop speaking, and drop anything not yet said").clicked() {
                    s.set_muted(!muted);
                }
            }
            ui.toggle_value(&mut self.show_settings, "⚙ Settings");
            if ui.button("Clear").clicked() {
                self.transcript.clear();
            }
            let save = ui
                .add_enabled(self.recent.is_some(), egui::Button::new("Save audio"))
                .on_hover_text("Save the last minute of audio and its captions, for debugging");
            if save.clicked() {
                self.save_recording();
            }
            let status = match self.active.as_ref().map(|a| &a.status) {
                None => "Stopped".to_owned(),
                Some(Status::Loading(_)) => "Loading models…".to_owned(),
                Some(Status::Listening { session: Running::Speaking(s), device }) => {
                    let to = self.languages.first().map(Lang::to_string).unwrap_or_default();
                    let muted = if s.is_muted() { " (muted)" } else { "" };
                    format!("Listening to {device}, speaking {to} into {}{muted}", s.output)
                }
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
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.form.mode, Mode::Captions, "Captions");
                let can_speak = self.can_speak();
                ui.add_enabled_ui(can_speak, |ui| {
                    ui.selectable_value(&mut self.form.mode, Mode::Speak, "Speak for me")
                        .on_hover_text("Translate what you say and speak it into a meeting app's microphone")
                        .on_disabled_hover_text("Needs a voice: download one under Models, in Speech");
                });
            });
            ui.separator();
        });
        if self.form.mode == Mode::Speak {
            ui.add_enabled_ui(idle, |ui| self.speak_settings(ui));
            ui.separator();
            self.models_section(ui);
        } else {
            self.caption_settings(ui, idle);
        }
        ui.separator();
        self.look_settings(ui);
    }

    fn speak_settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Speak for me");
        ui.label(RichText::new("Translates what you say and speaks it into a virtual microphone for meeting apps.").weak());
        if let Some(path) = &self.form.play {
            ui.label(format!("Playing {}", path.display()));
        }
        let heard = self.heard_options();
        let mut into = self.target_options(self.form.speak.from.as_ref(), self.form.speak.engine);
        into.retain(|l| speak::some_voice_speaks(l) || self.system_voices.iter().any(|v| v.speaks(l)));
        let connected = |name: &String, devices: &[String]| {
            if devices.contains(name) { name.clone() } else { format!("{name} (not connected)") }
        };
        let (mut more_from, mut more_into) = (None, None);
        let voices = self.voices_for(self.form.speak.to.as_ref());
        let permit = self.permit();
        // The voice that would speak: the one chosen, or while none is chosen
        // (or it cannot be used now) the best one, found again each time so
        // that a better voice installed later is used.
        let in_use = self.form.speak.to.as_ref().and_then(|to| self.voice_to_use(to));
        let automatic = in_use.is_some() && in_use.as_ref() != self.form.speak.voice.as_ref();
        let (recognizers, recognizer) = (self.models.recognizers(), self.recognizer());
        let chosen_recognizer = &mut self.form.recognizer;
        let speak = &mut self.form.speak;
        let (mut refresh, mut preview) = (false, false);
        let busy = self.previewing.load(std::sync::atomic::Ordering::Relaxed);
        egui::Grid::new("speak").num_columns(2).show(ui, |ui| {
            let label = ui.label("Microphone");
            ui.horizontal(|ui| {
                let shown = speak.mic.as_ref().map_or_else(|| "System default".into(), |m| connected(m, &self.mics));
                let mic = egui::ComboBox::from_id_salt("mic").selected_text(shown).width(200.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut speak.mic, None, "System default");
                    for name in &self.mics {
                        ui.selectable_value(&mut speak.mic, Some(name.clone()), name);
                    }
                });
                mic.response.labelled_by(label.id);
                refresh |= refresh_button(ui).clicked();
            });
            ui.end_row();
            let label = ui.label("Recognition");
            recognizer_choice(ui, "speak-recognizer", chosen_recognizer, &recognizers, recognizer).labelled_by(label.id);
            ui.end_row();
            let label = ui.label("You speak");
            more_from = lang_pick::one(
                ui,
                "speak-from",
                &label,
                &mut speak.from,
                &heard,
                heard_absent(&heard),
                heard.is_empty().then_some("Download speech recognition…"),
            );
            ui.end_row();
            let label = ui.label("Speak in");
            more_into = lang_pick::one(ui, "speak-to", &label, &mut speak.to, &into, "not downloaded", Some("For more languages…"));
            ui.end_row();
            let label = ui.label("Engine");
            engine_choice(ui, "speak-engine", &mut speak.engine).labelled_by(label.id);
            ui.end_row();
            let voice_label = ui.label("Voice");
            ui.horizontal(|ui| {
                let label = |v: &VoiceChoice| match v.terms() {
                    Terms::NonCommercial => format!("{}  · non-commercial", v.describe()),
                    _ => v.describe(),
                };
                let shown = match &in_use {
                    Some(v) if automatic => format!("Automatic: {}", label(v)),
                    Some(v) => label(v),
                    None => "No voice installed".into(),
                };
                let voice = egui::ComboBox::from_id_salt("voice").selected_text(shown).width(240.0).show_ui(ui, |ui| {
                    if voices.is_empty() {
                        ui.label("No voice for this language is installed: open Models below.");
                    }
                    ui.selectable_value(&mut speak.voice, None, "Automatic: the most natural voice allowed")
                        .on_hover_text("Uses the best voice installed for the language, including ones installed later");
                    for v in &voices {
                        let usable = speak::allowed(v, permit.as_ref());
                        ui.add_enabled_ui(usable, |ui| ui.selectable_value(&mut speak.voice, Some(v.clone()), label(v)))
                            .response
                            .on_disabled_hover_text("Licensed only for non-commercial use: allow non-commercial voices below");
                    }
                });
                voice.response.labelled_by(voice_label.id);
                preview = ui
                    .add_enabled(!busy, egui::Button::new("▶ Preview"))
                    .on_hover_text("Hear this voice on your own speakers or headphones")
                    .clicked();
            });
            ui.end_row();
            ui.label("");
            ui.checkbox(&mut self.form.non_commercial, "Allow non-commercial voices")
                .on_hover_text("Some voices are licensed only for non-commercial use. Tick this only if that is how you use livecap.");
            ui.end_row();
            let label = ui.label("Speak into");
            let shown = speak.output.as_ref().map_or_else(|| "Choose…".into(), |o| connected(o, &self.outputs));
            let output = egui::ComboBox::from_id_salt("output").selected_text(shown).width(200.0).show_ui(ui, |ui| {
                for name in &self.outputs {
                    let label = if speak::is_virtual_mic(name) { format!("{name}  (virtual mic)") } else { name.clone() };
                    ui.selectable_value(&mut speak.output, Some(name.clone()), label);
                }
            });
            output.response.labelled_by(label.id);
            ui.end_row();
        });
        if refresh {
            self.refresh_devices();
        }
        if preview {
            self.preview_voice();
        }
        if more_from.is_some() {
            self.models.open_at(Tab::Transcription, self.form.speak.from.as_ref(), "", self.form.speak.to.as_ref());
        }
        if let Some(search) = more_into {
            // Every pair from the language spoken, or into the language searched for.
            let to = Lang::find(&search).map(|l| l.to_string()).unwrap_or_default();
            self.models.open_at(Tab::Translation, self.form.speak.from.as_ref(), &to, self.form.speak.to.as_ref());
        }
        let warn = |ui: &mut egui::Ui, text: String| ui.label(RichText::new(text).color(Color32::from_rgb(255, 190, 90)));
        match &self.form.speak.output {
            None => {
                warn(ui, "No virtual microphone found. Install BlackHole (Mac) or VB-CABLE (Windows), then press ⟳.".into());
            }
            Some(o) if !self.outputs.contains(o) => {
                warn(ui, format!("{o} is not connected. Connect it and press ⟳, or choose another device."));
            }
            Some(o) if !speak::is_virtual_mic(o) => {
                warn(ui, format!("{o} is not a virtual microphone, so a meeting app cannot hear it."));
            }
            Some(o) => {
                ui.label(
                    RichText::new(format!(
                        "In the meeting app, choose {o} as the microphone. Wear headphones, so other people's \
                         voices are not translated as yours."
                    ))
                    .weak(),
                );
            }
        }
    }

    fn caption_settings(&mut self, ui: &mut egui::Ui, idle: bool) {
        ui.add_enabled_ui(idle, |ui| {
            let listen = ui.heading("Listen to");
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
                let shown = match (&self.form.device, self.form.missing_device(&self.devices)) {
                    (_, Some(missing)) => format!("{missing} (not connected)"),
                    (Some(device), None) => device.clone(),
                    (None, None) => "System default".into(),
                };
                let device = egui::ComboBox::from_id_salt("device").selected_text(shown).width(220.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.form.device, None, "System default");
                    for name in &self.devices {
                        ui.selectable_value(&mut self.form.device, Some(name.clone()), name);
                    }
                });
                device.response.labelled_by(listen.id);
                if refresh_button(ui).clicked() {
                    self.refresh_devices();
                }
            });

            ui.separator();
            ui.heading("Translate");
            let (heard, into) = (self.heard_options(), self.target_options(self.form.from.as_ref(), self.form.engine));
            let (installed, in_use) = (self.models.recognizers(), self.recognizer());
            let (mut more_from, mut more_into) = (None, None);
            egui::Grid::new("translate").num_columns(2).show(ui, |ui| {
                let label = ui.label("Recognition");
                recognizer_choice(ui, "recognizer", &mut self.form.recognizer, &installed, in_use).labelled_by(label.id);
                ui.end_row();
                let label = ui.label("Spoken language");
                more_from = lang_pick::one(
                    ui,
                    "from",
                    &label,
                    &mut self.form.from,
                    &heard,
                    heard_absent(&heard),
                    heard.is_empty().then_some("Download speech recognition…"),
                );
                ui.end_row();
                let label = ui.label("Into");
                more_into = lang_pick::many(ui, "to", &label, &mut self.form.to, &into, Some("For more languages…"));
                ui.end_row();
                let label = ui.label("Engine");
                engine_choice(ui, "engine", &mut self.form.engine).labelled_by(label.id);
                ui.end_row();
                let label = ui.label("While speaking");
                let shown = match self.form.partials {
                    Partials::Off => "Don't translate",
                    Partials::Auto => "Automatic",
                    Partials::With(e) => engine_name(e),
                };
                let partials = egui::ComboBox::from_id_salt("partials").selected_text(shown).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.form.partials, Partials::Auto, "Automatic");
                    for e in engines() {
                        ui.selectable_value(&mut self.form.partials, Partials::With(e), engine_name(e));
                    }
                    ui.selectable_value(&mut self.form.partials, Partials::Off, "Don't translate")
                        .on_hover_text("Translate only finished sentences");
                });
                partials.response.labelled_by(label.id);
                ui.end_row();
                ui.label("Opus-MT size");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.form.opus_size, OpusSize::Big, "Big");
                    ui.radio_value(&mut self.form.opus_size, OpusSize::Base, "Base");
                });
                ui.end_row();
            });
            if more_from.is_some() {
                self.models.open_at(Tab::Transcription, self.form.from.as_ref(), "", self.form.speak.to.as_ref());
            }
            if let Some(search) = more_into {
                // Every pair from the spoken language, or into the language searched for.
                let to = Lang::find(&search).map(|l| l.to_string()).unwrap_or_default();
                self.models.open_at(Tab::Translation, self.form.from.as_ref(), &to, self.form.speak.to.as_ref());
            }
        });

        ui.separator();
        self.models_section(ui);
    }

    fn models_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Models");
        if !self.models.has_speech() {
            ui.label(RichText::new("Speech recognition is not installed yet.").color(Color32::from_rgb(255, 190, 90)));
        }
        if ui.button("Open Models…").on_hover_text("Download, delete and try models and voices").clicked() {
            self.open_models();
        }
    }

    /// Whether the window should be on screen: unless the user put it away,
    /// or, with "hide when idle", nothing is running and settings are closed.
    #[cfg(any(target_os = "macos", windows))]
    fn window_wanted(&self) -> bool {
        let busy = self.active.is_some() || self.show_settings || self.models.open;
        window_wanted(self.put_away, self.look.hide_when_idle, busy)
    }

    /// Opens the Models page on the tab that matters most now.
    fn open_models(&mut self) {
        #[cfg(any(target_os = "macos", windows))]
        {
            self.put_away = false;
        }
        let speaking = self.form.mode == Mode::Speak;
        let tab = if !self.models.has_speech() {
            Tab::Transcription
        } else if speaking {
            Tab::Speech
        } else {
            Tab::Translation
        };
        let speak = &self.form.speak;
        let (from, to) = if speaking { (speak.from.as_ref(), speak.to.as_ref()) } else { (self.form.from.as_ref(), self.form.to.first()) };
        self.models.open_at(tab, from, &to.map(Lang::to_string).unwrap_or_default(), speak.to.as_ref());
    }

    fn look_settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Look");
        ui.add(egui::Slider::new(&mut self.look.font_size, 12.0..=48.0).text("Text size"));
        ui.add(egui::Slider::new(&mut self.look.opacity, 0.0..=1.0).text("Background"));
        ui.checkbox(&mut self.look.show_original, "Show the original as well as translations");
        if ui.checkbox(&mut self.look.always_on_top, "Keep on top of other windows").changed() {
            let level = if self.look.always_on_top { egui::WindowLevel::AlwaysOnTop } else { egui::WindowLevel::Normal };
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
        }
        #[cfg(any(target_os = "macos", windows))]
        ui.checkbox(&mut self.look.hide_when_idle, "Hide the window when nothing is running").on_hover_text(if cfg!(windows) {
            "After Stop, or when settings close, the window goes to the tray icon. Click the icon to bring it back."
        } else {
            "After Stop, or when settings close, the window goes to the menu bar icon. Click the icon to bring it back."
        });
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

impl App {
    /// The recognizer to use: the one chosen if it is downloaded, otherwise
    /// the first that is. `None` while none is.
    fn recognizer(&self) -> Option<Recognizer> {
        recognizer_to_use(self.form.recognizer, &self.models.recognizers())
    }

    /// The tuning for a session that hears `spoken`: the defaults, with the
    /// recognizer to use, once it is known to hear `spoken`.
    fn tuning(&self, spoken: &Lang) -> Result<Tuning> {
        let recognizer = self.recognizer().context("Download speech recognition under Models first.")?;
        if let Some(why) = unheard(recognizer, spoken, &self.models.recognizers()) {
            bail!(why);
        }
        Ok(Tuning { recognizer, ..Tuning::default() })
    }

    /// The spoken languages to choose from: those the recognizer in use
    /// hears, once one is downloaded.
    fn heard_options(&self) -> Vec<Lang> {
        self.recognizer().map(Recognizer::languages).unwrap_or_default()
    }

    /// The languages the chosen engine can translate the spoken language
    /// into with what is downloaded: any, for TranslateGemma or Apple
    /// Translation; for Opus-MT, those with a model from the spoken language.
    fn target_options(&self, from: Option<&Lang>, engine: Engine) -> Vec<Lang> {
        let any = match engine {
            #[cfg(target_os = "macos")]
            Engine::Apple => true,
            Engine::Gemma => self.models.installed().contains(&Model::Gemma),
            Engine::OpusMt => false,
        };
        let mut langs: Vec<Lang> = if any {
            Lang::named()
        } else {
            let mut langs: Vec<Lang> = self
                .models
                .installed()
                .iter()
                .filter_map(|m| match m {
                    Model::OpusMt(pair) if Some(&pair.from) == from => Some(pair.to.clone()),
                    _ => None,
                })
                .collect();
            langs.sort_by_key(Lang::label);
            langs.dedup();
            langs
        };
        langs.retain(|l| Some(l) != from);
        langs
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

/// The ⟳ button, named for screen readers, which would otherwise read the symbol.
fn refresh_button(ui: &mut egui::Ui) -> egui::Response {
    let button = ui.small_button("⟳").on_hover_text("Look for devices again");
    button.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::Button, true, "Look for devices again"));
    button
}

/// How a spoken language the recognizer does not hear is marked in the list.
fn heard_absent(heard: &[Lang]) -> &'static str {
    if heard.is_empty() { "not downloaded" } else { "not heard by this Recognition" }
}

/// Why `recognizer` cannot be used for `spoken`, in the window's words, with
/// what to do instead; `None` if it hears it.
fn unheard(recognizer: Recognizer, spoken: &Lang, installed: &[Recognizer]) -> Option<String> {
    if recognizer.hears(spoken) {
        return None;
    }
    let other = match Recognizer::suggestion(spoken, installed) {
        Some(Suggestion::Installed(r)) => format!(", or choose {} under Recognition", r.title()),
        Some(Suggestion::Download(r)) => format!(", or download {} under Models > Transcription", r.title()),
        None => String::new(),
    };
    Some(format!("{} does not hear {}: choose another spoken language{other}.", recognizer.title(), spoken.label()))
}

/// Whether the window should be on screen. `busy`: a session is running,
/// or settings or the Models page are open.
#[cfg(any(target_os = "macos", windows, test))]
fn window_wanted(put_away: bool, hide_when_idle: bool, busy: bool) -> bool {
    !put_away && (busy || !hide_when_idle)
}

/// The recognizer to use: `chosen` if it is `installed`, otherwise the first
/// that is. `None` while none is.
fn recognizer_to_use(chosen: Recognizer, installed: &[Recognizer]) -> Option<Recognizer> {
    if installed.contains(&chosen) { Some(chosen) } else { installed.first().copied() }
}

/// A drop-down of the downloaded recognizers, showing `in_use`, the one
/// sessions would use. Returns its response, to name it for screen readers.
fn recognizer_choice(
    ui: &mut egui::Ui,
    id: &str,
    choice: &mut Recognizer,
    installed: &[Recognizer],
    in_use: Option<Recognizer>,
) -> egui::Response {
    let shown = in_use.map_or_else(|| "Not downloaded".into(), Recognizer::title);
    egui::ComboBox::from_id_salt(id)
        .selected_text(shown)
        .width(200.0)
        .show_ui(ui, |ui| {
            for &r in installed {
                let hint = match r {
                    Recognizer::Parakeet => "25 European languages; the fastest",
                    Recognizer::Whisper(_) => "About 100 languages, told which one it hears; slower",
                };
                ui.selectable_value(choice, r, r.title()).on_hover_text(hint);
            }
            ui.label(RichText::new("More under Models > Transcription").weak());
        })
        .response
}

/// A drop-down of the engines. Returns its response, to name it for screen readers.
fn engine_choice(ui: &mut egui::Ui, id: &str, engine: &mut Engine) -> egui::Response {
    egui::ComboBox::from_id_salt(id)
        .selected_text(engine_name(*engine))
        .show_ui(ui, |ui| {
            for e in engines() {
                ui.selectable_value(engine, e, engine_name(e));
            }
        })
        .response
}

impl eframe::App for App {
    /// Called by eframe on exit and every so often while running.
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, FORM_KEY, &self.form.to_save(&self.loaded, &self.launched));
        eframe::set_value(storage, LOOK_KEY, &self.look);
    }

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
        // Speaking needs a voice: without one (never downloaded, or deleted),
        // the window shows captions.
        if self.form.mode == Mode::Speak && self.active.is_none() && !self.can_speak() {
            self.form.mode = Mode::Captions;
        }
        #[cfg(target_os = "macos")]
        self.menu_bar(ctx, frame);
        #[cfg(windows)]
        self.tray(ctx, frame);
        #[cfg(not(any(target_os = "macos", windows)))]
        let _ = (ctx, frame);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let alpha = (self.look.opacity * 255.0).round() as u8;
        let background = Color32::from_black_alpha(alpha);

        if let Some(mut setup) = self.setup.take() {
            let outcome = egui::CentralPanel::no_frame()
                .frame(egui::Frame::new().fill(Color32::from_black_alpha(alpha.max(200))).inner_margin(12.0))
                .show(ui, |ui| self.models.setup_ui(ui, &mut setup))
                .inner;
            match outcome {
                SetupOutcome::Choosing => self.setup = Some(setup),
                SetupOutcome::Skipped => self.open_models(),
                SetupOutcome::Done { languages, gemma } => {
                    // Translate into what was chosen, unless "Into" was already set.
                    if self.form.to.is_empty() {
                        self.form.to = languages;
                    }
                    if gemma {
                        self.form.engine = Engine::Gemma;
                    } else if self.form.engine == Engine::Gemma {
                        // Not downloaded, so Opus-MT, which the packs bring.
                        self.form.engine = Engine::OpusMt;
                    }
                }
            }
            return;
        }
        if self.models.open {
            let shared = Shared {
                non_commercial: &mut self.form.non_commercial,
                voice: &mut self.form.speak.voice,
                speak_to: &mut self.form.speak.to,
                system_voices: &self.system_voices,
                running: self.active.is_some(),
                previewing: self.previewing.load(std::sync::atomic::Ordering::Relaxed),
            };
            let frame = egui::Frame::new().fill(Color32::from_black_alpha(alpha.max(200)));
            let requests = egui::CentralPanel::no_frame().frame(frame).show(ui, |ui| self.models.show(ui, shared)).inner;
            for request in requests {
                match request {
                    Request::Preview(voice, lang) => self.preview(voice, lang),
                }
            }
            return;
        }
        egui::Panel::top("toolbar").frame(egui::Frame::new().fill(background).inner_margin(6.0)).show(ui, |ui| self.toolbar(ui));
        if self.show_settings {
            egui::Panel::left("settings")
                .frame(egui::Frame::new().fill(Color32::from_black_alpha(alpha.max(200))).inner_margin(8.0))
                .resizable(false)
                .show(ui, |ui| egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui)));
        }
        egui::CentralPanel::no_frame().frame(egui::Frame::new().fill(background).inner_margin(10.0)).show(ui, |ui| self.captions(ui));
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

/// Languages in saved settings, as text: "es", or "fr, es" for several, as
/// earlier versions saved them, so their settings still load. A code no
/// longer understood is left out.
mod saved_langs {
    use crate::translate::Lang;

    fn parse(text: &str) -> Vec<Lang> {
        let mut langs: Vec<Lang> = Vec::new();
        for lang in text.split(',').filter_map(Lang::find) {
            if !langs.contains(&lang) {
                langs.push(lang);
            }
        }
        langs
    }

    pub mod one {
        use serde::{Deserialize, Deserializer, Serializer};

        use crate::translate::Lang;

        pub fn serialize<S: Serializer>(lang: &Option<Lang>, s: S) -> Result<S::Ok, S::Error> {
            s.serialize_str(lang.as_ref().map_or("", Lang::as_str))
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Lang>, D::Error> {
            Ok(super::parse(&String::deserialize(d)?).into_iter().next())
        }
    }

    pub mod many {
        use serde::{Deserialize, Deserializer, Serializer};

        use crate::translate::Lang;

        pub fn serialize<S: Serializer>(langs: &[Lang], s: S) -> Result<S::Ok, S::Error> {
            s.serialize_str(&langs.iter().map(Lang::as_str).collect::<Vec<_>>().join(", "))
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Lang>, D::Error> {
            Ok(super::parse(&String::deserialize(d)?))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[derive(serde::Serialize, serde::Deserialize)]
        struct Saved {
            #[serde(with = "one")]
            from: Option<Lang>,
            #[serde(with = "many")]
            to: Vec<Lang>,
        }

        #[test]
        fn languages_are_saved_as_text_and_bad_codes_are_left_out() {
            let saved: Saved = serde_json::from_str(r#"{"from": " es", "to": "fr, xx!, de, fr,"}"#).unwrap();
            assert_eq!(saved.from, Some("es".parse().unwrap()));
            assert_eq!(saved.to, parse("fr, de"));
            assert_eq!(serde_json::to_string(&saved).unwrap(), r#"{"from":"es","to":"fr, de"}"#);
            let none: Saved = serde_json::from_str(r#"{"from": "", "to": ""}"#).unwrap();
            assert_eq!((none.from, none.to.len()), (None, 0));
        }
    }
}

#[cfg(test)]
mod form_tests {
    use super::*;

    fn lang(code: &str) -> Lang {
        code.parse().unwrap()
    }

    /// Saved settings: Spanish spoken, into French and German, Opus-MT.
    fn saved() -> Form {
        Form { from: Some(lang("es")), to: vec![lang("fr"), lang("de")], engine: Engine::OpusMt, ..Form::default() }
    }

    #[test]
    fn a_value_that_cannot_be_read_falls_back_alone() {
        let text = ron::to_string(&Form { partials: Partials::With(Engine::OpusMt), ..saved() }).unwrap();
        let back: Form = ron::from_str(&text).unwrap();
        assert_eq!((back.engine, back.partials), (Engine::OpusMt, Partials::With(Engine::OpusMt)));
        let broken = text.replace("engine:OpusMt", "engine:Martian").replace("With(OpusMt)", "With(Martian)");
        assert_ne!(broken, text);
        let back: Form = ron::from_str(&broken).unwrap();
        assert_eq!((back.engine, back.partials), (Engine::default(), Partials::default()));
        assert_eq!((back.from, back.to), (Some(lang("es")), vec![lang("fr"), lang("de")]));
    }

    #[test]
    fn from_on_the_command_line_drops_it_from_the_saved_targets() {
        let mut form = saved();
        form.apply(&TranslateOverrides { from: Some(lang("fr")), ..Default::default() });
        assert_eq!(form.to, [lang("de")]);
        assert!(form.validate(&[]).is_ok());
        // Given together, both are kept as given.
        let mut form = saved();
        form.apply(&TranslateOverrides { from: Some(lang("fr")), to: Some(vec![lang("fr")]), ..Default::default() });
        assert_eq!(form.to, [lang("fr")]);
    }

    #[test]
    fn command_line_flags_are_saved_only_once_changed() {
        let loaded = saved();
        let mut form = loaded.clone();
        let threads = NonZeroU16::new(7).unwrap();
        form.apply(&TranslateOverrides {
            to: Some(vec![lang("it")]),
            engine: Some(Engine::Gemma),
            opus_threads: Some(threads),
            ..Default::default()
        });
        let launched = form.clone();
        let (_, settings) = form.validate(&[]).unwrap();
        assert_eq!(settings.opus.threads, threads);
        // Left as the flags set them: the saved settings stay.
        let kept = form.to_save(&loaded, &launched);
        assert_eq!((kept.to, kept.engine), (loaded.to.clone(), Engine::OpusMt));
        // Changed by the user: saved.
        form.engine = Engine::OpusMt;
        form.to.push(lang("pt"));
        form.opus_size = OpusSize::Base;
        let kept = form.to_save(&loaded, &launched);
        assert_eq!(kept.to, [lang("it"), lang("pt")]);
        assert_eq!(kept.opus_size, OpusSize::Base);
    }

    #[test]
    fn a_missing_device_is_kept_and_the_default_used() {
        let form = Form { source: SourceKind::Mic, device: Some("USB mic".into()), ..saved() };
        assert_eq!(form.missing_device(&["Built-in".into()]), Some("USB mic"));
        assert_eq!(form.missing_device(&["USB mic".into()]), None);
        let (source, _) = form.validate(&["Built-in".into()]).unwrap();
        assert!(matches!(source, Source::Microphone { device: None }), "{source:?}");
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
        fn livecap_menu_bar_update(running: bool, all_spaces: bool, speak_mode: bool, can_mute: bool, muted: bool);
        fn livecap_show_error(message: *const std::ffi::c_char);
    }

    pub fn show_error(message: &str) {
        let message = std::ffi::CString::new(message.replace('\0', " ")).expect("NULs were replaced");
        // SAFETY: the string outlives the call, which copies it.
        unsafe { livecap_show_error(message.as_ptr()) };
    }

    /// A menu bar menu choice. The numbers match `MenuAction` in Window.swift.
    #[derive(Clone, Copy, Debug)]
    pub enum MenuAction {
        ToggleCaptions,
        MoveHere,
        ToggleAllSpaces,
        Settings,
        Quit,
        SaveRecording,
        ToggleMute,
        Models,
    }

    impl MenuAction {
        fn from_swift(n: i32) -> Option<Self> {
            Some(match n {
                1 => Self::ToggleCaptions,
                2 => Self::MoveHere,
                3 => Self::ToggleAllSpaces,
                4 => Self::Settings,
                5 => Self::Quit,
                6 => Self::SaveRecording,
                7 => Self::ToggleMute,
                8 => Self::Models,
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

    pub fn update_menu_bar(state: super::MenuState) {
        let super::MenuState { running, all_spaces, speak_mode, muted } = state;
        // SAFETY: called on the main thread.
        unsafe { livecap_menu_bar_update(running, all_spaces, speak_mode, muted.is_some(), muted == Some(true)) }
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

#[cfg(windows)]
mod windows {
    //! The notification area (tray) icon, standing in for the macOS menu bar
    //! icon, and showing and hiding the window. Windows sends the tray's clicks
    //! to the main thread, through the message loop eframe runs.

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicIsize, Ordering};

    use anyhow::{Context as _, Result};
    use eframe::egui;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowRect, SPI_GETCLIENTAREAANIMATION, SW_HIDE, SW_SHOW, SWP_NOACTIVATE, SWP_NOZORDER, SetForegroundWindow, SetWindowPos,
        ShowWindow, SystemParametersInfoW,
    };

    /// A tray choice, acted on at the next frame.
    #[derive(Clone, Copy, Debug)]
    pub enum TrayAction {
        ToggleCaptions,
        Settings,
        SaveRecording,
        ToggleMute,
        Models,
        Quit,
    }

    static ACTIONS: Mutex<Vec<TrayAction>> = Mutex::new(Vec::new());
    /// The window's HWND, or 0 before the first frame.
    static WINDOW: AtomicIsize = AtomicIsize::new(0);

    pub struct Tray {
        icon: TrayIcon,
        toggle: MenuItem,
        mute: CheckMenuItem,
    }

    impl Tray {
        /// Where the icon is on screen, in pixels, if Windows says.
        pub fn rect(&self) -> Option<RECT> {
            let r = self.icon.rect()?;
            let (x, y) = (r.position.x as i32, r.position.y as i32);
            Some(RECT { left: x, top: y, right: x + r.size.width as i32, bottom: y + r.size.height as i32 })
        }

        /// Adds the icon and its menu. Call on the main thread.
        pub fn new(ctx: &egui::Context) -> Result<Self> {
            let toggle = MenuItem::new("Start captions", true, None);
            let settings = MenuItem::new("Settings…", true, None);
            let models = MenuItem::new("Models…", true, None);
            // Only while speaking (see `show`).
            let mute = CheckMenuItem::new("Mute speaking", false, false, None);
            let save = MenuItem::new("Save the last minute of audio", true, None);
            let quit = MenuItem::new("Quit livecap", true, None);
            let menu = Menu::new();
            menu.append_items(&[&toggle, &mute, &settings, &models, &save, &PredefinedMenuItem::separator(), &quit])?;
            let ids: [(MenuId, TrayAction); 6] = [
                (toggle.id().clone(), TrayAction::ToggleCaptions),
                (mute.id().clone(), TrayAction::ToggleMute),
                (settings.id().clone(), TrayAction::Settings),
                (models.id().clone(), TrayAction::Models),
                (save.id().clone(), TrayAction::SaveRecording),
                (quit.id().clone(), TrayAction::Quit),
            ];
            let repaint = ctx.clone();
            MenuEvent::set_event_handler(Some(std::sync::Arc::new(move |event: MenuEvent| {
                if let Some((_, action)) = ids.iter().find(|(id, _)| *id == event.id) {
                    act(*action, &repaint);
                }
            })));
            let repaint = ctx.clone();
            // A left click shows the window with its settings, as the menu's
            // Settings does; the right click opens the menu.
            TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
                if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                    act(TrayAction::Settings, &repaint);
                }
            }));
            let icon = TrayIconBuilder::new()
                .with_icon(icon(Look::Idle)?)
                .with_tooltip("livecap")
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .build()
                .context("could not add the icon")?;
            Ok(Self { icon, toggle, mute })
        }

        pub fn show(&self, state: super::MenuState) {
            let super::MenuState { running, speak_mode, muted } = state;
            let what = if speak_mode { "speaking" } else { "captions" };
            self.toggle.set_text(if running { format!("Stop {what}") } else { format!("Start {what}") });
            // Muda cannot hide an item, so Mute is greyed out unless speaking.
            self.mute.set_enabled(muted.is_some());
            self.mute.set_checked(muted == Some(true));
            let (look, tooltip) = match (running, muted) {
                (false, _) => (Look::Idle, "livecap".to_string()),
                (true, Some(true)) => (Look::Muted, "livecap: speaking, muted".to_string()),
                (true, _) => (Look::Running, format!("livecap: {what} on")),
            };
            let _ = self.icon.set_tooltip(Some(tooltip));
            if let Ok(icon) = icon(look) {
                let _ = self.icon.set_icon(Some(icon));
            }
        }
    }

    /// Queues `action` for the next frame. A hidden window gets no frames, so
    /// anything that needs the window shows it here, at once.
    fn act(action: TrayAction, repaint: &egui::Context) {
        ACTIONS.lock().unwrap().push(action);
        match action {
            TrayAction::Settings | TrayAction::Models | TrayAction::ToggleCaptions => set_shown(true),
            TrayAction::SaveRecording | TrayAction::ToggleMute | TrayAction::Quit => {}
        }
        repaint.request_repaint();
    }

    /// Tray choices made since the last call, oldest first.
    pub fn take_tray_actions() -> Vec<TrayAction> {
        std::mem::take(&mut *ACTIONS.lock().unwrap())
    }

    /// Notes the window's HWND, for showing it from the tray.
    pub fn remember_window(frame: &eframe::Frame) {
        if let Ok(handle) = frame.window_handle()
            && let RawWindowHandle::Win32(win32) = handle.as_raw()
        {
            WINDOW.store(win32.hwnd.get(), Ordering::Relaxed);
        }
    }

    pub fn set_shown(shown: bool) {
        let hwnd = WINDOW.load(Ordering::Relaxed);
        if hwnd == 0 {
            return;
        }
        let hwnd = hwnd as *mut std::ffi::c_void;
        // SAFETY: `hwnd` is our window, which lives until the process ends,
        // and this is the main thread, which owns it.
        unsafe {
            ShowWindow(hwnd, if shown { SW_SHOW } else { SW_HIDE });
            if shown {
                SetForegroundWindow(hwnd);
            }
        }
    }

    /// How long the window takes to shrink into the tray.
    const HIDE_STEPS: u32 = 12;
    const HIDE_STEP: std::time::Duration = std::time::Duration::from_millis(14);

    /// Hides the window, first shrinking it into the tray icon at `tray`, so
    /// it is seen to go there rather than to close. Without the icon's place,
    /// or with Windows' animations turned off, it just hides. The window keeps
    /// its place and size for when it comes back.
    pub fn hide_into(tray: Option<RECT>) {
        let hwnd = WINDOW.load(Ordering::Relaxed);
        if hwnd == 0 {
            return;
        }
        let hwnd = hwnd as *mut std::ffi::c_void;
        let mut from = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        let mut animate = 1i32;
        // SAFETY: `hwnd` is our window, which lives until the process ends,
        // and this is the main thread, which owns it. The pointers are to
        // locals that outlive the calls.
        unsafe {
            let shown = GetWindowRect(hwnd, &mut from) != 0;
            let allowed = SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&raw mut animate).cast(), 0) != 0;
            if let Some(to) = tray
                && shown
                && (!allowed || animate != 0)
            {
                for step in 1..=HIDE_STEPS {
                    let r = shrink_step(from, to, step as f32 / HIDE_STEPS as f32);
                    SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        r.left,
                        r.top,
                        r.right - r.left,
                        r.bottom - r.top,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    );
                    std::thread::sleep(HIDE_STEP);
                }
            }
            ShowWindow(hwnd, SW_HIDE);
            if shown {
                let (w, h) = (from.right - from.left, from.bottom - from.top);
                SetWindowPos(hwnd, std::ptr::null_mut(), from.left, from.top, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
    }

    /// The window's rectangle `t` (0 to 1) of the way from `from` into `to`,
    /// eased so it speeds up as it goes.
    pub(super) fn shrink_step(from: RECT, to: RECT, t: f32) -> RECT {
        let t = t.clamp(0.0, 1.0) * t.clamp(0.0, 1.0);
        let lerp = |a: i32, b: i32| a + ((b - a) as f32 * t).round() as i32;
        RECT {
            left: lerp(from.left, to.left),
            top: lerp(from.top, to.top),
            right: lerp(from.right, to.right),
            bottom: lerp(from.bottom, to.bottom),
        }
    }

    /// What the icon shows.
    #[derive(Clone, Copy)]
    enum Look {
        Idle,
        Running,
        /// Speaking, muted.
        Muted,
    }

    /// The icon: a speech bubble with two lines of caption, grey while idle,
    /// blue while captions or speaking run and amber while muted, so it reads
    /// on light and dark taskbars.
    fn icon(look: Look) -> Result<Icon> {
        Icon::from_rgba(icon_pixels(look), ICON_SIZE, ICON_SIZE).context("could not make the icon")
    }

    const ICON_SIZE: u32 = 32;

    /// RGBA pixels of the icon, `ICON_SIZE` square.
    fn icon_pixels(look: Look) -> Vec<u8> {
        let fill: [u8; 4] = match look {
            Look::Idle => [0x6b, 0x72, 0x80, 0xff],
            Look::Running => [0x25, 0x63, 0xeb, 0xff],
            Look::Muted => [0xd9, 0x77, 0x06, 0xff],
        };
        let line: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
        let size = ICON_SIZE as i32;
        let mut pixels = vec![0u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let in_bubble = rounded_rect(x, y, (1, 3, 30, 23), 5);
                // The tail, under the bubble's left side.
                let in_tail = (23..30).contains(&y) && x >= 7 && x <= 7 + (29 - y);
                let in_line = ((10..13).contains(&y) && (7..25).contains(&x)) || ((15..18).contains(&y) && (7..19).contains(&x));
                let colour = match (in_bubble || in_tail, in_line) {
                    (true, true) => line,
                    (true, false) => fill,
                    (false, _) => continue,
                };
                let at = ((y * size + x) * 4) as usize;
                pixels[at..at + 4].copy_from_slice(&colour);
            }
        }
        pixels
    }

    /// Whether (x, y) is inside the rectangle (left, top, right, bottom),
    /// inclusive, with corners rounded by `radius`.
    fn rounded_rect(x: i32, y: i32, (left, top, right, bottom): (i32, i32, i32, i32), radius: i32) -> bool {
        if x < left || x > right || y < top || y > bottom {
            return false;
        }
        let cx = x.clamp(left + radius, right - radius);
        let cy = y.clamp(top + radius, bottom - radius);
        (x - cx).pow(2) + (y - cy).pow(2) <= radius.pow(2)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn icon_has_bubble_lines_and_clear_corners() {
            let pixels = icon_pixels(Look::Idle);
            assert_eq!(pixels.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
            let at = |x: u32, y: u32| &pixels[((y * ICON_SIZE + x) * 4) as usize..][..4];
            assert_eq!(at(0, 0)[3], 0, "corner is see-through");
            assert_eq!(at(3, 6), [0x6b, 0x72, 0x80, 0xff], "bubble is filled");
            assert_eq!(at(10, 11), [0xff; 4], "caption line is white");
            assert_ne!(icon_pixels(Look::Running), pixels, "running looks different");
            assert_ne!(icon_pixels(Look::Muted), icon_pixels(Look::Running), "muted looks different");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_from_before_voice_choices_keep_everything_else() {
        // As livecap saved them when the voice was a Supertonic speaker number.
        // Opus-MT rather than Apple, which only Mac builds know.
        let old = r#"(mode:Speak,speak:(mic:None,from:"en",to:"es",engine:OpusMt,voice:8,output:Some("BlackHole 16ch")),source:System,device:None,from:"en",to:"",engine:OpusMt,partials:Auto,opus_size:Big)"#;
        let form: Form = ron::from_str(old).unwrap();
        assert!(form.mode == Mode::Speak);
        assert_eq!(form.speak.output.as_deref(), Some("BlackHole 16ch"));
        assert_eq!(form.speak.voice, None);
    }

    #[test]
    fn voices_are_saved_as_text_and_read_back() {
        let mut form = Form::default();
        form.speak.voice = Some("piper:es_ES-davefx-medium".parse().unwrap());
        let saved = ron::to_string(&form).unwrap();
        assert!(saved.contains(r#"voice:"piper:es_ES-davefx-medium""#), "{saved}");
        let read: Form = ron::from_str(&saved).unwrap();
        assert_eq!(read.speak.voice, form.speak.voice);
        // A voice no longer offered is chosen again.
        let gone = saved.replace("es_ES-davefx-medium", "xx_XX-nobody-low");
        assert_eq!(ron::from_str::<Form>(&gone).unwrap().speak.voice, None);
        // So is one never chosen.
        let none = ron::to_string(&Form::default()).unwrap();
        assert!(none.contains(r#"voice:"""#), "{none}");
        assert_eq!(ron::from_str::<Form>(&none).unwrap().speak.voice, None);
    }

    #[cfg(windows)]
    #[test]
    fn the_window_shrinks_into_the_tray() {
        use windows_sys::Win32::Foundation::RECT;
        let from = RECT { left: 100, top: 100, right: 860, bottom: 400 };
        let to = RECT { left: 1800, top: 1050, right: 1824, bottom: 1074 };
        let at = |t| super::windows::shrink_step(from, to, t);
        let (start, mid, end) = (at(0.0), at(0.5), at(1.0));
        assert_eq!((start.left, start.bottom), (from.left, from.bottom));
        assert_eq!((end.left, end.top, end.right, end.bottom), (to.left, to.top, to.right, to.bottom));
        // Eased: a quarter of the way at half time, and getting smaller.
        assert_eq!(mid.left, 100 + (1700.0_f32 * 0.25).round() as i32);
        assert!(mid.right - mid.left < from.right - from.left && mid.right - mid.left > to.right - to.left);
    }

    #[test]
    fn the_window_stays_until_it_is_put_away() {
        // Stopped, settings closed: still shown, unless asked otherwise.
        assert!(window_wanted(false, false, false));
        assert!(!window_wanted(false, true, false));
        assert!(window_wanted(false, true, true));
        // Put away with the close button: hidden either way.
        assert!(!window_wanted(true, false, true));
        assert!(!window_wanted(true, true, false));
    }

    #[test]
    fn a_recognizer_not_downloaded_gives_way_to_one_that_is() {
        use crate::models::WhisperSize::{Small, Turbo};
        let (parakeet, turbo, small) = (Recognizer::Parakeet, Recognizer::Whisper(Turbo), Recognizer::Whisper(Small));
        assert_eq!(recognizer_to_use(turbo, &[parakeet, turbo]), Some(turbo));
        assert_eq!(recognizer_to_use(turbo, &[parakeet, small]), Some(parakeet));
        assert_eq!(recognizer_to_use(parakeet, &[small]), Some(small));
        assert_eq!(recognizer_to_use(parakeet, &[]), None);
    }

    #[test]
    fn a_spoken_language_the_recognizer_does_not_hear_says_what_to_do() {
        use crate::models::WhisperSize::{LargeV3, Small};
        let (ja, yue): (Lang, Lang) = ("ja".parse().unwrap(), "yue".parse().unwrap());
        let large = Recognizer::Whisper(LargeV3);
        assert_eq!(unheard(large, &ja, &[large]), None);
        assert_eq!(
            unheard(Recognizer::Parakeet, &ja, &[Recognizer::Parakeet, large]).as_deref(),
            Some("Parakeet does not hear Japanese (ja): choose another spoken language, or choose Whisper large-v3 under Recognition.")
        );
        let why = unheard(Recognizer::Whisper(Small), &yue, &[Recognizer::Whisper(Small)]).unwrap();
        assert!(why.ends_with("or download Whisper turbo under Models > Transcription."), "{why}");
    }

    #[test]
    fn the_recognizer_is_saved_by_name() {
        let form = Form { recognizer: "whisper-turbo".parse().unwrap(), ..Form::default() };
        let saved = ron::to_string(&form).unwrap();
        assert!(saved.contains(r#"recognizer:"whisper-turbo""#), "{saved}");
        assert_eq!(ron::from_str::<Form>(&saved).unwrap().recognizer, form.recognizer);
        // One no longer offered is Parakeet again, and nothing else is lost.
        let gone = saved.replace("whisper-turbo", "whisper-huge");
        let read = ron::from_str::<Form>(&gone).unwrap();
        assert_eq!((read.recognizer, read.from), (Recognizer::Parakeet, form.from));
    }
}
