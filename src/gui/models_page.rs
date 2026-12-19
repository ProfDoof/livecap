//! The Models page: what is installed, what can be downloaded, and downloads
//! in progress, in three tabs: Transcription, Translation and Speech. It
//! takes the caption window's place while open, rather than being a window
//! of its own, which screen readers could not read (eframe 0.38 gives
//! AccessKit to the first window only). Downloads run on their own threads
//! and keep going while captions run or the page is closed. Also the first
//! launch's choice of language packs (see [`Setup`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{self, Color32, RichText};

use crate::models::{Cancelled, Catalog, Licence, Model, ModelStore, Offer, OpusPair, OpusSize, PiperEntry, Progress, Terms, WhisperSize};
use crate::transcribe::Recognizer;
use crate::speak::VoiceChoice;
use crate::translate::Lang;

/// Opus-MT models listed at most when only one language is given.
const MAX_FOUND: usize = 60;

/// How wide a model's name and details may be before they wrap.
const NAME_WIDTH: f32 = 340.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Transcription,
    Translation,
    Speech,
}

pub struct ModelsPage {
    pub open: bool,
    tab: Tab,
    /// The Translation tab's languages, as typed.
    from: String,
    to: String,
    /// The Speech tab's language, as typed.
    voice_lang: String,
    store: ModelStore,
    catalog: Catalog,
    installed: BTreeSet<Model>,
    downloads: BTreeMap<Model, Download>,
    /// Why the last download of a model failed, until it is tried again.
    failures: BTreeMap<Model, String>,
    /// Whether the published list is being fetched, or why it could not be.
    list_status: ListStatus,
    events: Sender<Event>,
    received: Receiver<Event>,
}

/// What the rest of the app lends the page while it draws.
pub struct Shared<'a> {
    /// The user's word that they use livecap only non-commercially.
    pub non_commercial: &'a mut bool,
    /// The voice and language "Speak for me" uses, which "Use" sets.
    pub voice: &'a mut Option<VoiceChoice>,
    pub speak_to: &'a mut Option<Lang>,
    /// The macOS voices.
    pub system_voices: &'a [VoiceChoice],
    /// A session is running, so models cannot be deleted.
    pub running: bool,
    /// A voice preview is playing.
    pub previewing: bool,
}

/// What the page asks the app to do.
pub enum Request {
    Preview(VoiceChoice, Lang),
}

struct Download {
    progress: Progress,
    cancel: Arc<AtomicBool>,
}

enum ListStatus {
    Fetching,
    Current,
    Saved { error: String },
}

enum Event {
    List(Result<Catalog, String>),
    Progress(Model, Progress),
    Finished(Model, Result<(), anyhow::Error>),
}

/// The first launch's choice of language packs: speech recognition, and
/// Opus-MT between English and each language chosen, downloaded together so
/// captions work from the start (see `Catalog::language_pack`).
pub struct Setup {
    chosen: BTreeSet<Lang>,
    gemma: bool,
    search: String,
    /// What the Download button asked for; empty while choosing.
    requested: Vec<Model>,
}

/// Where the first launch's setup stands.
pub enum SetupOutcome {
    Choosing,
    /// Everything chosen is installed.
    Done { languages: Vec<Lang>, gemma: bool },
    /// The person chose to pick models in the Models section instead.
    Skipped,
}

impl Setup {
    pub fn new() -> Self {
        Self {
            chosen: BTreeSet::new(),
            // On Windows TranslateGemma translates finished sentences by
            // default; on the Mac, Apple Translation does.
            gemma: cfg!(windows),
            search: String::new(),
            requested: Vec::new(),
        }
    }
}

/// What a click asked for, done once drawing has finished with `self`.
enum Action {
    Download(Offer),
    Cancel(Model),
    Delete(Model),
    Preview(VoiceChoice, Lang),
    Use(VoiceChoice, Lang),
}

/// A row's licence column.
struct LicenceNote {
    text: String,
    terms: Terms,
    /// Where it was read, and what the model was trained from.
    hover: Option<String>,
}

impl ModelsPage {
    /// Shows what is installed and the saved list at once, and fetches the
    /// latest list in the background.
    pub fn new(store: ModelStore, ctx: &egui::Context) -> Self {
        let (events, received) = unbounded();
        let mut window = Self {
            open: false,
            tab: Tab::Transcription,
            from: String::new(),
            to: String::new(),
            voice_lang: String::new(),
            catalog: store.catalog(),
            installed: BTreeSet::new(),
            downloads: BTreeMap::new(),
            failures: BTreeMap::new(),
            list_status: ListStatus::Fetching,
            store,
            events,
            received,
        };
        window.rescan();
        let (store, events, ctx) = (window.store.clone(), window.events.clone(), ctx.clone());
        thread::spawn(move || {
            let _ = events.send(Event::List(store.refresh_catalog().map_err(|e| format!("{e:#}"))));
            ctx.request_repaint();
        });
        window
    }

    /// Opens on `tab`, with the languages in use.
    pub fn open_at(&mut self, tab: Tab, from: Option<&Lang>, to: &str, voice_lang: Option<&Lang>) {
        let code = |lang: Option<&Lang>| lang.map(Lang::to_string).unwrap_or_default();
        self.open = true;
        self.tab = tab;
        self.from = code(from);
        self.to = to.trim().to_owned();
        self.voice_lang = code(voice_lang);
    }

    pub fn installed(&self) -> &BTreeSet<Model> {
        &self.installed
    }

    /// Whether any speech recognition is downloaded.
    pub fn has_speech(&self) -> bool {
        !self.recognizers().is_empty()
    }

    /// The recognizers downloaded: Parakeet, then the Whisper models.
    pub fn recognizers(&self) -> Vec<Recognizer> {
        Recognizer::all().filter(|r| self.installed.contains(&r.model())).collect()
    }

    /// Whether a voice for speaking translations is downloaded.
    pub fn has_voice(&self) -> bool {
        self.installed.iter().any(|m| matches!(m, Model::Supertonic | Model::Piper(_)))
    }

    fn rescan(&mut self) {
        self.installed = self.store.installed_models().into_iter().collect();
    }

    /// Applies what the background threads have reported.
    pub fn poll(&mut self) {
        let events: Vec<Event> = self.received.try_iter().collect();
        for event in events {
            match event {
                Event::List(Ok(catalog)) => {
                    self.catalog = catalog;
                    self.list_status = ListStatus::Current;
                }
                Event::List(Err(error)) => self.list_status = ListStatus::Saved { error },
                Event::Progress(model, progress) => {
                    if let Some(d) = self.downloads.get_mut(&model) {
                        d.progress = progress;
                    }
                }
                Event::Finished(model, result) => {
                    self.downloads.remove(&model);
                    match result {
                        Ok(()) => self.rescan(),
                        Err(e) if e.is::<Cancelled>() => {}
                        Err(e) => {
                            self.failures.insert(model, format!("{e:#}"));
                        }
                    }
                }
            }
        }
    }

    /// Stops every download; what was downloaded is kept for next time.
    pub fn cancel_all(&self) {
        for d in self.downloads.values() {
            d.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Starts downloading `offer`, unless it is already downloading (or
    /// still stopping), which would write the same files twice at once.
    fn download(&mut self, offer: Offer, ctx: &egui::Context) {
        let model = offer.model.clone();
        if self.downloads.contains_key(&model) {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.failures.remove(&model);
        self.downloads
            .insert(model.clone(), Download { progress: Progress { done: 0, total: offer.bytes, speed: None }, cancel: cancel.clone() });
        let (store, events, ctx) = (self.store.clone(), self.events.clone(), ctx.clone());
        thread::spawn(move || {
            let result = store.install(&offer, &cancel, &mut |p| {
                let _ = events.send(Event::Progress(model.clone(), p));
                ctx.request_repaint();
            });
            let _ = events.send(Event::Finished(model, result));
            ctx.request_repaint();
        });
    }

    /// The models a setup's choice needs that are not installed yet.
    fn setup_models(&self, setup: &Setup) -> Vec<Offer> {
        let english: Lang = "en".parse().expect("en is a language code");
        let mut offers: Vec<Offer> = Vec::new();
        let packs = std::iter::once(&english).chain(&setup.chosen).flat_map(|l| self.catalog.language_pack(l));
        let gemma = setup.gemma.then(|| self.catalog.find(&Model::Gemma)).flatten();
        for offer in packs.chain(gemma) {
            if !self.installed.contains(&offer.model) && !offers.iter().any(|o| o.model == offer.model) {
                offers.push(offer.clone());
            }
        }
        offers
    }

    /// Draws the first launch's choice of language packs, then their
    /// downloads, in place of the captions.
    pub fn setup_ui(&mut self, ui: &mut egui::Ui, setup: &mut Setup) -> SetupOutcome {
        ui.heading("Get started");
        if setup.requested.is_empty() {
            return self.choose_packs(ui, setup);
        }
        let mut actions = Vec::new();
        ui.label("Downloading. You can close the window; downloads go on in the background.");
        ui.add_space(4.0);
        for model in setup.requested.clone() {
            self.setup_row(ui, &model, &mut actions);
        }
        let failed: Vec<Model> = setup.requested.iter().filter(|m| self.failures.contains_key(*m)).cloned().collect();
        let busy = setup.requested.iter().any(|m| self.downloads.contains_key(m));
        ui.horizontal(|ui| {
            if !failed.is_empty() && !busy && ui.button("Try again").clicked() {
                for model in &failed {
                    if let Some(offer) = self.catalog.find(model) {
                        actions.push(Action::Download(offer.clone()));
                    }
                }
            }
            if ui.button("Back").on_hover_text("Stop, and choose again. Downloading again continues from here.").clicked() {
                for model in &setup.requested {
                    actions.push(Action::Cancel(model.clone()));
                }
                setup.requested.clear();
            }
        });
        for action in actions {
            match action {
                Action::Download(offer) => self.download(offer, ui.ctx()),
                Action::Cancel(model) => {
                    if let Some(d) = self.downloads.get(&model) {
                        d.cancel.store(true, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
        }
        // Empty after Back: choosing again, not done.
        if !setup.requested.is_empty() && setup.requested.iter().all(|m| self.installed.contains(m)) {
            return SetupOutcome::Done {
                languages: setup.chosen.iter().cloned().collect(),
                gemma: setup.gemma,
            };
        }
        SetupOutcome::Choosing
    }

    fn choose_packs(&mut self, ui: &mut egui::Ui, setup: &mut Setup) -> SetupOutcome {
        ui.label("Choose the languages to translate to and from English. Speech recognition, which captions need, comes with them.");
        let offers = self.setup_models(setup);
        let total: u64 = offers.iter().map(|o| o.bytes).sum();
        // After Back, a download stops at its next read; until then it may not start again.
        let stopping = offers.iter().any(|o| self.downloads.contains_key(&o.model));
        let mut outcome = SetupOutcome::Choosing;
        // The buttons first, so they are in view however small the window.
        ui.horizontal(|ui| {
            let label = if offers.is_empty() { "Done".to_owned() } else { format!("Download {}", size(total)) };
            let button = ui
                .add_enabled(!stopping, egui::Button::new(RichText::new(label).strong()))
                .on_disabled_hover_text("Stopping the earlier download…");
            if button.clicked() {
                if offers.is_empty() {
                    outcome = SetupOutcome::Done { languages: setup.chosen.iter().cloned().collect(), gemma: setup.gemma };
                }
                setup.requested = offers.iter().map(|o| o.model.clone()).collect();
                for offer in &offers {
                    self.download(offer.clone(), ui.ctx());
                }
            }
            if ui.button("Skip").on_hover_text("Choose models yourself, under Models").clicked() {
                outcome = SetupOutcome::Skipped;
            }
            if let Some(gemma) = self.catalog.find(&Model::Gemma) {
                ui.checkbox(&mut setup.gemma, format!("TranslateGemma, the best translations ({})", size(gemma.bytes)))
                    .on_hover_text(
                        "One model for every language. Runs on the graphics card, which needs about 10 GB of memory. \
                         Without it, Opus-MT translates.",
                    );
            }
        });
        let english: Lang = "en".parse().expect("en is a language code");
        let mut langs: Vec<Lang> = self.catalog.pack_languages().into_iter().filter(|l| *l != english).collect();
        if langs.is_empty() {
            match &self.list_status {
                ListStatus::Saved { error } => {
                    ui.label(RichText::new("Could not get the list of languages; captions in English only for now.").weak())
                        .on_hover_text(error);
                }
                _ => {
                    ui.label(RichText::new("Getting the list of languages…").weak());
                }
            }
            return outcome;
        }
        langs.sort_by_key(Lang::label);
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut setup.search).hint_text("Find a language").desired_width(200.0));
            if !setup.chosen.is_empty() {
                let names: Vec<String> = setup.chosen.iter().map(Lang::label).collect();
                ui.label(RichText::new(names.join(", ")).weak());
            }
        });
        let query = setup.search.trim().to_lowercase();
        egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for lang in langs.iter().filter(|l| l.matches(&query)) {
                    let mut on = setup.chosen.contains(lang);
                    if ui.checkbox(&mut on, lang.label()).changed() {
                        if on {
                            setup.chosen.insert(lang.clone());
                        } else {
                            setup.chosen.remove(lang);
                        }
                    }
                }
            });
        });
        outcome
    }

    /// One download on the setup screen: what it is, its progress, and why it failed.
    fn setup_row(&self, ui: &mut egui::Ui, model: &Model, actions: &mut Vec<Action>) {
        ui.horizontal(|ui| {
            let title = match model {
                Model::Speech => "Speech recognition".to_owned(),
                Model::Gemma => "TranslateGemma 12B".to_owned(),
                Model::OpusMt(p) => format!("Opus-MT {} → {}", p.from, p.to),
                other => other.to_string(),
            };
            ui.label(&title);
            if let Some(offer) = self.catalog.find(model) {
                ui.label(RichText::new(size(offer.bytes)).weak());
            }
            if let Some(d) = self.downloads.get(model) {
                let fraction = d.progress.done as f32 / d.progress.total.max(1) as f32;
                let bar = ui.add(egui::ProgressBar::new(fraction).desired_width(110.0).show_percentage());
                named(ui, &bar, &format!("Downloading {title}"));
                let stop = ui.small_button("✕").on_hover_text("Stop. Downloading again continues from here.");
                named(ui, &stop, &format!("Stop downloading {title}"));
                if stop.clicked() {
                    actions.push(Action::Cancel(model.clone()));
                }
                if let Some(pace) = d.progress.pace() {
                    ui.label(RichText::new(pace).weak());
                }
            } else if self.installed.contains(model) {
                ui.label(RichText::new("✓").color(Color32::from_rgb(120, 220, 140)));
            }
        });
        if let Some(error) = self.failures.get(model) {
            ui.label(RichText::new(error).color(Color32::from_rgb(255, 150, 120)));
        }
    }

    /// Draws the page in `ui`: the tabs, with Back to close it, and the
    /// chosen tab's models.
    pub fn show(&mut self, ui: &mut egui::Ui, shared: Shared<'_>) -> Vec<Request> {
        let mut shared = shared;
        let ctx = ui.ctx().clone();
        // Esc in a text field only leaves the field.
        let typing = ctx.memory(|m| m.focused().is_some());
        if !typing && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.open = false;
        }
        let mut actions = Vec::new();
        egui::Panel::top("models-tabs").show(ui, |ui| self.header(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match self.tab {
                Tab::Transcription => self.transcription(ui, &shared, &mut actions),
                Tab::Translation => self.translation(ui, &shared, &mut actions),
                Tab::Speech => self.speech(ui, &mut shared, &mut actions),
            });
        });
        let ctx = &ctx;
        let mut requests = Vec::new();
        for action in actions {
            match action {
                Action::Download(offer) => self.download(offer, ctx),
                Action::Cancel(model) => {
                    if let Some(d) = self.downloads.get(&model) {
                        d.cancel.store(true, Ordering::Relaxed);
                    }
                }
                Action::Delete(model) => {
                    if let Err(e) = self.store.remove(&model) {
                        self.failures.insert(model, format!("{e:#}"));
                    }
                    self.rescan();
                }
                Action::Preview(voice, lang) => requests.push(Request::Preview(voice, lang)),
                Action::Use(voice, lang) => {
                    *shared.voice = Some(voice);
                    *shared.speak_to = Some(lang);
                }
            }
        }
        requests
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("← Back").on_hover_text("Back to captions and settings (Esc)").clicked() {
                self.open = false;
            }
            ui.separator();
            for (tab, name) in [(Tab::Transcription, "Transcription"), (Tab::Translation, "Translation"), (Tab::Speech, "Speech")] {
                let button = ui.selectable_value(&mut self.tab, tab, RichText::new(name).heading());
                // A tab to screen readers, saying which is shown, rather than a button.
                let selected = self.tab == tab;
                ui.ctx().accesskit_node_builder(button.id, |node| {
                    node.set_role(egui::accesskit::Role::Tab);
                    node.set_selected(selected);
                });
            }
        });
        let status = match &self.list_status {
            ListStatus::Fetching => Some(("Getting the latest list of translation models…".to_owned(), None)),
            ListStatus::Current => None,
            ListStatus::Saved { error } => {
                Some(("Could not get the latest list of translation models; showing the saved one.".to_owned(), Some(error)))
            }
        };
        if let Some((text, error)) = status {
            let label = ui.label(RichText::new(text).weak());
            if let Some(error) = error {
                label.on_hover_text(error);
            }
        }
        ui.add_space(2.0);
    }

    fn transcription(&self, ui: &mut egui::Ui, shared: &Shared<'_>, actions: &mut Vec<Action>) {
        ui.label(RichText::new("Turns speech into text. Captions and speaking both need it.").weak());
        ui.add_space(6.0);
        self.table(ui, "transcription", |ui| {
            self.model_row(
                ui,
                &Model::Speech,
                "Parakeet TDT 0.6B v3",
                "25 European languages, with Silero voice detection. The fastest",
                shared,
                actions,
            );
            for size in WhisperSize::ALL {
                let details = match size {
                    WhisperSize::Turbo => "About 100 languages. Slower than Parakeet: about 1 s after each phrase",
                    WhisperSize::Tiny | WhisperSize::Base => "About 100 languages. Fast, but often wrong",
                    WhisperSize::Small => "About 100 languages. Faster than turbo, less accurate",
                    WhisperSize::Medium => "About 100 languages. Slower than turbo, and no more accurate",
                    WhisperSize::LargeV3 => "About 100 languages. A little more accurate than turbo, and much slower",
                };
                let model = Model::Whisper(size);
                self.model_row(ui, &model, &Recognizer::Whisper(size).title(), details, shared, actions);
            }
        });
        ui.add_space(6.0);
        ui.label(
            RichText::new("Whisper is told the spoken language, so it suits short phrases and languages Parakeet does not hear.")
                .weak(),
        );
    }

    fn translation(&mut self, ui: &mut egui::Ui, shared: &Shared<'_>, actions: &mut Vec<Action>) {
        ui.horizontal(|ui| {
            let label = ui.label("From");
            ui.add(egui::TextEdit::singleline(&mut self.from).hint_text("English or en").desired_width(110.0)).labelled_by(label.id);
            let label = ui.label("into");
            ui.add(egui::TextEdit::singleline(&mut self.to).hint_text("Spanish or es").desired_width(110.0)).labelled_by(label.id);
            ui.label(RichText::new("Leave one empty to see every pair with the other.").weak());
        });
        ui.add_space(6.0);
        let from = Lang::best_match(&self.from);
        let to = Lang::best_match(&self.to);
        let mut shown = BTreeSet::new();
        self.table(ui, "translation", |ui| {
            match (&from, &to) {
                (Some(from), Some(to)) if from != to => {
                    let mut any = false;
                    for (size, details) in [
                        (OpusSize::Big, "Opus-MT big: fast, and good on plain speech"),
                        (OpusSize::Base, "Opus-MT base: fastest, more literal"),
                    ] {
                        let model = Model::OpusMt(OpusPair { from: from.clone(), to: to.clone(), size });
                        if self.known(&model) {
                            any = true;
                            self.model_row(ui, &model, &format!("{from} → {to}, {}", size.name()), details, shared, actions);
                            shown.insert(model);
                        }
                    }
                    if !any {
                        ui.label(RichText::new(format!("No Opus-MT model for {from} → {to}")).weak());
                        ui.end_row();
                    }
                }
                (Some(lang), None) | (None, Some(lang)) => {
                    let found: Vec<Model> = self
                        .catalog
                        .offers()
                        .iter()
                        .map(|o| &o.model)
                        .filter(|m| matches!(m, Model::OpusMt(p) if &p.from == lang || &p.to == lang))
                        .take(MAX_FOUND)
                        .cloned()
                        .collect();
                    for model in found {
                        let Model::OpusMt(p) = &model else { continue };
                        let title = format!("{} → {}, {}", p.from, p.to, p.size.name());
                        self.model_row(ui, &model, &title, "Opus-MT", shared, actions);
                        shown.insert(model);
                    }
                }
                _ => {}
            }
            self.model_row(
                ui,
                &Model::Gemma,
                "TranslateGemma 12B",
                "Every pair; the best translations. Needs a GPU with 12 GB of memory",
                shared,
                actions,
            );
            if cfg!(target_os = "macos") {
                info_row(
                    ui,
                    "Apple Translation",
                    "Built into macOS 26. Add languages in System Settings > General > Language & Region > Translation Languages",
                    "with macOS",
                );
            }
        });

        let others: Vec<Model> =
            self.installed.iter().filter(|m| matches!(m, Model::OpusMt(_)) && !shown.contains(*m)).cloned().collect();
        if !others.is_empty() {
            ui.add_space(10.0);
            ui.label(RichText::new("Other installed Opus-MT models").strong());
            self.table(ui, "translation-installed", |ui| {
                for model in &others {
                    let Model::OpusMt(p) = model else { continue };
                    self.model_row(ui, model, &format!("{} → {}, {}", p.from, p.to, p.size.name()), "Opus-MT", shared, actions);
                }
            });
        }
    }

    fn speech(&mut self, ui: &mut egui::Ui, shared: &mut Shared<'_>, actions: &mut Vec<Action>) {
        ui.horizontal(|ui| {
            let label = ui.label("Language");
            ui.add(egui::TextEdit::singleline(&mut self.voice_lang).hint_text("Spanish or es").desired_width(110.0)).labelled_by(label.id);
            ui.checkbox(shared.non_commercial, "Show non-commercial voices")
                .on_hover_text("Some voices are licensed only for non-commercial use. Tick this only if that is how you use livecap.");
        });
        let Some(lang) = Lang::best_match(&self.voice_lang) else {
            ui.label(RichText::new("Type a language, such as Spanish or es, to see its voices.").weak());
            return;
        };
        let allowed = *shared.non_commercial;
        let mut hidden = 0;
        let usable = |v: &VoiceChoice, hidden: &mut usize| {
            let ok = allowed || v.terms() != Terms::NonCommercial;
            if !ok {
                *hidden += 1;
            }
            ok
        };
        ui.add_space(6.0);

        let system: Vec<&VoiceChoice> = shared.system_voices.iter().filter(|v| v.speaks(&lang)).collect();
        if cfg!(target_os = "macos") {
            ui.label(RichText::new("Built into macOS").strong());
            ui.label(
                RichText::new("Add more in System Settings > Accessibility > Spoken Content > System Voice > Manage Voices.").weak(),
            );
            let shown: Vec<&VoiceChoice> = system.iter().copied().filter(|v| usable(v, &mut hidden)).collect();
            self.table(ui, "speech-system", |ui| {
                for v in shown {
                    let VoiceChoice::Apple { name, lang: own, .. } = v else { continue };
                    name_cell(ui, name, own);
                    ui.label("with macOS");
                    licence_cell(
                        ui,
                        &LicenceNote {
                            text: "macOS licence".into(),
                            terms: Terms::NonCommercial,
                            hover: Some("macOS allows its voices only for personal, non-commercial use.".into()),
                        },
                    );
                    ui.horizontal(|ui| self.voice_buttons(ui, v, &lang, shared, actions));
                    ui.end_row();
                }
            });
            ui.add_space(10.0);
        }

        ui.label(RichText::new("Downloadable").strong());
        let mut piper: Vec<PiperEntry> =
            PiperEntry::all().iter().copied().filter(|v| VoiceChoice::Piper { voice: v.id(), speaker: 0 }.speaks(&lang)).collect();
        // Any use first, then the best quality, then by name.
        piper.sort_by_key(|v| (v.terms(), std::cmp::Reverse(v.info().quality), v.info().name));
        self.table(ui, "speech-downloads", |ui| {
            let supertonic = VoiceChoice::Supertonic(crate::speak::Speaker::default());
            if supertonic.speaks(&lang) {
                self.model_row(ui, &Model::Supertonic, "Supertonic 3", "31 languages, ten speakers; sounds synthetic", shared, actions);
            }
            for v in piper {
                // Installed ones stay listed, so that they can be deleted.
                let voice = VoiceChoice::Piper { voice: v.id(), speaker: 0 };
                if !self.installed.contains(&Model::Piper(v.id())) && !usable(&voice, &mut hidden) {
                    continue;
                }
                let info = v.info();
                let speakers = if info.speakers > 1 { format!(", {} speakers", info.speakers) } else { String::new() };
                let title = format!("{} ({})", info.name, info.region);
                let details = format!("{}, Piper, {} quality{speakers}", info.language, info.quality.name());
                self.model_row(ui, &Model::Piper(v.id()), &title, &details, shared, actions);
            }
        });
        if hidden > 0 {
            ui.label(RichText::new(format!("{hidden} non-commercial voice(s) hidden.")).weak());
        }
    }

    /// ▶ and Use, for a voice that can speak now and is allowed.
    fn voice_buttons(&self, ui: &mut egui::Ui, voice: &VoiceChoice, lang: &Lang, shared: &Shared<'_>, actions: &mut Vec<Action>) {
        if !*shared.non_commercial && voice.terms() == Terms::NonCommercial {
            return;
        }
        let preview = ui
            .add_enabled(!shared.previewing, egui::Button::new("▶").small())
            .on_hover_text("Hear it on your own speakers or headphones");
        named(ui, &preview, &format!("Hear {}", voice.describe()));
        if preview.clicked() {
            actions.push(Action::Preview(voice.clone(), lang.clone()));
        }
        if shared.voice.as_ref() == Some(&voice) {
            ui.label(RichText::new("in use").weak());
        } else {
            let use_it = ui.small_button("Use").on_hover_text("Speak for me with this voice, in this language");
            named(ui, &use_it, &format!("Use {}", voice.describe()));
            if use_it.clicked() {
                actions.push(Action::Use(voice.clone(), lang.clone()));
            }
        }
    }

    fn table(&self, ui: &mut egui::Ui, id: &str, rows: impl FnOnce(&mut egui::Ui)) {
        egui::Grid::new(id).num_columns(4).striped(true).spacing([14.0, 6.0]).min_col_width(60.0).show(ui, rows);
    }

    /// Whether a model is installed or can be downloaded.
    fn known(&self, model: &Model) -> bool {
        self.installed.contains(model) || self.catalog.find(model).is_some()
    }

    fn model_row(&self, ui: &mut egui::Ui, model: &Model, title: &str, details: &str, shared: &Shared<'_>, actions: &mut Vec<Action>) {
        let offer = self.catalog.find(model);
        name_cell(ui, title, details);
        ui.label(offer.map_or(String::new(), |o| size(o.bytes)));
        match offer {
            Some(o) => licence_cell(ui, &licence_note(o)),
            None => {
                ui.label("");
            }
        }
        ui.horizontal(|ui| {
            if let Some(d) = self.downloads.get(model) {
                let fraction = d.progress.done as f32 / d.progress.total.max(1) as f32;
                let bar = ui.add(egui::ProgressBar::new(fraction).desired_width(110.0).show_percentage());
                named(ui, &bar, &format!("Downloading {title}"));
                let stop = ui.small_button("✕").on_hover_text("Stop. Downloading again continues from here.");
                named(ui, &stop, &format!("Stop downloading {title}"));
                if stop.clicked() {
                    actions.push(Action::Cancel(model.clone()));
                }
                if let Some(pace) = d.progress.pace() {
                    ui.label(RichText::new(pace).weak());
                }
            } else if self.installed.contains(model) {
                let tick = ui.label(RichText::new("✓").color(Color32::from_rgb(120, 220, 140)));
                named(ui, &tick, "Installed");
                let delete = ui
                    .add_enabled(!shared.running, egui::Button::new("Delete").small())
                    .on_disabled_hover_text("Stop first");
                named(ui, &delete, &format!("Delete {title}"));
                if delete.clicked() {
                    actions.push(Action::Delete(model.clone()));
                }
                let voice = match model {
                    Model::Piper(id) => Some(VoiceChoice::Piper { voice: *id, speaker: 0 }),
                    Model::Supertonic => Some(VoiceChoice::Supertonic(crate::speak::Speaker::default())),
                    _ => None,
                };
                if let Some(voice) = voice
                    && let Some(lang) = Lang::best_match(&self.voice_lang)
                {
                    self.voice_buttons(ui, &voice, &lang, shared, actions);
                }
            } else if let Some(offer) = offer {
                let download = ui.small_button("Download");
                named(ui, &download, &format!("Download {title}"));
                if download.clicked() {
                    actions.push(Action::Download(offer.clone()));
                }
            }
        });
        ui.end_row();
        if let Some(error) = self.failures.get(model) {
            ui.scope(|ui| {
                ui.set_max_width(NAME_WIDTH);
                ui.add(egui::Label::new(RichText::new(error).color(Color32::from_rgb(255, 150, 120))).wrap());
            });
            ui.end_row();
        }
    }
}

/// Gives a widget the name a screen reader reads, where its text alone (✕,
/// Download) would not say which model it is for.
fn named(ui: &egui::Ui, widget: &egui::Response, name: &str) {
    ui.ctx().accesskit_node_builder(widget.id, |node| node.set_label(name));
}

/// A model's name, with its details wrapped beneath.
fn name_cell(ui: &mut egui::Ui, title: &str, details: &str) {
    ui.vertical(|ui| {
        ui.set_max_width(NAME_WIDTH);
        ui.label(RichText::new(title).strong());
        ui.add(egui::Label::new(RichText::new(details).weak().small()).wrap());
    });
}

/// A row for something that comes with the system rather than being downloaded.
fn info_row(ui: &mut egui::Ui, title: &str, details: &str, size: &str) {
    name_cell(ui, title, details);
    ui.label(size);
    ui.label("");
    ui.label("");
    ui.end_row();
}

fn licence_note(offer: &Offer) -> LicenceNote {
    let base = offer.base.filter(|b| *b != offer.licence);
    let mut hover = Vec::new();
    if let Some(base) = base {
        hover.push(format!("Trained from a model under {base}, whose terms it takes on."));
    }
    if let Model::Piper(id) = &offer.model {
        hover.push(format!("Licence read from {}", id.entry().info().evidence));
    }
    if offer.licence == Licence::Gemma {
        hover.push("Google's Gemma Terms of Use: any use apart from those its policy bans.".into());
    }
    LicenceNote { text: offer.licence.to_string(), terms: offer.terms(), hover: (!hover.is_empty()).then(|| hover.join("\n")) }
}

fn licence_cell(ui: &mut egui::Ui, note: &LicenceNote) {
    let colour = match note.terms {
        Terms::AnyUse => Color32::from_rgb(140, 200, 150),
        Terms::WithRules => Color32::from_rgb(210, 200, 130),
        Terms::NonCommercial => Color32::from_rgb(255, 170, 110),
    };
    let label = ui.label(RichText::new(format!("{} · {}", note.text, note.terms)).color(colour));
    if let Some(hover) = &note.hover {
        label.on_hover_text(hover);
    }
}

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes.div_ceil(1_000_000))
    }
}
