//! The Models section of the settings panel: what is installed, what can be
//! downloaded, and downloads in progress. Downloads run on their own threads
//! and keep going while captions run. Also the first launch's choice of
//! language packs (see [`Setup`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{self, Color32, RichText};

use crate::models::{Cancelled, Catalog, Model, ModelStore, Offer, OpusPair, OpusSize, Progress};
use crate::translate::Lang;

/// Search results shown at most, so a one-letter search stays short.
const MAX_FOUND: usize = 40;

pub struct ModelsPanel {
    store: ModelStore,
    catalog: Catalog,
    installed: BTreeSet<Model>,
    downloads: BTreeMap<Model, Download>,
    /// Why the last download of a model failed, until it is tried again.
    failures: BTreeMap<Model, String>,
    /// Whether the published list is being fetched, or why it could not be.
    list_status: ListStatus,
    search: String,
    /// Open the section and bring it into view at the next draw.
    reveal: bool,
    events: Sender<Event>,
    received: Receiver<Event>,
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

/// Whether an installed model's row offers Delete.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Deletable {
    Yes,
    /// Offered, but off: the running session may be using it.
    WhenStopped,
    No,
}

/// What a click asked for, done once drawing has finished with `self`.
enum Action {
    Download(Offer),
    Cancel(Model),
    Delete(Model),
}

impl ModelsPanel {
    /// Shows what is installed and the saved list at once, and fetches the
    /// latest list in the background.
    pub fn new(store: ModelStore, ctx: &egui::Context) -> Self {
        let (events, received) = unbounded();
        let mut panel = Self {
            catalog: store.catalog(),
            installed: BTreeSet::new(),
            downloads: BTreeMap::new(),
            failures: BTreeMap::new(),
            list_status: ListStatus::Fetching,
            search: String::new(),
            reveal: false,
            store,
            events,
            received,
        };
        panel.rescan();
        let (store, events, ctx) = (panel.store.clone(), panel.events.clone(), ctx.clone());
        thread::spawn(move || {
            let _ = events.send(Event::List(store.refresh_catalog().map_err(|e| format!("{e:#}"))));
            ctx.request_repaint();
        });
        panel
    }

    pub fn installed(&self) -> &BTreeSet<Model> {
        &self.installed
    }

    /// Opens the section at the models for `lang`, for "For more languages…".
    pub fn reveal(&mut self, lang: &str) {
        self.search = lang.trim().to_owned();
        self.reveal = true;
    }

    pub fn has_speech(&self) -> bool {
        self.installed.contains(&Model::Speech)
    }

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

    /// Draws the section. `from` and `to` are the languages chosen above, so
    /// their Opus-MT models come first. Deleting is turned off
    /// while captions run, as the running session may be using the model.
    pub fn ui(&mut self, ui: &mut egui::Ui, from: Option<&Lang>, to: &[Lang], captions_running: bool) {
        let mut actions = Vec::new();
        let deletable = if captions_running { Deletable::WhenStopped } else { Deletable::Yes };
        let mut header = egui::CollapsingHeader::new(RichText::new("Models").heading()).default_open(!self.has_speech());
        if std::mem::take(&mut self.reveal) {
            header = header.open(Some(true));
            ui.scroll_to_cursor(Some(egui::Align::TOP));
        }
        header.show(ui, |ui| {
            match &self.list_status {
                ListStatus::Fetching => {
                    ui.label(RichText::new("Getting the latest list…").weak());
                }
                ListStatus::Current => {}
                ListStatus::Saved { error } => {
                    ui.label(RichText::new("Could not get the latest list; showing the saved one.").weak())
                        .on_hover_text(error);
                }
            }
            for model in [Model::Speech, Model::Gemma, Model::Supertonic] {
                self.row(ui, &model, &mut actions, deletable);
            }

            ui.add_space(4.0);
            ui.label(RichText::new("Opus-MT: one per language pair. Big is better, base is faster.").weak());
            let mut shown = BTreeSet::new();
            for to in to {
                let Some(from) = from.filter(|from| *from != to) else { continue };
                let pairs = [OpusSize::Big, OpusSize::Base]
                    .map(|size| Model::OpusMt(OpusPair { from: from.clone(), to: to.clone(), size }));
                let known: Vec<_> = pairs.into_iter().filter(|m| self.known(m)).collect();
                if known.is_empty() {
                    ui.label(RichText::new(format!("No Opus-MT model for {from} → {to}")).weak());
                }
                for model in known {
                    self.row(ui, &model, &mut actions, deletable);
                    shown.insert(model);
                }
            }
            // Installed models not chosen above, so they can be deleted.
            let others: Vec<_> = self
                .installed
                .iter()
                .filter(|m| matches!(m, Model::OpusMt(_)) && !shown.contains(*m))
                .cloned()
                .collect();
            for model in others {
                self.row(ui, &model, &mut actions, deletable);
                shown.insert(model);
            }

            ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("Find a language: name or code").desired_width(180.0));
            if let Some(query) = Lang::best_match(&self.search) {
                ui.label(RichText::new(format!("Models for {}", query.label())).weak());
                let found: Vec<Model> = self
                    .catalog
                    .offers()
                    .iter()
                    .map(|o| &o.model)
                    .filter(|m| !shown.contains(*m))
                    .filter(|m| match m {
                        Model::OpusMt(p) => p.from == query || p.to == query,
                        _ => false,
                    })
                    .take(MAX_FOUND)
                    .cloned()
                    .collect();
                if found.is_empty() {
                    ui.label(RichText::new(format!("No Opus-MT models for {query}")).weak());
                }
                for model in found {
                    self.row(ui, &model, &mut actions, deletable);
                }
            }
        });

        self.act(actions, ui.ctx());
    }

    fn act(&mut self, actions: Vec<Action>, ctx: &egui::Context) {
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
            }
        }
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
            self.row(ui, &model, &mut actions, Deletable::No);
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
        self.act(actions, ui.ctx());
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
            if ui.button("Skip").on_hover_text("Choose models yourself, under Models in the settings").clicked() {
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

    /// Whether a model is installed or can be downloaded.
    fn known(&self, model: &Model) -> bool {
        self.installed.contains(model) || self.catalog.find(model).is_some()
    }

    fn row(&self, ui: &mut egui::Ui, model: &Model, actions: &mut Vec<Action>, deletable: Deletable) {
        let offer = self.catalog.find(model);
        ui.horizontal(|ui| {
            ui.label(describe(model));
            if let Some(offer) = offer {
                ui.label(RichText::new(size(offer.bytes)).weak());
            }
            if let Some(d) = self.downloads.get(model) {
                let fraction = d.progress.done as f32 / d.progress.total.max(1) as f32;
                ui.add(egui::ProgressBar::new(fraction).desired_width(110.0).show_percentage());
                if ui.small_button("✕").on_hover_text("Stop. Downloading again continues from here.").clicked() {
                    actions.push(Action::Cancel(model.clone()));
                }
            } else if self.installed.contains(model) {
                ui.label(RichText::new("✓").color(Color32::from_rgb(120, 220, 140)));
                if deletable != Deletable::No {
                    let delete = ui
                        .add_enabled(deletable == Deletable::Yes, egui::Button::new("Delete").small())
                        .on_disabled_hover_text("Stop captions first");
                    if delete.clicked() {
                        actions.push(Action::Delete(model.clone()));
                    }
                }
            } else if let Some(offer) = offer
                && ui.small_button("Download").clicked()
            {
                actions.push(Action::Download(offer.clone()));
            }
        });
        // Below the row, which has no room for it beside the bar.
        if let Some(pace) = self.downloads.get(model).and_then(|d| d.progress.pace()) {
            ui.label(RichText::new(pace).weak());
        }
        if let Some(error) = self.failures.get(model) {
            ui.label(RichText::new(error).color(Color32::from_rgb(255, 150, 120)));
        }
    }
}

fn describe(model: &Model) -> String {
    match model {
        Model::Speech => "Speech recognition (needed)".to_owned(),
        Model::Gemma => "TranslateGemma 12B (GPU)".to_owned(),
        Model::Supertonic => "Supertonic voice (31 languages)".to_owned(),
        Model::Piper(id) => {
            let v = id.entry().info();
            format!("{} ({}) voice {}, {}", v.language, v.region, v.name, v.quality.name())
        }
        Model::OpusMt(p) => {
            let size = match p.size {
                OpusSize::Big => "big",
                OpusSize::Base => "base",
            };
            format!("{} → {}, {size}", p.from, p.to)
        }
    }
}

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes.div_ceil(1_000_000))
    }
}
