mod audio;
mod caption;
mod capture;
mod folders;
mod gui;
mod models;
mod narrow_path;
mod phonemes;
mod playback;
mod recording;
mod session;
mod speak;
mod transcribe;
mod transcript;
mod translate;

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::num::{NonZeroU16, NonZeroU64};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand};
use crossbeam_channel::unbounded;

use caption::{Caption, Partial, Text};
use capture::{Pace, Source, SourceKind};
use models::{Model, ModelStore, OpusSize};
use session::{Event, LiveSession, TranslateOverrides, TranslateSettings, Update, default_engine};
use speak::{SpeakSession, VoiceChoice, VoiceSettings};
use transcribe::{MIN_PHRASE_LIMIT, PhraseLimit, Positive, Provider, Recognizer, Tuning};
use translate::{Engine, Lang, Languages, Partials, Translation};

#[derive(Parser)]
#[command(version, about = "Live captions and translation from system audio or a microphone, on-device")]
struct Cli {
    /// Folder for model files (default: the platform's per-user data folder).
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    /// Without a command, the caption window opens with these settings.
    #[command(flatten)]
    gui: GuiArgs,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args)]
struct GuiArgs {
    /// Caption this WAV file, played at normal speed, instead of live audio. Starts at once.
    #[arg(long)]
    play: Option<PathBuf>,
    /// Starting values for the settings panel.
    #[command(flatten)]
    translate: TranslateArgs,
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// List the installed models and those that can be downloaded.
    List {
        /// Only models that translate from or into this language, and its voices.
        #[arg(long)]
        lang: Option<Lang>,
    },
    /// Download models. Captions need speech recognition: `speech`
    /// (Parakeet, also `parakeet`) or a Whisper model such as
    /// `whisper-turbo`; the translators are
    /// `translategemma` and Opus-MT models such as `opus-mt-tc-big-en-fr`
    /// (better) or `opus-mt-en-fr` (faster); voices are `supertonic` and
    /// Piper voices such as `piper-es_ES-davefx-medium`.
    Add {
        #[arg(required_unless_present = "pack")]
        models: Vec<Model>,
        /// Language packs, such as `es,fr`: speech recognition, and Opus-MT
        /// between English and each language both ways, so captions work
        /// from the start.
        #[arg(long, value_delimiter = ',')]
        pack: Vec<Lang>,
        /// Allow models licensed only for non-commercial use: you agree to
        /// use them only for non-commercial purposes.
        #[arg(long)]
        non_commercial: bool,
    },
    /// Delete downloaded models.
    Remove {
        #[arg(required = true)]
        models: Vec<Model>,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Open the caption window (the default).
    Gui(GuiArgs),
    #[command(flatten)]
    Cli(CliCommand),
}

/// Commands that run in the terminal.
#[derive(Subcommand)]
enum CliCommand {
    /// List, download or delete models.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// List audio devices.
    Devices,
    /// List the voices that can speak now, for `speak --voice`.
    Voices {
        /// Only voices for this language.
        #[arg(long)]
        lang: Option<Lang>,
    },
    /// Caption live audio.
    Run {
        /// What to listen to.
        #[arg(long, value_enum, default_value_t = SourceKind::System)]
        source: SourceKind,
        /// Part of a device name, from `livecap devices`. Default: the system default.
        #[arg(long)]
        device: Option<String>,
        #[command(flatten)]
        translate: TranslateArgs,
        #[command(flatten)]
        tuning: TuningArgs,
    },
    /// Speak what you say into the microphone in another language, into an
    /// output device such as a virtual microphone (BlackHole, VB-CABLE) that a
    /// meeting app uses as its microphone.
    Speak {
        /// Language to speak in, such as es.
        #[arg(long)]
        to: Lang,
        /// Language you speak. Default: en.
        #[arg(long)]
        from: Option<Lang>,
        /// Engine that translates. Default: the same as for captions.
        #[arg(long, value_enum)]
        engine: Option<Engine>,
        /// Output device to speak into, from `livecap devices`, such as "BlackHole".
        #[arg(long)]
        output: String,
        /// Microphone: part of its name, from `livecap devices`. Default: the system default.
        #[arg(long, conflicts_with = "file")]
        mic: Option<String>,
        /// Speak a WAV file instead of the microphone, at normal speed: for trying it out.
        #[arg(long)]
        file: Option<PathBuf>,
        /// The voice: supertonic:N (speakers 0 to 9), or a Piper voice from
        /// `livecap models list`, such as piper:es_ES-davefx-medium (add :N
        /// for a voice with several speakers), or apple:NAME on macOS. Without
        /// it, the most natural installed voice for the language that is
        /// allowed (see `livecap voices`).
        #[arg(long)]
        voice: Option<VoiceChoice>,
        /// Allow voices licensed only for non-commercial use: you agree to use
        /// them only for non-commercial purposes.
        #[arg(long)]
        non_commercial: bool,
        /// CPU threads for the voice.
        #[arg(long, default_value = "4")]
        voice_threads: NonZeroU16,
        #[command(flatten)]
        tuning: TuningArgs,
    },
    /// Caption a WAV file through the same pipeline.
    File {
        path: PathBuf,
        /// Feed the audio at normal speed, as a live source would, so delays are realistic.
        #[arg(long)]
        realtime: bool,
        #[command(flatten)]
        translate: TranslateArgs,
        #[command(flatten)]
        tuning: TuningArgs,
    },
}

// No clap defaults here: a flag left out must be told apart from one given,
// so that the window's saved settings fill in only what was not given.
// Defaults come from `TranslateSettings::default`.
#[derive(Args)]
struct TranslateArgs {
    /// Languages to translate into, comma-separated (e.g. fr,es). Default: no translation.
    #[arg(long, value_delimiter = ',')]
    to: Vec<Lang>,
    /// Language being spoken. Default: en.
    #[arg(long)]
    from: Option<Lang>,
    /// Translation engine for settled captions. Default: apple on macOS, gemma elsewhere.
    #[arg(long, value_enum)]
    engine: Option<Engine>,
    /// How to translate the guesses shown while someone is still speaking:
    /// off, auto (opus-mt where its model is installed, otherwise the same as
    /// --engine), or an engine's name. Default: auto.
    #[arg(long)]
    partials: Option<Partials>,
    /// CPU threads per language for Opus-MT. Default: 2.
    #[arg(long)]
    translate_threads: Option<NonZeroU16>,
    /// CPU threads per language for TranslateGemma, which runs mostly on the GPU. Default: 4.
    #[arg(long)]
    gemma_threads: Option<NonZeroU16>,
    /// Opus-MT model size; for a pair with no model in this size, the other.
    /// Default: big.
    #[arg(long, value_enum)]
    opus_size: Option<OpusSize>,
}

impl TranslateArgs {
    /// Only the flags that were given.
    fn overrides(&self) -> TranslateOverrides {
        TranslateOverrides {
            from: self.from.clone(),
            to: (!self.to.is_empty()).then(|| self.to.clone()),
            engine: self.engine,
            partials: self.partials,
            opus_size: self.opus_size,
            opus_threads: self.translate_threads,
            gemma_threads: self.gemma_threads,
        }
    }

    /// The flags given, with defaults for the rest.
    fn settings(&self) -> Result<TranslateSettings> {
        self.overrides().over(TranslateSettings::default())
    }
}

#[derive(Args)]
struct TuningArgs {
    /// What turns speech into text: parakeet (25 European languages, fastest),
    /// or a Whisper model (about 100 languages), such as whisper-turbo.
    #[arg(long, default_value_t)]
    recognizer: Recognizer,
    /// Where speech recognition runs.
    #[arg(long, value_enum, default_value_t = Provider::Cpu)]
    provider: Provider,
    /// Threads for speech recognition.
    #[arg(long, default_value = "4")]
    threads: NonZeroU16,
    /// Silence, in milliseconds, that ends a phrase.
    #[arg(long, default_value = "300")]
    silence_ms: NonZeroU64,
    /// Longest phrase, in seconds, before it is split. At least 1.
    #[arg(long, default_value = "8", value_parser = phrase_limit)]
    max_phrase_secs: PhraseLimit,
    /// Least time, in milliseconds, between partial captions.
    #[arg(long, default_value = "250")]
    partial_ms: NonZeroU64,
    /// Show how long each caption and translation took.
    #[arg(long)]
    stats: bool,
    /// When the session ends, save its last minute of audio, and the captions
    /// of that stretch, into this folder: for debugging, and replayable with
    /// `livecap file`.
    #[arg(long, value_name = "FOLDER")]
    save_audio: Option<PathBuf>,
}

impl TuningArgs {
    fn tuning(&self) -> Tuning {
        Tuning {
            recognizer: self.recognizer,
            provider: self.provider,
            threads: self.threads,
            min_silence: Positive::from_millis(self.silence_ms),
            max_speech: self.max_phrase_secs,
            partial_every: Positive::from_millis(self.partial_ms),
        }
    }
}

fn phrase_limit(s: &str) -> Result<PhraseLimit, String> {
    let secs: f32 = s.parse().map_err(|e| format!("{e}"))?;
    Positive::from_secs_f32(secs).and_then(PhraseLimit::new).ok_or_else(|| format!("must be at least {} s", MIN_PHRASE_LIMIT.as_secs()))
}

fn main() -> std::process::ExitCode {
    // While there is only this thread.
    recording::note_local_offset();
    // Finder may launch an app it has just let through Gatekeeper with a
    // `-psn_0_…` process serial number argument, which would fail parsing.
    let args = std::env::args_os().filter(|a| !a.to_string_lossy().starts_with("-psn_"));
    let Cli { models_dir, gui, command } = parse_cli(args);
    // The window needs the main thread. On macOS its event loop also runs
    // the main dispatch queue, which Apple's Translation framework relies on.
    let gui = match command {
        None => gui,
        Some(Command::Gui(args)) => args,
        Some(Command::Cli(command)) => return run_cli(models_dir, command),
    };
    #[cfg(windows)]
    detach_own_console();
    let GuiArgs { play, translate } = gui;
    let result = ModelStore::new(models_dir).and_then(|store| gui::run(store, translate.overrides(), play));
    // Started from Finder or the Start menu, there is no terminal to see it.
    if let Err(e) = &result
        && !std::io::stderr().is_terminal()
    {
        gui::show_error(&format!("{e:#}"));
    }
    std::process::ExitCode::from(report(result) as u8)
}

/// Parses the command line. The window's own options, such as `--to`, are
/// refused before a terminal command; `--models-dir` is for every command
/// and may go before or after it.
fn parse_cli(args: impl IntoIterator<Item = std::ffi::OsString>) -> Cli {
    try_parse_cli(args).unwrap_or_else(|e| e.exit())
}

/// [`parse_cli`], returning the error (or the help and version text) instead
/// of printing it and exiting.
fn try_parse_cli(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Cli, clap::Error> {
    use clap::{CommandFactory, FromArgMatches, parser::ValueSource};
    let mut matches = Cli::command().try_get_matches_from(args)?;
    if let Some((name, _)) = matches.subcommand()
        && name != "gui"
    {
        let window_only = matches
            .ids()
            .map(|id| id.as_str().to_owned())
            .find(|id| id != "models_dir" && matches.value_source(id) == Some(ValueSource::CommandLine));
        if let Some(id) = window_only {
            return Err(Cli::command().error(
                clap::error::ErrorKind::ArgumentConflict,
                format!("--{} is for the caption window; it cannot be used with `{name}`", id.replace('_', "-")),
            ));
        }
    }
    Cli::from_arg_matches_mut(&mut matches)
}

/// Runs a terminal command and exits.
fn run_cli(models_dir: Option<PathBuf>, command: CliCommand) -> std::process::ExitCode {
    // On macOS the main thread belongs to Apple's frameworks (see
    // `translate::serve_main_thread`), so the app runs on a thread of its own
    // and ends the process itself.
    #[cfg(target_os = "macos")]
    {
        std::thread::spawn(move || {
            // A panic must end the process too: the main thread never will.
            // (Printing to a closed pipe, as in `livecap devices | head`, panics.)
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| report(app(models_dir, command))));
            let _ = std::io::stdout().flush();
            std::process::exit(run.unwrap_or(101));
        });
        translate::serve_main_thread()
    }
    #[cfg(not(target_os = "macos"))]
    std::process::ExitCode::from(report(app(models_dir, command)) as u8)
}

/// A model's licence, and what it allows: "CC-BY-SA-4.0, from Blizzard-2013: non-commercial only".
fn licence_note(offer: &models::Offer) -> String {
    match offer.base {
        Some(base) if base != offer.licence => format!("{}, from {base}: {}", offer.licence, offer.terms()),
        _ => format!("{}: {}", offer.licence, offer.terms()),
    }
}

fn manage_models(store: &ModelStore, command: ModelsCommand) -> Result<()> {
    let mb = |bytes: u64| format!("{} MB", bytes.div_ceil(1_000_000));
    match command {
        ModelsCommand::List { lang } => {
            let catalog = store.refresh_catalog().unwrap_or_else(|e| {
                eprintln!("Could not get the latest list of models ({e:#}); showing the saved one.");
                store.catalog()
            });
            let primary = |code: &str| code.split('-').next().unwrap_or_default().to_owned();
            let shown = |model: &Model| match (model, &lang) {
                (Model::OpusMt(p), Some(l)) => &p.from == l || &p.to == l,
                (Model::Piper(id), Some(l)) => primary(id.entry().info().lang) == primary(l.as_str()),
                _ => true,
            };
            let terms = |model: &Model| catalog.find(model).map_or(String::new(), licence_note);
            println!("Installed, in {}:", store.root().display());
            for model in store.installed_models().iter().filter(|m| shown(m)) {
                println!("  {model:<36} {:>9}  {}", "", terms(model));
            }
            println!("Available:");
            for offer in catalog.offers().iter().filter(|o| shown(&o.model) && !store.is_installed(&o.model)) {
                println!("  {:<36} {:>9}  {}", offer.model, mb(offer.bytes), licence_note(offer));
            }
            Ok(())
        }
        ModelsCommand::Add { mut models, pack, non_commercial } => {
            let needs_list = !pack.is_empty() || models.iter().any(|m| matches!(m, Model::OpusMt(_)));
            let catalog = if needs_list { store.refresh_catalog()? } else { store.catalog() };
            let offered = catalog.pack_languages();
            for lang in &pack {
                let name = lang.english_name().map(|n| format!("{n} ({lang})")).unwrap_or_else(|| lang.to_string());
                if !offered.contains(lang) {
                    return Err(anyhow!("there is no language pack for {name}; see `livecap models list --lang {lang}`"));
                }
                let pack = catalog.language_pack(lang);
                let names: Vec<String> = pack.iter().map(|o| o.model.to_string()).collect();
                eprintln!("{name}: {}", names.join(", "));
                for offer in pack {
                    if !store.is_installed(&offer.model) && !models.contains(&offer.model) {
                        models.push(offer.model.clone());
                    }
                }
            }
            // Ctrl-C stops cleanly, keeping what was downloaded for next time.
            let cancel = Arc::new(AtomicBool::new(false));
            let on_ctrl_c = Arc::clone(&cancel);
            ctrlc::set_handler(move || on_ctrl_c.store(true, Ordering::Relaxed))?;
            for model in &models {
                let offer = catalog.find(model).ok_or_else(|| anyhow!("{model} cannot be downloaded; see `livecap models list`"))?;
                if offer.terms() == models::Terms::NonCommercial && !non_commercial {
                    bail!(
                        "{model} is licensed only for non-commercial use ({}); add --non-commercial if that is how you will use it",
                        licence_note(offer)
                    );
                }
                // Redrawn when the percentage changes, and each second for the speed.
                let mut last: Option<(u64, std::time::Instant)> = None;
                let installed = store.install(offer, &cancel, &mut |p| {
                    let pct = p.done * 100 / p.total.max(1);
                    let due = last.is_none_or(|(shown, at)| shown != pct || at.elapsed().as_secs() >= 1);
                    if due {
                        last = Some((pct, std::time::Instant::now()));
                        let pace = p.pace().map(|pace| format!(", {pace}")).unwrap_or_default();
                        // Spaces cover the end of a longer line drawn before.
                        eprint!("\r{model}: {pct}% of {}{pace}          ", mb(p.total));
                    }
                });
                if let Err(e) = installed {
                    eprintln!();
                    if e.is::<models::Cancelled>() {
                        return Err(anyhow!("stopped; run the same command again to continue the download"));
                    }
                    return Err(e);
                }
                eprintln!("\r{model}: installed ({}){:30}", mb(offer.bytes), "");
            }
            Ok(())
        }
        ModelsCommand::Remove { models } => {
            for model in &models {
                store.remove(model)?;
                println!("Deleted {model}");
            }
            Ok(())
        }
    }
}

/// livecap is a console program, so that its commands can print. Started
/// from the Start menu or Explorer:
/// - On Windows 11 24H2 and later, its manifest (packaging/livecap.manifest)
///   keeps Windows from giving it a console at all, so none flashes up. Its
///   output then goes nowhere, so it is sent to the log instead.
/// - On older Windows it gets a console window of its own, which the caption
///   window lets go of, closing it.
///
/// A console it shares, such as the terminal it was typed into, is left alone.
#[cfg(windows)]
fn detach_own_console() {
    use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    let mut processes = [0u32; 2];
    // SAFETY: the buffer is valid for the length given.
    let sharing = unsafe { GetConsoleProcessList(processes.as_mut_ptr(), processes.len() as u32) };
    match sharing {
        // No console: started detached. A parent may still have given it
        // pipes or files to write to, which are kept.
        0 => redirect_output(Inherited::Keep),
        // A console of its own.
        1 => {
            // SAFETY: no arguments; only detaches this process from its console.
            unsafe { FreeConsole() };
            redirect_output(Inherited::Replace);
        }
        _ => {}
    }
}

/// What to do with standard handles the process started with.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inherited {
    /// Keep those that lead somewhere, such as a parent's pipe.
    Keep,
    /// Replace them all: they were the console's, now freed.
    Replace,
}

/// Points standard output and error at `livecap.log` in the local data
/// folder (or at NUL), for both Rust and the C runtime the C++ libraries
/// print through. The previous launch's log is kept as `livecap.old.log`.
/// Started detached, they have nowhere to write. After `FreeConsole` they
/// still hold the freed console's handle values, which Windows can give to
/// files opened later: a stray log line would then be written into a
/// download or the settings file.
#[cfg(windows)]
fn redirect_output(inherited: Inherited) {
    use std::os::windows::io::IntoRawHandle;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_UNKNOWN, GetFileType};
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle};
    unsafe extern "C" {
        fn _open_osfhandle(handle: isize, flags: i32) -> i32;
        fn _dup2(from: i32, to: i32) -> i32;
    }
    // SAFETY: GetStdHandle takes a constant; GetFileType takes any handle
    // value and reports FILE_TYPE_UNKNOWN for one that is not open.
    let leads_somewhere = |std_handle| unsafe {
        let handle = GetStdHandle(std_handle);
        !handle.is_null() && handle != INVALID_HANDLE_VALUE && GetFileType(handle) != FILE_TYPE_UNKNOWN
    };
    let outputs: Vec<_> = [(STD_OUTPUT_HANDLE, 1), (STD_ERROR_HANDLE, 2)]
        .into_iter()
        .filter(|&(std_handle, _)| inherited == Inherited::Replace || !leads_somewhere(std_handle))
        .collect();
    if inherited == Inherited::Replace {
        // SAFETY: a null handle is what a process without a console has.
        unsafe { SetStdHandle(STD_INPUT_HANDLE, std::ptr::null_mut()) };
    }
    if outputs.is_empty() {
        return;
    }
    let log = folders::local_root()
        .ok()
        .and_then(|dir| {
            std::fs::create_dir_all(&dir).ok()?;
            let path = dir.join("livecap.log");
            // A copy still running keeps writing to the old one.
            let _ = std::fs::rename(&path, dir.join("livecap.old.log"));
            std::fs::File::create(path).ok()
        })
        .or_else(|| std::fs::OpenOptions::new().write(true).open("NUL").ok());
    for (std_handle, fd) in outputs {
        let handle = match log.as_ref().map(std::fs::File::try_clone) {
            Some(Ok(file)) => file.into_raw_handle(),
            _ => std::ptr::null_mut(),
        };
        // SAFETY: `handle` is open and stays open: the C runtime owns it once
        // `_open_osfhandle` succeeds, and it is never closed.
        unsafe {
            SetStdHandle(std_handle, handle);
            let crt = if handle.is_null() { -1 } else { _open_osfhandle(handle as isize, 0) };
            if crt >= 0 {
                _dup2(crt, fd);
            }
        }
    }
}

fn report(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Error: {e:#}");
            1
        }
    }
}

/// Runs a command-line command, off the main thread on macOS.
fn app(models_dir: Option<PathBuf>, command: CliCommand) -> Result<()> {
    let store = ModelStore::new(models_dir)?;

    match command {
        CliCommand::Models(command) => manage_models(&store, command),
        CliCommand::Devices => capture::list_devices(),
        CliCommand::Voices { lang } => {
            let voices = speak::installed_voices(&store);
            let shown: Vec<_> = voices.iter().filter(|v| lang.as_ref().is_none_or(|l| v.speaks(l))).collect();
            if shown.is_empty() {
                println!("No voices; add one with `livecap models add` (see `livecap models list --lang es`).");
            }
            for v in shown {
                println!("  {:<52} {} [{}]", v.to_string(), v.describe(), v.terms());
            }
            Ok(())
        }
        CliCommand::Run { source, device, translate, tuning } => run_session(&store, Source::new(source, device), &translate, &tuning),
        CliCommand::Speak { to, from, engine, output, mic, file, voice, non_commercial, voice_threads, tuning } => {
            let from = from.unwrap_or_else(|| "en".parse().expect("a valid language code"));
            let settings = TranslateSettings {
                languages: Languages::new(from, [to])?,
                engine: engine.unwrap_or_else(default_engine),
                partials: Partials::Off,
                ..TranslateSettings::default()
            };
            let source = match file {
                Some(path) => Source::File { path, pace: Pace::Live },
                None => Source::new(SourceKind::Mic, mic),
            };
            let permit = non_commercial.then(models::NonCommercialUse::agreed_by_user);
            let voice = match voice {
                Some(voice) => voice,
                None => choose_voice(&store, settings.languages.to().first().context("no language to speak")?, permit.as_ref())?,
            };
            run_speak(&store, source, settings, &output, VoiceSettings { choice: voice, permit, threads: voice_threads }, &tuning)
        }
        CliCommand::File { path, realtime, translate, tuning } => {
            let pace = if realtime { Pace::Live } else { Pace::Fast };
            run_session(&store, Source::File { path, pace }, &translate, &tuning)
        }
    }
}

/// Captions a device or a file until it ends or Ctrl-C is pressed.
fn run_session(store: &ModelStore, source: Source, translate: &TranslateArgs, tuning: &TuningArgs) -> Result<()> {
    eprintln!("Loading models…");
    let (tx, updates) = unbounded();
    let session = LiveSession::start(store.clone(), source, translate.settings()?, tuning.tuning(), move |u| {
        let _ = tx.send(u);
    })?;
    let stop = session.stopper();
    ctrlc::set_handler(stop).context("could not catch Ctrl-C")?;

    let mut display = Display::new(tuning.stats);
    let save = || save_audio(tuning, &session.recent());
    for update in updates {
        match update {
            Update::Note(note) => eprintln!("Note: {note}"),
            Update::Listening { device } => eprintln!("Listening to {device}. Press Ctrl-C to stop.\n"),
            Update::Event(event) => display.show(&event),
            Update::Stopped { dropped_buffers } => {
                display.end();
                if dropped_buffers > 0 {
                    eprintln!("{dropped_buffers} audio buffers were dropped because recognition fell behind.");
                }
                save();
                return Ok(());
            }
            Update::Failed(e) => {
                display.end();
                save();
                return Err(anyhow!(e));
            }
        }
    }
    Err(anyhow!("the session ended without reporting why"))
}

/// Saves the last minute of audio, if `--save-audio` asked for it.
/// Nothing heard (the session failed while loading): nothing to say.
fn save_audio(tuning: &TuningArgs, recent: &recording::Recent) {
    if let Some(dir) = &tuning.save_audio
        && !recent.is_empty()
    {
        match recent.save(dir) {
            Ok(wav) => eprintln!("Saved the last {} s of audio to {}", recording::KEEP.as_secs(), wav.display()),
            Err(e) => eprintln!("Could not save the audio: {e:#}"),
        }
    }
}

/// Listens and speaks each translated phrase into `output` until Ctrl-C is pressed.
/// The voice to speak `lang` with when none was named.
fn choose_voice(store: &ModelStore, lang: &Lang, permit: Option<&models::NonCommercialUse>) -> Result<VoiceChoice> {
    let installed = speak::installed_voices(store);
    if let Some(voice) = speak::best_voice(&installed, lang, permit) {
        eprintln!("Speaking with {} (choose another with --voice; see `livecap voices`).", voice.describe());
        return Ok(voice);
    }
    // None was allowed, so any that speaks it is non-commercial.
    if installed.iter().any(|v| v.speaks(lang)) {
        bail!(
            "the installed voices for {lang} are licensed only for non-commercial use: pass --non-commercial if that is how you use them, or add another voice (`livecap models list --lang {lang}`)"
        );
    }
    bail!("no installed voice speaks {lang}: add one (`livecap models list --lang {lang}`)")
}

fn run_speak(
    store: &ModelStore,
    source: Source,
    settings: TranslateSettings,
    output: &str,
    voice: VoiceSettings,
    tuning: &TuningArgs,
) -> Result<()> {
    let to = settings.languages.to().first().cloned().context("no language to speak")?;
    eprintln!("Loading models…");
    let (tx, updates) = unbounded();
    let session = SpeakSession::start(store.clone(), source, settings, tuning.tuning(), voice, output, move |u| {
        let _ = tx.send(u);
    })?;
    if !speak::is_virtual_mic(&session.output) {
        eprintln!("Note: {} does not look like a virtual microphone, so a meeting app cannot hear it.", session.output);
    }
    ctrlc::set_handler(session.interrupter()).context("could not catch Ctrl-C")?;

    let mut display = Display::new(tuning.stats);
    let mut result = Err(anyhow!("the session ended without reporting why"));
    for update in updates {
        match update {
            // Notes come from the speaking thread too, at any moment: printed
            // above the speech in progress, not into it.
            Update::Note(note) => display.note(&format!("Note: {note}")),
            Update::Listening { device } => {
                eprintln!("Listening to {device}, speaking {to} into {}. Press Ctrl-C to stop.\n", session.output)
            }
            Update::Event(event) => display.show(&event),
            Update::Stopped { .. } => {
                result = Ok(());
                break;
            }
            Update::Failed(e) => {
                result = Err(anyhow!(e));
                break;
            }
        }
    }
    display.end();
    save_audio(tuning, &session.recent());
    session.finish();
    result
}

/// Prints finals and their translations as permanent lines. Below them, the
/// speech still in progress (the partial and its translations) is redrawn in place.
struct Display {
    stats: bool,
    partial: Option<Partial>,
    partial_translations: BTreeMap<Lang, Text>,
    /// Lines the in-progress block currently takes up on screen.
    drawn: usize,
}

impl Display {
    /// Longer in-progress lines show only their end, so they never wrap.
    const WIDTH: usize = 100;
    const DIM: &str = "\x1b[2m";
    const RESET: &str = "\x1b[0m";
    const INDENT: &str = "           ↳ ";

    fn new(stats: bool) -> Self {
        Self { stats, partial: None, partial_translations: BTreeMap::new(), drawn: 0 }
    }

    fn show(&mut self, event: &Event) {
        let mut out = std::io::stdout().lock();
        self.clear_block(&mut out);
        let (dim, reset, indent) = (Self::DIM, Self::RESET, Self::INDENT);
        match event {
            Event::Caption(Caption::Partial(p)) => {
                // A partial for new speech makes the old partial's translations meaningless.
                if self.partial.as_ref().is_none_or(|old| old.utterance != p.utterance) {
                    self.partial_translations.clear();
                }
                self.partial = Some(p.clone());
            }
            Event::Caption(Caption::Final(f)) => {
                let at = f.span.start().as_duration().as_secs_f64();
                let _ = write!(out, "[{at:>7.1}s] {}", f.text);
                if self.stats {
                    let _ = write!(out, "  {dim}({:.1} s of speech, +{} ms){reset}", f.span.length().as_secs_f64(), f.latency.as_millis());
                }
                let _ = writeln!(out);
                // The partial was a guess at this same speech; it is now settled.
                self.partial = None;
                self.partial_translations.clear();
            }
            Event::Caption(Caption::Ended(u)) => {
                if self.partial.as_ref().is_some_and(|p| p.utterance == *u) {
                    self.partial = None;
                    self.partial_translations.clear();
                }
            }
            Event::Translated(Translation::Final(t)) => {
                match &t.outcome {
                    Ok(text) => {
                        let _ = write!(out, "{indent}{}: {text}", t.target);
                    }
                    Err(e) => {
                        let _ = write!(out, "{indent}{}: {dim}translation failed: {e}{reset}", t.target);
                    }
                }
                if self.stats {
                    let total = t.source.latency + t.took;
                    let _ = write!(out, "  {dim}(+{} ms, {} ms after speech){reset}", t.took.as_millis(), total.as_millis());
                }
                let _ = writeln!(out);
            }
            Event::Translated(Translation::Partial(t)) => {
                if self.partial.as_ref().is_some_and(|p| p.utterance == t.source.utterance) {
                    self.partial_translations.insert(t.target.clone(), t.outcome.clone());
                }
            }
        }
        self.draw_block(&mut out);
        let _ = out.flush();
    }

    /// Prints a line on stderr above the speech in progress, which is redrawn below it.
    fn note(&mut self, line: &str) {
        let mut out = std::io::stdout().lock();
        self.clear_block(&mut out);
        let _ = out.flush();
        eprintln!("{line}");
        self.draw_block(&mut out);
        let _ = out.flush();
    }

    fn clear_block(&mut self, out: &mut impl Write) {
        if self.drawn > 0 {
            let _ = write!(out, "\r\x1b[2K");
            for _ in 1..self.drawn {
                let _ = write!(out, "\x1b[1A\x1b[2K");
            }
        }
        self.drawn = 0;
    }

    fn draw_block(&mut self, out: &mut impl Write) {
        let Some(p) = &self.partial else { return };
        let (dim, reset) = (Self::DIM, Self::RESET);
        let _ = write!(out, "{dim}{}{reset}", tail(p.text.as_str(), Self::WIDTH));
        self.drawn = 1;
        for (lang, text) in &self.partial_translations {
            let room = Self::WIDTH.saturating_sub(Self::INDENT.chars().count() + lang.as_str().len() + 2);
            let line = tail(text.as_str(), room);
            let _ = write!(out, "\n{dim}{}{lang}: {line}{reset}", Self::INDENT);
            self.drawn += 1;
        }
    }

    fn end(&mut self) {
        if self.drawn > 0 {
            println!();
        }
    }
}

fn tail(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else if max_chars == 0 {
        String::new()
    } else {
        let skip = count - (max_chars - 1);
        format!("…{}", s.chars().skip(skip).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tails_fit_any_width() {
        assert_eq!(tail("hello", 10), "hello");
        assert_eq!(tail("hello", 3), "…lo");
        assert_eq!(tail("hello", 1), "…");
        assert_eq!(tail("hello", 0), "");
    }

    /// The replay command a recording saves sets `livecap file` up as the
    /// session was.
    #[test]
    fn a_recordings_replay_flags_set_the_session_up_again() {
        let ms = |ms| Positive::from_millis(NonZeroU64::new(ms).unwrap());
        let tuning = Tuning {
            threads: NonZeroU16::new(3).unwrap(),
            min_silence: ms(450),
            max_speech: PhraseLimit::new(ms(6_500)).unwrap(),
            partial_every: ms(400),
            recognizer: Recognizer::Whisper(models::WhisperSize::Turbo),
            ..Tuning::default()
        };
        let translate = TranslateOverrides {
            from: Some("es".parse().unwrap()),
            to: Some(vec!["fr".parse().unwrap(), "de".parse().unwrap()]),
            engine: Some(Engine::OpusMt),
            partials: Some(Partials::Off),
            opus_size: Some(OpusSize::Base),
            ..Default::default()
        }
        .over(TranslateSettings::default())
        .unwrap();
        let flags = format!("{} {}", translate.file_flags(), tuning.file_flags());
        let args = ["livecap", "file", "x.wav", "--realtime"].into_iter().chain(flags.split(' ')).map(Into::into);
        let Some(Command::Cli(CliCommand::File { realtime, translate: given, tuning: tuned, .. })) = parse_cli(args).command else {
            panic!("not a file command");
        };
        assert!(realtime);
        let again = given.settings().unwrap();
        assert_eq!(again.languages.from(), translate.languages.from());
        assert_eq!(again.languages.to(), translate.languages.to());
        assert_eq!((again.engine, again.partials, again.opus.size), (Engine::OpusMt, Partials::Off, OpusSize::Base));
        let again = tuned.tuning();
        assert_eq!(again.recognizer, tuning.recognizer);
        assert_eq!(again.threads, tuning.threads);
        assert_eq!(again.min_silence.get(), tuning.min_silence.get());
        assert_eq!(again.max_speech.get(), tuning.max_speech.get());
        assert_eq!(again.partial_every.get(), tuning.partial_every.get());
    }

    fn parse(line: &str) -> Result<Cli, clap::Error> {
        try_parse_cli(std::iter::once("livecap").chain(line.split_whitespace()).map(Into::into))
    }

    fn refused(line: &str) -> clap::error::ErrorKind {
        match parse(line) {
            Ok(_) => panic!("`{line}` was accepted"),
            Err(e) => e.kind(),
        }
    }

    /// clap's own checks of the definitions: names, conflicts, defaults.
    #[test]
    fn the_command_line_is_well_formed() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    /// `--models-dir` is for every command, before or after it.
    #[test]
    fn the_models_folder_goes_before_or_after_the_command() {
        for line in
            ["--models-dir D models list", "models --models-dir D list", "models list --models-dir D", "models add speech --models-dir D"]
        {
            let cli = parse(line).unwrap_or_else(|e| panic!("`{line}`: {e}"));
            assert_eq!(cli.models_dir, Some(PathBuf::from("D")), "`{line}`");
            assert!(matches!(cli.command, Some(Command::Cli(CliCommand::Models(_)))), "`{line}`");
        }
        assert!(parse("--models-dir D").unwrap().command.is_none());
    }

    /// The window's options open the window, alone or with `gui`, and are
    /// refused before a terminal command.
    #[test]
    fn window_options_are_only_for_the_window() {
        let cli = parse("--to fr,de --from es").unwrap();
        assert!(cli.command.is_none());
        let to: Vec<String> = cli.gui.translate.to.iter().map(ToString::to_string).collect();
        assert_eq!(to, ["fr", "de"]);
        assert!(matches!(parse("gui --to fr").unwrap().command, Some(Command::Gui(_))));
        assert_eq!(refused("--to fr models list"), clap::error::ErrorKind::ArgumentConflict);
        assert_eq!(refused("--play x.wav devices"), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn models_add_needs_models_or_packs() {
        assert_eq!(refused("models add"), clap::error::ErrorKind::MissingRequiredArgument);
        let Some(Command::Cli(CliCommand::Models(ModelsCommand::Add { models, pack, non_commercial }))) =
            parse("models add --pack es,fr").unwrap().command
        else {
            panic!("not models add");
        };
        assert!(models.is_empty() && !non_commercial);
        assert_eq!(pack.iter().map(ToString::to_string).collect::<Vec<_>>(), ["es", "fr"]);
        assert_eq!(refused("models add no-such-model"), clap::error::ErrorKind::ValueValidation);
        assert_eq!(refused("models remove"), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn speak_takes_a_microphone_or_a_file_not_both() {
        assert!(parse("speak --to es --output BlackHole --mic USB").is_ok());
        assert!(parse("speak --to es --output BlackHole --file x.wav").is_ok());
        assert_eq!(refused("speak --to es --output BlackHole --mic USB --file x.wav"), clap::error::ErrorKind::ArgumentConflict);
        assert_eq!(refused("speak --output BlackHole"), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn phrases_are_at_least_a_second() {
        assert!(parse("file x.wav --max-phrase-secs 1").is_ok());
        assert!(parse("file x.wav --max-phrase-secs 12.5").is_ok());
        for bad in ["0.5", "0", "soon"] {
            assert_eq!(refused(&format!("file x.wav --max-phrase-secs {bad}")), clap::error::ErrorKind::ValueValidation, "{bad}");
        }
        // clap reads a negative number as a flag, so it never reaches the check.
        assert_eq!(refused("file x.wav --max-phrase-secs -1"), clap::error::ErrorKind::UnknownArgument);
    }
}
