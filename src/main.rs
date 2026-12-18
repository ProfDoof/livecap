mod audio;
mod capture;
mod caption;
mod models;
mod narrow_path;
mod transcribe;
mod translate;

use std::collections::BTreeMap;
use std::num::{NonZeroU16, NonZeroU64};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use clap::{Args, Parser, Subcommand, ValueEnum};
use crossbeam_channel::{Receiver, RecvTimeoutError, bounded, unbounded};

use audio::{Channels, Conditioner, DeviceFormat, SampleRate};
use capture::{DeviceStream, Source};
use caption::{Caption, Partial, Text};
use models::{Model, ModelStore, OpusSize};
use transcribe::{MIN_PHRASE_LIMIT, PhraseLimit, Positive, Provider, Transcriber, Tuning};
use translate::{Engine, GemmaSettings, Lanes, Lang, Languages, OpusSettings, Pair, Partials, Translation, Worker};

#[derive(Parser)]
#[command(version, about = "Live captions and translation from system audio or a microphone, on-device")]
struct Cli {
    /// Folder for model files (default: the platform's per-user data folder).
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// List the installed models and those that can be downloaded.
    List {
        /// Only models that translate from or into this language.
        #[arg(long)]
        lang: Option<Lang>,
    },
    /// Download models. Captions need `speech`; the translators are
    /// `translategemma` and Opus-MT models such as `opus-mt-tc-big-en-fr`
    /// (better) or `opus-mt-en-fr` (faster).
    Add {
        #[arg(required_unless_present = "pack")]
        models: Vec<Model>,
        /// Language packs, such as `es,fr`: speech recognition, and Opus-MT
        /// between English and each language both ways, so captions work
        /// from the start.
        #[arg(long, value_delimiter = ',')]
        pack: Vec<Lang>,
    },
    /// Delete downloaded models.
    Remove {
        #[arg(required = true)]
        models: Vec<Model>,
    },
}

#[derive(Subcommand)]
enum Command {
    /// List, download or delete models.
    #[command(subcommand)]
    Models(ModelsCommand),
    /// List audio devices.
    Devices,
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

#[derive(Clone, Copy, ValueEnum)]
enum SourceKind {
    /// What the computer is playing.
    System,
    /// A microphone.
    Mic,
}

#[derive(Args)]
struct TranslateArgs {
    /// Languages to translate into, comma-separated (e.g. fr,es). Default: no translation.
    #[arg(long, value_delimiter = ',')]
    to: Vec<Lang>,
    /// Language being spoken.
    #[arg(long, default_value = "en")]
    from: Lang,

    /// Translation engine for settled captions.
    #[arg(long, value_enum, default_value_t = default_engine())]
    engine: Engine,
    /// How to translate the guesses shown while someone is still speaking:
    /// off, auto (opus-mt where its model is installed, otherwise the same as
    /// --engine), or an engine's name.
    #[arg(long, default_value = "auto")]
    partials: Partials,
    /// CPU threads per language for Opus-MT.
    #[arg(long, default_value = "2")]
    translate_threads: NonZeroU16,
    /// CPU threads per language for TranslateGemma, which runs mostly on the GPU.
    #[arg(long, default_value = "4")]
    gemma_threads: NonZeroU16,
    /// Opus-MT model size. For a pair with no model in this size, the other.
    #[arg(long, value_enum, default_value_t = OpusSize::Big)]
    opus_size: OpusSize,
}

fn default_engine() -> Engine {
    #[cfg(target_os = "macos")]
    return Engine::Apple;
    #[cfg(not(target_os = "macos"))]
    Engine::Gemma
}

#[derive(Args)]
struct TuningArgs {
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
}

impl TuningArgs {
    fn tuning(&self) -> Tuning {
        Tuning {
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
    Positive::from_secs_f32(secs)
        .and_then(PhraseLimit::new)
        .ok_or_else(|| format!("must be at least {} s", MIN_PHRASE_LIMIT.as_secs()))
}

fn main() -> std::process::ExitCode {
    let cli = Cli::parse();

    // On macOS the main thread belongs to Apple's frameworks (see
    // `translate::serve_main_thread`), so the app runs on a thread of its own
    // and ends the process itself.
    #[cfg(target_os = "macos")]
    {
        thread::spawn(move || {
            // A panic must end the process too: the main thread never will.
            // (Printing to a closed pipe, as in `livecap devices | head`, panics.)
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| report(app(cli))));
            let _ = std::io::stdout().flush();
            std::process::exit(run.unwrap_or(101));
        });
        translate::serve_main_thread()
    }
    #[cfg(not(target_os = "macos"))]
    std::process::ExitCode::from(report(app(cli)) as u8)
}

fn manage_models(store: &ModelStore, command: ModelsCommand) -> Result<()> {
    let mb = |bytes: u64| format!("{} MB", bytes.div_ceil(1_000_000));
    match command {
        ModelsCommand::List { lang } => {
            let catalog = store.refresh_catalog().unwrap_or_else(|e| {
                eprintln!("Could not get the latest list of models ({e:#}); showing the saved one.");
                store.catalog()
            });
            let shown = |model: &Model| match (model, &lang) {
                (Model::OpusMt(p), Some(l)) => &p.from == l || &p.to == l,
                _ => true,
            };
            println!("Installed, in {}:", store.root().display());
            for model in store.installed_models().iter().filter(|m| shown(m)) {
                println!("  {model}");
            }
            println!("Available:");
            for offer in catalog.offers().iter().filter(|o| shown(&o.model) && !store.is_installed(&o.model)) {
                println!("  {:<28} {:>9}", offer.model, mb(offer.bytes));
            }
            Ok(())
        }
        ModelsCommand::Add { mut models, pack } => {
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
                let offer = catalog
                    .find(model)
                    .ok_or_else(|| anyhow!("{model} cannot be downloaded; see `livecap models list`"))?;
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

fn report(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Error: {e:#}");
            1
        }
    }
}

fn app(cli: Cli) -> Result<()> {
    let store = ModelStore::new(cli.models_dir)?;

    match cli.command {
        Command::Models(command) => manage_models(&store, command),
        Command::Devices => capture::list_devices(),
        Command::Run { source, device, translate, tuning } => {
            let source = match source {
                SourceKind::System => Source::System { device },
                SourceKind::Mic => Source::Microphone { device },
            };
            run_live(&store, &source, &translate, &tuning)
        }
        Command::File { path, realtime, translate, tuning } => run_file(&store, &path, realtime, &translate, &tuning),
    }
}

/// Loads everything a session needs, so nothing can fail once audio is flowing.
struct Prepared {
    transcriber: Transcriber,
    translators: Vec<(Lang, Lanes)>,
    translate_partials: bool,
}

fn prepare(store: &ModelStore, translate: &TranslateArgs, tuning: &TuningArgs) -> Result<Prepared> {
    let installed = store.speech()?;
    let opus = OpusSettings { size: translate.opus_size, threads: translate.translate_threads };
    let languages = Languages::new(translate.from.clone(), translate.to.iter().cloned())?;
    let gemma = GemmaSettings { threads: translate.gemma_threads };
    let open = |engine, pair: &Pair| translate::open(engine, store, pair, opus, gemma);
    let translators = languages
        .pairs()
        .map(|pair| {
            let engine = translate.engine;
            let finals = open(engine, &pair)?;
            let to = pair.to();
            let lanes = match translate.partials {
                Partials::Off => Lanes::One(finals),
                Partials::With(partial) if partial == engine => Lanes::One(finals),
                Partials::With(partial) => Lanes::Split { finals, partials: open(partial, &pair)? },
                Partials::Auto if engine == Engine::OpusMt => Lanes::One(finals),
                Partials::Auto => match translate::open_opus_any_size(store, &pair, opus) {
                    Ok(partials) => Lanes::Split { finals, partials },
                    Err(e) => {
                        eprintln!("Note: {to} partials will use the same engine as finals. {e:#}");
                        Lanes::One(finals)
                    }
                },
            };
            Ok((to.clone(), lanes))
        })
        .collect::<Result<_>>()?;
    eprintln!("Loading models…");
    let transcriber = Transcriber::new(&installed, &tuning.tuning())?;
    Ok(Prepared { transcriber, translators, translate_partials: translate.partials != Partials::Off })
}

enum Event {
    Caption(Caption),
    Translated(Translation),
}

/// Starts recognition and translation on their own threads. The returned
/// channel closes once the audio ends and every translation is done.
fn start_pipeline(stream: DeviceStream, prepared: Prepared) -> Result<(Receiver<Event>, JoinHandle<()>)> {
    let Prepared { mut transcriber, translators, translate_partials } = prepared;
    let (events_tx, events) = unbounded();
    let workers = translators
        .into_iter()
        .map(|(lang, lanes)| {
            let tx = events_tx.clone();
            Worker::spawn(lang, lanes, move |t| tx.send(Event::Translated(t)).is_ok())
        })
        .collect::<Result<Vec<_>>>()?;
    let mut conditioner = Conditioner::new(stream.format)?;

    let handle = thread::Builder::new().name("transcribe".into()).spawn(move || {
        let mut emit = |caption: Caption| {
            for worker in &workers {
                match &caption {
                    Caption::Final(f) => worker.send_final(f.clone()),
                    Caption::Partial(p) if translate_partials => worker.send_partial(p.clone()),
                    Caption::Partial(_) => {}
                    Caption::Ended(u) => worker.send_ended(*u),
                }
            }
            let _ = events_tx.send(Event::Caption(caption));
        };
        // Ends when the audio source closes its sender.
        for buffer in stream.buffers {
            transcriber.push(&conditioner.process(&buffer), &mut emit);
        }
        transcriber.push(&conditioner.flush(), &mut emit);
        transcriber.finish(&mut emit);
        for worker in workers {
            worker.finish();
        }
    })?;
    Ok((events, handle))
}

fn run_live(store: &ModelStore, source: &Source, translate: &TranslateArgs, tuning: &TuningArgs) -> Result<()> {
    // Load everything before opening the device, so no audio piles up meanwhile.
    let prepared = prepare(store, translate, tuning)?;
    let (capture, stream) = capture::start(source)?;
    eprintln!("Listening to {} ({}). Press Ctrl-C to stop.\n", capture.device_name, stream.format);

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || stop.store(true, Ordering::Relaxed)).context("could not catch Ctrl-C")?;
    }

    let (events, worker) = start_pipeline(stream, prepared)?;
    let mut display = Display::new(tuning.stats);
    let mut capture = Some(capture);
    loop {
        if stop.load(Ordering::Relaxed)
            && let Some(c) = capture.take()
        {
            let dropped = c.dropped_buffers();
            drop(c);
            if dropped > 0 {
                eprintln!("\n{dropped} audio buffers were dropped because recognition fell behind.");
            }
        }
        match events.recv_timeout(Duration::from_millis(100)) {
            Ok(event) => display.show(&event),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    display.end();
    worker.join().map_err(|_| anyhow!("transcription thread panicked"))
}

fn run_file(store: &ModelStore, path: &Path, realtime: bool, translate: &TranslateArgs, tuning: &TuningArgs) -> Result<()> {
    let prepared = prepare(store, translate, tuning)?;
    let wave = sherpa_onnx::Wave::read(&path.to_string_lossy())
        .with_context(|| format!("could not read {} as a WAV file", path.display()))?;
    let format = DeviceFormat {
        rate: SampleRate::new(u32::try_from(wave.sample_rate())?).context("WAV has a 0 Hz sample rate")?,
        // sherpa-onnx's reader returns the first channel only.
        channels: Channels::new(1).expect("1 is not 0"),
    };

    // Play the file into the pipeline 10 ms at a time, as a device would.
    let samples = wave.samples().to_vec();
    let (tx, buffers) = bounded(256);
    let feeder = thread::spawn(move || {
        let chunk = (format.rate.hz() / 100) as usize;
        for buffer in samples.chunks(chunk) {
            if tx.send(buffer.to_vec()).is_err() {
                break;
            }
            if realtime {
                thread::sleep(Duration::from_millis(10));
            }
        }
    });

    let (events, worker) = start_pipeline(DeviceStream { format, buffers }, prepared)?;
    let mut display = Display::new(tuning.stats);
    for event in events {
        display.show(&event);
    }
    display.end();
    let _ = feeder.join();
    worker.join().map_err(|_| anyhow!("transcription thread panicked"))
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
            let line = tail(text.as_str(), Self::WIDTH - Self::INDENT.chars().count() - lang.as_str().len() - 2);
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
    } else {
        let skip = count - (max_chars - 1);
        format!("…{}", s.chars().skip(skip).collect::<String>())
    }
}
