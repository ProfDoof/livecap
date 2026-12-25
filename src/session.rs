//! A captioning session: loading models, then running recognition and
//! translation on audio. Shared by the command line and the GUI.

use std::num::NonZeroU16;
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::{Result, bail};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, never, select, unbounded};

use crate::audio::Conditioner;
use crate::caption::Caption;
use crate::capture::{self, DeviceStream, Source};
use crate::models::{ModelStore, OpusSize};
use crate::recording::Recent;
use crate::transcribe::{Recognizer, Transcriber, Tuning};
use crate::translate::{self, Answer, Engine, GemmaSettings, Lanes, Lang, Languages, OpusSettings, Pair, Partials, Translation, Worker};

/// What to translate into, and how.
#[derive(Clone, Debug)]
pub struct TranslateSettings {
    pub languages: Languages,
    /// Engine for finals.
    pub engine: Engine,
    pub partials: Partials,
    pub opus: OpusSettings,
    pub gemma: GemmaSettings,
}

impl Default for TranslateSettings {
    /// English, translated into nothing until languages are chosen.
    fn default() -> Self {
        let threads = |n| NonZeroU16::new(n).expect("defaults are not 0");
        Self {
            languages: Languages::new("en".parse().expect("a valid language code"), []).expect("no targets"),
            engine: default_engine(),
            partials: Partials::Auto,
            opus: OpusSettings { size: OpusSize::Big, threads: threads(2) },
            gemma: GemmaSettings { threads: threads(4), answer: Answer::default() },
        }
    }
}

/// Translation settings that were each either given (by command-line flags)
/// or left unset, to be laid over settings from somewhere else.
#[derive(Clone, Debug, Default)]
pub struct TranslateOverrides {
    pub from: Option<Lang>,
    pub to: Option<Vec<Lang>>,
    pub engine: Option<Engine>,
    pub partials: Option<Partials>,
    pub opus_size: Option<OpusSize>,
    pub opus_threads: Option<NonZeroU16>,
    pub gemma_threads: Option<NonZeroU16>,
}

impl TranslateOverrides {
    /// `base`, with whatever was given here replacing its value. Fails if
    /// the languages that result break [`Languages`]' rules, such as a
    /// target given here that is the spoken language in `base`.
    pub fn over(&self, base: TranslateSettings) -> Result<TranslateSettings> {
        let from = self.from.clone().unwrap_or_else(|| base.languages.from().clone());
        let to = self.to.clone().unwrap_or_else(|| base.languages.to().to_vec());
        Ok(TranslateSettings {
            languages: Languages::new(from, to)?,
            engine: self.engine.unwrap_or(base.engine),
            partials: self.partials.unwrap_or(base.partials),
            opus: OpusSettings { size: self.opus_size.unwrap_or(base.opus.size), threads: self.opus_threads.unwrap_or(base.opus.threads) },
            gemma: GemmaSettings { threads: self.gemma_threads.unwrap_or(base.gemma.threads), ..base.gemma },
        })
    }
}

impl TranslateSettings {
    /// The `livecap file` flags that set a session up the same way.
    pub fn file_flags(&self) -> String {
        use clap::ValueEnum;
        let name = |e: Engine| e.to_possible_value().map(|v| v.get_name().to_owned()).unwrap_or_default();
        let partials = match self.partials {
            Partials::Off => "off".to_owned(),
            Partials::Auto => "auto".to_owned(),
            Partials::With(e) => name(e),
        };
        let size = self.opus.size.to_possible_value().map(|v| v.get_name().to_owned()).unwrap_or_default();
        let mut flags = format!("--from {}", self.languages.from());
        if !self.languages.to().is_empty() {
            let to: Vec<_> = self.languages.to().iter().map(Lang::to_string).collect();
            flags += &format!(" --to {}", to.join(","));
        }
        flags += &format!(" --engine {} --partials {partials} --opus-size {size}", name(self.engine));
        flags
    }
}

/// The default engine for finals: Apple's on macOS, TranslateGemma elsewhere.
pub fn default_engine() -> Engine {
    Engine::default()
}

/// Everything a session needs, loaded, so nothing can fail once audio flows.
struct Prepared {
    transcriber: Transcriber,
    translators: Vec<(Lang, Lanes)>,
    translate_partials: bool,
    /// Things worth telling the user that did not stop the session.
    notes: Vec<String>,
}

fn prepare(store: &ModelStore, translate: &TranslateSettings, tuning: &Tuning) -> Result<Prepared> {
    let spoken = translate.languages.from();
    let installed: Vec<Recognizer> = Recognizer::all().filter(|r| store.is_installed(&r.model())).collect();
    tuning.recognizer.check(spoken, &installed)?;
    let speech = match tuning.recognizer {
        Recognizer::Parakeet => match store.speech() {
            Ok(speech) => speech,
            // Parakeet is the default: point at a Whisper model if one is there.
            Err(e) => match installed.iter().find(|r| matches!(r, Recognizer::Whisper(_))) {
                Some(whisper) => bail!("{e:#}\nOr use the Whisper model that is installed: --recognizer {whisper}"),
                None => return Err(e),
            },
        },
        Recognizer::Whisper(size) => store.whisper(size)?,
    };
    let open = |engine, pair: &Pair| translate::open(engine, store, pair, translate.opus, translate.gemma);
    let mut notes = Vec::new();
    let mut translators = Vec::new();
    for pair in translate.languages.pairs() {
        let engine = translate.engine;
        let finals = open(engine, &pair)?;
        let to = pair.to();
        let lanes = match translate.partials {
            Partials::Off => Lanes::One(finals),
            Partials::With(partial) if partial == engine => Lanes::One(finals),
            Partials::With(partial) => Lanes::Split { finals, partials: open(partial, &pair)? },
            Partials::Auto if engine == Engine::OpusMt => Lanes::One(finals),
            Partials::Auto => match translate::open_opus_any_size(store, &pair, translate.opus) {
                Ok(partials) => Lanes::Split { finals, partials },
                Err(e) => {
                    notes.push(format!("{to} partials will use the same engine as finals. {e:#}"));
                    Lanes::One(finals)
                }
            },
        };
        translators.push((to.clone(), lanes));
    }
    let transcriber = Transcriber::new(&speech, tuning, spoken)?;
    Ok(Prepared { transcriber, translators, translate_partials: translate.partials != Partials::Off, notes })
}

#[derive(Clone, Debug)]
pub enum Event {
    Caption(Caption),
    Translated(Translation),
}

/// Starts recognition and translation on their own threads. The returned
/// channel closes once the audio ends and every translation is done.
fn start_pipeline(stream: DeviceStream, prepared: Prepared, recent: Arc<Recent>) -> Result<(Receiver<Event>, JoinHandle<()>)> {
    let Prepared { mut transcriber, translators, translate_partials, notes: _ } = prepared;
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
            let audio = conditioner.process(&buffer);
            recent.push(&audio);
            transcriber.push(&audio, &mut emit);
        }
        let audio = conditioner.flush();
        recent.push(&audio);
        transcriber.push(&audio, &mut emit);
        transcriber.finish(&mut emit);
        for worker in workers {
            worker.finish();
        }
    })?;
    Ok((events, handle))
}

/// What a [`LiveSession`] reports, in this order: any `Note`s, `Listening`,
/// `Event`s, then `Stopped`. `Failed` can replace everything from `Listening` on.
#[derive(Debug)]
pub enum Update {
    Note(String),
    Listening {
        device: String,
    },
    Event(Event),
    /// The audio has stopped and every translation is done.
    Stopped {
        dropped_buffers: u64,
    },
    Failed(String),
}

/// Captions live audio on a thread of its own, from loading the models to
/// the last translation. Loading can take seconds, so it never blocks the caller.
pub struct LiveSession {
    stop: Sender<()>,
    recent: Arc<Recent>,
}

impl LiveSession {
    /// `out` receives every update, on the session's thread.
    pub fn start(
        store: ModelStore,
        source: Source,
        translate: TranslateSettings,
        tuning: Tuning,
        out: impl Fn(Update) + Send + 'static,
    ) -> Result<Self> {
        let (stop, stop_rx) = bounded(1);
        // At normal speed, as the session heard it, so partials come as they did.
        let flags = format!("--realtime {} {}", translate.file_flags(), tuning.file_flags());
        let recent = Arc::new(Recent::new(flags));
        let kept = recent.clone();
        thread::Builder::new().name("session".into()).spawn(move || {
            let update = match run(&store, &source, &translate, &tuning, &stop_rx, &kept, &out) {
                Ok(dropped_buffers) => Update::Stopped { dropped_buffers },
                Err(e) => Update::Failed(format!("{e:#}")),
            };
            out(update);
        })?;
        Ok(Self { stop, recent })
    }

    /// The last minute of audio and captions, which can be saved for
    /// debugging. It outlives the session, so it can be saved afterwards.
    pub fn recent(&self) -> Arc<Recent> {
        self.recent.clone()
    }

    /// Something that stops the session when called, from any thread.
    pub fn stopper(&self) -> impl Fn() + Send + 'static {
        let stop = self.stop.clone();
        move || {
            let _ = stop.try_send(());
        }
    }

    /// Stops listening. Captions and translations already under way still
    /// arrive, followed by [`Update::Stopped`].
    pub fn stop(&self) {
        let _ = self.stop.try_send(());
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Returns how many audio buffers were dropped because recognition fell behind.
fn run(
    store: &ModelStore,
    source: &Source,
    translate: &TranslateSettings,
    tuning: &Tuning,
    stop: &Receiver<()>,
    recent: &Arc<Recent>,
    out: &impl Fn(Update),
) -> Result<u64> {
    let prepared = prepare(store, translate, tuning)?;
    for note in &prepared.notes {
        out(Update::Note(note.clone()));
    }
    // Stopped (or abandoned) while loading.
    if !matches!(stop.try_recv(), Err(TryRecvError::Empty)) {
        return Ok(0);
    }
    let (capture, stream) = capture::start(source)?;
    out(Update::Listening { device: format!("{} ({})", capture.device_name, stream.format) });
    let (events, pipeline) = start_pipeline(stream, prepared, recent.clone())?;

    let mut capture = Some(capture);
    let mut dropped = 0;
    let mut stop = stop.clone();
    loop {
        select! {
            recv(events) -> event => match event {
                Ok(event) => {
                    recent.note(&event);
                    out(Update::Event(event));
                }
                Err(_) => break,
            },
            recv(stop) -> _ => {
                // Closing the device ends the audio; the pipeline then drains.
                if let Some(c) = capture.take() {
                    dropped = c.dropped_buffers();
                }
                stop = never();
            },
        }
    }
    if let Some(c) = capture.take() {
        dropped = c.dropped_buffers();
    }
    pipeline.join().map_err(|_| anyhow::anyhow!("transcription thread panicked"))?;
    Ok(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lang(code: &str) -> Lang {
        code.parse().unwrap()
    }

    #[test]
    fn only_given_overrides_replace_the_base() {
        let base = TranslateSettings {
            languages: Languages::new(lang("en"), [lang("fr")]).unwrap(),
            engine: Engine::OpusMt,
            opus: OpusSettings { size: OpusSize::Base, threads: NonZeroU16::new(3).unwrap() },
            ..TranslateSettings::default()
        };
        let overrides = TranslateOverrides { to: Some(vec![lang("de")]), ..Default::default() };
        let got = overrides.over(base).unwrap();
        assert_eq!(got.languages.to(), [lang("de")]);
        assert_eq!(got.engine, Engine::OpusMt);
        assert_eq!(got.opus.size, OpusSize::Base);
        assert_eq!(got.opus.threads.get(), 3);
    }

    #[test]
    fn no_overrides_means_defaults() {
        let got = TranslateOverrides::default().over(TranslateSettings::default()).unwrap();
        assert_eq!(got.languages.from().as_str(), "en");
        assert!(got.languages.to().is_empty());
        assert_eq!(got.engine, default_engine());
    }

    #[test]
    fn overrides_cannot_make_the_spoken_language_a_target() {
        let base = TranslateSettings { languages: Languages::new(lang("en"), [lang("fr")]).unwrap(), ..TranslateSettings::default() };
        let overrides = TranslateOverrides { from: Some(lang("fr")), ..Default::default() };
        assert!(overrides.over(base).is_err());
    }
}
