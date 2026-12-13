//! A captioning session: loading models, then running recognition and
//! translation on audio. Shared by the command line and the GUI.

use std::thread::{self, JoinHandle};

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, never, select, unbounded};

use crate::audio::Conditioner;
use crate::capture::{self, DeviceStream, Source};
use crate::caption::Caption;
use crate::models::ModelStore;
use crate::transcribe::{Transcriber, Tuning};
use crate::translate::{self, Engine, GemmaSettings, Lanes, Lang, Languages, OpusSettings, Pair, Partials, Translation, Worker};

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

/// The default engine for finals: Apple's on macOS, TranslateGemma elsewhere.
pub fn default_engine() -> Engine {
    #[cfg(target_os = "macos")]
    return Engine::Apple;
    #[cfg(not(target_os = "macos"))]
    Engine::Gemma
}

/// Everything a session needs, loaded, so nothing can fail once audio flows.
pub struct Prepared {
    transcriber: Transcriber,
    translators: Vec<(Lang, Lanes)>,
    translate_partials: bool,
    /// Things worth telling the user that did not stop the session.
    pub notes: Vec<String>,
}

pub fn prepare(store: &ModelStore, translate: &TranslateSettings, tuning: &Tuning) -> Result<Prepared> {
    let speech = store.speech()?;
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
    let transcriber = Transcriber::new(&speech, tuning)?;
    Ok(Prepared { transcriber, translators, translate_partials: translate.partials != Partials::Off, notes })
}

#[derive(Clone, Debug)]
pub enum Event {
    Caption(Caption),
    Translated(Translation),
}

/// Starts recognition and translation on their own threads. The returned
/// channel closes once the audio ends and every translation is done.
pub fn start_pipeline(stream: DeviceStream, prepared: Prepared) -> Result<(Receiver<Event>, JoinHandle<()>)> {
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

/// What a [`LiveSession`] reports, in this order: any `Note`s, `Listening`,
/// `Event`s, then `Stopped`. `Failed` can replace everything from `Listening` on.
#[derive(Debug)]
pub enum Update {
    Note(String),
    Listening { device: String },
    Event(Event),
    /// The audio has stopped and every translation is done.
    Stopped { dropped_buffers: u64 },
    Failed(String),
}

/// Captions live audio on a thread of its own, from loading the models to
/// the last translation. Loading can take seconds, so it never blocks the caller.
pub struct LiveSession {
    stop: Sender<()>,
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
        thread::Builder::new().name("session".into()).spawn(move || {
            let update = match run(&store, &source, &translate, &tuning, &stop_rx, &out) {
                Ok(dropped_buffers) => Update::Stopped { dropped_buffers },
                Err(e) => Update::Failed(format!("{e:#}")),
            };
            out(update);
        })?;
        Ok(Self { stop })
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
    let (events, pipeline) = start_pipeline(stream, prepared)?;

    let mut capture = Some(capture);
    let mut dropped = 0;
    let mut stop = stop.clone();
    loop {
        select! {
            recv(events) -> event => match event {
                Ok(event) => out(Update::Event(event)),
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
