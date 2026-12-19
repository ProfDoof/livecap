//! Speaking translations in a synthetic voice.
//!
//! A [`Voice`] is opened for one language, and only if it speaks that
//! language, so a session can never reach a phrase it cannot say. It speaks
//! [`Text`], which is never empty.
//!
//! The voices are Supertonic 3 (31 languages, ten speakers), Piper voices
//! (one language each), which take espeak-ng's pronunciation, and on macOS
//! the system's own voices. A Piper voice licensed only for non-commercial
//! use opens only with a [`NonCommercialUse`].

#[cfg(target_os = "macos")]
pub mod apple;

use std::fmt;
use std::num::NonZeroU16;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Sender, unbounded};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig};

use crate::audio::SampleRate;
use crate::caption::Text;
use crate::capture::Source;
use crate::models::{Model, ModelStore, NonCommercialUse, Permission, PiperEntry, PiperId, PiperVoice, Quality, SupertonicModel, Terms};
use crate::phonemes::Phonemizer;
use crate::playback::Output;
use crate::recording::Recent;
use crate::session::{Event, LiveSession, TranslateSettings, Update};
use crate::transcribe::Tuning;
use crate::translate::{Lang, Partials, Translation};

/// How far speech may fall behind before what is waiting is dropped, so the
/// listener hears what is being said now rather than a minute ago.
pub const MAX_BEHIND: Duration = Duration::from_secs(10);

/// The languages Supertonic 3 speaks, by their primary language subtag.
const LANGUAGES: [&str; 31] = [
    "ar", "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt", "lv", "nl", "pl",
    "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
];

/// Diffusion steps per phrase. Fewer is faster: 3 was as clear as the default
/// 5 when checked by speech recognition, at 0.3 s rather than 0.5 s a
/// sentence; 2 was garbled.
const STEPS: i32 = 3;

/// One of the voice model's ten speakers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speaker(u8);

impl Speaker {
    pub const COUNT: u8 = 10;

    pub fn new(n: u8) -> Option<Self> {
        (n < Self::COUNT).then_some(Self(n))
    }
}

impl Speaker {
    pub fn all() -> impl Iterator<Item = Self> {
        (0..Self::COUNT).map(Self)
    }
}

impl serde::Serialize for Speaker {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u8(self.0)
    }
}

impl<'de> serde::Deserialize<'de> for Speaker {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let n = u8::deserialize(d)?;
        Self::new(n).ok_or_else(|| serde::de::Error::custom(format!("no voice {n}")))
    }
}

impl Default for Speaker {
    /// The male Spanish voice chosen by ear.
    fn default() -> Self {
        Self(8)
    }
}

impl FromStr for Speaker {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let n: u8 = s.parse().map_err(|_| format!("{s:?} is not a voice number"))?;
        Self::new(n).ok_or_else(|| format!("voices are numbered 0 to {}", Self::COUNT - 1))
    }
}

impl fmt::Display for Speaker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Mono audio from a [`Voice`], at the voice's own rate.
pub struct Speech {
    samples: Vec<f32>,
    rate: SampleRate,
}

impl Speech {
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn rate(&self) -> SampleRate {
        self.rate
    }
}

/// Which voice speaks, as chosen and saved.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VoiceChoice {
    Supertonic(Speaker),
    /// A Piper voice, and which of its speakers (most have one, numbered 0).
    Piper {
        voice: PiperId,
        speaker: u32,
    },
    /// A macOS voice, by its identifier, with its name and language as macOS
    /// gave them.
    Apple {
        id: String,
        name: String,
        lang: String,
    },
}

impl VoiceChoice {
    /// How natural it sounds, best first: the macOS Premium and Enhanced
    /// voices, Piper's by quality, Supertonic, then the basic macOS voices.
    /// Within each, the first speaker.
    pub fn preference(&self) -> (u8, u32) {
        match self {
            Self::Apple { id, .. } if id.contains(".premium.") => (0, 0),
            Self::Apple { id, .. } if id.contains(".enhanced.") => (1, 0),
            Self::Piper { voice, speaker } => {
                let quality = match voice.entry().info().quality {
                    Quality::High => 2,
                    Quality::Medium => 3,
                    Quality::Low => 4,
                    Quality::XLow => 5,
                };
                (quality, *speaker)
            }
            Self::Supertonic(speaker) => (6, u32::from(*speaker != Speaker::default())),
            Self::Apple { .. } => (7, 0),
        }
    }

    /// Whether it can speak `lang`.
    pub fn speaks(&self, lang: &Lang) -> bool {
        match self {
            Self::Supertonic(_) => LANGUAGES.contains(&primary(lang)),
            Self::Piper { voice, .. } => same_language(voice.entry().info().lang, lang),
            Self::Apple { lang: own, .. } => same_language(own, lang),
        }
    }

    /// What its licence allows.
    pub fn terms(&self) -> Terms {
        match self {
            Self::Supertonic(_) => Terms::WithRules,
            Self::Piper { voice, .. } => voice.entry().terms(),
            // macOS's licence allows its voices only for personal,
            // non-commercial use.
            Self::Apple { .. } => Terms::NonCommercial,
        }
    }

    /// For people: "Supertonic voice 8", "davefx (Spain, medium)".
    pub fn describe(&self) -> String {
        match self {
            Self::Supertonic(s) => format!("Supertonic voice {s}"),
            Self::Piper { voice, speaker } => {
                let v = voice.entry().info();
                let who = if v.speakers > 1 { format!(" speaker {speaker}") } else { String::new() };
                format!("{}{who} ({}, {})", v.name, v.region, v.quality.name())
            }
            Self::Apple { name, lang, .. } => format!("{name} ({lang}, macOS)"),
        }
    }
}

/// `supertonic:8`, `piper:es_ES-davefx-medium`, `piper:es_ES-sharvard-medium:1`
/// for a voice with several speakers, or on macOS `apple:` and a voice's
/// identifier or name, such as `apple:Carlos (Enhanced)`.
impl FromStr for VoiceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(n) = s.strip_prefix("supertonic:") {
            return n.parse().map(Self::Supertonic);
        }
        if let Some(wanted) = s.strip_prefix("apple:") {
            return apple_voice(wanted);
        }
        let Some(rest) = s.strip_prefix("piper:") else {
            return Err(format!("{s:?} is not a voice: use supertonic:N, piper:VOICE or apple:NAME (see `livecap voices`)"));
        };
        let (id, speaker) = match rest.rsplit_once(':') {
            Some((id, n)) => (id, n.parse::<u32>().map_err(|_| format!("{n:?} is not a speaker number"))?),
            None => (rest, 0),
        };
        let entry = PiperEntry::find(id).ok_or_else(|| format!("{id:?} is not a Piper voice livecap offers"))?;
        let speakers = entry.info().speakers;
        if speaker >= speakers {
            return Err(format!("{id} has {speakers} speaker(s), numbered from 0"));
        }
        Ok(Self::Piper { voice: entry.id(), speaker })
    }
}

/// An installed macOS voice, by identifier or by name.
#[cfg(target_os = "macos")]
fn apple_voice(wanted: &str) -> Result<VoiceChoice, String> {
    let voices = apple::installed();
    let found = voices.iter().find(|v| v.id == wanted).or_else(|| voices.iter().find(|v| v.name.eq_ignore_ascii_case(wanted)));
    let v = found.ok_or_else(|| format!("no macOS voice is called {wanted:?}; see `livecap voices`"))?;
    Ok(VoiceChoice::Apple { id: v.id.clone(), name: v.name.clone(), lang: v.lang.clone() })
}

#[cfg(not(target_os = "macos"))]
fn apple_voice(_: &str) -> Result<VoiceChoice, String> {
    Err("Apple voices are only on macOS".into())
}

/// The most natural of `voices` that speaks `lang` and is allowed: one
/// licensed only for non-commercial use only with the user's `permit`.
pub fn best_voice(voices: &[VoiceChoice], lang: &Lang, permit: Option<&NonCommercialUse>) -> Option<VoiceChoice> {
    voices.iter().filter(|v| v.speaks(lang) && allowed(v, permit)).min_by_key(|v| v.preference()).cloned()
}

/// The voice to speak `lang` with: `chosen` while it is among `voices`,
/// speaks `lang` and is allowed, otherwise the best one (see [`best_voice`]).
pub fn voice_to_use(
    chosen: Option<&VoiceChoice>,
    voices: &[VoiceChoice],
    lang: &Lang,
    permit: Option<&NonCommercialUse>,
) -> Option<VoiceChoice> {
    match chosen {
        Some(v) if voices.contains(v) && v.speaks(lang) && allowed(v, permit) => Some(v.clone()),
        _ => best_voice(voices, lang, permit),
    }
}

/// Whether `voice` may be used: one licensed only for non-commercial use
/// only with the user's `permit`.
pub fn allowed(voice: &VoiceChoice, permit: Option<&NonCommercialUse>) -> bool {
    permit.is_some() || voice.terms() != Terms::NonCommercial
}

/// Every voice that can speak now, from the `installed` models and the
/// `system` (macOS) voices: Supertonic's speakers if it is installed, each
/// installed Piper voice's speakers, and the system's voices.
pub fn voices<'a>(installed: impl IntoIterator<Item = &'a Model>, system: &[VoiceChoice]) -> Vec<VoiceChoice> {
    let mut voices = system.to_vec();
    for model in installed {
        match model {
            Model::Supertonic => voices.extend(Speaker::all().map(VoiceChoice::Supertonic)),
            Model::Piper(id) => voices.extend((0..id.entry().info().speakers).map(|speaker| VoiceChoice::Piper { voice: *id, speaker })),
            _ => {}
        }
    }
    voices
}

/// The macOS voices installed on this Mac; none elsewhere.
pub fn system_voices() -> Vec<VoiceChoice> {
    #[cfg(target_os = "macos")]
    return apple::installed().into_iter().map(|v| VoiceChoice::Apple { id: v.id, name: v.name, lang: v.lang }).collect();
    #[cfg(not(target_os = "macos"))]
    Vec::new()
}

/// Every voice that can speak now (see [`voices`]).
pub fn installed_voices(store: &ModelStore) -> Vec<VoiceChoice> {
    voices(&store.installed_models(), &system_voices())
}

impl fmt::Display for VoiceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Supertonic(s) => write!(f, "supertonic:{s}"),
            Self::Piper { voice, speaker: 0 } => write!(f, "piper:{}", voice.as_str()),
            Self::Piper { voice, speaker } => write!(f, "piper:{}:{speaker}", voice.as_str()),
            Self::Apple { id, .. } => write!(f, "apple:{id}"),
        }
    }
}

/// Piper's settings for a voice, from its .onnx.json.
#[derive(serde::Deserialize)]
struct PiperConfig {
    espeak: PiperEspeak,
    inference: Option<PiperInference>,
}

#[derive(serde::Deserialize)]
struct PiperEspeak {
    voice: String,
}

#[derive(serde::Deserialize)]
struct PiperInference {
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
}

/// A speaker of one language.
pub struct Voice {
    /// The synthesizer, for the voices sherpa-onnx runs.
    tts: Option<OfflineTts>,
    engine: Engine,
}

enum Engine {
    Supertonic {
        speaker: Speaker,
        lang: Lang,
    },
    Piper {
        phonemizer: Phonemizer,
        speaker: u32,
    },
    #[cfg(target_os = "macos")]
    Apple(apple::AppleSpeaker),
}

impl Voice {
    /// Loads `choice` to speak `lang`, which it must know. A non-commercial
    /// voice needs `permit`.
    pub fn open(
        store: &ModelStore,
        choice: VoiceChoice,
        lang: &Lang,
        permit: Option<NonCommercialUse>,
        threads: NonZeroU16,
    ) -> Result<Self> {
        if !choice.speaks(lang) {
            bail!("{} cannot speak {lang}", choice.describe());
        }
        match choice {
            VoiceChoice::Supertonic(speaker) => Self::supertonic(&store.supertonic()?, lang, speaker, threads),
            #[cfg(target_os = "macos")]
            VoiceChoice::Apple { id, name, .. } => {
                let permit = permit.ok_or_else(|| {
                    anyhow!(
                        "macOS allows its voices, such as {name}, only for personal, non-commercial use; if that is how you use \
                         livecap, allow non-commercial voices in Settings, or add --non-commercial"
                    )
                })?;
                Ok(Self { engine: Engine::Apple(apple::AppleSpeaker::open(&id, &permit)?), tts: None })
            }
            #[cfg(not(target_os = "macos"))]
            VoiceChoice::Apple { .. } => bail!("Apple voices are only on macOS"),
            VoiceChoice::Piper { voice, speaker } => match voice.entry() {
                PiperEntry::AnyUse(v) => Self::piper(store, v, &(), speaker, threads),
                PiperEntry::WithRules(v) => Self::piper(store, v, &(), speaker, threads),
                PiperEntry::NonCommercial(v) => {
                    let permit = permit.ok_or_else(|| {
                        anyhow!(
                            "the voice {} is licensed only for non-commercial use; if that is how you use livecap, allow non-commercial voices in Settings, or add --non-commercial",
                            v.info.id
                        )
                    })?;
                    Self::piper(store, v, &permit, speaker, threads)
                }
            },
        }
    }

    fn supertonic(model: &SupertonicModel, lang: &Lang, speaker: Speaker, threads: NonZeroU16) -> Result<Self> {
        let path = |p: std::path::PathBuf| Some(p.to_string_lossy().into_owned());
        let mut config = OfflineTtsConfig::default();
        let m = &mut config.model.supertonic;
        m.duration_predictor = path(model.duration_predictor());
        m.text_encoder = path(model.text_encoder());
        m.vector_estimator = path(model.vector_estimator());
        m.vocoder = path(model.vocoder());
        m.tts_json = path(model.tts_json());
        m.unicode_indexer = path(model.unicode_indexer());
        m.voice_style = path(model.voice_styles());
        let tts = create(config, threads).context("could not load the Supertonic voice")?;
        Ok(Self { tts: Some(tts), engine: Engine::Supertonic { speaker, lang: lang.clone() } })
    }

    /// A Piper voice under the terms `P`, which only opens with what those
    /// terms ask: nothing, or a [`NonCommercialUse`].
    fn piper<P: Permission>(
        store: &ModelStore,
        voice: &'static PiperVoice<P>,
        _permit: &P::Permit,
        speaker: u32,
        threads: NonZeroU16,
    ) -> Result<Self> {
        let model = store.piper(voice)?;
        if speaker >= voice.info.speakers {
            bail!("the voice {} has {} speaker(s), numbered from 0", voice.info.id, voice.info.speakers);
        }
        let json = std::fs::read_to_string(model.onnx_json())?;
        let settings: PiperConfig =
            serde_json::from_str(&json).with_context(|| format!("could not read {}", model.onnx_json().display()))?;
        let path = |p: std::path::PathBuf| Some(p.to_string_lossy().into_owned());
        let mut config = OfflineTtsConfig::default();
        let vits = &mut config.model.vits;
        vits.model = path(model.onnx());
        vits.tokens = path(model.tokens());
        let inference = settings.inference.unwrap_or(PiperInference { noise_scale: 0.667, length_scale: 1.0, noise_w: 0.8 });
        vits.noise_scale = inference.noise_scale;
        vits.noise_scale_w = inference.noise_w;
        vits.length_scale = inference.length_scale;
        let tts = create(config, threads).with_context(|| format!("could not load the voice {}", voice.info.id))?;
        // The voice folder holds the espeak-ng-data its pronunciation came from.
        let data = model.espeak_data();
        let folder = data.parent().context("the voice has no folder")?;
        let phonemizer = Phonemizer::new(folder, &settings.espeak.voice)?;
        Ok(Self { tts: Some(tts), engine: Engine::Piper { phonemizer, speaker } })
    }

    /// Says `text` at `speed` (1 is normal; see [`catch_up_speed`]).
    pub fn say(&self, text: &Text, speed: f32) -> Result<Speech> {
        let config = match &self.engine {
            // The macOS voices are not sped up to catch up, only skipped.
            #[cfg(target_os = "macos")]
            Engine::Apple(speaker) => {
                let (samples, rate) = speaker.say(text.as_str())?;
                // A float `as` an integer saturates, and a rate of 0 (or below, or NaN) is refused.
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "saturates; 0 is refused")]
                let rate = SampleRate::new(rate.round() as u32).context("the voice reported no sample rate")?;
                return Ok(Speech { samples, rate });
            }
            Engine::Supertonic { speaker, lang } => GenerationConfig {
                sid: i32::from(speaker.0),
                speed,
                num_steps: STEPS,
                extra: Some([("lang".to_owned(), serde_json::json!(primary(lang)))].into()),
                ..Default::default()
            },
            Engine::Piper { phonemizer, speaker } => {
                let ipa = phonemizer.ipa(text.as_str())?;
                GenerationConfig {
                    sid: i32::try_from(*speaker)?,
                    speed,
                    phoneme_codepoints: Some(vec![ipa.chars().map(|c| c as i32).collect()]),
                    ..Default::default()
                }
            }
        };
        let tts = self.tts.as_ref().context("the voice has no synthesizer")?;
        let audio = tts
            .generate_with_config(text.as_str(), &config, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| anyhow!("the voice could not say {:?}", text.as_str()))?;
        let rate = u32::try_from(audio.sample_rate()).ok().and_then(SampleRate::new).context("the voice reported no sample rate")?;
        Ok(Speech { samples: audio.samples().to_vec(), rate })
    }
}

/// Speech further behind than this is spoken faster, to catch up.
const SPEED_UP_AFTER: Duration = Duration::from_secs(3);
/// The fastest speech is spoken, when it is almost far enough behind to skip.
const FASTEST: f32 = 1.25;

/// How fast to speak a phrase that would be heard `late` after it was
/// translated: normal speed up to [`SPEED_UP_AFTER`], then faster in step with
/// how late it is, up to [`FASTEST`] at `skip_after`, past which it is skipped.
pub fn catch_up_speed(late: Duration, skip_after: Duration) -> f32 {
    let Some(over) = late.checked_sub(SPEED_UP_AFTER) else { return 1.0 };
    let range = skip_after.saturating_sub(SPEED_UP_AFTER).as_secs_f32();
    if range <= 0.0 {
        return 1.0;
    }
    1.0 + (FASTEST - 1.0) * (over.as_secs_f32() / range).min(1.0)
}

/// CPU threads for the voice, unless told otherwise.
pub const VOICE_THREADS: NonZeroU16 = NonZeroU16::new(4).unwrap();

/// Creates the synthesizer, on the CPU, one phrase at a time.
fn create(mut config: OfflineTtsConfig, threads: NonZeroU16) -> Option<OfflineTts> {
    config.model.num_threads = i32::from(threads.get());
    config.model.provider = Some("cpu".into());
    // A translation is spoken as soon as it arrives, so it is one unit.
    config.max_num_sentences = 1;
    OfflineTts::create(&config)
}

/// Whether any voice livecap offers, installed or not, speaks `lang`.
pub fn some_voice_speaks(lang: &Lang) -> bool {
    LANGUAGES.contains(&primary(lang)) || PiperEntry::all().iter().any(|v| same_language(v.info().lang, lang))
}

/// Whether a voice for `voice_lang` (such as es-ES) speaks `lang` (such as es or es-MX).
fn same_language(voice_lang: &str, lang: &Lang) -> bool {
    voice_lang.split('-').next() == Some(primary(lang))
}

/// What the speaking thread is told.
enum Say {
    /// A phrase, with when it was translated.
    Text(Text, Instant),
    /// Drop everything not yet heard.
    Clear,
}

/// Listens, translates each finished phrase into one language, and speaks it
/// into an output device. Reports like a [`LiveSession`], with a note when
/// speech is skipped or fails.
pub struct SpeakSession {
    live: LiveSession,
    say: Sender<Say>,
    muted: Arc<AtomicBool>,
    /// Stopped with Ctrl-C: only the phrase being heard is finished.
    interrupted: Arc<AtomicBool>,
    speaking: thread::JoinHandle<()>,
    /// The output device asked for.
    pub output: String,
}

/// The voice a session speaks with, as chosen.
pub struct VoiceSettings {
    pub choice: VoiceChoice,
    /// The user's word that they use livecap only non-commercially, which a
    /// non-commercial voice needs.
    pub permit: Option<NonCommercialUse>,
    /// CPU threads for the voice.
    pub threads: NonZeroU16,
}

impl SpeakSession {
    /// Starts listening, and on its own thread loads the voice and opens
    /// `output`, so it never blocks the caller. If either fails, the session
    /// reports `Update::Failed` and stops. Only finished phrases are
    /// translated and spoken. `translate` must have exactly one target.
    pub fn start(
        store: ModelStore,
        source: Source,
        mut translate: TranslateSettings,
        tuning: Tuning,
        voice: VoiceSettings,
        output: &str,
        out: impl Fn(Update) + Send + Sync + 'static,
    ) -> Result<Self> {
        let VoiceSettings { choice: voice, permit, threads } = voice;
        let [to] = translate.languages.to() else { bail!("speaking needs exactly one language to speak") };
        let to = to.clone();
        translate.partials = Partials::Off;
        let out = Arc::new(out);

        let (say, said) = unbounded::<Say>();
        let muted = Arc::new(AtomicBool::new(false));
        let (speak, quiet, heard) = (say.clone(), muted.clone(), out.clone());
        let live = LiveSession::start(store.clone(), source, translate, tuning, move |update| {
            if let Update::Event(Event::Translated(Translation::Final(t))) = &update
                && let Ok(text) = &t.outcome
                && !quiet.load(Ordering::Relaxed)
            {
                let _ = speak.send(Say::Text(text.clone(), Instant::now()));
            }
            heard(update);
        })?;

        // The voice and the output stream live on the thread that speaks,
        // which loads and opens them; phrases wait in `said` meanwhile.
        let wanted = output.to_owned();
        let stop_listening = live.stopper();
        let notes = out;
        let interrupted = Arc::new(AtomicBool::new(false));
        let stopping = interrupted.clone();
        let hushed = muted.clone();
        let speaking = thread::Builder::new().name("speak".into()).spawn(move || {
            let opened = Voice::open(&store, voice, &to, permit, threads).and_then(|voice| Ok((voice, Output::open(Some(&wanted))?)));
            let (voice, output) = match opened {
                Ok(opened) => opened,
                Err(e) => {
                    // Reported before listening stops, so it is what the user sees.
                    notes(Update::Failed(format!("{e:#}")));
                    return stop_listening();
                }
            };
            for message in said {
                let (text, translated) = match message {
                    Say::Text(text, translated) => (text, translated),
                    Say::Clear => {
                        output.clear();
                        continue;
                    }
                };
                if stopping.load(Ordering::Relaxed) {
                    break;
                }
                // Muted after this phrase was sent: it is dropped, not voiced.
                if hushed.load(Ordering::Relaxed) {
                    continue;
                }
                // Counts both what is still to be heard and how long this
                // phrase waited for the voice, which may be slower than the
                // speaker. Somewhat late is spoken faster; too late is skipped.
                let late = translated.elapsed() + output.backlog();
                if late > MAX_BEHIND {
                    notes(Update::Note(format!("Skipped a phrase that would have been heard {} s late.", late.as_secs())));
                    continue;
                }
                let speed = catch_up_speed(late, MAX_BEHIND);
                if let Err(e) = voice.say(&text, speed).and_then(|speech| output.play(&speech)) {
                    notes(Update::Note(format!("Could not speak {:?}: {e:#}", text.as_str())));
                }
            }
            if stopping.load(Ordering::Relaxed) {
                output.skip_waiting();
            }
            // Let the last phrase finish.
            let until = Instant::now() + MAX_BEHIND;
            while !output.backlog().is_zero() && Instant::now() < until {
                thread::sleep(Duration::from_millis(50));
            }
        })?;
        Ok(Self { live, say, muted, interrupted, speaking, output: output.to_owned() })
    }

    /// While muted, nothing more is spoken, and what is waiting is dropped.
    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
        if muted {
            let _ = self.say.send(Say::Clear);
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn recent(&self) -> Arc<Recent> {
        self.live.recent()
    }

    /// Stops listening, finishes the phrase being heard and drops the rest.
    pub fn interrupt(&self) {
        self.interrupted.store(true, Ordering::Relaxed);
        self.live.stop();
    }

    /// [`Self::interrupt`], for Ctrl-C. (At the end of a file,
    /// [`Self::finish`] speaks everything.)
    pub fn interrupter(&self) -> impl Fn() + Send + 'static {
        let (interrupted, stop) = (self.interrupted.clone(), self.live.stopper());
        move || {
            interrupted.store(true, Ordering::Relaxed);
            stop();
        }
    }

    /// Stops, and waits until the last phrase has been heard (at most
    /// [`MAX_BEHIND`] after the session reports it stopped).
    pub fn finish(self) {
        let Self { live, say, speaking, .. } = self;
        drop(live);
        drop(say);
        let _ = speaking.join();
    }
}

/// Says a short sentence in `lang` on the default output device, so the
/// user can hear a voice before choosing it. Blocks until it has been heard.
pub fn preview(store: &ModelStore, lang: &Lang, choice: VoiceChoice, permit: Option<NonCommercialUse>) -> Result<()> {
    let voice = Voice::open(store, choice, lang, permit, VOICE_THREADS)?;
    let sample = match primary(lang) {
        "es" => "Hola a todos, así sonará mi voz en la reunión.",
        "fr" => "Bonjour à tous, voici à quoi ressemblera ma voix pendant la réunion.",
        "de" => "Hallo zusammen, so wird meine Stimme im Meeting klingen.",
        "it" => "Ciao a tutti, così suonerà la mia voce nella riunione.",
        "pt" => "Olá a todos, assim vai soar a minha voz na reunião.",
        _ => "Hello everyone, this is how my voice will sound in the meeting.",
    };
    let speech = voice.say(&Text::new(sample).expect("the samples are not empty"), 1.0)?;
    let output = Output::open(None)?;
    output.play(&speech)?;
    // At most the speech's length and a margin, in case the device stops
    // taking samples (unplugged, or a stream error).
    let length = Duration::from_secs_f64(speech.samples().len() as f64 / f64::from(speech.rate().hz()));
    let until = Instant::now() + length + Duration::from_secs(2);
    while !output.backlog().is_zero() && Instant::now() < until {
        thread::sleep(Duration::from_millis(50));
    }
    // The device's own buffer still holds the end.
    thread::sleep(Duration::from_millis(200));
    Ok(())
}

/// Whether a device name looks like a virtual microphone a meeting app can hear.
pub fn is_virtual_mic(name: &str) -> bool {
    let name = name.to_lowercase();
    // Voicemeeter's inputs reach meeting apps as its "Voicemeeter Out" microphones.
    ["blackhole", "cable", "virtual", "loopback", "voicemeeter"].iter().any(|v| name.contains(v))
}

fn primary(lang: &Lang) -> &str {
    lang.as_str().split('-').next().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaks_by_primary_language() {
        let supertonic = VoiceChoice::Supertonic(Speaker::default());
        for (code, speaks) in [("es", true), ("es-MX", true), ("pt-BR", true), ("ga", false), ("zh", false)] {
            assert_eq!(supertonic.speaks(&code.parse().unwrap()), speaks, "{code}");
        }
        let davefx: VoiceChoice = "piper:es_ES-davefx-medium".parse().unwrap();
        assert!(davefx.speaks(&"es-MX".parse().unwrap()));
        assert!(!davefx.speaks(&"en".parse().unwrap()));
    }

    #[test]
    fn the_best_voice_is_the_most_natural_one_allowed() {
        let apple = |id: &str, lang: &str| VoiceChoice::Apple { id: id.into(), name: id.into(), lang: lang.into() };
        let piper = |id: &str| VoiceChoice::Piper { voice: PiperEntry::find(id).unwrap().id(), speaker: 0 };
        let voices = [
            apple("com.apple.voice.compact.es-MX.Paulina", "es-MX"),
            VoiceChoice::Supertonic(Speaker::default()),
            piper("es_ES-davefx-medium"),
            piper("es_ES-miro-high"),
            apple("com.apple.voice.enhanced.es-CO.Carlos", "es-CO"),
        ];
        let es: Lang = "es".parse().unwrap();
        let fr: Lang = "fr".parse().unwrap();
        let permit = NonCommercialUse::agreed_by_user();
        // Without the permit, the best any-use voice; with it, Enhanced Carlos.
        assert_eq!(best_voice(&voices, &es, None), Some(piper("es_ES-davefx-medium")));
        assert_eq!(best_voice(&voices, &es, Some(&permit)), Some(apple("com.apple.voice.enhanced.es-CO.Carlos", "es-CO")));
        // Only Supertonic speaks French here.
        assert_eq!(best_voice(&voices, &fr, None), Some(VoiceChoice::Supertonic(Speaker::default())));
        // None of them speaks Swahili.
        assert_eq!(best_voice(&voices, &"sw".parse().unwrap(), Some(&permit)), None);

        // A chosen voice is kept only while it is installed, speaks the
        // language and is allowed; otherwise the best one speaks.
        let carlos = apple("com.apple.voice.enhanced.es-CO.Carlos", "es-CO");
        assert_eq!(voice_to_use(Some(&carlos), &voices, &es, Some(&permit)), Some(carlos.clone()));
        assert_eq!(voice_to_use(Some(&carlos), &voices, &es, None), Some(piper("es_ES-davefx-medium")));
        let miro = piper("es_ES-miro-high");
        assert_eq!(voice_to_use(Some(&miro), &voices, &fr, None), Some(VoiceChoice::Supertonic(Speaker::default())));
        let gone = piper("es_ES-sharvard-medium");
        assert_eq!(voice_to_use(Some(&gone), &voices, &es, None), Some(piper("es_ES-davefx-medium")));
    }

    #[test]
    fn voice_choices_round_trip() {
        for s in ["supertonic:8", "piper:es_ES-davefx-medium", "piper:es_ES-sharvard-medium:1"] {
            assert_eq!(s.parse::<VoiceChoice>().unwrap().to_string(), s);
        }
        for bad in ["8", "supertonic:10", "piper:nobody", "piper:es_ES-davefx-medium:1", "piper:es_ES-sharvard-medium:2"] {
            assert!(bad.parse::<VoiceChoice>().is_err(), "{bad}");
        }
    }

    #[test]
    fn speech_far_behind_is_spoken_faster() {
        let skip = Duration::from_secs(10);
        let speed = |secs: f32| catch_up_speed(Duration::from_secs_f32(secs), skip);
        assert_eq!(speed(0.0), 1.0);
        assert_eq!(speed(3.0), 1.0);
        assert!((speed(6.5) - 1.125).abs() < 1e-4);
        assert_eq!(speed(10.0), FASTEST);
        assert_eq!(speed(30.0), FASTEST);
    }

    #[test]
    fn speakers_are_numbered_from_0_to_9() {
        assert_eq!("8".parse::<Speaker>(), Ok(Speaker(8)));
        assert!("10".parse::<Speaker>().is_err());
        assert!("-1".parse::<Speaker>().is_err());
    }
}
