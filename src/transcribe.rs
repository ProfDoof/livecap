//! Speech to text: Silero VAD finds speech, and Parakeet or Whisper turns it
//! into text.
//!
//! Neither is a streaming model, so live captions come from two loops:
//! while someone is speaking, the audio so far is decoded again every so often
//! to give a [`Partial`]; when the VAD sees the speech end, that segment is
//! decoded once more to give a [`Final`].

use std::num::{NonZeroU16, NonZeroU64};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use sherpa_onnx::{
    OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, OfflineWhisperModelConfig, SileroVadModelConfig,
    VadModelConfig, VoiceActivityDetector,
};

use crate::audio::{MODEL_RATE, ModelAudio, StreamPos};
use crate::caption::{Caption, Final, Partial, Span, Text, Utterance};
use crate::models::{Model, RecognizerFiles, SpeechModels, WhisperSize};
use crate::translate::Lang;

/// Audio kept from before the VAD fires, so a partial does not miss the first syllable.
const PREROLL: Duration = Duration::from_millis(300);
/// Shortest stretch of speech worth a partial decode.
const MIN_PARTIAL: Duration = Duration::from_millis(400);
/// Earlier speech decoded ahead of each phrase, for its language. Parakeet
/// cannot be told the language, and with less than about 1.5 s of audio it
/// often guesses English or hears nothing, worse in noise. Tested on
/// unscripted Spanish cut to 1.2 s with steady noise at 5 dB: English 17 of
/// 160 without context and 1 with it; nothing heard 23 and 2.
const CONTEXT: Duration = Duration::from_secs(2);
/// Silence between the context and the phrase. Words are split where the
/// context ends: Parakeet often stamps a phrase's first word well inside the
/// silence, and the context always ends with the end of a phrase.
const CONTEXT_GAP: Duration = Duration::from_millis(400);

/// A little under the 30 s Whisper decodes at once; sherpa-onnx drops the rest. The
/// VAD does not cut a phrase at `max_speech` (it only makes the phrase
/// easier to end), so longer audio is decoded in equal pieces under this.
const WHISPER_WINDOW: Duration = Duration::from_secs(29);
/// Whisper's tokens per second of audio, at most. sherpa-onnx's 6 cut off
/// short or quick speech (0.4 s got 2 tokens), and Chinese, Japanese and
/// Thai can take 1-3 tokens a character. Its own cap of 224 a decode still
/// stops Whisper repeating itself on noise.
const WHISPER_TOKENS_PER_SECOND: &str = "50";

/// The languages Parakeet TDT 0.6B v3 hears.
const HEARD: [&str; 25] = [
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es",
    "sv", "ru", "uk",
];

/// The languages Whisper hears, by its codes: ISO 639-1 where there is one,
/// with `jw` for Javanese (`jv`) and `haw` and `yue` from ISO 639-3. Only
/// large-v3 and turbo know Cantonese (`yue`, last); the others know the
/// first 99. sherpa-onnx ends the whole process on a language the model
/// does not know, so this must never offer one: see [`whisper_codes`].
const WHISPER_HEARS: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk",
    "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn",
    "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn",
    "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my",
    "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
];

/// Which model turns speech into text. Saved by its name, as on the command
/// line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(into = "String", try_from = "String")]
pub enum Recognizer {
    /// Parakeet TDT 0.6B v3: 25 European languages, the fastest. It cannot
    /// be told the language.
    #[default]
    Parakeet,
    /// A Whisper model: about 100 languages, told which one it hears.
    Whisper(WhisperSize),
}

impl Recognizer {
    /// Every recognizer: Parakeet, then the Whisper models.
    pub fn all() -> impl Iterator<Item = Self> {
        std::iter::once(Self::Parakeet).chain(WhisperSize::ALL.into_iter().map(Self::Whisper))
    }

    /// The model to download for it.
    pub fn model(self) -> Model {
        match self {
            Self::Parakeet => Model::Speech,
            Self::Whisper(size) => Model::Whisper(size),
        }
    }

    /// Its name for people: "Parakeet", "Whisper turbo".
    pub fn title(self) -> String {
        match self {
            Self::Parakeet => "Parakeet".into(),
            Self::Whisper(size) => format!("Whisper {}", size.name()),
        }
    }

    /// The languages it hears, by name.
    pub fn languages(self) -> Vec<Lang> {
        let mut langs: Vec<Lang> = match self {
            Self::Parakeet => HEARD.iter().map(|code| code.parse().expect("a language code")).collect(),
            Self::Whisper(size) => whisper_codes(size).iter().filter_map(|code| whisper_lang(code).parse().ok()).collect(),
        };
        langs.sort_by_key(Lang::label);
        langs
    }

    /// Whether it hears `spoken`, checked before loading anything. The error
    /// suggests one of the `installed` recognizers that does, or else one to
    /// download.
    pub fn check(self, spoken: &Lang, installed: &[Self]) -> Result<()> {
        if !self.hears(spoken) {
            let other = match Self::suggestion(spoken, installed) {
                Some(Suggestion::Installed(r)) => format!(", or {} (--recognizer {r})", r.title()),
                Some(Suggestion::Download(r)) => {
                    format!(", or {} (`livecap models add {}`, then --recognizer {r})", r.title(), r.model())
                }
                None => String::new(),
            };
            anyhow::bail!("{} does not hear {}: choose another spoken language{other}", self.title(), spoken.label());
        }
        Ok(())
    }

    /// A recognizer that hears `spoken`: one of the `installed`, if any does,
    /// otherwise the first that would.
    pub fn suggestion(spoken: &Lang, installed: &[Self]) -> Option<Suggestion> {
        match installed.iter().copied().find(|r| r.hears(spoken)) {
            Some(r) => Some(Suggestion::Installed(r)),
            None => Self::all().find(|r| r.hears(spoken)).map(Suggestion::Download),
        }
    }

    /// Whether it hears `lang`.
    pub fn hears(self, lang: &Lang) -> bool {
        match self {
            Self::Parakeet => HEARD.contains(&base_code(lang)),
            Self::Whisper(size) => whisper_language(size, lang).is_some(),
        }
    }
}

/// A recognizer to use instead, for a language another does not hear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Suggestion {
    /// Downloaded already.
    Installed(Recognizer),
    /// Not downloaded.
    Download(Recognizer),
}

/// `parakeet`, or a Whisper model's name: `whisper-turbo`.
impl std::fmt::Display for Recognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parakeet => f.write_str("parakeet"),
            Self::Whisper(size) => write!(f, "whisper-{}", size.name()),
        }
    }
}

impl From<Recognizer> for String {
    fn from(r: Recognizer) -> Self {
        r.to_string()
    }
}

impl TryFrom<String> for Recognizer {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl std::str::FromStr for Recognizer {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s == "parakeet" {
            return Ok(Self::Parakeet);
        }
        s.strip_prefix("whisper-").and_then(WhisperSize::from_name).map(Self::Whisper).ok_or_else(|| {
            let sizes = WhisperSize::ALL.map(|s| format!("whisper-{}", s.name())).join(", ");
            format!("{s:?} is not a recognizer: use parakeet, {sizes}")
        })
    }
}

/// A language's code without its subtags: `es` for `es-MX`.
fn base_code(lang: &Lang) -> &str {
    lang.as_str().split('-').next().unwrap_or_default()
}

/// The languages a Whisper model knows, by its codes.
fn whisper_codes(size: WhisperSize) -> &'static [&'static str] {
    match size {
        WhisperSize::Turbo | WhisperSize::LargeV3 => &WHISPER_HEARS,
        WhisperSize::Tiny | WhisperSize::Base | WhisperSize::Small | WhisperSize::Medium => &WHISPER_HEARS[..99],
    }
}

/// The Whisper model's code for `lang`, if it hears it: `jw` for Javanese,
/// `no` for Bokmål.
fn whisper_language(size: WhisperSize, lang: &Lang) -> Option<&'static str> {
    let code = match base_code(lang) {
        "jv" => "jw",
        "nb" => "no",
        other => other,
    };
    whisper_codes(size).iter().copied().find(|&c| c == code)
}

/// How far a cut between Whisper pieces may move to find a pause.
const CUT_SLACK: Duration = Duration::from_secs(1);
/// The stretch whose loudness is measured when looking for a pause.
const CUT_FRAME: Duration = Duration::from_millis(100);

/// `samples` in as few pieces as fit Whisper's window, about equal so that
/// no piece is a sliver it would make words up for. Each cut moves to the
/// quietest moment within [`CUT_SLACK`] of where equal pieces would cut, so
/// it falls between words where it can.
fn whisper_pieces(samples: &[f32]) -> Vec<&[f32]> {
    let (window, slack, frame) = (samples_in(WHISPER_WINDOW), samples_in(CUT_SLACK), samples_in(CUT_FRAME));
    // Room for every cut to move by the slack and still fit the window.
    let pieces = samples.len().div_ceil(window - 2 * slack).max(1);
    let mut out = Vec::with_capacity(pieces);
    let mut start = 0;
    for k in 1..pieces {
        let even = samples.len() * k / pieces;
        let (from, to) = (even.saturating_sub(slack).max(start + 1), (even + slack).min(samples.len() - 1));
        let loudness = |at: usize| -> f32 {
            let around = &samples[at.saturating_sub(frame / 2)..(at + frame / 2).min(samples.len())];
            around.iter().map(|s| s * s).sum::<f32>() / around.len().max(1) as f32
        };
        let cut = (from..=to).step_by((frame / 4).max(1)).min_by(|&a, &b| loudness(a).total_cmp(&loudness(b))).unwrap_or(even);
        out.push(&samples[start..cut]);
        start = cut;
    }
    out.push(&samples[start..]);
    out
}

/// The language code for one of Whisper's.
fn whisper_lang(code: &str) -> &str {
    if code == "jw" { "jv" } else { code }
}

/// Where ONNX Runtime runs speech recognition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Provider {
    Cpu,
    /// Core ML: the GPU and Neural Engine.
    #[cfg(target_os = "macos")]
    Coreml,
    /// DirectML: any DirectX 12 GPU.
    #[cfg(windows)]
    Directml,
    /// CUDA: NVIDIA GPUs, with a CUDA build of ONNX Runtime.
    #[cfg(not(target_os = "macos"))]
    Cuda,
}

impl Provider {
    /// The name sherpa-onnx knows it by.
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(target_os = "macos")]
            Self::Coreml => "coreml",
            #[cfg(windows)]
            Self::Directml => "directml",
            #[cfg(not(target_os = "macos"))]
            Self::Cuda => "cuda",
        }
    }
}

/// A duration longer than zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Positive(Duration);

impl Positive {
    pub const fn from_millis(ms: NonZeroU64) -> Self {
        Self(Duration::from_millis(ms.get()))
    }

    /// `None` unless `secs` is a number above zero that a `Duration` can hold.
    pub fn from_secs_f32(secs: f32) -> Option<Self> {
        Duration::try_from_secs_f32(secs).ok().filter(|d| !d.is_zero()).map(Self)
    }

    pub fn get(self) -> Duration {
        self.0
    }
}

/// The shortest phrase limit allowed: Silero VAD needs a phrase to be longer
/// than its 0.25 s least speech.
pub const MIN_PHRASE_LIMIT: Duration = Duration::from_secs(1);

/// The longest a phrase may run before the VAD splits it: at least
/// [`MIN_PHRASE_LIMIT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhraseLimit(Duration);

impl PhraseLimit {
    pub fn new(limit: Positive) -> Option<Self> {
        (limit.get() >= MIN_PHRASE_LIMIT).then_some(Self(limit.get()))
    }

    pub fn get(self) -> Duration {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct Tuning {
    pub recognizer: Recognizer,
    pub provider: Provider,
    pub threads: NonZeroU16,
    /// Silence that ends a phrase. Lower means faster finals but more mid-sentence splits.
    pub min_silence: Positive,
    /// Longest phrase before the VAD forces a split.
    pub max_speech: PhraseLimit,
    /// Least time between partial decodes. Slow decodes stretch this further.
    pub partial_every: Positive,
}

impl Tuning {
    /// The command-line flags that tune recognition the same way.
    pub fn file_flags(&self) -> String {
        use clap::ValueEnum;
        let provider = self.provider.to_possible_value().map(|v| v.get_name().to_owned()).unwrap_or_default();
        format!(
            "--recognizer {} --provider {provider} --threads {} --silence-ms {} --max-phrase-secs {} --partial-ms {}",
            self.recognizer,
            self.threads,
            self.min_silence.get().as_millis(),
            self.max_speech.get().as_secs_f32(),
            self.partial_every.get().as_millis(),
        )
    }
}

impl Default for Tuning {
    fn default() -> Self {
        let ms = |ms| Positive::from_millis(NonZeroU64::new(ms).expect("defaults are not 0"));
        Self {
            recognizer: Recognizer::Parakeet,
            provider: Provider::Cpu,
            threads: NonZeroU16::new(4).expect("4 is not 0"),
            min_silence: ms(300),
            max_speech: PhraseLimit::new(ms(8_000)).expect("8 s is a phrase limit"),
            partial_every: ms(250),
        }
    }
}

/// A stretch of speech the voice detection found.
struct Segment {
    start: StreamPos,
    samples: Vec<f32>,
}

/// Finds where speech starts and ends: Silero VAD, or a fake in tests.
trait SpeechFinder: Send {
    fn accept(&mut self, samples: &[f32]);
    /// Whether someone is speaking now.
    fn detected(&mut self) -> bool;
    /// Takes the oldest finished stretch of speech.
    fn take_segment(&mut self) -> Option<Segment>;
    /// Ends the stream: speech in progress becomes a segment.
    fn flush(&mut self);
}

struct Silero(VoiceActivityDetector);

impl SpeechFinder for Silero {
    fn accept(&mut self, samples: &[f32]) {
        self.0.accept_waveform(samples);
    }

    fn detected(&mut self) -> bool {
        self.0.detected()
    }

    fn take_segment(&mut self) -> Option<Segment> {
        let segment = self.0.front()?;
        let taken = Segment { start: StreamPos::from_samples(segment.start().max(0) as u64), samples: segment.samples().to_vec() };
        self.0.pop();
        Some(taken)
    }

    fn flush(&mut self) {
        self.0.flush();
    }
}

/// What a recognizer heard in some audio: its text, and for Parakeet each
/// token with when it starts, in seconds.
struct Heard {
    text: String,
    tokens: Vec<String>,
    timestamps: Option<Vec<f32>>,
}

/// Turns audio into text, one decode at a time: Parakeet or Whisper through
/// sherpa-onnx, or a fake in tests.
trait Decoder: Send {
    fn decode(&self, samples: &[f32]) -> Option<Heard>;
}

struct Sherpa {
    recognizer: OfflineRecognizer,
    /// Whisper needs its token limit raised on every stream.
    whisper: bool,
}

impl Decoder for Sherpa {
    fn decode(&self, samples: &[f32]) -> Option<Heard> {
        let stream = self.recognizer.create_stream();
        if self.whisper {
            stream.set_option("max_tokens_per_second", WHISPER_TOKENS_PER_SECOND);
        }
        stream.accept_waveform(MODEL_RATE as i32, samples);
        self.recognizer.decode(&stream);
        stream.get_result().map(|r| Heard { text: r.text, tokens: r.tokens, timestamps: r.timestamps })
    }
}

pub struct Transcriber {
    vad: Box<dyn SpeechFinder>,
    recognizer: Box<dyn Decoder>,
    /// Audio from the start of the current utterance (or the pre-roll) up to `fed`.
    pending: Vec<f32>,
    pending_start: StreamPos,
    /// Total model-rate samples received.
    fed: StreamPos,
    next_partial_at: StreamPos,
    last_partial: Option<Text>,
    partial_every: Duration,
    /// The speech now in progress, or the next to start.
    utterance: Utterance,
    /// The end of the most recent finals' speech, at most [`CONTEXT`] long.
    /// Always empty for Whisper, which is told the language instead.
    context: Vec<f32>,
    /// Which recognizer it is: Parakeet decodes earlier speech ahead of
    /// each phrase, and Whisper needs its token limit raised.
    kind: Recognizer,
}

impl Transcriber {
    /// Loads the models, to hear `spoken`. Taking [`SpeechModels`] means
    /// every file is known to exist.
    pub fn new(models: &SpeechModels, tuning: &Tuning, spoken: &Lang) -> Result<Self> {
        let vad_config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(path(models.vad())),
                threshold: 0.5,
                min_silence_duration: tuning.min_silence.get().as_secs_f32(),
                min_speech_duration: 0.25,
                window_size: 512,
                max_speech_duration: tuning.max_speech.get().as_secs_f32(),
            },
            sample_rate: MODEL_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        };
        let buffer_secs = tuning.max_speech.get().as_secs_f32() * 4.0;
        let vad = VoiceActivityDetector::create(&vad_config, buffer_secs).context("could not load Silero VAD")?;

        let mut config = OfflineRecognizerConfig::default();
        let (name, recognizer) = match models.recognizer() {
            RecognizerFiles::Parakeet(p) => {
                config.model_config.transducer = OfflineTransducerModelConfig {
                    encoder: Some(path(p.encoder())),
                    decoder: Some(path(p.decoder())),
                    joiner: Some(path(p.joiner())),
                };
                config.model_config.tokens = Some(path(p.tokens()));
                config.model_config.model_type = Some("nemo_transducer".into());
                ("Parakeet".to_owned(), Recognizer::Parakeet)
            }
            RecognizerFiles::Whisper(size, w) => {
                Recognizer::Whisper(*size).check(spoken, &[])?;
                let language = whisper_language(*size, spoken).expect("checked that Whisper hears it");
                config.model_config.whisper = OfflineWhisperModelConfig {
                    encoder: Some(path(w.encoder())),
                    decoder: Some(path(w.decoder())),
                    language: Some(language.to_owned()),
                    task: Some("transcribe".into()),
                    // sherpa-onnx's own default.
                    tail_paddings: -1,
                    ..Default::default()
                };
                config.model_config.tokens = Some(path(w.tokens()));
                (format!("Whisper {}", size.name()), Recognizer::Whisper(*size))
            }
        };
        config.model_config.num_threads = i32::from(tuning.threads.get());
        config.model_config.provider = Some(tuning.provider.name().into());
        config.decoding_method = Some("greedy_search".into());
        let loaded = OfflineRecognizer::create(&config)
            .with_context(|| format!("could not load {name} with the {} provider", tuning.provider.name()))?;
        let decoder = Sherpa { recognizer: loaded, whisper: matches!(recognizer, Recognizer::Whisper(_)) };
        Ok(Self::with(Box::new(Silero(vad)), Box::new(decoder), recognizer, tuning.partial_every.get()))
    }

    /// A transcriber over loaded voice detection and recognition.
    fn with(vad: Box<dyn SpeechFinder>, recognizer: Box<dyn Decoder>, kind: Recognizer, partial_every: Duration) -> Self {
        Self {
            vad,
            recognizer,
            kind,
            pending: Vec::new(),
            pending_start: StreamPos::default(),
            fed: StreamPos::default(),
            next_partial_at: StreamPos::default(),
            last_partial: None,
            partial_every,
            utterance: Utterance::first(),
            context: Vec::new(),
        }
    }

    pub fn push(&mut self, audio: &ModelAudio, emit: &mut impl FnMut(Caption)) {
        if audio.is_empty() {
            return;
        }
        self.push_samples(audio.samples(), emit);
    }

    /// [`Self::push`], for samples known to be at the model's rate.
    fn push_samples(&mut self, samples: &[f32], emit: &mut impl FnMut(Caption)) {
        self.vad.accept(samples);
        self.pending.extend_from_slice(samples);
        self.fed = self.fed.advanced_by(samples.len());

        self.emit_finals(emit);

        if !self.vad.detected() {
            self.keep_last(PREROLL);
            // Speech too short for a final still had partials: it is over.
            if self.last_partial.take().is_some() {
                emit(Caption::Ended(self.utterance));
                self.utterance = self.utterance.next();
            }
            return;
        }
        if self.fed >= self.next_partial_at && self.pending.len() >= samples_in(MIN_PARTIAL) {
            self.emit_partial(emit);
        }
    }

    /// Ends the stream: any speech still in progress becomes a final caption.
    pub fn finish(mut self, emit: &mut impl FnMut(Caption)) {
        self.vad.flush();
        self.emit_finals(emit);
    }

    fn emit_finals(&mut self, emit: &mut impl FnMut(Caption)) {
        while let Some(segment) = self.vad.take_segment() {
            let start = segment.start;
            let end = start.advanced_by(segment.samples.len());
            let began = Instant::now();
            let text = self.decode(&segment.samples);
            self.remember(&segment.samples);
            let waited = self.fed.as_duration().saturating_sub(end.as_duration());
            let utterance = self.utterance;
            match (text, Span::new(start, end)) {
                (Some(text), Some(span)) => emit(Caption::Final(Final { utterance, text, span, latency: waited + began.elapsed() })),
                _ if self.last_partial.is_some() => emit(Caption::Ended(utterance)),
                _ => {}
            }
            self.drop_before(end);
            self.last_partial = None;
            self.utterance = self.utterance.next();
        }
    }

    fn emit_partial(&mut self, emit: &mut impl FnMut(Caption)) {
        let began = Instant::now();
        let text = self.decode(&self.pending);
        let took = began.elapsed();
        // Never decode more than about half the time, so finals are not held up.
        let wait = self.partial_every.max(took * 2);
        self.next_partial_at = self.fed.advanced_by(samples_in(wait));

        if let Some(text) = text
            && self.last_partial.as_ref() != Some(&text)
        {
            self.last_partial = Some(text.clone());
            emit(Caption::Partial(Partial { utterance: self.utterance, text }));
        }
    }

    /// Recognizes `samples`: with Whisper, a window at a time; with
    /// Parakeet, after the earlier speech in `context`, keeping only the
    /// words that start within `samples`.
    fn decode(&self, samples: &[f32]) -> Option<Text> {
        if let Recognizer::Whisper(_) = self.kind {
            let texts: Vec<String> = whisper_pieces(samples)
                .into_iter()
                .filter_map(|piece| self.recognizer.decode(piece).map(|r| r.text.trim().to_owned()))
                .filter(|text| !text.is_empty())
                .collect();
            return Text::new(&texts.join(" "));
        }
        if self.context.is_empty() {
            return self.recognizer.decode(samples).and_then(|r| Text::new(&r.text));
        }
        let gap = samples_in(CONTEXT_GAP);
        let mut input = Vec::with_capacity(self.context.len() + gap + samples.len());
        input.extend_from_slice(&self.context);
        input.resize(input.len() + gap, 0.0);
        input.extend_from_slice(samples);
        let result = self.recognizer.decode(&input)?;
        let starts = result.timestamps.as_ref()?;
        let from = self.context.len() as f32 / MODEL_RATE as f32;
        // A word that began in the context continues with pieces that do
        // not start with a space; those are dropped too.
        let words: String = result
            .tokens
            .iter()
            .zip(starts)
            .skip_while(|(tok, t)| **t < from || !tok.starts_with(' '))
            .map(|(tok, _)| tok.as_str())
            .collect();
        Text::new(&words)
    }

    /// Keeps the end of a final's speech as context for the next phrases.
    fn remember(&mut self, speech: &[f32]) {
        if self.kind != Recognizer::Parakeet {
            return;
        }
        self.context.extend_from_slice(speech);
        let excess = self.context.len().saturating_sub(samples_in(CONTEXT));
        self.context.drain(..excess);
    }

    /// Forgets pending audio before `pos`.
    fn drop_before(&mut self, pos: StreamPos) {
        let n = pos.samples().saturating_sub(self.pending_start.samples()) as usize;
        let n = n.min(self.pending.len());
        self.pending.drain(..n);
        self.pending_start = self.pending_start.advanced_by(n);
    }

    /// Keeps only the most recent `span` of pending audio.
    fn keep_last(&mut self, span: Duration) {
        let excess = self.pending.len().saturating_sub(samples_in(span));
        self.pending.drain(..excess);
        self.pending_start = self.pending_start.advanced_by(excess);
    }
}

fn samples_in(d: Duration) -> usize {
    (d.as_secs_f64() * f64::from(MODEL_RATE)) as usize
}

fn path(p: &std::path::Path) -> String {
    p.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizers_round_trip() {
        for name in ["parakeet", "whisper-turbo", "whisper-tiny", "whisper-large-v3"] {
            assert_eq!(name.parse::<Recognizer>().unwrap().to_string(), name);
        }
        for bad in ["whisper", "whisper-huge", "Parakeet"] {
            assert!(bad.parse::<Recognizer>().is_err(), "{bad}");
        }
    }

    #[test]
    fn whisper_hears_every_language_it_lists() {
        let whisper = Recognizer::Whisper(WhisperSize::Turbo);
        let langs = whisper.languages();
        assert_eq!(langs.len(), WHISPER_HEARS.len(), "every code is a language");
        for lang in &langs {
            assert!(whisper.hears(lang), "{lang}");
        }
        for (code, heard) in [("jv", true), ("nb", true), ("es-MX", true), ("ga", false)] {
            assert_eq!(whisper.hears(&code.parse().unwrap()), heard, "{code}");
        }
        assert!(Recognizer::Parakeet.hears(&"es".parse().unwrap()));
        assert!(!Recognizer::Parakeet.hears(&"ja".parse().unwrap()));
    }

    #[test]
    fn only_large_v3_and_turbo_hear_cantonese() {
        let yue: Lang = "yue".parse().unwrap();
        for size in WhisperSize::ALL {
            let whisper = Recognizer::Whisper(size);
            let knows = matches!(size, WhisperSize::Turbo | WhisperSize::LargeV3);
            assert_eq!(whisper.hears(&yue), knows, "{size:?}");
            assert_eq!(whisper.languages().contains(&yue), knows, "{size:?}");
            assert_eq!(whisper.languages().len(), if knows { 100 } else { 99 }, "{size:?}");
        }
        // The error suggests an installed recognizer that hears it, or else
        // one to download.
        let large = Recognizer::Whisper(WhisperSize::LargeV3);
        let error = Recognizer::Whisper(WhisperSize::Small).check(&yue, &[large]).unwrap_err().to_string();
        assert!(error.contains("Whisper large-v3 (--recognizer whisper-large-v3)"), "{error}");
        let error = Recognizer::Whisper(WhisperSize::Small).check(&yue, &[]).unwrap_err().to_string();
        assert!(error.contains("Whisper turbo (`livecap models add whisper-turbo`, then --recognizer whisper-turbo)"), "{error}");
        let ja = "ja".parse().unwrap();
        let error = Recognizer::Parakeet.check(&ja, &[Recognizer::Parakeet]).unwrap_err().to_string();
        assert!(error.starts_with("Parakeet does not hear Japanese"), "{error}");
        assert_eq!(Recognizer::suggestion(&ja, &[Recognizer::Parakeet, large]), Some(Suggestion::Installed(large)));
    }

    #[test]
    fn long_phrases_go_to_whisper_in_pieces_cut_at_pauses() {
        let (window, slack) = (samples_in(WHISPER_WINDOW), samples_in(CUT_SLACK));
        for len in [0, 1, window - 2 * slack, window, window + 1, 3 * window - 5, 70 * MODEL_RATE as usize] {
            // Steady sound: the cuts stay near where equal pieces would cut.
            let samples = vec![0.5; len];
            let pieces = whisper_pieces(&samples);
            assert_eq!(pieces.iter().map(|p| p.len()).sum::<usize>(), len, "{len}");
            assert!(pieces.iter().all(|p| p.len() <= window), "{len}");
            assert_eq!(pieces.len(), len.div_ceil(window - 2 * slack).max(1), "{len}");
            // No sliver.
            assert!(pieces.len() == 1 || pieces.iter().all(|p| p.len() > window / 3), "{len}");
        }
        // Speech with a pause 0.6 s after the middle: the cut falls in it.
        let len = 40 * MODEL_RATE as usize;
        let pause = len / 2 + samples_in(Duration::from_millis(600));
        let mut samples = vec![0.5; len];
        samples[pause - 800..pause + 800].fill(0.0);
        let pieces = whisper_pieces(&samples);
        assert_eq!(pieces.len(), 2);
        assert!(pieces[0].len().abs_diff(pause) < 400, "cut at {}, pause at {pause}", pieces[0].len());
    }

    // The Transcriber, driven by a fake voice detection and recognizer.
    //
    // Audio here is made of words: each word is a stretch of one constant
    // value, a word's number over 100, and silence is 0. The fake recognizer
    // hears each stretch as its word, starting where the stretch starts, the
    // way Parakeet stamps tokens. The fake voice detection is told where the
    // speech is.

    use std::sync::{Arc, Mutex};

    const WORDS: [&str; 6] = ["one", "two", "three", "four", "hel+lo", "five"];
    const RATE: usize = MODEL_RATE as usize;

    fn ms(ms: u64) -> usize {
        samples_in(Duration::from_millis(ms))
    }

    /// `word` for `len` samples.
    fn word(word: &str, len: usize) -> Vec<f32> {
        let n = WORDS.iter().position(|w| *w == word).expect("a known word");
        vec![(n + 1) as f32 / 100.0; len]
    }

    fn silence(len: usize) -> Vec<f32> {
        vec![0.0; len]
    }

    /// Where speech is: what Silero would find.
    #[derive(Clone, Copy)]
    struct Speech {
        start: usize,
        end: usize,
        /// Whether it becomes a segment; Silero drops speech that is too short.
        kept: bool,
    }

    /// Voice detection that knows where the speech is. Speech ends once
    /// `silence` has passed after it, as with Silero's least silence.
    struct FakeVad {
        speech: Vec<Speech>,
        silence: usize,
        heard: Vec<f32>,
        flushed: bool,
    }

    impl SpeechFinder for FakeVad {
        fn accept(&mut self, samples: &[f32]) {
            self.heard.extend_from_slice(samples);
        }

        fn detected(&mut self) -> bool {
            let now = self.heard.len();
            self.speech.iter().any(|s| s.start < now && now < s.end + self.silence)
        }

        fn take_segment(&mut self) -> Option<Segment> {
            let now = self.heard.len();
            loop {
                let first = *self.speech.first()?;
                let over = first.end + self.silence <= now || (self.flushed && first.start < now);
                if !over {
                    return None;
                }
                self.speech.remove(0);
                if first.kept {
                    let end = first.end.min(now);
                    return Some(Segment {
                        start: StreamPos::from_samples(first.start as u64),
                        samples: self.heard[first.start..end].to_vec(),
                    });
                }
            }
        }

        fn flush(&mut self) {
            self.flushed = true;
        }
    }

    /// Audio as runs of one value: (value, samples). Small to keep however
    /// long the audio.
    type Runs = Vec<(f32, usize)>;

    fn runs(samples: &[f32]) -> Runs {
        let mut out: Runs = Vec::new();
        for &s in samples {
            match out.last_mut() {
                Some((v, n)) if *v == s => *n += 1,
                _ => out.push((s, 1)),
            }
        }
        out
    }

    fn len(runs: &Runs) -> usize {
        runs.iter().map(|r| r.1).sum()
    }

    fn holds(runs: &Runs, word_: &str) -> bool {
        let value = word(word_, 1)[0];
        runs.iter().any(|r| r.0 == value)
    }

    /// Hears each stretch of a word's value as that word. "hel+lo" is two
    /// pieces, " hel" and "lo", the second stamped 0.3 s into the word.
    struct FakeDecoder {
        /// Every decode's input, for the tests to look at.
        inputs: Arc<Mutex<Vec<Runs>>>,
    }

    impl Decoder for FakeDecoder {
        fn decode(&self, samples: &[f32]) -> Option<Heard> {
            self.inputs.lock().unwrap().push(runs(samples));
            let (mut tokens, mut timestamps) = (Vec::new(), Vec::new());
            let mut i = 0;
            while i < samples.len() {
                let value = samples[i];
                let len = samples[i..].iter().take_while(|&&s| s == value).count();
                if value != 0.0 {
                    let at = i as f32 / MODEL_RATE as f32;
                    let word = WORDS[(value * 100.0).round() as usize - 1];
                    match word.split_once('+') {
                        Some((a, b)) => {
                            tokens.extend([format!(" {a}"), b.to_owned()]);
                            timestamps.extend([at, at + 0.3]);
                        }
                        None => {
                            tokens.push(format!(" {word}"));
                            timestamps.push(at);
                        }
                    }
                }
                i += len;
            }
            let text = tokens.concat();
            Some(Heard { text, tokens, timestamps: Some(timestamps) })
        }
    }

    struct Run {
        transcriber: Transcriber,
        inputs: Arc<Mutex<Vec<Runs>>>,
        captions: Vec<Caption>,
    }

    impl Run {
        fn new(kind: Recognizer, speech: &[Speech]) -> Self {
            let vad = FakeVad { speech: speech.to_vec(), silence: ms(300), heard: Vec::new(), flushed: false };
            let inputs = Arc::new(Mutex::new(Vec::new()));
            let decoder = FakeDecoder { inputs: Arc::clone(&inputs) };
            let transcriber = Transcriber::with(Box::new(vad), Box::new(decoder), kind, Duration::from_millis(250));
            Self { transcriber, inputs, captions: Vec::new() }
        }

        /// Feeds `audio` in 100 ms buffers, as a live source would.
        fn feed(&mut self, audio: &[f32]) {
            for chunk in audio.chunks(ms(100)) {
                let captions = &mut self.captions;
                self.transcriber.push_samples(chunk, &mut |c| captions.push(c));
            }
        }

        fn finish(self) -> Vec<Caption> {
            let mut captions = self.captions;
            self.transcriber.finish(&mut |c| captions.push(c));
            captions
        }

        fn inputs(&self) -> Vec<Runs> {
            self.inputs.lock().unwrap().clone()
        }
    }

    /// Which utterance it is, counting from 0.
    fn nth(u: Utterance) -> u64 {
        std::iter::successors(Some(Utterance::first()), |u| Some(u.next())).position(|n| n == u).unwrap() as u64
    }

    fn finals(captions: &[Caption]) -> Vec<(u64, String)> {
        captions
            .iter()
            .filter_map(|c| match c {
                Caption::Final(f) => Some((nth(f.utterance), f.text.to_string())),
                _ => None,
            })
            .collect()
    }

    fn partials(captions: &[Caption]) -> Vec<(u64, String)> {
        captions
            .iter()
            .filter_map(|c| match c {
                Caption::Partial(p) => Some((nth(p.utterance), p.text.to_string())),
                _ => None,
            })
            .collect()
    }

    fn ended(captions: &[Caption]) -> Vec<u64> {
        captions
            .iter()
            .filter_map(|c| match c {
                Caption::Ended(u) => Some(nth(*u)),
                _ => None,
            })
            .collect()
    }

    fn concat(parts: &[Vec<f32>]) -> Vec<f32> {
        parts.concat()
    }

    /// Speech gives partials while it goes on, each new text once, then a
    /// final with the span the voice detection found.
    #[test]
    fn speech_gives_partials_then_a_final() {
        let audio = concat(&[silence(RATE), word("one", RATE / 2), word("two", RATE / 2), silence(RATE)]);
        let speech = Speech { start: RATE, end: 2 * RATE, kept: true };
        let mut run = Run::new(Recognizer::Parakeet, &[speech]);
        run.feed(&audio);
        let captions = run.finish();
        let partials = partials(&captions);
        assert_eq!(partials.first().map(|p| p.1.as_str()), Some("one"), "{partials:?}");
        assert_eq!(partials.last().map(|p| p.1.as_str()), Some("one two"), "{partials:?}");
        assert!(partials.windows(2).all(|w| w[0] != w[1]), "a partial repeats: {partials:?}");
        assert!(partials.iter().all(|p| p.0 == 0));
        assert_eq!(finals(&captions), [(0, "one two".to_owned())]);
        let Some(Caption::Final(f)) = captions.iter().find(|c| matches!(c, Caption::Final(_))) else { unreachable!() };
        assert_eq!((f.span.start().samples(), f.span.length()), (RATE as u64, Duration::from_secs(1)));
        // Found 300 ms after the speech ended.
        assert!(f.latency >= Duration::from_millis(300), "{:?}", f.latency);
        // Nothing follows the final: the partials stop with it.
        assert!(matches!(captions.last(), Some(Caption::Final(_))));
    }

    /// The first partial hears 300 ms from before the speech was detected,
    /// and nothing older.
    #[test]
    fn partials_start_a_little_before_the_speech() {
        // The pre-roll reaches back into "three", 200 ms before "one" starts.
        let audio = concat(&[word("three", RATE), silence(ms(200)), word("one", RATE), silence(RATE)]);
        let start = RATE + ms(200);
        let mut run = Run::new(Recognizer::Parakeet, &[Speech { start, end: start + RATE, kept: true }]);
        run.feed(&audio);
        let first = run.inputs().into_iter().next().expect("a partial decode");
        let from = start - ms(300);
        assert_eq!(first, runs(&audio[from..from + len(&first)]), "the first partial does not start 300 ms before the speech");
        assert!(len(&first) >= ms(400), "partials wait for 400 ms of audio");
        assert_eq!(partials(&run.captions).first().map(|p| p.1.as_str()), Some("three one"));
    }

    /// Speech too short to keep, after partials, is ended; without partials
    /// nothing is said. Either way the next speech is a new utterance.
    #[test]
    fn speech_too_short_for_a_final_is_ended() {
        let audio = concat(&[silence(RATE), word("one", ms(300)), silence(2 * RATE), word("two", RATE), silence(RATE)]);
        let short = Speech { start: RATE, end: RATE + ms(300), kept: false };
        let start = 3 * RATE + ms(300);
        let mut run = Run::new(Recognizer::Parakeet, &[short, Speech { start, end: start + RATE, kept: true }]);
        run.feed(&audio);
        let captions = run.finish();
        assert_eq!(partials(&captions).first(), Some(&(0, "one".to_owned())));
        assert_eq!(ended(&captions), [0]);
        assert_eq!(finals(&captions), [(1, "two".to_owned())]);
    }

    /// A segment that decodes to nothing is ended if partials showed
    /// something, and silently skipped otherwise.
    #[test]
    fn speech_that_decodes_to_nothing_shows_nothing() {
        let audio = concat(&[silence(4 * RATE)]);
        let mut run = Run::new(Recognizer::Parakeet, &[Speech { start: RATE, end: 2 * RATE, kept: true }]);
        run.feed(&audio);
        let captions = run.finish();
        assert!(captions.is_empty(), "{captions:?}");
    }

    /// Parakeet hears each phrase after up to 2 s of the speech before it,
    /// with 400 ms of silence between, and keeps only the new phrase's words.
    #[test]
    fn parakeet_hears_each_phrase_after_the_last_two_seconds() {
        let first = concat(&[word("one", RATE * 3 / 2), word("two", RATE * 3 / 2)]);
        let audio = concat(&[first.clone(), silence(RATE), word("three", RATE), silence(RATE)]);
        let speech = [Speech { start: 0, end: 3 * RATE, kept: true }, Speech { start: 4 * RATE, end: 5 * RATE, kept: true }];
        let mut run = Run::new(Recognizer::Parakeet, &speech);
        run.feed(&audio);
        let inputs = run.inputs();
        let captions = run.finish();
        assert_eq!(finals(&captions), [(0, "one two".to_owned()), (1, "three".to_owned())]);
        // The second final's decode: the first phrase's last 2 s, the gap, then the phrase.
        let expected = concat(&[first[first.len() - ms(2000)..].to_vec(), silence(ms(400)), word("three", RATE)]);
        assert_eq!(inputs.last(), Some(&runs(&expected)));
    }

    /// A word that began in the context is dropped whole, even its pieces
    /// stamped after the context ends.
    #[test]
    fn words_begun_in_the_context_are_dropped_whole() {
        // "hel+lo" ends the first phrase; its "lo" is stamped 0.3 s after it starts.
        let audio = concat(&[word("one", RATE), word("hel+lo", ms(200)), silence(RATE), word("two", RATE), silence(RATE)]);
        let second = 2 * RATE + ms(200);
        let speech = [Speech { start: 0, end: RATE + ms(200), kept: true }, Speech { start: second, end: second + RATE, kept: true }];
        let mut run = Run::new(Recognizer::Parakeet, &speech);
        run.feed(&audio);
        assert_eq!(finals(&run.finish()), [(0, "one hello".to_owned()), (1, "two".to_owned())]);
    }

    /// Whisper is told the language instead: no context, and phrases longer
    /// than its window are decoded in pieces whose texts are joined.
    #[test]
    fn whisper_gets_no_context_and_long_phrases_in_pieces() {
        // 40.2 s, with a pause in the middle where the cut goes.
        let long = concat(&[word("one", 20 * RATE), silence(ms(200)), word("two", 20 * RATE)]);
        let end = 2 * RATE + long.len();
        let audio = concat(&[word("three", RATE), silence(RATE), long, silence(RATE)]);
        let speech = [Speech { start: 0, end: RATE, kept: true }, Speech { start: 2 * RATE, end, kept: true }];
        let mut run = Run::new(Recognizer::Whisper(WhisperSize::Turbo), &speech);
        run.feed(&audio);
        let inputs = run.inputs();
        let captions = run.finish();
        assert_eq!(finals(&captions), [(0, "three".to_owned()), (1, "one two".to_owned())]);
        assert!(inputs.iter().all(|i| len(i) <= samples_in(WHISPER_WINDOW)), "a decode longer than Whisper's window");
        assert!(!inputs.iter().any(|i| holds(i, "three") && holds(i, "one")), "Whisper got context");
    }

    /// Ending the stream turns speech still going on into a final.
    #[test]
    fn finishing_makes_speech_in_progress_final() {
        let audio = concat(&[silence(RATE), word("four", RATE)]);
        let mut run = Run::new(Recognizer::Parakeet, &[Speech { start: RATE, end: 10 * RATE, kept: true }]);
        run.feed(&audio);
        assert!(finals(&run.captions).is_empty());
        assert_eq!(finals(&run.finish()), [(0, "four".to_owned())]);
    }

    /// After a final, partials of the next phrase hear none of it, even
    /// when the next phrase is already under way as the final comes.
    #[test]
    fn a_new_phrase_starts_clean() {
        let audio = concat(&[word("one", RATE), silence(ms(250)), word("two", RATE), silence(RATE)]);
        let second = RATE + ms(250);
        let speech = [Speech { start: 0, end: RATE, kept: true }, Speech { start: second, end: second + RATE, kept: true }];
        let mut run = Run::new(Recognizer::Parakeet, &speech);
        run.feed(&audio);
        let captions = run.finish();
        let second_partials: Vec<_> = partials(&captions).into_iter().filter(|p| p.0 == 1).collect();
        assert!(!second_partials.is_empty());
        assert!(second_partials.iter().all(|p| !p.1.contains("one")), "{second_partials:?}");
    }
}
