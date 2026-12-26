//! Translation of captions.
//!
//! Each target language gets its own worker thread, so a slow translation never
//! delays recognition, and several languages are translated side by side.
//!
//! Finals and partials are treated differently, and the [`Inbox`] makes that
//! structural: finals wait in a queue and are never dropped; partials share a
//! single slot that each newer partial overwrites. A worker always takes a
//! queued final first, and a partial translation that finishes after a final
//! was queued is discarded, because that final has settled the same speech.

#[cfg(target_os = "macos")]
mod apple;
mod gemma;
mod gemma_langs;
mod opus_mt;
#[cfg(target_os = "macos")]
pub use apple::serve_main_thread;

use std::collections::VecDeque;
use std::num::NonZeroU16;
use std::str::FromStr;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use crate::caption::{Final, Partial, Text, Utterance};
use crate::models::{ModelStore, OpusSize};

/// A language code such as `en`, `fr`, `pt-BR` or `zh-Hans`, always in
/// BCP 47's usual spelling: the language in lower case, a script in title
/// case, a region in upper case. So `EN` and `en` are the same `Lang`, and
/// codes compare, sort and name model folders consistently.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lang(String);

impl FromStr for Lang {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let valid = !s.is_empty() && s.split('-').all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric()));
        if !valid {
            return Err(format!("{s:?} is not a language code such as en or zh-Hans"));
        }
        let mut parts = s.split('-');
        let mut code = parts.next().unwrap_or_default().to_ascii_lowercase();
        for part in parts {
            code.push('-');
            let alphabetic = part.chars().all(|c| c.is_ascii_alphabetic());
            match part.len() {
                // A script, such as Hans.
                4 if alphabetic => {
                    code.push_str(&part[..1].to_ascii_uppercase());
                    code.push_str(&part[1..].to_ascii_lowercase());
                }
                // A region, such as BR or 419.
                2 if alphabetic => code.push_str(&part.to_ascii_uppercase()),
                3 if part.chars().all(|c| c.is_ascii_digit()) => code.push_str(part),
                _ => code.push_str(&part.to_ascii_lowercase()),
            }
        }
        Ok(Self(code))
    }
}

impl Lang {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The language's English name, such as "Spanish" for `es`, if known.
    pub fn english_name(&self) -> Option<&'static str> {
        let table = gemma_langs::LANGUAGES;
        table.binary_search_by(|(code, _)| code.cmp(&self.as_str())).ok().map(|i| table[i].1)
    }

    /// As shown in lists: "Spanish (es)", or the code alone if its name is unknown.
    pub fn label(&self) -> String {
        match self.english_name() {
            Some(name) => format!("{name} ({self})"),
            None => self.to_string(),
        }
    }

    /// Whether a search, in lower case, finds this language by name or code.
    pub fn matches(&self, query: &str) -> bool {
        query.is_empty() || self.label().to_lowercase().contains(query)
    }

    /// A language as typed: an English name such as "spanish", or a code.
    pub fn find(text: &str) -> Option<Self> {
        let text = text.trim();
        let by_name = gemma_langs::LANGUAGES.iter().find(|(code, name)| !code.contains('-') && name.eq_ignore_ascii_case(text));
        match by_name {
            Some((code, _)) => code.parse().ok(),
            None => text.parse().ok(),
        }
    }

    /// The language a search means: one named or coded exactly, or else the
    /// first, by name, whose label contains it ("span" finds Spanish).
    pub fn best_match(text: &str) -> Option<Self> {
        let query = text.trim().to_lowercase();
        if query.is_empty() {
            return None;
        }
        // A known language only: "span" would pass as a code.
        Self::find(&query).filter(|l| l.english_name().is_some()).or_else(|| Self::named().into_iter().find(|l| l.matches(&query)))
    }

    /// Every language with a name of its own (no regional variants), by name.
    pub fn named() -> Vec<Self> {
        let mut langs: Vec<Self> =
            gemma_langs::LANGUAGES.iter().filter(|(code, _)| !code.contains('-')).filter_map(|(code, _)| code.parse().ok()).collect();
        langs.sort_by_key(Self::label);
        langs
    }
}

impl std::fmt::Display for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Two different languages: what one translator translates between. Made
/// only by [`Languages::pairs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair {
    from: Lang,
    to: Lang,
}

impl Pair {
    pub fn from(&self) -> &Lang {
        &self.from
    }

    pub fn to(&self) -> &Lang {
        &self.to
    }
}

/// The language being spoken and the languages to translate it into. Each
/// target appears once, and the spoken language is never one of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Languages {
    from: Lang,
    to: Vec<Lang>,
}

impl Languages {
    /// Repeated targets are kept once, in the order first given.
    pub fn new(from: Lang, to: impl IntoIterator<Item = Lang>) -> Result<Self> {
        let mut targets: Vec<Lang> = Vec::new();
        for lang in to {
            if lang == from {
                bail!("{from} is the spoken language, so it cannot also be a language to translate into");
            }
            if !targets.contains(&lang) {
                targets.push(lang);
            }
        }
        Ok(Self { from, to: targets })
    }

    pub fn from(&self) -> &Lang {
        &self.from
    }

    pub fn to(&self) -> &[Lang] {
        &self.to
    }

    /// One pair for each target.
    pub fn pairs(&self) -> impl Iterator<Item = Pair> + '_ {
        self.to.iter().map(|to| Pair { from: self.from.clone(), to: to.clone() })
    }
}

/// One translation engine for one language pair.
pub trait Translator: Send {
    /// The translated text, or `None` if the engine returned nothing.
    fn translate(&mut self, text: &Text) -> Result<Option<Text>>;
}

/// Opus-MT settings, ignored by other engines.
#[derive(Clone, Copy, Debug)]
pub struct OpusSettings {
    pub size: OpusSize,
    /// CPU threads for each language.
    pub threads: NonZeroU16,
}

/// TranslateGemma settings, ignored by other engines.
#[derive(Clone, Copy, Debug)]
pub struct GemmaSettings {
    /// CPU threads for each language, for the work llama.cpp does not put on the GPU.
    pub threads: NonZeroU16,
    pub answer: Answer,
}

/// How much of TranslateGemma's answer to use. Its prompt asks for only the
/// translation, but it sometimes writes several, one per line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Answer {
    /// All of it, alternatives included: for reading.
    #[default]
    Whole,
    /// Only the first line, stopping the model there: for speaking, where a
    /// listener would hear every alternative.
    FirstLine,
}

/// Which translation engine to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
pub enum Engine {
    /// Apple's on-device Translation framework (macOS 26+).
    #[cfg(target_os = "macos")]
    Apple,
    /// Helsinki-NLP Opus-MT models on CTranslate2. One model per language pair.
    OpusMt,
    /// Google's TranslateGemma 12B on the GPU (Metal or Vulkan). One model for all languages.
    Gemma,
}

/// For finished sentences: Apple's on macOS, TranslateGemma elsewhere.
impl Default for Engine {
    fn default() -> Self {
        #[cfg(target_os = "macos")]
        return Self::Apple;
        #[cfg(not(target_os = "macos"))]
        Self::Gemma
    }
}

/// Whether, and with which engine, speech still in progress is translated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Partials {
    /// Only settled captions are translated.
    Off,
    /// Opus-MT where its model is installed, otherwise the engine for finals.
    #[default]
    Auto,
    /// This engine.
    With(Engine),
}

/// `off`, `auto`, or an engine's name, as on the command line.
impl FromStr for Partials {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        use clap::ValueEnum;
        match s {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            _ => Engine::from_str(s, true).map(Self::With).map_err(|_| {
                let engines: Vec<_> =
                    Engine::value_variants().iter().filter_map(|e| Some(e.to_possible_value()?.get_name().to_owned())).collect();
                format!("{s:?} is not off, auto, or an engine ({})", engines.join(", "))
            }),
        }
    }
}

/// Opens a translator for a pair, failing now rather than mid-session if the
/// pair cannot be translated.
pub fn open(engine: Engine, store: &ModelStore, pair: &Pair, opus: OpusSettings, gemma: GemmaSettings) -> Result<Box<dyn Translator>> {
    let (from, to) = (pair.from(), pair.to());
    Ok(match engine {
        #[cfg(target_os = "macos")]
        Engine::Apple => Box::new(apple::AppleTranslator::open(from, to)?),
        Engine::OpusMt => Box::new(opus_mt::OpusMt::open(&store.opus_mt_preferring(opus.size, from, to)?, to, opus.threads)?),
        Engine::Gemma => Box::new(gemma::Gemma::open(&store.translategemma()?, from, to, gemma)?),
    })
}

/// Opus-MT in the size asked for, or else in the other size. For partials,
/// where any Opus-MT model beats waiting on a slower engine. If neither is
/// installed, the error is about the size asked for.
pub fn open_opus_any_size(store: &ModelStore, pair: &Pair, opus: OpusSettings) -> Result<Box<dyn Translator>> {
    let open = |size| -> Result<Box<dyn Translator>> {
        let model = store.opus_mt(size, pair.from(), pair.to())?;
        Ok(Box::new(opus_mt::OpusMt::open(&model, pair.to(), opus.threads)?))
    };
    open(opus.size).or_else(|e| open(opus.size.other()).map_err(|_| e))
}

/// A caption and its translation into one language.
#[derive(Clone, Debug)]
pub struct Translated<C, O> {
    pub source: C,
    pub target: Lang,
    pub outcome: O,
    pub took: Duration,
}

#[derive(Clone, Debug)]
pub enum Translation {
    /// A final's translation, or why it failed.
    Final(Translated<Final, Result<Text, String>>),
    /// A partial's translation. Partials that fail are not reported: their
    /// final follows.
    Partial(Translated<Partial, Text>),
}

/// What a worker has been asked to translate.
#[derive(Default)]
struct Inbox {
    finals: VecDeque<Final>,
    /// The newest partial not yet translated, if any.
    partial: Option<Partial>,
    /// The latest speech a final has been queued for. A partial of that
    /// speech or earlier is stale: its final has settled it.
    settled: Option<Utterance>,
    closed: bool,
}

enum Job {
    Final(Final),
    Partial(Partial),
}

struct Shared {
    inbox: Mutex<Inbox>,
    wake: Condvar,
}

/// Which translator handles which captions for one language.
pub enum Lanes {
    /// One translator, on one thread, for finals and partials alike.
    One(Box<dyn Translator>),
    /// Separate translators on separate threads, so a slow, careful engine for
    /// finals never holds up the quick guesses translated while speech goes on.
    Split { finals: Box<dyn Translator>, partials: Box<dyn Translator> },
}

/// Which jobs a worker thread takes from the shared inbox.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Takes {
    Both,
    Finals,
    Partials,
}

impl Shared {
    fn next_job(&self, takes: Takes) -> Option<Job> {
        let mut inbox = self.inbox.lock().unwrap();
        loop {
            if takes != Takes::Partials
                && let Some(f) = inbox.finals.pop_front()
            {
                return Some(Job::Final(f));
            }
            if takes != Takes::Finals
                && let Some(caption) = inbox.partial.take()
            {
                return Some(Job::Partial(caption));
            }
            // A finals thread only gets here once every queued final is done.
            if inbox.closed {
                return None;
            }
            inbox = self.wake.wait(inbox).unwrap();
        }
    }

    /// Whether no final has settled this partial's speech.
    fn is_current(&self, partial: &Partial) -> bool {
        self.inbox.lock().unwrap().settled.is_none_or(|settled| settled < partial.utterance)
    }
}

type Out = Arc<dyn Fn(Translation) -> bool + Send + Sync>;

/// Translates `text`, turning a panic inside the engine (its FFI, or
/// llama.cpp) into an error, so one bad sentence does not silently end the
/// language's worker and leave every later final untranslated.
fn translate_caught(translator: &mut dyn Translator, text: &Text) -> Result<Option<Text>> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| translator.translate(text))).unwrap_or_else(|panic| {
        let why = panic.downcast_ref::<&str>().copied().or_else(|| panic.downcast_ref::<String>().map(String::as_str));
        Err(anyhow::anyhow!("the engine crashed: {}", why.unwrap_or("no message")))
    })
}

fn serve(jobs: &Shared, takes: Takes, target: &Lang, translator: &mut dyn Translator, out: &Out) {
    while let Some(job) = jobs.next_job(takes) {
        let began = Instant::now();
        let result = match job {
            Job::Final(source) => {
                let outcome = match translate_caught(translator, &source.text) {
                    Ok(Some(text)) => Ok(text),
                    // Shown, so a final is never left without a word.
                    Ok(None) => Err("the engine returned no text".to_owned()),
                    Err(e) => Err(format!("{e:#}")),
                };
                Translation::Final(Translated { source, target: target.clone(), outcome, took: began.elapsed() })
            }
            Job::Partial(caption) => {
                // A failed or empty partial is not worth showing; the final will follow.
                let Ok(Some(text)) = translate_caught(translator, &caption.text) else { continue };
                if !jobs.is_current(&caption) {
                    continue;
                }
                Translation::Partial(Translated { source: caption, target: target.clone(), outcome: text, took: began.elapsed() })
            }
        };
        if !out(result) {
            break;
        }
    }
}

/// A running translation worker for one target language.
pub struct Worker {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Worker {
    /// `out` receives each result and returns false once nobody is listening.
    pub fn spawn(target: Lang, lanes: Lanes, out: impl Fn(Translation) -> bool + Send + Sync + 'static) -> Result<Self> {
        let shared = Arc::new(Shared { inbox: Mutex::new(Inbox::default()), wake: Condvar::new() });
        let out: Out = Arc::new(out);
        let lanes = match lanes {
            Lanes::One(t) => vec![(Takes::Both, t, "")],
            Lanes::Split { finals, partials } => vec![(Takes::Finals, finals, ""), (Takes::Partials, partials, "-partials")],
        };
        let threads = lanes
            .into_iter()
            .map(|(takes, mut translator, suffix)| {
                let (jobs, out, target) = (shared.clone(), out.clone(), target.clone());
                thread::Builder::new()
                    .name(format!("translate-{target}{suffix}"))
                    .spawn(move || serve(&jobs, takes, &target, translator.as_mut(), &out))
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self { shared, threads })
    }

    /// Queues a final. Finals are never dropped, and any waiting partial is discarded.
    pub fn send_final(&self, caption: Final) {
        let mut inbox = self.shared.inbox.lock().unwrap();
        inbox.settled = inbox.settled.max(Some(caption.utterance));
        inbox.finals.push_back(caption);
        inbox.partial = None;
        self.shared.wake.notify_all();
    }

    /// Notes that speech ended without a final: its partials are stale.
    pub fn send_ended(&self, utterance: Utterance) {
        let mut inbox = self.shared.inbox.lock().unwrap();
        inbox.settled = inbox.settled.max(Some(utterance));
        inbox.partial = None;
    }

    /// Offers a partial. It replaces any partial still waiting.
    pub fn send_partial(&self, caption: Partial) {
        let mut inbox = self.shared.inbox.lock().unwrap();
        inbox.partial = Some(caption);
        self.shared.wake.notify_all();
    }

    /// Lets the worker finish its queued finals, then waits for it.
    pub fn finish(self) {
        {
            let mut inbox = self.shared.inbox.lock().unwrap();
            inbox.closed = true;
            inbox.partial = None;
        }
        self.shared.wake.notify_all();
        for thread in self.threads {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::StreamPos;
    use crate::caption::Span;
    use std::sync::mpsc;

    #[test]
    fn languages_have_english_names() {
        assert_eq!("es".parse::<Lang>().unwrap().english_name(), Some("Spanish"));
        assert_eq!("zh-Hans".parse::<Lang>().unwrap().english_name(), Some("Chinese"));
        assert_eq!("xx".parse::<Lang>().unwrap().english_name(), None);
    }

    #[test]
    fn languages_are_found_by_name_or_code() {
        let es: Lang = "es".parse().unwrap();
        assert_eq!(es.label(), "Spanish (es)");
        assert!(es.matches("span") && es.matches("(es") && es.matches(""));
        assert!(!es.matches("french"));
        assert_eq!(Lang::find(" spanish "), Some(es.clone()));
        assert_eq!(Lang::find("es"), Some(es.clone()));
        assert_eq!(Lang::find("pt-BR").unwrap().as_str(), "pt-BR");
        assert_eq!(Lang::find(""), None);
        assert_eq!(Lang::best_match(" Span"), Some(es.clone()));
        assert_eq!(Lang::best_match("es"), Some(es.clone()));
        assert_eq!(Lang::best_match("  "), None);
        assert_eq!(Lang::best_match("zzzz"), None);
        let named = Lang::named();
        assert!(named.contains(&es) && named.iter().all(|l| !l.as_str().contains('-')));
        assert!(named.windows(2).all(|w| w[0].label() <= w[1].label()));
    }

    #[test]
    fn a_panicking_engine_gives_an_error() {
        struct Crashes;
        impl Translator for Crashes {
            fn translate(&mut self, _: &Text) -> Result<Option<Text>> {
                panic!("out of memory")
            }
        }
        let text = Text::new("hola").unwrap();
        let err = translate_caught(&mut Crashes, &text).unwrap_err();
        assert_eq!(err.to_string(), "the engine crashed: out of memory");
    }

    #[test]
    fn language_codes() {
        assert!("fr".parse::<Lang>().is_ok());
        assert!("zh-Hans".parse::<Lang>().is_ok());
        assert!("".parse::<Lang>().is_err());
        assert!("en-".parse::<Lang>().is_err());
        assert!("e n".parse::<Lang>().is_err());
    }

    #[test]
    fn language_codes_have_one_spelling() {
        let lang = |s: &str| s.parse::<Lang>().unwrap().to_string();
        assert_eq!(lang("EN"), "en");
        assert_eq!(lang("ZH-hans"), "zh-Hans");
        assert_eq!(lang("pt-br"), "pt-BR");
        assert_eq!(lang("es-419"), "es-419");
        assert_eq!(lang("sr-latn-RS"), "sr-Latn-RS");
    }

    #[test]
    fn partials_parse_from_off_auto_or_an_engine() {
        assert_eq!("off".parse(), Ok(Partials::Off));
        assert_eq!("auto".parse(), Ok(Partials::Auto));
        assert_eq!("opus-mt".parse(), Ok(Partials::With(Engine::OpusMt)));
        assert!("fast".parse::<Partials>().is_err());
    }

    #[test]
    fn targets_are_distinct_and_never_the_spoken_language() {
        let lang = |s: &str| s.parse::<Lang>().unwrap();
        let langs = Languages::new(lang("en"), [lang("fr"), lang("de"), lang("FR")]).unwrap();
        let targets: Vec<_> = langs.pairs().map(|p| p.to().clone()).collect();
        assert_eq!(targets, [lang("fr"), lang("de")]);
        assert!(Languages::new(lang("en"), [lang("fr"), lang("EN")]).is_err());
    }

    /// Upper-cases text, slowly, so jobs pile up while it works.
    struct Slow;
    impl Translator for Slow {
        fn translate(&mut self, text: &Text) -> Result<Option<Text>> {
            thread::sleep(Duration::from_millis(30));
            Ok(Text::new(&text.as_str().to_uppercase()))
        }
    }

    fn span() -> Span {
        Span::new(StreamPos::default(), StreamPos::from_samples(1)).unwrap()
    }
    fn utterance(n: u64) -> Utterance {
        (0..n).fold(Utterance::first(), |u, _| u.next())
    }
    fn partial(t: &str, of: u64) -> Partial {
        Partial { utterance: utterance(of), text: Text::new(t).unwrap() }
    }
    fn final_(t: &str, of: u64) -> Final {
        Final { utterance: utterance(of), text: Text::new(t).unwrap(), span: span(), latency: Duration::ZERO }
    }

    #[test]
    fn finals_all_arrive_in_order_and_stale_partials_are_dropped() {
        let (tx, rx) = mpsc::channel();
        let worker = Worker::spawn("fr".parse().unwrap(), Lanes::One(Box::new(Slow)), move |t| tx.send(t).is_ok()).unwrap();
        worker.send_partial(partial("p1", 0));
        thread::sleep(Duration::from_millis(5)); // let the worker start on p1
        worker.send_partial(partial("p2", 0)); // replaced by p3 before it is picked up
        worker.send_partial(partial("p3", 0));
        worker.send_final(final_("one", 0)); // makes p1, already in progress, stale; drops p3
        worker.send_final(final_("two", 1));
        worker.finish();

        let got: Vec<String> = rx
            .iter()
            .map(|t| match t {
                Translation::Final(f) => format!("final {}", f.outcome.unwrap()),
                Translation::Partial(p) => format!("partial {}", p.outcome),
            })
            .collect();
        assert_eq!(got, ["final ONE", "final TWO"]);
    }

    /// Returns nothing, as an engine may for a word it cannot translate.
    struct Empty;
    impl Translator for Empty {
        fn translate(&mut self, _: &Text) -> Result<Option<Text>> {
            Ok(None)
        }
    }

    #[test]
    fn ended_speech_drops_its_partials_and_empty_finals_are_reported() {
        let (tx, rx) = mpsc::channel();
        let worker = Worker::spawn("fr".parse().unwrap(), Lanes::One(Box::new(Slow)), move |t| tx.send(t).is_ok()).unwrap();
        worker.send_partial(partial("p1", 0));
        thread::sleep(Duration::from_millis(5)); // let the worker start on p1
        worker.send_partial(partial("p2", 0));
        worker.send_ended(utterance(0)); // drops p2, and p1 once it is done
        worker.finish();
        assert_eq!(rx.iter().count(), 0);

        let (tx, rx) = mpsc::channel();
        let worker = Worker::spawn("fr".parse().unwrap(), Lanes::One(Box::new(Empty)), move |t| tx.send(t).is_ok()).unwrap();
        worker.send_final(final_("hm", 0));
        worker.finish();
        let got: Vec<_> = rx.iter().collect();
        assert!(matches!(&got[..], [Translation::Final(f)] if f.outcome.is_err()));
    }

    /// Tags text with a label after a delay.
    struct Tag(&'static str, u64);
    impl Translator for Tag {
        fn translate(&mut self, text: &Text) -> Result<Option<Text>> {
            thread::sleep(Duration::from_millis(self.1));
            Ok(Text::new(&format!("{}:{}", text.as_str(), self.0)))
        }
    }

    #[test]
    fn split_lanes_translate_partials_while_a_slow_final_is_in_progress() {
        let (tx, rx) = mpsc::channel();
        let lanes = Lanes::Split { finals: Box::new(Tag("F", 100)), partials: Box::new(Tag("P", 0)) };
        let worker = Worker::spawn("fr".parse().unwrap(), lanes, move |t| tx.send(t).is_ok()).unwrap();
        worker.send_final(final_("one", 0));
        worker.send_partial(partial("next", 1)); // speech after the final, so not stale
        thread::sleep(Duration::from_millis(20)); // let the partials thread pick it up
        worker.finish();

        let got: Vec<String> = rx
            .iter()
            .map(|t| match t {
                Translation::Final(f) => format!("final {}", f.outcome.unwrap()),
                Translation::Partial(p) => format!("partial {}", p.outcome),
            })
            .collect();
        assert_eq!(got, ["partial next:P", "final one:F"]);
    }
}
