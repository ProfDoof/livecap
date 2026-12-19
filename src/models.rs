//! Finding, downloading and removing model files.
//!
//! Code that loads a model gets a [`SpeechModels`], [`OpusMtModel`] or
//! [`GemmaModel`], which can only be made by checking that every file is on
//! disk, so it never has to handle a missing path.
//!
//! What can be downloaded is a [`Catalog`] of [`Offer`]s. Installing one
//! downloads into a staging folder, checks every file's size and SHA-256, and
//! only then moves the model into place, so a model folder is never
//! half-written.

mod catalog;
mod download;
// Also compiled into build.rs and tools/voice-catalog, which use the parts
// the app does not (Licence::from_id, licences no listed voice has yet).
#[allow(dead_code)]
mod licence;
mod voices;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};

pub use catalog::{Catalog, Model, Offer, OpusPair};
pub use download::{Cancelled, Progress};
pub use licence::{Licence, Terms};
pub use voices::{NonCommercialUse, Permission, PiperEntry, PiperId, PiperVoice, Quality};

use crate::translate::Lang;

const PARAKEET_DIR: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
const SILERO_FILE: &str = "silero_vad.onnx";
const GEMMA_DIR: &str = "translategemma-12b-it";
const GEMMA_FILE: &str = "translategemma-12b-it.Q5_K_M.gguf";
const SUPERTONIC_DIR: &str = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11";
/// The files of the Supertonic 3 voice.
const SUPERTONIC_FILES: [&str; 7] = [
    "duration_predictor.int8.onnx",
    "text_encoder.int8.onnx",
    "vector_estimator.int8.onnx",
    "vocoder.int8.onnx",
    "tts.json",
    "unicode_indexer.bin",
    "voice.bin",
];
/// The files of an Opus-MT model converted for CTranslate2.
const OPUS_FILES: [&str; 5] = ["model.bin", "config.json", "shared_vocabulary.json", "source.spm", "target.spm"];
/// The saved copy of the published Opus-MT list.
const CATALOG_FILE: &str = "catalog.json";

/// A folder holding model files.
#[derive(Clone)]
pub struct ModelStore {
    root: PathBuf,
}

/// The Parakeet TDT 0.6B v3 transducer (25 European languages), int8.
pub struct Parakeet {
    encoder: PathBuf,
    decoder: PathBuf,
    joiner: PathBuf,
    tokens: PathBuf,
}

/// The speech recognition models, all known to be on disk.
///
/// This and the other model handles have private fields: only [`ModelStore`]
/// makes them, after checking their files, so holding one proves the files
/// were there.
pub struct SpeechModels {
    vad: PathBuf,
    recognizer: RecognizerFiles,
}

/// The Supertonic 3 voice, known to be on disk.
pub struct SupertonicModel {
    dir: PathBuf,
}

impl SupertonicModel {
    pub fn duration_predictor(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[0])
    }
    pub fn text_encoder(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[1])
    }
    pub fn vector_estimator(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[2])
    }
    pub fn vocoder(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[3])
    }
    pub fn tts_json(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[4])
    }
    pub fn unicode_indexer(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[5])
    }
    pub fn voice_styles(&self) -> PathBuf {
        self.dir.join(SUPERTONIC_FILES[6])
    }
}

/// A Whisper model, as converted for sherpa-onnx (int8). Each is a folder
/// named after it (`whisper-turbo`) with its own copy of Silero VAD, so it
/// works without Parakeet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WhisperSize {
    /// large-v3 turbo: large-v3 with 4 decoder layers instead of 32.
    Turbo,
    Tiny,
    Base,
    Small,
    Medium,
    LargeV3,
}

impl WhisperSize {
    pub const ALL: [Self; 6] = [Self::Turbo, Self::Tiny, Self::Base, Self::Small, Self::Medium, Self::LargeV3];

    /// As OpenAI and sherpa-onnx name it: `turbo`, `large-v3`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Turbo => "turbo",
            Self::Tiny => "tiny",
            Self::Base => "base",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::LargeV3 => "large-v3",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The model's folder, inside the model folder: `whisper-turbo`.
    fn dir(self) -> String {
        format!("whisper-{}", self.name())
    }
}

/// A Whisper model's files.
pub struct Whisper {
    encoder: PathBuf,
    decoder: PathBuf,
    tokens: PathBuf,
}

impl Whisper {
    pub fn encoder(&self) -> &Path {
        &self.encoder
    }

    pub fn decoder(&self) -> &Path {
        &self.decoder
    }

    pub fn tokens(&self) -> &Path {
        &self.tokens
    }
}

/// The model that turns speech into text.
pub enum RecognizerFiles {
    Parakeet(Parakeet),
    Whisper(WhisperSize, Whisper),
}

/// Which Opus-MT model family to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
pub enum OpusSize {
    /// The original Marian models (about 75M parameters): fastest.
    Base,
    /// The newer "tc-big" models (about 230M parameters): better, slower. Fewer pairs exist.
    #[default]
    Big,
}

impl OpusSize {
    /// Name prefix shared by the Hugging Face model and its local folder.
    fn prefix(self) -> &'static str {
        match self {
            Self::Base => "opus-mt",
            Self::Big => "opus-mt-tc-big",
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::Base => Self::Big,
            Self::Big => Self::Base,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Big => "big",
        }
    }
}

/// TranslateGemma 12B as a llama.cpp GGUF file, known to be on disk.
pub struct GemmaModel {
    gguf: PathBuf,
}

/// An Opus-MT model converted for CTranslate2, known to be on disk.
pub struct OpusMtModel {
    dir: PathBuf,
}

impl ModelStore {
    /// `dir`, or `models` in the local data folder (`~/Library/Application
    /// Support/livecap/models`, `%LOCALAPPDATA%\livecap\data\models`).
    pub fn new(dir: Option<PathBuf>) -> Result<Self> {
        let root = match dir {
            Some(dir) => dir,
            None => crate::folders::local("models")?,
        };
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The speech recognition models, if they are installed.
    pub fn speech(&self) -> Result<SpeechModels> {
        let p = self.root.join(PARAKEET_DIR);
        let speech = SpeechModels {
            vad: self.root.join(SILERO_FILE),
            recognizer: RecognizerFiles::Parakeet(Parakeet {
                encoder: p.join("encoder.int8.onnx"),
                decoder: p.join("decoder.int8.onnx"),
                joiner: p.join("joiner.int8.onnx"),
                tokens: p.join("tokens.txt"),
            }),
        };
        speech.checked("speech")
    }

    /// A Whisper model and its voice detection, if they are installed.
    pub fn whisper(&self, size: WhisperSize) -> Result<SpeechModels> {
        let dir = self.root.join(size.dir());
        let name = size.name();
        let speech = SpeechModels {
            vad: dir.join(SILERO_FILE),
            recognizer: RecognizerFiles::Whisper(
                size,
                Whisper {
                    encoder: dir.join(format!("{name}-encoder.int8.onnx")),
                    decoder: dir.join(format!("{name}-decoder.int8.onnx")),
                    tokens: dir.join(format!("{name}-tokens.txt")),
                },
            ),
        };
        speech.checked(&size.dir())
    }

    /// The converted Opus-MT model for `from` to `to`, if it is installed.
    pub fn opus_mt(&self, size: OpusSize, from: &Lang, to: &Lang) -> Result<OpusMtModel> {
        let pair = OpusPair { from: from.clone(), to: to.clone(), size };
        if !self.has_opus_files(&pair) {
            bail!("{}", self.opus_missing(&pair));
        }
        Ok(OpusMtModel { dir: self.root.join(pair.folder()) })
    }

    /// The Opus-MT model for `from` to `to` in `size`, or in the other size
    /// where Helsinki-NLP publishes none in `size` (most languages have no
    /// big model). A size that exists but is not installed is still an error
    /// that says so.
    pub fn opus_mt_preferring(&self, size: OpusSize, from: &Lang, to: &Lang) -> Result<OpusMtModel> {
        let wanted = OpusPair { from: from.clone(), to: to.clone(), size };
        let other = OpusPair { size: size.other(), ..wanted.clone() };
        let catalog = self.catalog();
        let listed = |p: &OpusPair| catalog.find(&Model::OpusMt(p.clone())).is_some();
        let list_known = catalog.offers().iter().any(|o| matches!(o.model, Model::OpusMt(_)));
        if !self.has_opus_files(&wanted) && self.has_opus_files(&other) && list_known && !listed(&wanted) {
            return self.opus_mt(other.size, from, to);
        }
        self.opus_mt(size, from, to)
    }

    fn has_opus_files(&self, pair: &OpusPair) -> bool {
        let dir = self.root.join(pair.folder());
        OPUS_FILES.iter().all(|f| dir.join(f).is_file())
    }

    /// Why an Opus-MT model is missing, suggesting only models that exist.
    fn opus_missing(&self, pair: &OpusPair) -> String {
        let catalog = self.catalog();
        let listed = |p: &OpusPair| catalog.find(&Model::OpusMt(p.clone())).is_some();
        let other = OpusPair { size: pair.size.other(), ..pair.clone() };
        // Without a saved list of Opus-MT models, nothing can be ruled out.
        let list_known = catalog.offers().iter().any(|o| matches!(o.model, Model::OpusMt(_)));
        let (name, other_name) = (pair.folder(), other.folder());
        let (from, to) = (&pair.from, &pair.to);
        if listed(pair) || !list_known {
            format!("the Opus-MT model {name} is not installed; run `livecap models add {name}`")
        } else if self.has_opus_files(&other) {
            format!(
                "there is no {} Opus-MT model for {from} into {to}; the {} one, {other_name}, is installed",
                pair.size.name(),
                other.size.name()
            )
        } else if listed(&other) {
            format!(
                "there is no {} Opus-MT model for {from} into {to}; the {} one can be added with `livecap models add {other_name}`",
                pair.size.name(),
                other.size.name()
            )
        } else {
            format!("no Opus-MT model translates {from} into {to}")
        }
    }

    /// TranslateGemma 12B, if it is installed.
    pub fn translategemma(&self) -> Result<GemmaModel> {
        let gguf = self.root.join(GEMMA_DIR).join(GEMMA_FILE);
        if !gguf.is_file() {
            bail!("TranslateGemma is not installed; run `livecap models add translategemma`");
        }
        Ok(GemmaModel { gguf })
    }

    /// The Supertonic voice, if it is installed.
    pub fn supertonic(&self) -> Result<SupertonicModel> {
        let dir = self.root.join(SUPERTONIC_DIR);
        if !SUPERTONIC_FILES.iter().all(|f| dir.join(f).is_file()) {
            bail!("the Supertonic voice is not installed; run `livecap models add supertonic`");
        }
        Ok(SupertonicModel { dir })
    }

    /// A Piper voice, if it is installed. It keeps the voice's terms.
    pub fn piper<P: Permission>(&self, voice: &'static PiperVoice<P>) -> Result<PiperModel<P>> {
        let model = PiperModel { dir: self.root.join(voice.info.folder()), voice };
        let missing: Vec<_> = model.files().filter(|f| !f.exists()).collect();
        if !missing.is_empty() {
            let list = missing.iter().map(|m| format!("  {}", m.display())).collect::<Vec<_>>().join("\n");
            bail!("the voice {} is not installed; run `livecap models add piper-{}`.\n{list}", voice.info.id, voice.info.id);
        }
        Ok(model)
    }

    pub fn is_installed(&self, model: &Model) -> bool {
        match model {
            Model::Speech => self.speech().is_ok(),
            Model::Whisper(size) => self.whisper(*size).is_ok(),
            Model::Gemma => self.translategemma().is_ok(),
            Model::OpusMt(p) => self.opus_mt(p.size, &p.from, &p.to).is_ok(),
            Model::Supertonic => self.supertonic().is_ok(),
            Model::Piper(id) => match id.entry() {
                PiperEntry::AnyUse(v) => self.piper(v).is_ok(),
                PiperEntry::WithRules(v) => self.piper(v).is_ok(),
                PiperEntry::NonCommercial(v) => self.piper(v).is_ok(),
            },
        }
    }

    /// Every installed model, found by looking in the folder.
    pub fn installed_models(&self) -> Vec<Model> {
        let mut models: Vec<Model> = fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
            // Piper voices unpack into vits-piper-<voice>, and are named piper-<voice>.
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                name.strip_prefix("vits-").unwrap_or(&name).parse::<Model>().ok()
            })
            .chain([Model::Speech, Model::Gemma, Model::Supertonic])
            .filter(|m| self.is_installed(m))
            .collect();
        models.sort();
        models.dedup();
        models
    }

    /// The models that can be downloaded, as of the last [`Self::refresh_catalog`].
    /// Needs no network: without a saved list, only the fixed models are offered.
    pub fn catalog(&self) -> Catalog {
        fs::read_to_string(self.root.join(CATALOG_FILE))
            .ok()
            .and_then(|json| Catalog::with_opus_mt(&json).ok())
            .unwrap_or_else(Catalog::fixed)
    }

    /// Downloads the published list of models and saves it for [`Self::catalog`].
    ///
    /// The list is read at the repo's latest commit, and the commit is saved
    /// with it, so each model's files later come from that same commit: a
    /// model republished since then cannot have a digest the list does not
    /// match.
    pub fn refresh_catalog(&self) -> Result<Catalog> {
        let repo = catalog::OPUS_REPO;
        let info: serde_json::Value =
            serde_json::from_str(&download::text(&format!("https://huggingface.co/api/models/{repo}/revision/main"))?)
                .context("could not read the model list's latest commit")?;
        let commit = info["sha"].as_str().filter(|c| catalog::is_commit(c)).context("the model list's latest commit is missing")?;
        let mut json: serde_json::Value =
            serde_json::from_str(&download::text(&format!("https://huggingface.co/{repo}/resolve/{commit}/{CATALOG_FILE}"))?)
                .context("could not read the model list")?;
        json.as_object_mut().context("the model list is not a JSON object")?.insert("commit".into(), commit.into());
        let json = serde_json::to_string(&json)?;
        let catalog = Catalog::with_opus_mt(&json)?;
        fs::create_dir_all(&self.root).with_context(|| format!("could not create {}", self.root.display()))?;
        fs::write(self.root.join(CATALOG_FILE), json)?;
        Ok(catalog)
    }

    /// Downloads and checks a model, replacing any copy already there. Setting
    /// `cancel` stops it with [`Cancelled`]; what was downloaded is kept, and
    /// installing again continues from there.
    pub fn install(&self, offer: &Offer, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<()> {
        download::install(&self.root, offer, cancel, progress)
    }

    /// Deletes a model, and any unfinished download of it.
    /// Not while another livecap downloads it. Its lock file goes too, so
    /// that `.staging` is left empty and removed.
    pub fn remove(&self, model: &Model) -> Result<()> {
        let name = model.to_string();
        let staging = download::staging(&self.root, &name);
        let lock = match staging.parent().is_some_and(Path::is_dir) {
            true => Some(download::lock(&self.root, &name, "being downloaded: cancel that first")?),
            false => None,
        };
        for entry in model.entries() {
            download::remove(&self.root.join(entry))?;
        }
        download::remove(&staging)?;
        if let Some(lock) = lock {
            // Deleted while held, so no other livecap starts on it meanwhile.
            let _ = fs::remove_file(download::lock_path(&self.root, &name));
            drop(lock);
        }
        let _ = staging.parent().map(fs::remove_dir);
        Ok(())
    }
}

/// An installed Piper voice, under the terms `P`.
pub struct PiperModel<P: Permission> {
    dir: PathBuf,
    voice: &'static PiperVoice<P>,
}

impl<P: Permission> PiperModel<P> {
    fn files(&self) -> impl Iterator<Item = PathBuf> {
        [self.onnx(), self.onnx_json(), self.tokens(), self.espeak_data()].into_iter()
    }

    pub fn onnx(&self) -> PathBuf {
        self.dir.join(format!("{}.onnx", self.voice.info.id))
    }

    /// Piper's settings for the voice, including its espeak-ng voice.
    pub fn onnx_json(&self) -> PathBuf {
        self.dir.join(format!("{}.onnx.json", self.voice.info.id))
    }

    pub fn tokens(&self) -> PathBuf {
        self.dir.join("tokens.txt")
    }

    /// espeak-ng's pronunciation data, which comes with each voice.
    pub fn espeak_data(&self) -> PathBuf {
        self.dir.join("espeak-ng-data")
    }
}

impl SpeechModels {
    fn files(&self) -> Vec<&Path> {
        let mut files = vec![self.vad.as_path()];
        match &self.recognizer {
            RecognizerFiles::Parakeet(p) => files.extend([&p.encoder, &p.decoder, &p.joiner, &p.tokens].map(PathBuf::as_path)),
            RecognizerFiles::Whisper(_, w) => files.extend([&w.encoder, &w.decoder, &w.tokens].map(PathBuf::as_path)),
        }
        files
    }

    /// Itself, if every file is on disk; `model` names it for `models add`.
    fn checked(self, model: &str) -> Result<Self> {
        let missing: Vec<_> = self.files().into_iter().filter(|f| !f.is_file()).collect();
        if !missing.is_empty() {
            let list = missing.iter().map(|m| format!("  {}", m.display())).collect::<Vec<_>>().join("\n");
            bail!("{model} is not installed; run `livecap models add {model}`.\n{list}");
        }
        Ok(self)
    }

    /// Silero VAD.
    pub fn vad(&self) -> &Path {
        &self.vad
    }

    pub fn recognizer(&self) -> &RecognizerFiles {
        &self.recognizer
    }
}

impl Parakeet {
    pub fn encoder(&self) -> &Path {
        &self.encoder
    }

    pub fn decoder(&self) -> &Path {
        &self.decoder
    }

    pub fn joiner(&self) -> &Path {
        &self.joiner
    }

    pub fn tokens(&self) -> &Path {
        &self.tokens
    }
}

impl GemmaModel {
    pub fn gguf(&self) -> &Path {
        &self.gguf
    }
}

impl OpusMtModel {
    /// The folder CTranslate2 loads.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn source_spm(&self) -> PathBuf {
        self.dir.join("source.spm")
    }

    pub fn target_spm(&self) -> PathBuf {
        self.dir.join("target.spm")
    }

    pub fn shared_vocabulary(&self) -> PathBuf {
        self.dir.join("shared_vocabulary.json")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model folder in the temp folder, removed when dropped.
    struct Scratch {
        store: ModelStore,
    }

    impl Scratch {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!("livecap-store-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();
            Self { store: ModelStore::new(Some(root)).unwrap() }
        }

        fn root(&self) -> &Path {
            self.store.root()
        }

        /// Saves a list of published Opus-MT models, as `refresh_catalog` would.
        fn publish(&self, pairs: &[&str]) {
            let file = |n: &str| format!(r#"{{"name": "{n}", "bytes": 10, "sha256": "{}"}}"#, "ab".repeat(32));
            let files = OPUS_FILES.map(file).join(",");
            let models: Vec<String> = pairs
                .iter()
                .map(|name| {
                    let Ok(Model::OpusMt(p)) = name.parse() else { panic!("{name} is not an Opus-MT model") };
                    format!(r#"{{"size": "{}", "from": "{}", "to": "{}", "files": [{files}]}}"#, p.size.name(), p.from, p.to)
                })
                .collect();
            fs::write(self.root().join(CATALOG_FILE), format!(r#"{{"format": 1, "models": [{}]}}"#, models.join(","))).unwrap();
        }

        /// Writes an Opus-MT model's files, or all but the last.
        fn install_opus(&self, name: &str, complete: bool) {
            let dir = self.root().join(name);
            fs::create_dir_all(&dir).unwrap();
            let files = if complete { &OPUS_FILES[..] } else { &OPUS_FILES[..OPUS_FILES.len() - 1] };
            for f in files {
                fs::write(dir.join(f), b"").unwrap();
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.root());
        }
    }

    fn lang(code: &str) -> Lang {
        code.parse().unwrap()
    }

    fn error(result: Result<OpusMtModel>) -> String {
        match result {
            Ok(m) => panic!("{} was found", m.dir().display()),
            Err(e) => e.to_string(),
        }
    }

    /// Most pairs have no big model: asking for big then uses base.
    #[test]
    fn opus_mt_falls_back_to_the_size_that_exists() {
        let s = Scratch::new("fallback");
        s.publish(&["opus-mt-en-af"]);
        s.install_opus("opus-mt-en-af", true);
        let model = s.store.opus_mt_preferring(OpusSize::Big, &lang("en"), &lang("af")).unwrap();
        assert_eq!(model.dir(), s.root().join("opus-mt-en-af"));
        // Asked for by size, it is not there, and the message says which one is.
        let e = error(s.store.opus_mt(OpusSize::Big, &lang("en"), &lang("af")));
        assert!(e.contains("there is no big Opus-MT model") && e.contains("opus-mt-en-af, is installed"), "{e}");
    }

    /// A size that is published but not installed is reported, not swapped.
    #[test]
    fn opus_mt_keeps_a_published_size_that_is_missing() {
        let s = Scratch::new("published");
        s.publish(&["opus-mt-en-es", "opus-mt-tc-big-en-es"]);
        s.install_opus("opus-mt-en-es", true);
        let e = error(s.store.opus_mt_preferring(OpusSize::Big, &lang("en"), &lang("es")));
        assert!(e.contains("livecap models add opus-mt-tc-big-en-es"), "{e}");
    }

    /// Without a saved list nothing can be ruled out, so nothing is swapped.
    #[test]
    fn opus_mt_without_a_list_does_not_guess() {
        let s = Scratch::new("unlisted");
        s.install_opus("opus-mt-en-af", true);
        let e = error(s.store.opus_mt_preferring(OpusSize::Big, &lang("en"), &lang("af")));
        assert!(e.contains("opus-mt-tc-big-en-af is not installed"), "{e}");
    }

    #[test]
    fn missing_opus_models_suggest_only_what_exists() {
        let s = Scratch::new("missing");
        s.publish(&["opus-mt-en-de"]);
        let e = error(s.store.opus_mt(OpusSize::Big, &lang("en"), &lang("de")));
        assert!(e.contains("the base one can be added with `livecap models add opus-mt-en-de`"), "{e}");
        let e = error(s.store.opus_mt(OpusSize::Base, &lang("en"), &lang("de")));
        assert!(e.contains("run `livecap models add opus-mt-en-de`"), "{e}");
        let e = error(s.store.opus_mt(OpusSize::Base, &lang("en"), &lang("af")));
        assert_eq!(e, "no Opus-MT model translates en into af");
    }

    /// Only complete models count; other folders are ignored.
    #[test]
    fn installed_models_are_found_by_their_files() {
        let s = Scratch::new("installed");
        assert!(s.store.installed_models().is_empty());
        s.install_opus("opus-mt-en-fr", true);
        s.install_opus("opus-mt-tc-big-en-de", true);
        s.install_opus("opus-mt-en-it", false);
        fs::create_dir_all(s.root().join("not-a-model")).unwrap();
        fs::create_dir_all(s.root().join(GEMMA_DIR)).unwrap();
        fs::write(s.root().join(GEMMA_DIR).join(GEMMA_FILE), b"").unwrap();
        let mut expected: Vec<Model> = ["opus-mt-en-fr", "opus-mt-tc-big-en-de", "translategemma"].map(|n| n.parse().unwrap()).into();
        expected.sort();
        assert_eq!(s.store.installed_models(), expected);
        assert!(!s.store.is_installed(&"opus-mt-en-it".parse().unwrap()));
    }

    /// Removing a model also clears its unfinished download and the staging
    /// folder around it.
    #[test]
    fn removing_a_model_leaves_nothing_behind() {
        let s = Scratch::new("remove");
        let model: Model = "opus-mt-en-fr".parse().unwrap();
        s.install_opus("opus-mt-en-fr", true);
        let staging = download::staging(s.root(), &model.to_string());
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("model.bin"), b"half").unwrap();
        s.store.remove(&model).unwrap();
        assert!(!s.store.is_installed(&model));
        assert!(!s.root().join("opus-mt-en-fr").exists());
        assert!(!staging.parent().unwrap().exists(), "the staging folder is left");
        // Removing what is not there is not an error.
        s.store.remove(&model).unwrap();
    }

    #[test]
    fn a_saved_list_that_does_not_read_gives_the_fixed_models() {
        let s = Scratch::new("catalog");
        fs::write(s.root().join(CATALOG_FILE), "not json").unwrap();
        let names: Vec<String> = s.store.catalog().offers().iter().map(|o| o.model.to_string()).collect();
        let fixed: Vec<String> = Catalog::fixed().offers().iter().map(|o| o.model.to_string()).collect();
        assert_eq!(names, fixed);
    }
}
