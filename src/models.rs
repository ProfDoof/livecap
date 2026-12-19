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
    parakeet: Parakeet,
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
            parakeet: Parakeet {
                encoder: p.join("encoder.int8.onnx"),
                decoder: p.join("decoder.int8.onnx"),
                joiner: p.join("joiner.int8.onnx"),
                tokens: p.join("tokens.txt"),
            },
        };
        let missing: Vec<_> = speech.files().filter(|f| !f.is_file()).collect();
        if !missing.is_empty() {
            let list = missing.iter().map(|m| format!("  {}", m.display())).collect::<Vec<_>>().join("\n");
            bail!("the speech models are missing; run `livecap models add speech`.\n{list}");
        }
        Ok(speech)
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
            format!("there is no {} Opus-MT model for {from} into {to}; the {} one, {other_name}, is installed", pair.size.name(), other.size.name())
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
    fn files(&self) -> impl Iterator<Item = &Path> {
        let p = &self.parakeet;
        [&self.vad, &p.encoder, &p.decoder, &p.joiner, &p.tokens].into_iter().map(PathBuf::as_path)
    }

    /// Silero VAD.
    pub fn vad(&self) -> &Path {
        &self.vad
    }

    pub fn parakeet(&self) -> &Parakeet {
        &self.parakeet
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
