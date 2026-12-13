//! Finding, downloading and removing model files.
//!
//! Code that loads a model gets an [`Installed`], [`OpusMtModel`] or
//! [`GemmaModel`], which can only be made by checking that every file is on
//! disk, so it never has to handle a missing path.
//!
//! What can be downloaded is a [`Catalog`] of [`Offer`]s. Installing one
//! downloads into a staging folder, checks every file's size and SHA-256, and
//! only then moves the model into place, so a model folder is never
//! half-written.

mod catalog;
mod download;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};

pub use catalog::{Catalog, Model, Offer, OpusPair};
pub use download::{Cancelled, Progress};

use crate::translate::Lang;

const PARAKEET_DIR: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
const SILERO_FILE: &str = "silero_vad.onnx";
const GEMMA_DIR: &str = "translategemma-12b-it";
const GEMMA_FILE: &str = "translategemma-12b-it.Q5_K_M.gguf";
/// The files of an Opus-MT model converted for CTranslate2.
const OPUS_FILES: [&str; 5] = ["model.bin", "config.json", "shared_vocabulary.json", "source.spm", "target.spm"];
/// The saved copy of the published Opus-MT list.
const CATALOG_FILE: &str = "catalog.json";

/// A folder holding model files.
pub struct ModelStore {
    root: PathBuf,
}

/// The Parakeet TDT 0.6B v3 transducer (25 European languages), int8.
pub struct Parakeet {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
}

/// Every model the pipeline needs, all known to be on disk.
pub struct Installed {
    pub vad: PathBuf,
    pub parakeet: Parakeet,
}

/// Which Opus-MT model family to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, clap::ValueEnum)]
pub enum OpusSize {
    /// The original Marian models (about 75M parameters): fastest.
    Base,
    /// The newer "tc-big" models (about 230M parameters): better, slower. Fewer pairs exist.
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

}

/// TranslateGemma 12B as a llama.cpp GGUF file, known to be on disk.
pub struct GemmaModel {
    pub gguf: PathBuf,
}

/// An Opus-MT model converted for CTranslate2, known to be on disk.
pub struct OpusMtModel {
    pub dir: PathBuf,
    pub source_spm: PathBuf,
    pub target_spm: PathBuf,
}

impl ModelStore {
    /// The converted Opus-MT model for `from` to `to`, if it is installed.
    pub fn opus_mt(&self, size: OpusSize, from: &Lang, to: &Lang) -> Result<OpusMtModel> {
        let pair = OpusPair { from: from.clone(), to: to.clone(), size };
        let dir = self.root.join(pair.folder());
        if !OPUS_FILES.iter().all(|f| dir.join(f).is_file()) {
            bail!("the Opus-MT model {} is not installed; run `livecap models add {}`", pair.folder(), pair.folder());
        }
        Ok(OpusMtModel { source_spm: dir.join("source.spm"), target_spm: dir.join("target.spm"), dir })
    }

    /// TranslateGemma 12B, if it is installed.
    pub fn translategemma(&self) -> Result<GemmaModel> {
        let gguf = self.root.join(GEMMA_DIR).join(GEMMA_FILE);
        if !gguf.is_file() {
            bail!("TranslateGemma is not installed; run `livecap models add translategemma`");
        }
        Ok(GemmaModel { gguf })
    }

    pub fn is_installed(&self, model: &Model) -> bool {
        match model {
            Model::Speech => self.installed().is_ok(),
            Model::Gemma => self.translategemma().is_ok(),
            Model::OpusMt(p) => self.opus_mt(p.size, &p.from, &p.to).is_ok(),
        }
    }

    /// Every installed model, found by looking in the folder.
    pub fn installed_models(&self) -> Vec<Model> {
        let mut models: Vec<Model> = fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| entry.file_name().to_str()?.parse::<Model>().ok())
            .chain([Model::Speech, Model::Gemma])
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
    pub fn refresh_catalog(&self) -> Result<Catalog> {
        let url = format!("https://huggingface.co/{}/resolve/main/{CATALOG_FILE}", catalog::OPUS_REPO);
        let json = download::text(&url)?;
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
    pub fn remove(&self, model: &Model) -> Result<()> {
        for entry in model.entries() {
            download::remove(&self.root.join(entry))?;
        }
        let staging = download::staging(&self.root, &model.to_string());
        download::remove(&staging)?;
        let _ = staging.parent().map(fs::remove_dir);
        Ok(())
    }
}

impl ModelStore {
    /// `dir`, or the platform's data folder (`~/Library/Application Support/livecap/models`,
    /// `%APPDATA%\livecap\data\models`).
    pub fn new(dir: Option<PathBuf>) -> Result<Self> {
        let root = match dir {
            Some(dir) => dir,
            None => directories::ProjectDirs::from("", "", "livecap")
                .context("could not find a data folder for this user")?
                .data_dir()
                .join("models"),
        };
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The installed models, or a list of what is missing.
    pub fn installed(&self) -> Result<Installed> {
        let p = self.root.join(PARAKEET_DIR);
        let installed = Installed {
            vad: self.root.join(SILERO_FILE),
            parakeet: Parakeet {
                encoder: p.join("encoder.int8.onnx"),
                decoder: p.join("decoder.int8.onnx"),
                joiner: p.join("joiner.int8.onnx"),
                tokens: p.join("tokens.txt"),
            },
        };
        let missing: Vec<_> = installed.files().filter(|f| !f.is_file()).collect();
        if !missing.is_empty() {
            let list = missing.iter().map(|m| format!("  {}", m.display())).collect::<Vec<_>>().join("\n");
            bail!("the speech models are missing; run `livecap models add speech`.\n{list}");
        }
        Ok(installed)
    }
}

impl Installed {
    fn files(&self) -> impl Iterator<Item = &Path> {
        let p = &self.parakeet;
        [&self.vad, &p.encoder, &p.decoder, &p.joiner, &p.tokens].into_iter().map(PathBuf::as_path)
    }
}
