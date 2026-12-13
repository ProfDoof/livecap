//! Finding and downloading model files.
//!
//! [`Installed`] can only be obtained by checking that every file is on disk,
//! so code that loads models never has to handle a missing path.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::translate::Lang;

const RELEASES: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models";
const PARAKEET_DIR: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
const SILERO_FILE: &str = "silero_vad.onnx";
const GEMMA_DIR: &str = "translategemma-12b-it";
const GEMMA_FILE: &str = "translategemma-12b-it.Q5_K_M.gguf";
/// Q5_K_M: close to full quality at 8.4 GB, so it fits a 12 GB GPU with room to spare.
const GEMMA_URL: &str =
    "https://huggingface.co/mradermacher/translategemma-12b-it-GGUF/resolve/main/translategemma-12b-it.Q5_K_M.gguf";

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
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

    fn flag(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Big => "big",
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
    fn opus_mt_dir(&self, size: OpusSize, from: &Lang, to: &Lang) -> PathBuf {
        self.root.join(format!("{}-{from}-{to}", size.prefix()))
    }

    /// The converted Opus-MT model for `from` to `to`, if it is installed.
    pub fn opus_mt(&self, size: OpusSize, from: &Lang, to: &Lang) -> Result<OpusMtModel> {
        let dir = self.opus_mt_dir(size, from, to);
        let model = OpusMtModel { source_spm: dir.join("source.spm"), target_spm: dir.join("target.spm"), dir };
        let complete = [model.dir.join("model.bin"), model.source_spm.clone(), model.target_spm.clone()]
            .iter()
            .all(|f| f.is_file());
        if !complete {
            bail!(
                "no {} Opus-MT model for {from} to {to}; run `livecap fetch-translation --opus-size {} --from {from} --to {to}`",
                size.flag(),
                size.flag()
            );
        }
        Ok(model)
    }

    /// Downloads Helsinki-NLP's Opus-MT model for the pair and converts it to int8 with
    /// CTranslate2's official converter. The converter is Python; uv runs it in a
    /// throwaway environment, so nothing is installed system-wide.
    pub fn fetch_opus_mt(&self, size: OpusSize, from: &Lang, to: &Lang) -> Result<OpusMtModel> {
        let dir = self.opus_mt_dir(size, from, to);
        let name = format!("Helsinki-NLP/{}-{from}-{to}", size.prefix());
        let status = std::process::Command::new("uvx")
            .args(["--python", "3.12", "--from", "ctranslate2"])
            .args(["--with", "transformers", "--with", "torch", "--with", "sentencepiece", "--with", "sacremoses"])
            .arg("ct2-transformers-converter")
            .args(["--model", &name])
            .arg("--output_dir")
            .arg(&dir)
            .args(["--quantization", "int8", "--copy_files", "source.spm", "target.spm", "--force"])
            .status()
            .context("could not run uvx; install uv from https://docs.astral.sh/uv/")?;
        if !status.success() {
            bail!("conversion failed. {name} may not exist; see https://huggingface.co/Helsinki-NLP");
        }
        self.opus_mt(size, from, to)
    }

    /// TranslateGemma 12B, if it is installed.
    pub fn translategemma(&self) -> Result<GemmaModel> {
        let gguf = self.root.join(GEMMA_DIR).join(GEMMA_FILE);
        if !gguf.is_file() {
            bail!("TranslateGemma is not installed; run `livecap fetch-gemma`");
        }
        Ok(GemmaModel { gguf })
    }

    /// Downloads TranslateGemma 12B (8.4 GB) unless it is already there.
    pub fn fetch_translategemma(&self) -> Result<GemmaModel> {
        let dir = self.root.join(GEMMA_DIR);
        let gguf = dir.join(GEMMA_FILE);
        if !gguf.is_file() {
            fs::create_dir_all(&dir).with_context(|| format!("could not create {}", dir.display()))?;
            let tmp = gguf.with_extension("part");
            let mut out = fs::File::create(&tmp)?;
            io::copy(&mut download(&agent(), GEMMA_URL)?, &mut out)?;
            fs::rename(&tmp, &gguf)?;
        }
        self.translategemma()
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).build())
        .build()
        .into()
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
            bail!("models are missing; run `livecap fetch-models`.\n{list}");
        }
        Ok(installed)
    }

    /// Downloads whatever is missing, then returns the installed set.
    pub fn fetch(&self) -> Result<Installed> {
        fs::create_dir_all(&self.root).with_context(|| format!("could not create {}", self.root.display()))?;
        let agent = agent();

        let vad = self.root.join(SILERO_FILE);
        if !vad.is_file() {
            let tmp = vad.with_extension("part");
            let mut out = fs::File::create(&tmp)?;
            io::copy(&mut download(&agent, &format!("{RELEASES}/{SILERO_FILE}"))?, &mut out)?;
            fs::rename(&tmp, &vad)?;
        }

        let parakeet = self.root.join(PARAKEET_DIR);
        if !parakeet.is_dir() {
            // Unpack into a scratch folder and rename, so an interrupted download
            // never leaves a half-written model folder that looks installed.
            let staging = self.root.join(".unpacking");
            let _ = fs::remove_dir_all(&staging);
            fs::create_dir_all(&staging)?;
            let body = download(&agent, &format!("{RELEASES}/{PARAKEET_DIR}.tar.bz2"))?;
            tar::Archive::new(bzip2::read::BzDecoder::new(body))
                .unpack(&staging)
                .context("could not unpack the Parakeet archive")?;
            fs::rename(staging.join(PARAKEET_DIR), &parakeet)?;
            let _ = fs::remove_dir_all(&staging);
        }

        self.installed()
    }
}

impl Installed {
    fn files(&self) -> impl Iterator<Item = &Path> {
        let p = &self.parakeet;
        [&self.vad, &p.encoder, &p.decoder, &p.joiner, &p.tokens].into_iter().map(PathBuf::as_path)
    }
}

fn download(agent: &ureq::Agent, url: &str) -> Result<impl Read + use<>> {
    let name = url.rsplit('/').next().unwrap_or(url).to_owned();
    let response = agent.get(url).call().with_context(|| format!("could not download {url}"))?;
    let total = response.body().content_length();
    Ok(Progress { inner: response.into_body().into_reader(), name, read: 0, total, last_pct: None })
}

/// Prints download progress to stderr as bytes are read.
struct Progress<R> {
    inner: R,
    name: String,
    read: u64,
    total: Option<u64>,
    last_pct: Option<u64>,
}

impl<R: Read> Read for Progress<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read += n as u64;
        if let Some(total) = self.total.filter(|&t| t > 0) {
            let pct = self.read * 100 / total;
            if self.last_pct != Some(pct) {
                self.last_pct = Some(pct);
                eprint!("\r{}: {pct}% of {} MB", self.name, total / 1_000_000);
                if n == 0 || pct == 100 {
                    eprintln!();
                }
            }
        }
        Ok(n)
    }
}
