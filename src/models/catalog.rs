//! What can be downloaded: the fixed models, and the Opus-MT models listed in
//! the published catalog.json.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{Result, bail};
use serde::Deserialize;

use super::licence::{Licence, Terms, terms_of};
use super::voices::{PiperEntry, PiperId};
use super::{GEMMA_DIR, GEMMA_FILE, OPUS_FILES, OpusSize, PARAKEET_DIR, SILERO_FILE, SUPERTONIC_DIR, WhisperSize};
use crate::translate::Lang;

/// The Hugging Face repo of Opus-MT models converted for CTranslate2, filled
/// by tools/publish_opus_mt.py.
pub(super) const OPUS_REPO: &str = "ProfDoof101/livecap-opus-mt-ct2";
/// Files of sherpa-onnx's GitHub releases that have no copy on Hugging Face
/// from their makers, mirrored there at a fixed commit (Silero and the
/// Piper voices). `tools/voice-catalog -- mirror` fills the mirror.
const MIRROR_FILES: &str = "https://huggingface.co/ProfDoof101/livecap-sherpa-onnx/resolve/8b857082aab7342af57aa7037c004a61f9ebbdb4";
/// Parakeet's files, at a fixed commit. sherpa-onnx replaces its release
/// archives in place (the Parakeet one changed on 2026-12-14), which breaks
/// any pinned SHA-256; a Hugging Face commit never changes. This is the
/// version livecap was tested with, before that change.
const PARAKEET_FILES: &str =
    "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/ed5d745623472f97cfc2e6c2916ee248798fc5a8";
/// The TranslateGemma GGUF repo's commit, for the same reason.
const GEMMA_COMMIT: &str = "41d7c8aa650b26791225ad9d0597e674e680da96";
/// Supertonic 3's files, at a fixed commit of the sherpa-onnx maintainer's
/// copy: the same files as its GitHub release archive, which can be replaced
/// in place.
const SUPERTONIC_FILES: &str =
    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4";

/// Something that is downloaded and removed as a unit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Model {
    /// Speech recognition (Parakeet) and voice detection (Silero). Captions need it.
    Speech,
    /// A Whisper model, with its own voice detection: speech recognition in
    /// about 100 languages, told which one it hears.
    Whisper(WhisperSize),
    /// TranslateGemma 12B, the GPU translator.
    Gemma,
    /// One Opus-MT translation model.
    OpusMt(OpusPair),
    /// Supertonic 3, a voice for 31 languages.
    Supertonic,
    /// One Piper voice.
    Piper(PiperId),
}

/// One Opus-MT model: a language pair in one size.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpusPair {
    pub from: Lang,
    pub to: Lang,
    pub size: OpusSize,
}

impl OpusPair {
    /// The folder name, which is also the name of the Helsinki-NLP model it
    /// was converted from: `opus-mt-tc-big-en-fr`.
    pub fn folder(&self) -> String {
        format!("{}-{}-{}", self.size.prefix(), self.from, self.to)
    }
}

impl Model {
    /// The files and folders it occupies, directly inside the model folder.
    pub(super) fn entries(&self) -> Vec<String> {
        match self {
            Self::Speech => vec![SILERO_FILE.into(), PARAKEET_DIR.into()],
            Self::Whisper(size) => vec![size.dir()],
            Self::Gemma => vec![GEMMA_DIR.into()],
            Self::OpusMt(pair) => vec![pair.folder()],
            Self::Supertonic => vec![SUPERTONIC_DIR.into()],
            Self::Piper(id) => vec![id.entry().info().folder()],
        }
    }
}

/// The names used on the command line: `speech`, `translategemma`,
/// `supertonic`, an Opus-MT folder name such as `opus-mt-en-fr` or
/// `opus-mt-tc-big-en-fr`, and `piper-` with a voice, such as
/// `piper-es_ES-davefx-medium`.
impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // pad, so that widths such as {:<30} line names up.
        let name = match self {
            Self::Speech => "speech".to_owned(),
            Self::Whisper(size) => size.dir(),
            Self::Gemma => "translategemma".to_owned(),
            Self::OpusMt(pair) => pair.folder(),
            Self::Supertonic => "supertonic".to_owned(),
            Self::Piper(id) => format!("piper-{}", id.as_str()),
        };
        f.pad(&name)
    }
}

impl FromStr for Model {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            // Parakeet, by the name `--recognizer` gives it too.
            "speech" | "parakeet" => return Ok(Self::Speech),
            "translategemma" => return Ok(Self::Gemma),
            "supertonic" => return Ok(Self::Supertonic),
            _ => {}
        }
        if let Some(size) = s.strip_prefix("whisper-") {
            let sizes = WhisperSize::ALL.map(|s| format!("whisper-{}", s.name())).join(", ");
            return WhisperSize::from_name(size).map(Self::Whisper).ok_or_else(|| format!("{s:?} is not a Whisper model: use {sizes}"));
        }
        if let Some(voice) = s.strip_prefix("piper-") {
            return PiperEntry::find(voice)
                .map(|v| Self::Piper(v.id()))
                .ok_or_else(|| format!("{voice:?} is not a Piper voice livecap offers; see `livecap models list`"));
        }
        // The longer prefix first: "opus-mt-" also starts "opus-mt-tc-big-".
        let sized =
            [OpusSize::Big, OpusSize::Base].into_iter().find_map(|size| Some((size, s.strip_prefix(size.prefix())?.strip_prefix('-')?)));
        let invalid = || {
            format!(
                "{s:?} is not a model: use speech, whisper-turbo, translategemma, supertonic, a name such as opus-mt-tc-big-en-fr, or piper- and a voice"
            )
        };
        let (size, pair) = sized.ok_or_else(invalid)?;
        // Opus-MT names use plain codes, without the subtags a Lang allows.
        let [from, to] = pair.split('-').collect::<Vec<_>>()[..] else { return Err(invalid()) };
        Ok(Self::OpusMt(OpusPair { from: from.parse()?, to: to.parse()?, size }))
    }
}

/// A SHA-256 digest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Sha256(pub(super) [u8; 32]);

impl Sha256 {
    /// From 64 lowercase hex digits; for digests written in this file, where
    /// a typo fails the build.
    pub(super) const fn hex(s: &str) -> Self {
        match Self::parse(s) {
            Some(sha) => sha,
            None => panic!("not a SHA-256 in lowercase hex"),
        }
    }

    const fn parse(s: &str) -> Option<Self> {
        const fn nibble(c: u8) -> Option<u8> {
            match c {
                b'0'..=b'9' => Some(c - b'0'),
                b'a'..=b'f' => Some(c - b'a' + 10),
                _ => None,
            }
        }
        let b = s.as_bytes();
        if b.len() != 64 {
            return None;
        }
        let mut out = [0; 32];
        let mut i = 0;
        while i < 32 {
            let (Some(hi), Some(lo)) = (nibble(b[2 * i]), nibble(b[2 * i + 1])) else { return None };
            out[i] = hi << 4 | lo;
            i += 1;
        }
        Some(Self(out))
    }
}

impl fmt::Debug for Sha256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// A model that can be downloaded, and how.
#[derive(Clone, Debug)]
pub struct Offer {
    pub model: Model,
    /// Download size.
    pub bytes: u64,
    /// The model's own licence.
    pub licence: Licence,
    /// The licence of the model it was trained from, where that is stricter.
    pub base: Option<Licence>,
    pub(super) parts: Vec<Part>,
}

/// One download, checked against its size and digest.
#[derive(Clone, Debug)]
pub(super) struct Part {
    pub url: String,
    pub bytes: u64,
    pub sha256: Sha256,
    pub unpack: Unpack,
}

#[derive(Clone, Debug)]
pub(super) enum Unpack {
    /// Saved at this path inside the model folder.
    File(PathBuf),
    /// A .tar.bz2 archive, unpacked into the model folder.
    TarBz2,
}

impl Offer {
    fn new(model: Model, licence: Licence, parts: Vec<Part>) -> Self {
        Self { model, bytes: parts.iter().map(|p| p.bytes).sum(), licence, base: None, parts }
    }

    /// What the licences allow.
    pub fn terms(&self) -> Terms {
        terms_of(self.licence, self.base)
    }

    fn piper(voice: PiperEntry) -> Self {
        let info = voice.info();
        Self {
            model: Model::Piper(voice.id()),
            bytes: info.bytes,
            licence: info.licence,
            base: info.base,
            parts: vec![Part {
                // As sherpa-onnx packs them, with espeak-ng-data.
                url: format!("{MIRROR_FILES}/piper/{}.tar.bz2", info.folder()),
                bytes: info.bytes,
                sha256: info.sha256,
                unpack: Unpack::TarBz2,
            }],
        }
    }

    fn speech() -> Self {
        // Parakeet is CC-BY-4.0; Silero VAD is MIT.
        Self::new(
            Model::Speech,
            Licence::CcBy4,
            vec![
                silero(PathBuf::from(SILERO_FILE)),
                parakeet("encoder.int8.onnx", 652_282_294, "1afbe69c1ffdabee94755f42e4daf1d93549131a3da11356bda84fcef0f2c479"),
                parakeet("decoder.int8.onnx", 11_845_274, "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5"),
                parakeet("joiner.int8.onnx", 6_355_277, "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98"),
                parakeet("tokens.txt", 93_939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
            ],
        )
    }

    fn gemma() -> Self {
        // Q5_K_M: close to full quality at 8.4 GB, so it fits a 12 GB GPU with room to spare.
        Self::new(
            Model::Gemma,
            Licence::Gemma,
            vec![Part {
                url: format!("https://huggingface.co/mradermacher/translategemma-12b-it-GGUF/resolve/{GEMMA_COMMIT}/{GEMMA_FILE}"),
                bytes: 8_445_052_672,
                sha256: Sha256::hex("be458d9ab099e0f418bc5687c5e97cf1555c3d32a012a196744db917656becbc"),
                unpack: Unpack::File(PathBuf::from(GEMMA_DIR).join(GEMMA_FILE)),
            }],
        )
    }
}

/// A Whisper model's int8 files, from the sherpa-onnx maintainer's
/// conversion on Hugging Face: the repo, its commit, and each file's size and
/// SHA-256 (encoder, decoder, tokens).
struct WhisperFiles {
    commit: &'static str,
    encoder: (u64, &'static str),
    decoder: (u64, &'static str),
    tokens: (u64, &'static str),
}

/// Every size's tokens.txt: the same 816,730 bytes.
const WHISPER_TOKENS: (u64, &str) = (816_730, "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126");

fn whisper_files(size: WhisperSize) -> WhisperFiles {
    let (commit, encoder, decoder) = match size {
        WhisperSize::Turbo => (
            "2ca6ff69fc878651b770880507669577ac41c2ff",
            (674_716_297, "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b"),
            (361_080_764, "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547"),
        ),
        WhisperSize::Tiny => (
            "65176e2deb88badc814a94058666cadccc29b61c",
            (12_937_772, "d24fb083ae3b1041fc24e97971d60e280c9342201fbb67b0ab428a8b4a51a434"),
            (89_855_401, "d2fece8dd42771f1df975c6c0445770d0c292bf7547c2cae04a6c0cc57540925"),
        ),
        WhisperSize::Base => (
            "bb53ee204431c90d314c1cc08d28d23e5b7927cc",
            (29_120_534, "0b8fb1304b6109976038efff5ace81720e00386f3ff6b54ee8c75291ca0a1e11"),
            (130_672_026, "9759d217388a01b3a4c7c15533201067b48ae819c4daafc8624e64b9409dc02d"),
        ),
        WhisperSize::Small => (
            "8f3c18b358db4d1f2fc1eae49d75cd20989e4309",
            (112_442_483, "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9"),
            (262_226_114, "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee"),
        ),
        WhisperSize::Medium => (
            "8c31d28503847560985df21f90e14f0c736e075e",
            (374_196_283, "1c54582b4d829de0089f6cb63bbbdb3bf7555398bacaf855fbecf1a84dfd193e"),
            (571_059_257, "595d00a338a365a7bfa0ca7f296cabc639583bef770ab6130df90f49a6412747"),
        ),
        WhisperSize::LargeV3 => (
            "2a6507094dd6020d939d78e3f1834a1d06267fca",
            (766_671_985, "d531cf17248acc43e8c09b472a0877055e770877857a5332fc1304b36534ec85"),
            (1_008_265_203, "ebc6bfd88e162a46cb3edee8a7e727e1dcbc65cabecb19e2573695e4d495e1af"),
        ),
    };
    WhisperFiles { commit, encoder, decoder, tokens: WHISPER_TOKENS }
}

impl Offer {
    /// A Whisper model, with Silero VAD in its folder. Whisper's weights are MIT.
    fn whisper(size: WhisperSize) -> Self {
        let files = whisper_files(size);
        let (name, dir) = (size.name(), size.dir());
        let base = format!("https://huggingface.co/csukuangfj/sherpa-onnx-whisper-{name}/resolve/{}", files.commit);
        let part = |file: String, (bytes, sha256): (u64, &str)| Part {
            url: format!("{base}/{file}"),
            bytes,
            sha256: Sha256::hex(sha256),
            unpack: Unpack::File(PathBuf::from(&dir).join(file)),
        };
        Self::new(
            Model::Whisper(size),
            Licence::Mit,
            vec![
                silero(PathBuf::from(&dir).join(SILERO_FILE)),
                part(format!("{name}-encoder.int8.onnx"), files.encoder),
                part(format!("{name}-decoder.int8.onnx"), files.decoder),
                part(format!("{name}-tokens.txt"), files.tokens),
            ],
        )
    }
}

/// Silero VAD from the mirror, saved at `to`: beside Parakeet, or in a
/// Whisper model's folder.
fn silero(to: PathBuf) -> Part {
    Part {
        url: format!("{MIRROR_FILES}/{SILERO_FILE}"),
        bytes: 643_854,
        sha256: Sha256::hex("9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
        unpack: Unpack::File(to),
    }
}

/// One of Parakeet's files, saved in its folder under the same name.
fn parakeet(name: &str, bytes: u64, sha256: &str) -> Part {
    Part {
        url: format!("{PARAKEET_FILES}/{name}"),
        bytes,
        sha256: Sha256::hex(sha256),
        unpack: Unpack::File(PathBuf::from(PARAKEET_DIR).join(name)),
    }
}

impl Offer {
    fn supertonic() -> Self {
        // int8: 13-15x faster than real time on an M5 with 3 steps.
        Self::new(
            Model::Supertonic,
            Licence::OpenRailM,
            vec![
                supertonic("duration_predictor.int8.onnx", 3_700_147, "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db"),
                supertonic("LICENSE", 1_070, "0dfe0d0ba84416fe3879d9a34f4909d8d0137c78d1e95834177b0414ac096fa2"),
                supertonic("README.md", 19_518, "a96c347945f7c8bc1673bea3525b1ac8d36fdde556e1e0a6a186052429caf863"),
                supertonic("text_encoder.int8.onnx", 36_416_150, "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff"),
                supertonic("tts.json", 8_253, "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09"),
                supertonic("unicode_indexer.bin", 262_144, "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30"),
                supertonic("vector_estimator.int8.onnx", 78_400_833, "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd"),
                supertonic("vocoder.int8.onnx", 25_991_073, "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152"),
                supertonic("voice.bin", 517_168, "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8"),
            ],
        )
    }
}

/// One of Supertonic's files, saved in its folder under the same name.
fn supertonic(name: &str, bytes: u64, sha256: &str) -> Part {
    Part {
        url: format!("{SUPERTONIC_FILES}/{name}"),
        bytes,
        sha256: Sha256::hex(sha256),
        unpack: Unpack::File(PathBuf::from(SUPERTONIC_DIR).join(name)),
    }
}

/// Every model that can be downloaded.
#[derive(Clone, Debug)]
pub struct Catalog {
    offers: Vec<Offer>,
}

/// catalog.json, as tools/publish_opus_mt.py writes it.
#[derive(Deserialize)]
struct RawCatalog {
    format: u32,
    /// The repo commit the catalog was read at. Not in the published file:
    /// [`super::ModelStore::refresh_catalog`] adds it to the saved copy, so
    /// files come from the same commit as their digests. Copies saved before
    /// that have none and use `main`.
    #[serde(default)]
    commit: Option<String>,
    models: Vec<RawOpus>,
}

#[derive(Deserialize)]
struct RawOpus {
    size: String,
    from: String,
    to: String,
    files: Vec<RawFile>,
}

#[derive(Deserialize)]
struct RawFile {
    name: String,
    bytes: u64,
    sha256: String,
}

impl RawOpus {
    /// The offer, if the entry is well formed: a known size, valid language
    /// codes, and exactly the files a model needs, each with a digest. File
    /// names come only from [`OPUS_FILES`], never from the download.
    fn offer(self, revision: &str) -> Option<Offer> {
        let size = match self.size.as_str() {
            "base" => OpusSize::Base,
            "big" => OpusSize::Big,
            _ => return None,
        };
        // A code with a subtag, such as pt-BR, would make a name
        // (opus-mt-en-pt-BR) the model name parser cannot split.
        if self.from.contains('-') || self.to.contains('-') {
            return None;
        }
        let pair = OpusPair { from: self.from.parse().ok()?, to: self.to.parse().ok()?, size };
        let folder = pair.folder();
        if self.files.len() != OPUS_FILES.len() {
            return None;
        }
        let parts = OPUS_FILES
            .iter()
            .map(|&name| {
                let file = self.files.iter().find(|f| f.name == name)?;
                Some(Part {
                    url: format!("https://huggingface.co/{OPUS_REPO}/resolve/{revision}/{folder}/{name}"),
                    bytes: file.bytes,
                    sha256: Sha256::parse(&file.sha256)?,
                    unpack: Unpack::File(PathBuf::from(&folder).join(name)),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        // The Helsinki-NLP models are CC-BY-4.0.
        Some(Offer::new(Model::OpusMt(pair), Licence::CcBy4, parts))
    }
}

impl Catalog {
    /// Only the models whose sources are fixed: speech, TranslateGemma and the voices.
    pub(super) fn fixed() -> Self {
        let mut offers = vec![Offer::speech()];
        offers.extend(WhisperSize::ALL.map(Offer::whisper));
        offers.extend([Offer::gemma(), Offer::supertonic()]);
        offers.extend(PiperEntry::all().iter().map(|v| Offer::piper(*v)));
        Self { offers }
    }

    /// The fixed models and the Opus-MT models in a published catalog.json.
    /// Malformed entries are left out.
    pub(super) fn with_opus_mt(json: &str) -> Result<Self> {
        let raw: RawCatalog = serde_json::from_str(json)?;
        if raw.format != 1 {
            bail!("the model list is in a newer format ({}); update livecap", raw.format);
        }
        let revision = match raw.commit {
            None => "main".to_owned(),
            Some(c) if is_commit(&c) => c,
            Some(c) => bail!("the saved model list names a commit that is not one: {c:?}"),
        };
        let mut catalog = Self::fixed();
        let mut opus: Vec<Offer> = raw.models.into_iter().filter_map(|m| m.offer(&revision)).collect();
        opus.sort_by(|a, b| a.model.cmp(&b.model));
        catalog.offers.extend(opus);
        Ok(catalog)
    }

    /// Speech, TranslateGemma, the voices, then Opus-MT by language pair.
    pub fn offers(&self) -> &[Offer] {
        &self.offers
    }

    pub fn find(&self, model: &Model) -> Option<&Offer> {
        self.offers.iter().find(|o| &o.model == model)
    }

    /// The languages a language pack can be had for: English, and every
    /// language there is an Opus-MT model into from English.
    pub fn pack_languages(&self) -> Vec<Lang> {
        let english = english();
        let mut langs: Vec<Lang> = self
            .offers
            .iter()
            .filter_map(|o| match &o.model {
                Model::OpusMt(pair) if pair.from == english => Some(pair.to.clone()),
                _ => None,
            })
            .collect();
        langs.push(english);
        langs.sort();
        langs.dedup();
        langs
    }

    /// What a language pack downloads, so that captions work from the start:
    /// speech recognition, and Opus-MT between English and `lang` both ways
    /// (big where there is one, base otherwise; into English only from the
    /// languages speech recognition hears). For English, speech alone.
    pub fn language_pack(&self, lang: &Lang) -> Vec<&Offer> {
        let english = english();
        let mut pack: Vec<&Offer> = self.find(&Model::Speech).into_iter().collect();
        if *lang != english {
            pack.extend(self.best_opus(&english, lang));
            pack.extend(self.best_opus(lang, &english));
        }
        pack
    }

    /// The big Opus-MT model from `from` into `to`, or the base one.
    fn best_opus(&self, from: &Lang, to: &Lang) -> Option<&Offer> {
        [OpusSize::Big, OpusSize::Base]
            .into_iter()
            .find_map(|size| self.find(&Model::OpusMt(OpusPair { from: from.clone(), to: to.clone(), size })))
    }
}

/// Whether `s` is a git commit ID, as Hugging Face gives them: 40 lowercase
/// hex digits. It goes into URLs, so nothing else may.
pub(super) fn is_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn english() -> Lang {
    "en".parse().expect("en is a language code")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files a speech recognizer's download writes are the files the
    /// store checks before using it.
    #[test]
    fn recognizer_downloads_land_where_the_store_looks() {
        let models = std::iter::once(Model::Speech).chain(WhisperSize::ALL.map(Model::Whisper));
        for model in models {
            let root = std::env::temp_dir().join(format!("livecap-offer-{}-{model}", std::process::id()));
            let store = super::super::ModelStore::new(Some(root.clone())).unwrap();
            assert!(!store.is_installed(&model), "{model}");
            let offer = Catalog::fixed().find(&model).cloned().unwrap();
            for part in &offer.parts {
                let Unpack::File(path) = &part.unpack else { panic!("{model} is not unpacked from files") };
                let path = root.join(path);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, b"").unwrap();
            }
            assert!(store.is_installed(&model), "{model}");
            std::fs::remove_dir_all(&root).unwrap();
        }
    }

    #[test]
    fn model_names_round_trip() {
        for name in [
            "speech",
            "translategemma",
            "supertonic",
            "opus-mt-en-fr",
            "opus-mt-tc-big-fr-en",
            "piper-es_ES-davefx-medium",
            "whisper-turbo",
            "whisper-large-v3",
        ] {
            assert_eq!(name.parse::<Model>().unwrap().to_string(), name);
        }
        assert_eq!("parakeet".parse::<Model>().unwrap(), Model::Speech);
        let big: Model = "opus-mt-tc-big-en-fr".parse().unwrap();
        assert!(matches!(big, Model::OpusMt(OpusPair { size: OpusSize::Big, .. })));
        for bad in [
            "opus-mt-en",
            "opus-mt-tc-big-",
            "whisper",
            "opus-mt-en-fr-de",
            "opus-mt-en-f r",
            "piper-nobody",
            "voice",
            "whisper-huge",
            "whisper-",
        ] {
            assert!(bad.parse::<Model>().is_err(), "{bad}");
        }
    }

    #[test]
    fn digests_parse_only_from_lowercase_hex() {
        let hex = "00ff".repeat(16);
        assert_eq!(Sha256::parse(&hex).unwrap().0[1], 0xff);
        assert!(Sha256::parse(&hex.to_uppercase()).is_none());
        assert!(Sha256::parse(&hex[2..]).is_none());
    }

    fn file(name: &str) -> String {
        format!(r#"{{"name": "{name}", "bytes": 10, "sha256": "{}"}}"#, "ab".repeat(32))
    }

    #[test]
    fn catalog_keeps_only_well_formed_opus_models() {
        let good: Vec<_> = OPUS_FILES.iter().map(|n| file(n)).collect();
        let mut renamed = good.clone();
        renamed[0] = file("../../evil");
        let json = format!(
            r#"{{"format": 1, "models": [
                {{"size": "big", "from": "en", "to": "fr", "files": [{}]}},
                {{"size": "base", "from": "en", "to": "de", "files": [{}]}},
                {{"size": "huge", "from": "en", "to": "es", "files": [{}]}},
                {{"size": "base", "from": "en", "to": "it", "files": [{}]}},
                {{"size": "base", "from": "en", "to": "pt-BR", "files": [{}]}}
            ]}}"#,
            good.join(","),
            renamed.join(","),
            good.join(","),
            good[1..].join(","),
            good.join(","),
        );
        let catalog = Catalog::with_opus_mt(&json).unwrap();
        let names: Vec<_> = catalog
            .offers()
            .iter()
            .map(|o| o.model.to_string())
            .filter(|n| !n.starts_with("piper-") && !n.starts_with("whisper-"))
            .collect();
        assert_eq!(names, ["speech", "translategemma", "supertonic", "opus-mt-tc-big-en-fr"]);
        let fr = catalog.offers().last().unwrap();
        assert_eq!(fr.bytes, 50);
        assert!(fr.parts[0].url.ends_with("/opus-mt-tc-big-en-fr/model.bin"));
    }

    #[test]
    fn language_packs_hold_speech_and_the_best_opus_models_both_ways() {
        let files: Vec<_> = OPUS_FILES.iter().map(|n| file(n)).collect();
        let entry = |size: &str, from: &str, to: &str| {
            format!(r#"{{"size": "{size}", "from": "{from}", "to": "{to}", "files": [{}]}}"#, files.join(","))
        };
        let json = format!(
            r#"{{"format": 1, "models": [{}]}}"#,
            [
                entry("base", "en", "es"),
                entry("big", "en", "es"),
                entry("base", "es", "en"),
                entry("base", "en", "af"),
                entry("big", "de", "en"),
            ]
            .join(",")
        );
        let catalog = Catalog::with_opus_mt(&json).unwrap();
        let names =
            |lang: &str| -> Vec<String> { catalog.language_pack(&lang.parse().unwrap()).iter().map(|o| o.model.to_string()).collect() };
        assert_eq!(names("es"), ["speech", "opus-mt-tc-big-en-es", "opus-mt-es-en"]);
        // Afrikaans is not heard by speech recognition, so there is no af-en.
        assert_eq!(names("af"), ["speech", "opus-mt-en-af"]);
        assert_eq!(names("en"), ["speech"]);
        let langs: Vec<String> = catalog.pack_languages().iter().map(Lang::to_string).collect();
        // German has only de-en, so it is not offered as a pack.
        assert_eq!(langs, ["af", "en", "es"]);
    }

    #[test]
    fn opus_files_come_from_the_catalogs_commit() {
        let files: Vec<_> = OPUS_FILES.iter().map(|n| file(n)).collect();
        let entry = format!(r#"{{"size": "base", "from": "en", "to": "fr", "files": [{}]}}"#, files.join(","));
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let with = |c: &str| format!(r#"{{"format": 1, "commit": {c}, "models": [{entry}]}}"#);
        let url = |catalog: &Catalog| catalog.find(&"opus-mt-en-fr".parse().unwrap()).unwrap().parts[0].url.clone();
        let pinned = Catalog::with_opus_mt(&with(&format!("{commit:?}"))).unwrap();
        assert!(url(&pinned).contains(&format!("/resolve/{commit}/opus-mt-en-fr/")));
        let unpinned = Catalog::with_opus_mt(&format!(r#"{{"format": 1, "models": [{entry}]}}"#)).unwrap();
        assert!(url(&unpinned).contains("/resolve/main/"));
        assert!(Catalog::with_opus_mt(&with(r#""../evil""#)).is_err());
    }

    #[test]
    fn newer_catalog_formats_are_refused() {
        assert!(Catalog::with_opus_mt(r#"{"format": 2, "models": []}"#).is_err());
    }
}
