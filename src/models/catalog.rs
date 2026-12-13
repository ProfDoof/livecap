//! What can be downloaded: the fixed models, and the Opus-MT models listed in
//! the published catalog.json.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{Result, bail};
use serde::Deserialize;

use super::{GEMMA_DIR, GEMMA_FILE, OPUS_FILES, OpusSize, PARAKEET_DIR, SILERO_FILE};
use crate::translate::Lang;

/// The Hugging Face repo of Opus-MT models converted for CTranslate2, filled
/// by tools/publish_opus_mt.py.
pub(super) const OPUS_REPO: &str = "ProfDoof101/livecap-opus-mt-ct2";
const SHERPA_RELEASES: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models";

/// Something that is downloaded and removed as a unit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Model {
    /// Speech recognition (Parakeet) and voice detection (Silero). Captions need it.
    Speech,
    /// TranslateGemma 12B, the GPU translator.
    Gemma,
    /// One Opus-MT translation model.
    OpusMt(OpusPair),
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
            Self::Gemma => vec![GEMMA_DIR.into()],
            Self::OpusMt(pair) => vec![pair.folder()],
        }
    }
}

/// The names used on the command line: `speech`, `translategemma`, and an
/// Opus-MT folder name such as `opus-mt-en-fr` or `opus-mt-tc-big-en-fr`.
impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Speech => f.write_str("speech"),
            Self::Gemma => f.write_str("translategemma"),
            Self::OpusMt(pair) => f.write_str(&pair.folder()),
        }
    }
}

impl FromStr for Model {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "speech" => return Ok(Self::Speech),
            "translategemma" => return Ok(Self::Gemma),
            _ => {}
        }
        // The longer prefix first: "opus-mt-" also starts "opus-mt-tc-big-".
        let sized = [OpusSize::Big, OpusSize::Base]
            .into_iter()
            .find_map(|size| Some((size, s.strip_prefix(size.prefix())?.strip_prefix('-')?)));
        let invalid = || format!("{s:?} is not a model: use speech, translategemma, or a name such as opus-mt-tc-big-en-fr");
        let (size, pair) = sized.ok_or_else(invalid)?;
        // Opus-MT names use plain codes, without the subtags a Lang allows.
        let [from, to] = pair.split('-').collect::<Vec<_>>()[..] else { return Err(invalid()) };
        Ok(Self::OpusMt(OpusPair { from: from.parse()?, to: to.parse()?, size }))
    }
}

/// A SHA-256 digest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Sha256(pub [u8; 32]);

impl Sha256 {
    /// From 64 lowercase hex digits; for digests written in this file, where
    /// a typo fails the build.
    const fn hex(s: &str) -> Self {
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
    fn new(model: Model, parts: Vec<Part>) -> Self {
        Self { model, bytes: parts.iter().map(|p| p.bytes).sum(), parts }
    }

    fn speech() -> Self {
        Self::new(
            Model::Speech,
            vec![
                Part {
                    url: format!("{SHERPA_RELEASES}/{SILERO_FILE}"),
                    bytes: 643_854,
                    sha256: Sha256::hex("9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
                    unpack: Unpack::File(SILERO_FILE.into()),
                },
                Part {
                    url: format!("{SHERPA_RELEASES}/{PARAKEET_DIR}.tar.bz2"),
                    bytes: 487_211_443,
                    sha256: Sha256::hex("1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9"),
                    unpack: Unpack::TarBz2,
                },
            ],
        )
    }

    fn gemma() -> Self {
        // Q5_K_M: close to full quality at 8.4 GB, so it fits a 12 GB GPU with room to spare.
        Self::new(
            Model::Gemma,
            vec![Part {
                url: format!("https://huggingface.co/mradermacher/translategemma-12b-it-GGUF/resolve/main/{GEMMA_FILE}"),
                bytes: 8_445_052_672,
                sha256: Sha256::hex("be458d9ab099e0f418bc5687c5e97cf1555c3d32a012a196744db917656becbc"),
                unpack: Unpack::File(PathBuf::from(GEMMA_DIR).join(GEMMA_FILE)),
            }],
        )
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
    fn offer(self) -> Option<Offer> {
        let size = match self.size.as_str() {
            "base" => OpusSize::Base,
            "big" => OpusSize::Big,
            _ => return None,
        };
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
                    url: format!("https://huggingface.co/{OPUS_REPO}/resolve/main/{folder}/{name}"),
                    bytes: file.bytes,
                    sha256: Sha256::parse(&file.sha256)?,
                    unpack: Unpack::File(PathBuf::from(&folder).join(name)),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Offer::new(Model::OpusMt(pair), parts))
    }
}

impl Catalog {
    /// Only the models whose sources are fixed: speech and TranslateGemma.
    pub(super) fn fixed() -> Self {
        Self { offers: vec![Offer::speech(), Offer::gemma()] }
    }

    /// The fixed models and the Opus-MT models in a published catalog.json.
    /// Malformed entries are left out.
    pub(super) fn with_opus_mt(json: &str) -> Result<Self> {
        let raw: RawCatalog = serde_json::from_str(json)?;
        if raw.format != 1 {
            bail!("the model list is in a newer format ({}); update livecap", raw.format);
        }
        let mut catalog = Self::fixed();
        let mut opus: Vec<Offer> = raw.models.into_iter().filter_map(RawOpus::offer).collect();
        opus.sort_by(|a, b| a.model.cmp(&b.model));
        catalog.offers.extend(opus);
        Ok(catalog)
    }

    /// Speech first, then TranslateGemma, then Opus-MT by language pair.
    pub fn offers(&self) -> &[Offer] {
        &self.offers
    }

    pub fn find(&self, model: &Model) -> Option<&Offer> {
        self.offers.iter().find(|o| &o.model == model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names_round_trip() {
        for name in ["speech", "translategemma", "opus-mt-en-fr", "opus-mt-tc-big-fr-en"] {
            assert_eq!(name.parse::<Model>().unwrap().to_string(), name);
        }
        let big: Model = "opus-mt-tc-big-en-fr".parse().unwrap();
        assert!(matches!(big, Model::OpusMt(OpusPair { size: OpusSize::Big, .. })));
        for bad in ["opus-mt-en", "opus-mt-tc-big-", "whisper", "opus-mt-en-fr-de", "opus-mt-en-f r"] {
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
                {{"size": "base", "from": "en", "to": "it", "files": [{}]}}
            ]}}"#,
            good.join(","),
            renamed.join(","),
            good.join(","),
            good[1..].join(","),
        );
        let catalog = Catalog::with_opus_mt(&json).unwrap();
        let names: Vec<_> = catalog.offers().iter().map(|o| o.model.to_string()).collect();
        assert_eq!(names, ["speech", "translategemma", "opus-mt-tc-big-en-fr"]);
        let fr = &catalog.offers()[2];
        assert_eq!(fr.bytes, 50);
        assert!(fr.parts[0].url.ends_with("/opus-mt-tc-big-en-fr/model.bin"));
    }

    #[test]
    fn newer_catalog_formats_are_refused() {
        assert!(Catalog::with_opus_mt(r#"{"format": 2, "models": []}"#).is_err());
    }
}
