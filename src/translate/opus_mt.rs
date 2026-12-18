//! Opus-MT (Helsinki-NLP Marian models) run by CTranslate2. One model per
//! language pair, converted to int8 for CTranslate2 (`livecap models add`).

use std::num::NonZeroU16;
use std::fs;

use anyhow::{Context, Result, bail};
use ct2rs::tokenizers::sentencepiece::Tokenizer as SentencePiece;
use ct2rs::{ComputeType, Config, TranslationOptions};

use super::{Lang, Translator};
use crate::caption::Text;
use crate::models::OpusMtModel;
use crate::narrow_path::narrow_safe;

/// For a model that writes several languages or scripts, the vocabulary token
/// that picks one, by target language code. tools/publish_opus_mt.py keeps a
/// copy of this table, to publish only the models livecap can steer.
const TARGET_TOKENS: [(&str, &str); 8] = [
    ("ar", ">>ara<<"),
    ("bg", ">>bul<<"),
    ("et", ">>est<<"),
    ("lv", ">>lav<<"),
    ("pt", ">>por<<"),
    ("ro", ">>ron<<"),
    ("vi", ">>vie<<"),
    ("zh", ">>cmn_Hans<<"),
];

pub struct OpusMt {
    translator: ct2rs::Translator<Steered>,
    options: TranslationOptions<String, String>,
}

/// SentencePiece, with the target-language token first when the model needs one.
struct Steered {
    pieces: SentencePiece,
    target: Option<String>,
}

impl ct2rs::Tokenizer for Steered {
    fn encode(&self, input: &str) -> Result<Vec<String>> {
        let tokens = self.pieces.encode(input)?;
        Ok(self.target.iter().cloned().chain(tokens).collect())
    }

    fn decode(&self, tokens: Vec<String>) -> Result<String> {
        self.pieces.decode(tokens)
    }
}

/// The token to start each sentence with, if the model writes more than one
/// language: those have tokens such as `>>por<<` in their vocabulary.
fn target_token(model: &OpusMtModel, to: &Lang) -> Result<Option<String>> {
    let path = model.shared_vocabulary();
    let vocab: Vec<String> = serde_json::from_str(&fs::read_to_string(&path)?)
        .with_context(|| format!("could not read {}", path.display()))?;
    let is_target = |t: &String| t.starts_with(">>") && t.ends_with("<<");
    if !vocab.iter().any(is_target) {
        return Ok(None);
    }
    let token = TARGET_TOKENS.iter().find(|(lang, _)| *lang == to.as_str()).map(|(_, token)| *token);
    match token {
        Some(token) if vocab.iter().any(|t| t == token) => Ok(Some(token.to_owned())),
        _ => bail!("{} writes several languages, and livecap does not know which token picks {to}", model.dir().display()),
    }
}

impl OpusMt {
    /// Loads a model. Taking [`OpusMtModel`] means its files are known to exist.
    pub fn open(model: &OpusMtModel, to: &Lang, threads: NonZeroU16) -> Result<Self> {
        let pieces = SentencePiece::from_file(narrow_safe(&model.source_spm()), narrow_safe(&model.target_spm()))
            .context("could not load the Opus-MT tokenizer")?;
        let tokenizer = Steered { pieces, target: target_token(model, to)? };
        let config = Config {
            compute_type: ComputeType::INT8,
            num_threads_per_replica: usize::from(threads.get()),
            ..Config::default()
        };
        let translator = ct2rs::Translator::with_tokenizer(narrow_safe(model.dir()), tokenizer, &config)
            .with_context(|| format!("could not load {}", model.dir().display()))?;
        let options = TranslationOptions {
            // Greedy search: about twice as fast as a beam, nearly as good for one sentence.
            beam_size: 1,
            max_decoding_length: 256,
            ..TranslationOptions::default()
        };
        Ok(Self { translator, options })
    }
}

impl Translator for OpusMt {
    fn translate(&mut self, text: &Text) -> Result<Option<Text>> {
        let results = self.translator.translate_batch(&[text.as_str()], &self.options, None)?;
        Ok(results.first().and_then(|(out, _)| Text::new(out)))
    }
}
