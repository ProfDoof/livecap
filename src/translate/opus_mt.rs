//! Opus-MT (Helsinki-NLP Marian models) run by CTranslate2. One model per
//! language pair, converted to int8 by `livecap fetch-translation`.

use anyhow::{Context, Result};
use ct2rs::tokenizers::sentencepiece::Tokenizer;
use ct2rs::{ComputeType, Config, TranslationOptions};

use super::Translator;
use crate::caption::Text;
use crate::models::OpusMtModel;

pub struct OpusMt {
    translator: ct2rs::Translator<Tokenizer>,
    options: TranslationOptions<String, String>,
}

impl OpusMt {
    /// Loads a model. Taking [`OpusMtModel`] means its files are known to exist.
    pub fn open(model: &OpusMtModel, threads: usize) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(&model.source_spm, &model.target_spm)
            .context("could not load the Opus-MT tokenizer")?;
        let config = Config {
            compute_type: ComputeType::INT8,
            num_threads_per_replica: threads,
            ..Config::default()
        };
        let translator = ct2rs::Translator::with_tokenizer(&model.dir, tokenizer, &config)
            .with_context(|| format!("could not load {}", model.dir.display()))?;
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
