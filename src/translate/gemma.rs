//! Google's TranslateGemma 12B, run by llama.cpp on the GPU: Metal on macOS,
//! Vulkan on Windows (which covers AMD cards without ROCm).
//!
//! The model is loaded once and shared by every language; each language gets
//! its own llama.cpp context, so languages translate side by side. The prompt
//! is the official one, and everything before the text to translate is the
//! same every time, so it is processed once when the translator opens and kept
//! in the context's cache. Each translation then only processes the new text.

use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, bail};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use super::gemma_langs::LANGUAGES;
use super::{Answer, GemmaSettings, Lang, Translator};
use crate::caption::Text;
use crate::models::GemmaModel;

/// Prompt, translation and output together must fit in this many tokens. A
/// phrase is at most a few seconds of speech, so this leaves ample room.
const CONTEXT_TOKENS: u32 = 512;

/// The model and llama.cpp itself, shared by every open translator and freed
/// with the last one. (They must not outlive it: freeing GPU memory after
/// llama.cpp's own exit-time cleanup has run aborts the process.)
struct Loaded {
    // Field order is drop order: the model goes before the backend.
    model: LlamaModel,
    backend: LlamaBackend,
}

/// llama.cpp may be initialised only once at a time, so translators opened
/// while one is alive share its model.
static LOADED: Mutex<Weak<Loaded>> = Mutex::new(Weak::new());

fn load(files: &GemmaModel) -> Result<Arc<Loaded>> {
    let mut shared = LOADED.lock().unwrap();
    if let Some(loaded) = shared.upgrade() {
        return Ok(loaded);
    }
    // Silence llama.cpp's and ggml's chatter, including GPU set-up during init.
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let backend = LlamaBackend::init().context("could not start llama.cpp")?;
    // Every layer on the GPU; llama.cpp keeps what does not fit on the CPU.
    let params = LlamaModelParams::default().with_n_gpu_layers(1000);
    let model = LlamaModel::load_from_file(&backend, files.gguf(), &params)
        .with_context(|| format!("could not load {}", files.gguf().display()))?;
    let loaded = Arc::new(Loaded { model, backend });
    *shared = Arc::downgrade(&loaded);
    Ok(loaded)
}

/// A language code TranslateGemma knows, with the name its prompt uses.
struct GemmaLang {
    code: &'static str,
    name: &'static str,
}

impl GemmaLang {
    fn find(lang: &Lang) -> Result<Self> {
        match LANGUAGES.binary_search_by(|(c, _)| c.cmp(&lang.as_str())) {
            Ok(i) => Ok(Self { code: LANGUAGES[i].0, name: LANGUAGES[i].1 }),
            Err(_) => bail!("TranslateGemma does not know the language code {lang}"),
        }
    }
}

pub struct Gemma {
    /// Borrows from `loaded`. Its lifetime is erased so both can live in one
    /// struct; that is sound because it is private, never handed out with the
    /// `'static` lifetime, and declared first, so it is dropped before `loaded`.
    ctx: LlamaContext<'static>,
    loaded: Arc<Loaded>,
    sampler: LlamaSampler,
    /// Tokens of the fixed prompt start, kept in the cache between translations.
    prefix_len: usize,
    /// Tokens that end the user's turn and start the model's.
    suffix: Vec<LlamaToken>,
    answer: Answer,
}

impl Gemma {
    pub fn open(files: &GemmaModel, from: &Lang, to: &Lang, settings: GemmaSettings) -> Result<Self> {
        let (source, target) = (GemmaLang::find(from)?, GemmaLang::find(to)?);
        let loaded = load(files)?;
        let model = &loaded.model;
        let threads = i32::from(settings.threads.get());
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(CONTEXT_TOKENS))
            .with_n_batch(CONTEXT_TOKENS)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let ctx = model.new_context(&loaded.backend, params).context("could not create a llama.cpp context")?;
        // SAFETY: see the `ctx` field. The `Arc` keeps the model at a fixed address
        // for as long as `ctx` exists.
        let mut ctx = unsafe { std::mem::transmute::<LlamaContext<'_>, LlamaContext<'static>>(ctx) };

        // The official TranslateGemma chat template, up to the text itself.
        let (s, sc, t, tc) = (source.name, source.code, target.name, target.code);
        let prefix = format!(
            "<start_of_turn>user\nYou are a professional {s} ({sc}) to {t} ({tc}) translator. Your goal is to \
             accurately convey the meaning and nuances of the original {s} text while adhering to {t} grammar, \
             vocabulary, and cultural sensitivities.\nProduce only the {t} translation, without any additional \
             explanations or commentary. Please translate the following {s} text into {t}:\n\n\n"
        );
        let vocab = model.vocab();
        // add_special adds <bos>; parse_special turns <start_of_turn> into its control token.
        let prefix = vocab.tokenize(prefix.as_bytes(), true, true);
        let suffix = vocab.tokenize(b"<end_of_turn>\n<start_of_turn>model\n", false, true);

        let mut batch = LlamaBatch::new(prefix.len(), 1);
        for (pos, &token) in prefix.iter().enumerate() {
            batch.add(token, pos as i32, &[0], false)?;
        }
        ctx.decode(&mut batch).context("could not process the TranslateGemma prompt")?;
        Ok(Self { ctx, loaded, sampler: LlamaSampler::greedy(), prefix_len: prefix.len(), suffix, answer: settings.answer })
    }
}

impl Translator for Gemma {
    fn translate(&mut self, text: &Text) -> Result<Option<Text>> {
        let vocab = self.loaded.model.vocab();
        // parse_special is off for the caption itself, so speech that happens to
        // spell out a control token is translated as text rather than obeyed.
        let input = vocab.tokenize(text.as_str().trim().as_bytes(), false, false);
        let input: Vec<_> = input.into_iter().chain(self.suffix.iter().copied()).collect();

        let used = self.prefix_len + input.len();
        let room = (CONTEXT_TOKENS as usize).saturating_sub(used);
        // A translation is seldom more than twice as long as its source.
        let max_new = room.min(input.len() * 3 + 16);
        if max_new < 8 {
            bail!("text is too long to translate in one go");
        }

        // Drop the previous translation from the cache, keeping the prompt start.
        self.ctx.clear_kv_cache_seq(Some(0), Some(self.prefix_len as u32), None)?;

        let mut batch = LlamaBatch::new(input.len(), 1);
        let last = input.len() - 1;
        for (i, &token) in input.iter().enumerate() {
            batch.add(token, (self.prefix_len + i) as i32, &[0], i == last)?;
        }
        self.ctx.decode(&mut batch)?;

        let mut out = Vec::new();
        for pos in (used as i32..).take(max_new) {
            let token = self.sampler.sample(&self.ctx, batch.n_tokens() - 1);
            if vocab.is_eog(token) {
                break;
            }
            out.extend(vocab.token_to_piece(token, false, None));
            if self.answer == Answer::FirstLine
                && let Some(line) = finished_line(&out)
            {
                out = line.to_vec();
                break;
            }
            batch.clear();
            batch.add(token, pos, &[0], true)?;
            self.ctx.decode(&mut batch)?;
        }
        Ok(Text::new(String::from_utf8_lossy(&out).trim()))
    }
}

/// The first line with text on it, once a line break has ended it. (In UTF-8,
/// the byte of a line break is never part of another character.)
fn finished_line(written: &[u8]) -> Option<&[u8]> {
    let text = written.trim_ascii_start();
    let end = text.iter().position(|&b| b == b'\n')?;
    Some(&text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_finished_by_the_break_after_its_text() {
        let line = |written: &str| finished_line(written.as_bytes()).map(|line| String::from_utf8(line.to_vec()).unwrap());
        // Nothing yet, or a line still being written.
        assert_eq!(line(""), None);
        assert_eq!(line("¿Me oyes hablar?"), None);
        // Breaks before any text do not count.
        assert_eq!(line("\n \n"), None);
        assert_eq!(line("\n\n¿Me oyes"), None);
        assert_eq!(line("\n¿Me oyes?\n"), Some("¿Me oyes?".into()));
        // One token can hold the break and the start of the next line.
        assert_eq!(line("Más o menos funciona.\nO:\nFunciona"), Some("Más o menos funciona.".into()));
    }

    #[test]
    fn language_table_is_sorted_and_finds_codes() {
        assert!(LANGUAGES.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(GemmaLang::find(&"fr".parse().unwrap()).unwrap().name, "French");
        assert_eq!(GemmaLang::find(&"pt-BR".parse().unwrap()).unwrap().code, "pt-BR");
        assert!(GemmaLang::find(&"xx".parse().unwrap()).is_err());
    }
}
