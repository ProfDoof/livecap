//! Pronunciation for Piper voices: espeak-ng turns text into the IPA symbols
//! the voices were trained on.
//!
//! espeak-ng keeps global state, so every call holds one lock, and espeak-ng
//! is set up again only when a voice with other data is used.

use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use espeak_rs_sys as sys;

use crate::narrow_path::narrow_safe;

/// The data folder espeak-ng was set up with, and the voice last chosen.
static ESPEAK: Mutex<Option<(PathBuf, String)>> = Mutex::new(None);

/// Marks that end a clause. They are kept, as Piper voices were trained
/// with them, and split only before a space, so "3.5" and "1,000" stay whole.
const CLAUSE_ENDS: [char; 7] = [',', '.', ';', ':', '?', '!', '…'];

/// Splits text into clauses, each with the mark that ended it, if any.
///
/// Marks in a row end a clause together, and the last one stands for them all.
/// None may stay in the clause: given "hola..", espeak-ng holds back a dot and
/// reads it aloud ("punto") at the start of the next text it is given.
fn clauses(text: &str) -> Vec<(String, Option<char>)> {
    let mut clauses = Vec::new();
    let mut clause = String::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let after = rest.trim_start_matches(CLAUSE_ENDS);
        let marks = &rest[..rest.len() - after.len()];
        if marks.is_empty() {
            if c != '¿' && c != '¡' {
                clause.push(c);
            }
            rest = &rest[c.len_utf8()..];
            continue;
        }
        if after.chars().next().is_none_or(char::is_whitespace) {
            clauses.push((std::mem::take(&mut clause), marks.chars().next_back()));
        } else {
            clause.push_str(marks);
        }
        rest = after;
    }
    clauses.push((clause, None));
    clauses
}

/// Turns text into IPA for one espeak-ng voice, such as `es` or `es-419`.
pub struct Phonemizer {
    /// The folder holding `espeak-ng-data`.
    data: PathBuf,
    voice: String,
}

impl Phonemizer {
    /// Checks that espeak-ng can load the data and the voice.
    pub fn new(data: &Path, voice: &str) -> Result<Self> {
        let phonemizer = Self { data: data.to_owned(), voice: voice.to_owned() };
        phonemizer.clause("a").with_context(|| format!("espeak-ng could not load the voice {voice}"))?;
        Ok(phonemizer)
    }

    /// The IPA for `text`, clause by clause, keeping the punctuation between them.
    pub fn ipa(&self, text: &str) -> Result<String> {
        let mut out = String::new();
        for (clause, mark) in clauses(text) {
            self.push(&mut out, &clause)?;
            out.extend(mark);
        }
        Ok(out.trim().to_owned())
    }

    fn push(&self, out: &mut String, clause: &str) -> Result<()> {
        if clause.trim().is_empty() {
            return Ok(());
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&self.clause(clause.trim())?);
        Ok(())
    }

    fn clause(&self, text: &str) -> Result<String> {
        let mut espeak = ESPEAK.lock().unwrap_or_else(|e| e.into_inner());
        let ready = espeak.as_ref().is_some_and(|(data, _)| data == &self.data);
        if !ready {
            // espeak-ng takes a narrow string: on Windows, in the ANSI code
            // page. Given a folder it cannot open, it quietly falls back to the
            // folder it was built with.
            let data = narrow_safe(&self.data);
            let data = CString::new(data.to_string_lossy().as_bytes()).context("the voice folder's name holds a NUL")?;
            // Set up for another voice's data: shut that down first, but only
            // then, as shutting down what was never started is not safe.
            if espeak.take().is_some() {
                // SAFETY: the lock is held, and espeak-ng was initialized.
                unsafe { sys::espeak_Terminate() };
            }
            // Without DONT_EXIT, espeak-ng calls exit(1) when it cannot load
            // its data, ending the whole app rather than failing this voice.
            let options = sys::espeakINITIALIZE_DONT_EXIT as i32;
            // SAFETY: the lock is held, and `data` outlives the call.
            let rate = unsafe { sys::espeak_Initialize(sys::espeak_AUDIO_OUTPUT_AUDIO_OUTPUT_SYNCHRONOUS, 0, data.as_ptr(), options) };
            if rate <= 0 {
                bail!("espeak-ng could not start with the data in {}", self.data.display());
            }
            *espeak = Some((self.data.clone(), String::new()));
        }
        let state = espeak.as_mut().expect("set up above");
        if state.1 != self.voice {
            let voice = CString::new(self.voice.as_str()).context("the voice name holds a NUL")?;
            // SAFETY: the lock is held, and `voice` outlives the call.
            let status = unsafe { sys::espeak_SetVoiceByName(voice.as_ptr()) };
            if status != sys::espeak_ERROR_EE_OK {
                state.1.clear();
                bail!("espeak-ng has no voice {}", self.voice);
            }
            state.1 = self.voice.clone();
        }
        let text = CString::new(text).context("the text holds a NUL")?;
        let mut next: *const c_void = text.as_ptr().cast();
        let mut ipa = String::new();
        // espeak-ng moves `next` past each clause it reads, and to null at the end.
        while !next.is_null() {
            // SAFETY: the lock is held, `next` points into `text`, and the
            // result is copied before the next call reuses its buffer.
            let clause = unsafe { sys::espeak_TextToPhonemes(&mut next, sys::espeakCHARS_UTF8 as i32, sys::espeakPHONEMES_IPA as i32) };
            if clause.is_null() {
                break;
            }
            // SAFETY: espeak-ng returns a NUL-terminated string.
            let clause = unsafe { CStr::from_ptr(clause) }.to_string_lossy();
            if !ipa.is_empty() && !clause.is_empty() {
                ipa.push(' ');
            }
            ipa.push_str(clause.trim());
        }
        Ok(ipa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clauses that have words in them, as espeak-ng gets them.
    fn split(text: &str) -> Vec<(String, Option<char>)> {
        clauses(text).into_iter().map(|(clause, mark)| (clause.trim().to_owned(), mark)).filter(|(clause, _)| !clause.is_empty()).collect()
    }

    #[test]
    fn marks_in_a_row_end_a_clause_together() {
        for (text, clause, mark) in [
            ("hola", "hola", None),
            ("hola.", "hola", Some('.')),
            ("hola...", "hola", Some('.')),
            ("hola ...", "hola", Some('.')),
            ("hola…", "hola", Some('…')),
            ("¿hola...?", "hola", Some('?')),
            ("¡hola?!", "hola", Some('!')),
            ("3.5...", "3.5", Some('.')),
        ] {
            assert_eq!(split(text), [(clause.to_owned(), mark)], "{text}");
        }
    }

    #[test]
    fn clauses_split_only_at_marks_before_a_space() {
        let pair = |a: &str, x, b: &str, y| [(a.to_owned(), x), (b.to_owned(), y)];
        assert_eq!(split("hola... amigo"), pair("hola", Some('.'), "amigo", None));
        assert_eq!(split("1,000 a 3.5, sí."), pair("1,000 a 3.5", Some(','), "sí", Some('.')));
        assert_eq!(split("hola...amigo"), [("hola...amigo".to_owned(), None)]);
    }
}
