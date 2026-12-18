//! Apple's speech voices, the ones added in System Settings > Accessibility >
//! Spoken Content, through the Swift bridge in swift/AppleSpeech.swift.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow};

use crate::models::NonCommercialUse;

unsafe extern "C" {
    fn livecap_voices() -> *mut c_char;
    fn livecap_apple_free_string(s: *mut c_char);
    fn livecap_voice_open(id: *const c_char) -> *mut c_void;
    fn livecap_voice_say(handle: *mut c_void, text: *const c_char, rate: *mut f64, count: *mut usize) -> *mut f32;
    fn livecap_voice_free_samples(samples: *mut f32);
    fn livecap_voice_close(handle: *mut c_void);
}

/// An installed voice, as macOS lists it.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct AppleVoiceInfo {
    /// Such as com.apple.voice.enhanced.es-CO.Carlos.
    pub id: String,
    /// Such as "Carlos (Enhanced)".
    pub name: String,
    /// Such as es-CO.
    pub lang: String,
}

/// The voices installed on this Mac.
pub fn installed() -> Vec<AppleVoiceInfo> {
    // SAFETY: returns a string to free with livecap_apple_free_string.
    let raw = unsafe { livecap_voices() };
    let Some(raw) = NonNull::new(raw) else { return Vec::new() };
    let json = unsafe { CStr::from_ptr(raw.as_ptr()) }.to_string_lossy().into_owned();
    unsafe { livecap_apple_free_string(raw.as_ptr()) };
    serde_json::from_str(&json).unwrap_or_default()
}

/// One voice, ready to speak.
pub struct AppleSpeaker {
    handle: NonNull<c_void>,
}

// The synthesizer is used only through `&self` from the one thread that owns
// the voice at a time; AVSpeechSynthesizer may be used off the main thread.
unsafe impl Send for AppleSpeaker {}

impl AppleSpeaker {
    /// macOS's licence allows its voices only for personal, non-commercial
    /// use, so opening one takes the user's word for that.
    pub fn open(id: &str, _permit: &NonCommercialUse) -> Result<Self> {
        let id_c = CString::new(id)?;
        // SAFETY: `id_c` outlives the call.
        let handle = unsafe { livecap_voice_open(id_c.as_ptr()) };
        let handle = NonNull::new(handle).with_context(|| {
            format!("the voice {id} is not installed; add it in System Settings > Accessibility > Spoken Content")
        })?;
        Ok(Self { handle })
    }

    /// Mono samples, and their rate in Hz.
    pub fn say(&self, text: &str) -> Result<(Vec<f32>, f64)> {
        let text_c = CString::new(text).context("the text holds a NUL")?;
        let (mut rate, mut count) = (0.0, 0);
        // SAFETY: the handle is live; the result holds `count` samples, freed below.
        let samples = unsafe { livecap_voice_say(self.handle.as_ptr(), text_c.as_ptr(), &mut rate, &mut count) };
        let samples = NonNull::new(samples).ok_or_else(|| anyhow!("the voice could not say {text:?}"))?;
        let copy = unsafe { std::slice::from_raw_parts(samples.as_ptr(), count) }.to_vec();
        unsafe { livecap_voice_free_samples(samples.as_ptr()) };
        Ok((copy, rate))
    }
}

impl Drop for AppleSpeaker {
    fn drop(&mut self) {
        // SAFETY: the handle came from livecap_voice_open and is closed once.
        unsafe { livecap_voice_close(self.handle.as_ptr()) }
    }
}
