//! Apple's on-device Translation framework (macOS 26+), through the Swift
//! bridge in swift/AppleTranslation.swift.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail};

use super::{Lang, Translator};
use crate::caption::Text;

unsafe extern "C" {
    fn livecap_apple_status(source: *const c_char, target: *const c_char) -> i32;
    fn livecap_apple_open(source: *const c_char, target: *const c_char) -> *mut c_void;
    fn livecap_apple_translate(handle: *mut c_void, text: *const c_char, ok: *mut bool) -> *mut c_char;
    fn livecap_apple_close(handle: *mut c_void);
    fn livecap_apple_free_string(s: *mut c_char);
    fn livecap_apple_serve_main_thread() -> !;
}

/// Gives the main thread to Apple's frameworks; must be called on the main thread.
/// Translation needs the main queue to make progress, so nothing else may block
/// the main thread. Never returns: the app exits from another thread.
pub fn serve_main_thread() -> ! {
    unsafe { livecap_apple_serve_main_thread() }
}

/// Mirrors the status codes in swift/AppleTranslation.swift.
enum Availability {
    Installed,
    NeedsDownload,
    Unsupported,
    OsTooOld,
}

fn availability(from: &CStr, to: &CStr) -> Availability {
    match unsafe { livecap_apple_status(from.as_ptr(), to.as_ptr()) } {
        0 => Availability::Installed,
        1 => Availability::NeedsDownload,
        3 => Availability::OsTooOld,
        _ => Availability::Unsupported,
    }
}

/// An open `TranslationSession` for one language pair.
pub struct AppleTranslator {
    session: NonNull<c_void>,
}

// The session is only touched through `&mut self`, so one thread at a time.
unsafe impl Send for AppleTranslator {}

impl AppleTranslator {
    /// Opens a session, provided the pair's languages are already downloaded.
    pub fn open(from: &Lang, to: &Lang) -> Result<Self> {
        let source = CString::new(from.as_str())?;
        let target = CString::new(to.as_str())?;
        match availability(&source, &target) {
            Availability::Installed => {}
            Availability::NeedsDownload => bail!(
                "Apple Translation supports {from} to {to}, but the languages are not downloaded. \
                 Add them in System Settings > General > Language & Region > Translation Languages."
            ),
            Availability::Unsupported => bail!("Apple Translation cannot translate {from} to {to}"),
            Availability::OsTooOld => bail!("Apple Translation needs macOS 26 or later"),
        }
        let session = unsafe { livecap_apple_open(source.as_ptr(), target.as_ptr()) };
        let session = NonNull::new(session).context("could not open a translation session")?;
        Ok(Self { session })
    }
}

impl Translator for AppleTranslator {
    fn translate(&mut self, text: &Text) -> Result<Option<Text>> {
        let input = CString::new(text.as_str()).context("caption contains a NUL character")?;
        let mut ok = false;
        let raw = unsafe { livecap_apple_translate(self.session.as_ptr(), input.as_ptr(), &mut ok) };
        let raw = NonNull::new(raw).ok_or_else(|| anyhow!("translation returned nothing"))?;
        let message = unsafe { CStr::from_ptr(raw.as_ptr()) }.to_string_lossy().into_owned();
        unsafe { livecap_apple_free_string(raw.as_ptr()) };
        if ok { Ok(Text::new(&message)) } else { Err(anyhow!(message)) }
    }
}

impl Drop for AppleTranslator {
    fn drop(&mut self) {
        unsafe { livecap_apple_close(self.session.as_ptr()) }
    }
}
