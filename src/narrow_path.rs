//! Paths for C and C++ libraries that open files by narrow string.
//!
//! On Windows those strings are read in the ANSI code page, so a folder name
//! outside it (a Cyrillic or Japanese user name, say) is not found. Its 8.3
//! short form is plain ASCII. SentencePiece, CTranslate2 and espeak-ng need
//! this; sherpa-onnx and llama.cpp take wide paths and do not.

use std::path::{Path, PathBuf};

/// `path`, in a form a narrow-string library can open. Where the volume keeps
/// no short names, `path` is returned as it is.
#[cfg(windows)]
pub fn narrow_safe(path: &Path) -> PathBuf {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows_sys::Win32::Storage::FileSystem::GetShortPathNameW;

    let is_ascii = |p: &Path| p.as_os_str().to_str().is_some_and(str::is_ascii);
    if is_ascii(path) {
        return path.to_owned();
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    const LEN: u32 = 1024;
    let mut buf = vec![0u16; LEN as usize];
    // SAFETY: `wide` is NUL-terminated, and `buf` is valid for the length given.
    let n = unsafe { GetShortPathNameW(wide.as_ptr(), buf.as_mut_ptr(), LEN) } as usize;
    if n == 0 || n >= buf.len() {
        return path.to_owned();
    }
    let short = PathBuf::from(OsString::from_wide(&buf[..n]));
    if is_ascii(&short) { short } else { path.to_owned() }
}

/// Elsewhere, narrow strings are UTF-8, so every path opens as it is.
#[cfg(not(windows))]
pub fn narrow_safe(path: &Path) -> PathBuf {
    path.to_owned()
}
