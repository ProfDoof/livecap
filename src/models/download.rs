//! Installing an [`Offer`]: download every part into a staging folder, check
//! each one's size and SHA-256, then move the model into place.
//!
//! A download that stops partway stays in the staging folder, and the next
//! attempt continues it where the server allows, which matters for the 8 GB
//! TranslateGemma file.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use sha2::Digest;

use super::catalog::{Offer, Part, Sha256, Unpack};

/// How far an install has got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// The error an install returns when it was cancelled.
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Where an offer is staged while it downloads.
pub(super) fn staging(root: &Path, offer_name: &str) -> PathBuf {
    root.join(".staging").join(offer_name)
}

pub(super) fn install(root: &Path, offer: &Offer, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<()> {
    let staging = staging(root, &offer.model.to_string());
    fs::create_dir_all(&staging).with_context(|| format!("could not create {}", staging.display()))?;
    let agent = agent();
    let mut before = 0;
    for part in &offer.parts {
        let mut report = |n: u64| progress(Progress { done: before + n, total: offer.bytes });
        let meter = Meter { sha: sha2::Sha256::new(), read: 0, cancel, report: &mut report };
        let fetched = match &part.unpack {
            Unpack::File(path) => fetch_file(&agent, part, &staging.join(path), meter),
            Unpack::TarBz2 => fetch_archive(&agent, part, &staging, meter),
        };
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled.into());
        }
        fetched.with_context(|| format!("could not download {}", part.url))?;
        before += part.bytes;
    }
    for entry in offer.model.entries() {
        let installed = root.join(&entry);
        remove(&installed)?;
        fs::rename(staging.join(&entry), &installed)
            .with_context(|| format!("could not move {entry} into {}", root.display()))?;
    }
    let _ = fs::remove_dir_all(&staging);
    // And the folder holding staging folders, once nothing else is staged.
    let _ = staging.parent().map(fs::remove_dir);
    Ok(())
}

/// Deletes a file or folder; one that is not there is not an error.
pub(super) fn remove(path: &Path) -> Result<()> {
    let removed = match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(m) if m.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
    };
    removed.with_context(|| format!("could not delete {}", path.display()))
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).build())
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// The text of a small file, such as catalog.json.
pub(super) fn text(url: &str) -> Result<String> {
    let mut response = agent().get(url).call().with_context(|| format!("could not download {url}"))?;
    Ok(response.body_mut().read_to_string()?)
}

/// Hashes and counts the bytes of one part as they are read, reports
/// progress about once a megabyte, and stops reading when cancelled.
struct Meter<'a> {
    sha: sha2::Sha256,
    read: u64,
    cancel: &'a AtomicBool,
    report: &'a mut dyn FnMut(u64),
}

impl<'a> Meter<'a> {
    fn reading<'m, R: Read>(&'m mut self, inner: R) -> Metered<'m, 'a, R> {
        Metered { inner, meter: self }
    }

    fn restart(&mut self) {
        self.sha = sha2::Sha256::new();
        self.read = 0;
    }

    /// Whether everything read is exactly the part.
    fn check(&mut self, part: &Part) -> Result<()> {
        if self.read != part.bytes {
            bail!("got {} bytes, expected {}", self.read, part.bytes);
        }
        let sha = Sha256(std::mem::take(&mut self.sha).finalize().into());
        if sha != part.sha256 {
            bail!("the download is damaged: its SHA-256 is {sha:?}, expected {:?}", part.sha256);
        }
        Ok(())
    }
}

struct Metered<'m, 'a, R> {
    inner: R,
    meter: &'m mut Meter<'a>,
}

impl<R: Read> Read for Metered<'_, '_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let m = &mut *self.meter;
        if m.cancel.load(Ordering::Relaxed) {
            return Err(io::Error::other(Cancelled));
        }
        let n = self.inner.read(buf)?;
        m.sha.update(&buf[..n]);
        let before = m.read;
        m.read += n as u64;
        if m.read >> 20 != before >> 20 || n == 0 {
            (m.report)(m.read);
        }
        Ok(n)
    }
}

/// Downloads one file to `dest`, continuing what an earlier attempt left.
fn fetch_file(agent: &ureq::Agent, part: &Part, dest: &Path, mut meter: Meter) -> Result<()> {
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut have = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    if have > part.bytes {
        have = 0;
    }
    if have > 0 {
        // What is already there is hashed again, so the whole file is checked.
        io::copy(&mut meter.reading(File::open(dest)?), &mut io::sink())?;
        if have == part.bytes {
            if meter.check(part).is_ok() {
                return Ok(());
            }
            meter.restart();
            have = 0;
        }
    }
    let mut request = agent.get(&part.url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = request.call()?;
    let mut file = if have > 0 && response.status().as_u16() == 206 {
        OpenOptions::new().append(true).open(dest)?
    } else {
        // A fresh start, or the server sent the whole file again.
        meter.restart();
        File::create(dest)?
    };
    io::copy(&mut meter.reading(response.into_body().into_reader()), &mut file)?;
    file.sync_all()?;
    meter.check(part).inspect_err(|_| {
        // Damaged: start from nothing next time.
        let _ = fs::remove_file(dest);
    })
}

/// Downloads a .tar.bz2 archive and unpacks it into `into`, unpacking as it
/// arrives. It is unpacked into a scratch folder first and checked, and only
/// then moved into place.
fn fetch_archive(agent: &ureq::Agent, part: &Part, into: &Path, mut meter: Meter) -> Result<()> {
    let scratch = into.join(".unpacking");
    remove(&scratch)?;
    fs::create_dir_all(&scratch)?;
    let response = agent.get(&part.url).call()?;
    let mut archive = tar::Archive::new(bzip2::read::BzDecoder::new(meter.reading(response.into_body().into_reader())));
    archive.unpack(&scratch).context("could not unpack the archive")?;
    // Read whatever follows the last file, so the digest covers it all.
    io::copy(&mut archive.into_inner().into_inner(), &mut io::sink())?;
    if let Err(e) = meter.check(part) {
        let _ = fs::remove_dir_all(&scratch);
        return Err(e);
    }
    for entry in fs::read_dir(&scratch)? {
        let entry = entry?;
        let dest = into.join(entry.file_name());
        remove(&dest)?;
        fs::rename(entry.path(), dest)?;
    }
    fs::remove_dir(&scratch)?;
    Ok(())
}
