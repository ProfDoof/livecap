//! Installing an [`Offer`]: download every part into a staging folder, check
//! each one's size and SHA-256, then move the model into place.
//!
//! A download that stops partway stays in the staging folder, and the next
//! attempt continues it where the server allows, which matters for the 8 GB
//! TranslateGemma file. Within one attempt, each request may only take
//! [`REQUEST_BUDGET`]; a download that takes longer carries on with a new
//! request from where it stopped, so a connection that stalls is given up
//! on and replaced rather than waited on for ever.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sha2::Digest;

use super::catalog::{Offer, Part, Sha256, Unpack};

/// How long one request may spend delivering its body (ureq can only limit
/// the whole body, not each read). Also the longest a stalled download takes
/// to notice it was cancelled.
const REQUEST_BUDGET: Duration = Duration::from_secs(30);
/// Requests in a row that may deliver nothing before the download gives up.
const MAX_FRUITLESS: u32 = 5;

/// How far back the download speed is measured. Long enough to smooth out
/// bursts, short enough to follow a connection that speeds up or slows down.
const SPEED_WINDOW: Duration = Duration::from_secs(5);
/// How much must have been measured before a speed is given at all.
const SPEED_MIN_SPAN: Duration = Duration::from_secs(2);

/// How far an install has got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    /// Bytes a second over the last few seconds, counting only what came over
    /// the network (not a resumed download's earlier part, which is re-read
    /// from disk). `None` until there is enough to measure.
    pub speed: Option<u64>,
}

impl Progress {
    /// About how long the rest will take at the current speed.
    pub fn left(&self) -> Option<Duration> {
        let speed = self.speed.filter(|&s| s > 0)?;
        Some(Duration::from_secs(self.total.saturating_sub(self.done).div_ceil(speed)))
    }

    /// The speed and time left, such as "23 MB/s, 4 min left", once known.
    pub fn pace(&self) -> Option<String> {
        let speed = self.speed?;
        let rate = if speed >= 10_000_000 {
            format!("{} MB/s", speed / 1_000_000)
        } else if speed >= 1_000_000 {
            format!("{:.1} MB/s", speed as f64 / 1e6)
        } else {
            format!("{} kB/s", speed / 1_000)
        };
        Some(match self.left() {
            Some(left) => format!("{rate}, {} left", duration(left)),
            None => rate,
        })
    }
}

/// A time left, rounded up to what is worth saying: "40 s", "4 min", "1 h 5 min".
fn duration(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{} s", secs.max(1))
    } else if secs < 3600 {
        format!("{} min", secs.div_ceil(60))
    } else {
        let mins = secs.div_ceil(60);
        format!("{} h {} min", mins / 60, mins % 60)
    }
}

/// Measures speed over the last [`SPEED_WINDOW`], from the running count of
/// bytes received over the network.
#[derive(Default)]
struct Speedometer {
    /// When each count was reached, oldest first. One sample from before the
    /// window is kept, so a slow download still spans the whole window.
    samples: VecDeque<(Instant, u64)>,
}

impl Speedometer {
    fn add(&mut self, at: Instant, fetched: u64) {
        if self.samples.back().is_some_and(|&(_, n)| n == fetched) {
            return;
        }
        self.samples.push_back((at, fetched));
        while self.samples.get(1).is_some_and(|&(t, _)| at.duration_since(t) >= SPEED_WINDOW) {
            self.samples.pop_front();
        }
    }

    fn speed(&self) -> Option<u64> {
        let (&(start, from), &(end, to)) = (self.samples.front()?, self.samples.back()?);
        let span = end.duration_since(start);
        (span >= SPEED_MIN_SPAN).then(|| bytes_per_sec(to - from, span))
    }
}

/// Speed, rounded down. Only shown, so a float's precision is plenty.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "never negative; a float `as` an integer saturates")]
fn bytes_per_sec(bytes: u64, span: Duration) -> u64 {
    (bytes as f64 / span.as_secs_f64()) as u64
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
    // Another livecap (the window and `livecap models add`, say) writing the
    // same staging files would spoil both downloads.
    // The file is left in place: deleting it would let one process lock the
    // deleted file while another locks a new one. Not truncated, which on
    // Windows fails while another process holds the lock.
    let _lock = lock(root, &offer.model.to_string(), "already being downloaded by another livecap")?;
    fetch_and_install(root, &staging, offer, cancel, progress)
}

/// Locks `offer_name`'s downloads, for as long as the file returned is
/// open; `busy` says why that failed when another livecap holds it.
pub(super) fn lock(root: &Path, offer_name: &str, busy: &str) -> Result<fs::File> {
    let lock_path = lock_path(root, offer_name);
    let lock = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("could not create {}", lock_path.display()))?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(fs::TryLockError::WouldBlock) => bail!("{offer_name} is {busy}"),
        Err(fs::TryLockError::Error(e)) => Err(e).context("could not lock the download"),
    }
}

/// The file an install of `offer_name` holds locked while it runs.
pub(super) fn lock_path(root: &Path, offer_name: &str) -> PathBuf {
    root.join(".staging").join(format!("{offer_name}.lock"))
}

fn fetch_and_install(root: &Path, staging: &Path, offer: &Offer, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<()> {
    let agent = agent();
    let mut before = 0;
    let mut speedometer = Speedometer::default();
    let mut fetched_before = 0;
    for part in &offer.parts {
        let mut report = |read: u64, fetched: u64| {
            speedometer.add(Instant::now(), fetched_before + fetched);
            progress(Progress { done: before + read, total: offer.bytes, speed: speedometer.speed() })
        };
        let mut meter = Meter { sha: sha2::Sha256::new(), read: 0, fetched: 0, cancel, report: &mut report };
        let fetched = match &part.unpack {
            Unpack::File(path) => fetch_file(&agent, part, &staging.join(path), &mut meter),
            Unpack::TarBz2 => fetch_archive(&agent, part, staging, &mut meter),
        };
        let got = meter.fetched;
        fetched_before += got;
        if cancel.load(Ordering::Relaxed) {
            return Err(Cancelled.into());
        }
        fetched.with_context(|| format!("could not download {}", part.url))?;
        before += part.bytes;
    }
    for entry in offer.model.entries() {
        replace(&staging.join(&entry), &root.join(&entry), &staging.join(format!(".old-{entry}")))
            .with_context(|| format!("could not move {entry} into {}", root.display()))?;
    }
    let _ = fs::remove_dir_all(staging);
    Ok(())
}

/// Puts `new` in place of `installed`, moving the old copy to `aside` first,
/// so a move that fails leaves the old copy where it was.
fn replace(new: &Path, installed: &Path, aside: &Path) -> Result<()> {
    remove(aside)?;
    let had_old = match fs::rename(installed, aside) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e).context(format!("could not move the old {} aside", installed.display())),
    };
    if let Err(e) = fs::rename(new, installed) {
        if had_old {
            let _ = fs::rename(aside, installed);
        }
        return Err(e.into());
    }
    remove(aside)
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
    /// Bytes of the part read so far, from disk or the network.
    read: u64,
    /// Bytes received over the network, never reset: for the speed.
    fetched: u64,
    cancel: &'a AtomicBool,
    /// Called with `read` and `fetched`.
    report: &'a mut dyn FnMut(u64, u64),
}

impl<'a> Meter<'a> {
    /// Reads what an earlier attempt left on disk.
    fn reading<'m, R: Read>(&'m mut self, inner: R) -> Metered<'m, 'a, R> {
        Metered { inner, meter: self, network: false }
    }

    /// Reads a response body.
    fn receiving<'m, R: Read>(&'m mut self, inner: R) -> Metered<'m, 'a, R> {
        Metered { inner, meter: self, network: true }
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
    network: bool,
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
        if self.network {
            m.fetched += n as u64;
        }
        if m.read >> 20 != before >> 20 || n == 0 {
            (m.report)(m.read, m.fetched);
        }
        Ok(n)
    }
}

/// Downloads one file to `dest`, continuing what an earlier attempt left.
fn fetch_file(agent: &ureq::Agent, part: &Part, dest: &Path, meter: &mut Meter) -> Result<()> {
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
    let mut file = open_part(dest, have > 0)?;
    let mut buf = vec![0; 1 << 16];
    let mut fruitless = 0;
    while meter.read < part.bytes {
        let before = meter.read;
        let attempt = fetch_from(agent, part, &mut file, meter, &mut buf);
        if meter.cancel.load(Ordering::Relaxed) {
            return Err(Cancelled.into());
        }
        match attempt {
            Err(Stop::Fatal(e)) => return Err(e),
            _ if meter.read > before => fruitless = 0,
            Err(Stop::Retry(e)) if fruitless + 1 >= MAX_FRUITLESS => return Err(e),
            Ok(()) if fruitless + 1 >= MAX_FRUITLESS => bail!("the server stopped sending"),
            _ => {
                fruitless += 1;
                std::thread::sleep(Duration::from_secs(u64::from(fruitless)));
            }
        }
    }
    file.sync_all()?;
    meter.check(part).inspect_err(|_| {
        // Damaged: start from nothing next time.
        let _ = fs::remove_file(dest);
    })
}

/// Opens a part's file for writing at its end, emptied unless `keep`. Not in
/// append mode, which on Windows cannot be emptied when a request has to
/// start over.
fn open_part(dest: &Path, keep: bool) -> io::Result<File> {
    let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(dest)?;
    if !keep {
        file.set_len(0)?;
    }
    file.seek(SeekFrom::End(0))?;
    Ok(file)
}

/// Empties a part's file, so the next write lands at its start.
fn empty(file: &mut File) -> io::Result<()> {
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    Ok(())
}

/// Why one request ended early.
enum Stop {
    /// The network: worth another request from where it stopped.
    Retry(anyhow::Error),
    /// Writing the file, or anything else another request will not fix.
    Fatal(anyhow::Error),
}

/// One request: appends what it receives, from where the file ends, until
/// the body ends, the part is complete, or the request's budget runs out.
fn fetch_from(agent: &ureq::Agent, part: &Part, file: &mut File, meter: &mut Meter, buf: &mut [u8]) -> Result<(), Stop> {
    let mut request = agent.get(&part.url).config().timeout_recv_body(Some(REQUEST_BUDGET)).build();
    if meter.read > 0 {
        request = request.header("Range", format!("bytes={}-", meter.read));
    }
    let response = request.call().map_err(|e| match e {
        // Asking again will not change the answer, from a URL pinned to a commit.
        ureq::Error::StatusCode(status) if gives_up(status) => Stop::Fatal(e.into()),
        e => Stop::Retry(e.into()),
    })?;
    if meter.read > 0 {
        if response.status().as_u16() != 206 {
            // The server sent the whole file again: start over.
            meter.restart();
            empty(file).map_err(|e| Stop::Fatal(e.into()))?;
        } else {
            let range = response.headers().get("content-range").and_then(|v| v.to_str().ok());
            let start = range.and_then(range_start);
            if start != Some(meter.read) {
                return Err(Stop::Retry(anyhow::anyhow!("asked for bytes from {}, got {range:?}", meter.read)));
            }
        }
    }
    // Never more than the part: a server that keeps sending is cut off
    // here, not after it has filled the disk for the rest of the budget.
    let mut body = response.into_body().into_reader().take(part.bytes - meter.read);
    loop {
        let n = meter.receiving(&mut body).read(buf).map_err(|e| Stop::Retry(e.into()))?;
        if n == 0 {
            return Ok(());
        }
        file.write_all(&buf[..n]).map_err(|e| Stop::Fatal(anyhow::Error::from(e).context("could not save the download")))?;
    }
}

/// Whether an HTTP status means the file will not come by asking again: any
/// 4xx but a timeout (408) or too many requests (429).
fn gives_up(status: u16) -> bool {
    (400..500).contains(&status) && status != 408 && status != 429
}

/// Where a `Content-Range` such as `bytes 100-199/200` starts.
fn range_start(range: &str) -> Option<u64> {
    range.strip_prefix("bytes ")?.split('-').next()?.parse().ok()
}

/// Downloads a .tar.bz2 archive, resumably like any file, then unpacks it
/// into `into` once it is checked.
fn fetch_archive(agent: &ureq::Agent, part: &Part, into: &Path, meter: &mut Meter) -> Result<()> {
    let name = part.url.rsplit('/').next().unwrap_or("archive.tar.bz2");
    let archive = into.join(format!(".{name}"));
    fetch_file(agent, part, &archive, meter)?;
    let scratch = into.join(".unpacking");
    remove(&scratch)?;
    fs::create_dir_all(&scratch)?;
    tar::Archive::new(bzip2::read::BzDecoder::new(File::open(&archive)?)).unpack(&scratch).context("could not unpack the archive")?;
    for entry in fs::read_dir(&scratch)? {
        let entry = entry?;
        let dest = into.join(entry.file_name());
        remove(&dest)?;
        fs::rename(entry.path(), dest)?;
    }
    fs::remove_dir(&scratch)?;
    fs::remove_file(&archive)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_download_that_starts_over_is_written_from_the_start() {
        let dir = std::env::temp_dir().join(format!("livecap-part-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("part");
        fs::write(&dest, b"0123").unwrap();
        // Continuing: writes go after what is there.
        let mut file = open_part(&dest, true).unwrap();
        file.write_all(b"45").unwrap();
        // The server sent the whole file again: emptied, then written from the start.
        empty(&mut file).unwrap();
        file.write_all(b"abc").unwrap();
        drop(file);
        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        // A fresh download empties what an earlier one left.
        let mut file = open_part(&dest, false).unwrap();
        file.write_all(b"x").unwrap();
        drop(file);
        assert_eq!(fs::read(&dest).unwrap(), b"x");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_is_downloaded_by_one_process_at_a_time() {
        let root = std::env::temp_dir().join(format!("livecap-lock-{}", std::process::id()));
        let offer = super::super::catalog::Catalog::fixed().offers()[0].clone();
        let path = lock_path(&root, &offer.model.to_string());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        // Another process holding the lock: as another handle to the file.
        let other = OpenOptions::new().create(true).write(true).truncate(false).open(&path).unwrap();
        other.lock().unwrap();
        let err = install(&root, &offer, &AtomicBool::new(false), &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("already being downloaded"), "{err:#}");
        // Nor can it be removed meanwhile.
        let store = super::super::ModelStore::new(Some(root.clone())).unwrap();
        let err = store.remove(&offer.model).unwrap_err();
        assert!(err.to_string().contains("being downloaded"), "{err:#}");
        drop(other);
        // Once it is not, removing it takes its lock file and the empty
        // staging folder with it.
        store.remove(&offer.model).unwrap();
        assert!(!path.exists() && !path.parent().unwrap().exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_replaced_model_is_never_left_missing() {
        let dir = std::env::temp_dir().join(format!("livecap-replace-{}", std::process::id()));
        let (new, installed, aside) = (dir.join("new"), dir.join("installed"), dir.join("aside"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(&installed, b"old").unwrap();
        // The new copy is missing, so moving it in fails: the old one stays.
        assert!(replace(&new, &installed, &aside).is_err());
        assert_eq!(fs::read(&installed).unwrap(), b"old");
        // Replaced, and nothing left aside.
        fs::write(&new, b"new").unwrap();
        replace(&new, &installed, &aside).unwrap();
        assert_eq!(fs::read(&installed).unwrap(), b"new");
        assert!(!aside.exists() && !new.exists());
        // Nothing installed before is fine too.
        fs::remove_file(&installed).unwrap();
        fs::write(&new, b"first").unwrap();
        replace(&new, &installed, &aside).unwrap();
        assert_eq!(fs::read(&installed).unwrap(), b"first");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_some_answers_are_worth_asking_again() {
        for status in [404, 403, 410, 416] {
            assert!(gives_up(status), "{status}");
        }
        for status in [408, 429, 500, 503] {
            assert!(!gives_up(status), "{status}");
        }
        assert_eq!(range_start("bytes 100-199/200"), Some(100));
        assert_eq!(range_start("bytes 0-0/*"), Some(0));
        assert_eq!(range_start("bytes */200"), None);
        assert_eq!(range_start("100-199"), None);
    }

    #[test]
    fn speed_needs_two_seconds_and_follows_the_last_five() {
        let start = Instant::now();
        let at = |secs: u64| start + Duration::from_secs(secs);
        let mut speedometer = Speedometer::default();
        speedometer.add(at(0), 0);
        speedometer.add(at(1), 10_000_000);
        assert_eq!(speedometer.speed(), None);
        speedometer.add(at(2), 20_000_000);
        assert_eq!(speedometer.speed(), Some(10_000_000));
        // Then it slows to 1 MB/s; after the window only the slow part counts.
        for secs in 3..=12 {
            speedometer.add(at(secs), 20_000_000 + (secs - 2) * 1_000_000);
        }
        assert_eq!(speedometer.speed(), Some(1_000_000));
    }

    #[test]
    fn a_slow_download_still_spans_the_window() {
        // One report a megabyte, at 100 kB/s: ten seconds apart.
        let start = Instant::now();
        let mut speedometer = Speedometer::default();
        speedometer.add(start, 0);
        speedometer.add(start + Duration::from_secs(10), 1_000_000);
        assert_eq!(speedometer.speed(), Some(100_000));
    }

    #[test]
    fn pace_reads_naturally() {
        let p = |done, total, speed| Progress { done, total, speed };
        assert_eq!(p(0, 100, None).pace(), None);
        assert_eq!(p(0, 8_400_000_000, Some(23_000_000)).pace().as_deref(), Some("23 MB/s, 7 min left"));
        assert_eq!(p(0, 9_000_000, Some(2_500_000)).pace().as_deref(), Some("2.5 MB/s, 4 s left"));
        assert_eq!(p(0, 2_000_000_000, Some(400_000)).pace().as_deref(), Some("400 kB/s, 1 h 24 min left"));
        assert_eq!(p(0, 100, Some(0)).pace().as_deref(), Some("0 kB/s"));
    }
}
