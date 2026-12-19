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
/// The wait after a request that delivered nothing, times how many in a row
/// did. Short in tests, which make servers fail on purpose.
const RETRY_PAUSE: Duration = if cfg!(test) { Duration::from_millis(5) } else { Duration::from_secs(1) };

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
        (span >= SPEED_MIN_SPAN).then(|| ((to - from) as f64 / span.as_secs_f64()) as u64)
    }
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
                std::thread::sleep(RETRY_PAUSE * fruitless);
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

    /// An HTTP server on localhost for the download tests, answering each
    /// request as the test says.
    mod server {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        /// One request: its path, and where its `Range` asked to start.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct Request {
            pub path: String,
            pub from: Option<u64>,
        }

        pub struct Reply {
            pub status: u16,
            pub headers: Vec<(String, String)>,
            pub body: Vec<u8>,
            /// The Content-Length sent, if not the body's: more than the
            /// body makes a connection that drops partway.
            pub claimed: Option<usize>,
        }

        impl Reply {
            /// A server that honours ranges.
            pub fn ranged(data: &[u8], from: Option<u64>) -> Self {
                match from {
                    Some(start) => {
                        let start = start as usize;
                        let range = format!("bytes {start}-{}/{}", data.len() - 1, data.len());
                        Self { status: 206, headers: vec![("Content-Range".into(), range)], body: data[start..].to_vec(), claimed: None }
                    }
                    None => Self::whole(data),
                }
            }

            /// The whole file, whatever was asked for.
            pub fn whole(data: &[u8]) -> Self {
                Self { status: 200, headers: vec![], body: data.to_vec(), claimed: None }
            }

            pub fn status(status: u16) -> Self {
                Self { status, headers: vec![], body: vec![], claimed: None }
            }
        }

        pub struct Server {
            pub url: String,
            requests: Arc<Mutex<Vec<Request>>>,
        }

        impl Server {
            /// Serves on a free port; `respond` gets each request and how many
            /// came before it. The thread lives as long as the test process.
            pub fn start(respond: impl Fn(&Request, usize) -> Reply + Send + 'static) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let url = format!("http://{}", listener.local_addr().unwrap());
                let requests = Arc::new(Mutex::new(Vec::new()));
                let seen = Arc::clone(&requests);
                std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        let Ok(mut stream) = stream else { continue };
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut line = String::new();
                        reader.read_line(&mut line).unwrap();
                        let path = line.split(' ').nth(1).unwrap_or_default().to_owned();
                        let mut from = None;
                        loop {
                            line.clear();
                            if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                                break;
                            }
                            if let Some((name, value)) = line.trim_end().split_once(':')
                                && name.eq_ignore_ascii_case("range")
                            {
                                from = value.trim().strip_prefix("bytes=").and_then(|r| r.strip_suffix('-')).and_then(|n| n.parse().ok());
                            }
                        }
                        let request = Request { path, from };
                        let n = {
                            let mut seen = seen.lock().unwrap();
                            seen.push(request.clone());
                            seen.len() - 1
                        };
                        let reply = respond(&request, n);
                        let mut head = format!(
                            "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                            reply.status,
                            reply.claimed.unwrap_or(reply.body.len())
                        );
                        for (name, value) in &reply.headers {
                            head.push_str(&format!("{name}: {value}\r\n"));
                        }
                        head.push_str("\r\n");
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&reply.body);
                        let _ = stream.flush();
                        // Dropping the stream closes the connection.
                    }
                });
                Self { url, requests }
            }

            pub fn requests(&self) -> Vec<Request> {
                self.requests.lock().unwrap().clone()
            }
        }
    }

    use crate::models::catalog::{Model, Offer};
    use crate::models::{Licence, WhisperSize};
    use server::{Reply, Request, Server};

    /// A model folder in the temp folder, removed when dropped.
    struct Root(PathBuf);

    impl Root {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("livecap-download-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sha(data: &[u8]) -> Sha256 {
        Sha256(sha2::Sha256::digest(data).into())
    }

    /// Bytes that differ along their length, so a misplaced range shows.
    fn data(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 % 251) as u8).collect()
    }

    const MODEL: &str = "opus-mt-en-fr";

    /// An Opus-MT model of one file, `model.bin`, served at `url`.
    fn offer(url: &str, expected: &[u8]) -> Offer {
        let part = Part {
            url: format!("{url}/{MODEL}/model.bin"),
            bytes: expected.len() as u64,
            sha256: sha(expected),
            unpack: Unpack::File(PathBuf::from(MODEL).join("model.bin")),
        };
        Offer { model: MODEL.parse().unwrap(), bytes: part.bytes, licence: Licence::Mit, base: None, parts: vec![part] }
    }

    fn run(root: &Root, offer: &Offer) -> Result<Vec<Progress>> {
        let mut reports = Vec::new();
        install(&root.0, offer, &AtomicBool::new(false), &mut |p| reports.push(p)).map(|()| reports)
    }

    fn installed(root: &Root) -> Vec<u8> {
        fs::read(root.0.join(MODEL).join("model.bin")).unwrap()
    }

    /// Where a stopped download of `MODEL` waits in staging.
    fn staged(root: &Root) -> PathBuf {
        staging(&root.0, MODEL).join(MODEL).join("model.bin")
    }

    fn froms(server: &Server) -> Vec<Option<u64>> {
        server.requests().iter().map(|r| r.from).collect()
    }

    #[test]
    fn a_download_is_checked_and_moved_into_place() {
        let (root, file) = (Root::new("fresh"), data(3 << 20));
        let served = file.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        let reports = run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(server.requests(), [Request { path: format!("/{MODEL}/model.bin"), from: None }]);
        // Progress about once a megabyte, ending complete.
        assert!(reports.len() >= 3, "{reports:?}");
        assert_eq!(reports.last().map(|p| (p.done, p.total)), Some((file.len() as u64, file.len() as u64)));
        assert!(!root.0.join(".staging").join(MODEL).exists(), "staging is left");
    }

    #[test]
    fn a_stopped_download_continues_where_it_stopped() {
        let (root, file) = (Root::new("resume"), data(100_000));
        fs::create_dir_all(staged(&root).parent().unwrap()).unwrap();
        fs::write(staged(&root), &file[..40_000]).unwrap();
        let served = file.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(froms(&server), [Some(40_000)]);
    }

    #[test]
    fn a_server_that_ignores_the_range_is_read_from_the_start() {
        let (root, file) = (Root::new("norange"), data(100_000));
        fs::create_dir_all(staged(&root).parent().unwrap()).unwrap();
        fs::write(staged(&root), &file[..40_000]).unwrap();
        let served = file.clone();
        let server = Server::start(move |_, _| Reply::whole(&served));
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(froms(&server), [Some(40_000)]);
    }

    #[test]
    fn a_connection_that_drops_is_picked_up_by_another_request() {
        let (root, file) = (Root::new("drop"), data(100_000));
        let served = file.clone();
        let server = Server::start(move |r, n| match n {
            // Promises the whole file, sends a third, and hangs up.
            0 => Reply { claimed: Some(served.len()), ..Reply::ranged(&served[..30_000], None) },
            _ => Reply::ranged(&served, r.from),
        });
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(froms(&server), [None, Some(30_000)]);
    }

    #[test]
    fn a_range_from_the_wrong_place_is_asked_for_again() {
        let (root, file) = (Root::new("badrange"), data(100_000));
        fs::create_dir_all(staged(&root).parent().unwrap()).unwrap();
        fs::write(staged(&root), &file[..40_000]).unwrap();
        let served = file.clone();
        let server = Server::start(move |r, n| match n {
            0 => Reply::ranged(&served, Some(10_000)),
            _ => Reply::ranged(&served, r.from),
        });
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(froms(&server), [Some(40_000), Some(40_000)]);
    }

    /// A damaged file is refused, deleted, and not installed.
    #[test]
    fn a_damaged_download_is_refused_and_deleted() {
        let (root, file) = (Root::new("damaged"), data(100_000));
        let mut damaged = file.clone();
        damaged[50_000] ^= 1;
        let server = Server::start(move |r, _| Reply::ranged(&damaged, r.from));
        let err = run(&root, &offer(&server.url, &file)).unwrap_err();
        assert!(format!("{err:#}").contains("the download is damaged"), "{err:#}");
        assert!(!staged(&root).exists(), "the damaged file is kept");
        assert!(!root.0.join(MODEL).exists(), "the damaged model is installed");
    }

    /// A server that sends more than the file is cut off at its size.
    #[test]
    fn a_server_that_sends_too_much_is_cut_off() {
        let (root, file) = (Root::new("toomuch"), data(100_000));
        let mut longer = file.clone();
        longer.extend(data(50_000));
        let server = Server::start(move |_, _| Reply::whole(&longer));
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
    }

    #[test]
    fn a_missing_file_is_not_asked_for_again() {
        let (root, file) = (Root::new("missing"), data(1_000));
        let server = Server::start(|_, _| Reply::status(404));
        let err = run(&root, &offer(&server.url, &file)).unwrap_err();
        assert!(format!("{err:#}").contains("404"), "{err:#}");
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn a_failing_server_is_given_up_on_after_five_tries() {
        let (root, file) = (Root::new("failing"), data(1_000));
        let server = Server::start(|_, _| Reply::status(503));
        let err = run(&root, &offer(&server.url, &file)).unwrap_err();
        assert!(format!("{err:#}").contains("503"), "{err:#}");
        assert_eq!(server.requests().len(), MAX_FRUITLESS as usize);
    }

    /// A file already complete in staging is checked, not fetched again;
    /// one of the right size but wrong contents is fetched from the start.
    #[test]
    fn a_complete_staged_file_is_checked_before_fetching() {
        let (root, file) = (Root::new("staged"), data(100_000));
        let served = file.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        fs::create_dir_all(staged(&root).parent().unwrap()).unwrap();
        fs::write(staged(&root), &file).unwrap();
        run(&root, &offer(&server.url, &file)).unwrap();
        assert!(server.requests().is_empty());
        assert_eq!(installed(&root), file);

        let mut wrong = file.clone();
        wrong[0] ^= 1;
        fs::create_dir_all(staged(&root).parent().unwrap()).unwrap();
        fs::write(staged(&root), &wrong).unwrap();
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(froms(&server), [None]);
        assert_eq!(installed(&root), file);
    }

    /// Cancelling stops the download and keeps what came, for next time.
    #[test]
    fn a_cancelled_download_keeps_what_came() {
        let (root, file) = (Root::new("cancel"), data(3 << 20));
        let served = file.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        let cancel = AtomicBool::new(false);
        let err = install(&root.0, &offer(&server.url, &file), &cancel, &mut |_| cancel.store(true, Ordering::Relaxed)).unwrap_err();
        assert!(err.is::<Cancelled>(), "{err:#}");
        let kept = fs::metadata(staged(&root)).unwrap().len();
        assert!(kept >= 1 << 20 && kept < file.len() as u64, "{kept} bytes kept");
        assert!(!root.0.join(MODEL).exists());
        // Installing again continues from there.
        run(&root, &offer(&server.url, &file)).unwrap();
        assert_eq!(installed(&root), file);
        assert_eq!(froms(&server).last(), Some(&Some(kept)));
    }

    /// A .tar.bz2 of `entries`, each a path and its contents.
    fn tar_bz2(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast()));
        for (path, contents) in entries {
            let mut header = tar::Header::new_gnu();
            // Written by hand, so a path tar's own checks would refuse can be made.
            let name = &mut header.as_old_mut().name;
            name[..path.len()].copy_from_slice(path.as_bytes());
            header.set_size(contents.len() as u64);
            header.set_mode(0o644);
            header.set_entry_type(tar::EntryType::Regular);
            header.set_cksum();
            builder.append(&header, *contents).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    fn archive_offer(url: &str, archive: &[u8]) -> Offer {
        let part =
            Part { url: format!("{url}/whisper-turbo.tar.bz2"), bytes: archive.len() as u64, sha256: sha(archive), unpack: Unpack::TarBz2 };
        Offer { model: Model::Whisper(WhisperSize::Turbo), bytes: part.bytes, licence: Licence::Mit, base: None, parts: vec![part] }
    }

    #[test]
    fn an_archive_is_unpacked_into_place() {
        let root = Root::new("archive");
        let archive = tar_bz2(&[("whisper-turbo/turbo-tokens.txt", b"tokens"), ("whisper-turbo/silero_vad.onnx", b"vad")]);
        let served = archive.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        run(&root, &archive_offer(&server.url, &archive)).unwrap();
        assert_eq!(fs::read(root.0.join("whisper-turbo").join("turbo-tokens.txt")).unwrap(), b"tokens");
        assert_eq!(fs::read(root.0.join("whisper-turbo").join("silero_vad.onnx")).unwrap(), b"vad");
        assert!(!root.0.join(".staging").join("whisper-turbo").exists(), "staging is left");
    }

    /// Entries that climb out of the folder are never written outside it.
    #[test]
    fn an_archive_cannot_write_outside_the_model_folder() {
        let root = Root::new("hostile");
        let outside = root.0.join("outside.txt");
        let escape = root.0.parent().unwrap().join(format!("livecap-escaped-{}.txt", std::process::id()));
        let escape_name = escape.file_name().unwrap().to_str().unwrap();
        // From the unpacking folder, .staging/whisper-turbo/.unpacking: three
        // levels up is the model folder, four is outside it.
        let up3 = "../../../outside.txt".to_owned();
        let up4 = format!("../../../../{escape_name}");
        let archive = tar_bz2(&[("whisper-turbo/ok.txt", b"ok"), (&up3, b"escaped"), (&up4, b"escaped")]);
        let served = archive.clone();
        let server = Server::start(move |r, _| Reply::ranged(&served, r.from));
        let result = run(&root, &archive_offer(&server.url, &archive));
        let escaped = (outside.exists(), escape.exists());
        let _ = fs::remove_file(&escape);
        assert_eq!(escaped, (false, false), "an entry escaped; install gave {result:?}");
        // The tar crate skips such entries and unpacks the rest.
        result.unwrap();
        assert_eq!(fs::read(root.0.join("whisper-turbo").join("ok.txt")).unwrap(), b"ok");
    }
}
