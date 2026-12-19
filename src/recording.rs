//! The last minute of what the recognizer heard, kept in memory so a moment
//! that went wrong can be saved and replayed with `livecap file`.
//!
//! Nothing is written to disk until [`Recent::save`] is called. A save is a
//! WAV file of the audio exactly as recognition received it (mono, 16 kHz,
//! after downmixing and resampling), and a text file with the captions and
//! translations of that stretch and a command that replays it.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::audio::{MODEL_RATE, ModelAudio, StreamPos, samples_in};
use crate::caption::{Caption, Final, Text};
use crate::session::Event;
use crate::translate::{Lang, Translation};

/// The local time's offset from UTC, read at startup.
static LOCAL_OFFSET: std::sync::OnceLock<time::UtcOffset> = std::sync::OnceLock::new();

/// Reads the local time's offset from UTC, for naming recordings where the
/// time cannot be read later. Call it before starting any thread: on macOS
/// and Linux the `time` crate will not read the offset once there are
/// several (Windows has no such limit).
pub fn note_local_offset() {
    if let Ok(offset) = time::UtcOffset::current_local_offset() {
        let _ = LOCAL_OFFSET.set(offset);
    }
}

/// The local time now. Where the `time` crate can read the offset (always on
/// Windows), it follows daylight saving and time zone changes in a session
/// that runs for days; elsewhere it uses the offset read at startup.
fn local_now() -> time::OffsetDateTime {
    time::OffsetDateTime::now_local()
        .unwrap_or_else(|_| time::OffsetDateTime::now_utc().to_offset(*LOCAL_OFFSET.get().unwrap_or(&time::UtcOffset::UTC)))
}

/// How much audio is kept.
pub const KEEP: Duration = Duration::from_secs(60);

/// The folder saves go to by default: `recordings` in the local data folder.
pub fn default_dir() -> Result<PathBuf> {
    crate::folders::local("recordings")
}

/// The recent audio of one session, and its settled captions.
pub struct Recent {
    /// How the session was set up, as `livecap file` flags.
    flags: String,
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    samples: VecDeque<f32>,
    /// One past the newest sample: how far into the session the audio reaches.
    end: StreamPos,
    lines: VecDeque<Line>,
}

struct Line {
    caption: Final,
    translations: BTreeMap<Lang, Result<Text, String>>,
}

impl Kept {
    /// Where the kept audio starts in the session.
    fn start(&self) -> StreamPos {
        StreamPos::from_samples(self.end.samples() - self.samples.len() as u64)
    }
}

impl Recent {
    /// `flags`: the `livecap file` flags that set a session up the same way.
    pub fn new(flags: String) -> Self {
        Self { flags, kept: Mutex::default() }
    }

    /// Adds audio as recognition receives it, forgetting what is older than [`KEEP`].
    pub fn push(&self, audio: &ModelAudio) {
        let mut kept = self.kept.lock().unwrap();
        kept.samples.extend(audio.samples());
        kept.end = kept.end.advanced_by(audio.samples().len());
        let excess = kept.samples.len().saturating_sub(samples_in(KEEP));
        kept.samples.drain(..excess);
        let start = kept.start().as_duration();
        while kept.lines.front().is_some_and(|l| l.caption.span.start().as_duration() + l.caption.span.length() < start) {
            kept.lines.pop_front();
        }
    }

    /// Notes settled captions and their translations; partials are not kept.
    pub fn note(&self, event: &Event) {
        let mut kept = self.kept.lock().unwrap();
        match event {
            Event::Caption(Caption::Final(f)) => kept.lines.push_back(Line { caption: f.clone(), translations: BTreeMap::new() }),
            Event::Translated(Translation::Final(t)) => {
                if let Some(line) = kept.lines.iter_mut().rev().find(|l| l.caption.utterance == t.source.utterance) {
                    line.translations.insert(t.target.clone(), t.outcome.clone());
                }
            }
            Event::Caption(Caption::Partial(_) | Caption::Ended(_)) | Event::Translated(Translation::Partial(_)) => {}
        }
    }

    /// Whether no audio has been heard yet, so there is nothing to save.
    pub fn is_empty(&self) -> bool {
        self.kept.lock().unwrap().samples.is_empty()
    }

    /// Writes the kept audio and captions into `dir`, named by the local
    /// time, and returns the WAV file's path.
    pub fn save(&self, dir: &Path) -> Result<PathBuf> {
        let (samples, start, text) = {
            let kept = self.kept.lock().unwrap();
            if kept.samples.is_empty() {
                bail!("nothing has been heard yet");
            }
            let samples: Vec<f32> = kept.samples.iter().copied().collect();
            (samples, kept.start(), self.describe(&kept))
        };
        fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
        let now = local_now();
        let stamp = now.format(time::macros::format_description!("[year]-[month]-[day]_[hour]-[minute]-[second]"))?;
        let when = now.format(time::macros::format_description!(
            "[year]-[month]-[day] [hour]:[minute]:[second] [offset_hour sign:mandatory]:[offset_minute]"
        ))?;
        let (wav, file) = new_file(dir, &format!("livecap-{stamp}"))?;
        write_wav(file, &samples).with_context(|| format!("could not write {}", wav.display()))?;
        // The full path, quoted, so the line can be pasted into any terminal.
        let path = std::path::absolute(&wav).unwrap_or_else(|_| wav.clone());
        let at = start.as_duration().as_secs_f64();
        let secs = samples.len() as f64 / f64::from(MODEL_RATE);
        let header = format!(
            "livecap recording, saved {when}\n\
             Audio: {secs:.1} s, mono {MODEL_RATE} Hz, as recognition heard it; it starts {at:.1} s into the session.\n\
             Replay: livecap file \"{}\" {}\n\n",
            path.display(),
            self.flags
        );
        let txt = wav.with_extension("txt");
        fs::write(&txt, header + &text).with_context(|| format!("could not write {}", txt.display()))?;
        Ok(wav)
    }

    /// The captions of the kept stretch, timed from its start.
    fn describe(&self, kept: &Kept) -> String {
        let start = kept.start().as_duration();
        let mut out = String::new();
        for line in &kept.lines {
            let at = line.caption.span.start().as_duration().saturating_sub(start).as_secs_f64();
            let _ = writeln!(out, "[{at:>6.1} s] {}", line.caption.text);
            for (lang, outcome) in &line.translations {
                match outcome {
                    Ok(text) => _ = writeln!(out, "           {lang}: {text}"),
                    Err(e) => _ = writeln!(out, "           {lang}: translation failed: {e}"),
                }
            }
        }
        if kept.lines.is_empty() {
            out.push_str("(No settled captions in this stretch.)\n");
        }
        out
    }
}

/// Creates `<stem>.wav` in `dir`, or `<stem>-2.wav` and so on if it is
/// taken, so two saves in the same second both stay.
fn new_file(dir: &Path, stem: &str) -> Result<(PathBuf, fs::File)> {
    for n in 1..1000 {
        let name = if n == 1 { format!("{stem}.wav") } else { format!("{stem}-{n}.wav") };
        let path = dir.join(name);
        match fs::File::create_new(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("could not create {}", path.display())),
        }
    }
    bail!("too many recordings named {stem} in {}", dir.display())
}

/// Writes mono 16-bit PCM at [`MODEL_RATE`].
fn write_wav(file: fs::File, samples: &[f32]) -> io::Result<()> {
    let data_len = u32::try_from(samples.len() * 2).map_err(io::Error::other)?;
    let mut out = BufWriter::new(file);
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + data_len).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?; // format chunk size
    out.write_all(&1u16.to_le_bytes())?; // PCM
    out.write_all(&1u16.to_le_bytes())?; // mono
    out.write_all(&MODEL_RATE.to_le_bytes())?;
    out.write_all(&(MODEL_RATE * 2).to_le_bytes())?; // bytes per second
    out.write_all(&2u16.to_le_bytes())?; // bytes per frame
    out.write_all(&16u16.to_le_bytes())?; // bits per sample
    out.write_all(b"data")?;
    out.write_all(&data_len.to_le_bytes())?;
    for &s in samples {
        out.write_all(&pcm16(s).to_le_bytes())?;
    }
    out.flush()
}

/// A sample as 16-bit PCM: clipped to full scale, then rounded toward zero.
#[expect(clippy::cast_possible_truncation, reason = "clamped to ±32767 first; a float `as` an integer saturates anyway")]
fn pcm16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{Channels, Conditioner, DeviceFormat, SampleRate};

    fn audio(secs: u32) -> ModelAudio {
        let format = DeviceFormat { rate: SampleRate::new(MODEL_RATE).unwrap(), channels: Channels::new(1).unwrap() };
        Conditioner::new(format).unwrap().process(&vec![0.25; (secs * MODEL_RATE) as usize])
    }

    #[test]
    fn keeps_only_the_last_minute() {
        let recent = Recent::new(String::new());
        for _ in 0..7 {
            recent.push(&audio(10));
        }
        let kept = recent.kept.lock().unwrap();
        assert_eq!(kept.samples.len(), samples_in(KEEP));
        assert_eq!(kept.start().as_duration(), Duration::from_secs(10));
    }

    #[test]
    fn saves_a_wav_that_reads_back() {
        let dir = std::env::temp_dir().join(format!("livecap-recording-test-{}", std::process::id()));
        let recent = Recent::new("--from en".into());
        assert!(recent.save(&dir).is_err(), "nothing heard yet");
        recent.push(&audio(2));
        let wav = recent.save(&dir).unwrap();
        let read = sherpa_onnx::Wave::read(&wav.to_string_lossy()).unwrap();
        assert_eq!(read.sample_rate(), crate::audio::MODEL_RATE_I32);
        assert_eq!(read.samples().len(), 2 * MODEL_RATE as usize);
        assert!((read.samples()[0] - 0.25).abs() < 1e-3);
        let txt = fs::read_to_string(wav.with_extension("txt")).unwrap();
        assert!(txt.contains(&format!("Replay: livecap file \"{}\" --from en", wav.display())), "{txt}");
        // A second save in the same second keeps the first.
        let again = recent.save(&dir).unwrap();
        assert_ne!(again, wav);
        assert!(wav.exists() && again.exists());
        let _ = fs::remove_dir_all(dir);
    }
}
