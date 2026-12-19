//! Audio capture through cpal, on macOS and Windows alike.
//!
//! System audio uses cpal's loopback support: opening an *output* device for
//! input records what it plays (Core Audio process taps on macOS 14.6+, WASAPI
//! loopback on Windows).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};
use crossbeam_channel::{Receiver, Sender, bounded};

use crate::audio::{Channels, DeviceFormat, SampleRate};

/// About 2.5 s of 10 ms callbacks: enough to ride out a slow decode without
/// letting latency pile up unseen.
const QUEUE_CAPACITY: usize = 256;

/// Where audio comes from, without naming a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
pub enum SourceKind {
    /// What the computer is playing.
    #[default]
    System,
    /// A microphone.
    Mic,
}

#[derive(Clone, Debug)]
pub enum Source {
    /// What an output device is playing. `None` means the default output.
    System { device: Option<String> },
    /// A microphone. `None` means the default input.
    Microphone { device: Option<String> },
    /// A WAV file, for trying the app out or measuring it without anyone talking.
    File { path: PathBuf, pace: Pace },
}

/// How fast a file is played.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    /// At normal speed, as a live source would deliver it, so delays are realistic.
    Live,
    /// As fast as recognition keeps up.
    Fast,
}

impl Source {
    pub fn new(kind: SourceKind, device: Option<String>) -> Self {
        match kind {
            SourceKind::System => Self::System { device },
            SourceKind::Mic => Self::Microphone { device },
        }
    }
}

/// A running capture. Dropping it stops the device and closes its [`DeviceStream`].
pub struct Capture {
    _feed: Feed,
    dropped: Arc<AtomicU64>,
    pub device_name: String,
}

/// What keeps audio coming; dropping it stops the audio.
enum Feed {
    Device { _stream: cpal::Stream },
    File { _stop: StopOnDrop },
}

struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Capture {
    /// Buffers thrown away because the pipeline fell behind.
    pub fn dropped_buffers(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Interleaved buffers from a capture, paired with the format they are in.
pub struct DeviceStream {
    pub format: DeviceFormat,
    pub buffers: Receiver<Vec<f32>>,
}

pub fn start(source: &Source) -> Result<(Capture, DeviceStream)> {
    let host = cpal::default_host();
    let (device, supported, failure) = match source {
        Source::File { path, pace } => return play_file(path, *pace),
        Source::System { device } => {
            let device = pick(host.output_devices()?, host.default_output_device(), device.as_deref(), "output")?;
            let config = device.default_output_config().context("output device has no default format")?;
            let failure = "could not capture system audio. On macOS, allow this terminal under \
                 System Settings > Privacy & Security > Screen & System Audio Recording";
            (device, config, failure)
        }
        Source::Microphone { device } => {
            let device = pick(host.input_devices()?, host.default_input_device(), device.as_deref(), "input")?;
            let config = device.default_input_config().context("microphone has no default format")?;
            (device, config, "could not open the microphone")
        }
    };

    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();
    let format = DeviceFormat {
        rate: SampleRate::new(config.sample_rate).ok_or_else(|| anyhow!("device reports a 0 Hz sample rate"))?,
        channels: Channels::new(config.channels).ok_or_else(|| anyhow!("device reports 0 channels"))?,
    };

    let (tx, rx) = bounded(QUEUE_CAPACITY);
    let dropped = Arc::new(AtomicU64::new(0));
    let stream = match sample_format {
        SampleFormat::F32 => build::<f32>(&device, config, tx, dropped.clone()),
        SampleFormat::I16 => build::<i16>(&device, config, tx, dropped.clone()),
        SampleFormat::I32 => build::<i32>(&device, config, tx, dropped.clone()),
        SampleFormat::U16 => build::<u16>(&device, config, tx, dropped.clone()),
        other => bail!("unsupported sample format {other}"),
    }
    .context(failure)?;
    stream.play().context("could not start the audio stream")?;

    let capture = Capture { _feed: Feed::Device { _stream: stream }, dropped, device_name: device.to_string() };
    Ok((capture, DeviceStream { format, buffers: rx }))
}

/// Plays a WAV file into a stream 10 ms at a time, as a device would. Unlike
/// a device, it waits for the pipeline rather than dropping audio.
fn play_file(path: &std::path::Path, pace: Pace) -> Result<(Capture, DeviceStream)> {
    let wave = sherpa_onnx::Wave::read(&path.to_string_lossy())
        .with_context(|| format!("could not read {} as a WAV file", path.display()))?;
    let format = DeviceFormat {
        rate: SampleRate::new(u32::try_from(wave.sample_rate())?).context("WAV has a 0 Hz sample rate")?,
        // sherpa-onnx's reader returns the first channel only.
        channels: Channels::new(1).expect("1 is not 0"),
    };
    // It is sent in hundredths of a second.
    if format.rate.hz() < 100 {
        bail!("{} has a sample rate of {} Hz, too low for speech", path.display(), format.rate.hz());
    }
    let samples = wave.samples().to_vec();
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = bounded(QUEUE_CAPACITY);
    let stopped = stop.clone();
    thread::Builder::new().name("play-file".into()).spawn(move || {
        let chunk = (format.rate.hz() / 100) as usize;
        for buffer in samples.chunks(chunk) {
            if stopped.load(Ordering::Relaxed) || tx.send(buffer.to_vec()).is_err() {
                break;
            }
            if pace == Pace::Live {
                thread::sleep(Duration::from_millis(10));
            }
        }
    })?;
    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    let capture = Capture { _feed: Feed::File { _stop: StopOnDrop(stop) }, dropped: Arc::default(), device_name: name };
    Ok((capture, DeviceStream { format, buffers: rx }))
}

fn build<T>(
    device: &cpal::Device,
    config: StreamConfig,
    tx: Sender<Vec<f32>>,
    dropped: Arc<AtomicU64>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream::<T, _, _>(
        config,
        move |data: &[T], _| {
            let buffer: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
            // Never block the audio thread: if the pipeline is behind, drop and count.
            if tx.try_send(buffer).is_err() {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        },
        |err| {
            // A glitch of a few milliseconds, not a failure: WASAPI loopback
            // reports one whenever sound resumes after silence, and the
            // captions carry on. Logging it made a clean run look broken.
            if err.kind() != cpal::ErrorKind::Xrun {
                eprintln!("audio stream error: {err}");
            }
        },
        None,
    )?;
    Ok(stream)
}

pub(crate) fn pick(
    devices: impl Iterator<Item = cpal::Device>,
    default: Option<cpal::Device>,
    wanted: Option<&str>,
    kind: &str,
) -> Result<cpal::Device> {
    match wanted {
        None => default.ok_or_else(|| anyhow!("no default {kind} device")),
        Some(wanted) => {
            // The device of exactly that name, else the only one whose name
            // contains it: never a guess between several.
            let needle = wanted.to_lowercase();
            let mut matching: Vec<cpal::Device> =
                devices.into_iter().filter(|d| d.to_string().to_lowercase().contains(&needle)).collect();
            if let Some(i) = matching.iter().position(|d| d.to_string().to_lowercase() == needle) {
                return Ok(matching.swap_remove(i));
            }
            match matching.len() {
                0 => bail!("no {kind} device matching {wanted:?}; run `livecap devices`"),
                1 => Ok(matching.remove(0)),
                _ => {
                    let names: Vec<String> = matching.iter().map(|d| format!("  {d}")).collect();
                    bail!("several {kind} devices match {wanted:?}; give more of the name:\n{}", names.join("\n"))
                }
            }
        }
    }
}

/// Names of the devices a source of this kind can use, the default first.
pub fn device_names(kind: SourceKind) -> Result<Vec<String>> {
    let host = cpal::default_host();
    let (default, devices) = match kind {
        SourceKind::System => (host.default_output_device(), host.output_devices()?),
        SourceKind::Mic => (host.default_input_device(), host.input_devices()?),
    };
    let default = default.map(|d| d.to_string());
    let mut names: Vec<String> = devices.map(|d| d.to_string()).filter(|n| Some(n) != default.as_ref()).collect();
    names.splice(0..0, default);
    Ok(names)
}

pub fn list_devices() -> Result<()> {
    let host = cpal::default_host();
    let default_out = host.default_output_device().map(|d| d.to_string());
    let default_in = host.default_input_device().map(|d| d.to_string());

    println!("Output devices (use with --source system --device NAME, or speak --output NAME):");
    for d in host.output_devices()? {
        let name = d.to_string();
        let mark = if Some(&name) == default_out.as_ref() { " (default)" } else { "" };
        println!("  {name}{mark}");
    }
    println!("\nMicrophones (use with --source mic --device NAME):");
    for d in host.input_devices()? {
        let name = d.to_string();
        let mark = if Some(&name) == default_in.as_ref() { " (default)" } else { "" };
        println!("  {name}{mark}");
    }
    Ok(())
}
