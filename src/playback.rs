//! Playing speech into an output device, such as a virtual microphone
//! (BlackHole on macOS, VB-CABLE on Windows) that a meeting app listens to.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};
use sherpa_onnx::LinearResampler;

use crate::audio::{Channels, DeviceFormat, SampleRate};
use crate::capture::pick;
use crate::speak::Speech;

/// Speech waiting to be heard, at the device's rate. Shared with the audio thread.
type Queue = Arc<Mutex<VecDeque<f32>>>;

/// An output device being played into. Silence when there is nothing to say.
pub struct Output {
    _stream: cpal::Stream,
    queue: Queue,
    format: DeviceFormat,
    pub device_name: String,
}

impl Output {
    /// Opens the output device whose name matches `wanted`.
    pub fn open(wanted: &str) -> Result<Self> {
        let host = cpal::default_host();
        let device = pick(host.output_devices()?, None, Some(wanted), "output")?;
        let supported = device.default_output_config().context("the output device has no default format")?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let format = DeviceFormat {
            rate: SampleRate::new(config.sample_rate).ok_or_else(|| anyhow!("the output device reports 0 Hz"))?,
            channels: Channels::new(config.channels).ok_or_else(|| anyhow!("the output device reports 0 channels"))?,
        };
        let queue = Queue::default();
        let stream = match sample_format {
            SampleFormat::F32 => build::<f32>(&device, config, queue.clone()),
            SampleFormat::I16 => build::<i16>(&device, config, queue.clone()),
            SampleFormat::I32 => build::<i32>(&device, config, queue.clone()),
            SampleFormat::U16 => build::<u16>(&device, config, queue.clone()),
            other => bail!("unsupported sample format {other}"),
        }
        .context("could not open the output device")?;
        stream.play().context("could not start the output device")?;
        Ok(Self { _stream: stream, queue, format, device_name: format!("{} ({format})", device) })
    }

    /// Queues speech to be heard after anything already queued.
    pub fn play(&self, speech: &Speech) -> Result<()> {
        let samples = if speech.rate() == self.format.rate {
            speech.samples().to_vec()
        } else {
            let to = i32::try_from(self.format.rate.hz())?;
            LinearResampler::create(i32::try_from(speech.rate().hz())?, to)
                .context("could not resample speech for the output device")?
                .resample(speech.samples(), true)
        };
        self.queue.lock().unwrap().extend(samples);
        Ok(())
    }

    /// How long until everything queued has been heard.
    pub fn backlog(&self) -> Duration {
        let samples = self.queue.lock().unwrap().len();
        Duration::from_secs_f64(samples as f64 / f64::from(self.format.rate.hz()))
    }

    /// Drops everything not yet heard.
    pub fn clear(&self) {
        self.queue.lock().unwrap().clear();
    }
}

/// Every channel gets the same mono speech, so the listening app hears it
/// whichever channels it takes.
fn build<T>(device: &cpal::Device, config: StreamConfig, queue: Queue) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    let stream = device.build_output_stream::<T, _, _>(
        config,
        move |out: &mut [T], _| {
            let mut queue = queue.lock().unwrap();
            for frame in out.chunks_mut(channels) {
                let s = queue.pop_front().unwrap_or(0.0);
                frame.fill(T::from_sample(s));
            }
        },
        |err| eprintln!("output stream error: {err}"),
        None,
    )?;
    Ok(stream)
}
