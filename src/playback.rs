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
type Queue = Arc<Mutex<Queued>>;

/// Whole phrases, so queuing one only moves it: the audio thread, which takes
/// the same lock, never waits while a phrase is copied in.
#[derive(Default)]
struct Queued {
    /// The phrase being heard first, so a skip can keep that one whole.
    phrases: VecDeque<Vec<f32>>,
    /// How much of the first phrase has been heard.
    heard: usize,
    /// Samples not yet heard, in all phrases.
    left: usize,
}

impl Queued {
    fn pop(&mut self) -> Option<f32> {
        let phrase = self.phrases.front()?;
        let sample = phrase[self.heard];
        self.heard += 1;
        self.left -= 1;
        if self.heard == phrase.len() {
            self.phrases.pop_front();
            self.heard = 0;
        }
        Some(sample)
    }

    fn push(&mut self, samples: Vec<f32>) {
        if !samples.is_empty() {
            self.left += samples.len();
            self.phrases.push_back(samples);
        }
    }

    fn skip_waiting(&mut self) -> usize {
        let dropped = self.phrases.len().saturating_sub(1);
        self.phrases.truncate(1);
        self.left = self.phrases.front().map_or(0, |p| p.len() - self.heard);
        dropped
    }

    fn clear(&mut self) {
        // Freed on the caller's thread, not the audio thread.
        let _ = std::mem::take(&mut self.phrases);
        self.heard = 0;
        self.left = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipping_keeps_the_rest_of_the_phrase_being_heard() {
        let mut queued = Queued::default();
        queued.push(vec![1.0; 4]);
        queued.push(vec![2.0; 3]);
        queued.push(Vec::new());
        queued.push(vec![3.0; 2]);
        assert_eq!(queued.pop(), Some(1.0));
        assert_eq!(queued.skip_waiting(), 2);
        assert_eq!(Vec::from_iter(std::iter::from_fn(|| queued.pop())), [1.0; 3]);
        assert_eq!(queued.skip_waiting(), 0);
        // Nothing playing: the next phrase is whole.
        queued.push(vec![4.0; 2]);
        assert_eq!(queued.left, 2);
        assert_eq!(queued.phrases, [vec![4.0; 2]]);
        queued.push(vec![5.0; 3]);
        assert_eq!(queued.pop(), Some(4.0));
        assert_eq!(queued.left, 4);
        queued.clear();
        assert_eq!((queued.pop(), queued.left), (None, 0));
    }
}

/// An output device being played into. Silence when there is nothing to say.
pub struct Output {
    _stream: cpal::Stream,
    queue: Queue,
    format: DeviceFormat,
}

impl Output {
    /// Opens the output device whose name matches `wanted`, or the default.
    pub fn open(wanted: Option<&str>) -> Result<Self> {
        let host = cpal::default_host();
        let device = pick(host.output_devices()?, host.default_output_device(), wanted, "output")?;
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
        Ok(Self { _stream: stream, queue, format })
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
        self.queue.lock().unwrap().push(samples);
        Ok(())
    }

    /// How long until everything queued has been heard.
    pub fn backlog(&self) -> Duration {
        self.duration(self.queue.lock().unwrap().left)
    }

    /// Drops the phrases not yet begun, keeping the rest of the one being
    /// heard, so nobody hears half a word. Returns how many were dropped.
    pub fn skip_waiting(&self) -> usize {
        self.queue.lock().unwrap().skip_waiting()
    }

    /// Drops everything not yet heard, even the rest of the phrase being heard.
    pub fn clear(&self) {
        // Taken out under the lock, freed after it.
        let old = std::mem::take(&mut *self.queue.lock().unwrap());
        drop(old);
    }

    fn duration(&self, samples: usize) -> Duration {
        Duration::from_secs_f64(samples as f64 / f64::from(self.format.rate.hz()))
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
                let s = queue.pop().unwrap_or(0.0);
                frame.fill(T::from_sample(s));
            }
        },
        |err| eprintln!("output stream error: {err}"),
        None,
    )?;
    Ok(stream)
}
