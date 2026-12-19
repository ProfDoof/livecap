//! Audio as it moves from a capture device to the models.
//!
//! The models only accept mono audio at [`MODEL_RATE`]. That rule lives in the
//! types: [`ModelAudio`] can only be made by a [`Conditioner`], and a
//! `Conditioner` can only be built from the [`DeviceFormat`] its samples were
//! captured in, so audio at the wrong rate or channel count cannot reach a model.

use std::num::{NonZeroU16, NonZeroU32};
use std::time::Duration;

use anyhow::{Context, Result};
use sherpa_onnx::LinearResampler;

/// The sample rate every model in the pipeline expects.
pub const MODEL_RATE: u32 = 16_000;

/// [`MODEL_RATE`] as sherpa-onnx takes it.
pub const MODEL_RATE_I32: i32 = MODEL_RATE.cast_signed();
const _: () = assert!(MODEL_RATE <= i32::MAX.cast_unsigned(), "MODEL_RATE must fit in an i32");

/// How many samples at [`MODEL_RATE`] last `d`, rounded down. Exact, unlike
/// going through seconds as a float, which can land just under a whole sample.
pub fn samples_in(d: Duration) -> usize {
    let n = d.as_nanos() * u128::from(MODEL_RATE) / 1_000_000_000;
    usize::try_from(n).unwrap_or(usize::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleRate(NonZeroU32);

impl SampleRate {
    pub fn new(hz: u32) -> Option<Self> {
        NonZeroU32::new(hz).map(Self)
    }

    pub fn hz(self) -> u32 {
        self.0.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channels(NonZeroU16);

impl Channels {
    pub fn new(count: u16) -> Option<Self> {
        NonZeroU16::new(count).map(Self)
    }

    pub fn count(self) -> usize {
        usize::from(self.0.get())
    }
}

/// The format a device delivers audio in, as negotiated with the OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFormat {
    pub rate: SampleRate,
    pub channels: Channels,
}

impl std::fmt::Display for DeviceFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} Hz, {} ch", self.rate.hz(), self.channels.count())
    }
}

/// Mono audio at [`MODEL_RATE`]. Only a [`Conditioner`] makes these.
#[derive(Debug, Default)]
pub struct ModelAudio(Vec<f32>);

impl ModelAudio {
    pub fn samples(&self) -> &[f32] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A position in the model-rate stream, counted in samples since capture began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct StreamPos(u64);

impl StreamPos {
    pub fn from_samples(samples: u64) -> Self {
        Self(samples)
    }

    pub fn samples(self) -> u64 {
        self.0
    }

    pub fn advanced_by(self, samples: usize) -> Self {
        Self(self.0 + samples as u64)
    }

    pub fn as_duration(self) -> Duration {
        Duration::from_secs_f64(self.0 as f64 / f64::from(MODEL_RATE))
    }
}

/// Converts interleaved device audio into [`ModelAudio`]: downmixes to mono,
/// then resamples to [`MODEL_RATE`] if the device runs at another rate.
pub struct Conditioner {
    channels: usize,
    resampler: Option<LinearResampler>,
    mono: Vec<f32>,
}

impl Conditioner {
    pub fn new(format: DeviceFormat) -> Result<Self> {
        let resampler = if format.rate.hz() == MODEL_RATE {
            None
        } else {
            let from = i32::try_from(format.rate.hz()).context("device sample rate out of range")?;
            Some(
                LinearResampler::create(from, MODEL_RATE_I32)
                    .with_context(|| format!("could not resample {} Hz to {MODEL_RATE} Hz", format.rate.hz()))?,
            )
        };
        Ok(Self { channels: format.channels.count(), resampler, mono: Vec::new() })
    }

    /// Converts one buffer of interleaved samples. A trailing partial frame is ignored.
    pub fn process(&mut self, interleaved: &[f32]) -> ModelAudio {
        self.downmix(interleaved);
        match &self.resampler {
            None => ModelAudio(std::mem::take(&mut self.mono)),
            Some(r) => ModelAudio(r.resample(&self.mono, false)),
        }
    }

    /// Returns whatever the resampler still holds. Call once, when capture ends.
    pub fn flush(self) -> ModelAudio {
        match &self.resampler {
            None => ModelAudio::default(),
            Some(r) => ModelAudio(r.resample(&[], true)),
        }
    }

    fn downmix(&mut self, interleaved: &[f32]) {
        self.mono.clear();
        if self.channels == 1 {
            self.mono.extend_from_slice(interleaved);
            return;
        }
        let scale = 1.0 / self.channels as f32;
        self.mono.extend(interleaved.chunks_exact(self.channels).map(|frame| frame.iter().sum::<f32>() * scale));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_in_is_exact_and_rounds_down() {
        for (ms, samples) in [(0, 0), (300, 4_800), (400, 6_400), (2_000, 32_000), (29_000, 464_000)] {
            assert_eq!(samples_in(Duration::from_millis(ms)), samples, "{ms} ms");
        }
        // One sample lasts 62.5 µs.
        assert_eq!(samples_in(Duration::from_nanos(62_499)), 0);
        assert_eq!(samples_in(Duration::from_nanos(62_500)), 1);
        assert_eq!(samples_in(Duration::MAX), usize::MAX, "saturates");
    }

    fn format(hz: u32, ch: u16) -> DeviceFormat {
        DeviceFormat { rate: SampleRate::new(hz).unwrap(), channels: Channels::new(ch).unwrap() }
    }

    #[test]
    fn mono_at_model_rate_passes_through() {
        let mut c = Conditioner::new(format(MODEL_RATE, 1)).unwrap();
        assert_eq!(c.process(&[0.1, 0.2, 0.3]).samples(), &[0.1, 0.2, 0.3]);
    }

    #[test]
    fn stereo_is_averaged() {
        let mut c = Conditioner::new(format(MODEL_RATE, 2)).unwrap();
        assert_eq!(c.process(&[1.0, 0.0, 0.5, 0.5, 9.0]).samples(), &[0.5, 0.5]);
    }

    #[test]
    fn resampling_48k_gives_a_third_of_the_samples() {
        let mut c = Conditioner::new(format(48_000, 2)).unwrap();
        let second = vec![0.0f32; 48_000 * 2];
        let mut total = c.process(&second).samples().len();
        total += c.flush().samples().len();
        assert!((15_900..=16_100).contains(&total), "got {total}");
    }
}
