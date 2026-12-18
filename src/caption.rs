//! Captions coming out of speech recognition.
//!
//! A [`Partial`] is a guess about speech still in progress and will be replaced.
//! A [`Final`] is settled. They are separate types so that later stages, such as
//! translation, can demand a `Final` and never spend time on a guess.

use crate::audio::StreamPos;

/// Caption text, trimmed and never empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text(String);

impl Text {
    pub fn new(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then(|| Self(trimmed.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where in the stream a caption's speech lies. `start <= end` always holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: StreamPos,
    end: StreamPos,
}

impl Span {
    pub fn new(start: StreamPos, end: StreamPos) -> Option<Self> {
        (start <= end).then_some(Self { start, end })
    }

    pub fn start(self) -> StreamPos {
        self.start
    }

    /// How long the speech lasted.
    pub fn length(self) -> std::time::Duration {
        self.end.as_duration() - self.start.as_duration()
    }
}

/// One stretch of speech, from when the VAD hears it start until it ends.
/// Its partials and its final carry the same `Utterance`, and later speech
/// always has a larger one, so captions and their translations are matched
/// by it rather than by where they happen to start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utterance(u64);

impl Utterance {
    pub fn first() -> Self {
        Self(0)
    }

    pub fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

/// The current best guess for speech that has not ended yet.
#[derive(Clone, Debug)]
pub struct Partial {
    pub utterance: Utterance,
    pub text: Text,
}

/// Recognised speech that will not change again.
#[derive(Clone, Debug)]
pub struct Final {
    pub utterance: Utterance,
    pub text: Text,
    pub span: Span,
    /// How long after the speech ended the text was ready.
    pub latency: std::time::Duration,
}

#[derive(Clone, Debug)]
pub enum Caption {
    Partial(Partial),
    Final(Final),
    /// Speech that had partials ended without a final: too short for one, or
    /// its final heard no words. Its partials should no longer be shown.
    Ended(Utterance),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_text_is_rejected() {
        assert!(Text::new("  \n").is_none());
        assert_eq!(Text::new("  hi ").unwrap().as_str(), "hi");
    }

    #[test]
    fn reversed_span_is_rejected() {
        let a = StreamPos::from_samples(10);
        let b = StreamPos::from_samples(20);
        assert!(Span::new(b, a).is_none());
        assert!(Span::new(a, b).is_some());
    }
}
