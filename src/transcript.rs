//! The captions shown on screen, built up from session events.
//!
//! Finals become permanent lines, and each line collects its translations as
//! they arrive, however late and in whatever order. Below them is the speech
//! still in progress: the newest partial and any translations of it.

use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroUsize;

use crate::caption::{Caption, Final, Partial, Text};
use crate::session::Event;
use crate::translate::{Lang, Translation};

/// A settled caption and the translations that have arrived for it.
pub struct Line {
    pub caption: Final,
    pub translations: BTreeMap<Lang, Result<Text, String>>,
}

/// Speech still in progress.
pub struct Live {
    pub caption: Partial,
    pub translations: BTreeMap<Lang, Text>,
}

pub struct Transcript {
    lines: VecDeque<Line>,
    live: Option<Live>,
    /// The most lines kept; older ones are forgotten.
    keep: NonZeroUsize,
}

impl Transcript {
    pub fn new(keep: NonZeroUsize) -> Self {
        Self { lines: VecDeque::new(), live: None, keep }
    }

    pub fn lines(&self) -> impl DoubleEndedIterator<Item = &Line> {
        self.lines.iter()
    }

    pub fn live(&self) -> Option<&Live> {
        self.live.as_ref()
    }

    pub fn clear(&mut self) {
        self.lines.clear();
        self.live = None;
    }

    pub fn apply(&mut self, event: &Event) {
        match event {
            Event::Caption(Caption::Partial(p)) => match &mut self.live {
                // Same speech, a better guess: keep the older translations until new ones arrive.
                Some(live) if live.caption.utterance == p.utterance => live.caption = p.clone(),
                _ => self.live = Some(Live { caption: p.clone(), translations: BTreeMap::new() }),
            },
            Event::Caption(Caption::Final(f)) => {
                // The partial was a guess at this same speech; it is now settled.
                self.live = None;
                self.lines.push_back(Line { caption: f.clone(), translations: BTreeMap::new() });
                while self.lines.len() > self.keep.get() {
                    self.lines.pop_front();
                }
            }
            // Speech that gave no final: its guess goes.
            Event::Caption(Caption::Ended(u)) => {
                if self.live.as_ref().is_some_and(|live| live.caption.utterance == *u) {
                    self.live = None;
                }
            }
            Event::Translated(Translation::Final(t)) => {
                let utterance = t.source.utterance;
                if let Some(line) = self.lines.iter_mut().rev().find(|l| l.caption.utterance == utterance) {
                    line.translations.insert(t.target.clone(), t.outcome.clone());
                }
            }
            Event::Translated(Translation::Partial(t)) => {
                if let Some(live) = &mut self.live
                    && live.caption.utterance == t.source.utterance
                {
                    live.translations.insert(t.target.clone(), t.outcome.clone());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::audio::StreamPos;
    use crate::caption::{Span, Utterance};
    use crate::translate::Translated;

    /// The `n`th utterance, which starts `n` seconds in.
    fn utterance(n: u64) -> Utterance {
        (0..n).fold(Utterance::first(), |u, _| u.next())
    }
    fn span(n: u64) -> Span {
        let at = StreamPos::from_samples(n * 16_000);
        Span::new(at, at).unwrap()
    }
    fn text(t: &str) -> Text {
        Text::new(t).unwrap()
    }
    fn partial(t: &str, n: u64) -> Event {
        Event::Caption(Caption::Partial(Partial { utterance: utterance(n), text: text(t) }))
    }
    fn final_(t: &str, n: u64) -> Final {
        Final { utterance: utterance(n), text: text(t), span: span(n), latency: Duration::ZERO }
    }
    fn translated_final(source: Final, lang: &str, t: &str) -> Event {
        Event::Translated(Translation::Final(Translated {
            source,
            target: lang.parse().unwrap(),
            outcome: Ok(text(t)),
            took: Duration::ZERO,
        }))
    }

    #[test]
    fn late_translations_find_their_own_line() {
        let mut tr = Transcript::new(NonZeroUsize::new(10).unwrap());
        let (one, two) = (final_("one", 0), final_("two", 1));
        tr.apply(&Event::Caption(Caption::Final(one.clone())));
        tr.apply(&Event::Caption(Caption::Final(two.clone())));
        tr.apply(&translated_final(two, "fr", "deux"));
        tr.apply(&translated_final(one, "fr", "un"));
        let got: Vec<_> = tr
            .lines()
            .map(|l| (l.caption.text.to_string(), l.translations[&"fr".parse().unwrap()].clone().unwrap().to_string()))
            .collect();
        assert_eq!(got, [("one".into(), "un".into()), ("two".into(), "deux".into())]);
    }

    #[test]
    fn partial_translations_of_finished_speech_are_ignored() {
        let mut tr = Transcript::new(NonZeroUsize::new(10).unwrap());
        tr.apply(&partial("hel", 0));
        tr.apply(&Event::Caption(Caption::Final(final_("hello", 0))));
        tr.apply(&partial("wor", 1));
        let stale = Partial { utterance: utterance(0), text: text("hel") };
        tr.apply(&Event::Translated(Translation::Partial(Translated {
            source: stale,
            target: "fr".parse().unwrap(),
            outcome: text("bonj"),
            took: Duration::ZERO,
        })));
        let live = tr.live().unwrap();
        assert_eq!(live.caption.text.to_string(), "wor");
        assert!(live.translations.is_empty());
    }

    #[test]
    fn speech_that_ends_without_a_final_stops_showing() {
        let mut tr = Transcript::new(NonZeroUsize::new(10).unwrap());
        tr.apply(&partial("uh", 0));
        // A later utterance's end leaves the current guess alone.
        tr.apply(&Event::Caption(Caption::Ended(utterance(1))));
        assert!(tr.live().is_some());
        tr.apply(&Event::Caption(Caption::Ended(utterance(0))));
        assert!(tr.live().is_none());
        assert_eq!(tr.lines().count(), 0);
    }

    #[test]
    fn keeps_only_the_newest_lines() {
        let mut tr = Transcript::new(NonZeroUsize::new(2).unwrap());
        for (i, t) in ["a", "b", "c"].iter().enumerate() {
            tr.apply(&Event::Caption(Caption::Final(final_(t, i as u64))));
        }
        let got: Vec<_> = tr.lines().map(|l| l.caption.text.to_string()).collect();
        assert_eq!(got, ["b", "c"]);
    }
}
