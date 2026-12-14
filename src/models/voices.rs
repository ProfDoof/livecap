//! The Piper voices that can be downloaded, with each voice's licence terms
//! in its type.
//!
//! build.rs turns data/piper-voices.toml (written by tools/voice-catalog)
//! into a `static` per voice, typed [`PiperVoice<AnyUse>`],
//! [`PiperVoice<WithRules>`] or [`PiperVoice<NonCommercial>`] from its
//! licence and the licence of the voice it was trained from. Nothing else can
//! make a `PiperVoice`, so a voice's terms are fixed when livecap is built,
//! and a non-commercial voice can only be opened with a [`NonCommercialUse`].

use std::marker::PhantomData;

use super::catalog::Sha256;
use super::licence::{Licence, Terms};
#[cfg(test)]
use super::licence::terms_of;

/// Terms on a voice's type: [`AnyUse`], [`WithRules`] or [`NonCommercial`].
pub trait Permission: sealed::Sealed + 'static {
    const TERMS: Terms;
    /// What it takes to use a voice under these terms.
    type Permit;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::AnyUse {}
    impl Sealed for super::WithRules {}
    impl Sealed for super::NonCommercial {}
}

/// A voice anyone may use for anything.
#[derive(Debug)]
pub struct AnyUse;
/// A voice for any use apart from those its licence bans.
#[derive(Debug)]
pub struct WithRules;
/// A voice only for non-commercial use.
#[derive(Debug)]
pub struct NonCommercial;

impl Permission for AnyUse {
    const TERMS: Terms = Terms::AnyUse;
    type Permit = ();
}
impl Permission for WithRules {
    const TERMS: Terms = Terms::WithRules;
    type Permit = ();
}
impl Permission for NonCommercial {
    const TERMS: Terms = Terms::NonCommercial;
    type Permit = NonCommercialUse;
}

/// The user's word that they use livecap only for non-commercial purposes,
/// which non-commercial voices need.
#[derive(Clone, Copy, Debug)]
pub struct NonCommercialUse(());

impl NonCommercialUse {
    /// Only for where the user says so: the window's setting, saved once they
    /// confirm it, or `--non-commercial` on the command line.
    pub fn agreed_by_user() -> Self {
        Self(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Quality {
    XLow,
    Low,
    Medium,
    High,
}

impl Quality {
    pub fn name(self) -> &'static str {
        match self {
            Self::XLow => "x-low",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// What is known about a voice, whatever its terms.
#[derive(Debug)]
pub struct PiperInfo {
    /// As sherpa-onnx names it: `es_ES-davefx-medium`.
    pub id: &'static str,
    /// A language code that parses as a `Lang`: `es-ES`.
    pub lang: &'static str,
    /// In English: Spanish.
    pub language: &'static str,
    /// In English: Spain.
    pub region: &'static str,
    /// The voice's name: davefx.
    pub name: &'static str,
    pub quality: Quality,
    pub speakers: u32,
    /// Download size.
    pub bytes: u64,
    pub(super) sha256: Sha256,
    /// The voice's own licence.
    pub licence: Licence,
    /// The licence of the voice it was trained from, if any.
    pub base: Option<Licence>,
    /// Where the licence was read.
    #[allow(dead_code, reason = "for the Models window")]
    pub evidence: &'static str,
}

impl PiperInfo {
    #[cfg(test)]
    pub fn terms(&self) -> Terms {
        terms_of(self.licence, self.base)
    }

    /// The folder it unpacks into, inside the model folder.
    pub(super) fn folder(&self) -> String {
        format!("vits-piper-{}", self.id)
    }
}

/// A voice that can be downloaded, under the terms `P`.
#[derive(Debug)]
pub struct PiperVoice<P: Permission> {
    pub info: PiperInfo,
    _terms: PhantomData<P>,
}

/// A voice in the list, by name. Only made from the list, so it always names one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PiperId(&'static str);

/// Saved by name, and read back only if the voice is still in the list.
impl serde::Serialize for PiperId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.0)
    }
}

impl<'de> serde::Deserialize<'de> for PiperId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let id = String::deserialize(d)?;
        PiperEntry::find(&id).map(PiperEntry::id).ok_or_else(|| serde::de::Error::custom(format!("no Piper voice {id}")))
    }
}

impl PiperId {
    pub fn entry(self) -> PiperEntry {
        PiperEntry::find(self.0).expect("a PiperId is only made from the list")
    }

    pub fn as_str(self) -> &'static str {
        self.0
    }
}

/// A voice in the list, whichever its terms.
#[derive(Clone, Copy, Debug)]
pub enum PiperEntry {
    AnyUse(&'static PiperVoice<AnyUse>),
    #[allow(dead_code, reason = "no listed voice has such a licence yet")]
    WithRules(&'static PiperVoice<WithRules>),
    NonCommercial(&'static PiperVoice<NonCommercial>),
}

// `static VOICES: [PiperEntry; N]`, from data/piper-voices.toml.
include!(concat!(env!("OUT_DIR"), "/piper_voices.rs"));

impl PiperEntry {
    pub fn all() -> &'static [PiperEntry] {
        &VOICES
    }

    pub fn find(id: &str) -> Option<Self> {
        VOICES.iter().copied().find(|v| v.info().id == id)
    }

    pub fn id(self) -> PiperId {
        PiperId(self.info().id)
    }

    pub fn info(self) -> &'static PiperInfo {
        match self {
            Self::AnyUse(v) => &v.info,
            Self::WithRules(v) => &v.info,
            Self::NonCommercial(v) => &v.info,
        }
    }

    /// The terms of the type the voice was given.
    pub fn terms(self) -> Terms {
        match self {
            Self::AnyUse(_) => AnyUse::TERMS,
            Self::WithRules(_) => WithRules::TERMS,
            Self::NonCommercial(_) => NonCommercial::TERMS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::Lang;

    #[test]
    fn each_voice_is_typed_by_its_licences() {
        assert!(PiperEntry::all().len() > 50);
        for v in PiperEntry::all() {
            assert_eq!(v.terms(), v.info().terms(), "{}", v.info().id);
        }
    }

    #[test]
    fn voices_have_unique_ids_and_valid_languages() {
        let mut ids: Vec<_> = PiperEntry::all().iter().map(|v| v.info().id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), PiperEntry::all().len());
        for v in PiperEntry::all() {
            assert!(v.info().lang.parse::<Lang>().is_ok(), "{}", v.info().lang);
            assert!(v.info().speakers >= 1);
        }
    }

    #[test]
    fn trained_from_a_non_commercial_voice_is_non_commercial() {
        // daniela's own recordings are CC BY-SA, but it was trained from Lessac.
        let daniela = PiperEntry::find("es_AR-daniela-high").unwrap();
        assert!(matches!(daniela, PiperEntry::NonCommercial(_)));
        assert!(matches!(PiperEntry::find("es_ES-davefx-medium").unwrap(), PiperEntry::AnyUse(_)));
    }
}
