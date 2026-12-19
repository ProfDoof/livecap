//! The licences of the models livecap can download, and what each allows.
//!
//! This file is also compiled into build.rs (which turns the voice list into
//! code), so it stands alone: no `crate::` paths.

use std::fmt;

/// What a licence allows, from most to least permissive. A model trained from
/// another takes the most restrictive terms of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Terms {
    /// Any use, commercial included; some ask for credit.
    AnyUse,
    /// Any use, commercial included, apart from uses the licence bans (OpenRAIL, Gemma).
    WithRules,
    /// Only for non-commercial use.
    NonCommercial,
}

/// One licence, named by its SPDX id where it has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Licence {
    Cc0,
    PublicDomain,
    Mit,
    Apache2,
    Unlicense,
    Agpl3,
    CcBy,
    CcBy3,
    CcBy4,
    CcBySa3,
    CcBySa4,
    OpenRailD,
    OpenRailM,
    Gemma,
    CcByNc4,
    CcByNcSa4,
    /// The Blizzard 2013 licence of the Lessac recordings: research and non-commercial use.
    Blizzard2013,
    /// "Copyright Mycroft AI, all rights reserved; not licensed for commercial use."
    MycroftNonCommercial,
    /// DataBaker's recordings, for non-commercial use.
    DataBakerNonCommercial,
}

impl Licence {
    pub const ALL: [Self; 19] = [
        Self::Cc0,
        Self::PublicDomain,
        Self::Mit,
        Self::Apache2,
        Self::Unlicense,
        Self::Agpl3,
        Self::CcBy,
        Self::CcBy3,
        Self::CcBy4,
        Self::CcBySa3,
        Self::CcBySa4,
        Self::OpenRailD,
        Self::OpenRailM,
        Self::Gemma,
        Self::CcByNc4,
        Self::CcByNcSa4,
        Self::Blizzard2013,
        Self::MycroftNonCommercial,
        Self::DataBakerNonCommercial,
    ];

    /// The id used in data/piper-voices.toml.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Cc0 => "CC0-1.0",
            Self::PublicDomain => "public-domain",
            Self::Mit => "MIT",
            Self::Apache2 => "Apache-2.0",
            Self::Unlicense => "Unlicense",
            Self::Agpl3 => "AGPL-3.0",
            Self::CcBy => "CC-BY",
            Self::CcBy3 => "CC-BY-3.0",
            Self::CcBy4 => "CC-BY-4.0",
            Self::CcBySa3 => "CC-BY-SA-3.0",
            Self::CcBySa4 => "CC-BY-SA-4.0",
            Self::OpenRailD => "OpenRAIL-D",
            Self::OpenRailM => "OpenRAIL-M",
            Self::Gemma => "Gemma",
            Self::CcByNc4 => "CC-BY-NC-4.0",
            Self::CcByNcSa4 => "CC-BY-NC-SA-4.0",
            Self::Blizzard2013 => "Blizzard-2013",
            Self::MycroftNonCommercial => "Mycroft-non-commercial",
            Self::DataBakerNonCommercial => "DataBaker-non-commercial",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.id() == id)
    }

    pub const fn terms(self) -> Terms {
        match self {
            Self::Cc0
            | Self::PublicDomain
            | Self::Mit
            | Self::Apache2
            | Self::Unlicense
            | Self::Agpl3
            | Self::CcBy
            | Self::CcBy3
            | Self::CcBy4
            | Self::CcBySa3
            | Self::CcBySa4 => Terms::AnyUse,
            Self::OpenRailD | Self::OpenRailM | Self::Gemma => Terms::WithRules,
            Self::CcByNc4 | Self::CcByNcSa4 | Self::Blizzard2013 | Self::MycroftNonCommercial | Self::DataBakerNonCommercial => {
                Terms::NonCommercial
            }
        }
    }
}

impl fmt::Display for Licence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

impl fmt::Display for Terms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AnyUse => "any use",
            Self::WithRules => "any use, with rules",
            Self::NonCommercial => "non-commercial only",
        })
    }
}

/// The terms of a model under `licence`, trained from a model under `base`:
/// the more restrictive of the two.
pub const fn terms_of(licence: Licence, base: Option<Licence>) -> Terms {
    let own = licence.terms();
    match base {
        Some(base) if base.terms() as u8 > own as u8 => base.terms(),
        _ => own,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// data/piper-voices.toml names licences by id, so every id reads back
    /// as its licence, and no two licences share one.
    #[test]
    fn licence_ids_round_trip() {
        for licence in Licence::ALL {
            assert_eq!(Licence::from_id(licence.id()), Some(licence), "{licence}");
            assert_eq!(licence.to_string(), licence.id());
        }
        assert_eq!(Licence::from_id("mit"), None, "ids are case-sensitive");
        assert_eq!(Licence::from_id(""), None);
    }

    /// `ALL` lists every licence once, so `from_id` misses none.
    #[test]
    fn all_lists_each_licence_once() {
        let mut ids: Vec<_> = Licence::ALL.iter().map(|l| l.id()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), Licence::ALL.len());
    }

    /// A model trained from another takes the stricter terms of the two,
    /// whichever side they come from.
    #[test]
    fn a_trained_model_takes_the_stricter_terms() {
        assert_eq!(terms_of(Licence::Mit, None), Terms::AnyUse);
        assert_eq!(terms_of(Licence::Mit, Some(Licence::Blizzard2013)), Terms::NonCommercial);
        assert_eq!(terms_of(Licence::CcByNc4, Some(Licence::Mit)), Terms::NonCommercial);
        assert_eq!(terms_of(Licence::CcBy4, Some(Licence::OpenRailM)), Terms::WithRules);
        assert_eq!(terms_of(Licence::OpenRailM, Some(Licence::CcByNcSa4)), Terms::NonCommercial);
        for a in Licence::ALL {
            for b in Licence::ALL {
                assert_eq!(terms_of(a, Some(b)), a.terms().max(b.terms()), "{a} from {b}");
            }
        }
    }

    #[test]
    fn terms_read_as_words() {
        assert_eq!(Terms::AnyUse.to_string(), "any use");
        assert_eq!(Terms::WithRules.to_string(), "any use, with rules");
        assert_eq!(Terms::NonCommercial.to_string(), "non-commercial only");
    }
}
