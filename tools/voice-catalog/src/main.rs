//! Writes data/piper-voices.toml, the Piper voices livecap offers.
//!
//! Run from the repository root: `cargo run --manifest-path tools/voice-catalog/Cargo.toml`.
//! Set GITHUB_TOKEN to avoid GitHub's limit on anonymous requests.
//!
//! A voice is listed only when everything about it is known:
//! - the sherpa-onnx release gives its size and SHA-256;
//! - Piper's voice list describes it (or reviewed.toml does);
//! - its model card names a licence this tool recognises; and
//! - what it was trained from is known. A voice trained from another takes
//!   the more restrictive licence of the two: anything trained from the Lessac
//!   (Blizzard 2013) or Ryan (CC BY-NC-SA) voices is non-commercial.
//!
//! Voices left out are listed at the end of the file, with the reason.

#[path = "../../../src/models/licence.rs"]
#[allow(dead_code)]
mod licence;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::thread;

use anyhow::{Context, Result, bail};
use licence::{Licence, Terms, terms_of};
use serde::Deserialize;

const RELEASE: &str = "https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/tts-models";
const PIPER: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/main";
const OUT: &str = "data/piper-voices.toml";
const REVIEWED: &str = "tools/voice-catalog/reviewed.toml";

#[derive(Deserialize)]
struct Release {
    assets_url: String,
}

#[derive(Deserialize)]
struct Asset {
    name: String,
    size: u64,
    digest: Option<String>,
}

#[derive(Deserialize)]
struct PiperVoice {
    name: String,
    language: PiperLanguage,
    quality: String,
    num_speakers: u32,
    files: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct PiperLanguage {
    code: String,
    name_english: String,
    country_english: String,
}

#[derive(Deserialize)]
struct Reviewed {
    voice: Vec<ReviewedVoice>,
}

#[derive(Deserialize)]
struct ReviewedVoice {
    id: String,
    lang: String,
    language: String,
    region: String,
    name: String,
    quality: String,
    speakers: u32,
    licence: String,
    base: Option<String>,
    evidence: String,
}

/// One voice as written to the output.
struct Entry {
    id: String,
    lang: String,
    language: String,
    region: String,
    name: String,
    quality: String,
    speakers: u32,
    bytes: u64,
    sha256: String,
    licence: Licence,
    base: Option<Licence>,
    evidence: String,
}

fn get(url: &str) -> Result<String> {
    let mut req = ureq::get(url).header("User-Agent", "livecap-voice-catalog");
    if let Ok(token) = std::env::var("GITHUB_TOKEN")
        && url.starts_with("https://api.github.com/")
    {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    let mut resp = req.call().with_context(|| format!("could not fetch {url}"))?;
    Ok(resp.body_mut().with_config().limit(64 << 20).read_to_string()?)
}

/// Every Piper voice in the sherpa-onnx release: its id (such as
/// es_ES-davefx-medium), size and digest. fp16 and int8 copies are skipped.
fn sherpa_voices() -> Result<BTreeMap<String, (u64, Option<String>)>> {
    let release: Release = serde_json::from_str(&get(RELEASE)?)?;
    let mut voices = BTreeMap::new();
    for page in 1.. {
        let assets: Vec<Asset> = serde_json::from_str(&get(&format!("{}?per_page=100&page={page}", release.assets_url))?)?;
        if assets.is_empty() {
            break;
        }
        for a in assets {
            let Some(id) = a.name.strip_prefix("vits-piper-").and_then(|n| n.strip_suffix(".tar.bz2")) else { continue };
            if id.ends_with("-fp16") || id.ends_with("-int8") {
                continue;
            }
            let sha = a.digest.and_then(|d| d.strip_prefix("sha256:").map(str::to_owned));
            voices.insert(id.to_owned(), (a.size, sha));
        }
    }
    Ok(voices)
}

/// The licence a model card states for the voice's data.
fn dataset_licence(card: &str) -> Option<Licence> {
    let mut lines = card.lines().map(str::trim);
    let line = loop {
        let line = lines.next()?;
        let bare = line.trim_start_matches(['*', '-', ' ']).to_ascii_lowercase();
        if let Some(rest) = bare.strip_prefix("license:") {
            break rest.trim().to_owned();
        }
        // A "## License" section: its first line of text.
        if bare == "## license" {
            break lines.find(|l| !l.is_empty())?.to_ascii_lowercase();
        }
    };
    let s = line.as_str();
    let has = |p: &str| s.contains(p);
    Some(if has("not licensed for commercial use") {
        Licence::MycroftNonCommercial
    } else if has("data-baker") {
        Licence::DataBakerNonCommercial
    } else if has("blizzard") {
        Licence::Blizzard2013
    } else if non_commercial(s) {
        // Decided before any ShareAlike or Attribution match below, which
        // would otherwise read it as fit for any use. Only the 4.0 licences
        // are known; any other leaves the voice out.
        let share_alike = ["-sa", " sa ", "sharealike", "share-alike", "share alike"].iter().any(|p| has(p));
        match (has("4.0"), share_alike) {
            (true, true) => Licence::CcByNcSa4,
            (true, false) => Licence::CcByNc4,
            (false, _) => return None,
        }
    } else if has("cc0") {
        Licence::Cc0
    } else if has("public domain") {
        Licence::PublicDomain
    } else if has("unlicense") {
        Licence::Unlicense
    } else if has("agpl") {
        Licence::Agpl3
    } else if has("apache") {
        Licence::Apache2
    } else if s == "mit" {
        Licence::Mit
    } else if has("open rail-d") {
        Licence::OpenRailD
    } else if has("by-sa") || has("sharealike") {
        if has("3.0") {
            Licence::CcBySa3
        } else if has("4.0") {
            Licence::CcBySa4
        } else {
            return None;
        }
    } else if has("by/4.0") || has("by 4.0") || has("by-4.0") || has("attribution 4.0") {
        Licence::CcBy4
    } else if has("by/3.0") {
        Licence::CcBy3
    } else if s == "cc-by" {
        Licence::CcBy
    } else {
        return None;
    })
}

/// Whether a licence line, in lower case, restricts use to non-commercial.
fn non_commercial(s: &str) -> bool {
    ["by-nc", "by nc", "noncommercial", "non-commercial", "non commercial", "cc-nc"].iter().any(|p| s.contains(p))
}

/// What the voice was trained from: `Ok(None)` when from scratch, `Err`
/// when the card does not say in a way this tool understands.
fn base_licence(card: &str) -> Result<Option<Licence>, String> {
    let text = card.to_ascii_lowercase();
    let training = text.split_once("## training").map_or(text.as_str(), |(_, t)| t);
    // Most restrictive first: any trace of these in the chain decides it.
    if training.contains("lessac") {
        Ok(Some(Licence::Blizzard2013))
    } else if training.contains("ryan voice") {
        Ok(Some(Licence::CcByNcSa4))
    } else if training.contains("hifi_tts_92") {
        Ok(Some(Licence::CcBy4))
    } else if training.contains("rdh base model") {
        Ok(Some(Licence::Cc0))
    } else if training.contains("trained from scratch") {
        Ok(None)
    } else {
        Err("the model card does not say what it was trained from".into())
    }
}

fn main() -> Result<()> {
    if !std::path::Path::new("Cargo.toml").exists() || !std::path::Path::new(REVIEWED).exists() {
        bail!("run this from the livecap repository root");
    }
    let sherpa = sherpa_voices()?;
    eprintln!("{} Piper voices in the sherpa-onnx release", sherpa.len());
    let piper: BTreeMap<String, PiperVoice> = serde_json::from_str(&get(&format!("{PIPER}/voices.json"))?)?;
    let reviewed: Reviewed = toml::from_str(&std::fs::read_to_string(REVIEWED)?)?;
    let reviewed: BTreeMap<_, _> = reviewed.voice.into_iter().map(|v| (v.id.clone(), v)).collect();

    // Model cards, fetched eight at a time.
    let wanted: Vec<(String, String)> = sherpa
        .keys()
        .filter(|id| !reviewed.contains_key(*id))
        .filter_map(|id| {
            let card = piper.get(id)?.files.keys().find(|f| f.ends_with("/MODEL_CARD"))?;
            Some((id.clone(), format!("{PIPER}/{card}")))
        })
        .collect();
    let mut cards = BTreeMap::new();
    for chunk in wanted.chunks(8) {
        let fetched: Vec<_> = thread::scope(|s| {
            let handles: Vec<_> = chunk.iter().map(|(id, url)| s.spawn(move || (id.clone(), url.clone(), get(url)))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (id, url, card) in fetched {
            cards.insert(id, (url, card?));
        }
    }

    let mut entries = Vec::new();
    let mut left_out: Vec<(String, String)> = Vec::new();
    for (id, (bytes, sha)) in &sherpa {
        let Some(sha256) = sha.clone() else {
            left_out.push((id.clone(), "the release gives no SHA-256".into()));
            continue;
        };
        if let Some(r) = reviewed.get(id) {
            let licence = Licence::from_id(&r.licence).with_context(|| format!("{id}: unknown licence {}", r.licence))?;
            let base = r.base.as_deref().map(|b| Licence::from_id(b).with_context(|| format!("{id}: unknown licence {b}"))).transpose()?;
            entries.push(Entry {
                id: id.clone(),
                lang: r.lang.clone(),
                language: r.language.clone(),
                region: r.region.clone(),
                name: r.name.clone(),
                quality: r.quality.clone(),
                speakers: r.speakers,
                bytes: *bytes,
                sha256,
                licence,
                base,
                evidence: r.evidence.clone(),
            });
            continue;
        }
        let (Some(voice), Some((url, card))) = (piper.get(id), cards.get(id)) else {
            left_out.push((id.clone(), "not in Piper's voice list; needs a review in reviewed.toml".into()));
            continue;
        };
        let Some(licence) = dataset_licence(card) else {
            left_out.push((id.clone(), "the model card's licence is not one this tool recognises".into()));
            continue;
        };
        let base = match base_licence(card) {
            Ok(base) => base,
            // Already non-commercial: what it was trained from cannot make it freer.
            Err(_) if licence.terms() == Terms::NonCommercial => None,
            Err(why) => {
                left_out.push((id.clone(), why));
                continue;
            }
        };
        entries.push(Entry {
            id: id.clone(),
            lang: voice.language.code.replace('_', "-"),
            language: voice.language.name_english.clone(),
            region: voice.language.country_english.clone(),
            name: voice.name.clone(),
            quality: voice.quality.clone(),
            speakers: voice.num_speakers,
            bytes: *bytes,
            sha256,
            licence,
            base,
            evidence: url.clone(),
        });
    }

    let mut out = String::from(
        "# The Piper voices livecap offers. Written by tools/voice-catalog; do not edit by hand.\n\
         # `licence` is the voice's own; `base` is the licence of the voice it was trained from.\n",
    );
    let mut counts = BTreeMap::new();
    for e in &entries {
        *counts.entry(terms_of(e.licence, e.base)).or_insert(0) += 1;
        writeln!(out, "\n[[voice]]")?;
        writeln!(out, "id = {:?}", e.id)?;
        writeln!(out, "lang = {:?}", e.lang)?;
        writeln!(out, "language = {:?}", e.language)?;
        writeln!(out, "region = {:?}", e.region)?;
        writeln!(out, "name = {:?}", e.name)?;
        writeln!(out, "quality = {:?}", e.quality)?;
        writeln!(out, "speakers = {}", e.speakers)?;
        writeln!(out, "bytes = {}", e.bytes)?;
        writeln!(out, "sha256 = {:?}", e.sha256)?;
        writeln!(out, "licence = {:?}", e.licence.id())?;
        if let Some(base) = e.base {
            writeln!(out, "base = {:?}", base.id())?;
        }
        writeln!(out, "evidence = {:?}", e.evidence)?;
    }
    writeln!(out, "\n# Left out:")?;
    for (id, why) in &left_out {
        writeln!(out, "# {id}: {why}")?;
    }
    std::fs::write(OUT, out)?;
    eprintln!("wrote {OUT}: {} voices ({counts:?}), {} left out", entries.len(), left_out.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Option<Licence> {
        dataset_licence(&format!("# Model card\n\n* License: {line}\n"))
    }

    #[test]
    fn non_commercial_licences_are_never_read_as_any_use() {
        assert_eq!(read("CC BY-NC-SA 4.0"), Some(Licence::CcByNcSa4));
        assert_eq!(read("Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International"), Some(Licence::CcByNcSa4));
        assert_eq!(read("Attribution-NonCommercial 4.0"), Some(Licence::CcByNc4));
        assert_eq!(read("CC BY-NC 4.0"), Some(Licence::CcByNc4));
        // Unknown versions are left out, not taken for ShareAlike 3.0.
        assert_eq!(read("CC BY-NC-SA 3.0"), None);
        assert_eq!(read("Attribution-NonCommercial-ShareAlike 3.0"), None);
        // And the others still read as before.
        assert_eq!(read("CC BY-SA 4.0"), Some(Licence::CcBySa4));
        assert_eq!(read("Attribution-ShareAlike 3.0"), Some(Licence::CcBySa3));
        assert_eq!(read("CC0"), Some(Licence::Cc0));
    }
}
