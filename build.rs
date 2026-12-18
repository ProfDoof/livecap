//! Turns data/piper-voices.toml into Rust, typing each voice by its licence
//! terms (see src/models/voices.rs).
//!
//! On macOS, also compiles the Swift files in swift/ into a static library and
//! links it, along with the Swift runtime and the Apple frameworks they use.
//! On Windows, embeds the application manifest.

#[path = "src/models/licence.rs"]
#[allow(dead_code)]
mod licence;

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use licence::{Licence, Terms, terms_of};
use serde::Deserialize;

/// On Windows, embeds packaging/livecap.manifest in the executable (not in
/// test binaries, which need no window).
fn embed_manifest() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("packaging/livecap.manifest");
    println!("cargo:rerun-if-changed={}", manifest.display());
    println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
    println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}", manifest.display());
}

/// Oldest macOS the Swift code is built for. Translation itself needs 26, which
/// the Swift code checks at run time.
const MACOS_MIN: &str = "15.0";

const SWIFT_FILES: &[&str] = &["swift/AppleTranslation.swift", "swift/AppleSpeech.swift", "swift/Window.swift"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VoiceList {
    voice: Vec<VoiceEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VoiceEntry {
    id: String,
    lang: String,
    language: String,
    region: String,
    name: String,
    quality: String,
    speakers: u32,
    bytes: u64,
    sha256: String,
    licence: String,
    base: Option<String>,
    evidence: String,
}

/// Writes `$OUT_DIR/piper_voices.rs`. Any doubt about an entry stops the build.
fn piper_voices(out: &std::path::Path) {
    const LIST: &str = "data/piper-voices.toml";
    println!("cargo:rerun-if-changed={LIST}");
    println!("cargo:rerun-if-changed=src/models/licence.rs");
    let text = std::fs::read_to_string(LIST).unwrap_or_else(|e| panic!("could not read {LIST}: {e}"));
    let list: VoiceList = toml::from_str(&text).unwrap_or_else(|e| panic!("{LIST}: {e}"));
    let licence = |id: &str, voice: &str| {
        Licence::from_id(id).unwrap_or_else(|| panic!("{LIST}: {voice} has licence {id:?}, which src/models/licence.rs does not know"))
    };
    let mut seen = BTreeSet::new();
    let mut code = String::new();
    let mut entries = Vec::new();
    for (i, v) in list.voice.iter().enumerate() {
        assert!(seen.insert(&v.id), "{LIST}: {} is listed twice", v.id);
        let valid_id = !v.id.is_empty() && v.id.chars().all(|c| c.is_ascii_alphanumeric() || "_-".contains(c));
        assert!(valid_id, "{LIST}: {:?} is not a voice id", v.id);
        assert!(v.speakers >= 1, "{LIST}: {} has no speakers", v.id);
        let quality = match v.quality.as_str() {
            "x_low" => "XLow",
            "low" => "Low",
            "medium" => "Medium",
            "high" => "High",
            q => panic!("{LIST}: {} has quality {q:?}", v.id),
        };
        let own = licence(&v.licence, &v.id);
        let base = v.base.as_deref().map(|b| licence(b, &v.id));
        let (ty, variant) = match terms_of(own, base) {
            Terms::AnyUse => ("AnyUse", "AnyUse"),
            Terms::WithRules => ("WithRules", "WithRules"),
            Terms::NonCommercial => ("NonCommercial", "NonCommercial"),
        };
        let base = base.map_or("None".to_owned(), |b| format!("Some(Licence::{b:?})"));
        // Sha256::hex is a const fn: a malformed digest fails the build.
        writeln!(
            code,
            "static V{i}: PiperVoice<{ty}> = PiperVoice {{ info: PiperInfo {{ id: {:?}, lang: {:?}, language: {:?}, \
             region: {:?}, name: {:?}, quality: Quality::{quality}, speakers: {}, bytes: {}, \
             sha256: Sha256::hex({:?}), licence: Licence::{own:?}, base: {base}, evidence: {:?} }}, _terms: PhantomData }};",
            v.id, v.lang, v.language, v.region, v.name, v.speakers, v.bytes, v.sha256, v.evidence
        )
        .unwrap();
        entries.push(format!("PiperEntry::{variant}(&V{i})"));
    }
    writeln!(code, "static VOICES: [PiperEntry; {}] = [{}];", entries.len(), entries.join(", ")).unwrap();
    std::fs::write(out.join("piper_voices.rs"), code).unwrap();
}

fn main() {
    println!("cargo:rerun-if-changed=swift");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    piper_voices(&out);
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_manifest();
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "aarch64" => "arm64",
        other => other,
    }
    .to_owned();
    let lib = out.join("libLivecapApple.a");

    let status = Command::new("xcrun")
        .args(["swiftc", "-emit-library", "-static", "-parse-as-library", "-O", "-swift-version", "5"])
        .args(["-module-name", "LivecapApple"])
        .args(["-target", &format!("{arch}-apple-macos{MACOS_MIN}")])
        .args(SWIFT_FILES)
        .arg("-o")
        .arg(&lib)
        .status()
        .expect("could not run swiftc; install the Xcode command line tools");
    assert!(status.success(), "swiftc failed to build {SWIFT_FILES:?}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=LivecapApple");
    println!("cargo:rustc-link-lib=framework=Translation");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=AVFoundation");
    println!("cargo:rustc-link-lib=framework=AppKit");

    // The Swift runtime: the OS copy in /usr/lib/swift, plus the toolchain's
    // compatibility shims that Swift objects may reference.
    println!("cargo:rustc-link-search=native=/usr/lib/swift");
    let sdk = output(&["--show-sdk-path"]);
    println!("cargo:rustc-link-search=native={sdk}/usr/lib/swift");
    let swiftc = PathBuf::from(output(&["--find", "swiftc"]));
    if let Some(toolchain) = swiftc.parent().and_then(|bin| bin.parent()) {
        println!("cargo:rustc-link-search=native={}", toolchain.join("lib/swift/macosx").display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    // sherpa-onnx is linked as a shared library (see Cargo.toml) and its build
    // copies the dylibs next to the binary; a dependency's own rpath setting does
    // not carry over to our binary, so look beside the executable.
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    // Inside livecap.app, the packager puts them in Contents/Frameworks.
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../Frameworks");
}

fn output(args: &[&str]) -> String {
    let out = Command::new("xcrun").args(args).output().expect("could not run xcrun");
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}
