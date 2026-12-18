//! On macOS, compiles swift/AppleTranslation.swift into a static library and
//! links it, along with the Swift runtime and Translation framework it needs.

use std::env;
use std::path::PathBuf;
use std::process::Command;

/// Oldest macOS the Swift code is built for. Translation itself needs 26, which
/// the Swift code checks at run time.
const MACOS_MIN: &str = "15.0";

fn main() {
    println!("cargo:rerun-if-changed=swift/AppleTranslation.swift");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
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
        .arg("swift/AppleTranslation.swift")
        .arg("-o")
        .arg(&lib)
        .status()
        .expect("could not run swiftc; install the Xcode command line tools");
    assert!(status.success(), "swiftc failed to build swift/AppleTranslation.swift");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=LivecapApple");
    println!("cargo:rustc-link-lib=framework=Translation");
    println!("cargo:rustc-link-lib=framework=Foundation");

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
}

fn output(args: &[&str]) -> String {
    let out = Command::new("xcrun").args(args).output().expect("could not run xcrun");
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}
