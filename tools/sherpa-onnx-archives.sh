#!/usr/bin/env bash
# Puts this platform's prebuilt sherpa-onnx archive into the build's cache
# (<target>/sherpa-onnx-prebuilt), downloading it if missing, and checks it
# against tools/sherpa-onnx-archives.txt. sherpa-onnx-sys's build script uses
# the cached archive instead of downloading its own, unchecked one. A cached
# archive that does not match is deleted, with what was unpacked from it.
#
# Run it before `cargo build`, from the repository: tools/sherpa-onnx-archives.sh
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) pattern='osx-arm64-shared-lib' ;;
  MINGW*-x86_64|MSYS*-x86_64|CYGWIN*-x86_64) pattern='win-x64-shared-MT-Release-lib' ;;
  *) echo "no pinned sherpa-onnx archive for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
line=$(grep -v '^#' "$repo/tools/sherpa-onnx-archives.txt" | grep -- "$pattern")
sha=${line%% *}
name=${line##* }
version=${name#sherpa-onnx-v}; version=${version%%-*}

cache="${CARGO_TARGET_DIR:-$repo/target}/sherpa-onnx-prebuilt"
mkdir -p "$cache"
archive="$cache/$name"
if [ ! -f "$archive" ]; then
  curl --fail --location --silent --show-error --retry 3 -o "$archive.part" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$version/$name"
  mv "$archive.part" "$archive"
fi
if command -v sha256sum >/dev/null; then got=$(sha256sum "$archive"); else got=$(shasum -a 256 "$archive"); fi
got=${got%% *}
if [ "$got" != "$sha" ]; then
  rm -rf "$archive" "$cache/${name%.tar.bz2}"
  echo "$name has SHA-256 $got, expected $sha; deleted it" >&2
  exit 1
fi
echo "sherpa-onnx archive checked: $name"
