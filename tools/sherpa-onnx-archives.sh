#!/usr/bin/env bash
# Checks this platform's prebuilt sherpa-onnx archive (the sherpa-onnx and
# ONNX Runtime libraries the installers ship) against
# tools/sherpa-onnx-archives.txt, and puts it in .sherpa-onnx/.
#
# .cargo/config.toml points sherpa-onnx-sys's build script there
# (SHERPA_ONNX_ARCHIVE_DIR), so it takes the checked archive instead of
# downloading its own, and a build that skipped this script fails instead.
# The build script first uses its cache (<target>/sherpa-onnx-prebuilt), so
# this also deletes anything there that this check did not put there: an
# archive that does not match, or libraries unpacked with no archive.
#
# Run it before `cargo build` (on Windows, tools/windows-env.ps1 does the same).
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) pattern='osx-arm64-shared-lib' ;;
  *) echo "no pinned sherpa-onnx archive for $(uname -s) $(uname -m) (on Windows, run tools/windows-env.ps1)" >&2; exit 1 ;;
esac
line=$(grep -v '^#' "$repo/tools/sherpa-onnx-archives.txt" | grep -- "$pattern" || true)
[ -n "$line" ] || { echo "tools/sherpa-onnx-archives.txt has no $pattern archive" >&2; exit 1; }
sha=${line%% *}
name=${line##* }
version=${name#sherpa-onnx-v}; version=${version%%-*}

sha256() {
  if command -v sha256sum >/dev/null; then set -- $(sha256sum "$1"); else set -- $(shasum -a 256 "$1"); fi
  echo "$1"
}

checked="$repo/.sherpa-onnx"
mkdir -p "$checked"
archive="$checked/$name"
if [ ! -f "$archive" ] || [ "$(sha256 "$archive")" != "$sha" ]; then
  rm -f "$archive"
  curl --fail --location --silent --show-error --retry 3 -o "$archive.part" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$version/$name"
  got=$(sha256 "$archive.part")
  if [ "$got" != "$sha" ]; then
    rm -f "$archive.part"
    echo "$name has SHA-256 $got, expected $sha; not used" >&2
    exit 1
  fi
  mv "$archive.part" "$archive"
fi

cache="${CARGO_TARGET_DIR:-$repo/target}/sherpa-onnx-prebuilt"
if [ -f "$cache/$name" ] && [ "$(sha256 "$cache/$name")" != "$sha" ]; then
  echo "deleting the build's cached $name, which does not match" >&2
  rm -rf "$cache/$name" "$cache/${name%.tar.bz2}"
elif [ ! -f "$cache/$name" ] && [ -d "$cache/${name%.tar.bz2}" ]; then
  echo "deleting libraries the build unpacked from an archive no longer there to check" >&2
  rm -rf "$cache/${name%.tar.bz2}"
fi
echo "sherpa-onnx archive checked: $name"
