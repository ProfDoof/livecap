#!/bin/sh
# Installs the scanners in tools/checkers.txt, at their versions, on macOS or
# Linux (Windows: tools/install-checkers.ps1). Tools already at the right
# version are left alone. Needs Rust (cargo) and curl.
set -eu
. "$(dirname "$0")/checkers.sh"

bin=${CARGO_HOME:-$HOME/.cargo}/bin
mkdir -p "$bin"

checkers | while read -r tool version from crate; do
  if [ "$(checker_version "$tool")" = "$version" ]; then
    echo "$tool $version: installed"
    continue
  fi
  echo "$tool $version: installing"
  case $from in
    cargo) cargo install --locked --force "$crate@$version" ;;
    release)
      case $(uname -s)-$(uname -m) in
        Darwin-arm64) platform=darwin_arm64.tar.gz ;;
        Linux-x86_64) platform=linux_x64.tar.gz ;;
        *) echo "no gitleaks archive listed for $(uname -s) $(uname -m)" >&2; exit 1 ;;
      esac
      sha=$(checker_sha256 "$platform")
      tmp=$(mktemp -d)
      archive="$tmp/gitleaks_${version}_$platform"
      curl --fail --silent --show-error --location --output "$archive" \
        "https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_$platform"
      if command -v sha256sum >/dev/null 2>&1; then
        echo "$sha  $archive" | sha256sum --check --strict --quiet
      else
        echo "$sha  $archive" | shasum -a 256 --check --strict --quiet
      fi
      tar -xzf "$archive" -C "$tmp" gitleaks
      mv "$tmp/gitleaks" "$bin/gitleaks"
      rm -rf "$tmp"
      ;;
  esac
  if [ "$(checker_version "$tool")" != "$version" ]; then
    echo "$tool: installed, but $(command -v "$tool" || echo "nothing") on PATH is not $version" >&2
    exit 1
  fi
done
