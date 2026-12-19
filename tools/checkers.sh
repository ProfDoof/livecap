# Shared by tools/install-checkers.sh and tools/hooks/pre-push (sourced, not
# run): reads tools/checkers.txt.

checkers_file=$(git rev-parse --show-toplevel)/tools/checkers.txt

# Prints "tool version from crate" for each tool.
checkers() { grep -Ev '^[[:space:]]*(#|$|sha256 )' "$checkers_file"; }

# The SHA-256 of gitleaks' archive for a platform, such as linux_x64.tar.gz.
checker_sha256() { awk -v p="$1" '$1 == "sha256" && $2 == p { print $3 }' "$checkers_file"; }

# The version the installed tool reports, or nothing if it is not installed.
checker_version() {
  case $1 in
    gitleaks) out=$(gitleaks version 2>/dev/null) ;;
    cargo-machete) out=$(cargo machete --version 2>/dev/null) ;;
    *) out=$("$1" --version 2>/dev/null) ;;
  esac || return 0
  printf '%s\n' "$out" | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1
}
