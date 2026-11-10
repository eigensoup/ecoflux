#!/usr/bin/env bash
# Cut a release: scripts/release.sh 0.2.0
#
# Bumps the workspace version, moves the Unreleased changelog section under the new version,
# runs the checks, commits, tags vX.Y.Z and pushes. The tag triggers .github/workflows/release.yml.
set -euo pipefail
v="${1:?usage: scripts/release.sh X.Y.Z}"
[[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || { echo "not a semver: $v" >&2; exit 1; }
cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain)" ]] || { echo "working tree not clean" >&2; exit 1; }
[[ "$(git branch --show-current)" == main ]] || { echo "release from main" >&2; exit 1; }
git rev-parse -q --verify "refs/tags/v$v" >/dev/null && { echo "tag v$v exists" >&2; exit 1; }

sed -i.bak -E "/^\[workspace\.package\]/,/^\[/ s/^version = \".*\"/version = \"$v\"/" Cargo.toml && rm Cargo.toml.bak
sed -i.bak -E "s/^(ecoflux = \{ version = )\"[^\"]*\"/\1\"$v\"/" crates/ecoflux-cli/Cargo.toml && rm crates/ecoflux-cli/Cargo.toml.bak
today="$(date +%Y-%m-%d)"
awk -v v="$v" -v d="$today" '
  /^## \[Unreleased\]/ && !done { print; print ""; print "## [" v "] - " d; done=1; next }
  { print }' CHANGELOG.md > CHANGELOG.md.tmp && mv CHANGELOG.md.tmp CHANGELOG.md

cargo fmt --check
cargo clippy --all-targets --release -q -- -D warnings
cargo test --release -q
git add -A
git commit -q -m "Release v$v"
git tag -a "v$v" -m "ecoflux v$v"
git push -q origin main "v$v"
echo "pushed v$v; the release workflow builds and publishes the binaries"
