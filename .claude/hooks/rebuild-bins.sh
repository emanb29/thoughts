#!/usr/bin/env bash
# Stop hook: after Claude finishes a turn, rebuild the `thoughts` debug
# binaries and copy them to the canonical PATH location. Runs from whatever
# worktree the session is in; cargo's incremental build is a near-no-op when
# no Rust sources changed.
#
# CANONICAL_REPO defaults to the repo this hook lives in (resolved via git),
# so `target/debug` inside that repo is the single directory that ends up on
# the user's PATH. Override by setting THOUGHTS_CANONICAL_REPO in the
# environment — useful when running from a worktree that is not the canonical
# checkout.
#
# Debug (not release): this is an I/O-bound personal tool, so we trade a
# negligible runtime cost for a much faster per-turn rebuild that also
# reuses the `cargo test` artifact cache. Build an optimized binary on
# demand with `cargo build --release`.
#
# Silent on success so chat stays clean; failures print to stderr.
set -euo pipefail

CANONICAL_REPO="${THOUGHTS_CANONICAL_REPO:-$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)}"
PATH_BIN_DIR="${CANONICAL_REPO}/target/debug"

if [[ ! -f Cargo.toml ]] || ! grep -q '^name = "thoughts"' Cargo.toml 2>/dev/null; then
  exit 0
fi

# Skip when no Rust sources changed recently — avoids paying cargo
# overhead on doc/memory-only turns.
if ! find src Cargo.toml Cargo.lock -mmin -5 2>/dev/null | grep -q .; then
  exit 0
fi

if ! cargo build --quiet 2>&1; then
  echo "rebuild-bins: cargo build failed" >&2
  exit 1
fi

THIS_TARGET="$(pwd)/target/debug"
if [[ "$THIS_TARGET" == "$PATH_BIN_DIR" ]]; then
  exit 0
fi

mkdir -p "$PATH_BIN_DIR"
for bin in t thought-universe-triage; do
  if [[ -x "$THIS_TARGET/$bin" ]]; then
    cp "$THIS_TARGET/$bin" "$PATH_BIN_DIR/$bin"
  fi
done
