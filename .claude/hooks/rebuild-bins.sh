#!/usr/bin/env bash
# Stop hook: after Claude finishes a turn, rebuild the `thoughts` debug
# binaries and copy them to the canonical PATH location at
# /home/ethan/src/thoughts/target/debug/. Runs from whatever worktree
# the session is in; cargo's incremental build is a near-no-op when no
# Rust sources changed.
#
# Debug (not release): this is an I/O-bound personal tool, so we trade a
# negligible runtime cost for a much faster per-turn rebuild that also
# reuses the `cargo test` artifact cache. Build an optimized binary on
# demand with `cargo build --release`.
#
# Silent on success so chat stays clean; failures print to stderr.
set -euo pipefail

CANONICAL_REPO="/home/ethan/src/thoughts"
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
