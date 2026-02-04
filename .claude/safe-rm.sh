#!/usr/bin/env bash
set -euo pipefail

# safe-rm.sh
#
# Restricted rm wrapper for claudeagent.
# Allows deletion ONLY within a single worktree root.
# Refuses dangerous paths, globs, and empty arguments.

# ---- configuration -------------------------------------------------

# Default to current working directory as worktree root
WORKTREE_ROOT="${WORKTREE_ROOT:-$(pwd)}"

# Resolve to canonical path
WORKTREE_ROOT="$(realpath "$WORKTREE_ROOT")"

# ---- helpers -------------------------------------------------------

die() {
  echo "safe-rm: $*" >&2
  exit 1
}

is_within_worktree() {
  local target="$1"
  [[ "$target" == "$WORKTREE_ROOT"* ]]
}

# ---- validation ----------------------------------------------------

if [ "$#" -lt 1 ]; then
  die "no paths provided"
fi

for arg in "$@"; do
  # Disallow rm flags entirely
  if [[ "$arg" == -* ]]; then
    die "flags are not allowed ($arg)"
  fi

  # Resolve real path
  if ! TARGET="$(realpath -m "$arg")"; then
    die "cannot resolve path: $arg"
  fi

  # Reject root or home
  case "$TARGET" in
    /|/home|/home/*)
      die "refusing to operate on $TARGET"
      ;;
  esac

  # Must live inside worktree
  if ! is_within_worktree "$TARGET"; then
    die "path outside worktree: $TARGET"
  fi
done

# ---- execution -----------------------------------------------------

rm -rf -- "$@"
