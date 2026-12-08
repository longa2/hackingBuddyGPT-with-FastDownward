#!/usr/bin/env bash
#
# Build the Fast Downward classical planner for the PddlPrivEscLinux use-case.
#
# Fast Downward (https://www.fast-downward.org) is GPL-licensed and is NOT vendored into this
# repository; this script clones and builds it locally. It needs a C++17 toolchain (g++/clang),
# cmake and Python 3. On Debian/Ubuntu:  sudo apt-get install cmake g++ make python3
#
# Usage:
#   scripts/install_fast_downward.sh [TARGET_DIR]    # default: ~/fast-downward
#
# After it finishes it prints the driver path and the environment variable to export so that
# hackingBuddyGPT auto-detects the planner:
#
#   export FAST_DOWNWARD="$HOME/fast-downward/fast-downward.py"
#
# (or pass --fast_downward_path=/path/to/fast-downward.py on the wintermute command line).
set -euo pipefail

TARGET_DIR="${1:-$HOME/fast-downward}"
REPO="https://github.com/aibasel/downward.git"

echo ">> Installing Fast Downward into: $TARGET_DIR"

for tool in git cmake g++ make python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "!! Required tool '$tool' not found on PATH. Install it and re-run." >&2
        exit 1
    fi
done

if [ -d "$TARGET_DIR/.git" ]; then
    echo ">> Repository already present; pulling latest."
    git -C "$TARGET_DIR" pull --ff-only
else
    git clone --depth 1 "$REPO" "$TARGET_DIR"
fi

echo ">> Building (release configuration; this can take a few minutes)…"
( cd "$TARGET_DIR" && python3 build.py )

DRIVER="$TARGET_DIR/fast-downward.py"
if [ ! -f "$DRIVER" ]; then
    echo "!! Build finished but driver not found at $DRIVER" >&2
    exit 1
fi

echo ""
echo ">> Fast Downward built successfully."
echo ">> Driver: $DRIVER"
echo ""
echo "   Add this to your shell profile (or .env) so hackingBuddyGPT finds it:"
echo ""
echo "       export FAST_DOWNWARD=\"$DRIVER\""
echo ""
echo "   …or pass it explicitly:"
echo ""
echo "       wintermute PddlPrivEscLinux --fast_downward_path=\"$DRIVER\" …"
