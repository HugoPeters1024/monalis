#!/usr/bin/env bash
set -euo pipefail

# Build monalis for wasm and prepare the web/ directory for deployment.
#
# Prerequisites:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli
#
# Usage:
#   ./build-web.sh          # debug build
#   ./build-web.sh release  # optimised release build

PROFILE="${1:-debug}"
OUT_DIR="web"

if [ "$PROFILE" = "release" ]; then
    echo "Building wasm (release)..."
    cargo build --release --target wasm32-unknown-unknown
    WASM_PATH="target/wasm32-unknown-unknown/release/monalis.wasm"
else
    echo "Building wasm (debug)..."
    cargo build --target wasm32-unknown-unknown
    WASM_PATH="target/wasm32-unknown-unknown/debug/monalis.wasm"
fi

echo "Running wasm-bindgen..."
wasm-bindgen \
    --out-dir "$OUT_DIR" \
    --target web \
    --no-typescript \
    "$WASM_PATH"

# Symlink assets so the Bevy asset server can find them at runtime
if [ ! -L "$OUT_DIR/assets" ]; then
    rm -rf "$OUT_DIR/assets"
    ln -s ../assets "$OUT_DIR/assets"
    echo "Symlinked assets."
fi

echo ""
echo "Done! Serve the '$OUT_DIR' directory, e.g.:"
echo "  python3 -m http.server -d $OUT_DIR 8080"
echo "  # then open http://localhost:8080"
