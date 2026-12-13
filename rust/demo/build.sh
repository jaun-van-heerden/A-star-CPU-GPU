#!/usr/bin/env bash
# Build the WebAssembly engine for the interactive demo (demo/index.html).
#   rustup target add wasm32-unknown-unknown   # once
#   ./demo/build.sh && python3 -m http.server -d demo 8000
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build -p lazystar-wasm --target wasm32-unknown-unknown --profile wasm
cp target/wasm32-unknown-unknown/wasm/lazystar_wasm.wasm demo/lazystar.wasm
echo "demo/lazystar.wasm: $(wc -c < demo/lazystar.wasm) bytes"
