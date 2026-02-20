#!/bin/bash
set -e
cd "$(dirname "$0")"
wasm-pack build --target web --release
rm -rf web/pkg
cp -r pkg web/pkg
echo "Build complete. Serve with: python3 -m http.server 8000 --directory web"
