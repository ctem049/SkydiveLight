#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=build/macos
dist="${SKYDIVELIGHT_DIST_DIR:-dist}"
mkdir -p "$out"
test -s "$out/libdatachannel.dylib" || { echo 'Missing build/macos/libdatachannel.dylib' >&2; exit 1; }
swiftc -swift-version 5 -target arm64-apple-macos15.0 -module-cache-path "$out/ModuleCache" \
    -emit-library -O -module-name skydivelight_native client/platform/macos/native/*.swift -o "$out/skydivelight_native.dylib"
swift -module-cache-path "$out/ModuleCache" deployment/macos/Icon.swift "$out/skydivelight.iconset"
iconutil -c icns "$out/skydivelight.iconset" -o "$out/skydivelight.icns"
python -m deployment.macos.signing "$dist"
