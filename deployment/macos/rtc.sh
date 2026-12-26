#!/bin/bash
# Build from a verified libdatachannel 0.25.0 archive including its dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
source_dir="${1:?Pass the extracted libdatachannel source directory}"
prefix="${2:?Pass the OpenSSL installation prefix}"
out=build/macos
cmake -S "$source_dir" -B "$out/rtc" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_SHARED_LIBS=ON -DNO_MEDIA=OFF \
    -DNO_WEBSOCKET=ON -DNO_TESTS=ON -DNO_EXAMPLES=ON \
    -DOPENSSL_ROOT_DIR="$prefix" -DOPENSSL_USE_STATIC_LIBS=TRUE
cmake --build "$out/rtc" --target datachannel -j 4
cp "$out/rtc/libdatachannel.dylib" "$out/libdatachannel.dylib"
