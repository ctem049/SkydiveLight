#pragma once
#include "capture.hpp"
#include <algorithm>
#include <cstring>

namespace skydivelight {

inline bool supported_surface(int64_t w, int64_t h) {
    return w > 0 && h > 0 && w <= 65536 && h <= 65536 && w * h <= 16384LL * 16384;
}

// Wide desktops exceed the single-texture limit even when the negotiated
// canvas is small. Keep a single bounded DIB and stitch in physical pixels.
constexpr int tile_edge = 8192;

template<class Read>
bool assemble_tiles(int width, int height, uint8_t* pixels, Read read) {
    for (int y = 0; y < height; y += tile_edge) {
        const int rows = std::min(tile_edge, height - y);
        for (int x = 0; x < width; x += tile_edge) {
            const int cols = std::min(tile_edge, width - x);
            auto data = read(x, y, cols, rows);
            if (!data) return false;
            for (int row = 0; row < rows; ++row) {
                std::memcpy(pixels + (size_t(y + row) * width + x) * 4,
                            data + size_t(row) * std::min(tile_edge, width) * 4, cols * 4);
            }
        }
    }
    return true;
}

}  // namespace skydivelight
