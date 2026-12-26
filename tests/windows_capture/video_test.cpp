#include "video_watch.hpp"
#include "desktop_tiles.hpp"
#include <vector>

using namespace skydivelight;

int main() {
    VideoWatch watch(0);
    if (watch.check(1199, false) != VideoWake::read) return 1;
    if (watch.check(1200, false) != VideoWake::refresh) return 2;
    watch.delivered(1300);  // only real fresh frames reset the deadline
    if (watch.check(2300, false) != VideoWake::read) return 3;
    if (watch.check(2500, true) != VideoWake::minimized) return 4;
    if (watch.check(18200, true) != VideoWake::minimized) return 5;
    if (watch.check(18500, false) != VideoWake::refresh) return 6;
    if (watch.check(19700, false) != VideoWake::timeout) return 7;
    if (supported_surface(20000, 20000) || supported_surface(65537, 1)) return 8;

    for (auto [w, h] : {std::pair{19200, 7}, std::pair{5, 19201}}) {
        if (!supported_surface(w, h)) return 9;
        int stride = std::min(w, tile_edge);
        std::vector<uint32_t> dib(stride * std::min(h, tile_edge));
        std::vector<uint32_t> output(w*h);
        auto dst = reinterpret_cast<uint8_t*>(output.data());
        auto read = [&](int x, int y, int cols, int rows) {
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j)
                    dib[i*stride+j] = (y+i)*w+x+j;
            return reinterpret_cast<uint8_t const*>(dib.data());
        };
        if (!assemble_tiles(w, h, dst, read)) return 10;
        for (int i = 0; i < w*h; ++i) if (output[i] != i) return 11;
        int attempts = 0;
        if (assemble_tiles(w, h, dst, [&](int x, int y, int cols, int rows) {
                return ++attempts == 2 ? nullptr : read(x, y, cols, rows);
            }) || attempts != 2) return 12;
    }
    return 0;
}
