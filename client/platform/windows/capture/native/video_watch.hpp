#pragma once
#include <cstdint>

namespace skydivelight {

enum class VideoWake { read, minimized, refresh, timeout };

// WGC may suppress notifications for unchanged surfaces. The deadline is
// reset by an accepted capture, never by a callback or a duplicated image.
class VideoWatch {
    uint64_t last;
    bool paused{}, refreshed{};
public:
    explicit VideoWatch(uint64_t now) : last(now) {}

    void delivered(uint64_t now) {
        last = now;
        refreshed = false;
    }

    VideoWake check(uint64_t now, bool minimized) {
        if (minimized) {
            paused = true;
            return VideoWake::minimized;
        }
        if (!paused && now - last < 1200) return VideoWake::read;
        if (!paused && refreshed) return VideoWake::timeout;
        paused = false;
        refreshed = true;
        last = now;
        return VideoWake::refresh;
    }
};

}  // namespace skydivelight
