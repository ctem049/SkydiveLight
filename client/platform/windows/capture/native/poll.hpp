#pragma once
#include "capture.hpp"
#include <algorithm>
#include <audioclient.h>

namespace skydivelight {

// The event is a wake-up hint. Neither a timeout nor a spurious notification
// says anything about whether the capture endpoint has a packet.
inline DWORD poll_interval(REFERENCE_TIME period_100ns, UINT32 buffer_frames) {
    // Check at most twice the default device period, before this 48 kHz
    // shared buffer fills. The previous no-progress limit remains independent.
    auto period_ms = std::clamp<int64_t>((period_100ns + 9999) / 10000, 1, 40);
    constexpr auto twice_frames_per_ms = 2 * (pcm_hz / 1000);
    auto half_buffer_ms = buffer_frames ? std::max<DWORD>(1, buffer_frames / twice_frames_per_ms) : 20;
    return std::min<DWORD>({40, static_cast<DWORD>(2 * period_ms), half_buffer_ms});
}

enum class Read { empty, consumed, stop };

template<class Wait, class Clock, class ReadOne>
void pump_audio(DWORD period, Wait wait, Clock now, ReadOne read) {
    auto last_progress = now();
    for (;;) {
        auto status = wait(period);
        if (status == WAIT_OBJECT_0) return;
        if (status != WAIT_OBJECT_0 + 1 && status != WAIT_TIMEOUT) winrt::throw_last_error();
        for (;;) {
            auto result = read();
            if (result == Read::stop) return;
            if (result == Read::empty) break;
            last_progress = now();
        }
        if (now() - last_progress >= 2000) winrt::throw_hresult(HRESULT_FROM_WIN32(ERROR_TIMEOUT));
    }
}

}  // namespace skydivelight
