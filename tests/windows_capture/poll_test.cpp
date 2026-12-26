#include "poll.hpp"

using namespace skydivelight;
int main() {
    if (poll_interval(100000, 1920) != 20 || poll_interval(30000, 1920) != 6 ||
        poll_interval(500000, 4800) != 40 || poll_interval(100000, 480) != 5) return 1;
    UINT64 ms = 0;
    int queries = 0, packets = 0, wakes = 0;
    auto clock = [&] { return ms; };
    pump_audio(20, [&](DWORD timeout) {
        ++wakes;
        if (wakes == 107) return DWORD(WAIT_OBJECT_0);  // cancel beats pending work
        ms += timeout;
        return DWORD(wakes == 1 || wakes == 3 ? WAIT_OBJECT_0 + 1 : WAIT_TIMEOUT);
    }, clock, [&] {
        ++queries;
        if (packets < wakes * 2) {
            ++packets;
            return Read::consumed;
        }
        return Read::empty;
    });
    if (wakes != 107 || packets != 212 || queries != 318 || ms != 2120) return 2;

    // No notifications and no packets. Never manufacture silence or progress.
    ms = 0;
    try {
        pump_audio(20, [&](DWORD timeout) { ms += timeout; return WAIT_TIMEOUT; },
                   clock, [] { return Read::empty; });
        return 3;
    } catch (winrt::hresult_error const& e) {
        if (e.code() != HRESULT_FROM_WIN32(ERROR_TIMEOUT) || ms != 2000) return 4;
    }

    // Invalidation reported on a fallback poll must survive unchanged.
    try {
        pump_audio(20, [](DWORD) { return WAIT_TIMEOUT; }, clock, []() -> Read {
            winrt::throw_hresult(AUDCLNT_E_DEVICE_INVALIDATED);
        });
        return 5;
    } catch (winrt::hresult_error const& e) {
        if (e.code() != AUDCLNT_E_DEVICE_INVALIDATED) return 6;
    }
    return 0;
}
