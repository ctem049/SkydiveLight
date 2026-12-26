#pragma once

#include <windows.h>
#include <roapi.h>
#include <winrt/base.h>
#include <cstdint>
#include <memory>

namespace skydivelight {

// The capture thread's desktop is borrowed. Never open or switch to another
// desktop when the workstation locks or the consent desktop appears.
inline void require_active_desktop() {
    auto desktop = GetThreadDesktop(GetCurrentThreadId());
    BOOL active = FALSE;
    if (!desktop || !GetUserObjectInformationW(desktop, UOI_IO, &active, sizeof(active), nullptr)
            || !active) winrt::throw_hresult(E_ACCESSDENIED);
}

// Audio callback ABI shared by WASAPI, the packetizer and the wake-up policy.
// Keep in sync with client.capture. Python validates the length before reading.
inline constexpr uint32_t pcm_hz = 48'000;
inline constexpr uint32_t pcm_block_ms = 20;
inline constexpr uint32_t pcm_samples = pcm_hz * pcm_block_ms / 1000;
inline constexpr uint32_t pcm_bytes = pcm_samples * sizeof(int16_t);
static_assert(pcm_hz % 1000 == 0);

// The worker owns COM, native resources and callback buffers. The caller only
// borrows their contents for the duration of emit. Times are QPC nanoseconds.
using emit_fn = int (*)(uint64_t seq, int64_t captured_ns, uint32_t width,
                        uint32_t height, RECT const* rect, void const* data, uint32_t bytes);

inline bool stopped(HANDLE cancel) {
    auto const status = WaitForSingleObject(cancel, 0);
    if (status == WAIT_FAILED) winrt::throw_last_error();
    return status == WAIT_OBJECT_0;
}

struct event_signal {
    winrt::handle handle{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
    event_signal() { winrt::check_bool(handle.get() != nullptr); }
    void set() const noexcept { SetEvent(handle.get()); }
};

template<class F> HRESULT with_runtime(F run) noexcept {
    try {
        winrt::check_hresult(RoInitialize(RO_INIT_MULTITHREADED));
        struct apartment {
            ~apartment() {
                // The last capture thread can tear down the MTA. Never retain
                // agile activation factories across that boundary.
                winrt::clear_factory_cache();
                RoUninitialize();
            }
        } cleanup;
        try {
            run();
            return S_OK;
        } catch (winrt::hresult_error const& e) {
            // Release any associated restricted error info before COM exits.
            return e.code();
        }
    } catch (winrt::hresult_error const& e) {
        return e.code();
    } catch (std::bad_alloc const&) {
        return E_OUTOFMEMORY;
    } catch (...) {
        return E_FAIL;
    }
}

template<class F> HRESULT capture(HANDLE cancel, emit_fn emit, F run) noexcept {
    if (!cancel || !emit) return E_INVALIDARG;
    return with_runtime([&] {
        if (!stopped(cancel)) run();
    });
}

}  // namespace skydivelight
