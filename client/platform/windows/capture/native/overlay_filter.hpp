#pragma once

#include "capture.hpp"
#include <optional>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.UI.h>

namespace skydivelight {
namespace display_filter {

// Windows.Graphics.Capture WinRT ABI. Base 26100 SDKs lack these two
// interfaces. Query the runtime, never select this path from a build number.
struct __declspec(uuid("BB91F61B-218A-587D-8580-2701A74C0525")) DisplaySession : ::IInspectable {
    virtual HRESULT STDMETHODCALLTYPE SetWindowExclusionList(void*, uint64_t*) noexcept = 0;
    virtual HRESULT STDMETHODCALLTYPE GetWindowExclusionList(void**) noexcept = 0;
};
struct __declspec(uuid("71616DC8-FEA5-5741-A3D8-591ACC39A9EE")) Frame3 : ::IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_ConfigurationIteration(uint64_t*) noexcept = 0;
};

inline std::optional<uint64_t> exclude(::IUnknown* session, HWND canvas) noexcept {
    using namespace winrt::Windows::Foundation::Collections;
    using winrt::Windows::UI::WindowId;
    try {
        winrt::com_ptr<DisplaySession> display;
        if (FAILED(session->QueryInterface(__uuidof(DisplaySession), display.put_void()))) return {};
        WindowId id{reinterpret_cast<uintptr_t>(canvas)};
        auto ids = winrt::single_threaded_vector<WindowId>({id}).as<IIterable<WindowId>>();
        uint64_t revision{};
        if (FAILED(display->SetWindowExclusionList(winrt::get_abi(ids), &revision))) return {};
        IVectorView<WindowId> applied{nullptr};
        if (FAILED(display->GetWindowExclusionList(winrt::put_abi(applied))) || !applied ||
            applied.Size() != 1 || applied.GetAt(0) != id) return {};
        return revision;
    } catch (...) {
        return {};  // Optional recording never weakens the existing global filter.
    }
}

inline std::optional<uint64_t> revision(::IUnknown* frame) noexcept {
    winrt::com_ptr<Frame3> info;
    uint64_t value{};
    if (FAILED(frame->QueryInterface(__uuidof(Frame3), info.put_void())) ||
        FAILED(info->get_ConfigurationIteration(&value))) return {};
    return value;
}

// Only the transparent drawing window can be shared. The launcher and the
// privacy indicator retain their own independent WDA_EXCLUDEFROMCAPTURE.
class Canvas {
    HWND window;
    bool exposed{};
    std::optional<uint64_t> required;

    bool set(DWORD desired) noexcept {
        DWORD pid{}, value{};
        if (!GetWindowThreadProcessId(window, &pid) || pid != GetCurrentProcessId()) return false;
        if (!GetWindowDisplayAffinity(window, &value)) return false;
        if (desired == WDA_NONE && value != WDA_EXCLUDEFROMCAPTURE) return false;
        return value == desired || (SetWindowDisplayAffinity(window, desired) &&
            GetWindowDisplayAffinity(window, &value) && value == desired);
    }

public:
    explicit Canvas(HWND hwnd) : window(hwnd) {}
    Canvas(Canvas const&) = delete;
    ~Canvas() { if (exposed) set(WDA_EXCLUDEFROMCAPTURE); }

    void protect() {
        required.reset();
        if (window && !set(WDA_EXCLUDEFROMCAPTURE)) {
            if (IsWindow(window)) winrt::throw_hresult(E_ACCESSDENIED);
            window = nullptr;  // The optional layer was closed.
        }
        exposed = false;
    }

    void bind(::IUnknown* session) {
        if (window) required = exclude(session, window);
    }

    bool accept(::IUnknown* frame) {
        if (!required) return true;
        auto actual = revision(frame);
        // Pre-filter frames are safe only while the window is still globally
        // hidden. Once exposed, never forward an unproven frame. The existing
        // watchdog will drain the pool and rebuild if the mismatch persists.
        if (actual != required) return !exposed;
        if (!exposed) {
            exposed = true;
            if (!set(WDA_NONE)) protect();
        }
        return true;
    }
};

}  // namespace display_filter
}  // namespace skydivelight
