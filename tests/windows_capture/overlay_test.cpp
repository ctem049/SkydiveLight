// No screen capture. Exercise the real window affinity on a hidden test HWND
// from a worker, using a synthetic display session and synthetic frames.
#include "overlay_filter.hpp"
#include <wrl/implements.h>
#include <future>

using namespace skydivelight::display_filter;
using namespace winrt::Windows::Foundation::Collections;
using winrt::Windows::UI::WindowId;

class Fake final : public Microsoft::WRL::RuntimeClass<
        Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::WinRt>, DisplaySession, Frame3> {
public:
    uint64_t window{}, iteration{42};
    bool reject{}, mismatch{}, missing{};
    HRESULT STDMETHODCALLTYPE SetWindowExclusionList(void* raw, uint64_t* out) noexcept override {
        if (reject) return E_NOTIMPL;
        IIterable<WindowId> ids{nullptr};
        winrt::copy_from_abi(ids, raw);
        window = ids.First().Current().Value;
        *out = 42;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetWindowExclusionList(void** out) noexcept override {
        auto view = winrt::single_threaded_vector<WindowId>({WindowId{window + mismatch}}).GetView();
        *out = winrt::detach_abi(view);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_ConfigurationIteration(uint64_t* out) noexcept override {
        *out = iteration;
        return missing ? E_NOINTERFACE : S_OK;
    }
};

int check(HWND hwnd) {
    winrt::init_apartment();
    auto fake = Microsoft::WRL::Make<Fake>();
    auto session = static_cast<DisplaySession*>(fake.Get());
    auto frame = static_cast<Frame3*>(fake.Get());
    auto affinity = [&] {
        DWORD flags{};
        winrt::check_bool(GetWindowDisplayAffinity(hwnd, &flags));
        return flags;
    };
    {
        Canvas layer(hwnd);
        layer.protect();
        fake->reject = true;
        layer.bind(session);
        if (!layer.accept(frame) || affinity() != WDA_EXCLUDEFROMCAPTURE) return 1;
        fake->reject = false;
        fake->mismatch = true;
        layer.bind(session);
        if (!layer.accept(frame) || affinity() != WDA_EXCLUDEFROMCAPTURE) return 2;
        fake->mismatch = false;
        layer.bind(session);
        if (fake->window != reinterpret_cast<uintptr_t>(hwnd)) return 3;
        fake->iteration = 41;
        if (!layer.accept(frame) || affinity() != WDA_EXCLUDEFROMCAPTURE) return 4;
        fake->iteration = 42;
        if (!layer.accept(frame) || affinity() != WDA_NONE) return 5;
        fake->iteration = 43;
        if (layer.accept(frame)) return 6;
        fake->missing = true;
        if (layer.accept(frame)) return 7;
        layer.protect();  // recreate
        if (affinity() != WDA_EXCLUDEFROMCAPTURE) return 8;
        layer.bind(session);
        if (!layer.accept(frame) || affinity() != WDA_EXCLUDEFROMCAPTURE) return 9;
        fake->missing = false;
        fake->iteration = 42;
        if (!layer.accept(frame) || affinity() != WDA_NONE) return 10;
    }
    return affinity() == WDA_EXCLUDEFROMCAPTURE ? 0 : 11;
}

int main() {
    auto hwnd = CreateWindowExW(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
        L"STATIC", L"test", WS_POPUP, 0, 0, 32, 32, nullptr, nullptr, nullptr, nullptr);
    if (!hwnd || !SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA) ||
        !SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)) return 12;
    auto worker = std::async(std::launch::async, check, hwnd);
    while (worker.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
    }
    DestroyWindow(hwnd);
    return worker.get();
}
