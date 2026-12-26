#include "capture.hpp"
#include "video_watch.hpp"
#include "overlay_filter.hpp"

#include <d3d11.h>
#include <dwmapi.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <algorithm>
#include <chrono>
#include <optional>
#include <vector>

namespace {
using namespace skydivelight;
using namespace winrt;
using namespace winrt::Windows::Graphics;
using namespace winrt::Windows::Graphics::Capture;
using namespace winrt::Windows::Graphics::DirectX;
using namespace winrt::Windows::Graphics::DirectX::Direct3D11;
constexpr auto bgra = DirectXPixelFormat::B8G8R8A8UIntNormalized;

struct Target {
    int kind;
    HANDLE handle;
    DWORD pid, tid;

    RECT bounds() const {
        require_active_desktop();
        if (kind == 1) {
            auto hwnd = static_cast<HWND>(handle);
            DWORD actual_pid{};
            if (!tid || !pid || GetWindowThreadProcessId(hwnd, &actual_pid) != tid ||
                actual_pid != pid || hwnd == GetDesktopWindow() || hwnd == GetShellWindow())
                throw_hresult(E_ACCESSDENIED);
            if (IsIconic(hwnd)) return {};  // DWM may have no bounds while minimized.
            RECT rect{};
            check_hresult(DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &rect, sizeof rect));
            return rect;
        }
        if (kind == 2) {
            MONITORINFO info{sizeof info};
            if (!GetMonitorInfoW(static_cast<HMONITOR>(handle), &info)) throw_hresult(E_HANDLE);
            return info.rcMonitor;
        }
        throw_hresult(E_INVALIDARG);
    }

    bool minimized() const {
        return kind == 1 && IsIconic(static_cast<HWND>(handle));
    }

    GraphicsCaptureItem open() const {
        auto factory = get_activation_factory<GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        GraphicsCaptureItem item{nullptr};
        auto iid = guid_of<GraphicsCaptureItem>();
        if (kind == 1) {
            check_hresult(factory->CreateForWindow(static_cast<HWND>(handle), iid, put_abi(item)));
        } else {
            check_hresult(factory->CreateForMonitor(static_cast<HMONITOR>(handle), iid, put_abi(item)));
        }
        return item;
    }
};

enum class Delivery { sent, stale_resize, stopped };

struct Device {
    com_ptr<ID3D11Device> device;
    com_ptr<ID3D11DeviceContext> context;
    com_ptr<ID3D11Texture2D> staging;
    std::vector<uint8_t> packed;

    IDirect3DDevice create() {
        auto init = [&](D3D_DRIVER_TYPE type) {
            return D3D11CreateDevice(nullptr, type, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                     nullptr, 0, D3D11_SDK_VERSION, device.put(), nullptr, context.put());
        };
        if (FAILED(init(D3D_DRIVER_TYPE_HARDWARE))) check_hresult(init(D3D_DRIVER_TYPE_WARP));
        com_ptr<::IInspectable> wrapper;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(device.as<IDXGIDevice>().get(), wrapper.put()));
        return wrapper.as<IDirect3DDevice>();
    }

    Delivery deliver(Direct3D11CaptureFrame const& frame, RECT const& rect, uint64_t seq,
                     int64_t ns, emit_fn emit, HANDLE cancel, std::optional<SizeInt32> old_size) {
        namespace abi = ::Windows::Graphics::DirectX::Direct3D11;
        com_ptr<ID3D11Texture2D> source;
        auto access = frame.Surface().as<abi::IDirect3DDxgiInterfaceAccess>();
        check_hresult(access->GetInterface(IID_PPV_ARGS(source.put())));
        D3D11_TEXTURE2D_DESC desc{};
        source->GetDesc(&desc);
        auto size = frame.ContentSize();
        if (desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM || desc.Width > 16384 || desc.Height > 16384)
            throw_hresult(E_UNEXPECTED);
        auto matches = [&](SizeInt32 expected) {
            return desc.Width == static_cast<UINT>(expected.Width) &&
                   desc.Height == static_cast<UINT>(expected.Height);
        };
        if (!matches(size)) {
            // WGC can report the new ContentSize on a surface from the pool
            // we just retired. Never copy that texture or count it as fresh.
            if (old_size && matches(*old_size)) return Delivery::stale_resize;
            throw_hresult(E_UNEXPECTED);
        }
        if (!staging) {
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = desc.MiscFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            check_hresult(device->CreateTexture2D(&desc, nullptr, staging.put()));
        }
        context->CopyResource(staging.get(), source.get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        check_hresult(context->Map(staging.get(), 0, D3D11_MAP_READ, 0, &mapped));
        struct Unmap {
            Device& d;
            ~Unmap() { d.context->Unmap(d.staging.get(), 0); }
        } unmap{*this};
        auto const stride = desc.Width * 4;
        auto const bytes = stride * desc.Height;
        auto data = static_cast<uint8_t const*>(mapped.pData);
        if (mapped.RowPitch != stride) {
            // Never send row padding, even when the encoder needs alignment.
            packed.resize(bytes);
            for (UINT y = 0; y < desc.Height; ++y)
                std::memcpy(packed.data() + y * stride, data + y * mapped.RowPitch, stride);
            data = packed.data();
        }
        require_active_desktop();
        return !stopped(cancel) && emit(seq, ns, desc.Width, desc.Height, &rect, data, bytes)
            ? Delivery::sent : Delivery::stopped;
    }
};

void run(Target target, UINT fps, HANDLE cancel, emit_fn emit, HWND overlay = nullptr) {
    if (!fps || fps > 240 || !target.handle) throw_hresult(E_INVALIDARG);
    if (!GraphicsCaptureSession::IsSupported()) throw_hresult(E_NOTIMPL);
    auto initial = target.bounds();
    Device device;
    auto wrapper = device.create();
    auto item = target.open();
    auto size = item.Size();
    std::optional<SizeInt32> old_size;
    if (size.Width <= 0 || size.Height <= 0) throw_hresult(E_INVALIDARG);
    auto pool = Direct3D11CaptureFramePool::CreateFreeThreaded(wrapper, bgra, 2, size);
    auto session = pool.CreateCaptureSession(item);
    struct Close {
        GraphicsCaptureSession& session;
        Direct3D11CaptureFramePool& pool;
        ~Close() noexcept {
            try { session.Close(); } catch (...) {}
            try { pool.Close(); } catch (...) {}
        }
    } close{session, pool};
    // WGC callbacks may outlive Remove. They never touch caller-owned memory.
    auto ready = std::make_shared<event_signal>();
    auto closed = std::make_shared<event_signal>();
    auto on_close = item.Closed(auto_revoke, [closed](auto&&, auto&&) { closed->set(); });
    auto on_frame = pool.FrameArrived(auto_revoke, [ready](auto&&, auto&&) { ready->set(); });
    display_filter::Canvas canvas(overlay);
    auto start = [&] {
        canvas.protect();
        session.IsCursorCaptureEnabled(false);
        if (auto v6 = session.try_as<IGraphicsCaptureSession6>()) v6.IncludeSecondaryWindows(false);
        if (!stopped(cancel)) {
            session.StartCapture();
            canvas.bind(get_unknown(session));
        }
    };
    start();
    VideoWatch watch(GetTickCount64());

    HANDLE signals[] = {cancel, closed->handle.get(), ready->handle.get()};
    int64_t previous{};
    uint64_t seq{};
    for (;;) {
        auto status = WaitForMultipleObjects(3, signals, FALSE, 250);
        if (status == WAIT_OBJECT_0) return;
        if (status == WAIT_OBJECT_0 + 1) throw_hresult(RO_E_CLOSED);
        if (status != WAIT_TIMEOUT && status != WAIT_OBJECT_0 + 2) throw_last_error();
        auto before = target.bounds();
        if (target.kind == 2 && !EqualRect(&before, &initial)) throw_hresult(E_HANDLE);
        switch (watch.check(GetTickCount64(), target.minimized())) {
        case VideoWake::minimized:
            continue;
        case VideoWake::refresh:
            // Reuse the original authorized item. Recreate clears queued
            // surfaces so no pre-minimize texture can be emitted on restore.
            session.Close();
            pool.Recreate(wrapper, bgra, 2, size);
            session = pool.CreateCaptureSession(item);
            start();
            continue;
        case VideoWake::timeout:
            throw_hresult(HRESULT_FROM_WIN32(ERROR_TIMEOUT));
        case VideoWake::read:
            break;
        }
        // Also drain a real queued surface after a missed notification.
        auto frame = pool.TryGetNextFrame();
        if (!frame) continue;
        // Discard obsolete arrivals before GPU readback, never after encoding.
        if (auto newer = pool.TryGetNextFrame()) {
            frame.Close();
            frame = std::move(newer);
        }
        if (overlay && !canvas.accept(get_unknown(frame))) { frame.Close(); continue; }
        auto now = frame.ContentSize();
        if (now.Width <= 0 || now.Height <= 0) { frame.Close(); continue; }
        if (now.Width != size.Width || now.Height != size.Height) {
            frame.Close();
            if (target.kind == 1) old_size = size;
            size = now;
            device.staging = nullptr;
            pool.Recreate(wrapper, bgra, 2, size);
            continue;
        }
        int64_t ts = frame.SystemRelativeTime().count() * 100;
        if (ts <= previous || (previous && ts - previous < 1000000000LL / fps - 1000000)) {
            frame.Close();
            continue;
        }
        auto rect = target.bounds();
        if (target.kind == 2 && !EqualRect(&rect, &initial)) throw_hresult(E_HANDLE);
        if (target.minimized() || !EqualRect(&rect, &before) || rect.right - rect.left != size.Width ||
            rect.bottom - rect.top != size.Height) {
            // No extrapolation across a resize, move or mismatched capture area.
            frame.Close();
            continue;
        }
        // Some compositors timestamp a future presentation. A source cannot
        // have been acquired later than the instant it is already available.
        using namespace std::chrono;
        auto available = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
        int64_t ns = std::min<int64_t>(ts, available);
        auto result = device.deliver(frame, rect, seq + 1, ns, emit, cancel, old_size);
        frame.Close();
        if (result == Delivery::stopped) return;
        if (result == Delivery::stale_resize) continue;
        old_size.reset();
        previous = ts;
        ++seq;
        watch.delivered(GetTickCount64());
    }
}
}  // namespace

extern "C" __declspec(dllexport) HRESULT skydivelight_video(
    int kind, HANDLE handle, DWORD pid, DWORD tid, UINT fps, HANDLE cancel,
    skydivelight::emit_fn emit) noexcept {
    return skydivelight::capture(cancel, emit, [&] { run({kind, handle, pid, tid}, fps, cancel, emit); });
}

extern "C" __declspec(dllexport) HRESULT skydivelight_monitor_excluding(
    HANDLE monitor, HWND overlay, UINT fps, HANDLE cancel, skydivelight::emit_fn emit) noexcept {
    if (!overlay) return E_INVALIDARG;
    return skydivelight::capture(cancel, emit, [&] { run({2, monitor, 0, 0}, fps, cancel, emit, overlay); });
}
