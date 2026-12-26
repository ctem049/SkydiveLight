#include "desktop_tiles.hpp"
#include <vector>
#include <algorithm>
#include <chrono>

// Explicit FullDesktop on a multi-monitor machine. Capture the virtual surface
// in one pass where possible. Very wide layouts are stitched before publishing.
// Window and Monitor targets never enter this function.
namespace {
using namespace skydivelight;
using namespace winrt;

struct Layout {
    RECT const* rects;
    UINT count;
    UINT seen{};

    static BOOL CALLBACK visit(HMONITOR, HDC, LPRECT actual, LPARAM param) noexcept {
        auto& self = *reinterpret_cast<Layout*>(param);
        for (UINT i = 0; i < self.count; ++i) {
            if (EqualRect(&self.rects[i], actual)) {
                ++self.seen;
                return TRUE;
            }
        }
        return FALSE;
    }

    void verify() {
        require_active_desktop();
        seen = 0;
        if (!EnumDisplayMonitors(nullptr, nullptr, visit, reinterpret_cast<LPARAM>(this)) ||
            seen != count) throw_hresult(E_HANDLE);
    }
};

struct Surface {
    HDC screen{GetDC(nullptr)};
    HDC memory{};
    HBITMAP bitmap{};
    HGDIOBJ old{};
    void* data{};

    ~Surface() {
        if (old) SelectObject(memory, old);
        if (bitmap) DeleteObject(bitmap);
        if (memory) DeleteDC(memory);
        if (screen) ReleaseDC(nullptr, screen);
    }

    void initialize(int width, int height) {
        check_bool(screen != nullptr);
        memory = CreateCompatibleDC(screen);
        check_bool(memory != nullptr);
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = width;
        info.bmiHeader.biHeight = -height;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &data, nullptr, 0);
        check_bool(bitmap != nullptr);
        old = SelectObject(memory, bitmap);
        check_bool(old != nullptr);
    }
};

void run(Layout layout, UINT fps, HANDLE cancel, emit_fn emit) {
    if (!layout.rects || !layout.count || !fps || fps > 240) throw_hresult(E_INVALIDARG);
    layout.verify();
    RECT area = layout.rects[0];
    for (UINT i = 1; i < layout.count; ++i) UnionRect(&area, &area, &layout.rects[i]);
    if (!supported_surface(int64_t(area.right) - area.left, int64_t(area.bottom) - area.top))
        throw_hresult(E_INVALIDARG);
    int w = area.right - area.left;
    int h = area.bottom - area.top;
    const bool tiled = w > 16384 || h > 16384;
    Surface surface;
    surface.initialize(tiled ? std::min(w, tile_edge) : w, tiled ? std::min(h, tile_edge) : h);
    std::vector<uint8_t> pixels;
    if (tiled) pixels.resize(size_t(w) * h * 4);
    using namespace std::chrono;
    using clock = steady_clock;
    uint64_t seq{};
    auto next = clock::now();
    while (!stopped(cancel)) {
        layout.verify();
        auto ns = duration_cast<nanoseconds>(clock::now().time_since_epoch()).count();
        auto read = [&](int x, int y, int cols, int rows) -> uint8_t const* {
            if (stopped(cancel)) return nullptr;
            if (tiled) layout.verify();
            check_bool(BitBlt(surface.memory, 0, 0, cols, rows, surface.screen, area.left + x,
                              area.top + y, SRCCOPY | CAPTUREBLT));
            check_bool(GdiFlush());
            return static_cast<uint8_t const*>(surface.data);
        };
        if (tiled) {
            if (!assemble_tiles(w, h, pixels.data(), read)) return;
        } else if (!read(0, 0, w, h)) return;
        layout.verify();
        auto data = tiled ? pixels.data() : surface.data;
        if (stopped(cancel) || !emit(++seq, ns, w, h, &area, data, w * h * 4)) return;
        next += nanoseconds(1000000000 / fps);
        auto now = clock::now();
        if (next <= now) next = now;
        auto wait = ceil<milliseconds>(next - now).count();
        auto state = WaitForSingleObject(cancel, static_cast<DWORD>(wait));
        if (state == WAIT_OBJECT_0) return;
        if (state == WAIT_FAILED) throw_last_error();
    }
}
}  // namespace

extern "C" __declspec(dllexport) HRESULT skydivelight_desktop(
    RECT const* rects, UINT count, UINT fps, HANDLE cancel, skydivelight::emit_fn emit) noexcept {
    return skydivelight::capture(cancel, emit, [&] { run({rects, count}, fps, cancel, emit); });
}
