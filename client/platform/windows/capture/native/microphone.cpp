#include "pcm.hpp"
#include "poll.hpp"
#include <avrt.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <initguid.h>
#include <functiondiscoverykeys_devpkey.h>
#include <string>

namespace {
using namespace skydivelight;
using namespace winrt;

using endpoint_fn = int (*)(wchar_t const* id, wchar_t const* name, int is_default);

std::wstring id_of(IMMDevice* device) {
    LPWSTR raw{};
    check_hresult(device->GetId(&raw));
    std::unique_ptr<wchar_t, decltype(&CoTaskMemFree)> id(raw, &CoTaskMemFree);
    return id.get();
}

std::wstring name_of(IMMDevice* device) {
    com_ptr<IPropertyStore> properties;
    if (FAILED(device->OpenPropertyStore(STGM_READ, properties.put()))) return {};
    PROPVARIANT value{};
    if (FAILED(properties->GetValue(PKEY_Device_FriendlyName, &value))) return {};
    struct Clear {
        PROPVARIANT* v;
        ~Clear() { PropVariantClear(v); }
    } clear{&value};
    if (value.vt != VT_LPWSTR || !value.pwszVal) return {};
    return value.pwszVal;
}

void endpoints(bool default_only, endpoint_fn emit) {
    auto devices = create_instance<IMMDeviceEnumerator>(__uuidof(MMDeviceEnumerator));
    com_ptr<IMMDevice> preferred;
    auto hr = devices->GetDefaultAudioEndpoint(eCapture, eConsole, preferred.put());
    if (default_only) {
        check_hresult(hr);
        emit(id_of(preferred.get()).c_str(), L"", 1);
        return;
    }
    std::wstring selected = SUCCEEDED(hr) ? id_of(preferred.get()) : L"";
    com_ptr<IMMDeviceCollection> active;
    check_hresult(devices->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, active.put()));
    UINT count;
    check_hresult(active->GetCount(&count));
    for (UINT i = 0; i < count; ++i) {
        com_ptr<IMMDevice> device;
        check_hresult(active->Item(i, device.put()));
        auto id = id_of(device.get());
        if (!emit(id.c_str(), name_of(device.get()).c_str(), id == selected)) return;
    }
}

void run(wchar_t const* id, HANDLE cancel, emit_fn emit) {
    if (!id || !*id) throw_hresult(E_INVALIDARG);
    auto devices = create_instance<IMMDeviceEnumerator>(__uuidof(MMDeviceEnumerator));
    com_ptr<IMMDevice> mic;
    check_hresult(devices->GetDevice(id, mic.put()));
    DWORD state;
    EDataFlow flow;
    check_hresult(mic->GetState(&state));
    check_hresult(mic.as<IMMEndpoint>()->GetDataFlow(&flow));
    if (state != DEVICE_STATE_ACTIVE || flow != eCapture || id_of(mic.get()) != id)
        throw_hresult(E_ACCESSDENIED);
    if (stopped(cancel)) return;
    com_ptr<IAudioClient> audio;
    check_hresult(mic->Activate(__uuidof(IAudioClient), CLSCTX_INPROC_SERVER, nullptr, audio.put_void()));
    WAVEFORMATEX pcm{WAVE_FORMAT_PCM, 1, pcm_hz, pcm_hz * sizeof(int16_t),
                     sizeof(int16_t), 16, 0};
    DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                  AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    check_hresult(audio->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 400000, 0, &pcm, nullptr));
    event_signal ready;
    check_hresult(audio->SetEventHandle(ready.handle.get()));
    com_ptr<IAudioCaptureClient> capture;
    check_hresult(audio->GetService(IID_PPV_ARGS(capture.put())));
    if (stopped(cancel)) return;
    REFERENCE_TIME device_period = 100000;  // 10 ms if the driver cannot report a period.
    UINT32 buffer_frames = 0;
    if (FAILED(audio->GetDevicePeriod(&device_period, nullptr))) device_period = 100000;
    if (FAILED(audio->GetBufferSize(&buffer_frames))) buffer_frames = 0;
    DWORD task_index{};
    struct AudioPriority {
        HANDLE task;
        ~AudioPriority() { if (task) AvRevertMmThreadCharacteristics(task); }
    } priority{AvSetMmThreadCharacteristicsW(L"Audio", &task_index)};
    if (stopped(cancel)) return;
    check_hresult(audio->Start());
    struct Stop {
        IAudioClient* client;
        ~Stop() { client->Stop(); }
    } stop{audio.get()};
    HANDLE signals[] = {cancel, ready.handle.get()};
    Packetizer pcm20;
    pump_audio(poll_interval(device_period, buffer_frames),
        [&](DWORD ms) { return WaitForMultipleObjects(2, signals, FALSE, ms); },
        [] { return GetTickCount64(); },
        [&]() -> Read {
            if (stopped(cancel)) return Read::stop;
            UINT32 frames;
            check_hresult(capture->GetNextPacketSize(&frames));
            if (!frames) return Read::empty;
            BYTE* buffer;
            DWORD packet_flags;
            UINT64 position{}, start_qpc{};
            auto hr = capture->GetBuffer(&buffer, &frames, &packet_flags, &position, &start_qpc);
            check_hresult(hr);
            if (hr == AUDCLNT_S_BUFFER_EMPTY) return Read::empty;
            struct Release {
                IAudioCaptureClient* client;
                UINT32 frames;
                ~Release() { client->ReleaseBuffer(frames); }
            } release{capture.get(), frames};
            if (!pcm20.inspect(position, frames,
                    (packet_flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0,
                    (packet_flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0)) return Read::consumed;
            auto data = packet_flags & AUDCLNT_BUFFERFLAGS_SILENT
                ? nullptr : reinterpret_cast<int16_t const*>(buffer);
            if (!pcm20.push(static_cast<int64_t>(start_qpc) * 100, data, frames, emit)) return Read::stop;
            return Read::consumed;
        });
}
}  // namespace

extern "C" __declspec(dllexport) HRESULT skydivelight_microphones(
    int default_only, endpoint_fn emit) noexcept {
    if (!emit) return E_INVALIDARG;
    return skydivelight::with_runtime([&] { endpoints(default_only != 0, emit); });
}

extern "C" __declspec(dllexport) HRESULT skydivelight_audio_for(
    wchar_t const* id, HANDLE cancel, skydivelight::emit_fn emit) noexcept {
    return skydivelight::capture(cancel, emit, [&] { run(id, cancel, emit); });
}
