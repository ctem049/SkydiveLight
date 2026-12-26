#pragma once
#include "capture.hpp"
#include <algorithm>
#include <array>

namespace skydivelight {

// WASAPI supplies variable-size packets. Never splice samples across a gap.
// Keep the source's 20 ms slot numbers even if packets are lost downstream.
class Packetizer {
    std::array<int16_t, pcm_samples> samples{};
    uint32_t used{};
    uint64_t seq{};
    uint64_t next_position{};
    bool have_position{};
    uint32_t faults{};
    int64_t first_ns{}, last_ns{};
    static constexpr int64_t slot_ns = pcm_block_ms * 1'000'000LL;

public:
    void discontinuity(uint32_t flags = 1) {
        used = 0;
        faults |= flags;
    }

    // Report glitches independently from QPC spacing. A lost clock makes
    // these samples unusable but the next good block must retain the cause.
    bool inspect(uint64_t position, uint32_t frames, bool device_gap, bool bad_clock) {
        if (device_gap) discontinuity(1);
        if (bad_clock) {
            // Position and QPC are both unreliable on timestamp errors.
            have_position = false;
            discontinuity(4);
            return false;
        }
        if (have_position && position != next_position) discontinuity(2);
        next_position = position + frames;
        have_position = true;
        return true;
    }

    bool push(int64_t ns, int16_t const* data, uint32_t frames, emit_fn emit) {
        uint32_t offset{};
        while (offset < frames) {
            if (!used) first_ns = ns + int64_t(offset) * 1000000000 / pcm_hz;
            auto const take = std::min<uint32_t>(frames - offset, pcm_samples - used);
            if (data) std::copy_n(data + offset, take, samples.data() + used);
            else std::fill_n(samples.data() + used, take, int16_t{0});
            offset += take;
            used += take;
            if (used == pcm_samples) {
                if (last_ns && first_ns <= last_ns) winrt::throw_hresult(E_UNEXPECTED);
                seq += last_ns ? std::max<int64_t>(1, (first_ns - last_ns + slot_ns / 2) / slot_ns) : 1;
                last_ns = first_ns;
                used = 0;
                // Audio uses the existing width slot for the fault mask.
                if (!emit(seq, first_ns, faults, 0, nullptr, samples.data(), pcm_bytes)) return false;
                faults = 0;
            }
        }
        return true;
    }
};

}  // namespace skydivelight
