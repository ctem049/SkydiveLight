#include "pcm.hpp"
#include <vector>

struct Packet {
    uint64_t seq;
    int64_t ns;
    uint32_t flags;
    std::vector<int16_t> data;
};
std::vector<Packet> packets;

int record(uint64_t seq, int64_t ns, uint32_t flags, uint32_t, RECT const*, void const* p, uint32_t size) {
    if (size != 1920) return 0;
    auto data = static_cast<int16_t const*>(p);
    packets.push_back({seq, ns, flags, {data, data + 960}});
    return 1;
}

int main() {
    // Two hardware slices straddling a 20 ms boundary, silence, lost samples.
    skydivelight::Packetizer pcm;
    std::vector<int16_t> signal(1200, 234);
    if (!pcm.push(100000000, signal.data(), 240, record)) return 1;
    if (!pcm.push(105000000, signal.data(), 1200, record)) return 2;
    if (!pcm.push(130000000, nullptr, 480, record)) return 3;
    if (!pcm.push(140000000, signal.data(), 240, record)) return 4;
    pcm.discontinuity();
    if (!pcm.push(180000000, nullptr, 960, record)) return 5;
    if (packets.size() != 3) return 6;
    if (packets[0].seq != 1 || packets[0].ns != 100000000) return 7;
    if (packets[1].seq != 2 || packets[1].ns != 120000000) return 8;
    if (packets[2].seq != 5 || packets[2].ns != 180000000) return 9;
    for (size_t i = 0; i < 960; ++i) {
        if (packets[0].data[i] != 234 || packets[1].data[i] != (i < 480 ? 234 : 0)) return 10;
        if (packets[2].data[i] != 0) return 11;
    }
    if (packets[2].flags != 1) return 12;
    skydivelight::Packetizer check;
    if (!check.inspect(200, 960, false, false)) return 13;
    if (!check.push(1000000, nullptr, 960, record)) return 14;
    // A jump on the hardware clock with a continuous QPC and slot sequence.
    if (!check.inspect(1200, 960, true, false)) return 15;
    if (!check.push(21000000, nullptr, 960, record)) return 16;
    if (packets.back().flags != 3 || packets.back().seq != 2) return 17;
    if (check.inspect(0, 480, false, true)) return 18;
    if (!check.inspect(2640, 960, false, false)) return 19;
    if (!check.push(41000000, nullptr, 960, record)) return 20;
    if (packets.back().flags != 4 || packets.back().seq != 3) return 21;
    if (!check.inspect(3600, 960, false, false)) return 22;
    if (!check.push(61000000, nullptr, 960, record) || packets.back().flags) return 23;
    return 0;
}
