#include "fused_line.hpp"
#include "format/Bitplanes.hpp"
#include <cstdio>
#include <stdexcept>

using WALTZ::gpu::check;
using waltz_test::Device;

// The format reader also accepts unordered groups. Production encoders
// must emit active groups in increasing order, without gaps.
static bool ordered_wire(const std::vector<uint8_t>& wire, uint32_t n) {
    if (!WALTZ::planes::valid_directory(wire.data(), wire.size(), n)) return false;
    uint32_t last = 0;
    for (uint32_t i = 0; i < (n + 131071) / 131072; ++i) {
        const auto off = WALTZ::planes::read<uint32_t>(wire.data() + 4 * i);
        if (off == UINT32_MAX) continue;
        if (off < last) return false;
        last = off;
    }
    return true;
}

static void check_workspace(uint32_t n, const uint8_t* previous, uint32_t capacity) {
    if (WALTZ::lossless::wzp_capacity < n || (capacity >= n && previous != WALTZ::lossless::wzp_buffer))
        throw std::runtime_error("workspace capacity/reuse mismatch");
    const void* slices[] = {WALTZ::lossless::wzp_slots, WALTZ::lossless::wzp_sign_slots, WALTZ::lossless::wzp_buffer,
                            WALTZ::lossless::wzp_group_done, WALTZ::lossless::wzp_group_carry};
    for (const auto* p : slices)
        if (!p || (reinterpret_cast<uintptr_t>(p) & 255u))
            throw std::runtime_error("unaligned WZP slab slice");
}

enum Pattern { Zero, Sparse, Dense, EmptyGroups, ZeroTail };

static void run(waltz_test::Encoder& encoder, WALTZ::gpu::Stream stream, uint32_t n,
                Pattern pattern, unsigned offset, unsigned repeats) {
    std::vector<uint16_t> input(n);
    std::vector<uint32_t> signs((n + 31) / 32);
    uint32_t rng = 123456789, expected_nnz = 0;
    for (uint32_t i = 0; i < n; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        switch (pattern) {
        case Zero: break;
        case Sparse: if (i % 101 == 0) input[i] = rng & 255; break;
        case Dense: input[i] = uint16_t(rng); break;
        case EmptyGroups: if ((i / (16 * 8192)) % 3 == 1) input[i] = uint16_t(rng); break;
        case ZeroTail:
            if (i % 7 && (n < 8192 || i < n / 8192 * 8192)) input[i] = 1 + i % 65535;
            break;
        }
        if (input[i]) {
            ++expected_nnz;
            if (pattern == ZeroTail ? i % 2 == 1 : i % 3 == 1) signs[i / 32] |= 1U << (i % 32);
        }
    }
    const size_t capacity = WALTZ::lossless::wzp_maxsize(n);
    Device<uint16_t> src(n + offset);
    Device<uint32_t> bits(signs.size());
    Device<uint8_t> external(capacity);
    waltz_test::FusedLine line(n);
    src.load(input, offset);
    bits.load(signs);
    std::vector<uint8_t> reference;
    for (unsigned rep = 0; rep < repeats; ++rep) {
        const auto* previous = WALTZ::lossless::wzp_buffer;
        const auto previous_capacity = WALTZ::lossless::wzp_capacity;
        auto* archive = rep % 2 && pattern != ZeroTail ? external.p : nullptr;
        const size_t bytes = encoder.encode(src.p + offset, bits.p, n, stream, archive, capacity);
        check_workspace(n, previous, previous_capacity);
        if (!archive) archive = WALTZ::lossless::wzp_buffer;
        if (bytes > capacity) throw std::runtime_error("WZP size exceeds capacity");
        std::vector<uint8_t> wire(bytes);
        check(WALTZ_GPU(Memcpy)(wire.data(), archive, bytes, WALTZ_GPU(MemcpyDeviceToHost)));
        uint32_t nnz = 0;
        if (!ordered_wire(wire, n) || (rep && wire != reference) ||
            !line.verify(archive, input, signs, stream, nullptr, &nnz) || nnz != expected_nnz) {
            std::fprintf(stderr, "n=%u pattern=%d offset=%u rep=%u\n", n, int(pattern), offset, rep);
            throw std::runtime_error("WZP round-trip mismatch");
        }
        if (!rep) reference.swap(wire);
    }
}

int main(int argc, char**) try {
    WALTZ::gpu::Stream stream;
    check(WALTZ_GPU(StreamCreateWithFlags)(&stream, WALTZ_GPU(StreamNonBlocking)));
    waltz_test::Encoder encoder;
    // Grow, reuse unchanged capacity, shrink, then grow again.
    for (uint32_t n : {33U, 8193U, 8193U, 257U, 262147U, 65U})
        run(encoder, stream, n, ZeroTail, 0, 3);

    const unsigned repeats = argc > 1 ? 3 : 9; // Short sanitizer run.
    constexpr uint32_t stress = 65U * 16U * 8192U + 1U;
    unsigned cases = 0;
    for (uint32_t n : {1U, 17U, 8191U, 8192U, 8193U, 139387U, 1048576U, stress, 8193U, 17U}) {
        if (argc > 1 && n >= 1048576U) continue;
        for (auto pattern : {Zero, Sparse, Dense, EmptyGroups}) {
            if (n == stress && pattern != EmptyGroups) continue;
            for (unsigned offset : {0U, 1U}) {
                run(encoder, stream, n, pattern, offset, repeats);
                ++cases;
            }
        }
    }
    check(WALTZ_GPU(StreamDestroy)(stream));
    std::printf("PASS 18 workspace checks and %u WZP cases, %u repeats each\n", cases, repeats);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
