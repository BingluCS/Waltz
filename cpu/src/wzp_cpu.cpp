#include "wzp_cpu.hpp"
#include "dispatch.hpp"
#include "../../include/utils/Bitplanes.hpp"
#define WALTZ_VECTOR 0
#define WALTZ_LL scalar_planes
#include "bitplanes.hpp"

namespace waltz_cpu_detail {
#if WALTZ_X86
namespace vector_planes {
size_t encode(const uint16_t *, const uint32_t *, uint32_t, uint8_t *);
bool decode(const uint8_t *, uint32_t, uint16_t *, uint32_t *);
}
#endif

size_t wzp_max_bytes(uint32_t n) {
    if (n > UINT32_MAX / 2) throw std::runtime_error("WZP element count overflow");
    return size_t(n) * 2 + (size_t(n) + 7) / 8 + 3 * ((size_t(n) + 8191) / 8192) +
           6 * ((size_t(n) + 131071) / 131072);
}
size_t wzp_encode(const uint16_t *x, const uint32_t *s, uint32_t n, uint8_t *out, size_t cap, bool vector) {
    if (!n) return 0;
    if (!x || !s || !out || !cap) throw std::runtime_error("invalid WZP buffers");
    const auto limit = wzp_max_bytes(n);
    auto fn = scalar_planes::encode;
#if WALTZ_X86
    if (vector && best_isa() != Isa::Scalar) fn = vector_planes::encode;
#else
    (void)vector;
#endif
    std::vector<uint8_t> tmp;
    if (cap < limit) tmp.resize(limit);
    auto len = fn(x, s, n, tmp.empty() ? out : tmp.data());
    if (len > cap || len > UINT32_MAX) throw std::runtime_error("insufficient WZP capacity");
    if (!tmp.empty()) memcpy(out, tmp.data(), len);
    return len;
}
void wzp_decode(const uint8_t *in, size_t bytes, uint32_t n, uint16_t *x, uint32_t *s, bool vector) {
    if (!n && !bytes) return;
    if (!n || !in || !x || !s || bytes > wzp_max_bytes(n) || !WALTZ::planes::valid_directory(in, bytes, n))
        throw std::runtime_error("invalid sparse bitplane stream");
    auto fn = scalar_planes::decode;
#if WALTZ_X86
    if (vector && best_isa() != Isa::Scalar) fn = vector_planes::decode;
#else
    (void)vector;
#endif
    if (!fn(in, n, x, s)) throw std::runtime_error("invalid sparse bitplane payload");
}
}
