#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <array>
#ifdef __AVX2__
#include <immintrin.h>
#include <cpuid.h>
#endif
using namespace std;
// Leaf8 upper widths, byte-aligned low-to-high bitplanes, then packed signs.
namespace {
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
using L = uint64_t;
static inline U bits(U x) { return x ? 32 - __builtin_clz(x) : 0; }
template <class T> T rd(const void *p) {
    T v;
    memcpy(&v, p, sizeof v);
    return v;
}
template <class T> void wr(void *p, T v) { memcpy(p, &v, sizeof v); }
static inline U popbits(const B *p, U &pos, U k) {
    U v = (rd<U>(p + pos / 8) >> (pos & 7)) & ((1u << k) - 1);
    pos += k;
    return v;
}
constexpr auto trit4 = []() {
    array<U, 81> tab{};
    for (U i = 0; i < 81; i++) {
        U v = i;
        for (int j = 0; j < 4; j++) {
            tab[i] |= (v % 3) << (8 * j);
            v /= 3;
        }
    }
    return tab;
}();
constexpr L ones = 0x0101010101010101ull;

// Fast on cores with microcoded parallel bit extract/deposit.
static constexpr auto sparse = []() {
    array<array<B, 256>, 2> table{};
    for (U m = 0; m < 16; m++)
        for (U v = 0; v < 16; v++) {
            int shift = 0;
            for (int i = 0; i < 4; i++)
                if (m >> i & 1) {
                    table[0][16 * m + v] |= (v >> i & 1) << shift;
                    table[1][16 * m + v] |= (v >> shift & 1) << i;
                    ++shift;
                }
        }
    return table;
}();
#ifdef __AVX2__
inline L expand8(U mask) {
    auto m = _mm_set1_epi8(mask);
    auto b = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm_cvtsi128_si64(_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(m, b), b), _mm_set1_epi8(1)));
}
inline L expand2(U bits) {
    auto masks = _mm_setr_epi8(3, 12, 48, -64, 3, 12, 48, -64, 0, 0, 0, 0, 0, 0, 0, 0);
    auto input = _mm_unpacklo_epi32(_mm_set1_epi8(bits), _mm_set1_epi8(bits >> 8));
    auto words = _mm_cvtepu8_epi16(_mm_and_si128(input, masks));
    auto mul = _mm_mullo_epi16(words, _mm_setr_epi16(64, 16, 4, 1, 64, 16, 4, 1));
    return _mm_cvtsi128_si64(_mm_packus_epi16(_mm_srli_epi16(mul, 6), words));
}
inline U compact2(__m128i v) {
    auto w = _mm_maddubs_epi16(v, _mm_set1_epi32(0x40100401));
    auto z = _mm_madd_epi16(w, _mm_set1_epi16(1));
    return _mm_cvtsi128_si32(z) + (_mm_extract_epi32(z, 1) << 8);
}
inline U compact1(L bytes) { return _mm_movemask_epi8(_mm_slli_epi16(_mm_cvtsi64_si128(bytes), 7)) & 255; }
// Zen 1/2 and Hygon execute PDEP and PEXT in microcode.
static bool fast_bmi2() {
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) return false;
    if (ebx == 0x756e6547 && edx == 0x49656e69 && ecx == 0x6c65746e) return true;
    if (ebx != 0x68747541 || edx != 0x69746e65 || ecx != 0x444d4163) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    unsigned family = (eax >> 8) & 15;
    if (family == 15) family += (eax >> 20) & 255;
    return family >= 0x19;
}
static const bool use_bmi2 = fast_bmi2();
#else
constexpr bool use_bmi2 = false;
inline L expand8(U mask) {
    L value = mask & 255;
    value = (value | value << 28) & 0x0000000f0000000full;
    value = (value | value << 14) & 0x0003000300030003ull;
    return (value | value << 7) & ones;
}
inline L expand2(U tag) {
    L value = tag;
    value = (value | value << 24) & 0x000000ff000000ffull;
    value = (value | value << 12) & 0x000f000f000f000full;
    return (value | value << 6) & (3 * ones);
}
inline U compact1(L bytes) {
    return U((bytes * 0x0102040810204080ull) >> 56);
}
#endif
inline U expand_sign(U v, U m) {
    return sparse[1][(m & 15) * 16 + (v & 15)] |
           (sparse[1][(m & 240) + (v >> __builtin_popcount(m & 15))] << 4);
}
inline U compress_sign(U v, U m) {
    return sparse[0][(m & 15) * 16 + (v & 15)] |
           (sparse[0][(m & 240) + ((v >> 4) & 15)] << __builtin_popcount(m & 15));
}
#ifdef _OPENMP
#include <omp.h>
#else
constexpr int omp_get_max_threads() { return 1; }
#endif
// Each writer overwrites whole bytes. Only the unfinished low bits survive in a register.
struct Writer {
    B *dst;
    U pos;
    L carry = 0;
    inline void put(U length, L value) {
        L word = carry | (value << (pos & 7));
        wr<L>(dst + (pos >> 3), word);
        carry = word >> (((pos & 7) + length) & ~7u);
        pos += length;
    }
#ifdef __AVX2__
    inline void write_labels(U length, L value) {
        const U offset = pos & 7;
        const L word = carry | (value << offset);
        wr<L>(dst + (pos >> 3), word);
        pos += length;
        const U residual = pos & 7;
        const L next = (length-residual==64 ? 0 : value >> ((length-residual)&63));
        carry = offset + length < 8 ? word : next;
    }
#endif
    inline void finish() {
        if (pos & 7) dst[pos >> 3] = carry;
    }
};
inline void append(B *dst, U begin, const B *src, U end) {
    if (begin == end) return;
    U first = begin / 8;
    if (begin & 7) dst[first++] |= src[begin / 8];
    memcpy(dst + first, src + first, (end + 7) / 8 - first);
}
} // namespace
namespace waltz_cpu_detail {
// A parent stores a bitmap, eight trits or eight two-bit deltas.
inline unsigned header_length(const uint8_t *parents, unsigned count) {
    unsigned bits = 0;
    unsigned index = 0;
#ifdef __AVX512F__
    for (; index + 64 <= count; index += 64) {
        const auto widths = _mm512_loadu_si512(parents + index);
        const auto live = _mm512_cmpneq_epi8_mask(widths, _mm512_setzero_si512());
        const auto one = _mm512_cmpeq_epi8_mask(widths, _mm512_set1_epi8(1));
        const auto two = _mm512_cmpeq_epi8_mask(widths, _mm512_set1_epi8(2));
        bits += 16 * __builtin_popcountll(live) - 8 * __builtin_popcountll(one) - 3 * __builtin_popcountll(two);
    }
#elif defined(__AVX2__)
    for (; index + 32 <= count; index += 32) {
        const auto widths = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(parents + index));
        const auto zero = _mm256_cmpeq_epi8(widths, _mm256_setzero_si256());
        const auto one = _mm256_cmpeq_epi8(widths, _mm256_set1_epi8(1));
        const auto two = _mm256_cmpeq_epi8(widths, _mm256_set1_epi8(2));
        bits += 16 * __builtin_popcount(~_mm256_movemask_epi8(zero))
              - 8 * __builtin_popcount(_mm256_movemask_epi8(one))
              - 3 * __builtin_popcount(_mm256_movemask_epi8(two));
    }
#endif
    for (; index < count; ++index) {
        const unsigned width = parents[index];
        if (width) bits += width == 1 ? 8 : width == 2 ? 13 : 16;
    }
    return bits;
}

size_t wzp_max_bytes(U n) {
    if (n > UINT32_MAX / 2) throw runtime_error("WZP element count overflow");
    return ((size_t(n) + 255) / 256) * 560 + 128;
}

constexpr U T = 4096, R = 32, group_points = T * R, group_bytes = R * 8704 + 104;
uint64_t wzp_work_bytes(U n) {
    if (omp_get_max_threads() == 1 || n <= group_points) return wzp_max_bytes(n);
    return size_t((n + group_points - 1) / group_points) * group_bytes;
}
static inline U make_widths(const H *mag, U valid, B *width) {
    U k = 0, all = 0;
#ifdef __AVX2__
    // Reduce the 8 KiB tile first. Empty tiles need no width array.
    // If every magnitude fits a byte, fold the first tree level into the nibble lookup.
    if (valid == T) {
#ifdef __AVX512F__
        auto combined = _mm512_setzero_si512();
        #pragma GCC unroll 4
        for (U i = 0; i < T; i += 128) {
            auto first = _mm512_or_si512(_mm512_loadu_si512(mag+i), _mm512_loadu_si512(mag+i+32));
            auto last = _mm512_or_si512(_mm512_loadu_si512(mag+i+64), _mm512_loadu_si512(mag+i+96));
            combined = _mm512_or_si512(combined,_mm512_or_si512(first,last));
        }
        if (!_mm512_test_epi64_mask(combined, combined)) return 0;
        auto folded = _mm512_reduce_or_epi32(combined);
#else
        auto combined = _mm256_setzero_si256();
        #pragma GCC unroll 4
        for (U i = 0; i < T; i += 64) {
            const auto *block = (const __m256i *)(mag+i);
            auto first = _mm256_or_si256(_mm256_loadu_si256(block), _mm256_loadu_si256(block+1));
            auto last = _mm256_or_si256(_mm256_loadu_si256(block+2), _mm256_loadu_si256(block+3));
            combined = _mm256_or_si256(combined,_mm256_or_si256(first,last));
        }
        if (_mm256_testz_si256(combined, combined)) return 0;
        auto pair = _mm_or_si128(_mm256_castsi256_si128(combined), _mm256_extracti128_si256(combined, 1));
        pair = _mm_or_si128(pair, _mm_srli_si128(pair, 8));
        U folded = _mm_cvtsi128_si32(_mm_or_si128(pair, _mm_srli_si128(pair, 4)));
#endif
        const U peak = bits((U(folded) | (U(folded) >> 16)) & 65535);
        if (peak <= 8) {
            const __m128i lut = _mm_setr_epi8(0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4);
#ifdef __AVX512F__
            const auto low = _mm512_broadcast_i32x4(lut);
            const auto high = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8));
            #pragma GCC unroll 2
            for (U i = 0; i < T; i += 64) {
                const auto a = _mm512_cvtepi16_epi8(_mm512_loadu_si512(mag + i));
                const auto b = _mm512_cvtepi16_epi8(_mm512_loadu_si512(mag + i + 32));
                auto v = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
                auto result = _mm512_shuffle_epi8(low, v);
                if (peak > 4) {
                    const auto hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), _mm512_set1_epi8(15));
                    result = _mm512_max_epu8(result, _mm512_shuffle_epi8(high, hi));
                }
                _mm512_storeu_si512(width + i, result);
                auto parents = _mm512_max_epu8(result, _mm512_srli_epi64(result, 32));
                parents = _mm512_max_epu8(parents, _mm512_srli_epi64(parents, 16));
                parents = _mm512_max_epu8(parents, _mm512_srli_epi64(parents, 8));
                _mm_storel_epi64((__m128i *)(width + T + i / 8), _mm512_cvtepi64_epi8(parents));
            }
#else
            const auto low = _mm256_broadcastsi128_si256(lut);
            const auto high = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8));
            #pragma GCC unroll 2
            for (U i = 0; i < T; i += 64) {
                auto a = _mm256_loadu_si256((const __m256i *)(mag+i));
                auto b = _mm256_loadu_si256((const __m256i *)(mag+i+16));
                auto c = _mm256_loadu_si256((const __m256i *)(mag+i+32));
                auto d = _mm256_loadu_si256((const __m256i *)(mag+i+48));
                auto lhs = _mm256_packus_epi16(a,b);
                auto rhs = _mm256_packus_epi16(c,d);
                auto w0 = _mm256_shuffle_epi8(low,lhs);
                auto w1 = _mm256_shuffle_epi8(low,rhs);
                if (peak > 4) {
                    const auto select = _mm256_set1_epi8(15);
                    const auto high0 = _mm256_and_si256(_mm256_srli_epi16(lhs,4), select);
                    const auto high1 = _mm256_and_si256(_mm256_srli_epi16(rhs,4), select);
                    w0 = _mm256_max_epu8(w0,_mm256_shuffle_epi8(high,high0));
                    w1 = _mm256_max_epu8(w1,_mm256_shuffle_epi8(high,high1));
                }
                _mm256_storeu_si256((__m256i *)(width+i),_mm256_permute4x64_epi64(w0,0xd8));
                _mm256_storeu_si256((__m256i *)(width+i+32),_mm256_permute4x64_epi64(w1,0xd8));
                // Collapse eight adjacent maxima with three pairwise reductions.
                w0 = _mm256_max_epu8(w0,_mm256_srli_epi64(w0,32));
                w1 = _mm256_max_epu8(w1,_mm256_srli_epi64(w1,32));
                auto joined = _mm256_blend_epi32(w0,_mm256_slli_epi64(w1,32),0xaa);
                joined = _mm256_max_epu8(joined,_mm256_srli_epi32(joined,16));
                joined = _mm256_max_epu8(joined,_mm256_srli_epi16(joined,8));
                auto out = _mm256_shuffle_epi8(joined,_mm256_setr_epi8(0,8,4,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,8,4,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
                _mm_storel_epi64((__m128i *)(width+T+i/8),_mm_unpacklo_epi8(_mm256_castsi256_si128(out),_mm256_extracti128_si256(out,1)));
            }
#endif
            return peak;
        }
    }
#ifdef __AVX512F__
    auto acc = _mm512_setzero_si512();
    for (; k + 32 <= valid; k += 32) {
        auto v = _mm512_loadu_si512(mag + k);
        acc = _mm512_or_si512(acc, v);
        auto low = _mm512_and_si512(v, _mm512_set1_epi32(65535));
        auto high = _mm512_srli_epi32(v, 16);
        auto a = _mm512_srli_epi32(_mm512_castps_si512(_mm512_cvtepi32_ps(low)), 23);
        auto b = _mm512_srli_epi32(_mm512_castps_si512(_mm512_cvtepi32_ps(high)), 23);
        auto pair = _mm512_or_si512(a, _mm512_slli_epi32(b, 8));
        auto result = _mm512_subs_epu8(pair, _mm512_set1_epi8(126));
        _mm256_storeu_si256((__m256i *)(width + k), _mm512_cvtepi32_epi16(result));
    }
    all = _mm512_reduce_or_epi32(acc);
#else
    auto acc = _mm256_setzero_si256();
    for (; k + 16 <= valid; k += 16) {
        auto v = _mm256_loadu_si256((const __m256i *)(mag + k));
        acc = _mm256_or_si256(acc, v);
        auto low = _mm256_and_si256(v, _mm256_set1_epi32(65535));
        auto high = _mm256_srli_epi32(v, 16);
        auto a = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(low)), 23);
        auto b = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(high)), 23);
        auto pair = _mm256_or_si256(a, _mm256_slli_epi32(b, 8));
        auto result = _mm256_subs_epu8(pair, _mm256_set1_epi8(126));
        _mm_storeu_si128((__m128i *)(width + k), _mm_packus_epi32(_mm256_castsi256_si128(result),
                                                                  _mm256_extracti128_si256(result, 1)));
    }
    auto fold = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    fold = _mm_or_si128(fold, _mm_srli_si128(fold, 8));
    all = _mm_cvtsi128_si32(_mm_or_si128(fold, _mm_srli_si128(fold, 4)));
#endif
#endif
    for (; k < valid; ++k) {
        all |= mag[k];
        width[k] = bits(mag[k]);
    }
    if (!all) return 0;
    if (valid < T) memset(width + valid, 0, T - valid);
    return bits((all | all >> 16) & 65535);
}

#ifdef __AVX2__
// Transpose the low and high byte of eight magnitudes independently.
inline __m128i transpose_planes(__m128i data) {
#ifdef __GFNI__
    const auto reverse = _mm_setr_epi8(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    return _mm_gf2p8affine_epi64_epi8(_mm_set1_epi64x(0x8040201008040201ULL),
                                        _mm_shuffle_epi8(data, reverse), 0);
#else
    auto swap = (data ^ _mm_srli_epi64(data, 7)) & _mm_set1_epi64x(0x00AA00AA00AA00AAULL);
    data ^= swap ^ _mm_slli_epi64(swap, 7);
    swap = (data ^ _mm_srli_epi64(data, 14)) & _mm_set1_epi64x(0x0000CCCC0000CCCCULL);
    data ^= swap ^ _mm_slli_epi64(swap, 14);
    swap = (data ^ _mm_srli_epi64(data, 28)) & _mm_set1_epi64x(0x00000000F0F0F0F0ULL);
    return data ^ swap ^ _mm_slli_epi64(swap, 28);
#endif
}
inline U active_mask(__m128i values) {
    const auto zero = _mm_cmpeq_epi16(values, _mm_setzero_si128());
    return ~_mm_movemask_epi8(_mm_packs_epi16(zero, zero)) & 255u;
}
#endif
inline U dense_signs(U signs, U mask) {
    U packed = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const U value = compress_sign(signs >> shift, (mask >> shift) & 255);
        packed |= value << __builtin_popcount(mask & ((1u << shift) - 1));
    }
    return packed;
}
inline U sparse_signs(U signs, U mask) {
    U expanded = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const U offset = __builtin_popcount(mask & ((1u << shift) - 1));
        const U lane = (mask >> shift) & 255;
        expanded |= expand_sign((signs >> offset) & ((1u << __builtin_popcount(lane)) - 1), lane) << shift;
    }
    return expanded;
}
inline U active_leaves(const B *widths) {
    U count = 0;
#ifdef __AVX2__
    for (U j = 0; j < 512; j += 32) {
        const auto values = _mm256_loadu_si256((const __m256i *)(widths + j));
        count += __builtin_popcount(~_mm256_movemask_epi8(_mm256_cmpeq_epi8(values, _mm256_setzero_si256())));
    }
#else
    for (U leaf = 0; leaf < 512; ++leaf) count += widths[leaf] != 0;
#endif
    return count;
}
template <bool FastBMI2> static inline U encode_group(const H *m, const U *s, U n, B *dest) {
    const U reserved = 4 + 3 * ((n + T - 1) / T);
    B *payload_start = dest + reserved;
    // A speculative compressed tile can exceed RAW until its final size is known.
    // Only write it in place when there are two full RAW slots left.
    alignas(64) B tail[3 * T + 32], width[T + 584], headbuf[2048], sidebuf[2048];
    alignas(64) H partial[T];
    U loc[R], end = 0, live = 0, cnt = 0;
    for (U t = 0; t < R && t * T < n; ++t) {
        U start = t * T, valid = min<U>(T, n - start);
        U top = make_widths(m + start, valid, width);
        if (!top) continue;
        live |= 1u << t;
        B *tmp = n - start < 2 * T ? tail : payload_start + end;
        U pos = 5;
        headbuf[0] = top;
        U count = T, from = 0;
#ifdef __AVX2__
        if (valid == T && top <= 8) {
            from = T;
            count = T / 8;
        }
#endif
        while (count > 8) {

#ifdef __AVX2__
#ifdef __AVX512F__
            U j = 0;
            for (; j + 64 <= count; j += 64) {
                auto w = _mm512_loadu_si512(width + from + j);
                w = _mm512_max_epu8(w, _mm512_srli_epi64(w, 32));
                w = _mm512_max_epu8(w, _mm512_srli_epi64(w, 16));
                w = _mm512_max_epu8(w, _mm512_srli_epi64(w, 8));
                _mm_storel_epi64((__m128i *)(width + from + count + j / 8), _mm512_cvtepi64_epi8(w));
            }

#else

            U j = 0;
            for (; j + 32 <= count; j += 32) {
                auto w = _mm256_loadu_si256((const __m256i *)(width + from + j));
                w = _mm256_max_epu8(w, _mm256_srli_epi64(w, 32));
                w = _mm256_max_epu8(w, _mm256_srli_epi64(w, 16));
                w = _mm256_max_epu8(w, _mm256_srli_epi64(w, 8));
                auto z = _mm256_shuffle_epi8(w, _mm256_set1_epi16(0x0800));
                wr<U>(width + from + count + j / 8,
                      _mm_extract_epi16(_mm256_castsi256_si128(z), 0) |
                          U(_mm_extract_epi16(_mm256_extracti128_si256(z, 1), 0)) << 16);
            }
#endif
#else
            U j = 0;
#endif
            for (; j < count; j += 8) {
                B peak = 0;
                for (int i = 0; i < 8; i++)
                    peak = max(peak, width[from + j + i]);
                width[from + count + j / 8] = peak;
            }
            from += count;
            count /= 8;
        }

        const uint8_t root = top;
        for (unsigned level = 0; level < 3; ++level) {
            const uint8_t *parents = level ? width + from + count : &root;
            const unsigned side = pos + header_length(parents, count / 8);
            Writer labels{headbuf, pos, L((pos & 7) ? headbuf[pos / 8] : 0)};
            Writer aux{sidebuf, side};
            for (U j = 0; j < count; j += 8) {
                const unsigned parent = parents[j / 8];
                if (!parent) continue;
                B *row = width + from + j;
                if (parent == 1) {
#ifdef __AVX2__
                    U mask = (FastBMI2 ? _pext_u64(rd<L>(row), 0x0101010101010101ull) : compact1(rd<L>(row)));
#else
                    U mask = compact1(rd<L>(row));
#endif
                    labels.put(8, mask);
                } else if (parent == 2) {
                    const L sums = rd<L>(row)*0x0103091bULL;
                    labels.put(13, ((sums >> 24) & 255) + 81 * (sums >> 56));
                } else {
#ifdef __AVX2__
                    if (!FastBMI2 && parent == 3) {
                        __m128i delta =
                            _mm_sub_epi8(_mm_set1_epi8(parent), _mm_loadl_epi64((const __m128i *)row));
                        auto encoded = _mm_min_epu8(delta, _mm_set1_epi8(3));
                        labels.put(16, compact2(encoded));
                        continue;
                    }
                    // Pack eight deltas plus all escaped widths without a scalar child loop.
                    if constexpr (FastBMI2) {
                        auto widths = _mm_loadl_epi64((const __m128i *)row);
                        auto delta = _mm_sub_epi8(_mm_set1_epi8(parent), widths);
                        auto cap = _mm_set1_epi8(3);
                        L packed = _mm_cvtsi128_si64(_mm_min_epu8(delta, cap));
                        labels.put(16, _pext_u64(packed, 3 * ones));
                        L extra = (packed & (packed >> 1) & ones) * ((1u << bits(parent - 3)) - 1);
                        aux.put(__builtin_popcountll(extra), _pext_u64(rd<L>(row), extra));
                        continue;
                    }
#endif
                    U classes = 0;
                    for (U k = 0; k < 8; k++) {
                        U d = parent - row[k];
                        classes |= min(3u, d) << (k * 2);
                        if (d >= 3) aux.put(bits(parent - 3), row[k]);
                    }
                    labels.put(16, classes);
                }
            }
            labels.finish();
            aux.finish();
            append(headbuf, side, sidebuf, aux.pos);
            pos = aux.pos;
            count *= 8;
            from -= count;
        }

        // Only a singleton on the highest plane gets a three-bit coordinate.
        Writer flags{headbuf, pos, L((pos & 7) ? headbuf[pos / 8] : 0)};
        Writer coordinates{sidebuf, pos + active_leaves(width + T)};
        alignas(64) B payload[8192+16];
        const H *mag = m + start;
        if (valid < T) {
            memcpy(partial, mag, valid * sizeof(H));
            memset(partial + valid, 0, (T - valid) * sizeof(H));
            mag = partial;
        }
        U nonzero[128];
        B *cursor = payload;
#ifdef __AVX2__
        const auto order = _mm_setr_epi8(0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15);
        for (U j = 0; j < T / 8; j += 4) {
            U mask = 0;
            const U lengths = rd<U>(width + T + j);
            if (lengths) {
                // Each eight-point maximum identifies its highest plane without reading back payload.
                const auto group_widths = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(lengths));
                const auto repeat = _mm256_setr_epi64x(0, 0x0808080808080808LL, 0, 0x0808080808080808LL);
                const auto maxima = _mm256_shuffle_epi8(group_widths, repeat);
                const auto widths = _mm256_loadu_si256((const __m256i *)(width + 8 * j));
                const U highest = _mm256_movemask_epi8(_mm256_cmpeq_epi8(widths, maxima));
                mask = ~_mm256_movemask_epi8(_mm256_cmpeq_epi8(widths, _mm256_setzero_si256()));
                // Even an empty leaf has eight matches, so no byte borrows from the next.
                const U multiple = highest & (highest - 0x01010101u);
                const auto zero = _mm_setzero_si128();
                const U single = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_cvtsi32_si128(multiple), zero)) & 15;
                const U live = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_cvtsi32_si128(lengths), zero));
                const U packed_flags = FastBMI2 ? _pext_u32(single, live) : sparse[0][16 * live + single];
                flags.put(__builtin_popcount(live), packed_flags);
                U indices = 0;
                #pragma GCC unroll 4
                for (U part = 0; part < 4; ++part) {
                    const auto values = _mm_loadu_si128((const __m128i *)(mag + 8 * (j + part)));
                    const auto planes = transpose_planes(_mm_shuffle_epi8(values, order));
                    _mm_storeu_si128((__m128i *)cursor, planes);
                    cursor += ((lengths >> (8 * part)) & 255) - ((single >> part) & 1);
                    const U preceding = __builtin_popcount(single & ((1u << part) - 1));
                    const U position = __builtin_ctz(highest >> (8 * part));
                    indices |= (position * ((single >> part) & 1)) << (3 * preceding);
                }
                coordinates.put(3 * __builtin_popcount(single), indices);
            }
            nonzero[j / 4] = mask;
        }
#else
        std::fill_n(nonzero, T / 32, 0u);
        for (U leaf = 0; leaf < T / 8; ++leaf) {
            const U planes = width[T + leaf];
            if (!planes) continue;
            const H *values = mag + 8 * leaf;
            for (U plane = 0; plane < planes; ++plane) {
                U mask = 0;
                for (U lane = 0; lane < 8; ++lane)
                    mask |= ((values[lane] >> plane) & 1u) << lane;
                nonzero[leaf / 4] |= mask << (8 * (leaf % 4));
                *cursor++ = mask;
            }
            const U highest = cursor[-1];
            const bool single = (highest & (highest - 1)) == 0;
            flags.put(1, single);
            if (single) {
                coordinates.put(3, __builtin_ctz(highest));
                --cursor;
            }
        }
#endif
        flags.finish();
        coordinates.finish();
        append(headbuf, flags.pos, sidebuf, coordinates.pos);
        const U header = (coordinates.pos + 7) / 8;
        memcpy(tmp, headbuf, header);
        memcpy(tmp + header, payload, cursor - payload);
        Writer data{tmp, U(header + (cursor - payload)) * 8};
        for (U j = 0; j < (valid + 31) / 32; ++j) {
            const U mask = nonzero[j];
            if (mask) {
                const U signs = s[start / 32 + j];
#ifdef __AVX2__
                const U packed = FastBMI2 ? _pext_u32(signs, mask) : dense_signs(signs, mask);
#else
                const U packed = dense_signs(signs, mask);
#endif
                data.put(__builtin_popcount(mask), packed);
            }
        }
        const U raw = (17 * valid + 7) / 8;
        bool fallback = (data.pos + 7) / 8 >= raw;
        if (fallback) {
            data.pos = 0;
            data.carry = 0;
            for (U j = 0; j < valid; j++)
                data.put(17, (U(m[start + j]) << 1) |
                                 (m[start + j] ? ((s[(start + j) / 32] >> (j % 32)) & 1) : 0));
        } else {
            data.finish();
        }
        loc[cnt++] = end | (U(fallback) << 23);
        const U tile_bytes = (data.pos + 7) / 8;
        if (tmp == tail) memcpy(payload_start + end, tail, tile_bytes);
        end += tile_bytes;
    }
    if (!live) return 0;
    wr<U>(dest, live);
    for (U i = 0; i < cnt; ++i)
        memcpy(dest + 4 + 3 * i, loc + i, 3);
    const U header_bytes = 4 + 3 * cnt;
    if (header_bytes != reserved) memmove(dest + header_bytes, payload_start, end);
    return 4 + 3 * cnt + end;
}
template <bool FastBMI2> size_t encode_groups(const H *m, const U *s, U n, B *out, size_t capacity, B *work) {
    U groups = (n + group_points - 1) / group_points;
    size_t end = groups * 4;
    if (omp_get_max_threads() == 1 || groups < 2) {
        B *dst = capacity < wzp_max_bytes(n) ? work : out;
        for (U g = 0; g < groups; g++) {
            U start = g * group_points;
            U size =
                encode_group<FastBMI2>(m + start, s + start / 32, min(n - start, group_points), dst + end);
            wr<U>(dst + g * 4, size ? end : ~0u);
            end += size;
        }
        if (end > capacity) throw runtime_error("wire overflow");
        if (dst != out) memcpy(out, dst, end);
        return end;
    }
#pragma omp parallel for schedule(static)
    for (U g = 0; g < groups; g++) {
        U start = g * group_points;
        B *part = work + size_t(g) * group_bytes;
        wr<U>(part,
              encode_group<FastBMI2>(m + start, s + start / 32, min(n - start, group_points), part + 4));
    }
    if (end > capacity) throw runtime_error("wire overflow");
    for (U g = 0; g < groups; ++g) {
        U size = rd<U>(work + size_t(g) * group_bytes);
        wr<U>(out + g * 4, size ? end : ~0u);
        end += size;
    }
    if (end > capacity) throw runtime_error("wire overflow");
#pragma omp parallel for schedule(static)
    for (U g = 0; g < groups; ++g) {
        B *part = work + size_t(g) * group_bytes;
        if (rd<U>(part)) memcpy(out + rd<U>(out + g * 4), part + 4, rd<U>(part));
    }
    return end;
}

size_t wzp_encode(const H *m, const U *s, U n, B *out, size_t capacity, B *work) {
    if (!n) return 0;
    return use_bmi2 ? encode_groups<true>(m, s, n, out, capacity, work)
                    : encode_groups<false>(m, s, n, out, capacity, work);
}
template <bool Streaming> inline void clear_empty(H *out, U count) {
#ifdef __AVX2__
    if constexpr (!Streaming) return (void)memset(out, 0, 2 * count);
    if ((uintptr_t(out) & 63u) || count % 32) return (void)memset(out, 0, 2 * count);
    for (U i = 0; i < count; i += 32) {
#ifdef __AVX512F__
        _mm512_stream_si512((__m512i *)(out + i), _mm512_setzero_si512());
#else
        _mm256_stream_si256((__m256i *)(out + i), _mm256_setzero_si256());
        _mm256_stream_si256((__m256i *)(out + i + 16), _mm256_setzero_si256());
#endif
    }
#else
    std::fill_n(out, count, H{});
#endif
}
#ifdef __AVX2__
template <bool Streaming> inline void put_result(H *dst, __m128i values) {
    if constexpr (Streaming)
        _mm_stream_si128((__m128i *)dst, values);
    else
        _mm_storeu_si128((__m128i *)dst, values);
}
#endif
template <bool FastBMI2, bool Streaming>
static size_t unpack_clips(const B *wire, size_t length, U n, H *dm, U *ds,
                           U first = 0, U end = UINT32_MAX, U origin = 0) {
    constexpr U T = 4096, R = 32, bitmap = 4;
    U groups = (n + 131071) / 131072;
    if (length < 4ull * groups) throw runtime_error("truncated WZP group offsets");
    U last = min(end, groups);
    int invalid = 0;
    size_t consumed = 0;
#pragma omp parallel if (groups > 1 && omp_get_max_threads() > 1)
    {
#pragma omp for schedule(static) nowait reduction(| : invalid) reduction(+ : consumed)
        for (U g = first; g < last; g++) {
            U off = rd<U>(wire + 4 * g);
            if (off == ~0u) {
                U begin = g * group_points, valid = min(n - begin, group_points);
                begin -= origin;
                clear_empty<Streaming>(dm + begin, valid);
                memset(ds + begin / 32, 0, 4 * ((valid + 31) / 32));
                continue;
            }
            if (off < 4 * groups || off + 4ull > length) {
                invalid = 1;
                continue;
            }
            auto map = wire + off;
            U cnt = 0;
            for (U i = 0; i < bitmap; i++)
                cnt += __builtin_popcount(map[i]);
            const U tiles = min(32u, (n - g * group_points + T - 1) / T);
            if (!cnt || (tiles < 32 && rd<U>(map) >> tiles) || off + 4ull + 3 * cnt > length) {
                invalid = 1;
                continue;
            }
            auto desc = map + bitmap;
            U rank = 0, offset = 0;
            for (U t = 0; t < R && g * group_points + t * T < n; t++) {
                U start = g * 131072 + t * T, valid = min<U>(T, n - start);
                start -= origin;
                memset(ds + start / 32, 0, 4 * ((valid + 31) / 32));
                if (!(map[t / 8] >> (t % 8) & 1)) {
                    clear_empty<Streaming>(dm + start, valid);
                    continue;
                }
                U code = 0;
                memcpy(&code, desc + 3 * rank++, 3);
                if ((code & 0x7fffffu) != offset || off + 4ull + 3 * cnt + offset >= length) {
                    invalid = 1;
                    break;
                }
                const B *src = desc + 3 * cnt + offset;
                alignas(64) B tail[10240];
                size_t rem = wire + length - src;
                // Pad the final unaligned word reads, including a malformed tile's longest possible tree.
                if (rem < sizeof(tail)) {
                    memcpy(tail, src, rem);
                    memset(tail + rem, 0, sizeof(tail) - rem);
                    src = tail;
                }
                U pos = 0;
                if (code >> 23) {
                    const U raw = (valid * 17 + 7) / 8;
                    if (raw > rem || ((valid & 7) && (src[raw - 1] >> (valid & 7)))) {
                        invalid = 1;
                        break;
                    }
                    offset += raw;
                    for (U i = 0; i < valid; i++) {
                        U v = popbits(src, pos, 17);
                        dm[start + i] = v >> 1;
                        ds[(start + i) / 32] |= (v & 1) << (i % 32);
                    }
                    continue;
                }
                U top = popbits(src, pos, 5);
                if (!top || top > 16) {
                    invalid = 1;
                    break;
                }
                U count = 8;
                B levels[2 * T];
                U from = 0;

                const uint8_t root = top;
                while (count != T) {
                    const uint8_t *parents = from ? levels + from - count / 8 : &root;
                    unsigned aux = pos + header_length(parents, count / 8);
                    for (U j = 0; j < count; j += 8) {
                        const unsigned parent = parents[j / 8];
                        B *row = levels + from + j;
                        if (!parent) {
                            memset(row, 0, 8);
                            continue;
                        }
                        if (parent == 1) {
                            const unsigned mask = popbits(src, pos, 8);
                            if (!mask) invalid = 1;
#ifdef __AVX2__
                            wr<L>(row, (FastBMI2 ? _pdep_u64(mask, 0x0101010101010101ull) : expand8(mask)));
#else
                            wr<L>(row, expand8(mask));
#endif
                        } else if (parent == 2) {
                            U trits = popbits(src, pos, 13);
                            if (trits >= 6561) {
                                invalid = 1;
                                trits = 0;
                            }
                            if (!(U(trit4[trits % 81] | trit4[trits / 81]) & 0x02020202)) invalid = 1;
                            wr<U>(row, trit4[trits % 81]);
                            wr<U>(row + 4, trit4[trits / 81]);
                        } else {
                            U tag = popbits(src, pos, 16);
                            if (!((~tag & ~(tag >> 1)) & 0x5555)) invalid = 1;
                            if (!FastBMI2 && parent == 3) {
                                wr<L>(row, ones * parent - expand2(tag));
                                continue;
                            }
#ifdef __AVX2__
                            if constexpr (FastBMI2) {
                                L deltas = _pdep_u64(tag, 3 * ones);
                                L values = parent * ones - deltas;
                                L escape = deltas & (deltas >> 1) & ones;
                                if (escape && parent>3) {
                                    L fields = escape * ((1u << bits(parent - 3)) - 1);
                                    U width = __builtin_popcountll(fields);
                                    L packed = _bzhi_u64(rd<L>(src + aux / 8) >> (aux & 7), width);
                                    aux += width;
                                    L exceptions = _pdep_u64(packed, fields);
                                    if (_mm_movemask_epi8(_mm_cmpgt_epi8(_mm_cvtsi64_si128(exceptions),
                                                                         _mm_set1_epi8(parent - 3))))
                                        invalid = 1;
                                    values = (values & ~(escape * 255)) | exceptions;
                                }
                                wr<L>(row, values);
                                continue;
                            }
#endif
                            for (int k = 0; k < 8; k++) {
                                U d = (tag >> (2 * k)) & 3;
                                row[k] = d == 3 ? popbits(src, aux, bits(parent - 3)) : parent - d;
                                if (d == 3 && row[k] > parent - 3) {
                                    invalid = 1;
                                    row[k] = 0;
                                }
                            }
                        }
                    }
                    pos = aux;
                    from += count;
                    count *= 8;
                }
                if (valid < T)
                    for (U j = (valid + 7) / 8; j < 512; ++j)
                        if (levels[from - 512 + j]) invalid = 1;

                const B *width = levels + from - T / 8;
                const U active_count = active_leaves(width);
                U flags = pos;
                U coordinates = pos + active_count;
                U singles = 0;
                for (U j = 0; j < active_count; j += 32) {
                    const U word = rd<L>(src + (pos+j)/8) >> (pos&7);
                    const U remaining = active_count - j;
                    singles += __builtin_popcount(remaining < 32 ? word & ((1u << remaining) - 1) : word);
                }
                const U header_bits = coordinates + singles * 3;
                if ((header_bits & 7) && (src[header_bits / 8] >> (header_bits & 7))) invalid = 1;
                const B *cursor = src + (header_bits + 7) / 8;
                U nonzero[T / 32];
#ifdef __AVX2__
                alignas(64) H partial[T];
                H *output = valid == T ? dm + start : partial;
                const auto lanes = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
                for (U j = 0; j < T / 8; j += 4) {
                    U mask = 0;
                    const U lengths = rd<U>(width + j);
                    if (lengths) {
                        const auto zero = _mm_setzero_si128();
                        const U live = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_cvtsi32_si128(lengths), zero));
                        const U packed_flags = popbits(src, flags, __builtin_popcount(live));
                        const U single = FastBMI2 ? _pdep_u32(packed_flags, live)
                                                  : sparse[1][16 * live + packed_flags];
                        const U indices = popbits(src, coordinates, 3 * __builtin_popcount(single));
                        #pragma GCC unroll 4
                        for (U part = 0; part < 4; ++part) {
                            const U singleton = (single >> part) & 1;
                            const U length = ((lengths >> (8 * part)) & 255) - singleton;
                            const U preceding = __builtin_popcount(single & ((1u << part) - 1));
                            const U highest = singleton << ((indices >> (3 * preceding)) & 7);
                            const auto bytes = _mm_loadu_si128((const __m128i *)cursor);
                            const auto count = _mm_set1_epi8(length);
                            const auto planes = (bytes & _mm_cmpgt_epi8(count, lanes)) |
                                                (_mm_cmpeq_epi8(count, lanes) & _mm_set1_epi8(highest));
                            const auto separated = transpose_planes(planes);
                            const auto values = _mm_unpacklo_epi8(separated, _mm_srli_si128(separated, 8));
                            put_result<Streaming>(output + 8 * (j + part), values);
                            cursor += length;
                            // The header precedes the first payload byte. Ignore empty and coordinate leaves.
                            const U stored_top = ((live ^ single) >> part) & 1u;
                            invalid |= stored_top & (__builtin_popcount(cursor[-1]) < 2);
                            mask |= active_mask(values) << (8 * part);
                        }
                    } else {
                        for (U part = 0; part < 4; ++part)
                            put_result<Streaming>(output + 8 * (j + part), _mm_setzero_si128());
                    }
                    nonzero[j / 4] = mask;
                }
                if (valid < T) {
                    if constexpr (Streaming) _mm_sfence();
                    memcpy(dm + start, partial, valid * sizeof(H));
                }
#else
                std::fill_n(nonzero, T / 32, 0u);
                std::fill_n(dm + start, valid, H{});
                for (U leaf = 0; leaf < (valid + 7) / 8; ++leaf) {
                    const U planes = width[leaf];
                    if (!planes) continue;
                    const bool single = popbits(src, flags, 1);
                    for (U plane = 0; plane < planes; ++plane) {
                        const bool highest = plane + 1 == planes;
                        const U mask = highest && single ? 1u << popbits(src, coordinates, 3) : *cursor++;
                        if (highest && !single && __builtin_popcount(mask) < 2) invalid = 1;
                        nonzero[leaf / 4] |= mask << (8 * (leaf % 4));
                        for (U lane = 0; lane < min(8u, valid - 8 * leaf); ++lane)
                            dm[start + 8 * leaf + lane] |= ((mask >> lane) & 1u) << plane;
                    }
                }
#endif
                if ((valid & 31) && (nonzero[valid / 32] >> (valid & 31))) invalid = 1;
                pos = U(cursor - src) * 8;
                for (U j = 0; j < (valid + 31) / 32; ++j) {
                    const U mask = nonzero[j];
                    const U signs = U(rd<L>(src + pos / 8) >> (pos & 7));
#ifdef __AVX2__
                    ds[start / 32 + j] = FastBMI2 ? _pdep_u32(signs, mask) : sparse_signs(signs, mask);
#else
                    ds[start / 32 + j] = sparse_signs(signs, mask);
#endif
                    pos += __builtin_popcount(mask);
                }
                if (pos > 8704 * 8 || ((pos & 7) && (src[pos >> 3] >> (pos & 7)))) {
                    invalid = 1;
                    break;
                }
                const U tile_bytes = (pos + 7) / 8;
                if (tile_bytes >= ((17 * valid + 7) / 8) || tile_bytes > rem) {
                    invalid = 1;
                    break;
                }
                offset += tile_bytes;
            }
            consumed += 4 + 3 * cnt + offset;
        }
#ifdef __AVX2__
        if constexpr (Streaming) _mm_sfence();
#endif
    }
    if (invalid || (end == UINT32_MAX && 4ull * groups + consumed != length)) throw runtime_error("invalid Clip1 group or tile");
    return consumed;
}

// A group starts on a sign-word boundary. No partial words are shared here.
U encode_morton_group(const H *mag, const U *signs, U count, B *dst) {
    return use_bmi2 ? encode_group<true>(mag, signs, count, dst)
                    : encode_group<false>(mag, signs, count, dst);
}

size_t decode_morton_groups(const B *wire, size_t bytes, U n, H *mag, U *signs, U first, U end, U origin) {
    return use_bmi2 ? unpack_clips<true, false>(wire, bytes, n, mag, signs, first, end, origin)
                    : unpack_clips<false, false>(wire, bytes, n, mag, signs, first, end, origin);
}

void wzp_decode(const B *wire, size_t length, U n, H *dm, U *ds) {

#ifdef __AVX2__
    // Keep small datasets and all empty tiles cacheable below 16 Mi elements.
    bool stream = n >= 16777216 && !(uintptr_t(dm) & 63);
    if (use_bmi2) {
        if (stream)
            unpack_clips<true, true>(wire, length, n, dm, ds);
        else
            unpack_clips<true, false>(wire, length, n, dm, ds);
    } else {
        if (stream)
            unpack_clips<false, true>(wire, length, n, dm, ds);
        else
            unpack_clips<false, false>(wire, length, n, dm, ds);
    }
#else
    unpack_clips<false, false>(wire, length, n, dm, ds);
#endif
}
} // namespace waltz_cpu_detail
