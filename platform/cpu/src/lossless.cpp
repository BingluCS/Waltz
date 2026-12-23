#include "codec.hpp"
#include "format/Bitplanes.hpp"
#include "format/Layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Little-endian implementation of the sparse bitplane magnitude/sign
// bitstream (8192 magnitudes/chunk, 16 chunks/group, LE16 occupancy mask and active LE24 records).
// The caller supplies temporary storage for parallel groups and short output buffers.
// Invalid arguments, insufficient capacity, and malformed archives throw
// std::runtime_error. Input/output buffers must not overlap. Output buffers
// may have been modified when an exception is thrown. The current GPU
// format requires n <= UINT32_MAX/2 and total payload <= UINT32_MAX bytes.
//
// Signs are natural-index bitmaps: ceil(n / 32) uint32_t words are required,
// not a chunk-rounded allocation. Signs on zero magnitudes are discarded;
// decode clears unused bits in the final bitmap word. A full packed sign slot
// is 1024 bytes and is represented by sign code zero, not by an absent slot.
// n == 0 has an empty archive and permits null pointers.
namespace waltz_cpu_detail {
namespace {
using H = uint16_t;
using U = uint32_t;
using L = uint64_t;
using B = uint8_t;
#ifdef __AVX2__
using V = __m256i;
#endif
template <class T> inline T rd(const void *p) {
    T x;
    memcpy(&x, p, sizeof(x));
    return x;
}
template <class T> inline void wr(void *p, T v) {
    memcpy(p, &v, sizeof(v));
}
inline U pc(U x) {
    return __builtin_popcount(x);
}
inline U low(U x) {
    return __builtin_ctz(x);
}
inline U width(U x) {
    return x ? 32 - __builtin_clz(x) : 0;
}
#ifdef __AVX2__
inline U nz16(V v) {
    return _pext_u32(~_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, _mm256_setzero_si256())), 0xaaaaaaaa);
}
inline U nz32(const H *p) {
    return nz16(rd<V>(p)) | (nz16(rd<V>(p + 16)) << 16);
}
#else
inline U extract(U v, U m) {
    U z = 0, b = 1;
    while (m) {
        if (v & (m & -m)) z |= b;
        b <<= 1;
        m &= m - 1;
    }
    return z;
}
inline U deposit(U v, U m) {
    U z = 0;
    while (m) {
        if (v & 1) z |= m & -m;
        v >>= 1;
        m &= m - 1;
    }
    return z;
}
#endif
inline U active(const H *x, U *m) {
#ifdef __AVX2__
    U ac = 0;
    for (int i = 0; i < 32; i++) {
        V v = _mm256_setzero_si256();
        for (int j = 0; j < 16; j++) v = _mm256_or_si256(v, rd<V>(x + i * 256 + 16 * j));
        if (!_mm256_testz_si256(v, v)) {
            ac |= 1u << i;
            for (int j = i * 8; j < i * 8 + 8; j++) m[j] = nz32(x + j * 32);
        }
    }
    return ac;
#else
    U ac = 0;
    for (int i = 0; i < 256; i++) {
        U mask = 0;
        for (int j = 0; j < 32; j++) mask |= U(x[32 * i + j] != 0) << j;
        m[i] = mask;
        ac |= U(mask != 0) << (i / 8);
    }
    return ac;
#endif
}
inline U encode_planes(const H *x, U ac, B *dst) {
    B widths[16] = {}, tags[256] = {}, sides[512], desc[2048];
    U ns = 0;
    U np = 0, nd = 0, rank = 0;
    B literal[16384];
    U nv = 0;
    for (U g = ac; g; g &= g - 1) {
        const H *a = x + low(g) * 256;
#ifdef __AVX2__
        V mx = _mm256_setzero_si256();
        for (int j = 0; j < 16; j++) mx = _mm256_or_si256(mx, rd<V>(a + j * 16));
        auto v = _mm_or_si128(_mm256_castsi256_si128(mx), _mm256_extracti128_si256(mx, 1));
        v = _mm_or_si128(v, _mm_srli_si128(v, 8));
        v = _mm_or_si128(v, _mm_srli_si128(v, 4));
        v = _mm_or_si128(v, _mm_srli_si128(v, 2));
        U w = width(_mm_extract_epi16(v, 0));
        widths[rank / 2] |= (w - 1) << (4 * (rank % 2));
        rank++;
#else
        U mx = 0;
        for (int j = 0; j < 256; j++) mx |= a[j];
        U w = width(mx);
        widths[rank / 2] |= (w - 1) << (4 * (rank % 2));
        rank++;
#endif
        for (U b = 0; b < w; b++, np++) {
            alignas(32) H plane[16];
#ifdef __AVX2__
            auto shift = _mm_cvtsi32_si128(15 - b);
            for (int j = 0; j < 16; j++) {
                auto q = _mm256_sll_epi16(rd<V>(a + j * 16), shift);
                plane[j] = _pext_u32(_mm256_movemask_epi8(q), 0xaaaaaaaa);
#else
            U m = 0, full = 0;
            for (int j = 0; j < 32; j++) {
                U val = 0;
                for (int k = 0; k < 8; k++) val |= U((a[8 * j + k] >> b) & 1) << k;
                ((B *)plane)[j] = val;
                m |= U(val != 0) << j;
                full |= U(val == 255) << j;
#endif
            }
#ifdef __AVX2__
            U m = ~_mm256_movemask_epi8(_mm256_cmpeq_epi8(rd<V>(plane), _mm256_setzero_si256()));
#endif
            if (!m) continue;
            U n = pc(m), a = m & 65535, bh = m >> 16;
#ifdef __AVX2__
            V v = rd<V>(plane);
            bool maskonly =
                n >= 5 && n < 28 && U(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(-1)))) == m;
#else
            bool maskonly = n >= 5 && n < 28 && full == m;
#endif
            U t = n >= 28 ? 1 : (maskonly || !a || !bh || a == bh || n <= 2) ? 2 : 3;
            tags[np / 4] |= t << (2 * (np % 4));
#ifdef __AVX2__
            if (t == 1) {
                wr(literal + nv, rd<V>(plane));
                nv += 32;
                continue;
            }
#else
            if (t == 1) {
                memcpy(literal + nv, plane, 32);
                nv += 32;
                continue;
            }
#endif
            if (maskonly) {
                sides[ns++] = 2;
                wr<H>(desc + nd, 1u << 15);
                nd += 2;
                wr(literal + nv, m);
                nv += 4;
                continue;
            }
            if (t == 2) {
                U side = !bh ? 0 : !a ? 1 : a == bh ? 3 : 2;
                sides[ns++] = side;
                U d = side == 2 ? low(m) | ((width(m) - 1) << 8) : a | bh;
                wr<H>(desc + nd, d);
                nd += 2;
            } else {
                wr(desc + nd, m);
                nd += 4;
            }
            for (; m; m &= m - 1) literal[nv++] = ((B *)plane)[low(m)];
        }
    }
    for (U i = 0; i < ns; i++, np++) tags[np / 4] |= sides[i] << (2 * (np % 4));
    U nw = (rank + 1) / 2, nt = (np + 3) / 4, len = 4 + nw + nt + nd + nv;
    if (len >= 16383) return len;
    wr(dst, ac);
    memcpy(dst + 4, widths, nw);
    memcpy(dst + 4 + nw, tags, nt);
    memcpy(dst + 4 + nw + nt, desc, nd);
    memcpy(dst + 4 + nw + nt + nd, literal, nv);
    return len;
}
inline bool decode_planes(const B *p, U bytes, U count, H *x, U *m) {
    if (bytes < 4) return false;
    const B *end = p + bytes;
    U ac = rd<U>(p), na = pc(ac), np = 0, nd = 0;
    if (!ac || (ac >> ((count - 1) / 256)) > 1 || bytes < 4 + (na + 1) / 2) return false;
    const B *widths = p + 4;
    for (U i = 0; i < na; i++) np += 1 + ((widths[i / 2] >> (4 * (i % 2))) & 15);
    const B *tags = widths + (na + 1) / 2;
    if (U(end - tags) < (np + 3) / 4) return false;
    U ns = 0, si = np;
    for (U i = 0; i < np; i++) {
        U t = tags[i / 4] >> (2 * (i % 4)) & 3;
        nd += t >= 2 ? 2 * (t - 1) : 0;
        ns += t == 2;
    }
    if (U(end - tags) < (np + ns + 3) / 4 + nd) return false;
    const B *desc = tags + (np + ns + 3) / 4;
    const B *lit = desc + nd;
    U r = 0, j = 0;
#ifdef __AVX2__
    const V weights =
        _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
#endif
    for (U g = ac; g; g &= g - 1, r++) {
        U tile = low(g), w = 1 + ((widths[r / 2] >> (4 * (r % 2))) & 15);
#ifdef __AVX2__
        alignas(32) H planes[16][16];
        V nz = _mm256_setzero_si256();
#else
        alignas(32) H planes[16][16];
        U nz[8] = {};
#endif
        for (U b = 0; b < w; b++, j++) {
            U t = tags[j / 4] >> (2 * (j % 4)) & 3;
            if ((!t && b + 1 == w) || (t == 1 && end - lit < 32)) return false;
#ifdef __AVX2__
            if (t == 1) {
                wr(planes[b], rd<V>(lit));
                lit += 32;
            }
#else
            if (t == 1) {
                memcpy(planes[b], lit, 32);
                lit += 32;
            }
#endif
            else {
#ifdef __AVX2__
                wr(planes[b], _mm256_setzero_si256());
#else
                memset(planes[b], 0, 32);
#endif
                U mask = 0;
                bool implicit_ones = false;
                if (t == 2) {
                    U side = (tags[si / 4] >> (2 * (si % 4))) & 3, d = rd<H>(desc);
                    si++;
                    if (side == 2 && d == 0x8000) {
                        if (end - lit < 4) return false;
                        U bits = rd<U>(lit);
                        if (!bits) return false;
                        implicit_ones = true;
                        lit += 4;
#ifdef __AVX2__
                        for (int k = 0; k < 4; k++) {
                            L block = _pdep_u64(bits >> (8 * k), 0x0101010101010101ULL);
                            wr((B *)planes[b] + k * 8, block * 255);
                        }
#else
                        for (int k = 0; k < 32; k++) ((B *)planes[b])[k] = ((bits >> k) & 1) * 255;
#endif
                    } else {
                        if (side == 2 && (desc[0] >= 32 || desc[1] >= 32)) return false;
                        mask = side == 0   ? d
                               : side == 1 ? d << 16
                               : side == 2 ? ((1u << desc[0]) | (1u << desc[1]))
                                           : d * 65537u;
                    }
                    desc += 2;
                }
                if (t == 3) {
                    mask = rd<U>(desc);
                    desc += 4;
                }
                if (t && !implicit_ones && (!mask || U(end - lit) < pc(mask))) return false;
                for (; mask; mask &= mask - 1) ((B *)planes[b])[low(mask)] = *lit++;
            }
#ifdef __AVX2__
            nz = _mm256_or_si256(nz, rd<V>(planes[b]));
#else
            for (int k = 0; k < 8; k++) nz[k] |= rd<U>((B *)planes[b] + k * 4);
#endif
        }
#ifdef __AVX2__
        wr(m + 8 * tile, nz);
        for (int h = 0; h < 16; h++) {
            V a = _mm256_setzero_si256();
            for (U b = 0; b < w; b++) {
                V v = _mm256_set1_epi16(planes[b][h]);
                V ones = _mm256_cmpeq_epi16(_mm256_and_si256(v, weights), weights);
                a = _mm256_or_si256(a, _mm256_and_si256(ones, _mm256_set1_epi16(1u << b)));
            }
            wr(x + tile * 256 + 16 * h, a);
        }
#else
        memcpy(m + 8 * tile, nz, 32);
        for (int i = 0; i < 256; i++) {
            H val = 0;
            for (unsigned b = 0; b < w; b++) val |= H((planes[b][i / 16] >> (i % 16)) & 1) << b;
            x[tile * 256 + i] = val;
        }
#endif
    }
    return lit == end;
}
static size_t encode_groups(const H *mag, const U *sg, U n, B *out) {
    U groups = (n + 131071) / 131072;
    auto body = out + 4 * groups, p = body;
    alignas(32) B data[16384];
    alignas(32) H tail[8192];
    for (U g = 0; g < groups; g++) {
        auto start = p;
        H occ = 0;
        B rec[48];
        U r = 0;
        for (U b = 0; b < 16; b++) {
            U off = (g * 16 + b) * 8192;
            if (off >= n) break;
            U num = std::min(8192u, n - off);
            auto x = mag + off;
            if (num < 8192) {
                memcpy(tail, x, 2 * num);
                memset(tail + num, 0, 2 * (8192 - num));
                x = tail;
            }
            U m[256], ac = active(x, m);
            if (!ac) continue;
            occ |= 1u << b;
            U len = encode_planes(x, ac, data);
            bool raw = len >= 16383 || len >= num * 2;
            if (raw) len = num * 2;
            memcpy(p, raw ? (const void *)x : (const void *)data, len);
            p += len;
            U bit = 0;
            L word = 0;
            auto sign_start = p;
            for (U s = ac; s; s &= s - 1)
                for (U i = 8 * low(s); i < 8 * low(s) + 8; i++)
                    if (m[i]) {
#ifdef __AVX2__
                        word |= L(_pext_u32(sg[off / 32 + i], m[i])) << bit;
                        bit += pc(m[i]);
#else
                        word |= L(extract(sg[off / 32 + i], m[i])) << bit;
                        bit += pc(m[i]);
#endif
                        if (bit >= 32) {
                            wr<U>(p, word);
                            p += 4;
                            bit -= 32;
                            word >>= 32;
                        }
                    }
            for (U i = 0; i < bit; i += 8) *p++ = word >> i;
            U code = (raw ? 16383 : len) | (((p - sign_start) & 1023) << 14);
            memcpy(rec + 3 * r++, &code, 3);
        }
        if (occ && size_t(start - body) >= UINT32_MAX) throw std::runtime_error("WZP offset overflow");
        wr<U>(out + 4 * g, occ ? U(start - body) : ~0u);
        if (occ) {
            U gap = 2 + r * 3;
            memmove(start + gap, start, p - start);
            wr(start, occ);
            memcpy(start + 2, rec, 3 * r);
            p += gap;
        }
    }
    return p - out;
}
bool decode(const B *in, U n, H *mag, U *sg) {
    int invalid = 0;
    U groups = (n + 131071) / 131072;
    alignas(32) H tail[8192];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(tail) reduction(| : invalid)
#endif
    for (U g = 0; g < groups; g++) {
        U off = rd<U>(in + 4 * g), g0 = g * 131072, num = std::min(n - g0, 131072u);
        memset(mag + g0, 0, num * 2);
        memset(sg + g0 / 32, 0, 4 * ((num + 31) / 32));
        if (off == ~0u) continue;
        auto rec = in + 4 * groups + off + 2;
        U mask = rd<H>(rec - 2);
        auto p = rec + 3 * pc(mask);
        for (; mask; mask &= mask - 1, rec += 3) {
            U c = rd<U>(rec) & 0xffffff, b = g0 + 8192 * low(mask), sz = std::min(n - b, 8192u),
              len = c & 16383;
            U ns = c >> 14;
            if (!ns) ns = 1024;
            U m[256] = {};
            H *x = mag + b;
            if (sz < 8192) {
                x = tail;
                memset(x, 0, sizeof(tail));
            }
            if (len == 16383) {
                len = sz * 2;
                memcpy(x, p, len);
                active(x, m);
            } else if (!decode_planes(p, len, sz, x, m)) {
                invalid = 1;
                break;
            }
            if (sz < 8192) {
                const U rem = sz % 32;
                if (rem && (m[sz / 32] >> rem)) invalid = 1;
                for (U i = (sz + 31) / 32; i < 256; ++i)
                    if (m[i]) invalid = 1;
                memcpy(mag + b, x, sz * 2);
            }
            p += len;
            U bits = 0;
            L z = 0;
            auto q = p;
            p += ns;
            for (U i = 0; i < (sz + 31) / 32; i++)
                if (m[i]) {
                    U cnt = pc(m[i]);
                    if (cnt > bits) {
                        U size = std::min(4u, U(p - q)), u = 0;
                        if (size == 4)
                            u = rd<U>(q);
                        else
                            memcpy(&u, q, size);
                        z |= L(u) << bits;
                        bits += 8 * size;
                        q += size;
                        if (bits < cnt) {
                            invalid = 1;
                            break;
                        }
                    }
#ifdef __AVX2__
                    sg[b / 32 + i] = _pdep_u32(z, m[i]);
                    z >>= cnt;
                    bits -= cnt;
#else
                    sg[b / 32 + i] = deposit(z, m[i]);
                    z >>= cnt;
                    bits -= cnt;
#endif
                }
            // The decoder must consume exactly ceil(nnz/8) sign bytes.
            if (q != p || bits >= 8 || z != 0) invalid = 1;
        }
    }
    return !invalid;
}

// One group holds 16 chunks of 8192 magnitudes, their sign bits and directory.
constexpr size_t group_stride = 131072 * 2 + 16384 + 64;
} // namespace

size_t wzp_max_bytes(uint32_t n) {
    if (n > UINT32_MAX / 2) throw std::runtime_error("WZP element count overflow");
    return WALTZ::lossless::wzp_maxsize(n);
}

uint64_t wzp_work_bytes(uint32_t n) {
    const uint64_t groups = (uint64_t(n) + 131071) / 131072;
    if (omp_get_max_threads() == 1 || groups < 2) return wzp_max_bytes(n);
    return groups * (group_stride + sizeof(uint32_t));
}

size_t wzp_encode(const uint16_t *x, const uint32_t *s, uint32_t n, uint8_t *out, size_t cap,
                  uint8_t* work) {
    if (!n) return 0;
    if (!x || !s || !out || !cap) throw std::runtime_error("invalid WZP buffers");
    const size_t limit = wzp_max_bytes(n);
    const U ng = (size_t(n) + 131071) / 131072;
    if (omp_get_max_threads() == 1 || ng < 2) {
        B* dst = cap < limit ? work : out;
        const size_t len = encode_groups(x, s, n, dst);
        if (len > cap || len > UINT32_MAX) throw std::runtime_error("insufficient WZP capacity");
        if (dst != out) memcpy(out, dst, len);
        return len;
    }

    // Each worker emits complete groups. Compute their final offsets before copying.
    if (cap < 4 * ng) throw std::runtime_error("insufficient WZP capacity");
    U* sizes = reinterpret_cast<U*>(work + ng * group_stride);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (U g = 0; g < ng; g++) {
        U a = g * 131072;
        sizes[g] = encode_groups(x + a, s + a / 32, std::min(n - a, 131072U), work + group_stride * g) - 4;
    }
    uint64_t pos = 0;
    for (U g = 0; g < ng; g++) {
        wr<U>(out + 4 * g, sizes[g] ? U(pos) : ~0U);
        pos += sizes[g];
        if (pos > std::min<size_t>(cap, UINT32_MAX) - 4 * ng)
            throw std::runtime_error("insufficient WZP capacity");
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (U g = 0; g < ng; g++)
        if (sizes[g]) memcpy(out + 4 * ng + rd<U>(out + 4 * g), work + group_stride * g + 4, sizes[g]);
    return 4 * ng + pos;
}

void wzp_decode(const uint8_t *in, size_t bytes, uint32_t n, uint16_t *x, uint32_t *s) {
    if (!n && !bytes) return;
    if (!n || !in || !x || !s || bytes > wzp_max_bytes(n) || !WALTZ::planes::valid_directory(in, bytes, n))
        throw std::runtime_error("invalid sparse bitplane stream");
    if (!decode(in, n, x, s)) throw std::runtime_error("invalid sparse bitplane payload");
}
} // namespace waltz_cpu_detail
