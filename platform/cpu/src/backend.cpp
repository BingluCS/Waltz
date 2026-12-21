#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef __AVX2__
#include "blocked_transform.hpp"
#endif

namespace waltz_cpu_detail {

template<class T>
void dwt(const T* input, Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic) {
#ifdef __AVX2__
    // Reuse the repair buffer for low bands before PWE collection.
    tile::run<T, false>(input, b.data, b.scratch, c, lx, lz, dyadic, tile::NoHook{}, nullptr, b.errors);
#else
    std::memcpy(b.data, input, c.num * sizeof(T));
    waltz_cpu::transform<T, false>(b.data, b.scratch, c, lx, lz, dyadic);
#endif
}

template<class T>
T* direct_output(T* out, T q, int lx, int lz, const T* errors, uint32_t num_pwe) {
#ifdef __AVX2__
    // Each inverse axis grows the infinity norm by less than 32. Reserve
    // 31 bits for magnitude plus two bits for rounding and the final repair.
    const T largest = std::numeric_limits<T>::max();
    if (uintptr_t(out) % alignof(T) || !(q <= std::ldexp(largest, -33 - 5 * (2 * lx + lz))))
        return nullptr;
    for (uint32_t i = 0; i < num_pwe; ++i)
        if (!(std::fabs(errors[i]) <= largest / 2)) return nullptr;
    return out;
#else
    return nullptr; // Scalar lifting transforms the coefficient array in place.
#endif
}

template<class T>
T* idwt(Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic, T* bands, T* output) {
#ifdef __AVX2__
    // Plane synthesis with both passes uses scratch for the intermediate XY result.
    if (!output) output = (!dyadic && lz && lx) ? b.data : b.scratch;
    tile::run<T, true>(b.data, b.data, b.scratch, c, lx, lz, dyadic, tile::NoHook{}, output, bands);
    return output;
#else
    waltz_cpu::transform<T, true>(b.data, b.scratch, c, lx, lz, dyadic);
    return b.data;
#endif
}

#ifdef __AVX2__
using U = uint32_t;
using H = uint16_t;

// Workers own whole XY brick rows. A clipped brick can share its
// first or last sign word with a neighbor. Only those words need an OR.
template<class T>
U quantize_morton(Buffers<T> b, const WaltzConfig& cfg, U bz, T q, T inv_q) {
    tile::activity.init(cfg, bz);
    const U n = U(cfg.num);
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    U bx = (cfg.dimx + 15) / 16, by = (cfg.dimy + 15) / 16, bricks = bx * by * ((cfg.dimz + bz - 1) / bz);
    auto live = tile::activity.nz.data();

    int bad = 0;
    auto codes = reinterpret_cast<int32_t *>(b.scratch);
    std::vector<std::vector<std::pair<U, U>>> excess(omp_get_max_threads());
#pragma omp parallel reduction(| : bad)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < (size_t(n) + 31) / 32; i += 8192)
            memset(b.sign + i, 0, 4 * std::min<size_t>(8192, (size_t(n) + 31) / 32 - i));
        auto &ex = excess[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (U row = 0; row < bricks / bx; row++) {
            U y0 = row % by * 16, z0 = row / by * bz;
            U h = std::min(16U, cfg.dimy - y0), dep = std::min(bz, cfg.dimz - z0);
            // Quantize and write back code * q for IDWT, then pack this row in Morton order.
            for (U z = 0; z < dep; z++) {
                size_t a = plane * (z0 + z) + size_t(cfg.dimx) * y0;
                U len = cfg.dimx * h;
                bad |= !quantize(b.data + a, len, q, inv_q, codes + a);
            }
            if (bad) continue; // The quantizer may have stopped before filling codes.
            for (U x0 = 0; x0 < cfg.dimx; x0 += 16) {
                U dx = std::min(16U, cfg.dimx - x0), dy = std::min(16U, cfg.dimy - y0), dz = std::min(bz, cfg.dimz - z0);
                size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
                U slot = (dx != 16) + 2 * (dy != 16) + 4 * (dz != bz), len = dx * dy * dz, shift = base & 31;
                const H *ranks = b.rank + 8192 * slot;
                H *dst = b.mag + base;
                memset(dst, 0, len * 2);
                U any = 0;
                U sign[129];
                memset(sign, 0, 4 * ((len + shift + 31) / 32));
                for (U z = 0; z < dz; z++)
                    for (U y = 0; y < dy; y++) {
                        size_t at = plane * (z + z0) + size_t(y + y0) * cfg.dimx + x0;
                        auto r = ranks + (z * dy + y) * dx;
                        int32_t *v = codes + at;
#ifdef __AVX512F__
                        if (dx == 16 && !(y & 1) && y + 1 < dy) {
                            auto a0 = _mm512_loadu_si512(v), a1 = _mm512_loadu_si512(v + cfg.dimx);
                            auto mask =
                                _mm512_test_epi32_mask(_mm512_or_si512(a0, a1), _mm512_or_si512(a0, a1));
                            if (!mask) {
                                y++;
                                continue;
                            }
                            auto m0 = _mm512_abs_epi32(a0), m1 = _mm512_abs_epi32(a1);
                            auto over =
                                _mm512_cmpgt_epi32_mask(_mm512_max_epi32(m0, m1), _mm512_set1_epi32(65535));
                            // Morton ranks of even and odd X are consecutive. Each lane
                            // writes two u16 magnitudes in one 32-bit scatter.
                            if (!over) {
                                any |= mask;
                                auto indices =
                                    _mm512_and_si512(_mm512_loadu_si512(r), _mm512_set1_epi32(65535));
                                auto values =
                                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(m0)),
                                                       _mm512_cvtepi32_epi16(m1), 1);
                                _mm512_mask_i32scatter_epi32(dst, _mm512_test_epi32_mask(values, values),
                                                             indices, values, 2);
                                U neg = U(_mm512_movepi32_mask(a0)) | (U(_mm512_movepi32_mask(a1)) << 16);
                                while (neg) {
                                    U b = r[__builtin_ctz(neg)] + shift;
                                    neg &= neg - 1;
                                    sign[b >> 5] |= 1u << (b & 31);
                                }
                                ++y;
                                continue;
                            }
                        }
#endif
                        U nz;
                        if (dx == 16) {
#ifdef __AVX512F__
                            nz = _mm512_test_epi32_mask(_mm512_loadu_si512(v), _mm512_loadu_si512(v));
#else
                            auto z0 = _mm256_setzero_si256();
                            auto m0 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)v));
                            auto m1 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)(v + 8)));
                            nz = 65535 ^ (_mm256_movemask_ps(_mm256_castsi256_ps(m0)) |
                                          (_mm256_movemask_ps(_mm256_castsi256_ps(m1)) << 8));
#endif
                        } else
                            nz = (1u << dx) - 1;
                        any |= nz;
                        while (nz) {
                            U j = __builtin_ctz(nz);
                            nz &= nz - 1;
                            int t = v[j];
                            U m = std::abs(t), a = r[j];
                            dst[a] = std::min(65535U, m);
                            sign[(a + shift) >> 5] |= U(t < 0) << ((a + shift) & 31);
                            if (m > 65535) ex.emplace_back(at + j, m);
                        }
                    }
                live[row * bx + x0 / 16] = any != 0;
                U *sg = b.sign + (base >> 5);
                for (U j = 0; j < (len + shift + 31) / 32; j++) {
                    if ((shift && j == 0) || 32 * (j + 1) > len + shift)
                        __atomic_fetch_or(sg + j, sign[j], __ATOMIC_RELAXED);
                    else
                        sg[j] = sign[j];
                }
            }
        }
    }
    if (bad) throw std::runtime_error("coefficient out of domain");
    U num_quant_outliers = 0;
    for (auto &v : excess)
        for (auto p : v) {
            b.qidx[num_quant_outliers] = p.first;
            b.qval[num_quant_outliers++] = p.second;
        }
    return num_quant_outliers;
}

template<class T>
void dequantize_morton(Buffers<T> b, const WaltzConfig& cfg, U bz, T q) {
    tile::activity.init(cfg, bz);
    const uint16_t *ranks = b.rank, *mag = b.mag;
    const uint32_t *sign = b.sign;
    T *output = b.data;
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    uint32_t bx = (cfg.dimx + 15) / 16, by = (cfg.dimy + 15) / 16, bricks = bx * by * ((cfg.dimz + bz - 1) / bz);
    auto live = tile::activity.nz.data();
#pragma omp parallel for schedule(static)
    for (uint32_t k = 0; k < bricks; k++) {
        uint32_t x0 = k % bx * 16, y0 = k / bx % by * 16, z0 = k / (bx * by) * bz;
        uint32_t dy = std::min(16U, cfg.dimy - y0), dz = std::min(bz, cfg.dimz - z0);
        size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
        const uint32_t nx = std::min(16U, cfg.dimx - x0), ny = std::min(16U, cfg.dimy - y0),
                       nz = std::min(bz, cfg.dimz - z0);
        const unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
        const uint16_t *r = ranks + s * 8192;
        T *tile = output + size_t(z0) * plane + size_t(y0) * cfg.dimx + x0;
        live[k] = 1;
        bool done = false;
        {
#ifdef __AVX512F__
            if (nx == 16 && ny % 2 == 0) {
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t j = 0; j < nx * ny * nz; j += 32)
                    acc = _mm512_or_si512(acc, _mm512_loadu_si512(mag + base + j));
                if (!_mm512_test_epi64_mask(acc, acc)) {
                    live[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
                // For a power-of-two X extent inside a brick, every even/odd
                // X pair is adjacent in Morton order. Gather *pairs*, never
                // read past the last u16. Read bit pairs only on aligned bases.
                if (!(base & 31)) {
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y += 2) {
                            auto rank = _mm512_and_si512(_mm512_loadu_si512(r + (z * ny + y) * 16),
                                                         _mm512_set1_epi32(65535));
                            auto val = _mm512_i32gather_epi32(rank, mag + base, 2);
                            auto word =
                                _mm512_i32gather_epi32(_mm512_srli_epi32(rank, 5), sign + base / 32, 4);
                            auto pair =
                                _mm512_srlv_epi32(word, _mm512_and_si512(rank, _mm512_set1_epi32(31)));
                            auto neg = _mm512_movepi16_mask(_mm512_or_si512(
                                _mm512_slli_epi32(_mm512_and_si512(pair, _mm512_set1_epi32(1)), 15),
                                _mm512_slli_epi32(pair, 30)));
                            for (int h = 0; h < 2; h++) {
                                auto u = _mm512_cvtepu16_epi32(h ? _mm512_extracti64x4_epi64(val, 1)
                                                                 : _mm512_castsi512_si256(val));
                                auto c = _mm512_mask_sub_epi32(u, neg >> (16 * h), _mm512_setzero_si512(), u);
                                T *p = tile + plane * z + cfg.dimx * (y + h);
                                if constexpr (sizeof(T) == 4)
                                    _mm512_storeu_ps(p,
                                                     _mm512_mul_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(q)));
                                else {
                                    _mm512_storeu_pd(
                                        p, _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(c)),
                                                         _mm512_set1_pd(q)));
                                    _mm512_storeu_pd(
                                        p + 8,
                                        _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(c, 1)),
                                                      _mm512_set1_pd(q)));
                                }
                            }
                        }
                    continue;
                }
#else
            __m256i acc = _mm256_setzero_si256();
            if (nx == 16) {
                for (uint32_t j = 0; j < nx * ny * nz; j += 16)
                    acc = _mm256_or_si256(acc, _mm256_loadu_si256((__m256i *)(mag + base + j)));
                if (_mm256_testz_si256(acc, acc)) {
                    live[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
#endif
            }
            done = morton_decode(r, mag + base, sign, base, tile, cfg.dimx, plane, nx, ny, nz, q);
        }
        if (!done)
            for (uint32_t z = 0; z < nz; ++z)
                for (uint32_t y = 0; y < ny; ++y)
                    for (uint32_t x = 0; x < nx; ++x) {
                        const size_t packed = base + r[(z * ny + y) * nx + x];
                        T v = T(mag[packed]) * q;
                        tile[size_t(z) * plane + size_t(y) * cfg.dimx + x] =
                            (sign[packed / 32] >> (packed % 32) & 1U) ? -v : v;
                    }
    }
}
#else
template <class F> void traverse(const uint16_t *rank, const WaltzConfig& c, uint32_t bz, F fn) {
    size_t base = 0, plane = size_t(c.dimx) * c.dimy;
    for (uint32_t z0 = 0; z0 < c.dimz; z0 += bz)
        for (uint32_t y0 = 0; y0 < c.dimy; y0 += 16)
            for (uint32_t x0 = 0; x0 < c.dimx; x0 += 16) {
                uint32_t nx = std::min(16U, c.dimx - x0), ny = std::min(16U, c.dimy - y0),
                         nz = std::min(bz, c.dimz - z0);
                unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
                const uint16_t *r = rank + s * 8192;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            fn((z0 + z) * plane + size_t(y0 + y) * c.dimx + x0 + x,
                               base + r[(z * ny + y) * nx + x]);
                base += size_t(nx) * ny * nz;
            }
}

template<class T>
uint32_t quantize_morton(Buffers<T> b, const WaltzConfig& c, uint32_t bz, T q, T inv_q) {
    const uint32_t n = uint32_t(c.num);
    uint32_t num_quant_outliers = 0;
    std::memset(b.sign, 0, ((size_t(n) + 31) / 32) * 4);
    traverse(b.rank, c, bz, [&](size_t at, size_t packed) {
        int32_t code;
        if (!quantize_one(b.data[at], q, inv_q, code))
            throw std::runtime_error("coefficient exceeds quantization range");
        const uint32_t mag = uint32_t(std::abs(code));
        b.mag[packed] = uint16_t(std::min(mag, 65535u));
        if (code < 0) b.sign[packed / 32] |= 1U << (packed % 32);
        if (mag > 65535) {
            b.qidx[num_quant_outliers] = uint32_t(at);
            b.qval[num_quant_outliers++] = uint32_t(mag);
        }
    });
    return num_quant_outliers;
}

template<class T>
void dequantize_morton(Buffers<T> b, const WaltzConfig& c, uint32_t bz, T q) {
    traverse(b.rank, c, bz, [&](size_t at, size_t packed) {
        const T value = T(b.mag[packed]) * q;
        b.data[at] = (b.sign[packed / 32] >> (packed % 32) & 1U) ? -value : value;
    });
}
#endif

template<class T>
bool all_equal(const T *input, size_t n, T value) {
    size_t i = 0;
#ifdef __AVX2__
    using V = typename tile::Vec<T>::V;
    constexpr size_t lanes = tile::Vec<T>::W;
    for (; i + lanes <= n; i += lanes) {
        const V x = tile::Vec<T>::load(input + i);
#ifdef __AVX512F__
        if constexpr (std::is_same_v<T, float>) {
            if (_mm512_cmp_ps_mask(x, _mm512_set1_ps(value), _CMP_NEQ_UQ)) return false;
        } else {
            if (_mm512_cmp_pd_mask(x, _mm512_set1_pd(value), _CMP_NEQ_UQ)) return false;
        }
#else
        if (_mm256_movemask_epi8(reinterpret_cast<__m256i>(x != value))) return false;
#endif
    }
#endif
    for (; i < n; ++i)
        if (input[i] != value) return false;
    return true;
}

template<class T>
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0], hi = input[0];
    size_t i = 0;
#ifdef __AVX2__
    using V = typename tile::Vec<T>::V;
    constexpr size_t lanes = tile::Vec<T>::W;
    if (n >= lanes) {
        V low = tile::Vec<T>::load(input);
        V high = low;
        auto nan = low != low;
        for (i = lanes; i + lanes <= n; i += lanes) {
            const V x = tile::Vec<T>::load(input + i);
            nan |= x != x; // A later minimum or maximum can hide a NaN.
            low = low < x ? low : x;
            high = high > x ? high : x;
        }
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (nan[lane]) throw std::invalid_argument("Non-finite input");
            lo = std::min(lo, low[lane]);
            hi = std::max(hi, high[lane]);
        }
    }
#endif
    for (; i < n; ++i) {
        const T x = input[i];
        if (!std::isfinite(x)) throw std::invalid_argument("Non-finite input");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) throw std::invalid_argument("Non-finite input");
    const double range = double(hi) - double(lo);
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

template void dwt(const float*, Buffers<float>, const WaltzConfig&, int, int, bool);
template uint32_t quantize_morton(Buffers<float>, const WaltzConfig&, uint32_t, float, float);
template void dequantize_morton(Buffers<float>, const WaltzConfig&, uint32_t, float);
template float* direct_output(float*, float, int, int, const float*, uint32_t);
template float* idwt(Buffers<float>, const WaltzConfig&, int, int, bool, float*, float*);
template bool all_equal(const float*, size_t, float);
template double value_range(const float*, size_t);

template void dwt(const double*, Buffers<double>, const WaltzConfig&, int, int, bool);
template uint32_t quantize_morton(Buffers<double>, const WaltzConfig&, uint32_t, double, double);
template void dequantize_morton(Buffers<double>, const WaltzConfig&, uint32_t, double);
template double* direct_output(double*, double, int, int, const double*, uint32_t);
template double* idwt(Buffers<double>, const WaltzConfig&, int, int, bool, double*, double*);
template bool all_equal(const double*, size_t, double);
template double value_range(const double*, size_t);

} // namespace waltz_cpu_detail
