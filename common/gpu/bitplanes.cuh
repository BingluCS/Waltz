#pragma once
// One 512-thread block processes 32 tiles of 256 magnitudes.
// Plane tags and compact descriptors use logical 16-lane teams.
#define D __device__ __forceinline__
using U = unsigned;
using H = unsigned short;
using L = unsigned long long;
#if WALTZ_HIP
D U prefix(U v, byte *tmp, U &total) {
    U l = threadIdx.x & 63, w = threadIdx.x / 64, x = v;
    U *s = (U *)tmp;
#pragma unroll
    for (int j = 1; j < 64; j *= 2) {
        U a = __shfl_up(x, j, 64);
        if (l >= j) x += a;
    }
    if (l == 63) s[w] = x;
    __syncthreads();
    U base = 0;
    total = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U a = s[j];
        if (j < w) base += a;
        total += a;
    }
    __syncthreads();
    return x - v + base;
}
D U interleave(U x, U y, U selector) {
    U shift = selector == 0x7531 ? 8 : 0;
    x >>= shift;
    y >>= shift;
    return (x & 255) | ((x >> 8) & 0xff00) | ((y & 255) << 16) | ((y & 0xff0000) << 8);
}
#else
D U prefix(U v, byte *tmp, U &total) {
    U l = threadIdx.x % 32, w = threadIdx.x / 32, x = v;
    U *s = (U *)tmp;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        U y = __shfl_up_sync(~0u, x, j);
        if (l >= j) x += y;
    }
    if (l == 31) s[w] = x;
    __syncthreads();
    U part = l < 16 ? s[l] : 0;
#if __CUDA_ARCH__ >= 800
    total = __reduce_add_sync(~0u, part);
    U base = __reduce_add_sync(~0u, l < w ? part : 0);
#else
    total = part;
    U base = l < w ? part : 0;
    for (int j = 16; j; j >>= 1) {
        total += __shfl_xor_sync(~0u, total, j);
        base += __shfl_xor_sync(~0u, base, j);
    }
#endif
    __syncthreads();
    return x - v + base;
}
D U interleave(U x, U y, U selector) {
    return __byte_perm(x, y, selector);
}
#endif
D U get4(const byte *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (U(p[3]) << 24);
}
D void put4(byte *p, U x) {
    p[0] = x;
    p[1] = x >> 8;
    p[2] = x >> 16;
    p[3] = x >> 24;
}
D void nibble(byte *p, U i, U x) {
    atomicOr((U *)p + i / 8, x << (4 * (i % 8)));
}
D U below(U n) {
    return (1u << n) - 1;
}

// Involutory 8x8 transpose. Two halves of 16-bit data, no tables.
D L tr(L x) {
    L v = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaull;
    x ^= v ^ (v << 7);
    v = (x ^ (x >> 14)) & 0x0000cccc0000ccccull;
    x ^= v ^ (v << 14);
    v = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ull;
    return x ^ v ^ (v << 28);
}
D U pack_planes(byte *raw, byte *scratch, byte *tmp) {
    U i = threadIdx.x, s = i / 16, b = i % 16;
    auto plane = (H *)scratch;
    // Each thread transposes two short rows into a pair of plane bytes.
    // Each 16-lane team produces one 256-element tile.
    U local = 0;
    L lo[2], hi[2];
#pragma unroll
    for (int a = 0; a < 2; a++) {
        auto v = ((uint4 *)raw)[i * 2 + a];
        local |= v.x | v.y | v.z | v.w;
        lo[a] = interleave(v.x, v.y, 0x6420) | (L(interleave(v.z, v.w, 0x6420)) << 32);
        hi[a] = interleave(v.x, v.y, 0x7531) | (L(interleave(v.z, v.w, 0x7531)) << 32);
    }
    local = (local | (local >> 16)) & 65535;
    if (!i) *(U *)(tmp + 256) = 0;
#if WALTZ_HIP
#pragma unroll
    for (int t = 8; t; t >>= 1) local |= __shfl_xor(local, t, 16);
    U width = local ? 32 - __clz(local) : 0;
#else
#if __CUDA_ARCH__ >= 800
    U pair = __reduce_or_sync(~0u, local << ((s & 1) * 16));
#else
    U pair = local << ((s & 1) * 16);
    for (int j = 16; j; j >>= 1) pair |= __shfl_xor_sync(~0u, pair, j);
#endif
    U width = 32 - __clz((pair >> ((s & 1) * 16)) & 65535);
#endif
    __syncthreads();
    if (!b && width) atomicOr((U *)(tmp + 256), 1u << s);
    if (width) {
        lo[0] = tr(lo[0]);
        lo[1] = tr(lo[1]);
        if (width > 8) {
            hi[0] = tr(hi[0]);
            hi[1] = tr(hi[1]);
        }
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (j < width) {
                U x = ((j < 8 ? lo[0] : hi[0]) >> ((j % 8) * 8)) & 255;
                U y = ((j < 8 ? lo[1] : hi[1]) >> ((j % 8) * 8)) & 255;
                plane[s * 256 + j * 16 + ((b + j) & 15)] = x | (y << 8);
            }
    }
    __syncthreads();
    U m = 0, mixed = 0;
    if (b < width) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            U x = plane[i * 16 + ((j + b) & 15)];
            mixed |= x ^ (x >> 1);
            m |= (U((x & 255) != 0) + 2 * U(x >> 8 != 0)) << (j * 2);
        }
    }
    __syncthreads();
    U active = *(U *)(tmp + 256);
    if (i < 70) ((U *)raw)[i] = i ? 0 : active;
    U rank = __popc(active & below(s));
    // Pack widths and types in scratch until every offset is known.
    U n = __popc(m), lo16 = m & 65535, hi16 = m >> 16;
    // A plane made only of zero and all-one bytes is itself a repeated-bit mask.
    bool maskonly = !(mixed & 0x7f7f) && n >= 5 && n < 28;
    bool shortmask = maskonly || !lo16 || !hi16 || n <= 2 || lo16 == hi16;
    U kind = !n ? 0 : (n >= 28 ? 1 : (shortmask ? 2 : 3));
    U desc = kind == 3 ? 4 : kind == 2 ? 2 : 0, bytes = maskonly ? 4 : kind == 1 ? 32 : n;
    U all, part = prefix((b < width) + ((kind == 2) << 10) + (desc << 20), tmp, all);
    U cnt = all & 1023, nh = all >> 20, po = part & 1023, dh = part >> 20;
    U ns = (all >> 10) & 1023, si = (part >> 10) & 1023;
    U base = 4 + (__popc(active) + 1) / 2, tags = (cnt + ns + 3) / 4;
    U sum, pos = prefix(bytes, tmp, sum);
    U size = base + tags + nh + sum;
    if (size >= 16383) return size;
    if (b == 0 && width) nibble(raw + 4, rank, width - 1);
    if (b < width && kind) {
        U off = 8 * base + 2 * po;
        atomicOr((U *)raw + off / 32, kind << (off % 32));
    }
    if (kind == 2) {
        U off = 8 * base + 2 * (cnt + si);
        U side = maskonly ? 2 : !hi16 ? 0 : !lo16 ? 1 : lo16 == hi16 ? 3 : 2;
        if (side) atomicOr((U *)raw + off / 32, side << (off % 32));
    }
    __syncthreads();
    byte *p = raw + base + tags + dh;
    if (kind == 3) put4(p, m);
    if (kind == 2) {
        U d = maskonly                           ? (1u << 15)
              : (!lo16 || !hi16 || lo16 == hi16) ? lo16 | hi16
                                                 : U(__ffs(m) - 1) | ((31 - __clz(m)) << 8);
        p[0] = d;
        p[1] = d >> 8;
    }
    U *masks = (U *)tmp;
    H *starts = (H *)(masks + 512);
    masks[i] = maskonly ? 0 : kind == 1 ? ~0u : m;
    starts[i] = pos;
    if (maskonly) put4(raw + base + tags + nh + pos, m);
    __syncthreads();
    for (U j = 0; j < width; j++) {
        U k = s * 16 + j, v = masks[k], live = (v >> (b * 2)) & 3;
        if (live) {
            U offset = starts[k] + __popc(v & below(b * 2));
            U ax = U((j < 8 ? lo[0] : hi[0]) >> ((j % 8) * 8)) & 255;
            U ay = U((j < 8 ? lo[1] : hi[1]) >> ((j % 8) * 8)) & 255;
            U pair = ax | (ay << 8);
            byte *q = raw + base + tags + nh + offset;
            if (live & 1) *q++ = pair;
            if (live & 2) *q = pair >> 8;
        }
    }
    __syncthreads();
    return size;
}
D U unpack_planes(byte *enc, byte *scratch, byte *tmp) {
    U i = threadIdx.x, s = i / 16, b = i % 16, active = *(U *)enc;
    U rank = __popc(active & below(s));
    U width = (active >> s & 1) ? 1 + ((enc[4 + rank / 2] >> (4 * (rank % 2))) & 15) : 0;
    U cnt, pi = prefix(b < width, tmp, cnt);
    U base = 4 + (__popc(active) + 1) / 2, tags = (cnt + 3) / 4;
    U kind = b < width ? (enc[base + pi / 4] >> (2 * (pi % 4))) & 3 : 0;
    U both, ds = prefix(((kind == 3 ? 4 : kind == 2 ? 2 : 0) << 10) + (kind == 2), tmp, both);
    U nh = both >> 10, dh = ds >> 10, si = cnt + (ds & 1023);
    tags = (cnt + (both & 1023) + 3) / 4;
    byte *p = enc + base + tags + dh;
    U m = kind == 1 ? ~0u : kind == 3 ? get4(p) : 0;
    bool maskonly = false;
    if (kind == 2) {
        U side = (enc[base + si / 4] >> (2 * (si % 4))) & 3, d = U(p[0]) + 256 * p[1];
        maskonly = side == 2 && (d >> 15);
        m = side == 0   ? d
            : side == 1 ? d << 16
            : side == 2 ? ((1u << (p[0] & 31)) | (1u << (p[1] & 31)))
                        : d * 65537u;
    }
    U sz, pos = prefix(maskonly ? 4 : __popc(m), tmp, sz);
    p = enc + base + tags + nh + pos;
    auto plane = (H *)scratch;
    if (maskonly) {
        m = get4(p);
#pragma unroll
        for (int j = 0; j < 16; j++) {
            U h = m >> (j * 2);
            plane[i * 16 + ((j + b) & 15)] = 255 * ((h & 1) + ((h & 2) << 7));
        }
    } else
#pragma unroll 4
        for (int j = 0; j < 16; j++) {
            U h = m >> (j * 2), x = (h & 1) ? *p++ : 0;
            if (h & 2) x |= U(*p++) << 8;
            plane[i * 16 + ((j + b) & 15)] = x;
        }
    __syncthreads();
    U nz = 0;
    L lo[2] = {}, hi[2] = {};
#pragma unroll
    for (int j = 0; j < 16; j++) {
        U x = plane[s * 256 + j * 16 + ((b + j) & 15)];
        nz |= x;
        if (j < 8) {
            lo[0] |= L(x & 255) << (j * 8);
            lo[1] |= L(x >> 8) << (j * 8);
        } else {
            hi[0] |= L(x & 255) << ((j - 8) * 8);
            hi[1] |= L(x >> 8) << ((j - 8) * 8);
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        L x = tr(lo[a]), y = tr(hi[a]);
#pragma unroll
        for (int j = 0; j < 8; j++)
            ((H *)enc)[i * 16 + a * 8 + j] = ((x >> (8 * j)) & 255) | (((y >> (8 * j)) & 255) << 8);
    }
    __syncthreads();
    return nz;
}

#undef D
