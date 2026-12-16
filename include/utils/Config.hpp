//
// Created by Bing LU on 25/5/26.
//

#pragma once

#include "utils/gpu_compat.cuh"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace WALTZ {

enum EB { EB_ABS, EB_REL };

// Disabling reports suppresses measurement only, never stream dependencies.
inline thread_local bool Waltz_report_enabled = true;

struct WZPConfig {
#if WALTZ_HIP
    static inline uint32_t workers = 0;
#else
    static inline uint32_t* host_payload = nullptr;
#endif
    static inline int device = -1;
    static inline uint32_t capacity_n = 0;
    static inline unsigned char* slots = nullptr;
    static inline unsigned char* sign_slots = nullptr;
    static inline unsigned char* cmpdata = nullptr;
    static inline uint32_t* group_done = nullptr;
    static inline unsigned long long* group_carry = nullptr;
    static inline size_t blob_capacity = 0;
    // Shared by serialized WZP operations; finish signed encode before reuse.
    static inline WALTZ::gpu::Event timing_begin = nullptr;
    static inline WALTZ::gpu::Event timing_end = nullptr;
    static inline size_t signed_payload_offset = 0;

    static double elapsed() {
        float ms;
        gpu::check(WALTZ_GPU(EventElapsedTime)(&ms, timing_begin, timing_end));
        return ms;
    }
};

class Config {
  public:
    Config() : Config(1) {}

    template <class... Dims> Config(Dims... args) {
        auto dims_ = {static_cast<uint64_t>(args)...};
        setDims(dims_.begin(), dims_.end());
    }

    template <class IterDim> uint64_t setDims(IterDim begin, IterDim end) {
        dimx = dimy = dimz = dimw = 1;
        ndims = 0;
        num = 1;

        for (; begin != end; ++begin) {
            const auto dim = static_cast<uint64_t>(*begin);
            if (dim == 0)
                throw std::invalid_argument("Waltz dimensions must be positive");
            if (dim > std::numeric_limits<uint64_t>::max() / num)
                throw std::overflow_error("Config element count exceeds uint64 capacity");
            setDim(ndims++, dim);  // Preserve singleton axes and their order.
            num *= dim;
        }
        return num;
    }

    void setDim(uint8_t i, uint64_t value) {
        switch (i) {
        case 0:
            dimx = value;
            break;
        case 1:
            dimy = value;
            break;
        case 2:
            dimz = value;
            break;
        case 3:
            dimw = value;
            break;
        default:
            throw std::invalid_argument("dimension index out of range");
        }
    }

    uint8_t ndims;
    uint64_t dimx, dimy, dimz, dimw;
    uint64_t chunkx{256}, chunky{256}, chunkz{256}, chunkw{256};
    uint64_t num;
    uint64_t blockSize = 0;
    uint8_t errorBoundMode = EB_ABS;
    double absErrorBound = 0;
    double relErrorBound = 0;
    double psnrErrorBound = 0;
    double l2normErrorBound = 0;
};

} // namespace WALTZ
