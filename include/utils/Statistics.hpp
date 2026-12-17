//
// Created by Bing LU on 25/5/26.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include "utils/Config.hpp"
#include <stdexcept>

// Host-side reporting shared by the compression and decompression pipelines.
namespace WALTZ {

struct CompressionTimes {
    double block_rank, dwt, quant, wzp, idwt, outlier;
};

struct DecompressionTimes {
    double block_offset, wzp, unquant, idwt, outlier;
};

// Preserve the existing binary-byte throughput convention and zero-time output.
inline double Waltz_throughput(size_t bytes, double ms) {
    return ms > 0.0 ? static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) / ms * 1000.0 : 0.0;
}

inline void Waltz_print_stage(const char* name, size_t bytes, double ms,
                             const char* note = "") {
    std::printf("  %-12s %-12.6f %-10.4f%s\n", name, ms, Waltz_throughput(bytes, ms), note);
}

inline void Waltz_print_header(bool decompress = false) {
    std::printf("\n  \033[1m%-12s %-12s %-20s\033[0m%s\n",
                "type", "time (ms)", "throughput (GB/s)", decompress ? "  [decompress]" : "");
}

inline void Waltz_print_total(size_t bytes, double ms) {
    std::printf("  \033[1m%-12s %-12.6f %-10.4f\033[0m\n\n",
                "total", ms, Waltz_throughput(bytes, ms));
}

template <typename T>
inline void Waltz_print_compression(size_t bytes, const CompressionTimes& t,
                                   size_t mag_bytes, uint32_t pwe_count,
                                   uint32_t qout_count, size_t blob_bytes) {
    if (!Waltz_report_enabled)
        return;
    Waltz_print_header();
    Waltz_print_stage("block-rank", bytes, t.block_rank);
    Waltz_print_stage("DWT", bytes, t.dwt);
    Waltz_print_stage("quant", bytes, t.quant);
    Waltz_print_stage("mag+sign-WZP", bytes, t.wzp, "   (sign fused in)");
    Waltz_print_stage("IDWT", bytes, t.idwt);
    Waltz_print_stage("outlier", bytes, t.outlier);
    // Reconstruction and its queued repair pack overlap WZP. This stage sum
    // still excludes host gaps and archive assembly; it is not API E2E time.
    Waltz_print_total(bytes, t.block_rank + t.dwt + t.quant +
                                std::max(t.wzp, t.idwt + t.outlier));

    const size_t index_bytes = static_cast<size_t>(pwe_count) * sizeof(uint32_t);
    const size_t error_bytes = static_cast<size_t>(pwe_count) * sizeof(T);
    const size_t out_bytes = index_bytes + error_bytes;
    const size_t qout_bytes = static_cast<size_t>(qout_count) * (sizeof(uint32_t) + sizeof(int32_t));
    const size_t stored_bytes = blob_bytes != 0U ? blob_bytes : mag_bytes + out_bytes + qout_bytes;
    std::printf("  %-17s = %.5f\n", "Compression Ratio",
                static_cast<double>(bytes) / static_cast<double>(stored_bytes));
}

inline void Waltz_print_decompression(size_t bytes, size_t blob_bytes, const DecompressionTimes& t) {
    if (!Waltz_report_enabled)
        return;
    Waltz_print_header(true);
    Waltz_print_stage("block-offset", bytes, t.block_offset);
    Waltz_print_stage("WZP+sign", bytes, t.wzp, "   (sign fused in)");
    Waltz_print_stage("unquant", bytes, t.unquant);
    Waltz_print_stage("IDWT", bytes, t.idwt);
    Waltz_print_stage("outlier-fix", bytes, t.outlier);
    Waltz_print_total(bytes, t.block_offset + t.wzp + t.unquant + t.idwt + t.outlier);
    std::printf("  %-17s = %.5f\n", "Compression Ratio",
                static_cast<double>(bytes) / static_cast<double>(blob_bytes));
}

} // namespace WALTZ

template <typename T> void statistic(const T* ori_data, const T* data, size_t num_elements) {
    if (num_elements == 0)
        throw std::invalid_argument("statistic requires at least one element");
    double max_value = ori_data[0], min_value = ori_data[0];
    double max_err = 0.0, l2_err = 0.0;
    size_t max_err_idx = 0;
    for (size_t i = 0; i < num_elements; ++i) {
        if (max_value < ori_data[i])
            max_value = ori_data[i];
        if (min_value > ori_data[i])
            min_value = ori_data[i];
        // Preserve the previous T-precision subtraction and accumulation order.
        const double err = std::fabs(data[i] - ori_data[i]);
        if (max_err < err) {
            max_err = err;
            max_err_idx = i;
        }
        l2_err += err * err;
    }
    const double mse = l2_err / num_elements;
    const double range = max_value - min_value;
    if (range == 0) {
        std::printf("  Max_E  = %.15lf, idx = %zu\n", max_err, max_err_idx);
        std::printf("  Max_RE, PSNR, NRMSE = N/A (constant input)\n");
        return;
    }
    const double psnr = 20 * std::log10(range) - 10 * std::log10(mse);
    const double nrmse = std::sqrt(mse) / range;
    std::printf("  Max_E  = %.15lf, idx = %zu\n", max_err, max_err_idx);
    std::printf("  Max_RE = %G\n", max_err / range);
    std::printf("  PSNR = %.7lf, NRMSE = %.10G\n", psnr, nrmse);
}
