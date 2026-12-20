//
// Created by Bing LU on 25/5/26.
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdint>

// Host-side reporting shared by the compression and decompression pipelines.
namespace WALTZ {

// Disabling reports suppresses measurement only, never stream dependencies.
inline thread_local bool Waltz_report_enabled = true;

struct CompressionTimes {
    double block_rank, dwt, quant, wzp, idwt, outlier;
};

struct DecompressionTimes {
    double block_offset, wzp, unquant, idwt, outlier;
};

// Preserve the existing binary-byte throughput convention and zero-time output.
inline double Waltz_throughput(std::size_t bytes, double ms) {
    return ms > 0.0 ? static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) / ms * 1000.0 : 0.0;
}

inline void Waltz_print_stage(const char* name, std::size_t bytes, double ms,
                             const char* note = "") {
    std::printf("  %-12s %-12.6f %-10.4f%s\n", name, ms, Waltz_throughput(bytes, ms), note);
}

inline void Waltz_print_header(bool decompress = false) {
    std::printf("\n  \033[1m%-12s %-12s %-20s\033[0m%s\n",
                "type", "time (ms)", "throughput (GB/s)", decompress ? "  [decompress]" : "");
}

inline void Waltz_print_total(std::size_t bytes, double ms) {
    std::printf("  \033[1m%-12s %-12.6f %-10.4f\033[0m\n\n",
                "total", ms, Waltz_throughput(bytes, ms));
}

template <typename T>
inline void Waltz_print_compression(std::size_t bytes, const CompressionTimes& t,
                                   std::size_t mag_bytes, std::uint32_t pwe_count,
                                   std::uint32_t qout_count, std::size_t blob_bytes) {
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

    const std::size_t index_bytes = static_cast<std::size_t>(pwe_count) * sizeof(std::uint32_t);
    const std::size_t error_bytes = static_cast<std::size_t>(pwe_count) * sizeof(T);
    const std::size_t out_bytes = index_bytes + error_bytes;
    const std::size_t qout_bytes = static_cast<std::size_t>(qout_count) * (sizeof(std::uint32_t) + sizeof(std::int32_t));
    const std::size_t stored_bytes = blob_bytes != 0U ? blob_bytes : mag_bytes + out_bytes + qout_bytes;
    std::printf("  %-17s = %.5f\n", "Compression Ratio",
                static_cast<double>(bytes) / static_cast<double>(stored_bytes));
}

inline void Waltz_print_decompression(std::size_t bytes, std::size_t blob_bytes, const DecompressionTimes& t) {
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
