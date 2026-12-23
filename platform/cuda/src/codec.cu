#include "codec.cuh"

namespace WALTZ {

// CUDA keeps WZP on the caller stream and runs the inverse transform on
// the repair stream as soon as the forward transform has finished.
template<class Verify>
static size_t encode_and_verify(const uint16_t* magnitudes, const uint32_t* signs, uint32_t count,
                                unsigned char* payload, size_t capacity, unsigned* counters,
                                Verify verify, gpu::Stream stream, gpu::Timer* timers,
                                double& wzp_ms, double& idwt_ms) {
    const auto& overlap = compression_overlap;
    lossless::encode_into(magnitudes, signs, count, stream, payload, capacity);

    gpu::check(cudaStreamWaitEvent(overlap.stream, timers[1].end, 0));
    gpu::check(cudaMemsetAsync(counters, 0, sizeof(unsigned), overlap.stream));
    gpu::check(cudaEventRecord(overlap.begin, overlap.stream));
    verify(overlap.stream);
    gpu::check(cudaEventRecord(overlap.done, overlap.stream));

    const size_t bytes = lossless::finish_encode(&wzp_ms);
    gpu::check(cudaStreamWaitEvent(stream, overlap.done, 0));
    gpu::check(cudaMemcpyAsync(g_host_outlier_counts, counters, 3 * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream));
    gpu::check(cudaStreamSynchronize(stream));
    float elapsed = 0;
    gpu::check(cudaEventElapsedTime(&elapsed, overlap.begin, overlap.done));
    idwt_ms = elapsed;
    return bytes;
}

} // namespace WALTZ
