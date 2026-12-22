#include "codec.cuh"

namespace WALTZ {

// CUDA keeps WZP on the caller stream and runs the inverse transform on
// the repair stream as soon as the forward transform has finished.
template<class T>
size_t EncodeJob<T>::run(cudaStream_t stream, gpu::Timer* timers,
                         double& wzp_ms, double& idwt_ms) const {
    const auto& overlap = compression_overlap;
    lossless::encode_into(magnitudes, signs, count, stream, payload, capacity);

    gpu::check(cudaStreamWaitEvent(overlap.stream, timers[1].end, 0));
    gpu::check(cudaMemsetAsync(repairs.count, 0, sizeof(unsigned), overlap.stream));
    gpu::check(cudaEventRecord(overlap.begin, overlap.stream));
    verify(overlap.stream);
    gpu::check(cudaEventRecord(overlap.done, overlap.stream));

    const size_t bytes = lossless::finish_encode(&wzp_ms);
    gpu::check(cudaStreamWaitEvent(stream, overlap.done, 0));
    gpu::check(cudaMemcpyAsync(g_host_outlier_counts, repairs.count, 3 * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream));
    gpu::check(cudaStreamSynchronize(stream));
    float elapsed = 0;
    gpu::check(cudaEventElapsedTime(&elapsed, overlap.begin, overlap.done));
    idwt_ms = elapsed;
    return bytes;
}

} // namespace WALTZ
