#include "codec.cuh"

namespace WALTZ {

// HIP keeps the dependent inverse levels on the caller queue. The auxiliary
// queue encodes WZP and places its payload length beside the repair counts.
template<class T>
size_t EncodeJob<T>::run(hipStream_t stream, gpu::Timer* timers,
                         double& wzp_ms, double& idwt_ms) const {
    const auto& overlap = compression_overlap;
    lossless::encode_into(magnitudes, signs, count, overlap.stream, repairs.count + 3,
                          payload, capacity, stream, overlap.begin);
    gpu::check(hipEventRecord(overlap.done, overlap.stream));
    if (Waltz_report_enabled) timers[2].start(stream);
    verify(stream);
    if (Waltz_report_enabled) timers[2].record_stop(stream);

    gpu::check(hipStreamWaitEvent(stream, overlap.done, 0));
    gpu::check(hipMemcpyAsync(g_host_outlier_counts, repairs.count, 4 * sizeof(unsigned),
                              hipMemcpyDeviceToHost, stream));
    gpu::check(hipStreamSynchronize(stream));
    if (Waltz_report_enabled) {
        wzp_ms = WZPConfig::elapsed();
        idwt_ms = static_cast<float>(timers[2].elapsed_ready());
    }
    return lossless::wzp_encoded_size(g_host_outlier_counts[3]);
}

} // namespace WALTZ
