#include "codec.cuh"

namespace WALTZ {

// HIP keeps the dependent inverse levels on the caller queue. The auxiliary
// queue encodes WZP and places its payload length beside the repair counts.
template<class Verify>
static void encode_and_verify(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                              uint8_t* wzp_data, uint8_t* wzp_work, unsigned* device_counts,
                              Verify verify, gpu::Stream stream, gpu::Timer* timers) {
    const gpu::Stream auxiliary = storage.stream;
    gpu::Timer& wzp = timers[2];
    gpu::Timer& idwt = timers[3];
    gpu::check(hipEventRecord(timers[4].beg, stream));
    gpu::check(hipStreamWaitEvent(auxiliary, timers[4].beg, 0));
    // Keep both encoder queue markers even without reporting. DTK uses them
    // to submit short overlapping encodes promptly.
    wzp.start(auxiliary);
    lossless::wzp_encode(mag, signs, n, wzp_data, wzp_work, device_counts + 3, auxiliary);
    wzp.record_stop(auxiliary);
    gpu::check(hipEventRecord(timers[4].end, auxiliary));

    if (Waltz_report_enabled) idwt.start(stream);
    verify(stream);
    if (Waltz_report_enabled) idwt.record_stop(stream);
    gpu::check(hipStreamWaitEvent(stream, timers[4].end, 0));
}

} // namespace WALTZ
