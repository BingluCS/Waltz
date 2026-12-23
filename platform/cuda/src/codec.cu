#include "codec.cuh"

namespace WALTZ {

// CUDA keeps WZP on the caller stream and runs the inverse transform on
// the repair stream as soon as the forward transform has finished.
template<class Verify>
static void encode_and_verify(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                              uint8_t* archive, uint8_t* work, unsigned* counters,
                              Verify verify, gpu::Stream stream, gpu::Timer* timers) {
    const gpu::Stream auxiliary = storage.stream;
    gpu::Timer& wzp = timers[2];
    gpu::Timer& idwt = timers[3];
    wzp.start(stream);
    lossless::wzp_encode(mag, signs, n, archive, work, counters + 3, stream);
    wzp.record_stop(stream);

    gpu::check(cudaStreamWaitEvent(auxiliary, timers[1].end, 0));
    idwt.start(auxiliary);
    verify(auxiliary);
    idwt.record_stop(auxiliary);
    gpu::check(cudaStreamWaitEvent(stream, idwt.end, 0));
}

} // namespace WALTZ
