#include "waltz.h"
#include <string.h>

int main(void) {
    WaltzConfig cfg = {.dimx = 2, .dimy = 2, .dimz = 1, .ndims = 2, .num = 4,
                       .type = FP32, .errorBoundMode = WALTZ_REL, .relErrorBound = 1e-3};
    const float values[] = {3.25f, 3.25f, 3.25f, 3.25f};
    float decoded[4];
    unsigned char archive[32];
    if (FP32 != sizeof(float) || FP64 != sizeof(double) ||
        Waltz_cpu_value_range(values, 4, FP32) != 0) return 1;
    const size_t used = Waltz_cpu_compress(&cfg, values, archive, sizeof(archive));
    if (used != sizeof(archive)) return 2;
    if (Waltz_cpu_decompress(&cfg, archive, used, decoded, sizeof(decoded) - 1) ||
        !*Waltz_cpu_last_error()) return 3;
    if (Waltz_cpu_decompress(&cfg, archive, used, decoded, sizeof(decoded)) != sizeof(decoded) ||
        *Waltz_cpu_last_error() || memcmp(values, decoded, sizeof(values))) return 4;
    cfg.errorBoundMode = WALTZ_ABS;
    if (Waltz_cpu_compressed_buffer_capacity(&cfg) != sizeof(archive)) return 5;
    // Fail inside the codec, then verify that the next success clears the error.
    if (Waltz_cpu_compress(&cfg, values, archive, sizeof(archive) - 1) || !*Waltz_cpu_last_error()) return 6;
    if (Waltz_cpu_decompress(&cfg, archive, used - 1, decoded, sizeof(decoded)) || !*Waltz_cpu_last_error()) return 7;
    if (Waltz_cpu_value_range(values, 0, FP32) != -1.0 || !*Waltz_cpu_last_error()) return 8;
    if (Waltz_cpu_value_range(values, 4, FP32) != 0 || *Waltz_cpu_last_error()) return 9;
    return 0;
}
