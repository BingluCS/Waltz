#include "waltz_cpu.h"
#include <string.h>

int main(void) {
    const waltz_type type = WALTZ_F32;
    const waltz_cpu_type legacy = WALTZ_CPU_F64;
    const waltz_cpu_config cfg = {2, 2, 1, type, 0.0, WALTZ_CPU_AUTO};
    const float values[] = {3.25f, 3.25f, 3.25f, 3.25f};
    float decoded[4];
    unsigned char archive[32];
    size_t used = 0;
    if (type != WALTZ_CPU_F32 || legacy != WALTZ_F64 ||
        waltz_cpu_max_compressed_bytes(&cfg) != sizeof(archive)) return 1;
    waltz_cpu_workspace* ws = waltz_cpu_create();
    if (!ws) return 1;
    int failed = waltz_cpu_compress(ws, &cfg, values, archive, sizeof(archive), &used) ||
                 used != sizeof(archive) ||
                 waltz_cpu_decompress(ws, &cfg, archive, used, decoded, sizeof(decoded)) ||
                 memcmp(values, decoded, sizeof(values));
    waltz_cpu_destroy(ws);
    return failed;
}
