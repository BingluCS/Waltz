#include "backend.hpp"
#include <cstdlib>
#include <cstring>
#if WALTZ_X86
#include <cpuid.h>
#endif
namespace waltz_cpu_detail {
#if WALTZ_X86
// Do not execute XGETBV before checking that the OS manages XSAVE state.
// The optional ceiling only disables instructions, never forces unsupported ones.
static Isa detect() {
    unsigned a, b, c, d;
    const char* limit = std::getenv("WALTZ_LIMIT_ISA");
    if (limit && !std::strcmp(limit, "scalar")) return Isa::Scalar;
    if (__get_cpuid_max(0, nullptr) < 7) return Isa::Scalar;
    __cpuid_count(1, 0, a, b, c, d);
    constexpr unsigned basic =
        bit_XSAVE | bit_OSXSAVE | bit_AVX | bit_FMA | bit_POPCNT | bit_SSE4_2 | bit_SSSE3;
    if ((c & basic) != basic) return Isa::Scalar;
    unsigned state, upper;
    __asm__ volatile("xgetbv" : "=a"(state), "=d"(upper) : "c"(0));
    if ((state & 6) != 6) return Isa::Scalar;
    if (__get_cpuid_max(0x80000000, nullptr) < 0x80000001) return Isa::Scalar;
    __cpuid_count(0x80000001, 0, a, b, c, d);
    if (!(c & bit_LZCNT)) return Isa::Scalar;
    __cpuid_count(7, 0, a, b, c, d);
    constexpr unsigned minimum = bit_AVX2 | bit_BMI | bit_BMI2;
    if ((b & minimum) != minimum) return Isa::Scalar;
    if (limit && !std::strcmp(limit, "avx2")) return Isa::Avx2;
#if WALTZ_HAS_WIDE
    constexpr unsigned all = bit_AVX512F | bit_AVX512DQ | bit_AVX512BW | bit_AVX512VL;
    return (state & 0xe6) == 0xe6 && (b & all) == all ? Isa::Avx512 : Isa::Avx2;
#else
    return Isa::Avx2;
#endif
}

#endif
Isa best_isa() noexcept {
#if WALTZ_X86
    static const Isa selected = detect();
    return selected;
#else
    return Isa::Scalar;
#endif
}
}
