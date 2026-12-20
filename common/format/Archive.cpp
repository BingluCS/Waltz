#include "Archive.hpp"

namespace WALTZ {
template void validate_archive<float>(const void*, size_t, uint32_t, uint32_t, uint32_t);
template void validate_archive<double>(const void*, size_t, uint32_t, uint32_t, uint32_t);
} // namespace WALTZ
