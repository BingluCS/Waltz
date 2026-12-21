#pragma once

#include "waltz.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

template<class T, class Range>
void check_value_range(Range range) {
    std::vector<T> storage(32770, T(1));
    T* x = storage.data() + 1; // No vector alignment required.
    for (size_t n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 64, 65, 32769}) {
        x[0] = T(-3);
        x[n - 1] = T(9);
        if (range(x, n) != (n == 1 ? 0.0 : 12.0))
            throw std::runtime_error("Incorrect value range");
        x[n - 1] = T(1);
    }
    x[0] = T(-0.0);
    x[1] = T(0);
    const double zero = range(x, 2);
    if (zero != 0 || std::signbit(zero)) throw std::runtime_error("Expected positive zero");
    for (T tiny : {std::numeric_limits<T>::denorm_min(), std::numeric_limits<T>::min()}) {
        const T pair[] = {T(0), tiny};
        if (range(pair, 2) != double(tiny)) throw std::runtime_error("Lost small value in range");
    }
    for (size_t i : {0, 7, 16, 63, 64}) {
        x[i] = T(-7);
        if (range(x, 65) != 8.0) throw std::runtime_error("Missed interior minimum");
        x[i] = T(9);
        if (range(x, 65) != 9.0) throw std::runtime_error("Missed interior maximum");
        x[i] = std::numeric_limits<T>::quiet_NaN();
        bool rejected = false;
        try { range(x, 65); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Accepted NaN in value_range");
        x[i] = T(1);
    }
}

template<class T, class Compress>
void check_relative_bounds(Compress compress) {
    WALTZ::Config c(2, 1);
    c.type = WALTZ::sample_type<T>();
    c.errorBoundMode = WALTZ_REL;
    const T invalid[] = {T(0), std::numeric_limits<T>::infinity()};
    c.relErrorBound = 1.0;
    bool rejected = false;
    try {
        compress(c, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("Accepted infinite input");

    for (double rel : {std::numeric_limits<double>::max(), std::numeric_limits<double>::denorm_min()}) {
        try {
            c.relErrorBound = rel;
            const T data[] = {T(0), rel > 1 ? T(2) : T(0.25)};
            compress(c, data);
            throw std::runtime_error("Accepted overflow or underflow in REL conversion");
        } catch (const std::range_error&) {}
    }
}
