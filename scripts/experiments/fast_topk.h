#pragma once
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <immintrin.h>

// Skip four candidates together when none can replace the smallest kept logit.
inline void marathon_topk(llama_token_data_array * values, int count) {
    const size_t k = std::min(values->size, static_cast<size_t>(count));
    if (values->sorted) {
        values->size = k;
        return;
    }
    auto * data = values->data;
    const auto greater = [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    };
    if (k == 0) {
        values->sorted = true;
        return;
    }
    for (size_t i = 0; i < k; ++i) {
        if (std::isnan(data[i].logit)) {
            std::partial_sort(data, data + k, data + values->size, greater);
            values->size = k;
            values->sorted = true;
            return;
        }
    }
    std::make_heap(data, data + k, greater);
    auto consider = [&](size_t i) {
        if (data[i].logit > data[0].logit) {
            const auto replacement = data[i];
            data[i] = data[0];
            std::pop_heap(data, data + k, greater);
            data[k - 1] = replacement;
            std::push_heap(data, data + k, greater);
        }
    };
    size_t i = k;
    size_t hot_blocks = 0;
    size_t hot_window = k + 1024;
    for (; i + 4 <= values->size; i += 4) {
        // memcpy gives defined unaligned access across the array-of-structs layout.
        __m128 a, b;
        __builtin_memcpy(&a, reinterpret_cast<const char *>(data + i) + sizeof(float), sizeof(a));
        __builtin_memcpy(&b, reinterpret_cast<const char *>(data + i + 2) + sizeof(float), sizeof(b));
        const auto logits = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 0, 3, 0));
        if (_mm_movemask_ps(_mm_cmpgt_ps(logits, _mm_set1_ps(data[0].logit)))) {
            if (i >= k + 1024) {
                if (i - hot_window >= 256) {
                    hot_blocks = 0;
                    hot_window = i;
                }
                // Ordered rising scores defeat block filtering; use the original algorithm.
                if (++hot_blocks >= 32) {
                    std::partial_sort(data, data + k, data + values->size, greater);
                    values->size = k;
                    values->sorted = true;
                    return;
                }
            }
            for (size_t j = i; j < i + 4; ++j) {
                consider(j);
            }
        }
    }
    for (; i < values->size; ++i) {
        consider(i);
    }
    std::sort_heap(data, data + k, greater);
    values->size = k;
    values->sorted = true;
}
