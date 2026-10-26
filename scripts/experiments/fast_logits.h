#pragma once
#include "llama.h"
#include <immintrin.h>
#include <cstring>

inline void marathon_logits_fill(llama_token_data * output, const float * logits, int count) {
    const auto mask_a = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, 0, -1));
    const auto mask_b = _mm_castsi128_ps(_mm_setr_epi32(-1, 0, -1, -1));
    const auto mask_c = _mm_castsi128_ps(_mm_setr_epi32(0, -1, -1, 0));
    int i = 0;
    for (; i + 4 <= count; i += 4) {
        const auto ids = _mm_castsi128_ps(_mm_setr_epi32(i, i + 1, i + 2, i + 3));
        const auto scores = _mm_loadu_ps(logits + i);
        const auto lo = _mm_unpacklo_ps(ids, scores);
        const auto hi = _mm_unpackhi_ps(ids, scores);
        const auto a = _mm_and_ps(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(2, 0, 1, 0)), mask_a);
        const auto b = _mm_and_ps(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(1, 0, 3, 3)), mask_b);
        const auto c = _mm_and_ps(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(0, 3, 2, 0)), mask_c);
        auto * bytes = reinterpret_cast<char *>(output + i);
        std::memcpy(bytes, &a, 16);
        std::memcpy(bytes + 16, &b, 16);
        std::memcpy(bytes + 32, &c, 16);
    }
    for (; i < count; ++i) output[i] = {i, logits[i], 0.0f};
}
