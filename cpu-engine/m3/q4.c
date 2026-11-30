#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Each Q4_0 block stores one FP16 scale followed by 16 packed byte pairs.
#ifndef USE_AVX2
static inline float dot_block(const uint8_t *block, const float *x) {
    uint16_t scale;
    memcpy(&scale, block, sizeof(scale));
    float sum = 0;
    for (int j = 0; j < 16; ++j) {
        int pair = block[2+j];
        sum += (float)((pair & 15)-8) * x[j];
        sum += (float)((pair >> 4)-8) * x[j+16];
    }
    return _cvtsh_ss(scale) * sum;
}

#else
// Decode eight signed nibbles at a time, then multiply by eight FP32 activations.
static inline __m256 values(__m128i nibbles) {
    __m128i centered = _mm_sub_epi8(nibbles, _mm_set1_epi8(8));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(centered));
}

static inline float dot_row(const uint8_t *w, const float *x, int blocks) {
    __m256 total = _mm256_setzero_ps();
    __m128i mask = _mm_set1_epi8(15);
    for (int b = 0; b < blocks; ++b, w += 18, x += 32) {
        uint16_t scale;
        memcpy(&scale, w, sizeof(scale));
        __m128i pairs = _mm_loadu_si128((const __m128i *)(w + 2));
        __m128i low = _mm_and_si128(pairs, mask);
        __m128i high = _mm_and_si128(_mm_srli_epi16(pairs, 4), mask);
        __m256 sum = _mm256_mul_ps(values(low), _mm256_loadu_ps(x));
        sum = _mm256_fmadd_ps(values(_mm_srli_si128(low, 8)), _mm256_loadu_ps(x+8), sum);
        sum = _mm256_fmadd_ps(values(high), _mm256_loadu_ps(x+16), sum);
        sum = _mm256_fmadd_ps(values(_mm_srli_si128(high, 8)), _mm256_loadu_ps(x+24), sum);
        total = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(scale)), sum, total);
    }
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    halves = _mm_hadd_ps(halves, halves);
    return _mm_cvtss_f32(_mm_hadd_ps(halves, halves));
}
#endif

void q4_linear(const uint8_t *weight, const float *input, float *output,
               int tokens, int rows, int cols) {
    int blocks = cols / 32;
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; ++row) {
        const uint8_t *w = weight + (size_t)row * blocks * 18;
        for (int t = 0; t < tokens; ++t) {
#ifdef USE_AVX2
            output[t*rows+row] = dot_row(w, input+t*cols, blocks);
#else
            float sum = 0;
            for (int b = 0; b < blocks; ++b)
                sum += dot_block(w + b*18, input + t*cols + b*32);
            output[t*rows+row] = sum;
#endif
        }
    }
}
