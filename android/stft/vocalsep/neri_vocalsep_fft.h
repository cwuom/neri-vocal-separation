#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace neri::vocalsep {

/**
 * Real FFT of length 2^k or 35 * 2^k, implemented with a complex FFT of half the length
 * 35 / 32 differs from 48 / 44.1 by only 0.5%: a 35 * 2^k transform on 48 kHz audio lines its bins up with 2^k points at 44.1 kHz
 * The instance owns its workspace and must not be used by several threads at once
 */
class RealFft {
public:
    /** size must be 2^k and at least 16, or 35 * 2^k and at least 280, else valid() is false */
    explicit RealFft(int size);

    bool valid() const { return valid_; }
    int size() const { return size_; }

    /** in[size] -> re/im[size / 2 + 1], not normalized */
    void forward(const float* in, float* re, float* im);

    /** re/im[size / 2 + 1] -> out[size], result includes 1 / size */
    void inverse(const float* re, const float* im, float* out);

private:
    void transform();

    template <int Radix>
    void oddStage(int len, const float* cosTable, const float* sinTable);

    int size_ = 0;
    int half_ = 0;
    bool valid_ = false;
    /** 5- and 7-point butterflies first reduce the length to a power of two; both are 1 if it already is one */
    std::array<int, 2> oddRadix_{1, 1};
    int binaryLen_ = 0;
    std::vector<float> oddCos_;
    std::vector<float> oddSin_;
    std::vector<float> stageCos_;
    std::vector<float> stageSin_;
    std::vector<float> postCos_;
    std::vector<float> postSin_;
    std::vector<uint32_t> reversed_;
    std::vector<float> workRe_;
    std::vector<float> workIm_;
};

} // namespace neri::vocalsep
