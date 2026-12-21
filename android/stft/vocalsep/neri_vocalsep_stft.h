#pragma once

#include "vocalsep/neri_vocalsep_fft.h"

#include <cstddef>
#include <vector>

namespace neri::vocalsep {

/** Spectrum layout the vocal separation model expects; changes must be kept in step with training */
struct StftLayout {
    int fftSize = 4096;
    int hop = 1024;
    int bins = 2048;
    int frames = 256;
};

/** Target loudness after normalization and the floor below which gain stops rising, same as in training */
constexpr float kTargetRms = 0.1f;
constexpr float kRmsFloor = 1e-3f;
constexpr int kChannels = 2;
constexpr int kPlanes = 4;

/**
 * Pre/post-processing of one inference window: converts stereo PCM to and from the model's input/output spectra
 * The spectrum is stored contiguously as [L real, R real, L imag, R imag][bin][frame]
 * The instance owns its workspace and must not be used by several threads at once
 */
class WindowCodec {
public:
    explicit WindowCodec(const StftLayout& layout);

    bool valid() const { return valid_; }

    /** sample frames in one window */
    int windowFrames() const { return windowFrames_; }

    /** number of floats in the spectrum */
    size_t spectrumSize() const { return spectrumSize_; }

    /** loudness normalization gain shared by both channels over the whole window */
    float loudnessGain(const float* stereo) const;

    /** multiply stereo[windowFrames * 2] by gain, STFT, write into spectrum */
    void analyze(const float* stereo, float gain, float* spectrum);

    /** iSTFT of spectrum, multiply by scale, write into stereo[windowFrames * 2] */
    void synthesize(const float* spectrum, float scale, float* stereo);

private:
    void loadPadded(const float* stereo, int channel, float gain);

    StftLayout layout_;
    bool valid_ = false;
    int windowFrames_ = 0;
    size_t spectrumSize_ = 0;
    int rowStride_ = 0;
    RealFft fft_;
    std::vector<float> window_;
    std::vector<float> inverseEnvelope_;
    std::vector<float> padded_;
    std::vector<float> frame_;
    std::vector<float> blockRe_;
    std::vector<float> blockIm_;
};

} // namespace neri::vocalsep
