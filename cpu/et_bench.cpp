// Times a .pte on the phone directly, without Java, to profile hot spots and compare modified runtimes.
// Usage: et_bench model.pte threads runs [frames=768] [input.f32 output.f32]
// If an input file is given (float32 of [1, 4, 1024, frames]) it is used, and the output of the first run goes to the output file
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

using namespace executorch::extension;

int main(int argc, char ** argv) {
    if (argc < 4) { std::puts("usage: et_bench model.pte threads runs [frames]"); return 1; }
    const int threads = std::atoi(argv[2]), runs = std::atoi(argv[3]), frames = argc > 4 ? std::atoi(argv[4]) : 768;
    threadpool::get_threadpool()->_unsafe_reset_threadpool(threads);
    Module m(argv[1], Module::LoadMode::Mmap);
    if (m.load_method("forward") != executorch::runtime::Error::Ok) { std::puts("load failed"); return 1; }
    std::vector<float> x(4 * 1024 * (size_t) frames);
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0, 1);
    for (auto & v : x) v = nd(rng);
    if (argc > 5) { std::ifstream f(argv[5], std::ios::binary); f.read((char *) x.data(), (std::streamsize) (x.size() * 4)); if (!f) { std::puts("bad input file"); return 1; } }
    auto t = from_blob(x.data(), {1, 4, 1024, frames});
    std::vector<double> ms;
    double sum = 0;
    for (int i = 0; i < runs; i++) {
        auto a = std::chrono::steady_clock::now();
        auto r = m.forward(t);
        auto b = std::chrono::steady_clock::now();
        if (!r.ok()) { std::printf("run %d failed with error %d\n", i, (int) r.error()); return 1; }
        if (i == 0) { const auto & o = r->at(0).toTensor(); const float * p = o.const_data_ptr<float>(); for (ssize_t j = 0; j < o.numel(); j++) sum += std::abs(p[j]); sum /= (double) o.numel();
            if (argc > 6) { std::ofstream f(argv[6], std::ios::binary); f.write((const char *) p, (std::streamsize) (o.numel() * 4)); } }
        ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::vector<double> s(ms.begin() + (runs > 1), ms.end());
    std::sort(s.begin(), s.end());
    std::printf("threads %d, first run %.0f ms, median after that %.0f ms, fastest %.0f ms, mean absolute output %.6f\n", threads, ms[0], s[s.size() / 2], s[0], sum);
    return 0;
}
