// ggml inference for the Ultra tier, shared by the test program (runner.cpp) and the app library (nvs_npu.cpp)
//
// The network matches PooledDeploy in nvs/pooled.py one to one. Band features after normalization and final mask overlap-add run on the CPU;
// all matrix multiplies and attention in between are one graph, handed to the backend (NPU or CPU).
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Tensor = ggml_tensor *;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Net {
    int64_t frames, bands, bins, dim, first, head_dim, local, merged;
    ggml_context * wctx = nullptr;                  // weights on the device
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, Tensor> w;
    std::map<std::string, std::vector<float>> host; // coefficients for pre/post-processing
    std::string error;
    int64_t slab_bytes = 16 << 20;                  // largest size a middle layer is expanded to at once
    bool exact_gelu = false;                        // training used the erf version; the tanh approximation is much faster on the NPU
    std::vector<int32_t> ranges;
    ggml_context * g = nullptr;                     // the current graph
    ggml_cgraph * graph = nullptr;
    int64_t early_bands = 13;

    Tensor at(const std::string & n) const {
        auto i = w.find(n);
        if (i == w.end()) throw std::runtime_error("missing weight " + n);
        return i->second;
    }

    // read only the header, move weights from file to device one at a time, keep no second copy in memory
    bool load(const std::string & path, ggml_type type, ggml_backend_t dev) {
        ggml_context * disk = nullptr;
        gguf_init_params p{true, &disk};
        gguf_context * f = gguf_init_from_file(path.c_str(), p);
        if (!f) return fail("cannot read model file");
        FILE * file = fopen(path.c_str(), "rb");
        auto num = [&](const char * k) { const int64_t i = gguf_find_key(f, k); return i < 0 ? 0 : (int64_t) gguf_get_val_i32(f, i); };
        frames = num("nvs.frames"); bands = num("nvs.bands"); bins = num("nvs.bins"); dim = num("nvs.dim");
        first = num("nvs.first"); head_dim = num("nvs.head_dim"); local = num("nvs.local");
        bool ok = file && frames > 0 && bands > 0 && bins > 1 && dim > 0 && head_dim > 0 && local > 0;
        if (ok) ok = load_tensors(f, disk, file, type, dev);
        else fail("model file lacks required parameters");
        if (file) fclose(file);
        gguf_free(f);
        ggml_free(disk);
        merged = first + (bands - first) / 2;
        return ok;
    }

    bool load_tensors(gguf_context * f, ggml_context * disk, FILE * file, ggml_type type, ggml_backend_t dev) {
        const int64_t n = gguf_get_n_tensors(f);
        const size_t start = gguf_get_data_offset(f);
        auto read = [&](int64_t i, void * to, size_t bytes) {
            return fseeko(file, (off_t) (start + gguf_get_tensor_offset(f, i)), SEEK_SET) == 0 && fread(to, 1, bytes, file) == bytes;
        };
        wctx = ggml_init({(size_t) (n + 1) * ggml_tensor_overhead(), nullptr, true});
        std::vector<std::pair<int64_t, Tensor>> jobs;
        for (int64_t i = 0; i < n; i++) {
            const std::string name = gguf_get_tensor_name(f, i);
            Tensor t = ggml_get_tensor(disk, name.c_str());
            if (name == "ranges") { ranges.resize(ggml_nelements(t)); if (!read(i, ranges.data(), ggml_nbytes(t))) return fail("model file is incomplete"); continue; }
            if (name == "inv" || (name.size() > 2 && name.compare(name.size() - 2, 2, ".g") == 0)) {     // pre/post-processing runs on the CPU
                auto & v = host[name];
                v.resize(ggml_nelements(t));
                if (!read(i, v.data(), ggml_nbytes(t))) return fail("model file is incomplete");
                continue;
            }
            const bool weight = name.size() > 2 && name.compare(name.size() - 2, 2, ".w") == 0;
            const bool fits = t->ne[0] % ggml_blck_size(type) == 0;
            // matrices already 8-bit in the file (mixed precision, npu/mix_gguf.py) stay as they are; the rest are converted to the requested type
            const ggml_type want = ggml_is_quantized(t->type) ? t->type : fits ? type : GGML_TYPE_F16;
            Tensor d = ggml_new_tensor(wctx, weight ? want : t->type, ggml_n_dims(t), t->ne);
            ggml_set_name(d, name.c_str());
            w[name] = d;
            jobs.push_back({i, d});
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, dev);
        if (!wbuf) return fail("weights do not fit on the device");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<uint8_t> raw, tmp;
        std::vector<float> full;
        for (auto & [i, d] : jobs) {
            Tensor s = ggml_get_tensor(disk, d->name);
            raw.resize(ggml_nbytes(s));
            if (!read(i, raw.data(), raw.size())) return fail("model file is incomplete");
            if (s->type == d->type) { ggml_backend_tensor_set(d, raw.data(), 0, raw.size()); continue; }
            full.resize(ggml_nelements(s));
            if (s->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), full.data(), full.size());
            else memcpy(full.data(), raw.data(), raw.size());
            if (d->type == GGML_TYPE_F32) { ggml_backend_tensor_set(d, full.data(), 0, full.size() * 4); continue; }
            tmp.resize(ggml_nbytes(d));
            ggml_quantize_chunk(d->type, full.data(), tmp.data(), 0, ggml_nrows(d), d->ne[0], nullptr);
            ggml_backend_tensor_set(d, tmp.data(), 0, tmp.size());
        }
        return true;
    }

    bool fail(const char * why) { error = why; return false; }

    // ---- network ----
    Tensor lin(const std::string & n, Tensor x) const {
        Tensor y = ggml_mul_mat(g, at(n + ".w"), x);
        auto b = w.find(n + ".b");
        return b == w.end() ? y : ggml_add(g, y, b->second);
    }
    Tensor norm(const std::string & n, Tensor x) const { return ggml_mul(g, ggml_rms_norm(g, x, 1e-12f), at(n)); }

    ~Net() {
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
    }

    static Tensor part(ggml_context * g, Tensor x, int axis, int64_t from, int64_t n) {
        int64_t ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
        ne[axis] = n;
        return ggml_view_4d(g, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], (size_t) from * x->nb[axis]);
    }

    // Rotary position embedding. Weights are already reordered into two halves, matching the backend's NEOX form. x [dh, h, t, n]
    Tensor rot(const std::string & n, Tensor x) const {
        const bool by_band = x->ne[2] == merged;       // merged band positions carry halves; the file stores twice the value
        return ggml_rope_ext(g, x, at("pos." + std::to_string(x->ne[2])), at(n + ".rope"), (int) head_dim, GGML_ROPE_TYPE_NEOX, 0,
            10000.0f, by_band ? 0.5f : 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    // [dh, h, t, n] -> [dh, keys per block, h, blocks * n]; each block's keys cover local frames before and after the query block
    Tensor wide(Tensor x, int64_t h, int64_t t, int64_t n) const {
        const int64_t b = 2 * local, blocks = t / b, row = head_dim * h;
        Tensor p = ggml_pad_ext(g, ggml_cont_3d(g, x, row, t, n), 0, 0, (int) local, (int) local, 0, 0, 0, 0);
        Tensor l = ggml_cont_4d(g, part(g, p, 1, 0, t), row, b, blocks, n);
        Tensor r = ggml_cont_4d(g, part(g, p, 1, b, t), row, b, blocks, n);
        Tensor y = ggml_concat(g, l, r, 1);
        return ggml_cont(g, ggml_permute(g, ggml_reshape_4d(g, y, head_dim, h, 2 * b, blocks * n), 0, 2, 1, 3));
    }

    // x [D, t, n]
    Tensor attn(const std::string & s, Tensor x, Tensor mask) const {
        const int64_t t = x->ne[1], n = x->ne[2], h = at(s + ".gate.w")->ne[1];
        x = norm(s + ".n1", x);
        auto heads = [&](const char * k) { return ggml_reshape_4d(g, lin(s + k, x), head_dim, h, t, n); };
        Tensor q = rot(s, heads(".q")), k = rot(s, heads(".k")), v = heads(".v"), y;
        auto half = [&](Tensor z) { return ggml_cast(g, z, GGML_TYPE_F16); };
        if (!mask) {
            auto seq = [&](Tensor z) { return ggml_cont(g, ggml_permute(g, z, 0, 2, 1, 3)); };
            y = ggml_flash_attn_ext(g, seq(q), half(seq(k)), half(seq(v)), nullptr, 1.0f, 0.0f, 0.0f);
        } else {
            const int64_t b = 2 * local, blocks = t / b;
            q = ggml_cont(g, ggml_permute(g, ggml_reshape_4d(g, q, head_dim, h, b, blocks * n), 0, 2, 1, 3));
            y = ggml_flash_attn_ext(g, q, half(wide(k, h, t, n)), half(wide(v, h, t, n)), mask, 1.0f, 0.0f, 0.0f);
        }
        y = ggml_reshape_4d(g, y, head_dim, h, t, n);
        Tensor gate = ggml_reshape_4d(g, ggml_sigmoid(g, lin(s + ".gate", x)), 1, h, t, n);
        return lin(s + ".out", ggml_reshape_3d(g, ggml_mul(g, y, gate), head_dim * h, t, n));
    }

    // Slices along dim 2 are independent, so process them in a few pieces and write each back into x. Same result, no second full copy for middle layers or output.
    // This overwrites x, so the tensor passed in must not be in use elsewhere
    Tensor block(const std::string & s, Tensor x, Tensor mask = nullptr) const {
        const int64_t n = x->ne[2], slabs = std::min<int64_t>(n, (4 * (int64_t) ggml_nbytes(x) + slab_bytes - 1) / slab_bytes);
        if (slabs <= 1) return whole_block(s, x, mask);
        Tensor done = nullptr;
        // written-back results have no direct consumer, so the allocator would keep them alive; making them the next step's dependency frees x and keeps order
        auto after = [&](Tensor view) { view->src[1] = done; return view; };
        for (int64_t i = 0, from = 0; i < slabs; i++) {
            const int64_t to = n * (i + 1) / slabs, per = mask ? mask->ne[3] / n : 0;
            Tensor here = after(part(g, x, 2, from, to - from));
            done = ggml_cpy(g, whole_block(s, here, mask ? part(g, mask, 3, from * per, (to - from) * per) : nullptr), here);
            from = to;
        }
        return after(part(g, x, 2, 0, n));
    }

    Tensor whole_block(const std::string & s, Tensor x, Tensor mask) const {
        x = ggml_add(g, x, attn(s, x, mask));
        Tensor f = lin(s + ".ffa", norm(s + ".n2", x));
        f = lin(s + ".ffb", exact_gelu ? ggml_gelu_erf(g, f) : ggml_gelu(g, f));
        return norm(s + ".n3", ggml_add(g, x, f));
    }

    // average adjacent pairs along dim 1: [D, t, n] -> [D, t / 2, n]
    Tensor halve(Tensor x) const {
        const int64_t d = x->ne[0], t = x->ne[1], n = x->ne[2];
        Tensor y = ggml_reshape_4d(g, x, d, 2, t / 2, n);
        Tensor a = ggml_cont(g, part(g, y, 1, 0, 1)), b = ggml_cont(g, part(g, y, 1, 1, 1));
        return ggml_reshape_3d(g, ggml_scale(g, ggml_add(g, a, b), 0.5f), d, t / 2, n);
    }
    // repeat each element twice along the last dim: [D, k, t] -> [D, k, 2t]
    Tensor twice(Tensor x) const {
        const int64_t d = x->ne[0], k = x->ne[1], t = x->ne[2];
        Tensor y = ggml_reshape_3d(g, x, d * k, 1, t);
        return ggml_reshape_3d(g, ggml_concat(g, y, y, 1), d, k, 2 * t);
    }
    Tensor swap12(Tensor x) const { return ggml_cont(g, ggml_permute(g, x, 0, 2, 1, 3)); }
    Tensor join(std::vector<Tensor> xs, int axis) const {
        while (xs.size() > 1) {
            std::vector<Tensor> up;
            for (size_t i = 0; i < xs.size(); i += 2) up.push_back(i + 1 < xs.size() ? ggml_concat(g, xs[i], xs[i + 1], axis) : xs[i]);
            xs = up;
        }
        return xs[0];
    }

    struct Ends { std::vector<Tensor> in, out; Tensor mask; };

    ggml_cgraph * build(ggml_context * ctx, Ends & e) {
        g = ctx;
        graph = ggml_new_graph_custom(g, 16384, false);
        const int64_t b = 2 * local, blocks = frames / b;
        // input: per band [4 * bins, T], already normalized
        for (int64_t i = 0; i < bands; i++) {
            e.in.push_back(ggml_new_tensor_2d(g, GGML_TYPE_F32, at("in." + std::to_string(i) + ".w")->ne[0], frames));
            ggml_set_input(e.in.back());
        }
        e.mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, 2 * b, b, 1, blocks * early_bands);
        ggml_set_input(e.mask);
        auto token = [&](int64_t i) { return ggml_reshape_3d(g, lin("in." + std::to_string(i), e.in[i]), dim, frames, 1); };
        // split adjacent frames into mean and difference. The second frame's difference only flips sign, also after a linear map, so store one copy
        const int64_t t2 = frames / 2;
        auto split = [&](Tensor x) {                                     // [D, k, T/2] -> mean, mapped difference, both [D, k, T/4]
            const int64_t k = x->ne[1];
            Tensor two = ggml_reshape_3d(g, x, dim * k, 2, t2 / 2);
            Tensor a = ggml_cont(g, part(g, two, 1, 0, 1)), b = ggml_cont(g, part(g, two, 1, 1, 1));
            auto grid = [&](Tensor y) { return ggml_reshape_3d(g, ggml_scale(g, y, 0.5f), dim, k, t2 / 2); };
            return std::make_pair(grid(ggml_add(g, a, b)), lin("detail", grid(ggml_sub(g, a, b))));
        };
        std::vector<Tensor> coarse, rests, fine;
        for (int64_t start = 0; start < merged; start += early_bands) {
            std::vector<Tensor> toks;
            const int64_t n = std::min(early_bands, merged - start);
            for (int64_t k = start; k < start + n; k++) {
                if (k < first) { toks.push_back(token(k)); continue; }
                const int64_t i = first + 2 * (k - first);
                Tensor u = token(i), v = token(i + 1);
                fine.push_back(halve(ggml_scale(g, ggml_sub(g, u, v), 0.5f)));
                ggml_build_forward_expand(graph, fine.back());      // compute now, else the full-rate input stays in memory
                toks.push_back(ggml_scale(g, ggml_add(g, u, v), 0.5f));
            }
            Tensor m = join(toks, 2);
            Tensor mask = n == early_bands ? e.mask : part(g, e.mask, 3, 0, blocks * n);
            for (int j = 0; j < 2; j++) {
                m = block("early." + std::to_string(j), m, mask);
                m = ggml_add(g, m, lin("early_map." + std::to_string(j), m));
            }
            auto [avg, diff] = split(swap12(halve(m)));                  // drop each group to quarter rate right away; the full half-rate features never need to exist
            for (Tensor y : {avg, diff}) ggml_build_forward_expand(graph, y);
            coarse.push_back(avg); rests.push_back(diff);
        }
        Tensor m4 = join(coarse, 1), rest = join(rests, 1);              // [D, 52, T/4]
        ggml_build_forward_expand(graph, m4);
        ggml_build_forward_expand(graph, rest);
        Tensor fb = swap12(lin("detail", swap12(join(fine, 2))));        // [D, T/2, 8]
        ggml_build_forward_expand(graph, fb);
        auto pair = [&](const std::string & s, int j, Tensor x) {
            x = block(s + "_t." + std::to_string(j), swap12(x));
            return block(s + "_b." + std::to_string(j), swap12(x));
        };
        for (int j = 0; j < 2; j++) m4 = ggml_add(g, pair("mid", j, m4), lin("coarse." + std::to_string(j), m4));
        auto line = [&](Tensor x) { return ggml_reshape_3d(g, x, dim * merged, 1, t2 / 2); };
        Tensor h = ggml_reshape_3d(g, ggml_concat(g, line(ggml_add(g, m4, rest)), line(ggml_sub(g, m4, rest)), 1), dim, merged, t2);
        for (int j = 0; j < 2; j++) h = pair("late", j, h);
        Tensor hb = swap12(h);                                           // [D, T/2, bands]
        for (int64_t i = 0; i < bands; i++) {
            Tensor y;
            if (i < first) y = part(g, hb, 2, i, 1);
            else {
                const int64_t j = (i - first) / 2;
                Tensor u = part(g, hb, 2, first + j, 1), v = part(g, fb, 2, j, 1);
                y = (i - first) % 2 == 0 ? ggml_add(g, u, v) : ggml_sub(g, u, v);
            }
            const std::string s = "mask." + std::to_string(i) + ".";
            y = ggml_tanh(g, lin(s + "0", ggml_reshape_2d(g, y, dim, t2)));
            y = lin(s + "3", ggml_tanh(g, lin(s + "2", lin(s + "1", y))));
            const int64_t n = y->ne[0] / 2;
            y = ggml_mul(g, ggml_cont(g, part(g, y, 0, 0, n)), ggml_sigmoid(g, ggml_cont(g, part(g, y, 0, n, n))));
            ggml_set_output(y);
            e.out.push_back(y);
            ggml_build_forward_expand(graph, y);
        }
        return graph;
    }
};

// a loaded model: spectrum in, spectrum out. x and y are [4, bins - 1, T]: L real, R real, L imag, R imag
struct Session {
    ggml_backend_t be = nullptr;
    Net net;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    Net::Ends ends;
    std::vector<ggml_fp16_t> mask;
    std::vector<float> row, sum;
    double prepare_ms = 0, network_ms = 0, finish_ms = 0;

    ~Session() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
        if (net.wbuf) { ggml_backend_buffer_free(net.wbuf); net.wbuf = nullptr; }
        if (be) ggml_backend_free(be);
    }
    int64_t floats() const { return 4 * (net.bins - 1) * net.frames; }
    size_t weight_bytes() const { return net.wbuf ? ggml_backend_buffer_get_size(net.wbuf) : 0; }
    size_t graph_bytes() const { return alloc ? ggml_gallocr_get_buffer_size(alloc, 0) : 0; }

    bool open(const std::string & path, ggml_backend_dev_t dev, ggml_type type, int threads) {
        be = ggml_backend_dev_init(dev, nullptr);
        if (!be) return net.fail("cannot open device");
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) ggml_backend_cpu_set_n_threads(be, threads);
        if (!net.load(path, type, be)) return false;
        ctx = ggml_init({ggml_tensor_overhead() * 32768 + ggml_graph_overhead_custom(16384, false), nullptr, true});
        graph = net.build(ctx, ends);
        return true;
    }
    // one unsupported op and the device is not used: moving data back and forth is slower than plain CPU
    std::map<std::string, int> unsupported() const {
        std::map<std::string, int> bad;
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            Tensor t = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(be, t)) bad[ggml_op_desc(t)]++;
        }
        return bad;
    }
    bool reserve() {
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) return net.fail("not enough memory for the graph");
        const int64_t T = net.frames, b = 2 * net.local, blocks = T / b;
        mask.resize(ggml_nelements(ends.mask));
        for (int64_t m = 0; m < net.early_bands; m++)
            for (int64_t k = 0; k < blocks; k++)
                for (int64_t i = 0; i < b; i++)
                    for (int64_t j = 0; j < 2 * b; j++) {
                        const int64_t q = k * b + i, p = k * b - net.local + j;
                        const bool ok = std::abs(q - p) <= net.local && p >= 0 && p < T;
                        mask[(((m * blocks + k) * b) + i) * 2 * b + j] = ggml_fp32_to_fp16(ok ? 0.0f : -INFINITY);
                    }
        return true;
    }
    bool run(const float * x, float * y) {
        const int64_t T = net.frames, F = net.bins - 1;
        auto X = [&](int64_t c, int64_t f, int64_t t) { return f < F ? x[(c * F + f) * T + t] : 0.0f; };
        const double t0 = now_ms();
        // input tensors may share memory with intermediates, so rewrite them every run
        ggml_backend_tensor_set(ends.mask, mask.data(), 0, ggml_nbytes(ends.mask));
        for (int64_t i = 0; i < net.bands; i++) {       // per band [T, 4 * n], normalize then multiply by coefficients
            const int64_t from = net.ranges[2 * i], n = net.ranges[2 * i + 1] - from;
            const float * gamma = net.host.at("in." + std::to_string(i) + ".g").data();
            row.resize(4 * n * T);
            for (int64_t t = 0; t < T; t++) {
                float * o = row.data() + 4 * n * t;
                double s = 0;
                for (int64_t c = 0; c < 4; c++) for (int64_t f = 0; f < n; f++) { const float v = X(c, from + f, t); o[c * n + f] = v; s += (double) v * v; }
                const float k = (float) (1.0 / std::sqrt(s / (4 * n) + 1e-12));
                for (int64_t j = 0; j < 4 * n; j++) o[j] *= k * gamma[j];
            }
            ggml_backend_tensor_set(ends.in[i], row.data(), 0, ggml_nbytes(ends.in[i]));
        }
        const double t1 = now_ms();
        if (ggml_backend_graph_compute(be, graph) != GGML_STATUS_SUCCESS) return net.fail("compute failed");
        ggml_backend_synchronize(be);
        const double t2 = now_ms();
        // overlap-add the band masks, then complex multiply with the spectrum. The mask is half rate, each frame used twice
        sum.assign(4 * net.bins * (T / 2), 0.0f);
        for (int64_t i = 0; i < net.bands; i++) {
            const int64_t from = net.ranges[2 * i], n = net.ranges[2 * i + 1] - from;
            row.resize(4 * n * (T / 2));
            ggml_backend_tensor_get(ends.out[i], row.data(), 0, row.size() * 4);
            for (int64_t t = 0; t < T / 2; t++) for (int64_t c = 0; c < 4; c++) for (int64_t f = 0; f < n; f++)
                sum[(t * 4 + c) * net.bins + from + f] += row[(t * 4 + c) * n + f];
        }
        const float * inv = net.host.at("inv").data();
        for (int64_t s = 0; s < 2; s++) for (int64_t f = 0; f < F; f++) for (int64_t t = 0; t < T; t++) {
            const float * m = sum.data() + (t / 2) * 4 * net.bins;
            const float mr = m[s * net.bins + f] * inv[f], mi = m[(s + 2) * net.bins + f] * inv[f], xr = X(s, f, t), xi = X(s + 2, f, t);
            y[(s * F + f) * T + t] = mr * xr - mi * xi;
            y[((s + 2) * F + f) * T + t] = mr * xi + mi * xr;
        }
        prepare_ms = t1 - t0; network_ms = t2 - t1; finish_ms = now_ms() - t2;
        return true;
    }
};
