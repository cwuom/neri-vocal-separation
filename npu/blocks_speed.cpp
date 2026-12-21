// How fast the original teacher (Mel-Band RoFormer Duality) can run on the NPU: same layer count and sizes, random weights, speed and memory only
//
//   blocks-speed [--depth 6] [--bands 60] [--frames 768] [--rot plain|full] [--gelu erf|gelu|quick] [--band flash|manual] [--device HTP0] [--repeat 5]
//
// Each layer does attention plus feed-forward along time, then along bands. --rot full pre-expands the rotary coefficients to avoid broadcasting; head expands only the attention heads; rope uses the backend's own rotary embedding; --band manual writes band attention with plain matmul.

#include "net.h"

#include <random>

struct Speed : Net {
    std::string rot_kind, gelu_kind, band_kind;
    ggml_context * wc = nullptr;
    std::mt19937 rng{1};

    void add(const std::string & n, std::vector<int64_t> ne, ggml_type type) {
        Tensor t = ggml_new_tensor(wc, type, (int) ne.size(), ne.data());
        ggml_set_name(t, n.c_str());
        w[n] = t;
    }
    void block_weights(const std::string & s, int64_t h, int64_t t, int64_t n) {
        const int64_t in = head_dim * h;
        for (const char * k : {".q.w", ".k.w", ".v.w"}) add(s + k, {dim, in}, GGML_TYPE_F16);
        add(s + ".gate.w", {dim, h}, GGML_TYPE_F16); add(s + ".gate.b", {h}, GGML_TYPE_F32);
        add(s + ".out.w", {in, dim}, GGML_TYPE_F16);
        add(s + ".ffa.w", {dim, 4 * dim}, GGML_TYPE_F16); add(s + ".ffa.b", {4 * dim}, GGML_TYPE_F32);
        add(s + ".ffb.w", {4 * dim, dim}, GGML_TYPE_F16); add(s + ".ffb.b", {dim}, GGML_TYPE_F32);
        for (const char * k : {".n1", ".n2", ".n3"}) add(s + k, {dim}, GGML_TYPE_F32);
        const bool full = rot_kind == "full";
        if (rot_kind == "rope") { if (!w.count("pos." + std::to_string(t))) add("pos." + std::to_string(t), {t}, GGML_TYPE_I32); return; }
        const std::string key = "rot." + std::to_string(t);
        if (!w.count(key + ".cos")) for (const char * k : {".cos", ".sin"}) {
            if (rot_kind == "head") add(key + k, {head_dim / 2, h, t}, GGML_TYPE_F16); else if (full) add(key + k, {head_dim / 2, h, t, n}, GGML_TYPE_F16); else add(key + k, {head_dim / 2, t}, GGML_TYPE_F32);
        }
    }
    Tensor turn(Tensor x, int64_t t) const {
        const int64_t half = x->ne[0] / 2;
        if (rot_kind == "rope") return ggml_rope_ext(g, x, at("pos." + std::to_string(t)), nullptr, (int) head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        Tensor a = ggml_cont(g, part(g, x, 0, 0, half)), b = ggml_cont(g, part(g, x, 0, half, half));
        Tensor c = at("rot." + std::to_string(t) + ".cos"), s = at("rot." + std::to_string(t) + ".sin");
        if (rot_kind == "plain") { c = ggml_reshape_4d(g, c, half, 1, t, 1); s = ggml_reshape_4d(g, s, half, 1, t, 1); }
        return ggml_concat(g, ggml_sub(g, ggml_mul(g, a, c), ggml_mul(g, b, s)), ggml_add(g, ggml_mul(g, a, s), ggml_mul(g, b, c)), 0);
    }
    Tensor layer(const std::string & s, Tensor x, int64_t h, bool band) const {
        const int64_t t = x->ne[1], n = x->ne[2];
        Tensor z = norm(s + ".n1", x);
        auto heads = [&](const char * k) { return ggml_reshape_4d(g, lin(s + k, z), head_dim, h, t, n); };
        auto seq = [&](Tensor v) { return ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3)); };
        Tensor q = turn(heads(".q"), t), k = turn(heads(".k"), t), v = heads(".v"), y;
        if (band && band_kind == "manual") {
            Tensor p = ggml_soft_max_ext(g, ggml_mul_mat(g, seq(k), seq(q)), nullptr, 1.0f / std::sqrt((float) head_dim), 0.0f);
            y = ggml_mul_mat(g, ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)), p);          // [dh, t, h, n]
            y = ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3));
        } else {
            auto half = [&](Tensor u) { return ggml_cast(g, u, GGML_TYPE_F16); };
            y = ggml_flash_attn_ext(g, seq(q), half(seq(k)), half(seq(v)), nullptr, 1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
            y = ggml_reshape_4d(g, y, head_dim, h, t, n);
        }
        Tensor gate = ggml_reshape_4d(g, ggml_sigmoid(g, lin(s + ".gate", z)), 1, h, t, n);
        x = ggml_add(g, x, lin(s + ".out", ggml_reshape_3d(g, ggml_mul(g, y, gate), head_dim * h, t, n)));
        Tensor f = lin(s + ".ffa", norm(s + ".n2", x));
        f = gelu_kind == "gelu" ? ggml_gelu(g, f) : gelu_kind == "quick" ? ggml_gelu_quick(g, f) : ggml_gelu_erf(g, f);
        return norm(s + ".n3", ggml_add(g, x, lin(s + ".ffb", f)));
    }
};

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a{{"--depth", "6"}, {"--bands", "60"}, {"--frames", "768"}, {"--rot", "plain"}, {"--gelu", "erf"}, {"--band", "flash"}, {"--device", "HTP0"}, {"--repeat", "5"}};
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(a["--device"].c_str());
    if (!dev) { fprintf(stderr, "no device\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    const int64_t depth = std::stoi(a["--depth"]), B = std::stoi(a["--bands"]), T = std::stoi(a["--frames"]), h = 8;
    Speed net;
    net.dim = 384; net.head_dim = 64; net.rot_kind = a["--rot"]; net.gelu_kind = a["--gelu"]; net.band_kind = a["--band"];
    net.wc = ggml_init({4096 * ggml_tensor_overhead(), nullptr, true});
    for (int64_t i = 0; i < depth; i++) { net.block_weights("t" + std::to_string(i), h, T, B); net.block_weights("b" + std::to_string(i), h, B, T); }
    // input mapping and mask head: 2 channels * 2 * about 17 bins per band on average
    const int64_t inp = 128, mid = 4 * net.dim;
    for (int64_t i = 0; i < B; i++) {
        const std::string s = std::to_string(i);
        net.add("in." + s + ".w", {inp, net.dim}, GGML_TYPE_F16); net.add("in." + s + ".b", {net.dim}, GGML_TYPE_F32);
        net.add("m0." + s + ".w", {net.dim, mid}, GGML_TYPE_F16); net.add("m1." + s + ".w", {mid, mid}, GGML_TYPE_F16); net.add("m2." + s + ".w", {mid, 2 * inp}, GGML_TYPE_F16);
        for (int k = 0; k < 2; k++) net.add("m" + std::to_string(k) + "." + s + ".b", {mid}, GGML_TYPE_F32);
        net.add("m2." + s + ".b", {2 * inp}, GGML_TYPE_F32);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(net.wc, be);
    if (!wbuf) { fprintf(stderr, "weights do not fit on the device\n"); return 1; }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::normal_distribution<float> normal;
    for (auto & [n, t] : net.w) {
        const size_t c = ggml_nelements(t);
        if (t->type == GGML_TYPE_I32) {
            std::vector<int32_t> p(c);
            for (size_t i = 0; i < c; i++) p[i] = (int32_t) i;
            ggml_backend_tensor_set(t, p.data(), 0, c * 4);
            continue;
        }
        std::vector<float> f(c);
        const float k = t->ne[1] > 1 && n.compare(0, 3, "rot") ? 1.0f / std::sqrt((float) t->ne[0]) : n.compare(0, 3, "rot") ? 1.0f : 0.7f;
        for (auto & v : f) v = ggml_n_dims(t) == 1 ? 1.0f : k * normal(net.rng);
        if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, f.data(), 0, c * 4); continue; }
        std::vector<ggml_fp16_t> half(c);
        ggml_fp32_to_fp16_row(f.data(), half.data(), c);
        ggml_backend_tensor_set(t, half.data(), 0, c * 2);
    }
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(4096, false), nullptr, true});
    net.g = ctx;
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4096, false);
    std::vector<Tensor> in, toks, out;
    for (int64_t i = 0; i < B; i++) {
        in.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inp, T));
        ggml_set_input(in.back());
        toks.push_back(ggml_reshape_3d(ctx, net.lin("in." + std::to_string(i), in.back()), net.dim, T, 1));
    }
    Tensor x = net.join(toks, 2);
    for (int64_t i = 0; i < depth; i++) {
        x = net.layer("t" + std::to_string(i), x, h, false);
        x = net.swap12(net.layer("b" + std::to_string(i), net.swap12(x), h, true));
    }
    for (int64_t i = 0; i < B; i++) {
        const std::string s = "." + std::to_string(i);
        Tensor y = ggml_reshape_2d(ctx, Net::part(ctx, x, 2, i, 1), net.dim, T);
        y = net.lin("m2" + s, ggml_tanh(ctx, net.lin("m1" + s, ggml_tanh(ctx, net.lin("m0" + s, y)))));
        y = ggml_mul(ctx, ggml_cont(ctx, Net::part(ctx, y, 0, 0, inp)), ggml_sigmoid(ctx, ggml_cont(ctx, Net::part(ctx, y, 0, inp, inp))));
        ggml_set_output(y); out.push_back(y);
        ggml_build_forward_expand(graph, y);
    }
    std::map<std::string, int> bad;
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) { Tensor t = ggml_graph_node(graph, i); if (!ggml_backend_supports_op(be, t)) bad[ggml_op_desc(t)]++; }
    for (auto & [k, v] : bad) printf("unsupported %s x%d\n", k.c_str(), v);
    if (!bad.empty()) return 2;
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(alloc, graph)) { fprintf(stderr, "not enough memory for the graph\n"); return 1; }
    std::vector<float> noise(inp * T);
    for (auto & v : noise) v = normal(net.rng);
    std::vector<double> cost;
    for (int r = 0; r < std::stoi(a["--repeat"]); r++) {
        for (Tensor t : in) ggml_backend_tensor_set(t, noise.data(), 0, ggml_nbytes(t));
        const double t0 = now_ms();
        if (ggml_backend_graph_compute(be, graph) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }
        ggml_backend_synchronize(be);
        cost.push_back(now_ms() - t0);
    }
    std::vector<float> y(ggml_nelements(out[0]));
    ggml_backend_tensor_get(out[0], y.data(), 0, y.size() * 4);
    float top = 0; for (float v : y) top = std::max(top, std::abs(v));
    std::sort(cost.begin(), cost.end());
    const double m = cost[cost.size() / 2], sec = (T - 1) * 0.01;
    printf("%d layers %d bands %d frames rot=%s gelu=%s band=%s  weights %.0f MB  graph %.0f MB  median %.0f ms (fastest %.0f)  %.2fx real time  max output %.3g\n", (int) depth, (int) B, (int) T, a["--rot"].c_str(), a["--gelu"].c_str(), a["--band"].c_str(),
        ggml_backend_buffer_get_size(wbuf) / 1e6, ggml_gallocr_get_buffer_size(alloc, 0) / 1e6, m, cost[0], sec * 1000 / m, top);
}
