// Run the ggml Ultra tier on the command line to check accuracy and speed
//
//   runner --model ultra-768-f16.gguf --ref build/npu/ref [--type f16|q8|f32] [--device CPU|HTP0] [--gelu tanh|erf] [--repeat 5] [--slab MB] [--gap ms] [--check]
//
// --ref is an input and PyTorch output written by export_gguf.py. --check only lists ops the device does not support, without computing.

#include "net.h"

#include <thread>

static std::vector<float> read_floats(const std::string & path, size_t n) {
    std::vector<float> v(n);
    FILE * f = fopen(path.c_str(), "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    fclose(f);
    return v;
}

static double diff_db(const std::vector<float> & y, const std::vector<float> & ref) {
    double err = 0, sig = 0;
    for (size_t i = 0; i < y.size(); i++) { const double d = y[i] - ref[i]; err += d * d; sig += (double) ref[i] * ref[i]; }
    return 10 * std::log10(sig / std::max(err, 1e-30));
}

// walk the execution order to find the tensors alive at each step; list the big ones at the peak, to see where memory goes
static void print_peak(ggml_cgraph * graph) {
    auto root = [](Tensor t) { while (t->view_src) t = t->view_src; return t; };
    std::map<Tensor, int> last, born;
    const int n = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n; i++) {
        Tensor t = ggml_graph_node(graph, i);
        born.emplace(root(t), i);
        last[root(t)] = std::max(last[root(t)], (t->flags & GGML_TENSOR_FLAG_OUTPUT) ? n : i);
        for (Tensor s : t->src) if (s && !root(s)->buffer) { born.emplace(root(s), root(s)->op == GGML_OP_NONE ? 0 : i); last[root(s)] = std::max(last[root(s)], i); }
    }
    size_t best = 0; int when = 0;
    for (int i = 0; i < n; i++) {
        size_t live = 0;
        for (auto & [t, b] : born) if (b <= i && last[t] >= i) live += ggml_nbytes(t);
        if (live > best) { best = live; when = i; }
    }
    printf("peak %.1f MB, step %d / %d %s\n", best / 1e6, when, n, ggml_op_desc(ggml_graph_node(graph, when)));
    std::vector<std::pair<size_t, Tensor>> big;
    for (auto & [t, b] : born) if (b <= when && last[t] >= when) big.push_back({ggml_nbytes(t), t});
    std::sort(big.rbegin(), big.rend());
    for (size_t i = 0; i < std::min<size_t>(big.size(), 16); i++) {
        Tensor t = big[i].second;
        printf("  %6.1f MB %-14s [%lld %lld %lld %lld] steps %d to %d\n", big[i].first / 1e6, ggml_op_desc(t), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], born[t], last[t]);
    }
}

// after allocation, see which tensor sits at the end and what was in memory then, to find fragmentation
static void print_layout(ggml_cgraph * graph) {
    auto root = [](Tensor t) { while (t->view_src) t = t->view_src; return t; };
    std::map<Tensor, int> last, born;
    const int n = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n; i++) {
        Tensor t = ggml_graph_node(graph, i);
        born.emplace(root(t), i);
        last[root(t)] = std::max(last[root(t)], (t->flags & GGML_TENSOR_FLAG_OUTPUT) ? n : i);
        for (Tensor s : t->src) if (s && s->op == GGML_OP_NONE && (s->flags & GGML_TENSOR_FLAG_INPUT)) { born.emplace(s, 0); last[s] = i; }
            else if (s && root(s)->op != GGML_OP_NONE) last[root(s)] = std::max(last[root(s)], i);
    }
    char * base = (char *) -1; Tensor top = nullptr;
    for (auto & [t, b] : born) base = std::min(base, (char *) t->data);
    auto end = [&](Tensor t) { return (char *) t->data - base + ggml_nbytes(t); };
    for (auto & [t, b] : born) if (!top || end(t) > end(top)) top = t;
    const int when = born[top];
    std::vector<Tensor> live;
    for (auto & [t, b] : born) if (b <= when && last[t] >= when) live.push_back(t);
    std::sort(live.begin(), live.end(), [](Tensor a, Tensor b) { return a->data < b->data; });
    printf("allocated to %.1f MB, step %d\n", end(top) / 1e6, when);
    for (Tensor t : live) if (ggml_nbytes(t) > 2000000 || t == top) printf("  %6.1f to %6.1f MB %-10s steps %d to %d\n", ((char *) t->data - base) / 1e6, end(t) / 1e6, ggml_op_desc(t), born[t], last[t]);
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a{{"--type", "f16"}, {"--device", "CPU"}, {"--repeat", "1"}, {"--threads", "4"}, {"--gelu", "tanh"}, {"--gap", "0"}, {"--slab", "16"}};
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        a[k] = k == "--check" || k == "--json" || k == "--memory" ? "1" : (i + 1 < argc ? argv[++i] : "");
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(a["--device"].c_str());
    if (!dev) { fprintf(stderr, "no device %s\n", a["--device"].c_str()); return 1; }
    const ggml_type type = a["--type"] == "q8" ? GGML_TYPE_Q8_0 : a["--type"] == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    Session s;
    s.net.exact_gelu = a["--gelu"] == "erf";
    s.net.slab_bytes = std::stoll(a["--slab"]) << 20;
    const double start = now_ms();
    if (!s.open(a["--model"], dev, type, std::stoi(a["--threads"]))) { fprintf(stderr, "%s\n", s.net.error.c_str()); return 1; }
    const auto bad = s.unsupported();
    printf("nodes %d, unsupported by device: %s", ggml_graph_n_nodes(s.graph), bad.empty() ? " none" : "");
    for (auto & [k, v] : bad) printf(" %s x%d", k.c_str(), v);
    printf("\n");
    if (a.count("--memory")) print_peak(s.graph);
    if (a.count("--check")) return 0;
    if (!s.reserve()) { fprintf(stderr, "%s\n", s.net.error.c_str()); return 1; }
    if (a.count("--memory")) print_layout(s.graph);
    printf("load %.0f ms, weights %.1f MB, graph %.1f MB\n", now_ms() - start, s.weight_bytes() / 1e6, s.graph_bytes() / 1e6);
    const auto x = read_floats(a["--ref"] + ".in.f32", s.floats()), ref = read_floats(a["--ref"] + ".out.f32", s.floats());
    std::vector<float> y(s.floats());
    std::vector<double> cost;
    for (int r = 0; r < std::stoi(a["--repeat"]); r++) {
        if (!s.run(x.data(), y.data())) { fprintf(stderr, "%s\n", s.net.error.c_str()); return 1; }
        cost.push_back(s.network_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(std::stoi(a["--gap"])));     // simulates playback, where a chunk is computed only every few seconds
        printf("run %d: prepare %.0f ms, network %.0f ms, finish %.0f ms, diff from PyTorch %.1f dB\n", r + 1, s.prepare_ms, s.network_ms, s.finish_ms, diff_db(y, ref));
    }
    std::sort(cost.begin(), cost.end());
    if (a.count("--json")) printf("{\"median_ms\": %.1f, \"min_ms\": %.1f}\n", cost[cost.size() / 2], cost[0]);
    const double m = cost[cost.size() / 2], sec = (s.net.frames - 1) * 0.01;
    printf("network median %.0f ms, %.1f s of audio, %.2fx real time\n", m, sec, sec * 1000 / m);
}
