// SME1 version against KleidiAI's own packing function: byte-for-byte check first, then speed. Runs on the phone, linked statically with libkleidiai.a. Usage: pack_bench_sme1
#include "fast_pack_sme1.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef void (*pack_fn)(size_t, size_t, size_t, size_t, size_t, size_t, const float *, size_t, void *);
typedef size_t (*size_fn)(size_t, size_t, size_t, size_t, size_t);
static double now(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char ** argv) {
    (void) argc; (void) argv;
    extern void kai_run_lhs_quant_pack_qai8dxp_f32(size_t, size_t, size_t, size_t, size_t, size_t, const float *, size_t, void *);
    extern size_t kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(size_t, size_t, size_t, size_t, size_t);
    pack_fn old = kai_run_lhs_quant_pack_qai8dxp_f32;
    size_fn size = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32;
    const size_t vl = nvs1_vl(), ks[] = {384, 1536, 512, 256, 128, 37, 70, 1025}, n = 4096;
    printf("VL %zu floats\n", vl);
    int bad = 0;
    for (size_t c = 0; c < 8; c++) {
        const size_t k = ks[c], bytes = size(vl, k, vl, 4, 1);
        float * x = malloc(n * k * 4);
        for (size_t i = 0; i < n * k; i++) x[i] = ((float) rand() / RAND_MAX - 0.45f) * (float) (1 << (rand() % 6));
        for (size_t i = 0; i < k; i++) x[i] = 0;                       // all-zero, all-positive and all-negative rows must match too
        for (size_t i = 0; i < k; i++) { x[k + i] = fabsf(x[k + i]) + 1; x[2 * k + i] = -fabsf(x[2 * k + i]) - 1; }
        int8_t * a = calloc(1, bytes + 64), * b = calloc(1, bytes + 64);
        size_t diff = 0;
        for (size_t r = 0; r < n; r += vl) {
            const size_t rows = r == 0 ? vl : 1 + rand() % vl;
            memset(a, 0x55, bytes); memset(b, 0x55, bytes);
            old(rows, k, vl, 4, 1, 0, x + r * k, k * 4, a);
            nvs1_pack(rows, k, x + r * k, k * 4, b);
            if (rows == vl) { diff += memcmp(a, b, bytes) != 0; if (diff == 1 && memcmp(a, b, bytes)) for (size_t i = 0, s = 0; i < bytes && s < 6; i++) if (a[i] != b[i]) { printf("  byte %zu / %zu: %d %d\n", i, bytes, a[i], b[i]); s++; } }
            else for (size_t i = 0; i < bytes; i++) { const size_t kp = (k + 31) / 32 * 32; const size_t row = i < vl * kp ? (i / 4) % vl : ((i - vl * kp) / 4) % vl; if (row < rows && a[i] != b[i]) { diff++; break; } }
        }
        bad += diff != 0;
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 12; rep++) for (int w = 0; w < 2; w++) {
            double t = now();
            for (int z = 0; z < 4; z++) for (size_t r = 0; r < n; r += vl) { if (w) nvs1_pack(vl, k, x + r * k, k * 4, b); else old(vl, k, vl, 4, 1, 0, x + r * k, k * 4, a); }
            t = (now() - t) / 4; if (t < best[w]) best[w] = t;
        }
        printf("width %4zu  mismatched blocks %zu  old %.3f ms  new %.3f ms  %.1fx faster\n", k, diff, best[0], best[1], best[0] / best[1]);
        free(x); free(a); free(b);
    }
    puts(bad ? "MISMATCH" : "all byte-identical");
    return bad;
}
