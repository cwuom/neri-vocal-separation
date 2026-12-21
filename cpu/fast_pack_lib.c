// For whole-model speed tests on a Mac: takes the same arguments as the KleidiAI function, so cpu/cpu_swap.py can swap it in
#include "fast_pack.h"
__attribute__((visibility("default"))) long nvs_calls[2];
__attribute__((visibility("default"))) void * nvs_old;
typedef void (*pack_fn)(size_t, size_t, size_t, size_t, size_t, size_t, const float *, size_t, void *);
__attribute__((visibility("default"))) void nvs_pack_swap(size_t m, size_t k, size_t mr, size_t kr, size_t sr, size_t start,
    const float * src, size_t stride, void * dst) {
    const int ours = mr == nvs_vl() && kr == 4 && sr == 1 && start == 0;
    nvs_calls[ours]++;
    if (ours) nvs_pack(m, k, src, stride, (int8_t *) dst);
    else ((pack_fn) nvs_old)(m, k, mr, kr, sr, start, src, stride, dst);
}
