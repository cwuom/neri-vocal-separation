// Shim for speed tests: rewrites getauxval so the runtime thinks the chip lacks some instructions, to estimate speed on phones without SME / i8mm.
// Usage: NVS_HWCAP_MASK=sme|i8mm LD_PRELOAD=.../libhwcap_mask.so app_process ...
//   sme   removes SME (approximates other high-end phones with only i8mm / sdot)
//   i8mm  also removes i8mm, SVE, bf16 (approximates Cortex-A78 era mid-range phones with only sdot)
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>

typedef unsigned long (*getauxval_fn)(unsigned long);

unsigned long getauxval(unsigned long type) {
    static getauxval_fn real;
    if (!real) real = (getauxval_fn) dlsym(RTLD_NEXT, "getauxval");
    unsigned long v = real ? real(type) : 0;
    const char *mode = getenv("NVS_HWCAP_MASK");
    if (!mode) return v;
    int old = strcmp(mode, "i8mm") == 0;
    if (type == AT_HWCAP2) {
        v &= ~(0xFFul << 23);                 // SME and its sub-features (23..30)
        v &= ~(0x3Ful << 37);                 // SME2 etc. (37..42)
        if (old) v &= ~((1ul << 1) | (0x7Ful << 2) | (1ul << 9) | (1ul << 10) | (1ul << 11) | (1ul << 12) | (1ul << 13) | (1ul << 14));
    }
    if (type == AT_HWCAP && old) v &= ~(1ul << 22);    // SVE
    return v;
}
