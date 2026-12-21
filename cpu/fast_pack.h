// Input packing for linear layers with 8-bit dynamic quantization, SME2 version: handles VL rows at a time, quantizes and transposes with SME.
// Output is byte-identical to KleidiAI's kai_run_lhs_quant_pack_qai8dxp_f32 (mr = VL, kr = 4, sr = 1).
//
// Layout: each block starts with the data of VL rows, interleaved in groups of 4; then VL int32 (negated zero points) and VL float (1 / scale).
// Transpose: 64 floats of a row become 64 int8, exactly one row of ZA; reading ZA by columns gives the packed order.
// The min and max of each row are also reduced for the whole block after a ZA transpose. Moving values from the matrix unit back to ordinary registers stalls for a long time.
#pragma once
#include <arm_sme.h>
#include <float.h>
#include <stddef.h>
#include <stdint.h>

static inline size_t nvs_vl(void) { return svcntsw(); }

__arm_locally_streaming __arm_new("za") static void nvs_pack(
    size_t m, size_t k, const float * src, size_t stride, int8_t * dst) {
    const size_t vl = svcntw(), kp = (k + 31) / 32 * 32, block = vl * (kp + 8);
    const svbool_t all = svptrue_b32();
    const svcount_t allc = svptrue_c32();
    const svfloat32_t zero = svdup_f32(0);
    float scale[64];
    int32_t shift[64];
    for (; m; src = (const float *) ((const char *) src + vl * stride), dst += block) {
        const size_t rows = m < vl ? m : vl;
        const svbool_t live = svwhilelt_b32((uint64_t) 0, (uint64_t) rows);
        m -= rows;
        svzero_mask_za(0x03);                                         // only za0 and za1 are used (32-bit)
        for (size_t r = 0; r < rows; r++) {
            const float * p = (const float *) ((const char *) src + r * stride);
            svfloat32x4_t lo = svcreate4(zero, zero, zero, zero), hi = lo;   // starting at 0 widens the range to include 0
            size_t i = 0;
            for (; i + 4 * vl <= k; i += 4 * vl) {
                const svfloat32x4_t v = svld1_f32_x4(allc, p + i);
                lo = svmin_f32_x4(lo, v);
                hi = svmax_f32_x4(hi, v);
            }
            svfloat32_t a = svmin_x(all, svmin_x(all, svget4(lo, 0), svget4(lo, 1)), svmin_x(all, svget4(lo, 2), svget4(lo, 3)));
            svfloat32_t b = svmax_x(all, svmax_x(all, svget4(hi, 0), svget4(hi, 1)), svmax_x(all, svget4(hi, 2), svget4(hi, 3)));
            for (; i < k; i += vl) {
                const svbool_t pg = svwhilelt_b32((uint64_t) i, (uint64_t) k);
                const svfloat32_t v = svld1(pg, p + i);               // inactive lanes read as 0 and do not change the result
                a = svmin_x(all, a, v);
                b = svmax_x(all, b, v);
            }
            svwrite_hor_za32_m(0, (uint32_t) r, all, a);
            svwrite_hor_za32_m(1, (uint32_t) r, all, b);
        }
        svfloat32_t mn = zero, mx = zero;
        for (uint32_t c = 0; c < vl; c += 4) {
            const svfloat32x4_t a = svread_ver_za32_f32_vg4(0, c), b = svread_ver_za32_f32_vg4(1, c);
            mn = svmin_x(all, mn, svmin_x(all, svmin_x(all, svget4(a, 0), svget4(a, 1)), svmin_x(all, svget4(a, 2), svget4(a, 3))));
            mx = svmax_x(all, mx, svmax_x(all, svmax_x(all, svget4(b, 0), svget4(b, 1)), svmax_x(all, svget4(b, 2), svget4(b, 3))));
        }
        // from here on, step by step the same as the original function
        const svfloat32_t s = svsel(svcmpeq(all, mn, mx), svdup_f32(1), svdivr_x(all, svsub_x(all, mx, mn), 255.0f));
        const svfloat32_t dmin = svmul_x(all, mn, s), dmax = svmul_x(all, mx, s);
        const svbool_t from_min = svcmpgt(all, svadd_x(all, svadd_x(all, dmin, -128.0f), svadd_x(all, dmax, 127.0f)), 0.0f);
        svfloat32_t z = svsel(from_min, svsubr_x(all, dmin, -128.0f), svsubr_x(all, dmax, 127.0f));
        z = svrintn_x(all, svmin_x(all, svmax_x(all, z, -128.0f), 127.0f));
        const svint32_t zi = svcvt_s32_x(all, z);
        svst1(all, scale, s);
        svst1(all, shift, zi);
        svst1(live, (int32_t *) (dst + vl * kp), svneg_x(all, zi));
        svst1(live, (float *) (dst + vl * kp) + vl, svdivr_x(all, s, 1.0f));

        for (size_t at = 0; at < k; at += 4 * vl) {
            const size_t left = k - at < 4 * vl ? k - at : 4 * vl;
            if (left == 4 * vl) {
                for (size_t r = 0; r < rows; r++) {
                    const svfloat32x4_t v = svld1_f32_x4(allc, (const float *) ((const char *) src + r * stride) + at);
                    const svfloat32_t f = svdup_f32(scale[r]);
                    const svint32_t o = svdup_s32(shift[r]);
                    svint32x4_t q = svcvt_s32_f32_x4(svrinta_f32_x4(svcreate4(svmul_x(all, svget4(v, 0), f), svmul_x(all, svget4(v, 1), f),
                        svmul_x(all, svget4(v, 2), f), svmul_x(all, svget4(v, 3), f))));
                    svwrite_hor_za32_m(0, (uint32_t) r, all, svreinterpret_s32(svqcvt_s8_s32_x4(svadd_single_s32_x4(q, o))));
                }
                for (uint32_t g = 0; g < vl; g += 4) {
                    const svint32x4_t c = svread_ver_za32_s32_vg4(0, g);
                    int32_t * d = (int32_t *) (dst + (at + 4 * g) * vl);
                    if (rows == vl) { svst1_s32_x4(allc, d, c); continue; }
                    svst1(live, d, svget4(c, 0)); svst1(live, d + vl, svget4(c, 1));
                    svst1(live, d + 2 * vl, svget4(c, 2)); svst1(live, d + 3 * vl, svget4(c, 3));
                }
                continue;
            }
            const svbool_t p0 = svwhilelt_b32((uint64_t) 0, (uint64_t) left), p1 = svwhilelt_b32((uint64_t) vl, (uint64_t) left);
            const svbool_t p2 = svwhilelt_b32((uint64_t) (2 * vl), (uint64_t) left), p3 = svwhilelt_b32((uint64_t) (3 * vl), (uint64_t) left);
            const svbool_t ok = svwhilelt_b8((uint64_t) 0, (uint64_t) left);
            for (size_t r = 0; r < rows; r++) {
                const float * p = (const float *) ((const char *) src + r * stride) + at;
                const svfloat32_t f = svdup_f32(scale[r]);
                svint32x4_t q = svcvt_s32_f32_x4(svrinta_f32_x4(svcreate4(svmul_x(all, svld1(p0, p), f), svmul_x(all, svld1(p1, p + vl), f),
                    svmul_x(all, svld1(p2, p + 2 * vl), f), svmul_x(all, svld1(p3, p + 3 * vl), f))));
                svint8_t b = svqcvt_s8_s32_x4(svadd_single_s32_x4(q, svdup_s32(shift[r])));
                if (left & 31) b = svsel(ok, b, svdup_lane(b, (uint8_t) (left - 1)));   // pad the width to a multiple of 32 by repeating the last value
                svwrite_hor_za32_m(0, (uint32_t) r, all, svreinterpret_s32(b));
            }
            for (uint32_t g = 0; g < (left + 31) / 32 * 8; g++)
                svst1(live, (int32_t *) (dst + (at + 4 * g) * vl), svread_ver_za32_m(svdup_s32(0), all, 0, g));
        }
    }
}
