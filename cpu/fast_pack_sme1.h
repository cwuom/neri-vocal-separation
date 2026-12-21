// SME1 version of the packing function in cpu/fast_pack.h (SME2). The OnePlus 15 has only SME (sme, smei8i32, smef16f32), no SME2.
// Output is byte-identical to KleidiAI's kai_run_lhs_quant_pack_qai8dxp_f32 (mr = VL, kr = 4, sr = 1, m_idx_start a multiple of VL).
//
// Differences from the SME2 version: there are no instructions that load or store 4 vectors at once, so everything uses single-vector streaming SVE;
// 32 to 8 bits does not use SQCVT (SME2): clamp to [-128, 127], then take the low byte of each value with two UZP1 (after the clamp, truncating equals saturating).
// The transpose still uses ZA: 4 * VL int8 of a row are written as VL int32 into one horizontal slice of za0; reading vertical slices gives the packed order.
#pragma once
#include <arm_sme.h>
#include <stddef.h>
#include <stdint.h>

static inline size_t nvs1_vl(void) __arm_streaming_compatible { return svcntsw(); }

__arm_locally_streaming __arm_new("za") static void nvs1_pack(
    size_t m, size_t k, const float * src, size_t stride, int8_t * dst) {
    const size_t vl = svcntw(), kp = (k + 31) / 32 * 32, block = vl * (kp + 8);
    const svbool_t all = svptrue_b32();
    const svfloat32_t zero = svdup_f32(0);
    float scale[64];
    int32_t shift[64];
    for (; m; src = (const float *) ((const char *) src + vl * stride), dst += block) {
        const size_t rows = m < vl ? m : vl;
        const svbool_t live = svwhilelt_b32((uint64_t) 0, (uint64_t) rows);
        m -= rows;
        svzero_mask_za(0x03);
        for (size_t r = 0; r < rows; r++) {
            const float * p = (const float *) ((const char *) src + r * stride);
            svfloat32_t a0 = zero, a1 = zero, b0 = zero, b1 = zero;          // starting at 0 widens the range to include 0 (fminf(0, min) in the original)
            size_t i = 0;
            for (; i + 2 * vl <= k; i += 2 * vl) {
                const svfloat32_t v0 = svld1(all, p + i), v1 = svld1(all, p + i + vl);
                a0 = svmin_x(all, a0, v0); b0 = svmax_x(all, b0, v0);
                a1 = svmin_x(all, a1, v1); b1 = svmax_x(all, b1, v1);
            }
            for (; i < k; i += vl) {
                const svbool_t pg = svwhilelt_b32((uint64_t) i, (uint64_t) k);
                const svfloat32_t v = svld1(pg, p + i);                      // inactive lanes read as 0 and do not change the result
                a0 = svmin_x(all, a0, v); b0 = svmax_x(all, b0, v);
            }
            svwrite_hor_za32_f32_m(0, (uint32_t) r, all, svmin_x(all, a0, a1));
            svwrite_hor_za32_f32_m(1, (uint32_t) r, all, svmax_x(all, b0, b1));
        }
        svfloat32_t mn = zero, mx = zero;
        for (uint32_t c = 0; c < vl; c++) {
            mn = svmin_x(all, mn, svread_ver_za32_f32_m(zero, all, 0, c));
            mx = svmax_x(all, mx, svread_ver_za32_f32_m(zero, all, 1, c));
        }
        // step by step the same as the original function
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

        const svint32_t lo = svdup_s32(-128), hi = svdup_s32(127);
        for (size_t at = 0; at < k; at += 4 * vl) {
            const size_t left = k - at < 4 * vl ? k - at : 4 * vl;
            const svbool_t p0 = svwhilelt_b32((uint64_t) 0, (uint64_t) left), p1 = svwhilelt_b32((uint64_t) vl, (uint64_t) left);
            const svbool_t p2 = svwhilelt_b32((uint64_t) (2 * vl), (uint64_t) left), p3 = svwhilelt_b32((uint64_t) (3 * vl), (uint64_t) left);
            for (size_t r = 0; r < rows; r++) {
                const float * p = (const float *) ((const char *) src + r * stride) + at;
                const svfloat32_t f = svdup_f32(scale[r]);
                const svint32_t o = svdup_s32(shift[r]);
#define NVS1_Q(pg, off) svmin_x(all, svmax_x(all, svadd_x(all, svcvt_s32_x(all, svrinta_x(all, svmul_x(all, svld1(pg, p + (off)), f))), o), lo), hi)
                const svint32_t q0 = NVS1_Q(p0, 0), q1 = NVS1_Q(p1, vl), q2 = NVS1_Q(p2, 2 * vl), q3 = NVS1_Q(p3, 3 * vl);
#undef NVS1_Q
                const svint16_t h0 = svuzp1_s16(svreinterpret_s16(q0), svreinterpret_s16(q1));
                const svint16_t h1 = svuzp1_s16(svreinterpret_s16(q2), svreinterpret_s16(q3));
                svint8_t b = svuzp1_s8(svreinterpret_s8(h0), svreinterpret_s8(h1));
                if (left & 31) b = svsel(svwhilelt_b8((uint64_t) 0, (uint64_t) left), b, svdup_lane(b, (uint8_t) (left - 1)));   // pad the width to a multiple of 32 by repeating the last value
                svwrite_hor_za32_s32_m(0, (uint32_t) r, all, svreinterpret_s32(b));
            }
            const uint32_t words = left == 4 * vl ? (uint32_t) vl : (uint32_t) ((left + 31) / 32 * 8);
            for (uint32_t g = 0; g < words; g++)
                svst1(live, (int32_t *) (dst + (at + 4 * g) * vl), svread_ver_za32_s32_m(svdup_s32(0), all, 0, g));
        }
    }
}
