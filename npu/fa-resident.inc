// ---- nvs: vector kernel that keeps a whole small attention problem in on-chip memory ----
// The stock vector kernel works one query row at a time: every row copies its keys and values into on-chip memory again, waits, writes back, waits.
// With only a few dozen keys (band attention has 52, local time attention 128), nearly all the time goes to copying and waiting;
// the matrix unit path can be used by only one thread at a time, so threads queue. Here each thread takes one whole problem (one head x one batch entry),
// loads its queries, keys, values and mask in one go, computes, writes the block back, and prefetches the next. Scoring, softmax and value products call the stock functions.
// npu/patch-htp.py inserts this in flash-attn-ops.c before op_flash_attn_ext
struct nvs_fa_res_ctx {
    const struct htp_fa_context * factx;
    struct nvs_fa_res_layout      L;
    uint32_t                      n_prob;      // number of problems = heads x batch entries
    uint32_t                      per_thread;
};

// score a few query rows (at most 4) against one block of keys with online softmax; each row has its own mask row
static inline void nvs_fa_res_rows(const struct htp_fa_context * factx, uint8_t * const * q_ptrs, const uint8_t * k_base,
                                   size_t k_stride, const __fp16 * const * m_rows, uint32_t G_local, uint32_t block_size,
                                   float * M_vals, float * S_vals, HVX_Vector * P_vecs, float * ms_vals) {
    const uint32_t DK    = factx->k->ne[0];
    const uint16_t slope = 0x3c00;  // 1.0: this path is used only when max_bias == 0
    uint32_t g = 0;
    for (; g + 1 < G_local; g += 2) {
        HVX_Vector lo0, lo1, hi0 = Q6_V_vzero(), hi1 = Q6_V_vzero();
        factx->qk_dot_2h_fn(q_ptrs[g], q_ptrs[g + 1], k_base, k_stride, DK, MIN(block_size, 32u), factx->scale, &lo0, &lo1);
        if (block_size > 32) {
            factx->qk_dot_2h_fn(q_ptrs[g], q_ptrs[g + 1], k_base + 32 * k_stride, k_stride, DK, block_size - 32u,
                                factx->scale, &hi0, &hi1);
        }
        fa_hvx_scores_sfm(factx, hvx_vec_f32_to_f16(lo0, hi0), m_rows[g], block_size, slope,
                          &M_vals[g], &S_vals[g], &P_vecs[g], &ms_vals[g]);
        fa_hvx_scores_sfm(factx, hvx_vec_f32_to_f16(lo1, hi1), m_rows[g + 1], block_size, slope,
                          &M_vals[g + 1], &S_vals[g + 1], &P_vecs[g + 1], &ms_vals[g + 1]);
    }
    if (g < G_local) {
        const HVX_Vector lo = factx->qk_dot_fn(q_ptrs[g], k_base, k_stride, DK, MIN(block_size, 32u), factx->scale);
        const HVX_Vector hi = block_size > 32 ?
            factx->qk_dot_fn(q_ptrs[g], k_base + 32 * k_stride, k_stride, DK, block_size - 32u, factx->scale) : Q6_V_vzero();
        fa_hvx_scores_sfm(factx, hvx_vec_f32_to_f16(lo, hi), m_rows[g], block_size, slope,
                          &M_vals[g], &S_vals[g], &P_vecs[g], &ms_vals[g]);
    }
}

// load queries, keys, values and mask of problem p into buf; the number of pushes must match the pops in nvs_fa_res_thread
static void nvs_fa_res_load(dma_queue * dma_q, const struct htp_fa_context * factx, const struct nvs_fa_res_layout * L,
                            uint32_t p, uint8_t * buf) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q = octx->src[0], * k = octx->src[1], * v = octx->src[2], * mask = octx->src[3];
    const uint32_t iq2 = p % q->ne[2], iq3 = p / q->ne[2];
    const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2), ik3 = fastdiv(iq3, &factx->broadcast_rk3);
    const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2), iv3 = fastdiv(iq3, &factx->broadcast_rv3);
    dma_queue_push(dma_q, dma_make_data(buf + L->off_q, q->data + iq2 * q->nb[2] + iq3 * q->nb[3]), L->q_row, q->nb[1], L->q_bytes, q->ne[1]);
    dma_queue_push(dma_q, dma_make_data(buf + L->off_k, k->data + ik2 * k->nb[2] + ik3 * k->nb[3]), L->k_row, k->nb[1], L->k_bytes, k->ne[1]);
    dma_queue_push(dma_q, dma_make_data(buf + L->off_v, v->data + iv2 * v->nb[2] + iv3 * v->nb[3]), L->v_row, v->nb[1], L->v_bytes, v->ne[1]);
    if (mask) {
        const uint32_t im2 = fastmodulo(iq2, mask->ne[2], &factx->src3_div2);
        const uint32_t im3 = fastmodulo(iq3, mask->ne[3], &factx->src3_div3);
        dma_queue_push(dma_q, dma_make_data(buf + L->off_m, mask->data + im2 * mask->nb[2] + im3 * mask->nb[3]),
                       L->m_row, mask->nb[1], L->m_bytes, q->ne[1]);
    }
}

static void nvs_fa_res_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct nvs_fa_res_ctx *  rc    = (const struct nvs_fa_res_ctx *) data;
    const struct htp_fa_context *  factx = rc->factx;
    const struct htp_ops_context * octx  = factx->octx;
    const struct htp_tensor * q = octx->src[0], * k = octx->src[1], * v = octx->src[2], * mask = octx->src[3];
    const struct htp_tensor * dst = octx->dst;
    const struct nvs_fa_res_layout * L = &rc->L;

    const uint32_t p0 = ith * rc->per_thread;
    const uint32_t p1 = MIN(p0 + rc->per_thread, rc->n_prob);
    if (p0 >= p1) {
        return;
    }
    dma_queue * dma_q = th->dma_q;
    uint8_t * base   = octx->ctx->vtcm_base + (size_t) ith * L->per_thread;
    uint8_t * in[2]  = { base, base + L->in_bytes };
    uint8_t * out[2] = { base + 2 * L->in_bytes, base + 2 * L->in_bytes + L->o_bytes };

    const uint32_t nq = q->ne[1], nkv = k->ne[1], DK = k->ne[0], DV = v->ne[0];
    const uint32_t n_loads = mask ? 4 : 3;
    const uint32_t dv_zero = ((DV + 63) / 64) * 64;

    nvs_fa_res_load(dma_q, factx, L, p0, in[0]);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t i = p - p0;
        // queue order: write-back of the problem before last (when i >= 2), then this problem's inputs
        if (i >= 2) {
            dma_queue_pop(dma_q);
        }
        for (uint32_t j = 0; j < n_loads; ++j) {
            dma_queue_pop(dma_q);
        }
        if (p + 1 < p1) {
            nvs_fa_res_load(dma_q, factx, L, p + 1, in[(i + 1) & 1]);
        }
        uint8_t *       b  = in[i & 1];
        uint8_t *       o  = out[i & 1];
        uint8_t *       qb = b + L->off_q;
        const uint8_t * kb = b + L->off_k;
        const uint8_t * vb = b + L->off_v;
        const uint8_t * mb = b + L->off_m;

        for (uint32_t r = 0; r < nq; r += 4) {
            const uint32_t G_local = MIN(4u, nq - r);
            uint8_t *      q_ptrs[4];
            float *        vkq[4];
            const __fp16 * m_rows[4];
            float          M[4], S[4], ms[4];
            HVX_Vector     P[4];
            for (uint32_t g = 0; g < G_local; ++g) {
                q_ptrs[g] = qb + (size_t) (r + g) * L->q_row;
                if (factx->q_prep_fn) {
                    factx->q_prep_fn(q_ptrs[g], DK, factx->scale);
                }
                vkq[g] = (float *) (o + (size_t) (r + g) * L->o_row);
                fa_hvx_zero_acc(vkq[g], dv_zero);
                M[g] = HTP_FA_M_INITIAL_VAL;
                S[g] = 0.0f;
            }
            for (uint32_t ic = 0; ic < nkv; ic += FLASH_ATTN_BLOCK_SIZE) {
                const uint32_t bs = MIN((uint32_t) FLASH_ATTN_BLOCK_SIZE, nkv - ic);
                for (uint32_t g = 0; g < G_local; ++g) {
                    m_rows[g] = mask ? (const __fp16 *) (mb + (size_t) (r + g) * L->m_row) + ic : NULL;
                }
                nvs_fa_res_rows(factx, q_ptrs, kb + (size_t) ic * L->k_row, L->k_row, m_rows, G_local, bs, M, S, P, ms);
                fa_hvx_pv_accum_group(vkq, vb + (size_t) ic * L->v_row, L->v_row, P, ms, G_local, bs, DV);
            }
            for (uint32_t g = 0; g < G_local; ++g) {
                const float so = S[g] == 0.0f ? 0.0f : 1.0f / S[g];
                if (dst->type == HTP_TYPE_F32) {
                    fa_hvx_finalize_dealt_row_f32(vkq[g], vkq[g], DV, so);
                } else {
                    fa_hvx_finalize_dealt_row_f16(vkq[g], vkq[g], DV, so);  // converted to 16 bits in place, in the first half of the row
                }
            }
        }
        const uint32_t iq2 = p % q->ne[2], iq3 = p / q->ne[2];
        dma_queue_push(dma_q, dma_make_data(dst->data + iq2 * dst->nb[1] + iq3 * dst->nb[3], o), dst->nb[2], L->o_row,
                       (size_t) DV * (dst->type == HTP_TYPE_F32 ? 4 : 2), nq);
    }
    dma_queue_flush(dma_q);
}

