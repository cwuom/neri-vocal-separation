// nvs: on-chip memory layout of the whole-problem kernel; the phone side uses the same code when it picks a kernel.
// Each thread has two input buffers (queries, keys, values, mask) prefetched in turn, and two output buffers written back in turn
struct nvs_fa_res_layout {
    size_t q_row, k_row, v_row, m_row, o_row;  // bytes each row takes in on-chip memory
    size_t q_bytes, k_bytes, v_bytes, m_bytes; // bytes actually copied per row
    size_t off_q, off_k, off_v, off_m;         // offsets within one input buffer
    size_t in_bytes, o_bytes, per_thread;
};

static inline void nvs_fa_res_layout_build(struct nvs_fa_res_layout * L, uint32_t q_es, uint32_t DK, uint32_t DV,
                                           uint32_t nq, uint32_t nkv, bool has_mask) {
    const uint32_t nkv_pad = hex_round_up(nkv, 32);   // the scoring function reads 32 key rows at once; pad so it stays inside the buffer
    L->q_bytes    = (size_t) DK * q_es;
    L->k_bytes    = (size_t) DK * 2;
    L->v_bytes    = (size_t) DV * 2;
    L->m_bytes    = has_mask ? (size_t) nkv * 2 : 0;
    L->q_row      = hex_round_up(L->q_bytes, 128);
    L->k_row      = hex_round_up(L->k_bytes, 128);
    L->v_row      = hex_round_up(L->v_bytes, 128);
    L->m_row      = has_mask ? hex_round_up(L->m_bytes, 128) : 0;
    L->o_row      = hex_round_up(DV * 4, 256);
    L->off_q      = 0;
    L->off_k      = L->off_q + (size_t) nq * L->q_row;
    L->off_v      = L->off_k + (size_t) nkv_pad * L->k_row;
    L->off_m      = L->off_v + (size_t) nkv_pad * L->v_row;
    L->in_bytes   = hex_round_up(L->off_m + (size_t) nq * L->m_row, 256);
    L->o_bytes    = hex_round_up((size_t) nq * L->o_row, 256);
    L->per_thread = 2 * L->in_bytes + 2 * L->o_bytes;
}

