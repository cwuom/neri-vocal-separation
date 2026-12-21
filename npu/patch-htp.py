# Patch the Hexagon backend of llama.cpp (NPU code + kernel selection on the phone side). Run once on a clean tree. Usage: python3 -I npu/patch-htp.py <source dir> <npu dir>
# Changes: small attention problems such as band attention stay whole in on-chip memory (npu/fa-resident.inc); optionally pad 52 query rows to one block of 64
import pathlib, sys

src, npu = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
H = src / "ggml/src/ggml-hexagon"


def edit(path, old, new, count=1):
    s = path.read_text()
    if s.count(old) != count:
        sys.exit(f"{path.name}: found {s.count(old)} places, expected {count}: {old[:60]!r}")
    path.write_text(s.replace(old, new))


h = H / "htp/flash-attn-ops.h"
edit(h, "    HTP_FA_FLAG_BIAS_F32     = (1u << 5), // indexed-bias table is F32 (otherwise F16)\n",
     "    HTP_FA_FLAG_BIAS_F32     = (1u << 5), // indexed-bias table is F32 (otherwise F16)\n"
     "    HTP_FA_FLAG_NVS_RESIDENT = (1u << 6), // nvs: vector kernel that keeps small problems whole in on-chip memory (nvs_fa_res_thread)\n")
edit(h, "#define FA_MIN_KV_BLOCKS 3\n", (npu / "fa-resident-layout.inc").read_text() + "#define FA_MIN_KV_BLOCKS 3\n")

c = H / "htp/flash-attn-ops.c"
edit(c, "int op_flash_attn_ext(struct htp_ops_context * octx) {\n",
     (npu / "fa-resident.inc").read_text() + "int op_flash_attn_ext(struct htp_ops_context * octx) {\n")
edit(c, "    const uint32_t n_head = q->ne[2];\n\n    factx.ddr = (struct hvx_fa_ddr_spad *)", """    if (kparams->flags & HTP_FA_FLAG_NVS_RESIDENT) {
        struct nvs_fa_res_ctx rc;
        rc.factx = &factx;
        nvs_fa_res_layout_build(&rc.L, q->type == HTP_TYPE_F32 ? 4 : 2, k->ne[0], v->ne[0], q->ne[1], k->ne[1], mask != NULL);
        const uint32_t n_hvx_res = octx->n_hvx;
        if (rc.L.per_thread * n_hvx_res > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        rc.n_prob     = q->ne[2] * q->ne[3];
        rc.per_thread = (rc.n_prob + n_hvx_res - 1) / n_hvx_res;
        work_queue_run(octx->ctx->hvx_queue, nvs_fa_res_thread, &rc, n_hvx_res);
        return HTP_STATUS_OK;
    }

    const uint32_t n_head = q->ne[2];

    factx.ddr = (struct hvx_fa_ddr_spad *)""")

k = H / "htp-kparams.cpp"
# Kernel selection: problems with few keys take the whole-problem vector kernel. NVS_FA_RESIDENT=0 turns it off, NVS_FA_RES_KV sets the key limit (default 64: with 128 keys the matrix unit path was faster)
edit(k, "    if (htp_flash_attn_is_hmx_eligible(sess, q, k, v, sinks)) {\n", """    static const int nvs_res_on = [] { const char * e = getenv("NVS_FA_RESIDENT"); return e ? atoi(e) : 1; }();
    static const int nvs_res_kv = [] { const char * e = getenv("NVS_FA_RES_KV"); return e ? atoi(e) : 64; }();
    struct nvs_fa_res_layout nvs_L;
    nvs_fa_res_layout_build(&nvs_L, q->type == GGML_TYPE_F32 ? 4 : 2, DK, DV, neq1, nek1, mask != nullptr);
    const bool nvs_res = nvs_res_on > 0 && (int) nek1 <= nvs_res_kv && neq1 <= 128 && DK % 64 == 0 && DV % 64 == 0 &&
                         DK <= 128 && DV <= 128 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                         !sinks && !has_bias && max_bias == 0.0f && logit_softcap == 0.0f &&
                         mdev_count == 1 && (!mask || (mask->ne[0] >= nek1 && mask->ne[1] >= neq1)) &&
                         nvs_L.per_thread * n_hvx <= vtcm_size;

    if (!nvs_res && htp_flash_attn_is_hmx_eligible(sess, q, k, v, sinks)) {
""")
edit(k, """    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }

    return true;
}

static bool htp_kparams_solve_gated_delta_net(""", """    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }
    if (nvs_res) {
        kparams->flags     |= HTP_FA_FLAG_NVS_RESIDENT;
        kparams->vtcm_size  = nvs_L.per_thread * n_hvx;
    }

    return true;
}

static bool htp_kparams_solve_gated_delta_net(""")

# Matrix unit path: when the query count is not a multiple of 32, NVS_FA_BR_UP=1 pads the remainder to a full block (52 rows run as one block of 64, not 32 + 20)
edit(h, "    const size_t Br_max = qo_len >= br_unit ? hex_align_down(qo_len, br_unit) : br_unit;\n",
     """    size_t Br_max = qo_len >= br_unit ? hex_align_down(qo_len, br_unit) : br_unit;
#ifndef __hexagon__
    { const char * e = getenv("NVS_FA_BR_UP"); if (e && atoi(e) > 0 && qo_len % br_unit) Br_max = hex_align_up(qo_len, br_unit); }
#endif
""")
if (k.read_text().find("#include <cstdlib>") < 0):
    k.write_text("#include <cstdlib>\n" + k.read_text())
print("patched", src)
