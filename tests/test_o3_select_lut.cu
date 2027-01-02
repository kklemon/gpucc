// Exhaustive GPU differential verification of O3C constant-memory LUTs
// (`sel_op_effects_fast` / `c_sel_eff` / `c_sel_props`) against the baseline
// `sel_op_effects` and opcode predicate helpers across all 256 IrOpcode values
// and operand edge cases.
//
// Build & run (standalone, without touching CMakeLists.txt):
//   nvcc -O2 -std=c++17 -arch=sm_86 -Isrc tests/test_o3_select_lut.cu -o /tmp/o3c_test_lut
//   /usr/local/bin/gpucc-gpu-lock /tmp/o3c_test_lut && rm -f /tmp/o3c_test_lut

#include "backend/ir/ir_opt_o3_select.cu"
#include <cstdio>

namespace {

struct LutTestResult {
    uint32_t mismatches;
    uint32_t first_op;
    uint32_t first_kind; // 1=eff, 2=ctrl, 3=gpld, 4=anyld, 5=anyst, 6=zext, 7=lo32, 8=comm/inpl
    uint32_t first_case;
};

__global__ void k_verify_o3_select_luts(LutTestResult* out) {
    uint32_t op_u = blockIdx.x * blockDim.x + threadIdx.x;
    if (op_u >= 256u) return;
    uint8_t op = (uint8_t)op_u;

    auto fail = [&](uint32_t kind, uint32_t cid) {
        if (atomicAdd(&out->mismatches, 1u) == 0u) {
            out->first_op = op_u;
            out->first_kind = kind;
            out->first_case = cid;
        }
    };

    // 1. Exhaustive sel_op_effects_fast vs baseline sel_op_effects across operand edge cases
    const uint8_t r1_vals[5]  = {0u, 1u, 4u, 15u, 255u};
    const uint8_t r2_vals[6]  = {0u, 1u, 5u, 15u, 255u, 2u};
    const uint32_t aux_vals[4] = {0u, 3u, 16u, 32u};
    const uint64_t imm_vals[3] = {0ULL, 1ULL, 0x100000001ULL};

    uint32_t cid = 0u;
    for (int i1 = 0; i1 < 5; i1++) {
        for (int i2 = 0; i2 < 6; i2++) {
            for (int ia = 0; ia < 4; ia++) {
                for (int im = 0; im < 3; im++) {
                    IrOp o{};
                    o.op    = op;
                    o.r1    = r1_vals[i1];
                    o.r2    = r2_vals[i2];
                    o.flags = 0u;
                    o.aux   = aux_vals[ia];
                    o.imm   = imm_vals[im];

                    SelOpEff ref = sel_op_effects(o);
                    SelOpEff got = sel_op_effects_fast(o);
                    if (ref.gu != got.gu || ref.gd != got.gd ||
                        ref.xu != got.xu || ref.xd != got.xd ||
                        ref.fl != got.fl) {
                        fail(1u, cid);
                        return;
                    }

                    // Also check is_zext32_fast vs is_zext32_producer
                    if (is_zext32_fast(o) != is_zext32_producer(o)) {
                        fail(6u, cid);
                        return;
                    }

                    // Also check op_reads_lo32_only_fast vs post_ra_op_reads_lo32_only
                    if (ia == 0 && im == 0) {
                        for (uint8_t rg = 0u; rg < 16u; rg++) {
                            if (op_reads_lo32_only_fast(o, rg) != post_ra_op_reads_lo32_only(o, rg)) {
                                fail(7u, (cid << 4) | rg);
                                return;
                            }
                        }
                    }
                    cid++;
                }
            }
        }
    }

    // 2. Static property LUT checks
    if (is_ctrl_flow_fast(op) != post_ra_is_ctrl_flow(op)) fail(2u, 0u);

    uint8_t w_ref = 0u, w_got = 0u;
    bool b_ref = is_gp_load_op(op, w_ref);
    bool b_got = is_gp_load_fast(op, w_got);
    if (b_ref != b_got || (b_ref && w_ref != w_got)) fail(3u, 0u);

    bool x_ref = false, x_got = false;
    b_ref = is_any_mem_load(op, w_ref, x_ref);
    b_got = is_any_load_fast(op, w_got, x_got);
    if (b_ref != b_got || (b_ref && (w_ref != w_got || x_ref != x_got))) fail(4u, 0u);

    b_ref = is_any_mem_store(op, w_ref, x_ref);
    b_got = is_any_store_fast(op, w_got, x_got);
    if (b_ref != b_got || (b_ref && (w_ref != w_got || x_ref != x_got))) fail(5u, 0u);

    uint16_t p = c_sel_props.t[op];
    if (((p & SP_COMM64) != 0u) != post_ra_is_comm_gp64(op)) fail(8u, 1u);
    if (((p & SP_COMM32) != 0u) != post_ra_is_comm_gp32(op)) fail(8u, 2u);
    if (((p & SP_INPL64) != 0u) != post_ra_is_inplace_gp64(op)) fail(8u, 3u);
    if (((p & SP_INPL32) != 0u) != post_ra_is_inplace_gp32(op)) fail(8u, 4u);
}

} // namespace

int main() {
    LutTestResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(LutTestResult)));
    CUDA_CHECK(cudaMemset(d_res, 0, sizeof(LutTestResult)));

    k_verify_o3_select_luts<<<1, 256>>>(d_res);
    CUDA_CHECK(cudaDeviceSynchronize());

    LutTestResult h{};
    CUDA_CHECK(cudaMemcpy(&h, d_res, sizeof(LutTestResult), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_res));

    if (h.mismatches != 0u) {
        fprintf(stderr, "FAIL: O3C LUT mismatch! count=%u first_op=%u kind=%u case=%u\n",
                h.mismatches, h.first_op, h.first_kind, h.first_case);
        return 1;
    }
    printf("PASS: all 256 IrOpcode x 360 operand combinations + static property LUTs match 100%%!\n");
    return 0;
}
