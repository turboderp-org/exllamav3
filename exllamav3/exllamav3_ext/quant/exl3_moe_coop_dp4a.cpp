// Host dispatch for runtime-compiled (NVRTC) 4-tile-per-warp FP32-exact dp4a MoE kernels
// (mul1 codebook, K in {1, 1.5, 2, 2.5, 3, 3.5, 4}; CUDA only).

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "../rtc_kernel.h"
#include "exl3_devctx.cuh"
#include "bits_k.cuh"
#include "exl3_moe_coop_dp4a.cuh"

static int _exl3_moe_dp4a_mode = -1;

bool exl3_moe_coop_dp4a_enabled()
{
    if (_exl3_moe_dp4a_mode < 0)
    {
        const char* e = std::getenv("EXL3_MOE_DP4A");
        _exl3_moe_dp4a_mode = e ? atoi(e) : 1;
    }
    return _exl3_moe_dp4a_mode != 0;
}

namespace {

constexpr int DP4A_WARPS = 8;
constexpr int DP4A_THREADS = DP4A_WARPS * 32;  // 256
constexpr int DP4A_MAX_STAGE_F32 = 8192;       // max floats staged in sh_A (32 KB)
constexpr int DP4A_ROWS = 8;

int dp4a_twords(int K, bool half_k)
{
    return half_k ? 4 * (2 * K + 1) : 8 * K;
}

int dp4a_smem_stage_bytes(int K, bool half_k)
{
    return half_k ? DP4A_WARPS * 4 * dp4a_twords(K, half_k) * 4 : 0;
}

int dp4a_smem_red_bytes(bool bsz1)
{
    return DP4A_WARPS * (bsz1 ? 1 : DP4A_ROWS) * 64 * 4;
}

constexpr int dp4a_smem_part_bytes()
{
    return DP4A_WARPS * 128 * 4;  // 4 KB
}

int dp4a_smem_a_bytes(int K, bool half_k, bool bsz1, int Hi)
{
    const int a_bytes = (bsz1 && Hi <= DP4A_MAX_STAGE_F32) ? Hi * 4 : (bsz1 ? Hi * 2 : 0);
    return a_bytes + dp4a_smem_red_bytes(bsz1) + dp4a_smem_stage_bytes(K, half_k);
}

int dp4a_smem_b_bytes(int K, bool half_k, bool bsz1, int I)
{
    const int a_bytes = (bsz1 && I <= DP4A_MAX_STAGE_F32) ? I * 4 : 0;
    return a_bytes + dp4a_smem_red_bytes(bsz1) + dp4a_smem_stage_bytes(K, half_k) + dp4a_smem_part_bytes();
}

bool pick_dp4a_wide(int base_128, bool bsz1, int device, int wide_override)
{
    if (wide_override >= 0) return wide_override != 0;
    if (!bsz1) return false;
    const int cc = DevCtx::instance().get_cc(device);
    const int sms = DevCtx::instance().get_num_sms(device);
    return (cc < CC_ADA) && (base_128 >= 2 * sms);
}

std::shared_ptr<RTCKernel> get_dp4a_kernel_rtc(
    int device, int kind, const char* entry, int bits, bool half_k, bool wide, bool bsz1)
{
    char key[96];
    snprintf(key, sizeof(key), "%s_k%d_h%d_w%d_b%d",
             entry, bits, half_k ? 1 : 0, wide ? 1 : 0, bsz1 ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND", std::to_string(kind)},
        {"K_BITS",      std::to_string(bits)},
        {"K_HALF",      half_k ? "1" : "0"},
        {"K_WIDE",      wide ? "1" : "0"},
        {"K_BSZ1",      bsz1 ? "1" : "0"},
    };

    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_moe_coop.cuh"},
        entry,
        defs,
        {},
        DP4A_THREADS, 1, 1,
        0
    );
}

}  // namespace

MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_a(
    float K_gu, int cb, int Hi, int I, int slots, bool bsz1, int device, int wide_override)
{
    if (!exl3_moe_coop_dp4a_enabled() || cb != 2) return { nullptr, 0, 0, 0 };
    const BitsK bk = bits_from_K(K_gu);
    if (bk.half) { if (bk.bits < 1 || bk.bits > 3) return { nullptr, 0, 0, 0 }; }
    else         { if (bk.bits < 1 || bk.bits > 4) return { nullptr, 0, 0, 0 }; }

    const int smem = dp4a_smem_a_bytes(bk.bits, bk.half, bsz1, Hi);
    if (smem > 98 * 1024) return { nullptr, 0, 0, 0 };

    const bool wide = pick_dp4a_wide(slots * 2 * (I / 128), bsz1, device, wide_override);
    const int tcols = wide ? 128 : 64;
    auto fn = get_dp4a_kernel_rtc(device, 4, "exl3_moe_coop_dp4a_a_rtc", bk.bits, bk.half, wide, bsz1);
    return { std::move(fn), smem, tcols, DP4A_THREADS };
}

MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_b(
    float K_d, int cb, int I, int Ho, int slots, bool bsz1, int device, int wide_override)
{
    if (!exl3_moe_coop_dp4a_enabled() || cb != 2) return { nullptr, 0, 0, 0 };
    const BitsK bk = bits_from_K(K_d);
    if (bk.half) { if (bk.bits < 1 || bk.bits > 3) return { nullptr, 0, 0, 0 }; }
    else         { if (bk.bits < 1 || bk.bits > 4) return { nullptr, 0, 0, 0 }; }

    const int smem = dp4a_smem_b_bytes(bk.bits, bk.half, bsz1, I);
    if (smem > 98 * 1024) return { nullptr, 0, 0, 0 };

    const bool wide = pick_dp4a_wide(slots * (Ho / 128), bsz1, device, wide_override);
    const int tcols = wide ? 128 : 64;
    auto fn = get_dp4a_kernel_rtc(device, 5, "exl3_moe_coop_dp4a_b_rtc", bk.bits, bk.half, wide, bsz1);
    return { std::move(fn), smem, tcols, DP4A_THREADS };
}
