#pragma once

// Shared ABI-safe POD parameter block for exl3_moe_coop_fp32_{a,b}_rtc kernels.
// Included by both host quant/exl3_gemv_fp32.cpp and device rtc_kernels/exl3_gemv_fp32.cuh.
// Uses only fixed-size pointer/int/float fields (8-byte fields first, then 4-byte fields)
// so struct layout is identical across GCC, Clang, MSVC, and NVRTC without system headers.

struct MoeCoopFp32Args
{
    const void* x;
    const long long* sel;
    const void* rw;
    const long long* g_trellis;
    const long long* g_suh;
    const long long* g_svh;
    const long long* u_trellis;
    const long long* u_suh;
    const long long* u_svh;
    const long long* d_trellis;
    const long long* d_suh;
    const long long* d_svh;
    const long long* g_bias;
    const long long* u_bias;
    const long long* d_bias;
    void* act_out;
    float* out;
    int H;
    int Hi;
    int I;
    int Ho;
    int H_out;
    int min_expert;
    int max_expert;
    int act;
    int gated;
    float act_limit;
    float act_limit2;
};
