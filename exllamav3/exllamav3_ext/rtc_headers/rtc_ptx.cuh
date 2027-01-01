#pragma once

// Portable bit/byte/warp/tensor/barrier primitives for NVRTC (CUDA sm_75+) and hipRTC (ROCm).
// Self-contained: zero <cuda/atomic> or system headers.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"

// ---- Bit & byte manipulation ---------------------------------------------------------------

// Byte permute with CUDA __byte_perm(lo, hi, sel) semantics:
// nibbles 0..3 select bytes 0..3 of lo, nibbles 4..7 select bytes 0..3 of hi.
RTC_INLINE u32 rtc_byte_perm(u32 lo, u32 hi, u32 sel)
{
#if RTC_ROCM
    // CUDA __byte_perm packs 4 byte-selectors in 4 nibbles (0..3 -> lo, 4..7 -> hi).
    // AMD v_perm_b32(src0=hi, src1=lo, sel) packs them in 4 bytes (0..3 -> src1=lo, 4..7 -> src0=hi).
    u32 amd_sel = (sel & 0x000fu)
                | ((sel & 0x00f0u) << 4)
                | ((sel & 0x0f00u) << 8)
                | ((sel & 0xf000u) << 12);
    return __builtin_amdgcn_perm(hi, lo, amd_sel);
#else
    return __byte_perm(lo, hi, sel);
#endif
}

// (a & b) ^ c in one lop3.b32 on CUDA
RTC_INLINE u32 rtc_lop3_6a(u32 a, u32 b, u32 c)
{
#if RTC_ROCM
    return (a & b) ^ c;
#else
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

// Low 32 bits of (hi:lo) >> (n & 31)
RTC_INLINE u32 rtc_shf_r_wrap(u32 lo, u32 hi, u32 n)
{
#if RTC_ROCM
    u64 v = ((u64) hi << 32) | (u64) lo;
    return (u32) (v >> (n & 31u));
#else
    u32 r;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(n));
    return r;
#endif
}

RTC_INLINE u32 rtc_funnelshift_r(u32 lo, u32 hi, u32 n)
{
#if RTC_ROCM
    return rtc_shf_r_wrap(lo, hi, n);
#else
    return __funnelshift_r(lo, hi, n);
#endif
}

RTC_INLINE u32 rtc_fshift(u32 b, u32 a, int shift)
{
    u64 merged = ((u64) a << 32) | (u64) b;
    return (u32) (merged >> shift);
}

template <int POS>
RTC_INLINE u32 rtc_bfe16_const(u32 src)
{
#if RTC_ROCM
    return (src >> POS) & 0xffffu;
#else
    if constexpr (POS == 0) return src & 0xffffu;
    else if constexpr (POS == 16) return src >> 16;
    else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
    else
    {
        u32 dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
    }
#endif
}

#if RTC_ROCM
    #define RTC_FSHF_IMM(dst, lo, hi, s) ((dst) = rtc_shf_r_wrap((lo), (hi), (s)))
    #define RTC_BFE16_IMM(dst, src, pos) ((dst) = ((src) >> (pos)) & 0xffffu)
#else
    #define RTC_FSHF_IMM(dst, lo, hi, s) asm("shf.r.wrap.b32 %0, %1, %2, " #s ";" : "=r"(dst) : "r"(lo), "r"(hi))
    #define RTC_BFE16_IMM(dst, src, pos) asm("bfe.u32 %0, %1, " #pos ", 16;" : "=r"(dst) : "r"(src))
#endif

// Streaming (evict-first) and L2-coherent (L1/L0-bypassing) global loads/stores
RTC_INLINE u32 rtc_ldcs_u32(const u32* ptr)
{
#if RTC_ROCM
    return __builtin_nontemporal_load(ptr);
#else
    u32 r;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE uint2 rtc_ldcs_u2(const uint2* ptr)
{
#if RTC_ROCM
    using u32x2 = u32 __attribute__((ext_vector_type(2)));
    u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(ptr));
    return uint2{v.x, v.y};
#else
    uint2 r;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE uint4 rtc_ldcs_u4(const uint4* ptr)
{
#if RTC_ROCM
    using u32x4 = u32 __attribute__((ext_vector_type(4)));
    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
    return uint4{v.x, v.y, v.z, v.w};
#else
    uint4 r;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE i32 rtc_ldcg_i32(const i32* ptr)
{
#if RTC_ROCM
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    i32 r;
    asm("ld.global.cg.s32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE float rtc_ldcg_f32(const float* ptr)
{
#if RTC_ROCM
    u32 u = __hip_atomic_load((const u32*) ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return __builtin_bit_cast(float, u);
#else
    float r;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE uint2 rtc_ldcg_u2(const uint2* ptr)
{
#if RTC_ROCM
    const u32* p = (const u32*) ptr;
    return uint2{
        __hip_atomic_load(p + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
        __hip_atomic_load(p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
    };
#else
    uint2 r;
    asm("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE uint4 rtc_ldcg_u4(const uint4* ptr)
{
#if RTC_ROCM
    const u32* p = (const u32*) ptr;
    return uint4{
        __hip_atomic_load(p + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
        __hip_atomic_load(p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
        __hip_atomic_load(p + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
        __hip_atomic_load(p + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
    };
#else
    uint4 r;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE float rtc_ldg_f32(const float* ptr)
{
#if RTC_ROCM
    // As constant memory, for a scalar load where the address is uniform
    return *(const __attribute__((address_space(4))) float*) ptr;
#else
    return __ldg(ptr);
#endif
}

RTC_INLINE rtc_half2 rtc_ldg_h2(const rtc_half2* ptr)
{
#if RTC_ROCM
    return *ptr;
#else
    return rtc_h2_from_u32(__ldg((const u32*) ptr));
#endif
}

RTC_INLINE float4 rtc_ldcg_f4(const float4* ptr)
{
#if RTC_ROCM
    const u32* p = (const u32*) ptr;
    return float4{
        __builtin_bit_cast(float, __hip_atomic_load(p + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)),
        __builtin_bit_cast(float, __hip_atomic_load(p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)),
        __builtin_bit_cast(float, __hip_atomic_load(p + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)),
        __builtin_bit_cast(float, __hip_atomic_load(p + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
    };
#else
    float4 r;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE void rtc_stcg_f4(float4* ptr, float4 v)
{
#if RTC_ROCM
    u32* p = (u32*) ptr;
    __hip_atomic_store(p + 0, __builtin_bit_cast(u32, v.x), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(p + 1, __builtin_bit_cast(u32, v.y), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(p + 2, __builtin_bit_cast(u32, v.z), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(p + 3, __builtin_bit_cast(u32, v.w), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}

RTC_INLINE float rtc_tanh_approx(float x)
{
#if RTC_ROCM
    float e = __expf(-2.0f * __builtin_fabsf(x));
    float y = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -y : y;
#else
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}

RTC_INLINE void rtc_syncwarp()
{
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
#else
    __syncwarp();
#endif
}

RTC_INLINE void rtc_threadfence()
{
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent");
#else
    __threadfence();
#endif
}

RTC_INLINE void rtc_threadfence_system()
{
    __threadfence_system();
}

// System-scope & uncached global memory ops (cross-GPU / host pinned memory)
RTC_INLINE void rtc_stg_wt_u32(u32* p, u32 v)
{
#if RTC_ROCM
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v));
#endif
}

RTC_INLINE u32 rtc_ldg_cv_u32(const u32* p)
{
#if RTC_ROCM
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    u32 v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

RTC_INLINE uint4 rtc_ldg_cv_u128(const uint4* p)
{
#if RTC_ROCM
    const u32* q = (const u32*) p;
    return uint4{
        rtc_ldg_cv_u32(q + 0),
        rtc_ldg_cv_u32(q + 1),
        rtc_ldg_cv_u32(q + 2),
        rtc_ldg_cv_u32(q + 3)
    };
#else
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

RTC_INLINE u32 rtc_ldg_acquire_sys_u32(const u32* p)
{
#if RTC_ROCM
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    u32 v;
    asm volatile("ld.global.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

RTC_INLINE u64 rtc_ldg_acquire_sys_u64(const u64* p)
{
#if RTC_ROCM
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    u64 v;
    asm volatile("ld.global.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#endif
}

RTC_INLINE void rtc_stg_release_sys_u32(u32* p, u32 v)
{
#if RTC_ROCM
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.global.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

RTC_INLINE void rtc_stg_release_sys_u64(u64* p, u64 v)
{
#if RTC_ROCM
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.global.release.sys.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#endif
}

RTC_INLINE u64 rtc_globaltimer_ns()
{
#if RTC_ROCM
    return (u64) wall_clock64() * 10ull;
#else
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

RTC_INLINE void rtc_nanosleep(u32 ns)
{
#if RTC_ROCM
    (void) ns;
    __builtin_amdgcn_s_sleep(1);
#else
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#endif
}

RTC_INLINE int rtc_popc(u32 x)
{
#if RTC_ROCM
    return __builtin_popcount(x);
#else
    return __popc(x);
#endif
}

RTC_INLINE int rtc_ffs(u32 x)
{
#if RTC_ROCM
    return __builtin_ffs((int) x);
#else
    return __ffs((int) x);
#endif
}

RTC_INLINE int rtc_nth_set_bit(u32 mask, int n)
{
    u32 m = mask;
    for (int k = 1; k < n; ++k) m &= (m - 1u);
    return rtc_ffs(m) - 1;
}

RTC_INLINE i32 rtc_atomic_add_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(ptr, val);
#endif
}

RTC_INLINE i32 rtc_atomic_add_acq_rel_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    i32 old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
#endif
}

RTC_INLINE i32 rtc_ld_relaxed_i32(const i32* ptr)
{
#if RTC_ROCM
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    i32 r;
    asm volatile("ld.global.relaxed.gpu.s32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
    return r;
#endif
}

RTC_INLINE i32 rtc_ld_acquire_i32(const i32* ptr)
{
#if RTC_ROCM
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    i32 r;
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];\n" : "=r"(r) : "l"(ptr) : "memory");
    return r;
#endif
}

RTC_INLINE void rtc_st_relaxed_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.global.relaxed.gpu.s32 [%0], %1;\n" :: "l"(ptr), "r"(val));
#endif
}

RTC_INLINE void rtc_st_release_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#endif
}

RTC_INLINE void rtc_atomic_add_f32(float* ptr, float val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    atomicAdd(ptr, val);
#endif
}

RTC_INLINE void rtc_atomic_add_u64(u64* ptr, u64 val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    atomicAdd((unsigned long long*) ptr, (unsigned long long) val);
#endif
}

RTC_INLINE void rtc_sh_atomic_add_u64(u64* ptr, u64 val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicAdd((unsigned long long*) ptr, (unsigned long long) val);
#endif
}

RTC_INLINE void rtc_sh_atomic_add_u32(u32* ptr, u32 val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicAdd(ptr, val);
#endif
}

RTC_INLINE void rtc_sh_atomic_add_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicAdd(ptr, val);
#endif
}

RTC_INLINE i32 rtc_sh_atomic_or_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_or(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    return atomicOr(ptr, val);
#endif
}

RTC_INLINE void rtc_sh_atomic_add_f32(float* ptr, float val)
{
#if RTC_ROCM
    __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicAdd(ptr, val);
#endif
}

RTC_INLINE i32 rtc_sh_atomic_min_i32(i32* ptr, i32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_min(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    return atomicMin(ptr, val);
#endif
}

RTC_INLINE u32 rtc_sh_atomic_max_u32(u32* ptr, u32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_max(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    return atomicMax(ptr, val);
#endif
}

RTC_INLINE u32 rtc_sh_atomic_min_u32(u32* ptr, u32 val)
{
#if RTC_ROCM
    return __hip_atomic_fetch_min(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    return atomicMin(ptr, val);
#endif
}

RTC_INLINE u32 rtc_brev(u32 v)
{
    return __brev(v);
}

RTC_INLINE u32 rtc_swap16(u32 v)
{
    return (v >> 16) | (v << 16);
}

RTC_INLINE i32 rtc_atomic_max_i32(i32* ptr, i32 val)
{
    return atomicMax(ptr, val);
}

RTC_INLINE float rtc_fdiv(float a, float b)
{
#if RTC_ROCM
    return a / b;
#else
    return __fdividef(a, b);
#endif
}

RTC_INLINE i32 rtc_float2int_rn(float x)
{
#if RTC_ROCM
    return (i32) __builtin_rintf(x);
#else
    return __float2int_rn(x);
#endif
}

RTC_INLINE i32 rtc_float2int_rd(float x)
{
#if RTC_ROCM
    return (i32) __builtin_floorf(x);
#else
    return __float2int_rd(x);
#endif
}

// Non-contracted fp32 multiply (prevents FMA contraction across callers under -ffp-contract=fast)
RTC_INLINE float rtc_fmul_rn(float a, float b)
{
#if RTC_ROCM
    float r = a * b;
    asm("" : "+v"(r));
    return r;
#else
    return __fmul_rn(a, b);
#endif
}

RTC_INLINE float rtc_sqrtf(float x)
{
#if RTC_ROCM
    return __builtin_sqrtf(x);
#else
    return sqrtf(x);
#endif
}

RTC_INLINE float rtc_cbrtf(float x)
{
#if RTC_ROCM
    float ax = rtc_fabsf(x);
    if (ax == 0.0f) return x;
    float y = __builtin_amdgcn_exp2f(__builtin_amdgcn_logf(ax) * (1.0f / 3.0f));
    y = (2.0f * y + ax / (y * y)) * (1.0f / 3.0f);
    y = (2.0f * y + ax / (y * y)) * (1.0f / 3.0f);
    return x < 0.0f ? -y : y;
#else
    return cbrtf(x);
#endif
}

// Accurate sin/cos for arbitrary fp32 angles (two-part 2*pi reduction before __sincosf)
RTC_INLINE void rtc_sincos_accurate(float x, float* s, float* c)
{
#if RTC_ROCM
    const float k = __builtin_rintf(x * 0.15915494309189535f);
#else
    const float k = rintf(x * 0.15915494309189535f);
#endif
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    __sincosf(r, s, c);
}

// Unsigned 4x8-bit dot-product accumulate: sum_i (u8(a[i]) * u8(b[i])) + c
RTC_INLINE u32 rtc_dp4a_uu(u32 a, u32 b, u32 c)
{
#if RTC_ROCM
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_udot4))
        return __builtin_amdgcn_udot4(a, b, c, false);
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_sudot4))
        return (u32) __builtin_amdgcn_sudot4(false, (int) a, false, (int) b, (int) c, false);
    u32 d = c;
    RTC_UNROLL for (int i = 0; i < 4; ++i)
        d += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    return d;
#else
    u32 r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

// Unsigned-by-signed 4x8-bit dot-product accumulate: sum_i (u8(a[i]) * i8(b[i])) + c
RTC_INLINE i32 rtc_dp4a_us(u32 a, u32 b, i32 c)
{
#if RTC_ROCM
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_sudot4))
        return __builtin_amdgcn_sudot4(false, (int) a, true, (int) b, c, false);
    i32 d = c;
    RTC_UNROLL for (int i = 0; i < 4; ++i)
        d += (i32) ((a >> (8 * i)) & 0xffu) * (i32) (i8) (b >> (8 * i));
    return d;
#else
    i32 r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

// Fast base-2 exponential
RTC_INLINE float rtc_ex2(float x)
{
#if RTC_ROCM
    return __builtin_amdgcn_exp2f(x);
#else
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}

// ---- Warp-level primitives (wave32 on both CUDA and RDNA) ----------------------------------

#if RTC_ROCM

#define RTC_DPP_ROW_SHL(n) (0x100 + (n))
#define RTC_DPP_QUAD_XOR1  0xB1
#define RTC_DPP_QUAD_XOR2  0x4E
#define RTC_DPP_ROW_XMASK(n) (0x160 + (n))

// Move between the lanes of each half of the warp
template <int CTRL, typename T>
RTC_INLINE T rtc_dpp(T v)
{
    // A shift leaves lanes without a source, which read 0
    if constexpr (CTRL >= RTC_DPP_ROW_SHL(0) && CTRL < RTC_DPP_ROW_XMASK(0))
        return __builtin_bit_cast(T, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xf, 0xf, false));
    else
        return __builtin_bit_cast(T, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xf, 0xf, false));
}

// Exchange the halves of the warp
template <typename T>
RTC_INLINE T rtc_permlanex16(T v)
{
    return __builtin_bit_cast(T, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(u32, v), 0x76543210u, 0xfedcba98u, false, false));
}

#endif

template <typename T>
RTC_INLINE T rtc_shfl_xor(T v, int lane_mask)
{
#if RTC_ROCM
    // __shfl_xor goes through the LDS hardware. A distance known at compile time (also from an unrolled loop) is a move
    // between registers
    if constexpr (sizeof(T) == 4)
    {
        if (__builtin_constant_p(lane_mask))
        {
            switch (lane_mask)
            {
                case 1: return rtc_dpp<RTC_DPP_QUAD_XOR1>(v);
                case 2: return rtc_dpp<RTC_DPP_QUAD_XOR2>(v);
                case 4: return rtc_dpp<RTC_DPP_ROW_XMASK(4)>(v);
                case 8: return rtc_dpp<RTC_DPP_ROW_XMASK(8)>(v);
                case 16: return rtc_permlanex16(v);
            }
        }
    }
    return __shfl_xor(v, lane_mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, lane_mask);
#endif
}

template <typename T>
RTC_INLINE T rtc_shfl(T v, int src_lane)
{
#if RTC_ROCM
    return __shfl(v, src_lane);
#else
    return __shfl_sync(0xffffffffu, v, src_lane);
#endif
}

template <typename T>
RTC_INLINE T rtc_shfl_down(T v, int delta)
{
#if RTC_ROCM
    return __shfl_down(v, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

template <typename T>
RTC_INLINE T rtc_shfl_up(T v, int delta)
{
#if RTC_ROCM
    return __shfl_up(v, delta, 32);
#else
    return __shfl_up_sync(0xffffffffu, v, delta);
#endif
}

RTC_INLINE u32 rtc_ballot(bool pred)
{
#if RTC_ROCM
    return __builtin_amdgcn_ballot_w32(pred);
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

RTC_INLINE u32 rtc_reduce_min_u32(u32 value)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    return __reduce_min_sync(0xffffffffu, value);
#else
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        u32 other = rtc_shfl_xor(value, offset);
        value = other < value ? other : value;
    }
    return value;
#endif
}

RTC_INLINE u32 rtc_reduce_max_u32(u32 value)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    return __reduce_max_sync(0xffffffffu, value);
#else
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        u32 other = rtc_shfl_xor(value, offset);
        value = other > value ? other : value;
    }
    return value;
#endif
}

struct RtcValIdx
{
    float val;
    int idx;
};

RTC_INLINE RtcValIdx rtc_warp_reduce_argmax(RtcValIdx v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other_val = rtc_shfl_down(v.val, offset);
        int other_idx = rtc_shfl_down(v.idx, offset);
        if (other_val > v.val)
        {
            v.val = other_val;
            v.idx = other_idx;
        }
    }
    return v;
}

RTC_INLINE RtcValIdx rtc_block_reduce_argmax(RtcValIdx v, int num_threads)
{
    __shared__ RtcValIdx shared[32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    v = rtc_warp_reduce_argmax(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    int max_warp_id = num_threads >> 5;
    if (warp_id == 0)
    {
        v = lane_id < max_warp_id ? shared[lane_id] : RtcValIdx{-RTC_INF, 0};
        v = rtc_warp_reduce_argmax(v);
    }
    __syncthreads();
    return v;
}

RTC_INLINE float rtc_warp_reduce_max_f(float v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other = rtc_shfl_down(v, offset);
        v = rtc_fmaxf(v, other);
    }
    return v;
}

RTC_INLINE float rtc_warp_reduce_sum_f(float v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        v += rtc_shfl_down(v, offset);
    return v;
}

RTC_INLINE float rtc_warp_reduce_sum_first_k(float v, int K)
{
    int lane_id = (int) threadIdx.x & 31;
    if (lane_id >= K) v = 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        v += rtc_shfl_down(v, offset);
    return rtc_shfl(v, 0);
}

RTC_INLINE float rtc_warp_reduce_sum_last_k(float v, int K)
{
    int lane_id = (int) threadIdx.x & 31;
    if (lane_id < (32 - K)) v = 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        v += rtc_shfl_down(v, offset);
    return rtc_shfl(v, 0);
}

RTC_INLINE rtc_half rtc_warp_reduce_max_h(rtc_half v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        u32 other_raw = rtc_shfl_down((u32) v.raw, offset);
        v = rtc_h_max(v, rtc_h_from_u16((u16) other_raw));
    }
    return v;
}

RTC_INLINE float rtc_block_reduce_sum_f(float v, int num_threads)
{
    __shared__ float shared[32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    v = rtc_warp_reduce_sum_f(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    int max_warp_id = num_threads >> 5;
    if (warp_id == 0)
    {
        v = lane_id < max_warp_id ? shared[lane_id] : 0.0f;
        v = rtc_warp_reduce_sum_f(v);
    }
    __syncthreads();
    return v;
}

RTC_INLINE float rtc_block_reduce_sum_broadcast_f(float v, int num_threads)
{
    __shared__ float shared[32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    v = rtc_warp_reduce_sum_f(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    int max_warp_id = num_threads >> 5;
    if (warp_id == 0)
    {
        v = lane_id < max_warp_id ? shared[lane_id] : 0.0f;
        v = rtc_warp_reduce_sum_f(v);
        if (lane_id == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

// ---- Global memory async copy & device barriers --------------------------------------------

RTC_INLINE void rtc_cp_async_16(void* smem_ptr, const void* glob_ptr)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    u32 smem_addr = (u32) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = *(const uint4*) glob_ptr;
#endif
}

RTC_INLINE void rtc_cp_async_commit()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
RTC_INLINE void rtc_cp_async_wait()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

RTC_INLINE void rtc_barrier_acquire(int* lock, int stage)
{
#if RTC_ROCM
    if (threadIdx.x == 0)
    {
        while (__hip_atomic_load(lock, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != stage)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    if (threadIdx.x == 0)
    {
        int state = -1;
        do
        {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
        }
        while (state != stage);
    }
    __syncthreads();
#endif
}

RTC_INLINE void rtc_barrier_release(int* lock, int val, bool reset)
{
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
    {
        if (reset)
        {
            __hip_atomic_store(lock, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            return;
        }
        __hip_atomic_fetch_add(lock, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    __syncthreads();
    if (threadIdx.x == 0)
    {
        if (reset)
        {
            *lock = 0;
            return;
        }
        asm volatile("fence.acq_rel.gpu;\n");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(lock), "r"(val));
    }
#endif
}

// Self-resetting 1-word sense-reversing whole-grid barrier (zero <cooperative_groups.h>).
// Works for 1D, 2D, and 3D grids. Barrier word must be initialized to 0 once before first use;
// safe across odd or even sync counts and varying grid dimensions between launches.
RTC_INLINE void rtc_grid_sync(u32* barrier)
{
    const u32 nblocks = (u32) gridDim.x * (u32) gridDim.y * (u32) gridDim.z;
    if (nblocks <= 1u)
    {
        __syncthreads();
        return;
    }
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    __syncthreads();
    if (threadIdx.x == 0)
    {
        const bool is_zero = (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0);
        const u32 nb = is_zero
            ? (0x80000000u - (nblocks - 1u))
            : 1u;
#if RTC_ROCM
        u32 old = __hip_atomic_fetch_add(barrier, nb, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        u32 old_sense = old & 0x80000000u;
        while ((__hip_atomic_load(barrier, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == old_sense)
            __builtin_amdgcn_s_sleep(1);
#else
        u32 old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                     : "=r"(old) : "l"(barrier), "r"(nb) : "memory");
        u32 old_sense = old & 0x80000000u;
        u32 cur;
        do
        {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n"
                         : "=r"(cur) : "l"(barrier) : "memory");
        }
        while ((cur & 0x80000000u) == old_sense);
#endif
    }
    __syncthreads();
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
}

// Inter-block group barrier (counter + sense pair per group_id; zero <cuda/atomic>).
RTC_INLINE void rtc_group_barrier(int group_id, int group_size, int* barrier_counters_sense)
{
    if (group_size <= 1)
    {
        __syncthreads();
        return;
    }
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int* counter = barrier_counters_sense + group_id * 2;
        int* sense   = barrier_counters_sense + group_id * 2 + 1;
#if RTC_ROCM
        int old_sense = __hip_atomic_load(sense, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        int old = __hip_atomic_fetch_add(counter, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == group_size - 1)
        {
            __hip_atomic_store(counter, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(sense, 1 - old_sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        else
        {
            while (__hip_atomic_load(sense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == old_sense)
                __builtin_amdgcn_s_sleep(1);
        }
#else
        int old_sense;
        asm volatile("ld.global.relaxed.gpu.s32 %0, [%1];\n" : "=r"(old_sense) : "l"(sense));
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(counter) : "memory");
        if (old == group_size - 1)
        {
            asm volatile("st.global.relaxed.gpu.s32 [%0], 0;\n" :: "l"(counter));
            asm volatile("st.global.release.gpu.s32 [%0], %1;\n" :: "l"(sense), "r"(1 - old_sense) : "memory");
        }
        else
        {
            int cur;
            do
            {
                asm volatile("ld.global.acquire.gpu.s32 %0, [%1];\n" : "=r"(cur) : "l"(sense) : "memory");
                if (cur == old_sense) asm volatile("nanosleep.u32 32;\n");
            }
            while (cur == old_sense);
        }
#endif
    }
    __syncthreads();
#if RTC_ROCM
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
}

// ---- CUDA Tensor-Core MMA & ldmatrix (sm_75 fallback via 2x m16n8k8, sm_80+ native m16n8k16)

#if !RTC_ROCM

RTC_INLINE void rtc_ldsm4_raw(u32 (&a)[4], const void* smem_ptr)
{
    u32 smem = (u32) __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem)
    );
}

RTC_INLINE void rtc_mma_m16n8k16_f32(float (&c)[4], const u32 (&a)[4], const u32 (&b)[2])
{
#if RTC_SM75
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

RTC_INLINE void rtc_mma_m16n8k16_f16(u32 (&c)[2], const u32 (&a)[4], const u32 (&b)[2])
{
#if RTC_SM75
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

#endif
