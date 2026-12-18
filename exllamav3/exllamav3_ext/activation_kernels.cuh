
__device__ inline half2 clamp_half2_to_finite(half2 v)
{
    const half2 max_h2 = __float2half2_rn(65504.0f);
    const half2 min_h2 = __float2half2_rn(-65504.0f);
    return __hmax2(__hmin2(v, max_h2), min_h2);
}


__device__ __forceinline__ half _silu(half x)
{
    half one = __float2half(1.0f);
    half neg_x = __hneg(x);
    half e = hexp(neg_x);
    half sum = __hadd(one, e);
    half r = hrcp(sum);
    half result = __hmul(x, r);
    return result;
}


__device__ __forceinline__ half2 _silu(half2 x)
{
    half2 one = __float2half2_rn(1.0f);
    half2 neg_x = __hneg2(x);
    half2 e = h2exp(neg_x);
    half2 sum = __hadd2(one, e);
    half2 r = h2rcp(sum);
    half2 result = __hmul2(x, r);
    return result;
}


__device__ __forceinline__ float _silu(float x)
{
    float e     = __expf(-x);
    float recip = __fdividef(1.0f, 1.0f + e);
    return x * recip;
}


__device__ __forceinline__ half _gelu(half x)
{
    float xf = __half2float(x);
    const float c = 0.797884560803f;  // sqrt(2/Pi)
    float tanh_arg = c * (xf + 0.044715f * xf * xf * xf);
    xf = 0.5f * xf * (1.0 + tanh_opt(tanh_arg));
    return __float2half_rn(xf);
}


__device__ __forceinline__ float _gelu(float x)
{
    const float c = 0.797884560803f;  // sqrt(2/Pi)
    float tanh_arg = c * (x + 0.044715f * x * x * x);
    x = 0.5f * x * (1.0 + tanh_opt(tanh_arg));
    return x;
}


__device__ __forceinline__ half2 _gelu(half2 x)
{
    return __halves2half2(_gelu(__low2half(x)), _gelu(__high2half(x)));
}


__device__ __forceinline__ half _relu2(half x)
{
    float xf = __half2float(x);
    xf = fmaxf(0.0f, xf);
    xf = xf * xf;
    return __float2half_rn(xf);
}


__device__ __forceinline__ float _relu2(float x)
{
    x = fmaxf(0.0f, x);
    x = x * x;
    return x;
}


__device__ __forceinline__ half2 _relu2(half2 x)
{
    return __halves2half2(_relu2(__low2half(x)), _relu2(__high2half(x)));
}


__device__ __forceinline__ float _relu(float x)
{
    return fmaxf(0.0f, x);
}


__device__ __forceinline__ half2 _relu(half2 x)
{
    return __hmax2(x, __float2half2_rn(0.0f));
}


__device__ __forceinline__ float _xielu(float x, float alpha_p, float alpha_n)
{
    const float eps = -9.9838e-07;  // -1e-6 with BF16 rounding error
    const float beta = 0.5f;
    return x > 0 ?
        alpha_p * x * x + beta * x :
        (expm1f(min(x, eps)) - x) * alpha_n + beta * x;
}


__device__ __forceinline__ float _sigmoid_fast_exp(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}


// gpt-oss clamped swiglu: gate clamped from above only, up clamped symmetrically, both before
// the activation, alpha = 1.702 inside the sigmoid and +1 on the up path
__device__ __forceinline__ float _oai_swiglu(float g, float u, const float limit)
{
    if (limit != 0.0f)
    {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    float glu = g * _sigmoid_fast_exp(1.702f * g);
    return (u + 1.0f) * glu;
}


// Inkling2 softcapped swiglu: softcap(g, limit_g) * sigmoid(g) * softcap(u, limit_u) with
// softcap(x, c) = c * tanh(x / c). The sigmoid sees the raw gate
__device__ __forceinline__ float _softcap_swiglu(float g, float u, const float limit_g, const float limit_u)
{
    float gc = limit_g * tanhf(g / limit_g);
    float uc = limit_u * tanhf(u / limit_u);
    return gc * _sigmoid_fast_exp(g) * uc;
}


// NemoChonk clamped ReLU^2: relu(c * tanh(x / c))^2, computed in fp32 (c > 0)
__device__ __forceinline__ float _clamped_relu2(float x, const float c)
{
    if (x <= 0.0f) return 0.0f;
    float r = c * tanhf(x / c);
    return r * r;
}


__device__ __forceinline__ half2 _sigmoid(half2 x)
{
    half2 one = __float2half2_rn(1.0f);
    half2 neg_x = __hneg2(x);
    half2 e = h2exp(neg_x);
    half2 sum = __hadd2(one, e);
    return h2rcp(sum);
}


template <int activation_type>
__global__ __launch_bounds__(NUM_THREADS)
void act_mul_kernel_h
(
    const half* __restrict__ x,
    const half* __restrict__ y,
    half* __restrict__ z,
    const float act_limit,
    const size_t numel
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    half2 x2 = ((const half2*) x)[idx];
    half2 y2 = ((const half2*) y)[idx];

    if constexpr (activation_type == ACT_SILU_OAI)
    {
        float2 xf = __half22float2(x2);
        float2 yf = __half22float2(y2);
        xf.x = _oai_swiglu(xf.x, yf.x, act_limit);
        xf.y = _oai_swiglu(xf.y, yf.y, act_limit);
        ((half2*) z)[idx] = __float22half2_rn(xf);
        return;
    }

    if constexpr (activation_type == ACT_CLAMPED_RELU2)
    {
        float2 xf = __half22float2(x2);
        xf.x = _clamped_relu2(xf.x, act_limit);
        xf.y = _clamped_relu2(xf.y, act_limit);
        ((half2*) z)[idx] = __float22half2_rn(xf);
        return;
    }

    if constexpr (activation_type == ACT_SILU)
        x2 = _silu(x2);
    else if constexpr (activation_type == ACT_GELU)
        x2 = _gelu(x2);
    else if constexpr (activation_type == ACT_RELU2)
        x2 = _relu2(x2);
    else if constexpr (activation_type == ACT_RELU)
        x2 = _relu(x2);

    if (act_limit != 0.0f)
    {
        y2 = __hmax2(y2, __float2half2_rn(-act_limit));
        y2 = __hmin2(y2, __float2half2_rn(act_limit));
        x2 = __hmin2(x2, __float2half2_rn(act_limit));
    }

    ((half2*) z)[idx] = __hmul2(x2, y2);
}


template <int activation_type>
__global__ __launch_bounds__(NUM_THREADS)
void act_mul_kernel_f
(
    const float* __restrict__ x,
    const float* __restrict__ y,
    half* __restrict__ z,
    const float act_limit,
    const size_t numel
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    float2 x2 = ((const float2*) x)[idx];
    float2 y2 = ((const float2*) y)[idx];

    if constexpr (activation_type == ACT_SILU_OAI)
    {
        x2.x = _oai_swiglu(x2.x, y2.x, act_limit);
        x2.y = _oai_swiglu(x2.y, y2.y, act_limit);
        half2 r = __float22half2_rn(x2);
        r = clamp_half2_to_finite(r);
        ((half2*) z)[idx] = r;
        return;
    }

    if constexpr (activation_type == ACT_CLAMPED_RELU2)
    {
        x2.x = _clamped_relu2(x2.x, act_limit);
        x2.y = _clamped_relu2(x2.y, act_limit);
        half2 r = __float22half2_rn(x2);
        r = clamp_half2_to_finite(r);
        ((half2*) z)[idx] = r;
        return;
    }

    if constexpr (activation_type == ACT_SILU)
    {
        x2.x = _silu(x2.x);
        x2.y = _silu(x2.y);
    }
    else if constexpr (activation_type == ACT_GELU)
    {
        x2.x = _gelu(x2.x);
        x2.y = _gelu(x2.y);
    }
    else if constexpr (activation_type == ACT_RELU2)
    {
        x2.x = _relu2(x2.x);
        x2.y = _relu2(x2.y);
    }
    else if constexpr (activation_type == ACT_RELU)
    {
        x2.x = _relu(x2.x);
        x2.y = _relu(x2.y);
    }

    if (act_limit != 0.0f)
    {
        if (y2.x < -act_limit) y2.x = -act_limit;
        if (y2.y < -act_limit) y2.y = -act_limit;
        if (y2.x > act_limit) y2.x = act_limit;
        if (y2.y > act_limit) y2.y = act_limit;
        if (x2.x > act_limit) x2.x = act_limit;
        if (x2.y > act_limit) x2.y = act_limit;
    }

    x2.x *= y2.x;
    x2.y *= y2.y;
    half2 r = __float22half2_rn(x2);
    r = clamp_half2_to_finite(r);
    ((half2*) z)[idx] = r;
}


// softcapped swiglu (x gate, y up) -> z; same buffer contract as the act_mul kernels

__global__ __launch_bounds__(NUM_THREADS)
void softcap_swiglu_kernel_h
(
    const half* __restrict__ x,
    const half* __restrict__ y,
    half* __restrict__ z,
    const float limit_g,
    const float limit_u,
    const size_t numel
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    float2 xf = __half22float2(((const half2*) x)[idx]);
    float2 yf = __half22float2(((const half2*) y)[idx]);
    xf.x = _softcap_swiglu(xf.x, yf.x, limit_g, limit_u);
    xf.y = _softcap_swiglu(xf.y, yf.y, limit_g, limit_u);
    ((half2*) z)[idx] = __float22half2_rn(xf);
}


__global__ __launch_bounds__(NUM_THREADS)
void softcap_swiglu_kernel_f
(
    const float* __restrict__ x,
    const float* __restrict__ y,
    half* __restrict__ z,
    const float limit_g,
    const float limit_u,
    const size_t numel
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    float2 x2 = ((const float2*) x)[idx];
    float2 y2 = ((const float2*) y)[idx];
    x2.x = _softcap_swiglu(x2.x, y2.x, limit_g, limit_u);
    x2.y = _softcap_swiglu(x2.y, y2.y, limit_g, limit_u);
    ((half2*) z)[idx] = clamp_half2_to_finite(__float22half2_rn(x2));
}


__global__ __launch_bounds__(NUM_THREADS)
void xielu_kernel_f
(
    const float* __restrict__ x,
    half* __restrict__ y,
    const size_t numel,
    float alpha_p,
    float alpha_n
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    float2 x2 = ((const float2*) x)[idx];

    x2.x = _xielu(x2.x, alpha_p, alpha_n);
    x2.y = _xielu(x2.y, alpha_p, alpha_n);

    half2 r = __float22half2_rn(x2);
    r = clamp_half2_to_finite(r);
    ((half2*) y)[idx] = r;
}


__global__ __launch_bounds__(NUM_THREADS)
void add_sigmoid_kernel_f
(
    const float* __restrict__ px,
    const float* __restrict__ py,
    float* __restrict__ pz,
    const size_t numel,
    const size_t dim
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    size_t gidx = idx / dim;
    if (idx >= numel) return;
    float x = px[idx];
    float y = py[gidx];
    float z = pz[idx];
    z += x * _sigmoid_fast_exp(y);
    pz[idx] = z;
}


__global__ __launch_bounds__(NUM_THREADS)
void mul_sigmoid_kernel_h
(
    half* __restrict__ x,
    const half* __restrict__ y,
    const size_t numel
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    half2 x2 = ((half2*) x)[idx];
    half2 y2 = ((const half2*) y)[idx];
    x2 = __hmul2(x2, _sigmoid(y2));
    ((half2*) x)[idx] = x2;
}


__global__ __launch_bounds__(NUM_THREADS)
void mul_sigmoid_broadcast_kernel_h
(
    half* __restrict__ x,
    const half* __restrict__ y,
    const size_t numel,
    const size_t dim
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    size_t x_idx = idx * 2;
    size_t y_idx = x_idx / dim;
    half2 x2 = ((half2*) x)[idx];
    half2 y2 = __half2half2(y[y_idx]);
    x2 = __hmul2(x2, _sigmoid(y2));
    ((half2*) x)[idx] = x2;
}

// Numerically stable softplus, computed in fp32: softplus(x) = max(x, 0) + log1p(exp(-|x|)).
// fp16 exp overflows at x ~ 11 where softplus is already ~x, and the reference implementations
// (Laguna attention gate) compute softplus(g.float()), so the gate value is evaluated in float
// and only the final product rounds to fp16
__device__ __forceinline__ float _softplus(float x)
{
    return fmaxf(x, 0.0f) + log1pf(__expf(-fabsf(x)));
}

__global__ __launch_bounds__(NUM_THREADS)
void mul_softplus_broadcast_kernel_h
(
    half* __restrict__ x,
    const half* __restrict__ y,
    const size_t numel,
    const size_t dim
)
{
    size_t idx = (blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 2) return;

    size_t x_idx = idx * 2;
    size_t y_idx = x_idx / dim;
    half2 x2 = ((half2*) x)[idx];
    float g = _softplus(__half2float(y[y_idx]));
    float2 xf = __half22float2(x2);
    xf.x *= g;
    xf.y *= g;
    ((half2*) x)[idx] = __float22half2_rn(xf);
}

// x * sigmoid(y @ w) + z -> z,
// x: (bsz, dim)
// y: (bsz, dim)
// z: (bsz, dim)
// w: (dim, 1)

__global__ __launch_bounds__(NUM_THREADS_P)
void add_sigmoid_proj_kernel_f
(
    const float* __restrict__ px,
    const half* __restrict__ py,
    float* __restrict__ pz,
    const half* __restrict__ pw,
    const size_t bsz,
    const size_t dim
)
{
    int b = blockIdx.x;
    int t = threadIdx.x;
    const float* pxb = px + dim * b;
    const half* pyb = py + dim * b;
    float* pzb = pz + dim * b;

    float yw = 0.0f;
    for (size_t idx = t; idx < dim; idx += NUM_THREADS_P)
    {
        float w = __half2float(pw[idx]);
        float y = __half2float(pyb[idx]);
        yw += w * y;
    }
    yw = block_reduce_sum_broadcast_f(yw, NUM_THREADS_P);
    float syw = _sigmoid_fast_exp(yw);

    if (syw < 1e-8f) return;

    for (size_t idx = t; idx < dim; idx += NUM_THREADS_P)
    {
        float x = pxb[idx];
        float z = pzb[idx];
        z += x * syw;
        pzb[idx] = z;
    }
}
