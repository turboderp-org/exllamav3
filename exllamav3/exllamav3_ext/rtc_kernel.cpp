#include <Python.h>
#include <torch/extension.h>
#include "rtc_kernel.h"
#include "cuda_drv.h"
#include "graph.cuh"
#include <ATen/cuda/CUDAContext.h>
#include "gpu_guard.h"
#include <c10/util/Exception.h>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace
{

void init_rtc_kernel(RTCKernel& k, const void* image_data, size_t image_size)
{
    TORCH_CHECK(image_data && image_size > 0, "RTCKernel: empty device image");
    TORCH_CHECK(k.block_x > 0 && k.block_y > 0 && k.block_z > 0, "RTCKernel: block dimensions must be positive");
    TORCH_CHECK(k.shared_bytes >= 0, "RTCKernel: shared_bytes must be non-negative");

    // Ensure the primary context of the current device is initialized before Driver API calls
    exl3_gpu_ensure_context();

    const CudaDrv& drv = CudaDrv::instance();
    cuda_check_drv(drv.module_load_data(&k.mod, image_data));
    CUresult fn_res = drv.module_get_function(&k.fn, k.mod, k.name.c_str());
    if (fn_res != CUDA_SUCCESS)
    {
        const char* msg = exl3_drv_error_string(fn_res);
        fprintf(stderr, "CUDA driver error %d (%s) looking up kernel '%s': %s %d\n",
                (int) fn_res, msg, k.name.c_str(), __FILE__, __LINE__);
        TORCH_CHECK(false, "CUDA driver error ", (int) fn_res, " (", msg, ") looking up kernel '", k.name, "'");
    }
#if !defined(USE_ROCM)
    // Opt into >48 KiB shared memory whenever dynamic smem approaches 48 KiB, since even a few
    // bytes of static __shared__ plus 48 KiB dynamic exceeds the default 48 KiB limit.
    if (k.shared_bytes > 47 * 1024)
        k.set_max_dynamic_smem((size_t) k.shared_bytes);
#endif
}

struct MarshaledArgs
{
    // Fixed 8-byte slots hold either a void* (tensor data_ptr), int32_t, or float
    std::vector<uint64_t> storage;
    std::vector<void*> ptrs;
    std::vector<int> sizes;
};

MarshaledArgs marshal_py_args(py::sequence args)
{
    MarshaledArgs out;
    const size_t n = py::len(args);
    out.storage.resize(n, 0);
    out.ptrs.resize(n);
    out.sizes.resize(n);

    for (size_t i = 0; i < n; ++i)
    {
        py::handle h = args[i];
        if (THPVariable_Check(h.ptr()))
        {
            at::Tensor t = h.cast<at::Tensor>();
            void* p = t.data_ptr();
            memcpy(&out.storage[i], &p, sizeof(void*));
            out.sizes[i] = sizeof(void*);
        }
        else if (py::isinstance<py::bool_>(h))
        {
            int32_t v = h.cast<bool>() ? 1 : 0;
            memcpy(&out.storage[i], &v, sizeof(int32_t));
            out.sizes[i] = sizeof(int32_t);
        }
        else if (py::isinstance<py::int_>(h))
        {
            int32_t v = h.cast<int32_t>();
            memcpy(&out.storage[i], &v, sizeof(int32_t));
            out.sizes[i] = sizeof(int32_t);
        }
        else if (py::isinstance<py::float_>(h))
        {
            float v = h.cast<float>();
            memcpy(&out.storage[i], &v, sizeof(float));
            out.sizes[i] = sizeof(float);
        }
        else
        {
            TORCH_CHECK(false, "RTCKernel::launch_py: unsupported argument type at index ", i);
        }
    }
    for (size_t i = 0; i < n; ++i)
        out.ptrs[i] = &out.storage[i];
    return out;
}

std::shared_mutex g_rtc_cache_mu;
std::unordered_map<std::string, std::shared_ptr<RTCKernel>> g_rtc_cache;

} // namespace

RTCKernel::RTCKernel(const void* image_data, size_t image_size, std::string _name,
                     int bx, int by, int bz, int _shared_bytes) :
    name(std::move(_name)),
    block_x(bx),
    block_y(by),
    block_z(bz),
    shared_bytes(_shared_bytes)
{
    init_rtc_kernel(*this, image_data, image_size);
}

RTCKernel::RTCKernel(py::bytes image, std::string _name, int bx, int by, int bz, int _shared_bytes) :
    name(std::move(_name)),
    block_x(bx),
    block_y(by),
    block_z(bz),
    shared_bytes(_shared_bytes)
{
    char* buf = nullptr;
    Py_ssize_t len = 0;
    TORCH_CHECK(PyBytes_AsStringAndSize(image.ptr(), &buf, &len) == 0, "RTCKernel: invalid bytes object");
    init_rtc_kernel(*this, buf, (size_t) len);
}

RTCKernel::~RTCKernel()
{
    if (mod) CudaDrv::instance().module_unload(mod);
}

void RTCKernel::set_max_dynamic_smem(size_t smem) const
{
#if !defined(USE_ROCM)
    if (smem == 0 || smem <= max_smem_set) return;
    const CudaDrv& drv = CudaDrv::instance();
    cuda_check_drv(drv.func_set_attribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int) smem));
    if (!carveout_set)
    {
        cuda_check_drv(drv.func_set_attribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
        carveout_set = true;
    }
    max_smem_set = smem;
#else
    (void) smem;
#endif
}

void RTCKernel::set_preferred_smem_carveout(int pct) const
{
#if !defined(USE_ROCM)
    if (carveout_set) return;
    cuda_check_drv(CudaDrv::instance().func_set_attribute(
        fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct));
    carveout_set = true;
#else
    (void) pct;
#endif
}

CUresult RTCKernel::try_launch(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override) const
{
    const int sb = shared_override >= 0 ? shared_override : shared_bytes;
    return CudaDrv::instance().launch_kernel(
        fn,
        (unsigned int) gx, (unsigned int) gy, (unsigned int) gz,
        (unsigned int) block_x, (unsigned int) block_y, (unsigned int) block_z,
        (unsigned int) sb,
        stream,
        arg_ptrs,
        nullptr
    );
}

void RTCKernel::launch(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override) const
{
    cuda_check_drv(try_launch(gx, gy, gz, arg_ptrs, stream, shared_override));
}

CUresult RTCKernel::try_launch_cooperative(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override) const
{
    const int sb = shared_override >= 0 ? shared_override : shared_bytes;
#if defined(USE_ROCM)
    // ROCm launches grid-synchronizing kernels as regular kernels sized to resident occupancy
    return try_launch(gx, gy, gz, arg_ptrs, stream, sb);
#else
    return CudaDrv::instance().launch_cooperative_kernel(
        fn,
        (unsigned int) gx, (unsigned int) gy, (unsigned int) gz,
        (unsigned int) block_x, (unsigned int) block_y, (unsigned int) block_z,
        (unsigned int) sb,
        stream,
        arg_ptrs
    );
#endif
}

void RTCKernel::launch_cooperative(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override) const
{
    cuda_check_drv(try_launch_cooperative(gx, gy, gz, arg_ptrs, stream, shared_override));
}

int RTCKernel::max_active_blocks_per_sm(int shared_override) const
{
    const int sb = shared_override >= 0 ? shared_override : shared_bytes;
    if (shared_override < 0 && cached_occ >= 0)
        return cached_occ;

    int blocks = 0;
    const int threads = block_x * block_y * block_z;
    cuda_check_drv(
        CudaDrv::instance().occupancy_max_active_blocks_per_mp(&blocks, fn, threads, (size_t) sb)
    );
    if (shared_override < 0)
        cached_occ = blocks;
    return blocks;
}

void RTCKernel::launch_py(std::tuple<int, int, int> grid, py::sequence args, int shared_override) const
{
    MarshaledArgs ma = marshal_py_args(args);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch(std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
           ma.ptrs.empty() ? nullptr : ma.ptrs.data(), stream, shared_override);
}

std::shared_ptr<RTCKernel> rtc_get_or_compile
(
    int device_id,
    const std::string& cache_key,
    const std::vector<std::string>& source_paths,
    const std::string& entry_name,
    const std::vector<std::pair<std::string, std::string>>& defines,
    const std::vector<std::string>& options,
    int bx, int by, int bz,
    int shared_bytes
)
{
    const std::string full_key = std::to_string(device_id) + ":" + cache_key;
    {
        std::shared_lock<std::shared_mutex> lock(g_rtc_cache_mu);
        auto it = g_rtc_cache.find(full_key);
        if (it != g_rtc_cache.end())
            return it->second;
    }

    // Cold miss: acquire GIL, compile/load bytes from exllamav3.util.rtc, instantiate RTCKernel
    std::string image_copy;
    {
        py::gil_scoped_acquire gil;
        py::module_ rtc_mod = py::module_::import("exllamav3.util.rtc");
        py::bytes img = rtc_mod.attr("compile_for_cpp")(source_paths, defines, options, device_id);
        char* buf = nullptr;
        Py_ssize_t len = 0;
        TORCH_CHECK(PyBytes_AsStringAndSize(img.ptr(), &buf, &len) == 0, "rtc_get_or_compile: invalid bytes returned");
        image_copy.assign(buf, (size_t) len);
    }

    const Exl3DeviceGuard device_guard(device_id);
    std::unique_lock<std::shared_mutex> lock(g_rtc_cache_mu);
    auto it = g_rtc_cache.find(full_key);
    if (it != g_rtc_cache.end())
        return it->second;

    auto kern = std::make_shared<RTCKernel>(image_copy.data(), image_copy.size(), entry_name, bx, by, bz, shared_bytes);
    g_rtc_cache.emplace(full_key, kern);
    return kern;
}

void rtc_clear_cpp_cache()
{
    std::unique_lock<std::shared_mutex> lock(g_rtc_cache_mu);
    g_rtc_cache.clear();
}

size_t rtc_cpp_cache_size()
{
    std::shared_lock<std::shared_mutex> lock(g_rtc_cache_mu);
    return g_rtc_cache.size();
}

void rtc_test_graph_replay
(
    const std::shared_ptr<RTCKernel>& kernel,
    std::tuple<int, int, int> grid,
    py::sequence init_args,
    py::sequence replay_args,
    const std::vector<int>& patch_indices,
    int shared_override
)
{
    TORCH_CHECK(kernel != nullptr, "rtc_test_graph_replay: null kernel");
    TORCH_CHECK(py::len(init_args) == py::len(replay_args), "rtc_test_graph_replay: arg count mismatch");

    MarshaledArgs ma_init = marshal_py_args(init_args);
    MarshaledArgs ma_rep  = marshal_py_args(replay_args);
    const int gx = std::get<0>(grid), gy = std::get<1>(grid), gz = std::get<2>(grid);

    Graph g;
    g.disabled = false;  // exercise real graph capture/replay even if EXL3_GRAPHS=0
    {
        GraphCapture cap(g);
        kernel->launch(gx, gy, gz, ma_init.ptrs.empty() ? nullptr : ma_init.ptrs.data(), g.capture_stream, shared_override);
        for (size_t i = 0; i < patch_indices.size(); ++i)
        {
            const int idx = patch_indices[i];
            TORCH_CHECK(idx >= 0 && idx < (int) ma_init.ptrs.size(), "rtc_test_graph_replay: bad patch index");
            g.record_param(kernel->handle(), (int) (i + 1), idx, ma_init.sizes[idx]);
        }
        g.record_param(kernel->handle(), GP_end, 0);
        cap.finish();
    }

    std::vector<PPTR> params;
    params.reserve(patch_indices.size() + 1);
    for (size_t i = 0; i < patch_indices.size(); ++i)
    {
        const int idx = patch_indices[i];
        void* val = nullptr;
        memcpy(&val, &ma_rep.storage[idx], (size_t) ma_rep.sizes[idx]);
        params.emplace_back((int) (i + 1), val);
    }
    params.emplace_back(GP_end, nullptr);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    g.launch(params, stream);
}
