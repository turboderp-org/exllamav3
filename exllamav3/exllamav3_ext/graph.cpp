// Pure-C++ CUDA/HIP Graph capture / parameter-patching / replay manager (converted from graph.cu).

#include <Python.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "graph.cuh"
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "cuda_drv.h"
#include "quant/exl3_devctx.cuh"
#include "cublas_handle.cuh"

static bool graphs_disabled()
{
    static const bool v = [] {
        const char* e = getenv("EXL3_GRAPHS");
#if defined(USE_ROCM)
        return !(e && *e == '1');
#else
        return e && *e == '0';
#endif
    }();
    return v;
}

uint64_t Graph::structure_epoch = 0;

Graph::Graph()
{
    ready = false;
    ready_to_record = false;
    disabled = graphs_disabled();
    capture_stream = nullptr;
    capture_active = false;
    graph = NULL;
    graph_exec = NULL;
    need_cublas = false;
    captured_epoch = structure_epoch;
}

bool Graph::refresh_slow()
{
    capture_abort();
    captured_epoch = structure_epoch;
    return true;
}

Graph::~Graph()
{
    capture_abort();
}

cudaStream_t Graph::capture_begin()
{
    TORCH_CHECK(!capture_stream && !capture_active, "Graph: capture already active");
    exl3_gpu_device_sync();
    (void) at::cuda::getCurrentCUDABlasHandle();
    try
    {
        exl3_gpu_stream_create_nonblocking(&capture_stream);
#if defined(USE_ROCM)
        AT_CUDA_CHECK(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
#else
        cuda_check_drv(CudaDrv::instance().stream_begin_capture(
            (CUstream) capture_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
#endif
        capture_active = true;
        captured_epoch = structure_epoch;
        return capture_stream;
    }
    catch (...)
    {
        capture_abort();
        throw;
    }
}

void Graph::capture_abort() noexcept
{
    if (capture_stream)
    {
        if (capture_active)
        {
#if defined(USE_ROCM)
            cudaGraph_t abandoned = nullptr;
            (void) cudaStreamEndCapture(capture_stream, &abandoned);
            capture_active = false;
            if (abandoned && abandoned != graph) (void) cudaGraphDestroy(abandoned);
#else
            CUgraph abandoned = nullptr;
            (void) CudaDrv::instance().stream_end_capture((CUstream) capture_stream, &abandoned);
            capture_active = false;
            if (abandoned && (cudaGraph_t) abandoned != graph)
                (void) CudaDrv::instance().graph_destroy(abandoned);
#endif
        }
        exl3_gpu_stream_destroy(capture_stream);
        capture_stream = nullptr;
    }
#if defined(USE_ROCM)
    if (graph_exec) (void) cudaGraphExecDestroy(graph_exec);
    if (graph) (void) cudaGraphDestroy(graph);
#else
    if (graph_exec) (void) CudaDrv::instance().graph_exec_destroy((CUgraphExec) graph_exec);
    if (graph) (void) CudaDrv::instance().graph_destroy((CUgraph) graph);
#endif
    graph_exec = nullptr;
    graph = nullptr;
    ready = false;
    ready_to_record = false;
    need_cublas = false;
    graph_sites.clear();
    graph_node_sites.clear();
    nodes.clear();
    node_params_drv.clear();
    current_values.clear();
    node_needs_update.clear();
}

void Graph::capture_end()
{
    TORCH_CHECK(capture_stream && capture_active, "Graph: no active capture");
    try
    {
#if defined(USE_ROCM)
        cudaError_t end_status = cudaStreamEndCapture(capture_stream, &graph);
        capture_active = false;
        AT_CUDA_CHECK(end_status);
        AT_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        size_t num_nodes = 0;
        AT_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
        nodes.resize(num_nodes);
        AT_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));
#else
        const CudaDrv& drv = CudaDrv::instance();
        CUgraph cu_g = nullptr;
        CUresult end_status = drv.stream_end_capture((CUstream) capture_stream, &cu_g);
        capture_active = false;
        cuda_check_drv(end_status);
        graph = (cudaGraph_t) cu_g;

        CUgraphExec cu_ge = nullptr;
        cuda_check_drv(drv.graph_instantiate_with_flags(&cu_ge, cu_g, 0));
        graph_exec = (cudaGraphExec_t) cu_ge;

        size_t num_nodes = 0;
        cuda_check_drv(drv.graph_get_nodes(cu_g, nullptr, &num_nodes));
        nodes.resize(num_nodes);
        cuda_check_drv(drv.graph_get_nodes(cu_g, reinterpret_cast<CUgraphNode*>(nodes.data()), &num_nodes));
#endif

        node_params_drv.resize(num_nodes);
        node_needs_update.resize(num_nodes);
        for (size_t i = 0; i < num_nodes; ++i)
            node_needs_update[i] = false;

        size_t n = 0;
        size_t c = 0;
        while (c < graph_sites.size())
        {
            TORCH_CHECK(n < num_nodes, "Graph recording failed");
            bool is_kernel = false;
#if defined(USE_ROCM)
            cudaGraphNodeType t{};
            AT_CUDA_CHECK(cudaGraphNodeGetType(nodes[n], &t));
            is_kernel = (t == cudaGraphNodeTypeKernel);
#else
            CUgraphNodeType t{};
            cuda_check_drv(drv.graph_node_get_type((CUgraphNode) nodes[n], &t));
            is_kernel = (t == CU_GRAPH_NODE_TYPE_KERNEL);
#endif

            if (is_kernel)
            {
                void* node_func = nullptr;
                CUresult gr = CudaDrv::instance().graph_kernel_node_get_params((CUgraphNode) nodes[n], &node_params_drv[n]);
                if (gr == CUDA_SUCCESS)
                    node_func = (void*) node_params_drv[n].func;

                for (; c < graph_sites.size(); c++)
                {
                    void* func = std::get<0>(graph_sites[c]);
                    if (func != node_func) break;

                    int param_id     = std::get<1>(graph_sites[c]);
                    int param_offset = std::get<2>(graph_sites[c]);
                    int param_size   = std::get<3>(graph_sites[c]);

                    graph_node_sites.push_back(std::tuple<int, int, int, int>((int) n, param_id, param_offset, param_size));
                    if (param_id == GP_end) { c++; break; }
                }
            }

            n++;
            if (c == graph_sites.size()) break;
            if (n == num_nodes) TORCH_CHECK(false, "Graph recording failed");
        }

        exl3_gpu_stream_destroy(capture_stream);
        capture_stream = nullptr;
        ready = true;
    }
    catch (...)
    {
        capture_abort();
        throw;
    }
}

void Graph::record_param(void* kernel, int param_id, int param_offset, int size)
{
    graph_sites.push_back(std::tuple<void*, int, int, int>(kernel, param_id, param_offset, size));
}

void Graph::launch(std::vector<PPTR> params, cudaStream_t stream)
{
    if (need_cublas)
    {
        (void) exl3_cublas_handle(stream);
    }

    size_t p = 0;
    size_t n = 0;
    while (true)
    {
        if (std::get<1>(graph_node_sites[n]) == std::get<0>(params[p]))
        {
            if (std::get<0>(params[p]) != GP_end)
            {
                void* new_value  = std::get<1>(params[p]);
                int node_idx     = std::get<0>(graph_node_sites[n]);
                int param_offset = std::get<2>(graph_node_sites[n]);
                int param_size   = std::get<3>(graph_node_sites[n]);

                void** kernel_params = node_params_drv[node_idx].kernelParams;
                void* p_old_value = kernel_params[param_offset];
                if (memcmp(p_old_value, &new_value, param_size))
                {
                    memcpy(p_old_value, &new_value, param_size);
                    node_needs_update[node_idx] = true;
                }
            }
            p++;
        }

        n++;
        if (p == params.size()) break;
        if (n == graph_node_sites.size()) TORCH_CHECK(false, "Graph update failed");
    }

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        if (!node_needs_update[i]) continue;
        CUresult r = CudaDrv::instance().graph_exec_kernel_node_set_params((CUgraphExec) graph_exec, (CUgraphNode) nodes[i], &node_params_drv[i]);
        TORCH_CHECK(r == CUDA_SUCCESS, "Graph node parameter update failed, result ", (int) r);
        node_needs_update[i] = false;
    }

#if defined(USE_ROCM)
    cuda_check(cudaGraphLaunch(graph_exec, stream));
#else
    cuda_check_drv(CudaDrv::instance().graph_launch((CUgraphExec) graph_exec, (CUstream) stream));
#endif
}

void Graph::inspect_graph()
{
    size_t numNodes = 0;
#if defined(USE_ROCM)
    cudaGraphGetNodes(graph, nullptr, &numNodes);
    std::vector<cudaGraphNode_t> gnodes(numNodes);
    cudaGraphGetNodes(graph, gnodes.data(), &numNodes);
#else
    const CudaDrv& drv = CudaDrv::instance();
    drv.graph_get_nodes((CUgraph) graph, nullptr, &numNodes);
    std::vector<cudaGraphNode_t> gnodes(numNodes);
    drv.graph_get_nodes((CUgraph) graph, reinterpret_cast<CUgraphNode*>(gnodes.data()), &numNodes);
#endif
    DBGI((int) gnodes.size());

    for (size_t i = 0; i < numNodes; ++i)
    {
        bool is_kernel = false;
#if defined(USE_ROCM)
        cudaGraphNodeType nodeType{};
        cudaGraphNodeGetType(gnodes[i], &nodeType);
        is_kernel = (nodeType == cudaGraphNodeTypeKernel);
#else
        CUgraphNodeType nodeType{};
        drv.graph_node_get_type((CUgraphNode) gnodes[i], &nodeType);
        is_kernel = (nodeType == CU_GRAPH_NODE_TYPE_KERNEL);
#endif

        if (is_kernel)
        {
            CUDA_KERNEL_NODE_PARAMS nodeParams{};
            CudaDrv::instance().graph_kernel_node_get_params((CUgraphNode) gnodes[i], &nodeParams);
            std::cout << "Kernel node " << i << ":" << std::endl;
            std::cout << "  Function pointer: " << (void*) nodeParams.func << std::endl;
#if defined(USE_ROCM)
            std::cout << "  Grid dimensions: (" << nodeParams.gridDim.x << ", " << nodeParams.gridDim.y << ", " << nodeParams.gridDim.z << ")" << std::endl;
            std::cout << "  Block dimensions: (" << nodeParams.blockDim.x << ", " << nodeParams.blockDim.y << ", " << nodeParams.blockDim.z << ")" << std::endl;
#else
            std::cout << "  Grid dimensions: (" << nodeParams.gridDimX << ", " << nodeParams.gridDimY << ", " << nodeParams.gridDimZ << ")" << std::endl;
            std::cout << "  Block dimensions: (" << nodeParams.blockDimX << ", " << nodeParams.blockDimY << ", " << nodeParams.blockDimZ << ")" << std::endl;
#endif
            std::cout << "  Shared memory: " << nodeParams.sharedMemBytes << " bytes" << std::endl;
        }
        else
        {
            std::cout << "Node " << i << " is not a kernel node." << std::endl;
        }
    }
}
