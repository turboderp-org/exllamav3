// Pure-C++ CUDA Graph capture / parameter-patching / replay manager (converted from graph.cu).

#include <Python.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "graph.cuh"
#include <c10/cuda/CUDAGuard.h>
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
    AT_CUDA_CHECK(cudaDeviceSynchronize());
    (void) at::cuda::getCurrentCUDABlasHandle();
    try
    {
        AT_CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking));
        AT_CUDA_CHECK(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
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
            cudaGraph_t abandoned = nullptr;
            (void) cudaStreamEndCapture(capture_stream, &abandoned);
            capture_active = false;
            if (abandoned && abandoned != graph) (void) cudaGraphDestroy(abandoned);
        }
        (void) cudaStreamDestroy(capture_stream);
        capture_stream = nullptr;
    }
    if (graph_exec) (void) cudaGraphExecDestroy(graph_exec);
    if (graph) (void) cudaGraphDestroy(graph);
    graph_exec = nullptr;
    graph = nullptr;
    ready = false;
    ready_to_record = false;
    need_cublas = false;
    graph_sites.clear();
    graph_node_sites.clear();
    nodes.clear();
    node_params.clear();
    node_params_drv.clear();
    node_is_driver.clear();
    current_values.clear();
    node_needs_update.clear();
}

void Graph::capture_end()
{
    TORCH_CHECK(capture_stream && capture_active, "Graph: no active capture");
    try
    {
        cudaError_t end_status = cudaStreamEndCapture(capture_stream, &graph);
        capture_active = false;
        AT_CUDA_CHECK(end_status);
        AT_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        size_t num_nodes;
        AT_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
        nodes.resize(num_nodes);
        AT_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));

        node_params.resize(num_nodes);
        node_params_drv.resize(num_nodes);
        node_is_driver.resize(num_nodes);
        node_needs_update.resize(num_nodes);
        for (size_t i = 0; i < num_nodes; ++i)
            node_needs_update[i] = false;

        size_t n = 0;
        size_t c = 0;
        while (c < graph_sites.size())
        {
            TORCH_CHECK(n < num_nodes, "Graph recording failed");
            cudaGraphNodeType t{};
            AT_CUDA_CHECK(cudaGraphNodeGetType(nodes[n], &t));

            if (t == cudaGraphNodeTypeKernel)
            {
                void* node_func;
                node_is_driver[n] = 0;
                cudaError_t e = cudaGraphKernelNodeGetParams(nodes[n], &node_params[n]);
                if (e == cudaSuccess)
                    node_func = (void*) node_params[n].func;
                else
                {
                    (void) cudaGetLastError();
                    cuda_check_drv(CudaDrv::instance().graph_kernel_node_get_params((CUgraphNode) nodes[n], &node_params_drv[n]));
                    node_is_driver[n] = 1;
                    node_func = (void*) node_params_drv[n].func;
                }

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

        AT_CUDA_CHECK(cudaStreamDestroy(capture_stream));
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

                void** kernel_params = node_is_driver[node_idx] ?
                    node_params_drv[node_idx].kernelParams :
                    node_params[node_idx].kernelParams;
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
        if (node_is_driver[i])
        {
            CUresult r = CudaDrv::instance().graph_exec_kernel_node_set_params((CUgraphExec) graph_exec, (CUgraphNode) nodes[i], &node_params_drv[i]);
            TORCH_CHECK(r == CUDA_SUCCESS, "Graph node parameter update failed (driver), CUresult ", (int) r);
        }
        else
            cuda_check(cudaGraphExecKernelNodeSetParams(graph_exec, nodes[i], &node_params[i]));
        node_needs_update[i] = false;
    }

    cuda_check(cudaGraphLaunch(graph_exec, stream));
}

void Graph::inspect_graph()
{
    size_t numNodes;
    cudaGraphGetNodes(graph, nullptr, &numNodes);

    std::vector<cudaGraphNode_t> gnodes(numNodes);
    cudaGraphGetNodes(graph, gnodes.data(), &numNodes);
    DBGI((int) gnodes.size());

    for (size_t i = 0; i < numNodes; ++i)
    {
        cudaGraphNodeType nodeType;
        cudaGraphNodeGetType(gnodes[i], &nodeType);

        if (nodeType == cudaGraphNodeTypeKernel)
        {
            cudaKernelNodeParams nodeParams;
            cudaGraphKernelNodeGetParams(gnodes[i], &nodeParams);
            std::cout << "Kernel node " << i << ":" << std::endl;
            std::cout << "  Function pointer: " << nodeParams.func << std::endl;
            std::cout << "  Grid dimensions: (" << nodeParams.gridDim.x << ", " << nodeParams.gridDim.y << ", " << nodeParams.gridDim.z << ")" << std::endl;
            std::cout << "  Block dimensions: (" << nodeParams.blockDim.x << ", " << nodeParams.blockDim.y << ", " << nodeParams.blockDim.z << ")" << std::endl;
            std::cout << "  Shared memory: " << nodeParams.sharedMemBytes << " bytes" << std::endl;
        }
        else
        {
            std::cout << "Node " << i << " is not a kernel node." << std::endl;
        }
    }
}
