import os
import torch
import torch.distributed as dist
import time
import numpy as np
from .model_tp_cuda import (
    cuda_host_register,
    cuda_host_unregister,
    cuda_host_get_device_pointer,
    cuda_device_get_attribute,
    CUDA_HOST_REGISTER_PORTABLE,
    CUDA_HOST_REGISTER_MAPPED,
    CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
)
from ..ext import exllamav3_ext as ext
from multiprocessing import shared_memory
from ..util import log_tp

GLOBALS_SIZE = 128*1024
SHBUF_SIZE = 16 * 1024 ** 2
_nccl_fp32 = os.environ.get("EXL3_TP_NCCL_FP32", "0") != "0"
_direct_ar_env = os.environ.get("EXL3_TP_DIRECT_AR", "1") != "0"
_fused_ar_norm_env = os.environ.get("EXL3_TP_FUSED_AR_NORM", "1") != "0"
_no_fp16_wire_env = os.environ.get("EXL3_TP_NO_FP16_WIRE", "0") != "0"
_no_p2p_copy_env = os.environ.get("EXLLAMA_NO_P2P_COPY") not in (None, "0")
_p2p_ar_env = os.environ.get("EXL3_TP_P2P_AR", "1") != "0"
_p2p_nccl_env = os.environ.get("EXL3_TP_NCCL_P2P", "1") != "0"
# 17 slots (16 devices + accumulator) x 2MB: 8 ring stages of the 256KB reduce chunk size
SHBUF_SIZE_R = 17 * 8 * 256 * 1024
SHBUF_SIZE_S = 16 * 1024
SHBUF_SIZE_LL = 16 * 1024
# Direct GPU-SHM ring: 8 slots x 128KB per participating rank (must match DIRECT_REDUCE_* in context.cuh)
DIRECT_REDUCE_SLOTS = 8
DIRECT_REDUCE_SLOT_BYTES = 128 * 1024
# Direct NVLink / CUDA IPC P2P handshake shared-memory layout (4 KB, independent of PGContext)
P2P_SHM_SIZE = 4096
P2P_SHM_MAGIC = 0x50325031  # "P2P1"
P2P_HANDLE_BYTES = 64
P2P_OFF_HANDLES = 64        # [4][64] raw cudaIpcMemHandle_t bytes
P2P_OFF_CAN = 320           # u32[4]: 1=can_access, 2=no
P2P_OFF_ALLOC = 384         # u32[4]: 1=exported, 2=failed
P2P_OFF_CANARY_PUSH = 448   # u32[4]: 1=pushed, 2=failed
P2P_OFF_CANARY_OK = 512     # u32[4]: 1=verified, 2=failed
P2P_OFF_CLOSE1 = 576        # u32[4]: 1=stream synced before close_handle
P2P_OFF_CLOSE2 = 640        # u32[4]: 1=peer handles closed before cudaFree
# MAX_CPU_REDUCE = SHBUF_SIZE_R // 17 // 256 * 256

class TPBackend:

    def __init__(self):
        pass

    def close(self):
        pass

    def fwd_barrier(self):
        raise NotImplementedError()

    def supports_fused_ar_rmsnorm(self, x: torch.Tensor) -> bool:
        return False

    def supports_fused_ar_post_rmsnorm(self, x: torch.Tensor) -> bool:
        return False

    def can_direct_all_reduce(self, tensor: torch.Tensor) -> bool:
        return False

    def arm_defer_all_reduce(self, armed: bool):
        pass

    def try_defer_all_reduce(self, tensor: torch.Tensor, contribution: bool) -> bool:
        return False

    def take_deferred_all_reduce(self):
        return None


class TPBackendNull(TPBackend):
    """
    Collective-free stand-in used by Model.warmup() in TP mode: every rank walks its module list
    on its own and compiles/tunes its kernels concurrently with the others, never waiting in a
    collective (a rank cold-compiling Triton kernels can hold a real reduce past its sync deadline).
    Reductions leave the local partial sums in place and the output gather leaves the output
    buffer untouched: the values are garbage but finite, which is all a warmup pass needs.
    """

    def close(self):
        pass

    def fwd_barrier(self):
        pass

    def broadcast(self, tensor: torch.Tensor, src_device: int):
        pass

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        pass

    def gather(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def gather_small(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def run_cpu_reduce_jobs(self):
        pass

    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNCCL(TPBackend):

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
    ):
        """
        NCCL-backed tensor-parallel communication backend.

        CUDA worker processes join a torch.distributed NCCL process group for barriers and all-reduce operations.
        The CPU helper process skips NCCL initialization. Operations not currently implemented directly with NCCL,
        such as broadcast and gather variants, delegate to a native shared-memory fallback backend so the rest of
        the TP code can use one backend interface.
        """
        self.device = device
        if device < 0:
            log_tp(device, f"NCCL init: skip CPU process")
            return

        self.active_devices = active_devices
        self.world_size = len(active_devices)
        self.rank = active_devices.index(device)

        log_tp(device, f"NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        print(f" -- NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        dist.init_process_group(
            "nccl",
            rank = self.rank,
            world_size = self.world_size,
            init_method = init_method,
            device_id = torch.device("cuda", device),
        )
        self.mp_warmup_nccl(device)
        self.fallback = TPBackendNative(
            device,
            active_devices,
            output_device,
            init_method,
            master,
            uuid,
            shbuf_size
        )
        # When direct NVLink / CUDA IPC P2P is verified on all ranks, route small/decode/spec-verify
        # all-reduces and fused AllReduce+Residual+RMSNorm through P2P (zero NCCL launch tax) while
        # keeping NCCL for large multi-MB prefill tensors.
        self._use_p2p = bool(_p2p_nccl_env and self.fallback.p2p_enabled)
        self.direct_max_wire = self.fallback.direct_max_wire if self._use_p2p else 0


    def mp_warmup_nccl(self, device):
        """
        NCCL does lazy initialization which causes the first reduction operation to take an exceedingly long time
        (20+ seconds). This seems to lead to race conditions or timeouts if it happens during a forward pass. Called
        by TP loader as soon as processes are spawned and process group is initialized.
        """
        print(f" -- NCCL warmup, device {device}, please wait...")
        x = torch.ones((6,), device = device)
        dist.all_reduce(x)
        print(f" -- Finished NCCL warmup, device {device}")


    def close(self):
        if self.device < 0:
            log_tp(self.device, f"NCCL close: skip CPU process")
            return

        dist.barrier()
        self.fallback.close()
        dist.destroy_process_group()


    def fwd_barrier(self):
        dist.barrier()


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        self.fallback.broadcast(tensor, src_device)
        # src_rank = self.active_devices.index(src_device)
        # dist.broadcast(tensor, src = src_rank)


    def supports_fused_ar_rmsnorm(self, x: torch.Tensor) -> bool:
        return self._use_p2p and self.fallback.supports_fused_ar_rmsnorm(x)

    def supports_fused_ar_post_rmsnorm(self, x: torch.Tensor) -> bool:
        return self._use_p2p and self.fallback.supports_fused_ar_post_rmsnorm(x)

    def can_direct_all_reduce(self, tensor: torch.Tensor) -> bool:
        return self._use_p2p and self.fallback.can_direct_all_reduce(tensor)

    @property
    def _defer_collect(self) -> bool:
        return self._use_p2p and self.fallback._defer_collect

    def arm_defer_all_reduce(self, armed: bool):
        if self._use_p2p:
            self.fallback.arm_defer_all_reduce(armed)

    def try_defer_all_reduce(self, tensor: torch.Tensor, contribution: bool) -> bool:
        return self._use_p2p and self.fallback.try_defer_all_reduce(tensor, contribution)

    def take_deferred_all_reduce(self):
        return self.fallback.take_deferred_all_reduce() if self._use_p2p else None

    def all_reduce_resid_rmsnorm(
        self,
        partial_y: torch.Tensor,
        residual_x: torch.Tensor,
        norm,
        contribution: bool = True,
        out_dtype: torch.dtype = torch.half,
    ) -> torch.Tensor:
        return self.fallback.all_reduce_resid_rmsnorm(partial_y, residual_x, norm, contribution, out_dtype)

    def all_reduce_post_rmsnorm(
        self,
        partial_y: torch.Tensor,
        residual_x: torch.Tensor,
        post_norm,
        next_norm = None,
        contribution: bool = True,
        out_dtype: torch.dtype = torch.half,
    ) -> torch.Tensor | None:
        return self.fallback.all_reduce_post_rmsnorm(
            partial_y, residual_x, post_norm, next_norm, contribution, out_dtype
        )

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        if self._use_p2p and not (tensor.dtype == torch.float32 and _nccl_fp32) and self.fallback.can_direct_all_reduce(tensor):
            self.fallback.all_reduce(tensor, contribution)
            return
        # fp32 payloads normally go over a bf16 wire like the native backend; EXL3_TP_NCCL_FP32=1
        # reduces them in fp32 (A/B testing of the wire rounding)
        if tensor.dtype == torch.float32 and not _nccl_fp32:
            temp = tensor.to(torch.bfloat16)
            dist.all_reduce(temp, async_op = False)
            temp = temp.to(torch.float32)
            tensor.copy_(temp)
        else:
            dist.all_reduce(tensor, async_op = False)


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self.fallback.gather(tensor, out_tensor, gather_devices, out_device, ldims)

        # dst_rank = self.active_devices.index(out_device)
        # d_ldims = [0] * (max(self.active_devices) + 1)
        # for d, m in zip(gather_devices, ldims):
        #     d_ldims[d] = m
        # ldims = [d_ldims[d] for d in self.active_devices]
        #
        # if self.rank == dst_rank:
        #     od = 0
        #     for src, ldim in enumerate(ldims):
        #         if ldim == 0:
        #             continue
        #         out_slice = out_tensor[..., od : od + ldim]
        #         od += ldim
        #         if src == self.rank:
        #             out_slice.copy(tensor)
        #         else:
        #             # print(f"rank {self.rank} recv {out_slice.shape[-1]} from {src}")
        #             rbuf = torch.empty_like(out_slice)
        #             dist.recv(rbuf, src = src)
        #             out_slice.copy_(rbuf)
        # elif tensor.shape[-1] > 0:
        #     # print(f"rank {self.rank} send {tensor.shape[-1]} to {dst_rank}")
        #     dist.send(tensor, dst = dst_rank)


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self.fallback.gather_small(tensor, out_tensor, gather_devices, out_device, ldims)


    def run_cpu_reduce_jobs(self):
        pass


    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNative(TPBackend):

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
        cpu: bool = False
    ):
        """
        Native shared-memory tensor-parallel communication backend.

        The master process creates five named shared-memory regions and all other workers open them by UUID:
        G stores global synchronization state for the custom process-group primitives, B is the main bulk transfer
        buffer for large broadcast/gather payloads, R is reserved for CPU-assisted all-reduce staging, and S is a
        small buffer for tiny gathers. LL is dedicated to low-latency broadcasts so consumers can acknowledge and
        exit without blocking other collectives. CUDA workers register these buffers as pinned host memory.

        all_reduce() currently routes through pg_all_reduce_cpu(): GPU workers publish their contributions into the
        R buffer, a designated CPU helper performs the reduction over host memory, and workers copy the reduced
        result back. This avoids relying on NCCL for the native backend, at the cost of PCIe traffic and CPU work.
        """

        self.uuid = uuid
        self.shm_g_name = uuid + "_g"
        self.shm_b_name = uuid + "_b"
        self.shm_r_name = uuid + "_r"
        self.shm_s_name = uuid + "_s"
        self.shm_ll_name = uuid + "_ll"
        self.shm_d_name = uuid + "_d"
        self.shm_p2p_name = uuid + "_p2p"
        self.device = device
        self.max_num_devices = max(active_devices) + 1
        self.active_devices = active_devices
        self.sorted_devices = sorted(active_devices)
        self.world_size = len(active_devices)
        self.rank = self.sorted_devices.index(device) if device >= 0 else -1
        self.shbuf_size = shbuf_size
        self.master = master
        self.cpu = cpu
        self.cpu_is_pinned = False

        # Direct CUDA IPC P2P state (initialized after SHM setup on CUDA ranks only)
        self._p2p_wanted = bool(
            _direct_ar_env and
            _p2p_ar_env and
            not _no_p2p_copy_env and
            not self.cpu and
            getattr(ext, "HAS_TP_P2P_AR", False) and
            2 <= self.world_size <= getattr(ext, "P2P_MAX_RANKS", 0) and
            not torch.version.hip
        )
        self.shm_p2p = None
        self.buf_p2p = None
        self.p2p_enabled = False
        self.p2p_local_ptr = 0
        self.p2p_peer_ptrs = []
        self.p2p_p0 = 0
        self.p2p_p1 = 0
        self.p2p_p2 = 0
        self.p2p_p3 = 0
        self.p2p_stage = 0

        # Direct GPU-SHM decode all-reduce bypasses the CPU helper process for small world sizes:
        # for 2 GPUs each GPU reads/writes 1x payload (same PCIe traffic, zero CPU hop); for 3-4 GPUs
        # direct all-to-all still wins at small decode vectors before fan-in favors the CPU helper.
        if _direct_ar_env and self.world_size == 2:
            self.direct_max_wire = DIRECT_REDUCE_SLOT_BYTES
        elif _direct_ar_env and self.world_size == 3:
            self.direct_max_wire = 16 * 1024
        elif _direct_ar_env and self.world_size == 4:
            self.direct_max_wire = 8 * 1024
        else:
            self.direct_max_wire = 0
        self.direct_stage = 0
        self._defer_collect = False
        self._deferred_collect = None

        size_g = GLOBALS_SIZE
        size_b = self.shbuf_size
        size_r = SHBUF_SIZE_R
        size_s = SHBUF_SIZE_S
        size_ll = SHBUF_SIZE_LL
        size_d = self.world_size * DIRECT_REDUCE_SLOTS * DIRECT_REDUCE_SLOT_BYTES if self.direct_max_wire > 0 else 0

        if master:
            log_tp(device, f"Creating SHMs")
            self.shm_g = shared_memory.SharedMemory(create = True, size = size_g, name = self.shm_g_name)
            log_tp(device, f"Created SHM: {self.shm_g_name}, {size_g} bytes")
            self.shm_b = shared_memory.SharedMemory(create = True, size = size_b, name = self.shm_b_name)
            log_tp(device, f"Created SHM: {self.shm_b_name}, {size_b} bytes")
            self.shm_r = shared_memory.SharedMemory(create = True, size = size_r, name = self.shm_r_name)
            log_tp(device, f"Created SHM: {self.shm_r_name}, {size_r} bytes")
            self.shm_s = shared_memory.SharedMemory(create = True, size = size_s, name = self.shm_s_name)
            log_tp(device, f"Created SHM: {self.shm_s_name}, {size_s} bytes")
            self.shm_ll = shared_memory.SharedMemory(create = True, size = size_ll, name = self.shm_ll_name)
            log_tp(device, f"Created SHM: {self.shm_ll_name}, {size_ll} bytes")
            self.shm_d = shared_memory.SharedMemory(create = True, size = size_d, name = self.shm_d_name) if size_d else None
            if self.shm_d is not None:
                log_tp(device, f"Created SHM: {self.shm_d_name}, {size_d} bytes")
            self.buf_g = np.ndarray((size_g,), dtype = np.uint8, buffer = self.shm_g.buf)
            self.buf_b = np.ndarray((size_b,), dtype = np.uint8, buffer = self.shm_b.buf)
            self.buf_r = np.ndarray((size_r,), dtype = np.uint8, buffer = self.shm_r.buf)
            self.buf_s = np.ndarray((size_s,), dtype = np.uint8, buffer = self.shm_s.buf)
            self.buf_ll = np.ndarray((size_ll,), dtype = np.uint8, buffer = self.shm_ll.buf)
            self.buf_g[:] = 0
            self.buf_b[: size_b: 4096] = 0
            self.buf_r[:] = 0
            self.buf_s[:] = 0
            self.buf_ll[:] = 0
            if self.shm_d is not None:
                self.buf_d = np.ndarray((size_d,), dtype = np.uint8, buffer = self.shm_d.buf)
                self.buf_d[:] = 0
            if self._p2p_wanted:
                self.shm_p2p = shared_memory.SharedMemory(create = True, size = P2P_SHM_SIZE, name = self.shm_p2p_name)
                log_tp(device, f"Created SHM: {self.shm_p2p_name}, {P2P_SHM_SIZE} bytes")
                self.buf_p2p = np.ndarray((P2P_SHM_SIZE,), dtype = np.uint8, buffer = self.shm_p2p.buf)
                self.buf_p2p[:] = 0
                np.ndarray((1,), dtype = np.uint32, buffer = self.shm_p2p.buf, offset = 0)[0] = P2P_SHM_MAGIC
        else:
            self.shm_g = None
            self.shm_b = None
            self.shm_r = None
            self.shm_s = None
            self.shm_ll = None
            self.shm_d = None
            self.shm_p2p = None
            deadline = time.time() + 15
            log_tp(device, f"Opening SHMs")
            first_fnf = True
            while True:
                try:
                    if self.shm_g is None:
                        self.shm_g = shared_memory.SharedMemory(name = self.shm_g_name)
                        log_tp(device, f"Opened SHM {self.shm_g_name}")
                    if self.shm_b is None:
                        self.shm_b = shared_memory.SharedMemory(name = self.shm_b_name)
                        log_tp(device, f"Opened SHM {self.shm_b_name}")
                    if self.shm_r is None:
                        self.shm_r = shared_memory.SharedMemory(name = self.shm_r_name)
                        log_tp(device, f"Opened SHM {self.shm_r_name}")
                    if self.shm_s is None:
                        self.shm_s = shared_memory.SharedMemory(name = self.shm_s_name)
                        log_tp(device, f"Opened SHM {self.shm_s_name}")
                    if self.shm_ll is None:
                        self.shm_ll = shared_memory.SharedMemory(name = self.shm_ll_name)
                        log_tp(device, f"Opened SHM {self.shm_ll_name}")
                    if size_d and self.shm_d is None:
                        self.shm_d = shared_memory.SharedMemory(name = self.shm_d_name)
                        log_tp(device, f"Opened SHM {self.shm_d_name}")
                    if self._p2p_wanted and self.shm_p2p is None:
                        self.shm_p2p = shared_memory.SharedMemory(name = self.shm_p2p_name)
                        log_tp(device, f"Opened SHM {self.shm_p2p_name}")
                    break
                except (FileNotFoundError, ValueError):
                    # ValueError ("cannot mmap an empty file"): the master has created the name but not sized it yet
                    if first_fnf:
                        log_tp(device, f"Waiting for SHM to appear")
                        first_fnf = False
                    if time.time() > deadline:
                        log_tp(device, f"Timeout opening SHM")
                        raise TimeoutError("Timeout waiting for master process to create SHM")
                    time.sleep(0.05)

        # Create local tensors/flags
        if self.device >= 0:
            self.abort_flag = torch.zeros((1,), device = self.device, dtype = torch.int)
        else:
            self.abort_flag = None

        # Create pinned, shared tensors
        def get_local_tensor(shm_buf, _buffer_size):
            np_view = np.ndarray(
                shape = (_buffer_size,),
                dtype = np.uint8,
                buffer = shm_buf,
                offset = 0,
            )
            return torch.as_tensor(np_view)
        self.tensor_g = get_local_tensor(self.shm_g.buf, size_g)
        self.tensor_b = get_local_tensor(self.shm_b.buf, size_b)
        self.tensor_r = get_local_tensor(self.shm_r.buf, size_r)
        self.tensor_s = get_local_tensor(self.shm_s.buf, size_s)
        self.tensor_ll = get_local_tensor(self.shm_ll.buf, size_ll)
        self.tensor_d = get_local_tensor(self.shm_d.buf, size_d) if self.shm_d is not None else None
        self.ptr_g = self.tensor_g.data_ptr()
        self.ptr_b = self.tensor_b.data_ptr()
        self.ptr_r = self.tensor_r.data_ptr()
        self.ptr_s = self.tensor_s.data_ptr()
        self.ptr_ll = self.tensor_ll.data_ptr()
        self.ptr_d = self.tensor_d.data_ptr() if self.tensor_d is not None else 0
        # Register the shared regions as pinned, mapped host memory and get the device-side aliases to pass to
        # kernels. On Linux desktop the alias equals the host pointer, but under WDDM (native Windows, and
        # potentially WSL2) the host pointer is not directly usable in kernels and the alias must be used instead.
        # The CPU helper process keeps the host pointers; it never launches kernels.
        self.dev_g = self.ptr_g
        self.dev_b = self.ptr_b
        self.dev_r = self.ptr_r
        self.dev_s = self.ptr_s
        self.dev_ll = self.ptr_ll
        self.dev_d = self.ptr_d
        if not self.cpu:
            def register(name, ptr, nbytes):
                log_tp(device, f"Host register {name}")
                cuda_host_register(ptr, nbytes, flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED)
                try:
                    dev_ptr = cuda_host_get_device_pointer(ptr)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"Tensor-parallel shared buffer {name} ({nbytes} bytes) was pinned but could not be mapped "
                        f"for GPU access. The native TP collectives require GPU-mappable shared host memory, which "
                        f"this platform/driver does not provide for this region."
                    ) from e
                if dev_ptr != ptr:
                    log_tp(device, f"Host register {name}: device alias {hex(dev_ptr)} != host ptr {hex(ptr)}")
                return dev_ptr

            if self.device >= 0:
                attr = cuda_device_get_attribute(CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, self.device)
                log_tp(device, f"canUseHostPointerForRegisteredMem = {attr}")

            self.dev_g = register("G", self.ptr_g, self.tensor_g.numel())
            self.dev_b = register("B", self.ptr_b, self.tensor_b.numel())
            self.dev_r = register("R", self.ptr_r, self.tensor_r.numel())
            self.dev_s = register("S", self.ptr_s, self.tensor_s.numel())
            self.dev_ll = register("LL", self.ptr_ll, self.tensor_ll.numel())
            if self.tensor_d is not None:
                self.dev_d = register("D", self.ptr_d, self.tensor_d.numel())

        # Init global context
        if master:
            log_tp(device, f"Initializing global context")
            ext.pg_init_context(self.ptr_g)

        # Direct NVLink / CUDA IPC P2P handshake (over shm_p2p, independent of PGContext)
        if self._p2p_wanted and self.shm_p2p is not None:
            self._init_p2p()


    def _p2p_u32_slot(self, offset: int) -> np.ndarray:
        return np.ndarray((self.world_size,), dtype = np.uint32, buffer = self.shm_p2p.buf, offset = offset)

    def _p2p_barrier_status(self, offset: int, my_val: int, timeout: float = 15.0) -> list[int] | None:
        arr = self._p2p_u32_slot(offset)
        arr[self.rank] = my_val
        deadline = time.monotonic() + timeout
        while True:
            vals = [int(arr[r]) for r in range(self.world_size)]
            if all(v != 0 for v in vals):
                return vals
            if time.monotonic() > deadline:
                return None
            time.sleep(0.0005)

    def _p2p_cleanup_handles(self, sync_stream: bool = False, sync_close: bool = True, timeout: float = 5.0):
        if sync_stream and (self.p2p_enabled or self.p2p_local_ptr or self.p2p_peer_ptrs):
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
            if self.shm_p2p is not None:
                self._p2p_barrier_status(P2P_OFF_CLOSE1, 1, timeout = timeout)
        for r, ptr in enumerate(self.p2p_peer_ptrs):
            if ptr and r != self.rank:
                ext.cuda_p2p_close_handle(self.device, ptr)
        self.p2p_peer_ptrs = []
        if sync_close and self.shm_p2p is not None:
            self._p2p_barrier_status(P2P_OFF_CLOSE2, 1, timeout = timeout)
        if self.p2p_local_ptr:
            ext.cuda_p2p_free(self.device, self.p2p_local_ptr)
            self.p2p_local_ptr = 0
        self.p2p_p0 = self.p2p_p1 = self.p2p_p2 = self.p2p_p3 = 0
        self.p2p_enabled = False

    def _init_p2p(self):
        # Wait for master to finish zeroing shm_p2p before reading any handshake fields
        magic_arr = np.ndarray((1,), dtype = np.uint32, buffer = self.shm_p2p.buf, offset = 0)
        deadline = time.monotonic() + 15.0
        while int(magic_arr[0]) != P2P_SHM_MAGIC:
            if time.monotonic() > deadline:
                log_tp(self.device, "P2P init: timeout waiting for shm_p2p magic")
                return
            time.sleep(0.0005)

        self.buf_p2p = np.ndarray((P2P_SHM_SIZE,), dtype = np.uint8, buffer = self.shm_p2p.buf)

        # Phase 1: Verify full-mesh peer access across all participating GPUs
        can_all = all(
            ext.cuda_p2p_can_access(self.device, d)
            for d in self.sorted_devices if d != self.device
        )
        vals = self._p2p_barrier_status(P2P_OFF_CAN, 1 if can_all else 2)
        if vals is None or not all(v == 1 for v in vals):
            log_tp(self.device, f"P2P init: peer access unavailable across mesh ({vals}); using SHM fallback")
            return

        # Phase 2: Enable peer access, allocate raw CUDA VRAM arena, export 64-byte IPC handle
        arena_bytes = ext.p2p_arena_bytes(self.world_size)
        canary_off = ext.p2p_canary_offset(self.world_size)
        alloc_ok = False
        try:
            for d in self.sorted_devices:
                if d != self.device:
                    if not ext.cuda_p2p_enable_access(self.device, d):
                        raise RuntimeError(f"cudaDeviceEnablePeerAccess({self.device}->{d}) failed")
            local_ptr, handle_bytes = ext.cuda_p2p_alloc_and_export(self.device, arena_bytes)
            if len(handle_bytes) != P2P_HANDLE_BYTES:
                ext.cuda_p2p_free(self.device, local_ptr)
                raise RuntimeError(f"Unexpected IPC handle size {len(handle_bytes)}")
            self.p2p_local_ptr = local_ptr
            h_off = P2P_OFF_HANDLES + self.rank * P2P_HANDLE_BYTES
            self.buf_p2p[h_off : h_off + P2P_HANDLE_BYTES] = np.frombuffer(handle_bytes, dtype = np.uint8)
            alloc_ok = True
        except Exception as e:
            log_tp(self.device, f"P2P init: alloc/export failed: {e}")

        vals = self._p2p_barrier_status(P2P_OFF_ALLOC, 1 if alloc_ok else 2)
        if vals is None or not all(v == 1 for v in vals):
            self._p2p_cleanup_handles(sync_stream = False, sync_close = False)
            log_tp(self.device, f"P2P init: alloc/export consensus failed ({vals}); using SHM fallback")
            return

        # Phase 3: Open all peers' IPC handles and execute live GPU-to-GPU P2P canary write
        push_ok = False
        try:
            peer_ptrs = [0] * self.world_size
            for r in range(self.world_size):
                if r == self.rank:
                    peer_ptrs[r] = self.p2p_local_ptr
                else:
                    h_off = P2P_OFF_HANDLES + r * P2P_HANDLE_BYTES
                    h_bytes = bytes(self.buf_p2p[h_off : h_off + P2P_HANDLE_BYTES])
                    peer_ptrs[r] = ext.cuda_p2p_open_handle(self.device, h_bytes)
            self.p2p_peer_ptrs = peer_ptrs
            push_ok = ext.cuda_p2p_push_canary(
                self.device, self.world_size, self.rank, self.p2p_peer_ptrs, canary_off
            )
        except Exception as e:
            log_tp(self.device, f"P2P init: open/canary push failed: {e}")

        vals = self._p2p_barrier_status(P2P_OFF_CANARY_PUSH, 1 if push_ok else 2)
        if vals is None or not all(v == 1 for v in vals):
            self._p2p_cleanup_handles(sync_stream = False, sync_close = vals is not None, timeout = 2.0)
            log_tp(self.device, f"P2P init: canary push consensus failed ({vals}); using SHM fallback")
            return

        # Phase 4: Verify all peers' P2P-written canaries arrived intact in our local VRAM
        verify_ok = ext.cuda_p2p_verify_canaries(
            self.device, self.world_size, self.p2p_local_ptr, canary_off
        )
        vals = self._p2p_barrier_status(P2P_OFF_CANARY_OK, 1 if verify_ok else 2)
        if vals is None or not all(v == 1 for v in vals):
            self._p2p_cleanup_handles(sync_stream = False, sync_close = vals is not None, timeout = 2.0)
            log_tp(self.device, f"P2P init: canary verify failed ({vals}); using SHM fallback")
            return

        self.p2p_enabled = True
        self.p2p_p0 = self.p2p_peer_ptrs[0] if self.world_size > 0 else 0
        self.p2p_p1 = self.p2p_peer_ptrs[1] if self.world_size > 1 else 0
        self.p2p_p2 = self.p2p_peer_ptrs[2] if self.world_size > 2 else 0
        self.p2p_p3 = self.p2p_peer_ptrs[3] if self.world_size > 3 else 0
        if _direct_ar_env:
            self.direct_max_wire = ext.P2P_REDUCE_SLOT_BYTES
        log_tp(
            self.device,
            f"P2P init: enabled direct NVLink/IPC all-reduce "
            f"(world={self.world_size}, slot={ext.P2P_REDUCE_SLOT_BYTES // 1024}KB, "
            f"arena={arena_bytes / (1024 * 1024):.2f}MB/gpu)"
        )


    def close(self):
        if self.p2p_enabled or self.p2p_local_ptr or self.p2p_peer_ptrs:
            self._p2p_cleanup_handles(sync_stream = True, sync_close = True, timeout = 5.0)
        if not self.cpu:
            log_tp(self.device, f"Host unregister G")
            cuda_host_unregister(self.ptr_g)
            log_tp(self.device, f"Host unregister B")
            cuda_host_unregister(self.ptr_b)
            log_tp(self.device, f"Host unregister R")
            cuda_host_unregister(self.ptr_r)
            log_tp(self.device, f"Host unregister S")
            cuda_host_unregister(self.ptr_s)
            log_tp(self.device, f"Host unregister LL")
            cuda_host_unregister(self.ptr_ll)
            if self.tensor_d is not None:
                log_tp(self.device, f"Host unregister D")
                cuda_host_unregister(self.ptr_d)
        self.shm_g.close()
        log_tp(self.device, f"Closed {self.shm_g_name}")
        self.shm_b.close()
        log_tp(self.device, f"Closed {self.shm_b_name}")
        self.shm_r.close()
        log_tp(self.device, f"Closed {self.shm_r_name}")
        self.shm_s.close()
        log_tp(self.device, f"Closed {self.shm_s_name}")
        self.shm_ll.close()
        log_tp(self.device, f"Closed {self.shm_ll_name}")
        if self.shm_d is not None:
            self.shm_d.close()
            log_tp(self.device, f"Closed {self.shm_d_name}")
        if self.shm_p2p is not None:
            self.buf_p2p = None
            self.shm_p2p.close()
            log_tp(self.device, f"Closed {self.shm_p2p_name}")
        if self.master:
            log_tp(self.device, f"Master unlink G")
            self.shm_g.unlink()
            log_tp(self.device, f"Master unlink B")
            self.shm_b.unlink()
            log_tp(self.device, f"Master unlink R")
            self.shm_r.unlink()
            log_tp(self.device, f"Master unlink S")
            self.shm_s.unlink()
            log_tp(self.device, f"Master unlink LL")
            self.shm_ll.unlink()
            if self.shm_d is not None:
                log_tp(self.device, f"Master unlink D")
                self.shm_d.unlink()
            if self.shm_p2p is not None:
                log_tp(self.device, f"Master unlink P2P")
                self.shm_p2p.unlink()


    def fwd_barrier(self):
        ext.pg_barrier(self.ptr_g, self.dev_g, self.active_devices, self.device, self.abort_flag)


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        if tensor.numel() * tensor.element_size() <= 2048:
            ext.pg_broadcast_ll(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_ll,
                SHBUF_SIZE_LL,
                self.abort_flag
            )
        else:
            ext.pg_broadcast(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_b,
                self.shbuf_size,
                self.abort_flag
            )


    def can_direct_all_reduce(self, tensor: torch.Tensor) -> bool:
        if self.direct_max_wire <= 0:
            return False
        n = tensor.numel()
        if n == 0 or (n & 7) != 0 or n * 2 > self.direct_max_wire:
            return False
        if not tensor.is_contiguous() or (tensor.data_ptr() & 15) != 0:
            return False
        dt = tensor.dtype
        if dt == torch.half and _no_fp16_wire_env:
            return False
        return dt in (torch.float, torch.half, torch.bfloat16)

    def supports_fused_ar_rmsnorm(self, x: torch.Tensor) -> bool:
        if not _fused_ar_norm_env or self.direct_max_wire <= 0:
            return False
        n = x.numel()
        return (
            n > 0 and n * 2 <= self.direct_max_wire and
            x.is_contiguous() and (x.data_ptr() & 15) == 0 and
            (x.shape[-1] & 7) == 0 and
            x.dtype in (torch.float, torch.half)
        )

    def supports_fused_ar_post_rmsnorm(self, x: torch.Tensor) -> bool:
        return self.p2p_enabled and self.supports_fused_ar_rmsnorm(x)

    def arm_defer_all_reduce(self, armed: bool):
        self._defer_collect = armed
        if armed:
            self._deferred_collect = None

    def try_defer_all_reduce(self, tensor: torch.Tensor, contribution: bool) -> bool:
        if self._defer_collect and self.can_direct_all_reduce(tensor):
            self._defer_collect = False
            self._deferred_collect = (tensor, contribution)
            return True
        return False

    def take_deferred_all_reduce(self):
        d = self._deferred_collect
        self._deferred_collect = None
        return d

    def _can_p2p_all_reduce(self, tensor: torch.Tensor) -> bool:
        if not self.p2p_enabled:
            return False
        n = tensor.numel()
        if n == 0 or (n & 7) != 0 or not tensor.is_contiguous() or (tensor.data_ptr() & 15) != 0:
            return False
        dt = tensor.dtype
        if dt == torch.half and _no_fp16_wire_env:
            return False
        return dt in (torch.float, torch.half, torch.bfloat16)

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        if self._can_p2p_all_reduce(tensor):
            self.p2p_stage = ext.pg_all_reduce_p2p(
                self.ptr_g,
                self.dev_g,
                self.world_size,
                self.rank,
                self.device,
                tensor,
                contribution,
                self.p2p_p0,
                self.p2p_p1,
                self.p2p_p2,
                self.p2p_p3,
                self.p2p_stage,
                self.abort_flag,
            )
            return
        if self.can_direct_all_reduce(tensor):
            stage = self.direct_stage
            self.direct_stage = (stage + 1) & 0x7fffffff
            ext.pg_all_reduce_direct(
                self.ptr_g,
                self.dev_g,
                self.world_size,
                self.rank,
                self.device,
                tensor,
                contribution,
                self.dev_d,
                stage,
                self.abort_flag,
            )
            return
        ext.pg_all_reduce_cpu(
            self.ptr_g,
            self.dev_g,
            self.active_devices,
            self.device,
            self.active_devices[0],
            tensor,
            contribution,
            self.dev_r,
            SHBUF_SIZE_R,
            self.master,
            self.abort_flag
        )

    def all_reduce_resid_rmsnorm(
        self,
        partial_y: torch.Tensor,
        residual_x: torch.Tensor,
        norm,
        contribution: bool = True,
        out_dtype: torch.dtype = torch.half,
    ) -> torch.Tensor:
        y_norm = torch.empty(partial_y.shape, dtype = out_dtype, device = partial_y.device)
        if self.p2p_enabled:
            self.p2p_stage = ext.pg_all_reduce_p2p_resid_rmsnorm(
                self.ptr_g,
                self.dev_g,
                self.world_size,
                self.rank,
                self.device,
                partial_y,
                residual_x,
                norm.weight,
                y_norm,
                norm.rms_norm_eps,
                norm.constant_bias,
                norm.constant_scale,
                contribution,
                self.p2p_p0,
                self.p2p_p1,
                self.p2p_p2,
                self.p2p_p3,
                self.p2p_stage,
                self.abort_flag,
            )
            return y_norm
        stage = self.direct_stage
        self.direct_stage = (stage + 1) & 0x7fffffff
        ext.pg_all_reduce_direct_resid_rmsnorm(
            self.ptr_g,
            self.dev_g,
            self.world_size,
            self.rank,
            self.device,
            partial_y,
            residual_x,
            norm.weight,
            y_norm,
            norm.rms_norm_eps,
            norm.constant_bias,
            norm.constant_scale,
            contribution,
            self.dev_d,
            stage,
            self.abort_flag,
        )
        return y_norm


    def all_reduce_post_rmsnorm(
        self,
        partial_y: torch.Tensor,
        residual_x: torch.Tensor,
        post_norm,
        next_norm = None,
        contribution: bool = True,
        out_dtype: torch.dtype = torch.half,
    ) -> torch.Tensor | None:
        if next_norm is not None:
            y_next = torch.empty(partial_y.shape, dtype = out_dtype, device = partial_y.device)
            pre_w = next_norm.weight
            pre_eps = next_norm.rms_norm_eps
            pre_bias = next_norm.constant_bias
            pre_scale = next_norm.constant_scale
        else:
            y_next = None
            pre_w = None
            pre_eps = 1e-6
            pre_bias = 0.0
            pre_scale = 1.0
        self.p2p_stage = ext.pg_all_reduce_p2p_post_rmsnorm(
            self.ptr_g,
            self.dev_g,
            self.world_size,
            self.rank,
            self.device,
            partial_y,
            residual_x,
            post_norm.weight,
            post_norm.rms_norm_eps,
            post_norm.constant_bias,
            post_norm.constant_scale,
            pre_w,
            y_next,
            pre_eps,
            pre_bias,
            pre_scale,
            contribution,
            self.p2p_p0,
            self.p2p_p1,
            self.p2p_p2,
            self.p2p_p3,
            self.p2p_stage,
            self.abort_flag,
        )
        return y_next


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_b,
            self.shbuf_size,
            self.abort_flag
        )


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather small: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather small: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather_small(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_s,
            SHBUF_SIZE_S,
            self.abort_flag
        )


    def run_cpu_reduce_jobs(self):
        # if not self.cpu_is_pinned:
        #     set_process_priority_and_affinity()
        #     self.cpu_is_pinned = True
        ext.run_cpu_reduce_jobs(
            self.ptr_g,
            self.ptr_r,
            SHBUF_SIZE_R,
        )


    def end_cpu_reduce_jobs(self):
        if self.master:
            ext.end_cpu_reduce_jobs(
                self.ptr_g,
            )
