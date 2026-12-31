#pragma once

#include <c10/core/Device.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <optional>

// Lightweight RAII CUDA/HIP device and stream guards backed directly by c10::cuda::ExchangeDevice /
// MaybeSetDevice / getCurrentCUDAStream / setCurrentCUDAStream (exported by libc10_cuda /
// libc10_hip). Avoids <c10/cuda/CUDAGuard.h> -> <c10/cuda/impl/CUDAGuardImpl.h>, whose inline
// virtual methods emit 11 undefined libcudart symbols in every translation unit that includes it.

struct Exl3DeviceGuard
{
    c10::DeviceIndex orig_device = -1;

    explicit Exl3DeviceGuard(c10::DeviceIndex device_index)
    {
        if (device_index >= 0)
        {
            orig_device = c10::cuda::ExchangeDevice(device_index);
            (void) c10::cuda::SetDevice(device_index, true);
        }
    }

    explicit Exl3DeviceGuard(int device_index)
        : Exl3DeviceGuard(static_cast<c10::DeviceIndex>(device_index)) {}

    explicit Exl3DeviceGuard(c10::Device device)
    {
        TORCH_CHECK(device.is_cuda(), "Exl3DeviceGuard: expected a CUDA device, got ", device);
        if (device.index() >= 0)
        {
            orig_device = c10::cuda::ExchangeDevice(device.index());
            (void) c10::cuda::SetDevice(device.index(), true);
        }
    }

    explicit Exl3DeviceGuard(std::optional<c10::Device> device_opt)
    {
        if (device_opt.has_value())
        {
            TORCH_CHECK(device_opt->is_cuda(), "Exl3DeviceGuard: expected a CUDA device, got ", *device_opt);
            if (device_opt->index() >= 0)
            {
                orig_device = c10::cuda::ExchangeDevice(device_opt->index());
                (void) c10::cuda::SetDevice(device_opt->index(), true);
            }
        }
    }

    Exl3DeviceGuard(const Exl3DeviceGuard&) = delete;
    Exl3DeviceGuard& operator=(const Exl3DeviceGuard&) = delete;
    Exl3DeviceGuard(Exl3DeviceGuard&&) = delete;
    Exl3DeviceGuard& operator=(Exl3DeviceGuard&&) = delete;

    ~Exl3DeviceGuard() noexcept
    {
        if (orig_device >= 0)
            (void) c10::cuda::SetDevice(orig_device, true);
    }
};

struct Exl3StreamGuard
{
    c10::DeviceIndex orig_device = -1;
    c10::cuda::CUDAStream orig_stream;

    explicit Exl3StreamGuard(c10::cuda::CUDAStream stream)
        : orig_device(c10::cuda::ExchangeDevice(stream.device_index())),
          orig_stream(c10::cuda::getCurrentCUDAStream(stream.device_index()))
    {
        (void) c10::cuda::SetDevice(stream.device_index(), true);
        c10::cuda::setCurrentCUDAStream(stream);
    }

    Exl3StreamGuard(const Exl3StreamGuard&) = delete;
    Exl3StreamGuard& operator=(const Exl3StreamGuard&) = delete;
    Exl3StreamGuard(Exl3StreamGuard&&) = delete;
    Exl3StreamGuard& operator=(Exl3StreamGuard&&) = delete;

    ~Exl3StreamGuard() noexcept
    {
        c10::cuda::setCurrentCUDAStream(orig_stream);
        if (orig_device >= 0)
            (void) c10::cuda::SetDevice(orig_device, true);
    }
};
