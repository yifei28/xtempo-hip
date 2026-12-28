#include "runtime.h"

#include <stdbool.h>
#include <stdint.h>

// Device pointers are opaque addresses owned by the simulator.
static CUdeviceptr address(const void *ptr) {
    return (CUdeviceptr)(uintptr_t)ptr;
}

hipError_t hipMemGetInfo(size_t *available, size_t *total) {
    HIP_TRY(ensure_context());
    size_t free_bytes, total_bytes;
    HIP_TRY(from_cuda(cuMemGetInfo(&free_bytes, &total_bytes)));
    if (available) *available = free_bytes;
    if (total) *total = total_bytes;
    return hipSuccess;
}

static hipError_t allocate(void **ptr, size_t bytes, bool async, hipStream_t stream) {
    if (!ptr)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    *ptr = NULL;
    if (!bytes)
        return hipSuccess;
    CUdeviceptr device;
    CUresult result = async ? cuMemAllocAsync(&device, bytes, as_stream(stream))
                            : cuMemAlloc(&device, bytes);
    HIP_TRY(from_cuda(result));
    *ptr = (void *)(uintptr_t)device;
    return hipSuccess;
}

hipError_t hipMalloc(void **ptr, size_t bytes) {
    return allocate(ptr, bytes, false, NULL);
}

hipError_t hipMallocAsync(void **ptr, size_t bytes, hipStream_t stream) {
    return allocate(ptr, bytes, true, stream);
}

hipError_t hipFree(void *ptr) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemFree(address(ptr)));
}

hipError_t hipFreeAsync(void *ptr, hipStream_t stream) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemFreeAsync(address(ptr), as_stream(stream)));
}

hipError_t hipHostMalloc(void **ptr, size_t bytes, unsigned flags) {
    const unsigned supported = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocWriteCombined;
    const unsigned unsupported = hipHostMallocUncached | hipHostMallocNumaUser |
                                 hipHostMallocCoherent | hipHostMallocNonCoherent;
    if (!ptr || (flags & ~(supported | unsupported)))
        return record_error(hipErrorInvalidValue);
    if (flags & unsupported)
        return record_error(hipErrorNotSupported);
    HIP_TRY(ensure_context());
    *ptr = NULL;
    return bytes ? from_cuda(cuMemHostAlloc(ptr, bytes, flags)) : hipSuccess;
}

hipError_t hipHostAlloc(void **ptr, size_t bytes, unsigned flags) {
    return hipHostMalloc(ptr, bytes, flags);
}

hipError_t hipMallocHost(void **ptr, size_t bytes) {
    return hipHostMalloc(ptr, bytes, hipHostMallocDefault);
}

hipError_t hipMemAllocHost(void **ptr, size_t bytes) {
    return hipHostMalloc(ptr, bytes, hipHostMallocDefault);
}

hipError_t hipHostFree(void *ptr) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemFreeHost(ptr));
}

hipError_t hipFreeHost(void *ptr) {
    return hipHostFree(ptr);
}

hipError_t hipHostRegister(void *ptr, size_t bytes, unsigned flags) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemHostRegister(ptr, bytes, flags));
}

hipError_t hipHostUnregister(void *ptr) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemHostUnregister(ptr));
}

hipError_t hipHostGetDevicePointer(void **device, void *host, unsigned flags) {
    if (!device)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUdeviceptr alias;
    HIP_TRY(from_cuda(cuMemHostGetDevicePointer(&alias, host, flags)));
    *device = (void *)(uintptr_t)alias;
    return hipSuccess;
}

hipError_t hipHostGetFlags(unsigned *flags, void *ptr) {
    HIP_TRY(ensure_context());
    return from_cuda(cuMemHostGetFlags(flags, ptr));
}

hipError_t hipPointerGetAttributes(hipPointerAttribute_t *attrs, const void *ptr) {
    if (!attrs)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    *attrs = (hipPointerAttribute_t){.device = hipInvalidDeviceId};
    CUmemorytype type;
    CUdeviceptr alias;
    CUpointer_attribute fields[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                    CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
                                    CU_POINTER_ATTRIBUTE_HOST_POINTER,
                                    CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL};
    void *values[] = {&type, &alias, &attrs->hostPointer, &attrs->device};
    HIP_TRY(from_cuda(cuPointerGetAttributes(4, fields, values, address(ptr))));
    attrs->devicePointer = (void *)(uintptr_t)alias;
    if (type == CU_MEMORYTYPE_HOST) {
        attrs->type = hipMemoryTypeHost;
        return hipHostGetFlags(&attrs->allocationFlags, attrs->hostPointer);
    }
    // ROCm 7.2.3 reports ordinary host pointers as unregistered.
    attrs->type = type == CU_MEMORYTYPE_DEVICE ? hipMemoryTypeDevice : hipMemoryTypeUnregistered;
    return hipSuccess;
}

hipError_t hipMemGetAddressRange(hipDeviceptr_t *base, size_t *bytes, hipDeviceptr_t ptr) {
    HIP_TRY(ensure_context());
    CUdeviceptr start;
    HIP_TRY(from_cuda(cuPointerGetAttribute(&start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                            address(ptr))));
    if (bytes)
        HIP_TRY(from_cuda(cuPointerGetAttribute(bytes, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
                                                address(ptr))));
    if (base) *base = (void *)(uintptr_t)start;
    return hipSuccess;
}

hipError_t hipMemPtrGetInfo(void *ptr, size_t *bytes) {
    if (!bytes)
        return record_error(hipErrorInvalidValue);
    if (!ptr) {
        *bytes = 0;
        return hipSuccess;
    }
    HIP_TRY(ensure_context());
    return from_cuda(cuPointerGetAttribute(bytes, CU_POINTER_ATTRIBUTE_RANGE_SIZE, address(ptr)));
}

hipError_t hipPointerGetAttribute(void *data, hipPointer_attribute field, hipDeviceptr_t ptr) {
    if (!data || !ptr)
        return record_error(hipErrorInvalidValue);
    if (field == HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR)
        return hipMemGetAddressRange(data, NULL, ptr);
    if (field == HIP_POINTER_ATTRIBUTE_RANGE_SIZE)
        return hipMemPtrGetInfo(ptr, data);
    hipPointerAttribute_t attrs;
    HIP_TRY(hipPointerGetAttributes(&attrs, ptr));
    if (attrs.type == hipMemoryTypeUnregistered)
        return record_error(hipErrorInvalidValue);
    switch (field) {
    case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE:
        *(unsigned *)data = attrs.type;
        break;
    case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER:
        *(void **)data = attrs.devicePointer;
        if (!attrs.devicePointer) return record_error(hipErrorNotSupported);
        break;
    case HIP_POINTER_ATTRIBUTE_HOST_POINTER:
        *(void **)data = attrs.hostPointer;
        if (!attrs.hostPointer) return record_error(hipErrorInvalidValue);
        break;
    case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
        *(int *)data = attrs.device;
        break;
    case HIP_POINTER_ATTRIBUTE_IS_MANAGED:
        *(bool *)data = attrs.isManaged;
        break;
    default:
        return record_error(hipErrorNotSupported);
    }
    return hipSuccess;
}

static hipError_t copy(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                       bool async, hipStream_t stream) {
    HIP_TRY(ensure_context());
    if (!bytes) return hipSuccess;
    if (!src || !dst) return record_error(hipErrorInvalidValue);
    CUstream queue = as_stream(stream);
    CUdeviceptr to = address(dst), from = address(src);
    CUresult result;
    switch (kind) {
    case hipMemcpyHostToDevice:
        result = async ? cuMemcpyHtoDAsync(to, src, bytes, queue) : cuMemcpyHtoD(to, src, bytes);
        break;
    case hipMemcpyDeviceToHost:
        result = async ? cuMemcpyDtoHAsync(dst, from, bytes, queue) : cuMemcpyDtoH(dst, from, bytes);
        break;
    case hipMemcpyDeviceToDevice:
        result = async ? cuMemcpyDtoDAsync(to, from, bytes, queue) : cuMemcpyDtoD(to, from, bytes);
        break;
    case hipMemcpyHostToHost:
    case hipMemcpyDefault:
        // The backend infers the direction and orders real host copies on the stream.
        result = async ? cuMemcpyAsync(to, from, bytes, queue) : cuMemcpy(to, from, bytes);
        break;
    case hipMemcpyDeviceToDeviceNoCU:
        return record_error(hipErrorNotSupported);
    default:
        return record_error(hipErrorInvalidMemcpyDirection);
    }
    return from_cuda(result);
}

hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, hipMemcpyKind kind) {
    return copy(dst, src, bytes, kind, false, NULL);
}

hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream) {
    return copy(dst, src, bytes, kind, true, stream);
}

hipError_t hipMemcpyWithStream(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                               hipStream_t stream) {
    hipStreamCaptureStatus status;
    HIP_TRY(hipStreamIsCapturing(stream, &status));
    if (status != hipStreamCaptureStatusNone)
        return record_error(hipErrorStreamCaptureUnsupported);
    HIP_TRY(hipMemcpyAsync(dst, src, bytes, kind, stream));
    return hipStreamSynchronize(stream);
}

hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, const void *src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}

hipError_t hipMemcpyDtoH(void *dst, hipDeviceptr_t src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}

hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
}

hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, const void *src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
}

hipError_t hipMemcpyDtoHAsync(void *dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream);
}

hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
}

hipError_t hipMemsetD8(hipDeviceptr_t dst, unsigned char value, size_t count) {
    HIP_TRY(ensure_context());
    if (!count) return hipSuccess;
    return from_cuda(cuMemsetD8(address(dst), value, count));
}

hipError_t hipMemsetD8Async(hipDeviceptr_t dst, unsigned char value, size_t count, hipStream_t stream) {
    HIP_TRY(ensure_context());
    if (!count) return hipSuccess;
    return from_cuda(cuMemsetD8Async(address(dst), value, count, as_stream(stream)));
}

hipError_t hipMemset(void *dst, int value, size_t bytes) {
    return hipMemsetD8(dst, (unsigned char)value, bytes);
}

hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t stream) {
    return hipMemsetD8Async(dst, (unsigned char)value, bytes, stream);
}
