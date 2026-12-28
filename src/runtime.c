#define _GNU_SOURCE
#include "runtime.h"
#include "device.h"
#include <hip/hip_version.h>
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#if HIP_VERSION_MAJOR != 7 || HIP_VERSION_MINOR != 2
#error "This HIP ABI targets ROCm 7.2 headers"
#endif

static _Thread_local hipError_t last_error;
static _Thread_local int bound;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static CUcontext primary;
static CUresult init_result;

hipError_t record_error(hipError_t error) {
    // Since ROCm 7, normal polling must preserve the last actual error.
    if (error != hipSuccess && error != hipErrorNotReady) last_error = error;
    return error;
}

hipError_t hipPeekAtLastError(void) { return last_error; }
hipError_t hipGetLastError(void) {
    hipError_t result = last_error;
    last_error = hipSuccess;
    return result;
}

// Translate only errors the adapter understands. HIP and CUDA do not have
// interchangeable error enums even when some of their numbers coincide.
hipError_t from_cuda(CUresult result) {
    switch (result) {
    case CUDA_SUCCESS: return hipSuccess;
#define MAP(cu, hip) case CUDA_ERROR_##cu: return record_error(hipError##hip)
    MAP(INVALID_VALUE, InvalidValue);
    MAP(OUT_OF_MEMORY, OutOfMemory);
    MAP(NOT_INITIALIZED, NotInitialized);
    MAP(INVALID_DEVICE, InvalidDevice);
    MAP(INVALID_CONTEXT, InvalidContext);
    MAP(INVALID_HANDLE, InvalidHandle);
    MAP(NOT_READY, NotReady);
    MAP(NOT_SUPPORTED, NotSupported);
    MAP(HOST_MEMORY_ALREADY_REGISTERED, HostMemoryAlreadyRegistered);
    MAP(HOST_MEMORY_NOT_REGISTERED, HostMemoryNotRegistered);
    MAP(ILLEGAL_STATE, IllegalState);
    MAP(STREAM_CAPTURE_UNSUPPORTED, StreamCaptureUnsupported);
    MAP(STREAM_CAPTURE_INVALIDATED, StreamCaptureInvalidated);
    MAP(STREAM_CAPTURE_MERGE, StreamCaptureMerge);
    MAP(STREAM_CAPTURE_UNMATCHED, StreamCaptureUnmatched);
    MAP(STREAM_CAPTURE_UNJOINED, StreamCaptureUnjoined);
    MAP(STREAM_CAPTURE_ISOLATION, StreamCaptureIsolation);
    MAP(STREAM_CAPTURE_IMPLICIT, StreamCaptureImplicit);
    MAP(CAPTURED_EVENT, CapturedEvent);
    MAP(STREAM_CAPTURE_WRONG_THREAD, StreamCaptureWrongThread);
#undef MAP
    default: return record_error(hipErrorUnknown);
    }
}

const char *hipGetErrorName(hipError_t error) {
    switch (error) {
    case hipSuccess: return "hipSuccess";
#define NAME(e) case hipError##e: return "hipError" #e
    NAME(InvalidValue); NAME(OutOfMemory); NAME(NotInitialized); NAME(InvalidDevice);
    NAME(InvalidContext); NAME(InvalidHandle); NAME(NotReady); NAME(NotSupported);
    NAME(HostMemoryAlreadyRegistered); NAME(HostMemoryNotRegistered); NAME(IllegalState);
    NAME(StreamCaptureUnsupported); NAME(StreamCaptureInvalidated); NAME(StreamCaptureMerge);
    NAME(StreamCaptureUnmatched); NAME(StreamCaptureUnjoined); NAME(StreamCaptureIsolation);
    NAME(StreamCaptureImplicit); NAME(CapturedEvent); NAME(StreamCaptureWrongThread);
    NAME(NoBinaryForGpu); NAME(InvalidImage); NAME(InvalidConfiguration); NAME(InvalidDeviceFunction);
    NAME(InvalidDevicePointer); NAME(InvalidMemcpyDirection); NAME(NotFound);
#undef NAME
    default: return "hipErrorUnknown";
    }
}

const char *hipGetErrorString(hipError_t error) { return hipGetErrorName(error); }

static void initialize(void) {
    init_result = cuInit(0);
    if (init_result == CUDA_SUCCESS)
        init_result = cuDevicePrimaryCtxRetain(&primary, 0);
}

hipError_t ensure_context(void) {
    if (bound) return hipSuccess;
    pthread_once(&once, initialize);
    HIP_TRY(from_cuda(init_result));
    HIP_TRY(from_cuda(cuCtxSetCurrent(primary)));
    bound = 1;
    return hipSuccess;
}

hipError_t hipInit(unsigned flags) {
    return flags ? record_error(hipErrorInvalidValue) : ensure_context();
}

static hipError_t output(int *out, int value) {
    if (!out) return record_error(hipErrorInvalidValue);
    *out = value;
    return hipSuccess;
}

hipError_t hipDriverGetVersion(int *version) { return output(version, HIP_VERSION); }
hipError_t hipRuntimeGetVersion(int *version) { return output(version, HIP_VERSION); }
hipError_t hipGetDeviceCount(int *count) {
    HIP_TRY(ensure_context());
    return output(count, 1);
}
hipError_t hipSetDevice(int device) {
    return device == 0 ? ensure_context() : record_error(hipErrorInvalidDevice);
}
hipError_t hipDeviceGet(hipDevice_t *out, int ordinal) {
    HIP_TRY(hipSetDevice(ordinal));
    return output(out, ordinal);
}
hipError_t hipGetDevice(int *out) { return hipDeviceGet(out, 0); }

hipError_t hipDeviceSynchronize(void) {
    HIP_TRY(ensure_context());
    return from_cuda(cuCtxSynchronize());
}

static const hipDeviceProp_t device_info = {
    .name = XT_DEVICE_NAME, .uuid = { XT_UUID_BYTES }, .gcnArchName = XT_GFX_ARCH,
    .totalGlobalMem = XT_VRAM_BYTES, .multiProcessorCount = XT_CU_COUNT,
    .warpSize = XT_WAVE_SIZE, .major = 9, .minor = 4,
    .maxThreadsPerBlock = 1024, .maxThreadsPerMultiProcessor = 2048,
    .maxThreadsDim = {1024, 1024, 1024}, .maxGridSize = {INT_MAX, INT_MAX, INT_MAX},
    .sharedMemPerBlock = 65536, .sharedMemPerMultiprocessor = 65536,
    .maxSharedMemoryPerMultiProcessor = 65536, .regsPerBlock = 65536,
    .pciDomainID = XT_PCI_DOMAIN, .pciBusID = XT_PCI_BUS, .pciDeviceID = XT_PCI_DEVICE,
    .concurrentKernels = 1, .streamPrioritiesSupported = 1, .unifiedAddressing = 1,
    .canMapHostMemory = 1, .hostRegisterSupported = 1, .deviceOverlap = 1
};

hipError_t hipGetDeviceProperties(hipDeviceProp_t *properties, int device) {
    HIP_TRY(hipSetDevice(device));
    if (!properties) return record_error(hipErrorInvalidValue);
    *properties = device_info;
    return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int *out, hipDeviceAttribute_t attr, int device) {
    HIP_TRY(hipSetDevice(device));
    if (!out) return record_error(hipErrorInvalidValue);
    switch (attr) {
#define ATTR(id, member) case hipDeviceAttribute##id: return output(out, device_info.member)
    ATTR(MultiprocessorCount, multiProcessorCount);
    ATTR(WarpSize, warpSize);
    ATTR(ComputeCapabilityMajor, major);
    ATTR(ComputeCapabilityMinor, minor);
    ATTR(MaxThreadsPerBlock, maxThreadsPerBlock);
    ATTR(MaxThreadsPerMultiProcessor, maxThreadsPerMultiProcessor);
    ATTR(MaxBlockDimX, maxThreadsDim[0]);
    ATTR(MaxBlockDimY, maxThreadsDim[1]);
    ATTR(MaxBlockDimZ, maxThreadsDim[2]);
    ATTR(MaxGridDimX, maxGridSize[0]);
    ATTR(MaxGridDimY, maxGridSize[1]);
    ATTR(MaxGridDimZ, maxGridSize[2]);
    ATTR(MaxRegistersPerBlock, regsPerBlock);
    ATTR(MaxSharedMemoryPerBlock, sharedMemPerBlock);
    ATTR(SharedMemPerMultiprocessor, sharedMemPerMultiprocessor);
    ATTR(MaxSharedMemoryPerMultiprocessor, maxSharedMemoryPerMultiProcessor);
    ATTR(PciDomainId, pciDomainID);
    ATTR(PciBusId, pciBusID);
    ATTR(PciDeviceId, pciDeviceID);
    case hipDeviceAttributePciChipId: return output(out, XT_PCI_DEVICE_ID);
    case hipDeviceAttributeHostNumaId: return output(out, 0);
    ATTR(ConcurrentKernels, concurrentKernels);
    ATTR(StreamPrioritiesSupported, streamPrioritiesSupported);
    ATTR(UnifiedAddressing, unifiedAddressing);
    ATTR(CanMapHostMemory, canMapHostMemory);
    ATTR(HostRegisterSupported, hostRegisterSupported);
    ATTR(DeviceOverlap, deviceOverlap);
    ATTR(MemoryPoolsSupported, memoryPoolsSupported);
    ATTR(ManagedMemory, managedMemory);
    case hipDeviceAttributeVirtualMemoryManagementSupported: return output(out, 0);
#undef ATTR
    default: return record_error(hipErrorNotSupported);
    }
}

hipError_t hipDeviceGetUuid(hipUUID *uuid, hipDevice_t device) {
    HIP_TRY(hipSetDevice(device));
    if (!uuid) return record_error(hipErrorInvalidValue);
    *uuid = device_info.uuid;
    return hipSuccess;
}

hipError_t hipDeviceTotalMem(size_t *bytes, hipDevice_t device) {
    HIP_TRY(hipSetDevice(device));
    if (!bytes) return record_error(hipErrorInvalidValue);
    *bytes = device_info.totalGlobalMem;
    return hipSuccess;
}

hipError_t hipDeviceGetName(char *name, int len, hipDevice_t device) {
    HIP_TRY(hipSetDevice(device));
    if (!name || len <= 0) return record_error(hipErrorInvalidValue);
    snprintf(name, len, "%s", device_info.name);
    return hipSuccess;
}

hipError_t hipDeviceGetPCIBusId(char *id, int len, int device) {
    HIP_TRY(hipSetDevice(device));
    if (!id || len < 13) return record_error(hipErrorInvalidValue);
    snprintf(id, len, "%04x:%02x:%02x.%x", XT_PCI_DOMAIN, XT_PCI_BUS, XT_PCI_DEVICE, XT_PCI_FUNCTION);
    return hipSuccess;
}

hipError_t hipDeviceGetByPCIBusId(int *device, const char *id) {
    if (!device || !id) return record_error(hipErrorInvalidValue);
    char bdf[13];
    HIP_TRY(hipDeviceGetPCIBusId(bdf, sizeof bdf, 0));
    if (strcmp(id, bdf) && strcmp(id, bdf + 5)) return record_error(hipErrorInvalidDevice);
    return output(device, 0);
}

// Restrict lookup to our versioned HIP exports, including when other libraries
// loaded in the same process provide a real HIP or CUDA runtime.
hipError_t hipGetProcAddress(const char *name, void **fn, int version, uint64_t flags,
                             hipDriverProcAddressQueryResult *status) {
    if (!fn) return record_error(hipErrorInvalidValue);
    *fn = NULL;
    if (status) *status = HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (!name || !*name || flags || version < 0)
        return record_error(hipErrorInvalidValue);
    if (!strcmp(name, "hipGetDeviceProperties")) name = "hipGetDevicePropertiesR0600";
    if (version >= 10000000) version = version / 100000;
    static const struct { const char *node; int min; } versions[] = {
        {"hip_4.2", 402}, {"hip_4.3", 403}, {"hip_4.4", 404}, {"hip_4.5", 405},
        {"hip_5.0", 500}, {"hip_5.1", 501}, {"hip_6.0", 600}, {"hip_6.1", 601}, {"hip_6.4", 604}
    };
    Dl_info self, target;
    if (!dladdr(ensure_context, &self)) return record_error(hipErrorNotInitialized);
    void *lib = dlopen(self.dli_fname, RTLD_NOLOAD | RTLD_LAZY);
    if (!lib) return record_error(hipErrorNotInitialized);
    for (size_t i = 0; i < sizeof versions / sizeof versions[0]; ++i) {
        void *ptr = dlvsym(lib, name, versions[i].node);
        if (!ptr || !dladdr(ptr, &target) || self.dli_fbase != target.dli_fbase) continue;
        if (version < versions[i].min) {
            if (status) *status = HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        } else {
            *fn = ptr;
            if (status) *status = HIP_GET_PROC_ADDRESS_SUCCESS;
        }
        break;
    }
    dlclose(lib);
    return *fn ? hipSuccess : record_error(hipErrorInvalidValue);
}
