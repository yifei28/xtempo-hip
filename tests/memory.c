#include <hip/hip_runtime_api.h>

#include <assert.h>
#include <stdint.h>
#include <string.h>

static void test_capacity(void) {
    const size_t gib = (size_t)1 << 30;
    size_t available, total;
    assert(hipMemGetInfo(&available, &total) == hipSuccess);
    assert(total == 192 * gib && available == total);

    // Exceed the original backend's capacity. Never dereference a virtual device address.
    void *large, *extra;
    assert(hipMalloc(&large, 160 * gib) == hipSuccess && large != NULL);
    assert(hipMemGetInfo(&available, NULL) == hipSuccess && available == 32 * gib);
    assert(hipMalloc(&extra, 32 * gib + 1) == hipErrorOutOfMemory);
    assert(hipMemGetInfo(&available, NULL) == hipSuccess && available == 32 * gib);
    assert(hipFree(large) == hipSuccess);
    assert(hipMemGetInfo(&available, NULL) == hipSuccess && available == total);
}

static void test_attributes(void) {
    void *device, *base, *host, *alias;
    size_t size;
    hipPointerAttribute_t attrs;
    assert(hipMalloc(&device, 4096) == hipSuccess);
    void *interior = (void *)((uintptr_t)device + 7);
    assert(hipPointerGetAttributes(&attrs, interior) == hipSuccess);
    assert(attrs.type == hipMemoryTypeDevice && attrs.device == 0);
    assert(attrs.devicePointer == interior && !attrs.hostPointer && !attrs.isManaged);
    assert(hipMemGetAddressRange(&base, &size, interior) == hipSuccess);
    assert(size == 4096 && base == device);
    assert(hipMemPtrGetInfo(device, &size) == hipSuccess && size == 4096);
    assert(hipFree(device) == hipSuccess);

    assert(hipHostMalloc(&host, 4096, hipHostMallocMapped) == hipSuccess);
    assert(hipHostGetDevicePointer(&alias, host, 0) == hipSuccess);
    assert(hipPointerGetAttributes(&attrs, host) == hipSuccess);
    assert(attrs.type == hipMemoryTypeHost && attrs.allocationFlags == hipHostMallocMapped);
    assert(attrs.hostPointer == host && attrs.devicePointer == alias);
    assert(hipHostFree(host) == hipSuccess);

    unsigned char buffer[128];
    assert(hipHostRegister(buffer, sizeof buffer, hipHostRegisterMapped) == hipSuccess);
    assert(hipPointerGetAttributes(&attrs, buffer) == hipSuccess && attrs.type == hipMemoryTypeHost);
    assert(hipHostUnregister(buffer) == hipSuccess);
    assert(hipPointerGetAttributes(&attrs, buffer) == hipSuccess);
    assert(attrs.type == hipMemoryTypeUnregistered && attrs.device == hipInvalidDeviceId);
}

static void test_copies(void) {
    hipStream_t stream;
    void *device, *host;
    unsigned char payload[256];
    memset(payload, 0x5a, sizeof payload);
    assert(hipStreamCreate(&stream) == hipSuccess);
    assert(hipHostMalloc(&host, sizeof payload, hipHostMallocDefault) == hipSuccess);
    assert(hipMemcpy(host, payload, sizeof payload, hipMemcpyHostToHost) == hipSuccess);
    assert(memcmp(host, payload, sizeof payload) == 0);

    assert(hipMallocAsync(&device, sizeof payload, stream) == hipSuccess);
    assert(hipMemcpyAsync(device, host, sizeof payload, hipMemcpyDefault, stream) == hipSuccess);
    assert(hipMemsetAsync(device, 7, sizeof payload, stream) == hipSuccess);
    assert(hipMemcpyAsync(host, device, sizeof payload, hipMemcpyDefault, stream) == hipSuccess);
    assert(hipStreamSynchronize(stream) == hipSuccess);
    // Device readback has the timing simulator's zero-fill semantics.
    for (size_t i = 0; i < sizeof payload; ++i)
        assert(((unsigned char *)host)[i] == 0);
    assert(hipMemcpy(device, host, sizeof payload, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(host, device, sizeof payload, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemset(device, 42, sizeof payload + 1) == hipErrorInvalidValue);
    assert(hipMemcpy(NULL, device, 1, hipMemcpyDefault) == hipErrorInvalidValue);
    assert(hipMemcpy(host, device, 1, (hipMemcpyKind)42) == hipErrorInvalidMemcpyDirection);
    assert(hipFreeAsync(device, stream) == hipSuccess);
    assert(hipStreamSynchronize(stream) == hipSuccess);
    assert(hipHostFree(host) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);
}

int main(void) {
    void *ptr;
    assert(hipMalloc(NULL, 8) == hipErrorInvalidValue);
    assert(hipMalloc(&ptr, 0) == hipSuccess && ptr == NULL);
    assert(hipFree(NULL) == hipSuccess);
    test_capacity();
    test_attributes();
    test_copies();
    return 0;
}
