#include "device.h"
#include <amd_smi/amdsmi.h>

#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>
#include <thread>
#include <cassert>
#include <cstring>

int main() {
    uint32_t count = 0;
    assert(amdsmi_get_socket_handles(&count, nullptr) == AMDSMI_STATUS_NOT_INIT);
    assert(amdsmi_init(AMDSMI_INIT_AMD_CPUS) == AMDSMI_STATUS_NOT_SUPPORTED);
    assert(amdsmi_init(AMDSMI_INIT_AMD_GPUS) == AMDSMI_STATUS_SUCCESS);
    assert(amdsmi_init(AMDSMI_INIT_AMD_GPUS) == AMDSMI_STATUS_SUCCESS);
    assert(amdsmi_shut_down() == AMDSMI_STATUS_SUCCESS);

    amdsmi_socket_handle socket = nullptr;
    assert(amdsmi_get_socket_handles(&count, nullptr) == AMDSMI_STATUS_SUCCESS && count == 1);
    assert(amdsmi_get_socket_handles(&count, &socket) == AMDSMI_STATUS_SUCCESS && socket);
    amdsmi_processor_handle gpu = nullptr;
    count = 0;
    assert(amdsmi_get_processor_handles(socket, &count, &gpu) == AMDSMI_STATUS_INSUFFICIENT_SIZE);
    assert(count == 1 && !gpu);
    assert(amdsmi_get_processor_handles(socket, &count, &gpu) == AMDSMI_STATUS_SUCCESS && gpu);
    processor_type_t type;
    assert(amdsmi_get_processor_type(gpu, &type) == AMDSMI_STATUS_SUCCESS);
    assert(type == AMDSMI_PROCESSOR_TYPE_AMD_GPU);

    amdsmi_asic_info_t info;
    assert(amdsmi_get_gpu_asic_info(socket, &info) == AMDSMI_STATUS_INVAL);
    assert(amdsmi_get_gpu_asic_info(gpu, nullptr) == AMDSMI_STATUS_INVAL);
    assert(amdsmi_get_gpu_asic_info(gpu, &info) == AMDSMI_STATUS_SUCCESS);
    assert(!std::strcmp(info.market_name, XT_DEVICE_NAME));
    assert(info.target_graphics_version == 0x942 && info.num_of_compute_units == 304);
    assert(info.vendor_id == 0x1002 && info.device_id == 0x74a1);

    amdsmi_enumeration_info_t enumeration;
    assert(amdsmi_get_gpu_enumeration_info(gpu, &enumeration) == AMDSMI_STATUS_SUCCESS);
    assert(enumeration.hip_id == 0);
    const char uuid_bytes[] = XT_UUID_BYTES;
    assert(!std::memcmp(enumeration.hip_uuid + 4, uuid_bytes, sizeof(uuid_bytes)));
    amdsmi_bdf_t bdf;
    assert(amdsmi_get_gpu_device_bdf(gpu, &bdf) == AMDSMI_STATUS_SUCCESS);
    assert(bdf.as_uint == 0x100);
    unsigned int size = 1;
    char uuid[AMDSMI_GPU_UUID_SIZE] = {};
    assert(amdsmi_get_gpu_device_uuid(gpu, &size, uuid) == AMDSMI_STATUS_INSUFFICIENT_SIZE);
    assert(size == sizeof(uuid) && !uuid[0]);
    assert(amdsmi_get_gpu_device_uuid(gpu, &size, uuid) == AMDSMI_STATUS_SUCCESS);
    assert(!std::strcmp(uuid, XT_UUID_STRING) && size == std::strlen(uuid));

    uint64_t total = 0;
    assert(amdsmi_get_gpu_memory_total(gpu, AMDSMI_MEM_TYPE_VRAM, &total) == AMDSMI_STATUS_SUCCESS);
    assert(total == (192ULL << 30));
    // Cross-check the two APIs a framework can use during initialization.
    int count_hip, device, version;
    assert(hipGetDeviceCount(&count_hip) == hipSuccess && count_hip == 1);
    assert(hipRuntimeGetVersion(&version) == hipSuccess && version == HIP_VERSION);
    char pci[16];
    assert(hipDeviceGetPCIBusId(pci, sizeof pci, 0) == hipSuccess);
    assert(!std::strcmp(pci, "0000:01:00.0"));
    assert(hipDeviceGetByPCIBusId(&device, pci) == hipSuccess && device == 0);
    hipDeviceProp_t props{};
    void* fn = nullptr;
    hipDriverProcAddressQueryResult status;
    assert(hipGetProcAddress("hipGetDeviceProperties", &fn, 702, 0, &status) == hipSuccess);
    assert(status == HIP_GET_PROC_ADDRESS_SUCCESS);
    auto get_properties = reinterpret_cast<decltype(&hipGetDeviceProperties)>(fn);
    assert(get_properties(&props, device) == hipSuccess);
    assert(!std::strcmp(props.name, info.market_name) && !std::strcmp(props.gcnArchName, "gfx942"));
    assert(props.multiProcessorCount == (int)info.num_of_compute_units && props.warpSize == 64);
    assert(props.totalGlobalMem == total && !std::memcmp(&props.uuid, uuid_bytes, sizeof uuid_bytes));
    assert(hipGetProcAddress("hipGetDeviceProperties", &fn, 500, 0, &status) == hipErrorInvalidValue);
    assert(!fn && status == HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    assert(hipGetProcAddress("cuInit", &fn, version, 0, &status) == hipErrorInvalidValue);
    assert(!fn && status == HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    assert(hipSetDevice(1) == hipErrorInvalidDevice);
    std::thread helper([] {
        int current;
        assert(hipGetLastError() == hipSuccess);
        assert(hipGetDevice(&current) == hipSuccess && current == 0);
        assert(hipDeviceSynchronize() == hipSuccess);
    });
    helper.join();
    assert(hipPeekAtLastError() == hipErrorInvalidDevice);
    assert(hipGetLastError() == hipErrorInvalidDevice && hipGetLastError() == hipSuccess);

    assert(amdsmi_get_gpu_memory_total(gpu, AMDSMI_MEM_TYPE_GTT, &total) == AMDSMI_STATUS_NOT_SUPPORTED);
    assert(amdsmi_get_gpu_memory_usage(gpu, AMDSMI_MEM_TYPE_VRAM, &total) == AMDSMI_STATUS_NOT_SUPPORTED);
    assert(amdsmi_shut_down() == AMDSMI_STATUS_SUCCESS);
    assert(amdsmi_get_gpu_asic_info(gpu, &info) == AMDSMI_STATUS_NOT_INIT);
    assert(amdsmi_shut_down() == AMDSMI_STATUS_NOT_INIT);
}
