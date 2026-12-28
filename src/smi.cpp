#include "device.h"
#include <amd_smi/amdsmi.h>

#include <atomic>
#include <cstring>

static_assert(AMDSMI_LIB_VERSION_MAJOR == 26 && AMDSMI_LIB_VERSION_MINOR == 2 &&
              AMDSMI_LIB_VERSION_RELEASE == 2, "Use AMD SMI 26.2.2 from ROCm 7.2.3");

namespace {
std::atomic<unsigned> clients{0};
char socket_token;
char gpu_token;

amdsmi_status_t enumerate(void* token, uint32_t* count, void** handles) {
    if (!clients.load()) return AMDSMI_STATUS_NOT_INIT;
    if (!count) return AMDSMI_STATUS_INVAL;
    if (handles && *count == 0) {
        *count = 1;
        return AMDSMI_STATUS_INSUFFICIENT_SIZE;
    }
    *count = 1;
    if (handles) handles[0] = token;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t check_gpu(amdsmi_processor_handle gpu, const void* output) {
    if (!clients.load()) return AMDSMI_STATUS_NOT_INIT;
    if (gpu != &gpu_token || !output) return AMDSMI_STATUS_INVAL;
    return AMDSMI_STATUS_SUCCESS;
}
}  // namespace

amdsmi_status_t amdsmi_init(uint64_t flags) {
    if (flags != AMDSMI_INIT_AMD_GPUS && flags != AMDSMI_INIT_ALL_PROCESSORS)
        return AMDSMI_STATUS_NOT_SUPPORTED;
    ++clients;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_shut_down() {
    unsigned active = clients.load();
    while (active) {
        if (clients.compare_exchange_weak(active, active - 1))
            return AMDSMI_STATUS_SUCCESS;
    }
    return AMDSMI_STATUS_NOT_INIT;
}

amdsmi_status_t amdsmi_get_socket_handles(uint32_t* count, amdsmi_socket_handle* sockets) {
    return enumerate(&socket_token, count, sockets);
}

amdsmi_status_t amdsmi_get_processor_handles(amdsmi_socket_handle socket, uint32_t* count,
                                            amdsmi_processor_handle* devices) {
    if (socket != &socket_token) return AMDSMI_STATUS_INVAL;
    return enumerate(&gpu_token, count, devices);
}

amdsmi_status_t amdsmi_get_processor_type(amdsmi_processor_handle gpu, processor_type_t* type) {
    auto status = check_gpu(gpu, type);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    *type = AMDSMI_PROCESSOR_TYPE_AMD_GPU;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_asic_info(amdsmi_processor_handle gpu, amdsmi_asic_info_t* info) {
    auto status = check_gpu(gpu, info);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    *info = {};
    std::strcpy(info->market_name, XT_DEVICE_NAME);
    std::strcpy(info->vendor_name, "Advanced Micro Devices, Inc.");
    std::strcpy(info->asic_serial, XT_KFD_ID);
    info->vendor_id = XT_PCI_VENDOR_ID;
    info->device_id = XT_PCI_DEVICE_ID;
    info->subvendor_id = UINT32_MAX;
    info->subsystem_id = UINT32_MAX;
    info->oam_id = UINT32_MAX;
    info->num_of_compute_units = XT_CU_COUNT;
    // The Python interface converts this integer to hexadecimal and prefixes "gfx".
    info->target_graphics_version = XT_GFX_VERSION;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_enumeration_info(amdsmi_processor_handle gpu,
                                               amdsmi_enumeration_info_t* info) {
    auto status = check_gpu(gpu, info);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    *info = {};
    info->drm_card = UINT32_MAX;
    info->drm_render = UINT32_MAX;
    info->hsa_id = UINT32_MAX;
    info->hip_id = 0;
    std::strcpy(info->hip_uuid, "GPU-" XT_KFD_ID);
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_device_bdf(amdsmi_processor_handle gpu, amdsmi_bdf_t* bdf) {
    auto status = check_gpu(gpu, bdf);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    bdf->bdf.domain_number = XT_PCI_DOMAIN;
    bdf->bdf.bus_number = XT_PCI_BUS;
    bdf->bdf.device_number = XT_PCI_DEVICE;
    bdf->bdf.function_number = XT_PCI_FUNCTION;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_device_uuid(amdsmi_processor_handle gpu, unsigned int* length,
                                          char* uuid) {
    auto status = check_gpu(gpu, uuid);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    if (!length) return AMDSMI_STATUS_INVAL;
    if (*length < AMDSMI_GPU_UUID_SIZE) {
        *length = AMDSMI_GPU_UUID_SIZE;
        return AMDSMI_STATUS_INSUFFICIENT_SIZE;
    }
    std::strcpy(uuid, XT_UUID_STRING);
    *length = sizeof(XT_UUID_STRING) - 1;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_memory_total(amdsmi_processor_handle gpu,
                                           amdsmi_memory_type_t type, uint64_t* total) {
    auto status = check_gpu(gpu, total);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    if (type != AMDSMI_MEM_TYPE_VRAM) return AMDSMI_STATUS_NOT_SUPPORTED;
    *total = XT_VRAM_BYTES;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_topo_get_numa_node_number(amdsmi_processor_handle gpu, uint32_t* node) {
    auto status = check_gpu(gpu, node);
    if (status != AMDSMI_STATUS_SUCCESS) return status;
    *node = 0;
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_lib_version(amdsmi_version_t* version) {
    if (!version) return AMDSMI_STATUS_INVAL;
    *version = {26, 2, 2, "XTempo"};
    return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_status_code_to_string(amdsmi_status_t status, const char** name) {
    if (!name) return AMDSMI_STATUS_INVAL;
    switch (status) {
        case AMDSMI_STATUS_SUCCESS: *name = "Success"; break;
        case AMDSMI_STATUS_INVAL: *name = "Invalid argument"; break;
        case AMDSMI_STATUS_NOT_INIT: *name = "AMD SMI not initialized"; break;
        case AMDSMI_STATUS_NOT_SUPPORTED: *name = "Unsupported operation"; break;
        case AMDSMI_STATUS_INSUFFICIENT_SIZE: *name = "Insufficient buffer size"; break;
        default: *name = "Unknown AMD SMI status"; return AMDSMI_STATUS_INVAL;
    }
    return AMDSMI_STATUS_SUCCESS;
}

// The Python wrapper also binds this destructor outside the public header.
// No supported query allocates name-value pairs.
extern "C" void amdsmi_free_name_value_pairs(void*) {}
