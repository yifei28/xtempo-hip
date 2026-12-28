#pragma once
#include "device.h"
#include <cuda.h>
#include <array>
#include <cstddef>
#include <cstdint>

// The pinned scheduler includes profile/gh200.h by name. Supply its inputs at
// build time, keeping the upstream tree intact. Rates are nominal ceilings,
// and the admission limits are simulation assumptions pending measurement.
namespace fake_cuda::gh200 {
inline constexpr const char *name = XT_DEVICE_NAME;
inline constexpr std::size_t memory_bytes = XT_VRAM_BYTES;
inline constexpr std::uint64_t c2c_per_direction_peak_bytes_per_second = 64'000'000'000ULL;
inline constexpr double c2c_shared_measured_gbps = 128.;
inline constexpr double hbm_gbps = 5300., hbm_pole_gbps = hbm_gbps, hbm_stream_gbps = hbm_gbps;
// The default water-filling model ignores k. The optional closed-loop
// solver requires a positive value, which is uncalibrated on AMD.
inline constexpr double hbm_latency_k = 0.1;
inline constexpr std::uint32_t max_shared_queue_connections = 0, max_resident_grids = 128;
inline constexpr std::uint32_t register_sub_partitions = 4;
inline constexpr std::int64_t kernel_gap_eager_ns = 0, kernel_gap_graph_glm_ns = 0;
inline constexpr auto attributes = [] {
    std::array<int, 149> a{};
    a[CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT] = XT_CU_COUNT;
    a[CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK] = 1024;
    a[CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR] = 2048;
    a[CU_DEVICE_ATTRIBUTE_WARP_SIZE] = XT_WAVE_SIZE;
    a[CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN] = 65536;
    a[CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK] = 65536;
    a[CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR] = 65536;
    a[CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK] = 65536;
    a[CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID] = XT_PCI_DOMAIN;
    a[CU_DEVICE_ATTRIBUTE_PCI_BUS_ID] = XT_PCI_BUS;
    a[CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID] = XT_PCI_DEVICE;
    return a;
}();
}
