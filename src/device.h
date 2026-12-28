#pragma once

// One synthetic MI300X. The PCI location and UUID identify the same device
// through HIP and AMD SMI, independent of the machine running the emulator.
#define XT_DEVICE_NAME "AMD Instinct MI300X"
#define XT_GFX_ARCH "gfx942"
#define XT_GFX_VERSION 0x942
#define XT_VRAM_BYTES (192ULL << 30)
#define XT_CU_COUNT 304
#define XT_WAVE_SIZE 64
#define XT_PCI_DOMAIN 0
#define XT_PCI_BUS 1
#define XT_PCI_DEVICE 0
#define XT_PCI_FUNCTION 0
#define XT_PCI_DEVICE_ID 0x74a1
#define XT_PCI_VENDOR_ID 0x1002
#define XT_KFD_ID "100274a109420001"
// ROCm exposes its 16 hexadecimal digits as ASCII bytes in the HIP UUID.
#define XT_UUID_BYTES {'1', '0', '0', '2', '7', '4', 'a', '1', '0', '9', '4', '2', '0', '0', '0', '1'}
#define XT_UUID_STRING "31303032-3734-6131-3039-343230303031"
