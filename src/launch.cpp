#include "runtime.h"
#include "device.h"
#include "impl/core.h"
#include "impl/scheduler.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <elf.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <cerrno>
#include <string_view>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
struct Configuration {
    dim3 grid;
    dim3 block;
    size_t shared;
    hipStream_t stream;
};
thread_local std::vector<Configuration> configurations;

// One immutable key per registration or loaded symbol. Captured graphs own
// the same identity as eager launches, even if the module is later unloaded.
using Code = std::shared_ptr<const fake_cuda::detail::CodeIdentity>;
Code identify(const char* name) {
    static std::atomic<uint64_t> next{1};
    auto code = std::make_shared<fake_cuda::detail::CodeIdentity>();
    code->key = next.fetch_add(1, std::memory_order_relaxed);
    code->name = name;
    return code;
}

struct HostKernel {
    void** owner;
    Code code;
};

struct ModuleKernel {
    Code code;
    uint32_t shared_bytes;
    uint32_t local_bytes;
    hipFunction_t handle = nullptr;
};
using Symbols = std::unordered_map<std::string, ModuleKernel>;
struct Registry {
    std::mutex mutex;
    // Handles are opaque and never recycled, so stale handles cannot alias a later load.
    uintptr_t next = 0x10000;
    std::unordered_set<void**> bundles;
    std::unordered_map<const void*, HostKernel> hosts;
    std::unordered_map<hipModule_t, Symbols> modules;
    std::unordered_map<hipFunction_t, const ModuleKernel*> functions;
};

Registry& registry() {
    // Compiler-generated registration can run before the executable's main().
    // Registration callbacks also run during static destruction, in arbitrary order.
    static auto* state = new Registry;
    return *state;
}

// hipModuleLoadData has no length parameter. Bound offsets and use checked reads
// so a truncated mapping cannot fault the host while resolving a code object.
struct Image {
    uintptr_t base;
    size_t limit = 512ULL << 20;

    bool contains(size_t offset, size_t size) const {
        return offset <= limit && size <= limit - offset && base <= UINTPTR_MAX - offset - size;
    }

    bool read(size_t offset, void* dest, size_t size) const {
        if (!contains(offset, size)) return false;
        iovec local{dest, size}, remote{reinterpret_cast<void*>(base + offset), size};
        const auto n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
        if (n < 0 && (errno == EPERM || errno == ENOSYS)) throw hipErrorNotSupported;
        return n == static_cast<ssize_t>(size);
    }
};

// A Clang bundle can contain a host entry and code for multiple GPUs. Bound
// the inner ELF reader to the selected object's declared byte range.
hipError_t select_image(Image& image) {
    constexpr std::string_view magic = "__CLANG_OFFLOAD_BUNDLE__";
    char prefix[magic.size()];
    if (!image.read(0, prefix, sizeof prefix)) return hipErrorInvalidImage;
    if (!std::memcmp(prefix, "CCOB", 4)) return hipErrorNotSupported;
    if (std::memcmp(prefix, magic.data(), magic.size())) return hipSuccess;
    size_t pos = sizeof prefix;
    uint64_t count;
    if (!image.read(pos, &count, sizeof count) || count > 4096) return hipErrorInvalidImage;
    pos += sizeof count;
    for (uint64_t i = 0; i < count; ++i) {
        struct { uint64_t offset, bytes, length; } entry;
        if (!image.read(pos, &entry, sizeof entry) || entry.length > 4096 ||
            !image.contains(entry.offset, entry.bytes)) return hipErrorInvalidImage;
        pos += sizeof entry;
        std::string id(entry.length, '\0');
        if (!image.read(pos, id.data(), entry.length)) return hipErrorInvalidImage;
        pos += entry.length;
        if (!id.starts_with("hip-amdgcn-amd-amdhsa-") && !id.starts_with("hipv4-amdgcn-amd-amdhsa-"))
            continue;
        const auto target = std::string_view(id).substr(0, id.find(':'));
        if (!target.ends_with("-" XT_GFX_ARCH)) continue;
        if (entry.offset < pos) return hipErrorInvalidImage;
        image = {image.base + entry.offset, entry.bytes};
        return hipSuccess;
    }
    return hipErrorNoBinaryForGpu;
}

bool kernel_symbols(const Image& image, Symbols& names) {
    constexpr unsigned amdgpu_hsa = 64;
    // The low byte of e_flags is EF_AMDGPU_MACH. The selected MI300X
    // profile accepts gfx942 objects, independent of XNACK and ECC flags.
    constexpr unsigned gfx942 = 0x4c;
    Elf64_Ehdr header{};
    if (!image.read(0, &header, sizeof(header)) ||
        std::memcmp(header.e_ident, ELFMAG, SELFMAG) || header.e_ident[EI_CLASS] != ELFCLASS64 ||
        header.e_ident[EI_DATA] != ELFDATA2LSB || header.e_ident[EI_OSABI] != amdgpu_hsa ||
        header.e_machine != EM_AMDGPU || header.e_type != ET_DYN ||
        header.e_ident[EI_VERSION] != EV_CURRENT || header.e_version != EV_CURRENT ||
        header.e_ehsize != sizeof(Elf64_Ehdr) || (header.e_flags & 0xff) != gfx942 ||
        header.e_shentsize != sizeof(Elf64_Shdr) || !header.e_shnum)
        return false;
    std::vector<Elf64_Shdr> sections(header.e_shnum);
    if (!image.read(header.e_shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr)))
        return false;
    // Modern HSA code objects export kernel descriptors as <entry>.kd.
    for (const auto& table : sections) {
        if (table.sh_type != SHT_DYNSYM) continue;
        if (table.sh_link >= sections.size() || table.sh_entsize != sizeof(Elf64_Sym) ||
            table.sh_size % sizeof(Elf64_Sym) || table.sh_size > (64U << 20)) return false;
        const auto& strings = sections[table.sh_link];
        if (strings.sh_type != SHT_STRTAB || strings.sh_size > (64U << 20)) return false;
        std::vector<char> text(strings.sh_size);
        std::vector<Elf64_Sym> symbols(table.sh_size / sizeof(Elf64_Sym));
        if (!image.read(table.sh_offset, symbols.data(), table.sh_size) ||
            !image.read(strings.sh_offset, text.data(), text.size())) return false;
        for (const auto& sym : symbols) {
            if (!sym.st_shndx || sym.st_shndx >= sections.size() ||
                ELF64_ST_TYPE(sym.st_info) != STT_OBJECT || ELF64_ST_BIND(sym.st_info) == STB_LOCAL ||
                sym.st_size != 64) continue;
            if (sym.st_name >= text.size()) return false;
            const char* start = text.data() + sym.st_name;
            const char* end = static_cast<const char*>(std::memchr(start, 0, text.size() - sym.st_name));
            if (!end) return false;
            if (end - start <= 3 || std::memcmp(end - 3, ".kd", 3)) continue;
            const auto& data = sections[sym.st_shndx];
            const auto offset = sym.st_value - data.sh_addr;
            if (data.sh_type != SHT_PROGBITS || offset > data.sh_size ||
                data.sh_size - offset < sym.st_size || data.sh_offset > UINT64_MAX - offset)
                return false;
            // AMDHSA kernel descriptor fields at offsets 0 and 4 hold
            // group_segment_fixed_size and private_segment_fixed_size.
            uint32_t descriptor[16];
            if (!image.read(data.sh_offset + offset, descriptor, sizeof(descriptor))) return false;
            if (descriptor[0] > INT32_MAX || descriptor[1] > INT32_MAX) return false;
            std::string name(start, end - 3);
            names.emplace(name, ModuleKernel{identify(name.c_str()), descriptor[0], descriptor[1]});
        }
    }
    return !names.empty();
}

// Timing only. Launch arguments do not execute, and the model consumes
// the registered kernel identity and launch geometry, never argument bytes.
hipError_t submit(Code code, dim3 grid, dim3 block, size_t shared, hipStream_t stream) {
    if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z ||
        block.x > 1024 || block.y > 1024 || block.z > 1024 ||
        block.x * block.y * block.z > 1024 || shared > 65536 ||
        grid.x > UINT32_MAX / block.x || grid.y > UINT32_MAX / block.y ||
        grid.z > UINT32_MAX / block.z) return record_error(hipErrorInvalidConfiguration);
    HIP_TRY(ensure_context());
    using namespace fake_cuda::detail;
    DriverCall call("hipLaunchKernel");
    int priority;
    HIP_TRY(from_cuda(core_stream_priority(as_stream(stream), &priority)));
    // HIP code has no CUDA parameter layout. Preserve the launch geometry
    // and kernel name, leaving argument bytes explicitly unknown.
    return from_cuda(scheduler().in_stream(as_stream(stream), [&](Scheduler& s, CUcontext, Key key) {
        auto launch = std::make_shared<LaunchIdentity>();
        launch->code = std::move(code);
        launch->grid[0] = grid.x;
        launch->grid[1] = grid.y;
        launch->grid[2] = grid.z;
        launch->block[0] = block.x;
        launch->block[1] = block.y;
        launch->block[2] = block.z;
        launch->shared = static_cast<unsigned>(shared);
        launch->args_note = "HIP parameter layout unavailable";
        Node node{Kind::kernel};
        node.priority = priority;
        node.launch = std::move(launch);
        const unsigned groups = std::min(grid.x, unsigned(XT_CU_COUNT)) *
                                std::min(grid.y, unsigned(XT_CU_COUNT)) *
                                std::min(grid.z, unsigned(XT_CU_COUNT));
        node.demand.sms_wanted = std::min(groups, unsigned(XT_CU_COUNT));
        return s.enqueue(key, std::move(node));
    }));
}
// Do not propagate exceptions through the C ABI, including registration
// callbacks invoked by static constructors.
hipError_t report_exception() noexcept {
    try {
        throw;
    } catch (hipError_t error) {
        return record_error(error);
    } catch (const std::bad_alloc&) {
        return record_error(hipErrorOutOfMemory);
    } catch (...) {
        return record_error(hipErrorUnknown);
    }
}
}  // namespace

extern "C" void** __hipRegisterFatBinary(const void* image) try {
    if (!image) return nullptr;
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto handle = reinterpret_cast<void**>(state.next++);
    state.bundles.insert(handle);
    return handle;
} catch (...) {
    (void)report_exception();
    return nullptr;
}

extern "C" void __hipRegisterFunction(void** owner, const void* host, char* device,
                                        const char* name, unsigned, uint3*, uint3*, dim3*, dim3*, int*) try {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (!name || !*name) name = device;
    if (!state.bundles.count(owner) || !host || !name || !*name) {
        (void)record_error(hipErrorInvalidValue);
        return;
    }
    state.hosts.insert_or_assign(host, HostKernel{owner, identify(name)});
} catch (...) {
    (void)report_exception();
}

extern "C" void __hipUnregisterFatBinary(void** owner) try {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (!state.bundles.erase(owner)) return;
    for (auto it = state.hosts.begin(); it != state.hosts.end();) {
        if (it->second.owner == owner) it = state.hosts.erase(it);
        else ++it;
    }
} catch (...) {
    (void)report_exception();
}

extern "C" hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared, hipStream_t stream) try {
    configurations.push_back({grid, block, shared, stream});
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, hipStream_t* stream) try {
    if (!grid || !block || !shared || !stream || configurations.empty())
        return record_error(hipErrorInvalidValue);
    const auto& top = configurations.back();
    *grid = top.grid;
    *block = top.block;
    *shared = top.shared;
    *stream = top.stream;
    configurations.pop_back();
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipLaunchKernel(const void* host, dim3 grid, dim3 block, void**, size_t shared,
                                        hipStream_t stream) try {
    Code code;
    {
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        auto it = state.hosts.find(host);
        if (it == state.hosts.end()) return record_error(hipErrorInvalidDeviceFunction);
        code = it->second.code;
    }
    return submit(std::move(code), grid, block, shared, stream);
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipModuleLoadData(hipModule_t* module, const void* image) try {
    if (!module || !image) return record_error(hipErrorInvalidValue);
    Symbols names;
    Image selected{reinterpret_cast<uintptr_t>(image)};
    HIP_TRY(record_error(select_image(selected)));
    if (!kernel_symbols(selected, names)) return record_error(hipErrorInvalidImage);
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto handle = reinterpret_cast<hipModule_t>(state.next++);
    state.modules.emplace(handle, std::move(names));
    *module = handle;
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* name) try {
    if (!function || !name) return record_error(hipErrorInvalidValue);
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto owner = state.modules.find(module);
    if (owner == state.modules.end()) return record_error(hipErrorInvalidHandle);
    auto symbol = owner->second.find(name);
    if (symbol == owner->second.end()) return record_error(hipErrorNotFound);
    auto& kernel = symbol->second;
    if (!kernel.handle) {
        auto handle = reinterpret_cast<hipFunction_t>(state.next++);
        state.functions.emplace(handle, &kernel);
        kernel.handle = handle;
    }
    *function = kernel.handle;
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipModuleUnload(hipModule_t module) try {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto owner = state.modules.find(module);
    if (owner == state.modules.end()) return record_error(hipErrorInvalidHandle);
    for (const auto& item : owner->second) state.functions.erase(item.second.handle);
    state.modules.erase(owner);
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipModuleLaunchKernel(hipFunction_t function, unsigned gx, unsigned gy,
                                              unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                              unsigned shared, hipStream_t stream, void** params, void** extra) try {
    if (extra) {
        if (params || extra[0] != HIP_LAUNCH_PARAM_BUFFER_POINTER ||
            extra[2] != HIP_LAUNCH_PARAM_BUFFER_SIZE || !extra[3] ||
            extra[4] != HIP_LAUNCH_PARAM_END) return record_error(hipErrorInvalidValue);
        if (!extra[1] && *static_cast<const size_t*>(extra[3]) != 0)
            return record_error(hipErrorInvalidValue);
    }
    Code code;
    {
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        auto it = state.functions.find(function);
        if (it == state.functions.end()) return record_error(hipErrorInvalidHandle);
        if (static_cast<uint64_t>(it->second->shared_bytes) + shared > 65536)
            return record_error(hipErrorInvalidConfiguration);
        code = it->second->code;
    }
    return submit(std::move(code), {gx, gy, gz}, {bx, by, bz}, shared, stream);
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attribute, hipFunction_t function) try {
    if (!value) return record_error(hipErrorInvalidValue);
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto it = state.functions.find(function);
    if (it == state.functions.end()) return record_error(hipErrorInvalidHandle);
    const auto& kernel = *it->second;
    switch (attribute) {
        case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *value = kernel.shared_bytes; break;
        case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: *value = kernel.local_bytes; break;
        default: return record_error(hipErrorNotSupported);
    }
    return hipSuccess;
} catch (...) {
    return report_exception();
}

extern "C" hipError_t hipFuncGetAttributes(hipFuncAttributes* attributes, const void* host) try {
    if (!attributes) return record_error(hipErrorInvalidValue);
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (!state.hosts.count(host)) return record_error(hipErrorInvalidDeviceFunction);
    // Compiler registration provides the host stub and name, no resource metadata.
    return record_error(hipErrorNotSupported);
} catch (...) {
    return report_exception();
}
