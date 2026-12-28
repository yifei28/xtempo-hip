#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <elf.h>
#include <vector>

extern "C" unsigned predicted_launches();
extern "C" void** __hipRegisterFatBinary(const void*);
extern "C" void __hipUnregisterFatBinary(void**);
extern "C" void __hipRegisterFunction(void**, const void*, char*, const char*, unsigned, uint3*,
                                       uint3*, dim3*, dim3*, int*);

#define CHECK(expression) do { if (!(expression)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #expression); std::exit(1); \
} } while (false)

// A minimal data-only HSA symbol table. No AMD instructions execute in this test.
struct CodeObject {
    Elf64_Ehdr header{};
    Elf64_Shdr sections[4]{};
    Elf64_Sym symbols[2]{};
    char names[24] = "\0vector_add.kd";
    uint32_t descriptor[16]{128, 8};

    CodeObject() {
        std::memcpy(header.e_ident, ELFMAG, SELFMAG);
        header.e_ident[EI_CLASS] = ELFCLASS64;
        header.e_ident[EI_DATA] = ELFDATA2LSB;
        header.e_ident[EI_OSABI] = 64;
        header.e_ident[EI_VERSION] = EV_CURRENT;
        header.e_version = EV_CURRENT;
        header.e_ehsize = sizeof(Elf64_Ehdr);
        header.e_flags = 0x54c;  // gfx942, XNACK/ECC any
        header.e_machine = EM_AMDGPU;
        header.e_type = ET_DYN;
        header.e_shoff = offsetof(CodeObject, sections);
        header.e_shnum = 4;
        header.e_shentsize = sizeof(Elf64_Shdr);
        sections[1].sh_type = SHT_DYNSYM;
        sections[1].sh_link = 2;
        sections[1].sh_offset = offsetof(CodeObject, symbols);
        sections[1].sh_entsize = sizeof(Elf64_Sym);
        sections[1].sh_size = sizeof(symbols);
        sections[2].sh_type = SHT_STRTAB;
        sections[2].sh_offset = offsetof(CodeObject, names);
        sections[2].sh_size = sizeof(names);
        sections[3].sh_type = SHT_PROGBITS;
        sections[3].sh_offset = offsetof(CodeObject, descriptor);
        sections[3].sh_size = sizeof(descriptor);
        symbols[1].st_name = 1;
        symbols[1].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT);
        symbols[1].st_shndx = 3;
        symbols[1].st_size = sizeof(descriptor);
    }
};

static void test_bundle(const CodeObject& code) {
    // An empty host entry followed by one gfx942 image, in Clang bundle order.
    std::vector<char> bytes;
    auto append = [&](const void* p, size_t n) {
        const auto* data = static_cast<const char*>(p);
        bytes.insert(bytes.end(), data, data + n);
    };
    auto integer = [&](uint64_t n) { append(&n, sizeof(n)); };
    auto entry = [&](const char* id, size_t size) {
        integer(256);
        integer(size);
        integer(std::strlen(id));
        append(id, std::strlen(id));
    };
    append("__CLANG_OFFLOAD_BUNDLE__", 24);
    integer(2);
    entry("host-x86_64-unknown-linux-gnu", 0);
    const size_t gpu = bytes.size();
    entry("hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-", sizeof(code));
    bytes.resize(256);
    append(&code, sizeof(code));
    hipModule_t module;
    hipFunction_t fn;
    CHECK(hipModuleLoadData(&module, bytes.data()) == hipSuccess);
    CHECK(hipModuleGetFunction(&fn, module, "vector_add") == hipSuccess);
    CHECK(hipModuleUnload(module) == hipSuccess);
    uint64_t short_image = sizeof(Elf64_Ehdr);
    std::memcpy(bytes.data() + gpu + 8, &short_image, sizeof(short_image));
    CHECK(hipModuleLoadData(&module, bytes.data()) == hipErrorInvalidImage);
    std::memcpy(bytes.data() + gpu + 24, "other", 5);
    CHECK(hipModuleLoadData(&module, bytes.data()) == hipErrorNoBinaryForGpu);
    std::memcpy(bytes.data(), "CCOB", 4);
    CHECK(hipModuleLoadData(&module, bytes.data()) == hipErrorNotSupported);
}

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    CodeObject code;
    test_bundle(code);
    void** bundle = __hipRegisterFatBinary(&code);
    CHECK(bundle);
    char kernel[] = "vector_add";
    const void* host = &kernel;
    __hipRegisterFunction(bundle, host, kernel, kernel, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
    dim3 grid, block;
    size_t shared = 0;
    hipStream_t popped{};
    CHECK(__hipPushCallConfiguration(dim3(32), dim3(64), 128, stream) == hipSuccess);
    CHECK(__hipPopCallConfiguration(&grid, &block, &shared, &popped) == hipSuccess);
    CHECK(grid.x == 32 && block.x == 64 && shared == 128 && stream == popped);
    CHECK(__hipPopCallConfiguration(&grid, &block, &shared, &popped) == hipErrorInvalidValue);
    CHECK(hipLaunchKernel(host, dim3(0), block, nullptr, shared, stream) == hipErrorInvalidConfiguration);
    CHECK(hipLaunchKernel(host, grid, block, nullptr, shared, stream) == hipSuccess);
    const auto status = hipStreamQuery(stream);
    CHECK(status == hipSuccess || status == hipErrorNotReady);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(hipStreamQuery(stream) == hipSuccess);

    hipModule_t module{};
    hipFunction_t function{};
    CHECK(hipModuleLoadData(&module, &code) == hipSuccess);
    CHECK(hipModuleGetFunction(&function, module, "missing") == hipErrorNotFound);
    CHECK(hipModuleGetFunction(&function, module, kernel) == hipSuccess);
    int bytes = -1;
    CHECK(hipFuncGetAttribute(&bytes, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function) == hipSuccess);
    CHECK(bytes == 128);
    CHECK(hipFuncGetAttribute(&bytes, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function) == hipSuccess);
    CHECK(bytes == 8);
    CHECK(hipFuncGetAttribute(&bytes, HIP_FUNC_ATTRIBUTE_NUM_REGS, function) == hipErrorNotSupported);
    auto launch = [&] {
        return hipModuleLaunchKernel(function, 32, 1, 1, 64, 1, 1, 0, stream, nullptr, nullptr);
    };
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(hipLaunchKernel(host, grid, block, nullptr, shared, stream) == hipSuccess);
    CHECK(launch() == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    size_t count = 0;
    CHECK(hipGraphGetNodes(graph, nullptr, &count) == hipSuccess && count == 2);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(predicted_launches() == 1); // Capture has no simulated execution.
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(hipModuleUnload(module) == hipSuccess);
    hipEvent_t before, after;
    CHECK(hipEventCreate(&before) == hipSuccess && hipEventCreate(&after) == hipSuccess);
    CHECK(hipEventRecord(before, stream) == hipSuccess);
    CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    CHECK(hipEventRecord(after, stream) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(predicted_launches() == 5);
    float elapsed;
    CHECK(hipEventElapsedTime(&elapsed, before, after) == hipSuccess);
    CHECK(elapsed >= 13.99f && elapsed < 19.f); // 2 × (3 + 4) ms plus gaps
    CHECK(hipEventDestroy(before) == hipSuccess && hipEventDestroy(after) == hipSuccess);
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(launch() == hipErrorInvalidHandle);
    CHECK(hipModuleUnload(module) == hipErrorInvalidHandle);
    code.symbols[1].st_name = sizeof(code.names);
    CHECK(hipModuleLoadData(&module, &code) == hipErrorInvalidImage);
    code.symbols[1].st_name = 1;
    code.header.e_flags = 0x53f;
    CHECK(hipModuleLoadData(&module, &code) == hipErrorInvalidImage);
    code.header.e_flags = 0x54c;
    code.header.e_machine = EM_X86_64;
    CHECK(hipModuleLoadData(&module, &code) == hipErrorInvalidImage);
    __hipUnregisterFatBinary(bundle);
    CHECK(hipLaunchKernel(host, grid, block, nullptr, shared, stream) == hipErrorInvalidDeviceFunction);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
