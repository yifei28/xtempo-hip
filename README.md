# XTempo HIP

A CPU-only frontend for studying how a HIP application submits and waits for work.
HIP and AMD SMI expose one simulated MI300X (`gfx942`, 304 compute units,
64-lane wavefronts, 192 GiB). The pinned XTempo scheduler, allocator and vClock
run inside `libamdhip64.so.7`. The bundled `libfc_xclock.so` can connect host
timers and blocked threads to that same clock.

**Scope.** Use this for control flow, dependency and timing experiments. Device
pointers are opaque. Kernels never execute GPU instructions. Device reads into
host memory produce zeros. The project has no measured MI300X calibration or
end-to-end PyTorch/vLLM validation yet.

## Build and check

The [XTempo dependency](https://github.com/monsoon235/fake-cuda) is private.
Clone with an account that can read both repositories. The build uses Linux,
CMake 3.20+, a C++23 compiler (tested with GCC 14), Python 3 and GNU readelf.
Use the HIP and AMD SMI 26.2.2 headers from [ROCm 7.2.3](https://repo.radeon.com/rocm/apt/7.2.3/).
The pinned scheduler also needs CUDA 13 driver and NVML headers. No GPU driver,
HIP runtime, CUDA runtime or device is required to run the tests.

```sh
git clone --recurse-submodules https://github.com/yifei28/xtempo-hip.git
cd xtempo-hip
cmake -S . -B build \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_ASM_COMPILER=gcc \
  -DHIP_INCLUDE_DIR=/opt/rocm/include \
  -DAMD_SMI_INCLUDE_DIR=/opt/rocm/include \
  -DCUDA_DRIVER_INCLUDE_DIR=/usr/local/cuda/include
cmake --build build -j 3
ctest --test-dir build --output-on-failure
```

Use plain compilers. Cluster wrappers can link GPU libraries implicitly.
The ABI test checks the built libraries for those dependencies. For a separate
comparison against AMD's actual exports, supply its runtime file as the last
argument. The check reads ELF metadata and works across CPU architectures.

```sh
python3 tests/abi.py build/libamdhip64.so build/libamd_smi.so \
  build/libfc_xclock.so /opt/rocm/lib/libamdhip64.so.7
```

## Try a timing experiment

```sh
ctest --test-dir build -V -R clock
```

The test uses two nonblocking streams, an upload priced at 80 ms, a download
priced at 40 ms, a 10 ms host timer and a helper blocked on a socket. Without
an event edge the download finishes around 40 ms and both finish around 80 ms.
Waiting for the upload moves the download finish to 120 ms. The same ordering
must hold in paced and skip-ahead modes. CTest scopes the clock preload and
synthetic rates to the tests. No global shell configuration is needed.

For a compatible HIP client, link the library directly or select it for one
process with `LD_LIBRARY_PATH="$PWD/build" ./client`. Keep experiments isolated
from real GPU runs. Some frameworks load their own GPU libraries by absolute
path. Check which libraries loaded before interpreting any timing.

## Implementation and limits

- [HIP entry points](src/hip.map) cover a subset of ROCm 7.2.3. HIP and
  [AMD SMI](src/smi.cpp) share one [device identity](src/device.h). Unsupported
  SMI queries return a typed error so AMD's Python wrapper can bind all symbols.
  An application requiring an absent HIP export can fail to load.
- [Streams and graphs](src/streams.cpp) use the same work queues as
  [memory operations](src/memory.c). A default-stream poll reads unfinished
  predecessors without adding a barrier. Graph executables retain their launches
  across source graph destruction. Scheduling still follows XTempo's resource
  model, including its two priority levels. Low and normal priority collapse.
- [Kernel launches](src/launch.cpp) support compiler registration and
  `hipModuleLoadData` with a gfx942 ELF code object or uncompressed
  [Clang bundle](https://clang.llvm.org/docs/ClangOffloadBundler.html).
  Module inspection needs Linux self-reads via `process_vm_readv`.
  Compressed bundles and detailed kernel argument decoding are unsupported.
- XTempo's [estimator ABI](xtempo/include/fake_cuda/fc.h) receives the name,
  grid, block, dynamic shared bytes and replay identity. Code keys are local
  to a process and module lifetime. [The test estimator](tests/estimator.c)
  assigns two synthetic prices and checks each replay. A custom shared library
  exporting `fc_predict` can be selected with XTempo's existing
  `FAKE_CUDA_ESTIMATOR` setting. Unpriced kernels inherit a **10 ms placeholder**.
  The [profile](src/mi300x.h) supplies nominal capacities to the scheduler.
  Copy timing, occupancy, queue arbitration and launch costs need hardware validation.

Before making serving accuracy claims, exercise a compiled HIP program and
the target framework on x86-64, compare API traces against real ROCm, then
calibrate and validate kernel and transfer costs on separate MI300X traces.
