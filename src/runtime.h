#pragma once
#include <hip/hip_runtime_api.h>
#include <cuda.h>

#ifdef __cplusplus
extern "C" {
#endif
hipError_t ensure_context(void);
hipError_t from_cuda(CUresult result);
hipError_t record_error(hipError_t error);
#ifdef __cplusplus
}
#endif

#define HIP_TRY(expression) do {                   \
    hipError_t status_ = (expression);             \
    if (status_ != hipSuccess) return status_;     \
} while (0)

static inline CUstream as_stream(hipStream_t stream) {
    if (stream == hipStreamLegacy) return CU_STREAM_LEGACY;
    if (stream == hipStreamPerThread) return CU_STREAM_PER_THREAD;
    return (CUstream)stream;
}
