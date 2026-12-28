#include "runtime.h"

#include "impl/scheduler.h"
#include <cstdlib>
#include <mutex>

hipError_t hipStreamCreateWithPriority(hipStream_t *stream, unsigned flags, int priority) {
    if (!stream || (flags & ~hipStreamNonBlocking))
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUstream handle;
    HIP_TRY(from_cuda(cuStreamCreateWithPriority(&handle, flags, priority)));
    *stream = (hipStream_t)handle;
    return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned flags) {
    return hipStreamCreateWithPriority(stream, flags, 0);
}

hipError_t hipStreamCreate(hipStream_t *stream) {
    return hipStreamCreateWithFlags(stream, hipStreamDefault);
}

hipError_t hipDeviceGetStreamPriorityRange(int *least, int *greatest) {
    HIP_TRY(ensure_context());
    return from_cuda(cuCtxGetStreamPriorityRange(least, greatest));
}

hipError_t hipStreamGetPriority(hipStream_t stream, int *priority) {
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamGetPriority(as_stream(stream), priority));
}

hipError_t hipStreamGetFlags(hipStream_t stream, unsigned *flags) {
    if (!stream)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamGetFlags(as_stream(stream), flags));
}

hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t *device) {
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamGetDevice(as_stream(stream), device));
}

hipError_t hipStreamDestroy(hipStream_t stream) {
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamDestroy(as_stream(stream)));
}

// Snapshot the default stream and all blocking streams without inserting a
// barrier. A poll must not serialize later work on independent streams.
static hipError_t null_stream_status(bool wait) try {
    using namespace fake_cuda::detail;
    DriverCall call(wait ? "hipStreamSynchronize" : "hipStreamQuery");
    CUcontext context;
    HIP_TRY(from_cuda(virtual_core_current(&context)));
    Scheduler& s = scheduler();
    std::vector<OpPtr> pending;
    {
        std::scoped_lock lock(s.mutex);
        s.reap();
        pending = s.queue.predecessors(key_for(context, nullptr));
    }
    if (!wait) return pending.empty() ? hipSuccess : hipErrorNotReady;
    for (const auto& op : pending) s.wait_for(op, {}, WpsKind::stream);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return record_error(hipErrorOutOfMemory);
}

hipError_t hipStreamQuery(hipStream_t stream) {
    HIP_TRY(ensure_context());
    if (!stream)
        return null_stream_status(false);
    return from_cuda(cuStreamQuery(as_stream(stream)));
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
    HIP_TRY(ensure_context());
    if (!stream)
        return null_stream_status(true);
    return from_cuda(cuStreamSynchronize(as_stream(stream)));
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags) {
    if (flags != hipEventWaitDefault)
        return record_error(flags == hipEventWaitExternal ? hipErrorNotSupported : hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamWaitEvent(as_stream(stream), (CUevent)event, 0));
}

hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned flags) {
    const unsigned supported = hipEventBlockingSync | hipEventDisableTiming;
    const unsigned unsupported = hipEventInterprocess | hipEventDisableSystemFence |
                                 hipEventReleaseToDevice | hipEventReleaseToSystem;
    if (!event || (flags & ~(supported | unsupported)))
        return record_error(hipErrorInvalidValue);
    if (flags & unsupported)
        return record_error(hipErrorNotSupported);
    HIP_TRY(ensure_context());
    CUevent handle;
    HIP_TRY(from_cuda(cuEventCreate(&handle, flags)));
    *event = (hipEvent_t)handle;
    return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t *event) {
    return hipEventCreateWithFlags(event, hipEventDefault);
}

hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned flags) {
    if (flags != hipEventRecordDefault)
        return record_error(flags == hipEventRecordExternal ? hipErrorNotSupported : hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    return from_cuda(cuEventRecord((CUevent)event, as_stream(stream)));
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
    return hipEventRecordWithFlags(event, stream, hipEventRecordDefault);
}

hipError_t hipEventSynchronize(hipEvent_t event) {
    HIP_TRY(ensure_context());
    return from_cuda(cuEventSynchronize((CUevent)event));
}

hipError_t hipEventQuery(hipEvent_t event) {
    HIP_TRY(ensure_context());
    return from_cuda(cuEventQuery((CUevent)event));
}

hipError_t hipEventElapsedTime(float *ms, hipEvent_t start, hipEvent_t stop) {
    HIP_TRY(ensure_context());
    return from_cuda(cuEventElapsedTime(ms, (CUevent)start, (CUevent)stop));
}

hipError_t hipEventDestroy(hipEvent_t event) {
    HIP_TRY(ensure_context());
    return from_cuda(cuEventDestroy((CUevent)event));
}

hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode *mode) {
    if (!mode)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUstreamCaptureMode value = (CUstreamCaptureMode)*mode;
    HIP_TRY(from_cuda(cuThreadExchangeStreamCaptureMode(&value)));
    *mode = (hipStreamCaptureMode)value;
    return hipSuccess;
}

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
    if (!stream || stream == hipStreamLegacy)
        return record_error(hipErrorStreamCaptureUnsupported);
    HIP_TRY(ensure_context());
    return from_cuda(cuStreamBeginCapture(as_stream(stream), (CUstreamCaptureMode)mode));
}

hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus *status) {
    if (!status)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUstreamCaptureStatus state;
    HIP_TRY(from_cuda(cuStreamIsCapturing(as_stream(stream), &state)));
    *status = (hipStreamCaptureStatus)state;
    return hipSuccess;
}

hipError_t hipStreamGetCaptureInfo_v2(hipStream_t stream, hipStreamCaptureStatus *status,
                                      unsigned long long *id, hipGraph_t *graph,
                                      const hipGraphNode_t **dependencies, size_t *count) {
    if (!status)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUstreamCaptureStatus state;
    cuuint64_t capture_id = 0;
    CUgraph handle = NULL;
    const CUgraphNode *nodes = NULL;
    HIP_TRY(from_cuda(cuStreamGetCaptureInfo(as_stream(stream), &state, id ? &capture_id : NULL,
                                            graph ? &handle : NULL, dependencies ? &nodes : NULL,
                                            NULL, count)));
    *status = (hipStreamCaptureStatus)state;
    if (state == CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        if (id) *id = capture_id;
        if (graph) *graph = (hipGraph_t)handle;
        if (dependencies) *dependencies = (const hipGraphNode_t *)nodes;
    }
    return hipSuccess;
}

hipError_t hipStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus *status,
                                   unsigned long long *id) {
    return hipStreamGetCaptureInfo_v2(stream, status, id, NULL, NULL, NULL);
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t *graph) {
    if (!graph)
        return record_error(hipErrorInvalidValue);
    HIP_TRY(ensure_context());
    CUgraph handle = NULL;
    hipError_t result = from_cuda(cuStreamEndCapture(as_stream(stream), &handle));
    *graph = (hipGraph_t)handle;
    return result;
}

hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t *nodes, size_t *count) {
    HIP_TRY(ensure_context());
    if (!nodes || !count)
        return from_cuda(cuGraphGetNodes((CUgraph)graph, NULL, count));
    const size_t capacity = *count;
    auto handles = static_cast<CUgraphNode *>(calloc(capacity ? capacity : 1, sizeof(CUgraphNode)));
    if (!handles)
        return record_error(hipErrorOutOfMemory);
    hipError_t result = from_cuda(cuGraphGetNodes((CUgraph)graph, handles, count));
    if (result == hipSuccess) {
        for (size_t i = 0; i < capacity; ++i)
            nodes[i] = (hipGraphNode_t)handles[i];
    }
    free(handles);
    return result;
}

hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t *exec, hipGraph_t graph,
                                       unsigned long long flags) {
    if (!exec)
        return record_error(hipErrorInvalidValue);
    if (flags)
        return record_error(hipErrorNotSupported);
    HIP_TRY(ensure_context());
    CUgraphExec handle;
    HIP_TRY(from_cuda(cuGraphInstantiateWithFlags(&handle, (CUgraph)graph, 0)));
    *exec = (hipGraphExec_t)handle;
    return hipSuccess;
}

hipError_t hipGraphInstantiate(hipGraphExec_t *exec, hipGraph_t graph, hipGraphNode_t *error_node,
                               char *log, size_t size) {
    if (error_node) *error_node = NULL;
    if (log && size) log[0] = '\0';
    return hipGraphInstantiateWithFlags(exec, graph, 0);
}

hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
    HIP_TRY(ensure_context());
    return from_cuda(cuGraphLaunch((CUgraphExec)exec, as_stream(stream)));
}

hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
    HIP_TRY(ensure_context());
    return from_cuda(cuGraphExecDestroy((CUgraphExec)exec));
}

hipError_t hipGraphDestroy(hipGraph_t graph) {
    HIP_TRY(ensure_context());
    return from_cuda(cuGraphDestroy((CUgraph)graph));
}
