#include <hip/hip_runtime_api.h>
#include <assert.h>

static void test_events(hipStream_t producer, hipStream_t consumer,
                        void *dst, void *src, size_t bytes) {
    hipEvent_t start, ready, end;
    assert(hipEventCreate(&start) == hipSuccess);
    assert(hipEventCreateWithFlags(&ready, hipEventDisableTiming) == hipSuccess);
    assert(hipEventCreateWithFlags(&end, hipEventBlockingSync) == hipSuccess);
    assert(hipEventQuery(ready) == hipSuccess);
    assert(hipEventRecord(start, producer) == hipSuccess);
    assert(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, producer) == hipSuccess);
    assert(hipEventRecordWithFlags(ready, producer, hipEventRecordDefault) == hipSuccess);
    assert(hipStreamWaitEvent(consumer, ready, hipEventWaitDefault) == hipSuccess);
    assert(hipEventRecord(end, consumer) == hipSuccess);
    assert(hipEventSynchronize(end) == hipSuccess);
    assert(hipEventQuery(ready) == hipSuccess);
    assert(hipStreamQuery(producer) == hipSuccess);
    float elapsed = 0;
    assert(hipEventElapsedTime(&elapsed, start, end) == hipSuccess);
    assert(elapsed > 0);
    assert(hipEventElapsedTime(&elapsed, ready, end) != hipSuccess);
    assert(hipEventRecordWithFlags(start, producer, hipEventRecordExternal) == hipErrorNotSupported);
    assert(hipStreamWaitEvent(consumer, ready, hipEventWaitExternal) == hipErrorNotSupported);
    assert(hipEventDestroy(start) == hipSuccess);
    assert(hipEventDestroy(ready) == hipSuccess);
    assert(hipEventDestroy(end) == hipSuccess);
}

static void test_capture(hipStream_t stream, hipStream_t replay_stream,
                         void *dst, void *src, size_t bytes) {
    hipStreamCaptureStatus status;
    assert(hipStreamIsCapturing(stream, &status) == hipSuccess);
    assert(status == hipStreamCaptureStatusNone);
    assert(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess);
    unsigned long long id = 0;
    assert(hipStreamGetCaptureInfo(stream, &status, &id) == hipSuccess);
    assert(status == hipStreamCaptureStatusActive);
    assert(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess);
    // Captured work is only recorded. A null-stream wait cannot execute it
    // or invalidate this capture, including when the stream is blocking.
    assert(hipStreamQuery(NULL) == hipSuccess);
    assert(hipStreamSynchronize(NULL) == hipSuccess);
    assert(hipStreamIsCapturing(stream, &status) == hipSuccess);
    assert(status == hipStreamCaptureStatusActive);
    hipGraph_t graph = NULL;
    assert(hipStreamEndCapture(stream, &graph) == hipSuccess);
    assert(graph != NULL);
    assert(hipStreamIsCapturing(stream, &status) == hipSuccess);
    assert(status == hipStreamCaptureStatusNone);

    size_t count = 0;
    assert(hipGraphGetNodes(graph, NULL, &count) == hipSuccess);
    assert(count == 1);
    hipGraphNode_t node = NULL;
    assert(hipGraphGetNodes(graph, &node, &count) == hipSuccess);
    assert(count == 1 && node != NULL);
    hipGraphExec_t exec;
    assert(hipGraphInstantiateWithFlags(&exec, graph, hipGraphInstantiateFlagUpload)
           == hipErrorNotSupported);
    assert(hipGraphInstantiate(&exec, graph, NULL, NULL, 0) == hipSuccess);
    assert(hipGraphDestroy(graph) == hipSuccess);

    // Each replay must enqueue work even after the source graph is gone.
    hipEvent_t start, stop;
    assert(hipEventCreate(&start) == hipSuccess);
    assert(hipEventCreate(&stop) == hipSuccess);
    for (int i = 0; i < 3; ++i) {
        assert(hipEventRecord(start, replay_stream) == hipSuccess);
        assert(hipGraphLaunch(exec, replay_stream) == hipSuccess);
        assert(hipEventRecord(stop, replay_stream) == hipSuccess);
        assert(hipStreamSynchronize(replay_stream) == hipSuccess);
        float elapsed = 0;
        assert(hipEventElapsedTime(&elapsed, start, stop) == hipSuccess);
        assert(elapsed > 0);
    }
    assert(hipEventDestroy(start) == hipSuccess);
    assert(hipEventDestroy(stop) == hipSuccess);
    assert(hipGraphExecDestroy(exec) == hipSuccess);
}

int main(void) {
    hipStream_t producer, consumer;
    assert(hipStreamCreateWithFlags(&producer, 0x40) == hipErrorInvalidValue);
    assert(hipStreamCreateWithFlags(&producer, hipStreamNonBlocking) == hipSuccess);
    assert(hipStreamCreate(&consumer) == hipSuccess);
    unsigned flags;
    assert(hipStreamGetFlags(producer, &flags) == hipSuccess && flags == hipStreamNonBlocking);
    assert(hipStreamGetFlags(consumer, &flags) == hipSuccess && flags == hipStreamDefault);
    assert(hipStreamGetFlags(NULL, &flags) == hipErrorInvalidValue);
    assert(hipStreamBeginCapture(NULL, hipStreamCaptureModeGlobal) == hipErrorStreamCaptureUnsupported);
    assert(hipStreamSynchronize(hipStreamPerThread) == hipSuccess);

    const size_t bytes = 8 * 1024 * 1024;
    void *src, *dst;
    assert(hipMalloc(&src, bytes) == hipSuccess);
    assert(hipMalloc(&dst, bytes) == hipSuccess);
    assert(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, consumer) == hipSuccess);
    assert(hipStreamSynchronize(NULL) == hipSuccess);
    assert(hipStreamQuery(consumer) == hipSuccess);
    test_events(producer, consumer, dst, src, bytes);
    test_capture(producer, consumer, dst, src, bytes);
    test_capture(consumer, producer, dst, src, bytes);
    assert(hipFree(src) == hipSuccess);
    assert(hipFree(dst) == hipSuccess);
    assert(hipStreamDestroy(producer) == hipSuccess);
    assert(hipStreamDestroy(consumer) == hipSuccess);
    return 0;
}
