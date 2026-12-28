#include <hip/hip_runtime_api.h>
#include <fake_cuda/fc.h>
#include <assert.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int sockets[2];
static atomic_int receiving;
static uint64_t received_at;

static void *receiver(void *unused) {
    (void)unused;
    char byte;
    atomic_store(&receiving, 1);
    assert(recv(sockets[1], &byte, 1, 0) == 1 && byte == 'x');
    received_at = fc_now_ns();
    return NULL;
}

// The test rates give an 80 ms upload and 40 ms download. The second
// stream finishes at 40 ms normally and at 120 ms with an explicit edge.
static void run(int wait) {
    hipStream_t first, second;
    hipEvent_t ready;
    const size_t n = 8000000;
    unsigned char *host, *dev;
    assert(hipHostMalloc((void **)&host, n * 2, 0) == hipSuccess);
    assert(hipMalloc((void **)&dev, n * 2) == hipSuccess);
    assert(hipStreamCreateWithFlags(&first, hipStreamNonBlocking) == hipSuccess);
    assert(hipStreamCreateWithFlags(&second, hipStreamNonBlocking) == hipSuccess);
    assert(hipEventCreate(&ready) == hipSuccess);
    pthread_t peer;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    atomic_store(&receiving, 0);
    assert(pthread_create(&peer, NULL, receiver, NULL) == 0);
    while (!atomic_load(&receiving)) sched_yield();
    uint64_t start = fc_now_ns();
    assert(hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, first) == hipSuccess);
    assert(hipEventRecord(ready, first) == hipSuccess);
    if (wait) assert(hipStreamWaitEvent(second, ready, 0) == hipSuccess);
    assert(hipMemcpyAsync(host + n, dev + n, n, hipMemcpyDeviceToHost, second) == hipSuccess);
    struct timespec delay = {.tv_nsec = 10000000};
    assert(!nanosleep(&delay, NULL));
    double timer = (fc_now_ns() - start) / 1e6;
    assert(hipSetDevice(1) == hipErrorInvalidDevice);
    assert(hipEventQuery(ready) == hipErrorNotReady);
    assert(hipGetLastError() == hipErrorInvalidDevice);
    assert(hipStreamSynchronize(second) == hipSuccess);
    uint64_t sync = fc_now_ns();
    assert(hipEventQuery(ready) == (wait ? hipSuccess : hipErrorNotReady));
    assert(send(sockets[0], "x", 1, 0) == 1);
    assert(pthread_join(peer, NULL) == 0);
    assert(hipStreamSynchronize(first) == hipSuccess);
    uint64_t end = fc_now_ns();
    assert(hipEventQuery(ready) == hipSuccess);
    double elapsed = (sync - start) / 1e6;
    double total = (end - start) / 1e6;
    printf("wait=%d timer=%.3f ms second=%.3f ms total=%.3f ms\n", wait, timer, elapsed, total);
    assert(timer >= 9.9 && timer < elapsed);
    assert(sync <= received_at && received_at <= end);
    assert(elapsed >= (wait ? 119.9 : 39.9) && elapsed < (wait ? 140 : 60));
    assert(total >= (wait ? 119.9 : 79.9) && total < (wait ? 140 : 100));
    close(sockets[0]);
    close(sockets[1]);
    assert(hipEventDestroy(ready) == hipSuccess);
    assert(hipStreamDestroy(first) == hipSuccess);
    assert(hipStreamDestroy(second) == hipSuccess);
    assert(hipFree(dev) == hipSuccess);
    assert(hipHostFree(host) == hipSuccess);
}

static void polling_and_free(void) {
    hipStream_t upload, download, other;
    void *host, *dev;
    const size_t n = 8000000;
    assert(hipStreamCreate(&upload) == hipSuccess && hipStreamCreate(&download) == hipSuccess);
    assert(hipStreamCreateWithFlags(&other, hipStreamNonBlocking) == hipSuccess);
    assert(hipHostMalloc(&host, n * 2, 0) == hipSuccess);
    assert(hipMalloc(&dev, n * 2) == hipSuccess);
    for (int i = 0; i < 5; ++i) assert(hipStreamQuery(NULL) == hipSuccess);
    assert(hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, upload) == hipSuccess);
    for (int i = 0; i < 5; ++i) assert(hipStreamQuery(NULL) == hipErrorNotReady);
    assert(hipMemcpyAsync((char *)host + n, (char *)dev + n, n, hipMemcpyDeviceToHost, download) == hipSuccess);
    assert(hipStreamSynchronize(download) == hipSuccess);
    // A poll that had enqueued a legacy barrier would serialize these streams.
    assert(hipStreamQuery(upload) == hipErrorNotReady);
    assert(hipStreamSynchronize(NULL) == hipSuccess);
    assert(hipStreamQuery(upload) == hipSuccess);
    assert(hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, other) == hipSuccess);
    assert(hipStreamQuery(NULL) == hipSuccess && hipStreamQuery(other) == hipErrorNotReady);
    assert(hipFree(dev) == hipSuccess && hipStreamQuery(other) == hipSuccess);
    assert(hipHostFree(host) == hipSuccess);
    assert(hipStreamDestroy(upload) == hipSuccess && hipStreamDestroy(download) == hipSuccess);
    assert(hipStreamDestroy(other) == hipSuccess);
}

int main(int argc, char **argv) {
    (void)argv;
    assert(hipInit(0) == hipSuccess);
    int skip = argc == 2;
    assert(fc_clock_mode() == skip);
    if (skip) {
        const int *mode = dlsym(RTLD_DEFAULT, "fc_xclock_mode");
        assert(mode && *mode == 1);
    }
    run(0);
    run(1);
    polling_and_free();
}
