// Test-only pricing plug-in for the two vector_add implementations in launch.cpp.
#include <fake_cuda/fc.h>
#include <assert.h>
#include <string.h>

static uint64_t keys[2];
static unsigned calls;

int fc_predict(const fc_kernel_query *q, fc_demand *demand) {
    assert(q->abi_version == FC_ABI_VERSION);
    assert(!strcmp(q->kernel_name, "vector_add"));
    assert(q->grid[0] == 32 && q->block[0] == 64);
    assert(q->grid[1] == 1 && q->grid[2] == 1 && q->block[1] == 1 && q->block[2] == 1);
    assert(!q->args && !q->args_bytes && q->code_key);
    unsigned module = q->shared_bytes == 0;
    assert(module || q->shared_bytes == 128);
    if (!keys[module]) keys[module] = q->code_key;
    assert(keys[module] == q->code_key && keys[0] != keys[1]);
    if (calls == 0) {
        assert(!q->graph_exec_id && !module);
    } else {
        assert(q->graph_exec_id && q->graph_replay == (calls + 1) / 2);
        assert(module == (calls % 2 == 0));
    }
    ++calls;
    *demand = (fc_demand){.isolated_ns = module ? 4000000 : 3000000, .supported = 1};
    return 0;
}

unsigned predicted_launches(void) { return calls; }
