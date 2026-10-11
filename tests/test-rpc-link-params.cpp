// Unit test for rdma_link_params.h: PSN/MTU packing and MTU negotiation.
// Pure logic, no NIC. Guards item 02.

#include "ggml-rpc/rdma_link_params.h"

#include <cstdint>
#include <cstdio>

static int g_fail = 0;
#define CHECK(cond) do { \
    if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); g_fail++; } \
} while (0)

int main() {
    // 1. pack/unpack round-trip for every valid ibv_mtu enum (1..5).
    for (int mtu = 1; mtu <= 5; mtu++) {
        uint32_t psn = 0x00abcdef;
        uint32_t packed = rdma_psn_pack(psn, mtu);
        CHECK(rdma_psn_mtu(packed) == mtu);
        CHECK(rdma_psn_base(packed) == psn);
    }

    // 2. old peer advertises top byte 0 -> no MTU.
    CHECK(rdma_psn_mtu(0x00abcdef) == 0);

    // 3. MTU negotiation: remote 0 -> local, else the smaller.
    CHECK(rdma_mtu_min(3, 0) == 3);
    CHECK(rdma_mtu_min(3, 4) == 3);
    CHECK(rdma_mtu_min(4, 3) == 3);
    CHECK(rdma_mtu_min(5, 5) == 5);

    // 4. base preserves the low 24 bits regardless of the carried byte.
    CHECK(rdma_psn_base(rdma_psn_pack(0x00ffffff, 5)) == 0x00ffffff);
    CHECK(rdma_psn_base(rdma_psn_pack(0x00000000, 1)) == 0x00000000);

    // 5. a 24-bit base is never changed by packing then stripping.
    CHECK(rdma_psn_base(rdma_psn_pack(0x00123456, 2)) == 0x00123456);

    if (g_fail == 0) {
        printf("test-rpc-link-params: all checks passed\n");
        return 0;
    }
    printf("test-rpc-link-params: %d checks failed\n", g_fail);
    return 1;
}
