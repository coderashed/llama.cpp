// Unit test for rx_reassembler (ggml/src/ggml-rpc/rdma_reassembler.h).
// Drives the reassembler with a fake frame feed, no NIC needed.
// Guards the fix for the rdma_recv overflow (spike 00, item 01).

#include "ggml-rpc/rdma_reassembler.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;
#define CHECK(cond) do { \
    if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); g_fail++; } \
} while (0)

// A posted RECV buffer is RDMA_CHUNK bytes; a frame fills its first byte_len bytes.
static constexpr size_t CHUNK = RX_REASSEMBLER_CHUNK;

// Fill one slot buffer with a byte pattern keyed to the slot, return the buffer.
static std::vector<uint8_t> make_slot(int slot, size_t byte_len) {
    std::vector<uint8_t> buf(CHUNK, 0);
    for (size_t i = 0; i < byte_len; i++) {
        buf[i] = (uint8_t)(slot * 31 + i);
    }
    return buf;
}

// Drive reasm to satisfy one recv(dst,size) from a scripted list of frames.
// Returns true on success; records which slots were reposted, in order.
struct frame { int slot; size_t byte_len; };
static bool run_recv(rx_reassembler & reasm,
                     std::vector<frame> & feed, size_t & feed_pos,
                     std::vector<std::vector<uint8_t>> & slots,
                     uint8_t * dst, size_t size,
                     std::vector<int> & reposted) {
    size_t rem = size;
    while (rem > 0) {
        if (!reasm.has_pending()) {
            if (feed_pos >= feed.size()) { return false; } // feed exhausted early
            frame f = feed[feed_pos++];
            if (!reasm.set_frame(f.slot, f.byte_len)) { return false; } // protocol error
        }
        int slot = reasm.pending_slot();
        size_t n = reasm.drain(slots[slot].data(), dst, rem);
        dst += n;
        rem -= n;
        if (reasm.frame_done()) {
            reposted.push_back(reasm.take_slot());
        }
    }
    return true;
}

int main() {
    // 1. frame larger than read: 256-byte read from a 4096-byte frame.
    {
        rx_reassembler reasm;
        std::vector<std::vector<uint8_t>> slots(4);
        slots[0] = make_slot(0, 4096);
        std::vector<frame> feed = {{0, 4096}};
        size_t pos = 0;
        std::vector<int> reposted;
        uint8_t out[256];
        CHECK(run_recv(reasm, feed, pos, slots, out, 256, reposted));
        CHECK(memcmp(out, slots[0].data(), 256) == 0);   // got the first 256 bytes
        CHECK(reposted.empty());                          // slot NOT reposted yet
        CHECK(reasm.has_pending());                       // 3840 bytes still held
        // next read of 3840 drains the rest and reposts the slot
        std::vector<uint8_t> out2(3840);
        CHECK(run_recv(reasm, feed, pos, slots, out2.data(), 3840, reposted));
        CHECK(memcmp(out2.data(), slots[0].data() + 256, 3840) == 0);
        CHECK(reposted.size() == 1 && reposted[0] == 0);
        CHECK(!reasm.has_pending());
    }

    // 2. one read spanning 3 frames of 100 bytes each.
    {
        rx_reassembler reasm;
        std::vector<std::vector<uint8_t>> slots(3);
        for (int s = 0; s < 3; s++) slots[s] = make_slot(s, 100);
        std::vector<frame> feed = {{0, 100}, {1, 100}, {2, 100}};
        size_t pos = 0;
        std::vector<int> reposted;
        uint8_t out[300];
        CHECK(run_recv(reasm, feed, pos, slots, out, 300, reposted));
        CHECK(memcmp(out + 0,   slots[0].data(), 100) == 0);
        CHECK(memcmp(out + 100, slots[1].data(), 100) == 0);
        CHECK(memcmp(out + 200, slots[2].data(), 100) == 0);
        CHECK(reposted.size() == 3);                      // all three reposted
    }

    // 3. 1-byte reads across a single 4-byte frame: repost only on the 4th byte.
    {
        rx_reassembler reasm;
        std::vector<std::vector<uint8_t>> slots(1);
        slots[0] = make_slot(0, 4);
        std::vector<frame> feed = {{0, 4}};
        size_t pos = 0;
        std::vector<int> reposted;
        for (int i = 0; i < 4; i++) {
            uint8_t b;
            CHECK(run_recv(reasm, feed, pos, slots, &b, 1, reposted));
            CHECK(b == slots[0][i]);
            CHECK(reposted.size() == (size_t)(i == 3 ? 1 : 0));
        }
    }

    // 4. zero-length frame while bytes are still wanted -> protocol error.
    {
        rx_reassembler reasm;
        CHECK(!reasm.set_frame(0, 0));
    }

    // 5. oversized frame (byte_len > CHUNK) -> protocol error, no copy.
    {
        rx_reassembler reasm;
        CHECK(!reasm.set_frame(0, CHUNK + 1));
    }

    // 6. exact fit: read == frame len -> one repost, no leftover.
    {
        rx_reassembler reasm;
        std::vector<std::vector<uint8_t>> slots(1);
        slots[0] = make_slot(0, 128);
        std::vector<frame> feed = {{0, 128}};
        size_t pos = 0;
        std::vector<int> reposted;
        uint8_t out[128];
        CHECK(run_recv(reasm, feed, pos, slots, out, 128, reposted));
        CHECK(memcmp(out, slots[0].data(), 128) == 0);
        CHECK(reposted.size() == 1 && reposted[0] == 0);
        CHECK(!reasm.has_pending());
    }

    if (g_fail == 0) {
        printf("test-rpc-rx-reassembly: all checks passed\n");
        return 0;
    }
    printf("test-rpc-rx-reassembly: %d checks failed\n", g_fail);
    return 1;
}
