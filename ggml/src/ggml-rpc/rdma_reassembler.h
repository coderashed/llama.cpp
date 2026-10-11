#pragma once

// Turns completed fixed-size RECV frames into exact-size reads for the RDMA
// transport. A frame longer than the pending read is kept; its tail serves the
// next read. This bounds the copy that rdma_recv used to do unchecked.
// Pure logic, no verbs types, so it is unit-testable with a plain buffer.

#include <cstddef>
#include <cstdint>
#include <cstring>

// A posted RECV buffer is RDMA_CHUNK bytes, so a frame can never be longer.
// Kept as its own constant to decouple the header from transport.cpp internals.
#ifndef RX_REASSEMBLER_CHUNK
#define RX_REASSEMBLER_CHUNK (256 * 1024)
#endif

struct rx_reassembler {
    bool has_pending() const { return slot >= 0; }

    // Start a new frame. Returns false on a bad length (peer protocol error):
    // empty frame, or longer than a posted RECV buffer.
    bool set_frame(int frame_slot, size_t byte_len) {
        if (byte_len == 0 || byte_len > cap) {
            return false;
        }
        slot = frame_slot;
        off  = 0;
        len  = byte_len;
        return true;
    }

    // Copy up to want bytes of the pending frame into dst. src is the pending
    // frame's RECV buffer. Returns the number of bytes copied (never > want,
    // never past the frame).
    size_t drain(const uint8_t * src, uint8_t * dst, size_t want) {
        size_t avail = len - off;
        size_t n = want < avail ? want : avail;
        memcpy(dst, src + off, n);
        off += n;
        return n;
    }

    bool frame_done() const { return off == len; }

    // Hand back the fully drained slot so the caller can repost it, clear state.
    int take_slot() {
        int s = slot;
        slot = -1;
        off = 0;
        len = 0;
        return s;
    }

    int    pending_slot() const { return slot; }

private:
    int    slot = -1;                        // -1 = no pending frame
    size_t off  = 0;                         // bytes of the frame already served
    size_t len  = 0;                         // frame length
    size_t cap  = RX_REASSEMBLER_CHUNK;      // max valid frame length
};
