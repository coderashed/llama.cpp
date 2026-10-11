#pragma once

// RC link parameter helpers for the RDMA transport: carry the local path MTU
// in the free top byte of the 24-bit PSN field, and negotiate the common MTU.
// Pure logic, no verbs types, so it is unit-testable with no NIC.

#include <cstdint>

// PSN is 24 bits (qp_num & 0xffffff), so the top byte is free. ibv_mtu is 1..5,
// which fits in 3 bits. 0 in those bits means "peer advertised no MTU" (old peer).
static constexpr uint32_t RDMA_PSN_MASK = 0x00ffffffu;
static constexpr int      RDMA_PSN_MTU_SHIFT = 24;
static constexpr uint32_t RDMA_PSN_MTU_BITS  = 0x7u;

// Pack a 24-bit PSN and an MTU enum (1..5) into one wire word.
inline uint32_t rdma_psn_pack(uint32_t psn24, int mtu) {
    return (psn24 & RDMA_PSN_MASK) | ((uint32_t)(mtu & RDMA_PSN_MTU_BITS) << RDMA_PSN_MTU_SHIFT);
}

// Recover the real 24-bit PSN for use as rq_psn.
inline uint32_t rdma_psn_base(uint32_t psn) {
    return psn & RDMA_PSN_MASK;
}

// Recover the peer MTU enum (0 if the peer advertised none).
inline int rdma_psn_mtu(uint32_t psn) {
    return (int)((psn >> RDMA_PSN_MTU_SHIFT) & RDMA_PSN_MTU_BITS);
}

// Common MTU: the smaller of the two, but a remote 0 means "unknown" so keep local.
inline int rdma_mtu_min(int local_mtu, int remote_mtu) {
    if (remote_mtu == 0) {
        return local_mtu;
    }
    return remote_mtu < local_mtu ? remote_mtu : local_mtu;
}
