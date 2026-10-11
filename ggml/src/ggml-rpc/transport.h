#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

struct socket_t;
typedef std::shared_ptr<socket_t> socket_ptr;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB
static constexpr size_t RPC_CONN_CAPS_SIZE = 24;

struct socket_t {
    ~socket_t();

    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    // Must be called at every message boundary: the RDMA transport coalesces
    // writes into fixed-size frames and posts the trailing partial frame only
    // here. No-op on TCP.
    bool flush();

    socket_ptr accept();

    // One-sided RDMA on a live RDMA link (Linux RC only).
    // rdma_reg registers host memory for local read and remote write.
    // rdma_write_imm writes into a peer region and raises one recv
    // completion there that carries imm. The send completion is not
    // waited for; call rdma_wait_sent before the source is reused.
    bool rdma_ready() const;
    bool rdma_reg(void * ptr, size_t size, uint64_t & addr, uint32_t & rkey);
    bool rdma_write_imm(const void * src, size_t size, uint64_t remote_addr, uint32_t rkey, uint32_t imm);
    bool rdma_wait_sent();
    bool rdma_wait_imm(uint32_t & imm);

    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);

    static socket_ptr create_server(const char * host, int port);
    static socket_ptr connect(const char * host, int port);

private:
    struct impl;
    explicit socket_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

bool rpc_transport_init();
void rpc_transport_shutdown();
