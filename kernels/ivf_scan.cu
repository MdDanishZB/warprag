// ivf_scan.cu (Phase 3, instrumented in Phase 4): scan the probed inverted
// lists, naive mapping.
//
// Work decomposition: one thread block per (query, probed list) pair,
// blockIdx.x = query * nprobe + p. The block's 4 warps sweep the list in
// 32-vector tiles with the Phase 2 warp tile scanner (warp_scan_rows: each
// tile row is one coalesced load, the dot products come from shared memory),
// then block_merge_write reduces the 4 warps' queues to one partial top-K
// list per (query, list). merge.cu turns each query's nprobe partial lists
// into its final top-K.
//
// The weakness Phase 4 measures and fixes (ivf_scan_chunked.cu): a block's
// work is the length of its list, and k-means lists are uneven, so a few
// long-list blocks keep running while the rest of the GPU sits idle. Each
// block also has at most one list's worth of work, so with batch 1 and
// nprobe 16 there are only 16 blocks for 40 SMs.
//
// INSTR = true adds the SM-timeline record (wr_record_block) per block; the
// tl argument is ignored when INSTR = false.
#include "common.cuh"

#define SCAN_WARPS 4

template <int K, bool INSTR>
__global__ void ivf_scan_naive(const float* __restrict__ Q, const float* __restrict__ Xl,
                               const float* __restrict__ norm_l, const int* __restrict__ ids,
                               const int* __restrict__ list_off, const int* __restrict__ probes,
                               int nprobe, int dim, float* __restrict__ pd, int* __restrict__ pi,
                               unsigned long long* __restrict__ tl) {
    extern __shared__ float s_q[];                     // [dim]: this block's query
    __shared__ float s_tile[SCAN_WARPS * WR_STILE];    // one private tile per warp (16.9 KB)
    __shared__ float s_md[SCAN_WARPS * K];
    __shared__ int s_mi[SCAN_WARPS * K];

    unsigned long long t_start = 0;
    if (INSTR && threadIdx.x == 0) t_start = wr_globaltimer();

    const int item = blockIdx.x;
    const int qi = item / nprobe;
    const int list = probes[item];
    const long long b = list >= 0 ? list_off[list] : 0;
    const long long e = list >= 0 ? list_off[list + 1] : 0;

    for (int c = threadIdx.x; c < dim; c += blockDim.x) s_q[c] = Q[(long long)qi * dim + c];
    __syncthreads();

    const int warp = wr_warp_id();
    LaneQueue<K> q;
    q.init();
    warp_scan_rows<K>(s_q, Xl, norm_l, ids, b, e, dim, warp, SCAN_WARPS, s_tile + warp * WR_STILE, q);
    block_merge_write<K, SCAN_WARPS>(q, s_md, s_mi, pd + (long long)item * K, pi + (long long)item * K);

    if (INSTR) {
        __syncthreads();
        if (threadIdx.x == 0) wr_record_block(tl, item, t_start, e - b);
    }
}
