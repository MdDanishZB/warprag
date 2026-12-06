// ivf_scan_chunked.cu (Phase 4, Contribution B): load-balanced IVF scan.
//
// Instead of one block per (query, probed list), whose work is the list's
// length, every probed list is cut into fixed-size chunks of `chunk` vectors
// and each chunk is one work item, one block. All blocks get (nearly) the
// same amount of work, so no block runs several times longer than the rest,
// and a single query probing 16 lists yields ~16 x (list length / chunk)
// blocks instead of 16, enough to fill 40 SMs even at batch 1.
//
// The work list is built on the GPU in three steps:
//   1. count_chunks     chunks per (query, probe) pair
//   2. exclusive scan   item offset of every pair (the Phase 3 prefix-sum kernel)
//   3. fill_work_items  each pair writes its items (query, begin, end)
// Items of one query are contiguous (pairs are query-major), so query q owns
// partial lists item_off[q*nprobe] .. item_off[(q+1)*nprobe]-1 and merge.cu
// reduces them with that offsets array.
//
// Cost of the balance: more partial lists to merge (one per chunk instead of
// one per list), one host read of the total item count, and the query being
// staged once per chunk instead of once per list.
#include "common.cuh"

#define SCAN_WARPS 4

extern "C" __global__ void count_chunks(const int* __restrict__ probes, const int* __restrict__ list_off,
                                        int npairs, int chunk, int* __restrict__ nch) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const int l = probes[p];
    const int len = l >= 0 ? list_off[l + 1] - list_off[l] : 0;
    nch[p] = (len + chunk - 1) / chunk;
}

extern "C" __global__ void fill_work_items(const int* __restrict__ probes, const int* __restrict__ list_off,
                                           const int* __restrict__ item_off, int npairs, int nprobe,
                                           int chunk, int* __restrict__ item_q, int* __restrict__ item_b,
                                           int* __restrict__ item_e) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const int l = probes[p];
    if (l < 0) return;
    const int b = list_off[l], e = list_off[l + 1], q = p / nprobe;
    int o = item_off[p];
    for (int s = b; s < e; s += chunk, ++o) {
        item_q[o] = q;
        item_b[o] = s;
        item_e[o] = min(e, s + chunk);
    }
}

// One block per work item; otherwise the same body as ivf_scan_naive.
template <int K, bool INSTR>
__global__ void ivf_scan_chunked(const float* __restrict__ Q, const float* __restrict__ Xl,
                                 const float* __restrict__ norm_l, const int* __restrict__ ids,
                                 const int* __restrict__ item_q, const int* __restrict__ item_b,
                                 const int* __restrict__ item_e, int dim,
                                 float* __restrict__ pd, int* __restrict__ pi,
                                 unsigned long long* __restrict__ tl) {
    extern __shared__ float s_q[];
    __shared__ float s_tile[SCAN_WARPS * WR_STILE];
    __shared__ float s_md[SCAN_WARPS * K];
    __shared__ int s_mi[SCAN_WARPS * K];

    unsigned long long t_start = 0;
    if (INSTR && threadIdx.x == 0) t_start = wr_globaltimer();

    const int item = blockIdx.x;
    const int qi = item_q[item];
    const long long b = item_b[item], e = item_e[item];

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
