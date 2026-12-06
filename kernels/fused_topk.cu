// fused_topk.cu (Phase 2, Contribution A): distance + top-K in one kernel.
//
// The two-step engine (Phase 1) writes every distance to global memory and
// reads it back for top-K: 2 x 4 bytes per (query, vector) pair, which for
// 256 queries x 1M vectors is 2 GB of traffic per batch. Here each distance is
// consumed the moment it is computed: it goes straight into the lane's
// register top-K queue and never leaves the SM. Only K results per (query,
// segment) are written. The same idea as FlashAttention not materialising the
// attention matrix.
//
// Grid: (query blocks) x (database segments). Segments give small batches
// enough blocks to fill the GPU; each (query, segment) writes one partial
// top-K list and merge.cu reduces the segments per query.
//
// Two variants, chosen by batch size in engine/fused.py:
//   fused_topk_q1  one query per block; its 8 warps sweep different 32-vector
//                  tiles of the segment (warp_scan_rows, no block sync in the
//                  loop), then a block merge. For batch < 8: no idle warps.
//   fused_topk_q8  8 queries per block, one per warp. The block stages each
//                  database tile once in shared memory and all 8 warps (queries)
//                  reuse it: 8x less database traffic per query than reading
//                  it per query. blockIdx.x (query block) varies fastest, so
//                  blocks running at the same time scan the same segment at
//                  about the same point and also share it through the 4 MB L2.
//
// Distances are ||x||^2 - 2 q.x ; ||q||^2 is added to the K winners in Python.
#include "common.cuh"

#define FQ1_WARPS 8

template <int K>
__global__ void fused_topk_q1(const float* __restrict__ Q, const float* __restrict__ X,
                              const float* __restrict__ xnorm, int nq, int nx, int dim,
                              int seg_len, int nseg, float* __restrict__ pd, int* __restrict__ pi) {
    extern __shared__ float s_q[];                     // [dim]: this block's query
    __shared__ float s_tile[FQ1_WARPS * WR_STILE];     // one private tile per warp (33.8 KB)
    __shared__ float s_md[FQ1_WARPS * K];
    __shared__ int s_mi[FQ1_WARPS * K];

    const int qi = blockIdx.x, seg = blockIdx.y;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) s_q[c] = Q[(long long)qi * dim + c];
    __syncthreads();

    const long long b = (long long)seg * seg_len;
    const long long e = min((long long)nx, b + seg_len);
    const int warp = wr_warp_id();
    LaneQueue<K> q;
    q.init();
    warp_scan_rows<K>(s_q, X, xnorm, nullptr, b, e, dim, warp, FQ1_WARPS,
                      s_tile + warp * WR_STILE, q);

    const long long o = ((long long)qi * nseg + seg) * K;
    block_merge_write<K, FQ1_WARPS>(q, s_md, s_mi, pd + o, pi + o);
}

#define FQ8_WARPS 8   // = queries per block
#define FQ8_TILE 32   // database vectors per shared tile: one per lane
#define FQ8_DC 64     // dimensions per staged chunk

template <int K>
__global__ void fused_topk_q8(const float* __restrict__ Q, const float* __restrict__ X,
                              const float* __restrict__ xnorm, int nq, int nx, int dim,
                              int seg_len, int nseg, float* __restrict__ pd, int* __restrict__ pi) {
    extern __shared__ float s_q[];                  // [FQ8_WARPS][dim]: this block's queries
    __shared__ float s_x[FQ8_TILE * (FQ8_DC + 1)];  // 32 vectors x 64 dims, stride 65 (8.3 KB)

    const int warp = wr_warp_id(), lane = wr_lane_id();
    const int qi = blockIdx.x * FQ8_WARPS + warp;
    const bool qvalid = qi < nq;  // the last query block may be partly empty
    for (int idx = threadIdx.x; idx < FQ8_WARPS * dim; idx += blockDim.x) {
        const int w = idx / dim, c = idx - w * dim, qq = blockIdx.x * FQ8_WARPS + w;
        s_q[idx] = qq < nq ? Q[(long long)qq * dim + c] : 0.f;
    }

    const int seg = blockIdx.y;
    const long long b = (long long)seg * seg_len;
    const long long e = min((long long)nx, b + seg_len);
    const float* myq = s_q + warp * dim;
    LaneQueue<K> q;
    q.init();

    for (long long t0 = b; t0 < e; t0 += FQ8_TILE) {
        const int nv = (int)min((long long)FQ8_TILE, e - t0);
        float acc = 0.f;
        for (int d0 = 0; d0 < dim; d0 += FQ8_DC) {
            const int dc = min(FQ8_DC, dim - d0);
            __syncthreads();  // everyone done with the previous chunk (first time: s_q is ready)
            // 256 threads copy nv x dc floats; consecutive threads take consecutive
            // columns of a row, so each row is one coalesced 256-byte read.
            for (int idx = threadIdx.x; idx < FQ8_TILE * FQ8_DC; idx += blockDim.x) {
                const int r = idx / FQ8_DC, c = idx % FQ8_DC;
                if (r < nv && c < dc) s_x[r * (FQ8_DC + 1) + c] = X[(t0 + r) * dim + d0 + c];
            }
            __syncthreads();
            if (lane < nv) {
                const float* xr = s_x + lane * (FQ8_DC + 1);  // stride 65: conflict-free column reads
                const float* qr = myq + d0;                    // same address for all lanes: broadcast
                if (dc == FQ8_DC) {
#pragma unroll
                    for (int kk = 0; kk < FQ8_DC; ++kk) acc = fmaf(qr[kk], xr[kk], acc);
                } else {
                    for (int kk = 0; kk < dc; ++kk) acc = fmaf(qr[kk], xr[kk], acc);
                }
            }
        }
        if (qvalid && lane < nv) q.insert(xnorm[t0 + lane] - 2.f * acc, (int)(t0 + lane));
    }

    if (qvalid) {  // warp-uniform
        const long long o = ((long long)qi * nseg + seg) * K;
        warp_merge_write<K>(q, pd + o, pi + o);
    }
}
