// common.cuh: device helpers shared by every WarpRAG kernel.
//
// engine/cuda_loader.py pastes this file's text into each .cu file in place of
// the quoted include line. Inlining it (instead of passing -I to NVRTC) lets
// CuPy's kernel cache, which is keyed on the source text, notice header edits.
//
// Phase 0: constants, warp sum, SM id / timer.
// Phase 1: warp-select top-k (LaneQueue + warp_merge_write).
// Phase 2: block-level merge (block_merge_write) and the warp-private tile
//          scanner (warp_scan_rows), reused by the Phase 3-4 IVF list scans.
// Phase 4: per-block timing record for the SM timeline (wr_record_block).
#pragma once

#define WR_WARP 32
#define WR_FULL_MASK 0xffffffffu
#define WR_FLT_MAX 3.402823466e+38f

__device__ __forceinline__ int wr_lane_id() { return threadIdx.x & (WR_WARP - 1); }
__device__ __forceinline__ int wr_warp_id() { return threadIdx.x >> 5; }

// Sum of `v` across the 32 lanes of a warp (butterfly with shuffles); every
// lane gets the total.
__device__ __forceinline__ float wr_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(WR_FULL_MASK, v, off);
    return v;
}

// SM id and nanosecond global timer, used by the Phase 4 SM-timeline instrumentation.
__device__ __forceinline__ unsigned int wr_smid() {
    unsigned int r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
__device__ __forceinline__ unsigned long long wr_globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ============================================================================
// Warp-select top-k (Phase 1), after the WarpSelect idea in the FAISS GPU paper
// (Johnson, Douze & Jegou).
//
// Every lane of a warp keeps its own sorted queue of the K smallest
// (distance, id) pairs it has seen. K is a compile-time template parameter
// and every loop over the queue is fully unrolled, so all indices are
// constants and the queue lives in registers (2K registers per lane), not in
// local memory. Check with kernel_resources(): local_size_bytes must be 0.
//
// When the warp has scanned its candidates, warp_merge_write() runs K rounds.
// Each round finds the smallest queue head across the 32 lanes with a
// butterfly of __shfl_xor_sync (5 steps, no shared memory); the lane owning
// it pops its head, and lane 0 writes the winner.
// ============================================================================
template <int K>
struct LaneQueue {
    float d[K];  // ascending: d[0] is the best, d[K-1] the current worst
    int i[K];

    __device__ __forceinline__ void init() {
#pragma unroll
        for (int j = 0; j < K; ++j) { d[j] = WR_FLT_MAX; i[j] = -1; }
    }

    // Insert keeping the queue sorted. Most candidates fail the first test
    // once the queue has warmed up, so the common path is one compare.
    __device__ __forceinline__ void insert(float dist, int idx) {
        if (!(dist < d[K - 1])) return;  // also rejects NaN
#pragma unroll
        for (int j = K - 1; j > 0; --j) {
            if (dist < d[j - 1]) { d[j] = d[j - 1]; i[j] = i[j - 1]; }  // shift worse entry down
            else if (dist < d[j]) { d[j] = dist; i[j] = idx; }        // found the slot
        }
        if (dist < d[0]) { d[0] = dist; i[0] = idx; }
    }

    __device__ __forceinline__ void pop() {
#pragma unroll
        for (int j = 0; j < K - 1; ++j) { d[j] = d[j + 1]; i[j] = i[j + 1]; }
        d[K - 1] = WR_FLT_MAX;
        i[K - 1] = -1;
    }
};

// Merge the 32 lane queues of a warp into the warp's K best, written to
// out_d[0..K) / out_i[0..K) by lane 0 in ascending order. All 32 lanes must
// call it. Ties are broken by lane id so every lane agrees on the winner.
template <int K>
__device__ __forceinline__ void warp_merge_write(LaneQueue<K>& q, float* out_d, int* out_i) {
    const int lane = wr_lane_id();
    for (int r = 0; r < K; ++r) {
        float bd = q.d[0];
        int bl = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float od = __shfl_xor_sync(WR_FULL_MASK, bd, off);
            const int ol = __shfl_xor_sync(WR_FULL_MASK, bl, off);
            if (od < bd || (od == bd && ol < bl)) { bd = od; bl = ol; }
        }
        const int bi = __shfl_sync(WR_FULL_MASK, q.i[0], bl);
        if (lane == 0) { out_d[r] = bd; out_i[r] = bi; }
        if (lane == bl) q.pop();
    }
}

// ============================================================================
// Block-level merge (Phase 2). Every warp of the block merges its lanes into
// K candidates in shared memory (s_d/s_i hold NWARPS*K entries); after one
// __syncthreads, warp 0 merges those NWARPS*K candidates into the block's K
// best and writes them to out_d/out_i. All threads of the block must call it.
// ============================================================================
template <int K, int NWARPS>
__device__ __forceinline__ void block_merge_write(LaneQueue<K>& q, float* s_d, int* s_i,
                                                  float* out_d, int* out_i) {
    const int warp = wr_warp_id(), lane = wr_lane_id();
    warp_merge_write<K>(q, s_d + warp * K, s_i + warp * K);
    __syncthreads();
    if (warp == 0) {
        LaneQueue<K> m;
        m.init();
        for (int j = lane; j < NWARPS * K; j += WR_WARP) m.insert(s_d[j], s_i[j]);
        warp_merge_write<K>(m, out_d, out_i);
    }
}

// ============================================================================
// Warp-private tile scanner (Phase 2, reused by the IVF scans in Phases 3-4).
//
// One query (in shared memory) against rows [begin, end) of X. Warp `warp` of
// `nwarps` takes the 32-row tiles starting at begin + warp*32, then every
// nwarps*32 rows, so the warps of a block sweep the range side by side.
//
// For each tile, dimension chunk by chunk (32 floats at a time), the warp
// copies 32 rows x 32 floats into its own shared tile: one row per step, so
// every load instruction is one coalesced 128-byte transaction. Lane j then
// owns row j and accumulates its dot product with the query (the query value
// at a given step is the same for all lanes: a shared-memory broadcast).
// The tile stride is 33 floats: stores (lanes along a row) and reads (lanes
// down a column, stride 33 = 1 mod 32) both hit 32 different banks.
// Only __syncwarp is needed, because no other warp touches this tile.
//
// Distances are ||x||^2 - 2 q.x ; ids come from `ids` (IVF lists keep the
// original id of each reordered vector) or are the row index if ids == nullptr.
// ============================================================================
#define WR_SDC 32                                  // dims per staged chunk
#define WR_STILE (WR_WARP * (WR_SDC + 1))          // floats per warp-private tile

template <int K>
__device__ __forceinline__ void warp_scan_rows(const float* __restrict__ sq,
                                               const float* __restrict__ X,
                                               const float* __restrict__ xnorm,
                                               const int* __restrict__ ids,
                                               long long begin, long long end, int dim,
                                               int warp, int nwarps, float* tile,
                                               LaneQueue<K>& q) {
    const int lane = wr_lane_id();
    for (long long t0 = begin + (long long)warp * WR_WARP; t0 < end;
         t0 += (long long)nwarps * WR_WARP) {
        const int nv = (int)min((long long)WR_WARP, end - t0);
        float acc = 0.f;
        for (int d0 = 0; d0 < dim; d0 += WR_SDC) {
            const int dc = min(WR_SDC, dim - d0);
            __syncwarp();  // previous chunk fully read before it is overwritten
            if (lane < dc) {
                const float* src = X + t0 * dim + d0 + lane;
#pragma unroll 8
                for (int r = 0; r < nv; ++r) tile[r * (WR_SDC + 1) + lane] = src[(long long)r * dim];
            }
            __syncwarp();
            if (lane < nv) {
                const float* xr = tile + lane * (WR_SDC + 1);
                const float* qr = sq + d0;
                if (dc == WR_SDC) {
#pragma unroll
                    for (int kk = 0; kk < WR_SDC; ++kk) acc = fmaf(qr[kk], xr[kk], acc);
                } else {
                    for (int kk = 0; kk < dc; ++kk) acc = fmaf(qr[kk], xr[kk], acc);
                }
            }
        }
        if (lane < nv) {
            const long long p = t0 + lane;
            q.insert(xnorm[p] - 2.f * acc, ids ? ids[p] : (int)p);
        }
    }
}

// ============================================================================
// SM-timeline instrumentation (Phase 4). Thread 0 of an instrumented block
// writes one record of 4 x u64: [SM id, start ns, end ns, vectors scanned].
// The start is read at block entry, the end after the block's final merge.
// %globaltimer is a GPU-wide nanosecond clock (its update granularity is
// coarser than 1 ns on some GPUs, so very short blocks look quantised).
// ============================================================================
__device__ __forceinline__ void wr_record_block(unsigned long long* tl, long long blk,
                                                unsigned long long t_start, long long nvec) {
    unsigned long long* r = tl + blk * 4;
    r[0] = wr_smid();
    r[1] = t_start;
    r[2] = wr_globaltimer();
    r[3] = (unsigned long long)nvec;
}
