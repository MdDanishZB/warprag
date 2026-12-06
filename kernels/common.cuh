// common.cuh: device helpers shared by every WarpRAG kernel.
//
// engine/cuda_loader.py pastes this file's text into each .cu file in place of
// the quoted include line. Inlining it (instead of passing -I to NVRTC) lets
// CuPy's kernel cache, which is keyed on the source text, notice header edits.
//
// Phase 0: constants, warp sum, SM id / timer.
// Phase 1: warp-select top-k (LaneQueue + warp_merge_write).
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
