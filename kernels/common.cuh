// common.cuh: device helpers shared by every WarpRAG kernel.
//
// engine/cuda_loader.py pastes this file's text into each .cu file in place of
// the quoted include line. Inlining it (instead of passing -I to NVRTC) lets
// CuPy's kernel cache, which is keyed on the source text, notice header edits.
//
// Phase 0 holds only the basics. Later phases add the warp-select top-k queue
// and the merge helpers here.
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
