// distance.cu (Phase 1): squared-L2 distance building blocks.
//
//   ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2
//
// The kernels compute only  ||x||^2 - 2 q.x ; the ||q||^2 term is the same
// for every database vector of a query, so it cannot change the ranking and
// is added to the K winners at the end, in Python.
#include "common.cuh"

// out[r] = ||X[r]||^2. One warp per row, lanes stride the columns
// (coalesced), then a shuffle reduction.
extern "C" __global__ void row_norms(const float* __restrict__ X, int n, int dim,
                                     float* __restrict__ out) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (row >= n) return;  // warp-uniform
    const float* x = X + (long long)row * dim;
    float s = 0.f;
    for (int c = wr_lane_id(); c < dim; c += WR_WARP) s = fmaf(x[c], x[c], s);
    s = wr_warp_sum(s);
    if (wr_lane_id() == 0) out[row] = s;
}

// D[q, x] = xnorm[x] - 2 * <Q[q], X[x]>   for q < nq, x < nx   (D is nq x nx, row-major)
//
// Classic shared-memory tiled matrix product, block = 16 x 16 threads:
//   * thread (ty, tx) owns output element (query q0+ty, database vector x0+tx)
//   * per step, the block stages a 16x16 tile of Q and of X in shared memory,
//     each loaded with consecutive threads reading consecutive addresses
//     (coalesced), then every thread does 16 FMAs from shared memory
//   * each loaded value is reused by 16 threads, which raises arithmetic
//     intensity over reading straight from global memory
//   * sx is padded to 17 columns: in the inner loop the 16 threads of a
//     half-warp read sx[tx][kk], i.e. a stride of 17 words, which falls in 16
//     different banks (a stride of 16 would hit the same bank 16 times)
// Out-of-range rows and dimensions are zero-filled, so any nq, nx and dim work.
#define DT 16
extern "C" __global__ void l2_dist_tiled(const float* __restrict__ Q, const float* __restrict__ X,
                                         const float* __restrict__ xnorm, int nq, int nx, int dim,
                                         float* __restrict__ D) {
    __shared__ float sq[DT][DT + 1];
    __shared__ float sx[DT][DT + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int q = blockIdx.y * DT + ty;       // query this thread computes
    const int x = blockIdx.x * DT + tx;       // database vector this thread computes
    const int xload = blockIdx.x * DT + ty;   // database row this thread loads into sx

    float acc = 0.f;
    for (int k0 = 0; k0 < dim; k0 += DT) {
        const int k = k0 + tx;
        sq[ty][tx] = (q < nq && k < dim) ? Q[(long long)q * dim + k] : 0.f;
        sx[ty][tx] = (xload < nx && k < dim) ? X[(long long)xload * dim + k] : 0.f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < DT; ++kk) acc = fmaf(sq[ty][kk], sx[tx][kk], acc);
        __syncthreads();
    }
    if (q < nq && x < nx) D[(long long)q * nx + x] = xnorm[x] - 2.f * acc;
}
