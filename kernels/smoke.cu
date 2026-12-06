// smoke.cu: Phase 0 checks that the toolchain works before any real kernel depends on it.
//   1. `template <int K>` kernels instantiated through CuPy `name_expressions`
//      (the top-k kernels later need K = 1, 10, 16, 32, 64).
//   2. The textual include of common.cuh.
//   3. Warp shuffles (wr_warp_sum).
#include "common.cuh"

template <int K>
__global__ void fill_k(int* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = K * 1000 + i;
}

// One warp per row: out[row] = sum of row (row-major, n_rows x n_cols).
extern "C" __global__ void warp_row_sum(const float* __restrict__ x, int n_rows, int n_cols,
                                        float* __restrict__ out) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (row >= n_rows) return;  // warp-uniform exit: every lane of a warp shares `row`
    const int lane = wr_lane_id();
    float s = 0.f;
    for (int c = lane; c < n_cols; c += WR_WARP) s += x[(long long)row * n_cols + c];
    s = wr_warp_sum(s);
    if (lane == 0) out[row] = s;
}
