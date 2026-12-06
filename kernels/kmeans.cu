// kmeans.cu (Phase 3): the update step of GPU k-means (Lloyd's algorithm).
//
// The assignment step (nearest centroid for every vector) is not here: it is
// the Phase 2 fused kernel with K = 1, run with the centroids as the database.
//
// Update: every vector adds itself to its centroid's running sum with
// atomicAdd, then each centroid is divided by its count. Many threads update
// the same centroid at once; atomics make those read-modify-writes safe. The
// order of floating-point additions is therefore not fixed, so centroids can
// differ in the last bits between runs even with a fixed seed.
#include "common.cuh"

// sums[assign[i]] += X[i] and counts[assign[i]] += 1, for all i < n.
// One warp per vector: the 32 lanes add consecutive dimensions, so a warp's
// atomics go to consecutive addresses of one centroid row (coalesced).
extern "C" __global__ void kmeans_accumulate(const float* __restrict__ X, const int* __restrict__ assign,
                                             int n, int dim, float* __restrict__ sums,
                                             int* __restrict__ counts) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (v >= n) return;  // warp-uniform
    const int a = assign[v];
    const float* x = X + (long long)v * dim;
    float* s = sums + (long long)a * dim;
    for (int c = wr_lane_id(); c < dim; c += WR_WARP) atomicAdd(&s[c], x[c]);
    if (wr_lane_id() == 0) atomicAdd(&counts[a], 1);
}

// C[c] = sums[c] / counts[c] for non-empty clusters. Empty clusters keep their
// old centroid here; engine/kmeans.py then re-seeds them by splitting the
// largest cluster.
extern "C" __global__ void kmeans_divide(float* __restrict__ C, const float* __restrict__ sums,
                                         const int* __restrict__ counts, int nlist, int dim) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)nlist * dim) return;
    const int cnt = counts[e / dim];
    if (cnt > 0) C[e] = sums[e] / (float)cnt;
}
