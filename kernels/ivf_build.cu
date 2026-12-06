// ivf_build.cu (Phase 3): build the inverted-file (IVF) index on the GPU.
//
//   1. ivf_count        how many vectors each list (cluster) gets   (atomicAdd)
//   2. exclusive_scan   list start offsets = exclusive prefix sum of the counts
//   3. ivf_scatter      copy every vector to the next free slot of its list,
//                       so each list is one contiguous block of memory
//
// Contiguous lists are what make the search fast: a block scanning a list
// reads one continuous range, fully coalesced. The order of vectors inside a
// list depends on which thread wins each atomicAdd, so it varies between runs;
// `ids` records each slot's original vector id, so results are unaffected.
#include "common.cuh"

extern "C" __global__ void ivf_count(const int* __restrict__ assign, int n, int* __restrict__ counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[assign[i]], 1);
}

// Exclusive prefix sum in a single block: out[0..n) and out[n] = total.
// Launch with exactly one block of 1024 threads (blockDim.x must be a power of 2).
//   step 1  thread t sums its own contiguous run of ceil(n/1024) inputs
//   step 2  Hillis-Steele inclusive scan of the 1024 run totals in shared
//           memory: log2(1024) = 10 rounds, each thread adds the value
//           `off` places to its left (two __syncthreads per round so nobody
//           reads a value that is being overwritten)
//   step 3  thread t walks its run again, writing running prefix sums
// One block is plenty for list offsets (nlist <= 65,536 here); a multi-block
// scan would add a pass over per-block totals.
extern "C" __global__ void exclusive_scan_1block(const int* __restrict__ in, int n, int* __restrict__ out) {
    __shared__ int s[1024];
    const int t = threadIdx.x, T = blockDim.x;
    const int per = (n + T - 1) / T;
    const int b = min(n, t * per), e = min(n, b + per);

    int sum = 0;
    for (int j = b; j < e; ++j) sum += in[j];
    s[t] = sum;
    __syncthreads();
    for (int off = 1; off < T; off <<= 1) {
        const int v = (t >= off) ? s[t - off] : 0;
        __syncthreads();
        s[t] += v;
        __syncthreads();
    }
    int run = s[t] - sum;  // exclusive prefix of this thread's run
    for (int j = b; j < e; ++j) {
        out[j] = run;
        run += in[j];
    }
    if (t == T - 1) out[n] = s[T - 1];
}

// One warp per vector: lane 0 claims a slot in the vector's list
// (offsets[a] + atomicAdd(cursor[a], 1)) and broadcasts it with a shuffle;
// the warp then copies the vector with coalesced reads and writes.
extern "C" __global__ void ivf_scatter(const float* __restrict__ X, const float* __restrict__ xnorm,
                                       const int* __restrict__ assign, const int* __restrict__ offsets,
                                       int* __restrict__ cursor, int n, int dim,
                                       float* __restrict__ Xl, float* __restrict__ norm_l,
                                       int* __restrict__ ids) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (v >= n) return;  // warp-uniform
    const int lane = wr_lane_id();
    int pos = 0;
    if (lane == 0) {
        const int a = assign[v];
        pos = offsets[a] + atomicAdd(&cursor[a], 1);
    }
    pos = __shfl_sync(WR_FULL_MASK, pos, 0);
    const float* src = X + (long long)v * dim;
    float* dst = Xl + (long long)pos * dim;
    for (int c = lane; c < dim; c += WR_WARP) dst[c] = src[c];
    if (lane == 0) {
        norm_l[pos] = xnorm[v];
        ids[pos] = v;
    }
}
