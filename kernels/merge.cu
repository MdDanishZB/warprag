// merge.cu: reduce each query's partial top-K lists to its final top-K.
//
// Query q owns partial lists offsets[q] .. offsets[q+1]-1, each `kin` entries
// long, stored back to back in pd/pi. One warp per query: lanes stride the
// candidates into their register queues, then warp_merge_write picks the K
// best. Padding entries (distance WR_FLT_MAX, id -1) are ignored by insert().
//
// Phase 1 uses it after splitting the database into chunks and rows into
// splits; Phases 2-4 reuse it for fused segments and IVF lists, where the
// number of partial lists per query varies (hence the offsets array).
#include "common.cuh"

template <int K>
__global__ void merge_partials(const float* __restrict__ pd, const int* __restrict__ pi,
                               const int* __restrict__ offsets, int nq, int kin,
                               float* __restrict__ out_d, int* __restrict__ out_i) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (row >= nq) return;  // warp-uniform
    const long long b = (long long)offsets[row] * kin;
    const long long e = (long long)offsets[row + 1] * kin;

    LaneQueue<K> q;
    q.init();
    for (long long j = b + wr_lane_id(); j < e; j += WR_WARP) q.insert(pd[j], pi[j]);
    warp_merge_write<K>(q, out_d + (long long)row * K, out_i + (long long)row * K);
}
