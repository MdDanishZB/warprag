// topk.cu (Phase 1): warp-select top-K over the rows of a distance matrix.
//
// Decomposition: one warp per (row, split). A row of D (one query against a
// database chunk) is cut into `nsplit` column ranges so that even a single
// query keeps the whole GPU busy: with batch size 1 there is only one row,
// and one warp alone could not pull the row from memory fast enough. Each
// warp writes the K best of its range as one "partial list"; merge.cu then
// reduces a query's partial lists to its final K.
//
// Partial list layout: pd/pi[(row * total_parts + part_base + split) * K + r],
// so consecutive database chunks (part_base) and splits sit side by side.
#include "common.cuh"

template <int K>
__global__ void topk_rows(const float* __restrict__ D, int nrows, int ncols, int nsplit,
                          int id_offset, int part_base, int total_parts,
                          float* __restrict__ pd, int* __restrict__ pi) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / WR_WARP;
    if (w >= nrows * nsplit) return;  // warp-uniform: all lanes share w
    const int row = w / nsplit;
    const int split = w - row * nsplit;
    const int per = (ncols + nsplit - 1) / nsplit;
    const int b = split * per;
    const int e = min(ncols, b + per);

    LaneQueue<K> q;
    q.init();
    const float* r = D + (long long)row * ncols;
    // Lanes read consecutive columns: each step of the warp is one coalesced 128-byte load.
    for (int j = b + wr_lane_id(); j < e; j += WR_WARP) q.insert(r[j], j + id_offset);

    const long long o = ((long long)row * total_parts + part_base + split) * K;
    warp_merge_write<K>(q, pd + o, pi + o);
}
