// Contribution C: the learned search policy fused into one kernel (one block per query).
//
// Replaces ~40 small CuPy kernels (features, sub-centroid GEMM over ALL lists, concat, tree kernel,
// two cumsums, argmax) with one launch:
//   1. stage the query and its P sorted centroid distances in shared memory
//   2. sub-centroid distances, only for this query's candidate lists (warp per list, lanes over dims)
//   3. the 16 query features (thread 0) and, per candidate list (one thread each), its 10 own features,
//      all in shared memory
//   4. every candidate thread walks the boosted trees -> predicted neighbours in its list
//   5. thread 0 scans  sum(gain) - lam * sum(vectors)  over the prefix and keeps the first argmax
//      -> m[q] = lists this query scans in total
// Feature formulas mirror bench/adaptive_common.py (features, pair_features, list_features) exactly;
// tests/test_adaptive.py checks the parity against that CuPy path.

#define NFEAT 26
#define FSTRIDE 27   // padded row: fewer shared-memory bank conflicts
#define MAXC 64      // P <= 64 (largest compiled top-K)

extern "C" __global__ void gain_policy(
    const float* __restrict__ Q, int dim,
    const float* __restrict__ dc, const int* __restrict__ probes, int P, int p1,
    const float* __restrict__ d1_in, const float* __restrict__ dk_in, const float* __restrict__ qnorm,
    const int* __restrict__ sizes, const float* __restrict__ radius,
    const float* __restrict__ subs, const float* __restrict__ snorm, int n_sub,
    const int* __restrict__ roots, int ntrees, const int* __restrict__ feature,
    const float* __restrict__ threshold, const int* __restrict__ left, const int* __restrict__ right,
    const float* __restrict__ value, float init, float lam,
    int* __restrict__ m_out, int debug, float* __restrict__ feat_out, float* __restrict__ gain_out) {
    extern __shared__ float s_q[];                 // dim
    __shared__ float s_dc[MAXC], s_sub[MAXC], s_gain[MAXC], s_size[MAXC], s_qf[16];
    __shared__ float s_feat[MAXC * FSTRIDE];
    __shared__ int s_cnt;

    const int q = blockIdx.x, t = threadIdx.x, nc = P - p1;
    const int lane = t & 31, warp = t >> 5, nwarps = blockDim.x >> 5;
    const float eps = 1e-6f;
    const int* pq = probes + (size_t)q * P;

    for (int i = t; i < dim; i += blockDim.x) s_q[i] = Q[(size_t)q * dim + i];
    if (t < P) s_dc[t] = dc[(size_t)q * P + t];
    if (t == 0) s_cnt = 0;
    __syncthreads();

    float dk = dk_in[q];
    if (!(fabsf(dk) <= 3.402823466e+38f)) dk = s_dc[P - 1] * 4.f;   // inf: fewer than k results in round 1
    float d1 = d1_in[q];
    if (!(fabsf(d1) <= 3.402823466e+38f)) d1 = dk;
    const float qn = qnorm[q];
    if (t < P && s_dc[t] < dk) atomicAdd(&s_cnt, 1);

    // nearest sub-centroid of every candidate list: one warp per list, lanes stride over dims
    for (int c = warp; c < nc; c += nwarps) {
        const int list = pq[p1 + c];
        float best = __int_as_float(0x7f800000);  // +inf (INFINITY is not defined under NVRTC)
        for (int s = 0; s < n_sub; ++s) {
            const float* sv = subs + ((size_t)list * n_sub + s) * dim;
            float dot = 0.f;
            for (int i = lane; i < dim; i += 32) dot += s_q[i] * __ldg(sv + i);
            for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            best = fminf(best, qn - 2.f * dot + __ldg(snorm + (size_t)list * n_sub + s));
        }
        if (lane == 0) s_sub[c] = best;
    }
    __syncthreads();

    const float d0 = fmaxf(s_dc[0], eps), dkk = fmaxf(dk, eps);
    if (t == 0) {
        for (int j = 1; j <= 8; ++j) s_qf[j - 1] = s_dc[j] / d0;
        s_qf[8] = logf(d0);
        s_qf[9] = logf(fmaxf(d1, eps));
        s_qf[10] = logf(dkk);
        s_qf[11] = dk / fmaxf(s_dc[min(p1, P - 1)], eps);
        s_qf[12] = (dk - d1) / dkk;
        s_qf[13] = (float)s_cnt;
        int nv = 0;
        for (int j = 0; j < p1; ++j) nv += sizes[pq[j]];
        s_qf[14] = log1pf((float)nv);
        s_qf[15] = logf(fmaxf(qn, eps));
    }
    __syncthreads();

    if (t < nc) {
        float* f = s_feat + t * FSTRIDE;
        for (int i = 0; i < 16; ++i) f[i] = s_qf[i];
        const int j = p1 + t, list = pq[j];
        const float dcj = s_dc[j], size = (float)sizes[list], r = radius[list];
        f[16] = (float)j;
        f[17] = log2f((float)j + 1.f);
        f[18] = dcj / d0;
        f[19] = dcj / dkk;
        f[20] = (dcj - d0) / dkk;
        f[21] = log1pf(size);
        f[22] = (sqrtf(fmaxf(dcj, 0.f)) - r) / sqrtf(dkk);
        f[23] = s_sub[t] / dkk;
        f[24] = s_sub[t] / d0;
        f[25] = logf(fmaxf(r, eps));

        float acc = init;
        for (int tr = 0; tr < ntrees; ++tr) {
            int node = __ldg(roots + tr);
            int fi = __ldg(feature + node);
            while (fi >= 0) {
                node = (f[fi] <= __ldg(threshold + node)) ? __ldg(left + node) : __ldg(right + node);
                fi = __ldg(feature + node);
            }
            acc += __ldg(value + node);
        }
        const float g = fminf(fmaxf(acc, 0.f), 10.f);
        s_gain[t] = g;
        s_size[t] = size;
        if (debug) {
            for (int i = 0; i < NFEAT; ++i) feat_out[((size_t)q * nc + t) * NFEAT + i] = f[i];
            gain_out[(size_t)q * nc + t] = g;
        }
    }
    __syncthreads();

    if (t == 0) {  // prefix maximising  sum(gain) - lam * sum(vectors);  column 0 = no extra list
        float G = 0.f, C = 0.f, best = 0.f;
        int arg = 0;
        for (int c = 0; c < nc; ++c) {
            G += s_gain[c];
            C += s_size[c];
            const float sc = G - lam * C;
            if (sc > best) {
                best = sc;
                arg = c + 1;
            }
        }
        m_out[q] = p1 + arg;
    }
}
