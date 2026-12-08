// Gradient-boosted regression trees, one thread per row (Contribution C: the learned search policy).
//
// All trees share one flat node table. Inner nodes: x[feature] <= threshold goes to `left`, else
// `right`. Leaves have feature = -1 and carry `value` (learning rate already applied).
// out[i] = init + sum over trees of the reached leaf's value.

extern "C" __global__ void tree_predict(const float* __restrict__ X, int n, int nfeat,
                                        const int* __restrict__ roots, int ntrees,
                                        const int* __restrict__ feature, const float* __restrict__ threshold,
                                        const int* __restrict__ left, const int* __restrict__ right,
                                        const float* __restrict__ value, float init,
                                        float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* x = X + (size_t)i * nfeat;
    float acc = init;
    for (int t = 0; t < ntrees; ++t) {
        int node = roots[t];
        int f = feature[node];
        while (f >= 0) {
            node = (x[f] <= threshold[node]) ? left[node] : right[node];
            f = feature[node];
        }
        acc += value[node];
    }
    out[i] = acc;
}
