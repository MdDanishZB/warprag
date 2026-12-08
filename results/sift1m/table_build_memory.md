| Index (SIFT1M) | Build time (s) | GPU memory (MB) |
|---|---|---|
| faiss-flat-gpu | 0.27 | 2,038 |
| faiss-ivf-gpu | 1.57 | 812 |
| torch-flat-gpu | 0.14 | 1,016 |
| warprag-fused | 0.44 | 494 |
| warprag-ivf-naive | 2.86 | 1,084 |
| warprag-twostep | 0.41 | 494 |
| warprag-twostep-cublas | 0.40 | 494 |

| Synthetic size | Method | Build time (s) | Index memory (GB) |
|---|---|---|---|
| 1,000,000 | warprag-fused | 0.0 | 1.04 |
| 1,000,000 | warprag-ivf | 8.5 | 1.04 |
| 1,000,000 | warprag-twostep | 0.0 | 1.04 |
| 5,000,000 | warprag-fused | 0.1 | 3.10 |
| 5,000,000 | warprag-ivf | 15.4 | 3.12 |
| 5,000,000 | warprag-twostep | 0.1 | 3.10 |
| 10,000,000 | warprag-fused | 0.2 | 5.68 |
| 10,000,000 | warprag-ivf | 23.9 | 5.72 |
| 10,000,000 | warprag-twostep | 0.2 | 5.68 |
