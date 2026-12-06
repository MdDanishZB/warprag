# Literature Review: GPU Vector Search for Retrieval-Augmented Generation

Nov 25, 2026 · @Danish

This review covers 13 papers (2011–2026), several of them IEEE, on approximate nearest-neighbour (ANN) search on GPUs and its role in retrieval-augmented generation (RAG). The field has settled on two index families, cluster-based IVF and graph-based, with fast GPU top-k selection as a shared building block. The open problems are datacenter-GPU bias, top-k treated separately from distance computation, adaptive search that doesn't yet suit GPU batches, and little evidence on how recall affects RAG answers. Your project can contribute on each.

IEEE venues are marked **(IEEE)**. ACM, VLDB and arXiv papers are kept where they are the key recent work.

## Literature review

**Foundations.** Product quantization (Jégou et al., IEEE TPAMI 2011) compresses vectors into short codes. Combined with an inverted file (IVF), it underpins most cluster-based indexes. HNSW (Malkov and Yashunin, IEEE TPAMI 2020) established graph-based search as the accuracy–speed leader on CPUs.

**GPU cluster-based search.** FAISS on GPU (Johnson et al., IEEE Trans. Big Data) identified k-selection and poor memory-hierarchy use as the main GPU bottlenecks. Its register-based WarpSelect lets brute-force, IVF and PQ search run at up to 55% of theoretical peak. The newest work, IVF-RaBitQ (PVLDB 2026), replaces PQ with codebook-free low-bit quantization and fused kernels. It reports about 3× the throughput of the leading graph index at 0.95 recall.

**GPU graph-based search.** SONG (IEEE ICDE 2020) was the first GPU graph search, avoiding dynamic memory allocation on the GPU. GGNN (IEEE Trans. Big Data) moved index construction onto the GPU. CAGRA (IEEE ICDE 2024, NVIDIA) designed a fixed-degree graph for warp-cooperative search and became the reference GPU graph index. BANG and PilotANN address datasets larger than GPU memory by splitting work between CPU and GPU and compressing vectors.

**Top-k selection.** Several groups now study it as a kernel in its own right. AIR top-K and GridSelect (SC23) fuse radix passes to cut memory traffic, and RadiK scales radix selection to large *k*.

**Adaptive search.** Li et al. (SIGMOD 2020) learned when to stop probing for each query, reaching the same recall with less work. These methods were designed for CPU search, one query at a time.

**RAG systems.** RAGO (ISCA 2025) models end-to-end RAG serving and shows how retrieval and generation compete for time and hardware. It treats retrieval quality as fixed, not as a variable that affects answers.

## Paper comparison table

Newest first. Figures are as the authors report them.

| Paper | Author(s) | Year | Journal / conference | Summary | Novelty | Key techniques | Research gap | Link |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPU-Native Approximate Nearest Neighbor Search with IVF-RaBitQ: Fast Index Build and Search | J. Shi, J. Gao, J. Xia, T. B. Fehér, C. Long | 2026 | PVLDB 19(11) | IVF + RaBitQ on GPU; about 3.0× the throughput of CAGRA at 0.95 recall, 2.7× over IVF-PQ; part of NVIDIA cuVS | Codebook-free low-bit quantization with no reranking of raw vectors | GPU RaBitQ encoding, fused distance kernels, parallel grid search | Datacenter GPUs; uneven cluster sizes not the focus | [arXiv](https://arxiv.org/abs/2602.23999) |
| RAGO: Systematic Performance Optimization for Retrieval-Augmented Generation Serving | W. Jiang, S. Subramanian, C. Graves, G. Alonso, A. Yazdanbakhsh, V. Dadu | 2025 | ISCA 2025 (ACM/IEEE) | Framework that models and optimizes end-to-end RAG serving | Treats retrieval and LLM inference as one system to schedule | Performance modelling, resource allocation, batching policies | Retrieval quality treated as fixed; effect of recall on answers not studied | [DOI](https://doi.org/10.1145/3695053.3731093) |
| PilotANN: Memory-Bounded GPU Acceleration for Vector Search | Y. Gui, P. Yin, X. Yan, C. Zhang, W. Zhang, J. Cheng | 2025 | arXiv preprint | Hybrid CPU–GPU graph search; 3.9–5.4× throughput on 100M-scale data, up to 12× larger than GPU memory | Targets a single commodity GPU | GPU "piloting" on SVD-reduced vectors, residual refinement, CPU final traversal | Graph-only; CPU–GPU transfer still limits latency | [arXiv](https://arxiv.org/abs/2503.21206) |
| RadiK: Scalable and Optimized GPU-Parallel Radix Top-K Selection | Y. Li, B. Zhou, J. Zhang, X. Wei, Y. Li, Y. Chen | 2025 | arXiv preprint | Radix top-k supporting much larger *k*; up to 2.5× (single) and 4.8× (batched) over prior art | Removes the reliance on limited on-chip memory | Radix selection, adaptive scaling for adversarial inputs | Standalone kernel; not fused with distance computation | [arXiv](https://arxiv.org/abs/2501.14336) |
| BANG: Billion-Scale Approximate Nearest Neighbour Search using a Single GPU | Karthik V., S. Khan, S. Singh, H. V. Simhadri, J. Vedurada | 2024 | arXiv preprint (rev. 2025) | Graph search over billion-scale data on one A100 using compressed vectors | Pipelined CPU–GPU phases that overlap transfer and compute | PQ-compressed distances, worklists, prefetching, pipelining | Needs a large GPU and host RAM; graph-specific | [arXiv](https://arxiv.org/abs/2401.11324) |
| CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs | H. Ootomo, A. Naruse, C. Nolet, R. Wang, T. Feher, Y. Wang | 2024 | **ICDE 2024** (IEEE) | GPU graph index; 33–77× faster than HNSW and 3.8–8.8× faster than GPU state of the art for large batches at 90–95% recall | Graph designed for GPU search, not theoretical graph quality | Fixed-degree graph, rank-based pruning, warp-cooperative search | Static index, hard to update; heavy build | [arXiv](https://arxiv.org/abs/2308.15136) |
| Parallel Top-K Algorithms on GPU: A Comprehensive Study and New Methods | J. Zhang, A. Naruse, X. Li, Y. Wang | 2023 | SC23 (ACM/IEEE) | Study of GPU top-k plus two new methods, AIR top-K and GridSelect | Iteration-fused radix top-k; on-the-fly selection queue | Adaptive radix passes, shared queue, two-step insertion | Benchmarked alone, not inside an ANN pipeline | [SC23 page](https://sc23.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap294.html) |
| GGNN: Graph-Based GPU Nearest Neighbor Search | F. Groh, L. Ruppert, P. Wieschollek, H. P. A. Lensch | 2022 | **IEEE Trans. Big Data** 9(1) (IEEE) | GPU-friendly graph index with fast GPU construction | Hierarchical construction via information propagation on graphs | k-NN graph merging, GPU construction and search | Memory-bound on very large data; graph-specific | [DOI](https://doi.org/10.1109/TBDATA.2022.3161156) |
| SONG: Approximate Nearest Neighbor Search on GPU | W. Zhao, S. Tan, P. Li | 2020 | **ICDE 2020** (IEEE) | First graph-based ANN search on GPU, compared with HNSW and FAISS | ANN-specific GPU optimizations | No dynamic GPU memory allocation; trades compute for memory | Search only; index built on CPU | [DOI](https://doi.org/10.1109/ICDE48307.2020.00094) |
| Improving Approximate Nearest Neighbor Search through Learned Adaptive Early Termination | C. Li, M. Zhang, D. G. Andersen, Y. He | 2020 | SIGMOD 2020 (ACM) | Predicts per query when to stop searching; same accuracy with less work | Adaptive, learned per-query probe count | Gradient-boosted decision trees on runtime features | Designed for CPU; variable work per query causes GPU divergence | [DOI](https://doi.org/10.1145/3318464.3380600) |
| Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs | Y. A. Malkov, D. A. Yashunin | 2020 | **IEEE TPAMI** 42(4) (IEEE) | The HNSW graph index, the reference for CPU ANN search | Multi-layer graph with log-scale search complexity | Layered proximity graphs, neighbour-selection heuristic | Sequential traversal maps poorly to GPUs | [IEEE Xplore](https://ieeexplore.ieee.org/document/8594636) |
| Billion-Scale Similarity Search with GPUs | J. Johnson, M. Douze, H. Jégou | 2019 | **IEEE Trans. Big Data** 7(3) (IEEE) | FAISS on GPU: brute-force, IVF and PQ search at up to 55% of peak; 8.5× over prior GPU state of the art | WarpSelect k-selection in registers | Warp shuffles, IVF-PQ, GEMM-based distances | Distance and selection run as separate steps; tuned for datacenter GPUs | [IEEE Xplore](https://ieeexplore.ieee.org/document/8733051) |
| Product Quantization for Nearest Neighbor Search | H. Jégou, M. Douze, C. Schmid | 2011 | **IEEE TPAMI** 33(1) (IEEE) | Compresses vectors into short codes for fast approximate distances | Product quantization and asymmetric distance (IVFADC) | Subspace k-means, lookup tables, inverted file | CPU-era design; codebook training cost | [DOI](https://doi.org/10.1109/TPAMI.2010.57) |

## Gaps this project can address

Each gap below comes from the table, followed by a concrete way your project can contribute.

1. **Distance and top-k computed separately.** FAISS, AIR top-K and RadiK optimize selection as its own kernel, so the full distance matrix is still written to memory and read back. **Your angle:** a fused distance + top-k kernel that keeps a running top-k per query. Measure the memory traffic saved and the speedup across batch sizes on a roofline chart.
2. **Datacenter-GPU bias.** CAGRA, BANG and IVF-RaBitQ report results on A100-class hardware, and PilotANN is one of the few targeting commodity GPUs. **Your angle:** report results on a T4 and explain the memory-bound vs compute-bound crossover for that card.
3. **Uneven IVF clusters.** k-means produces clusters of very different sizes, so some GPU blocks finish long after others. None of the reviewed IVF papers makes this its focus. **Your angle:** split long lists into fixed-size chunks and measure the effect on throughput and tail (p99) latency.
4. **Adaptive probing on GPUs.** Learned early termination (Li et al.) was designed for CPU search, one query at a time. On a GPU, a different probe count per query causes uneven work within a batch. **Your angle:** group queries in a batch by predicted probe count. Then measure whether the work saved outweighs the extra imbalance.
5. **Recall vs RAG answer quality.** RAGO optimizes serving speed but treats retrieval quality as fixed. **Your angle:** measure how answer accuracy changes as recall@10 falls from 0.99 to 0.90. If answers barely change, a much faster low-recall setting is justified.
6. **Distributed merge.** Merging partial top-k results across shards is rarely studied as an MPI collective. **Your angle:** compare gather-then-merge with a tree reduction (custom `MPI_Op`) across Kaggle's two T4s.

**Suggested contribution statement:** *"A fused, load-balanced IVF search engine for commodity GPUs, with a measured link between retrieval recall and RAG answer quality."*

Check each link and figure against the full paper before citing it in your report.
