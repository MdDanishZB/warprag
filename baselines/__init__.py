"""Baseline searchers that WarpRAG is compared against.

Every searcher (baselines here, and the WarpRAG engines added in later phases)
has the same interface:

    name: str                 label used in CSVs and plots
    device: "cpu" | "cuda"
    includes_transfer: bool   True if search() copies queries/results host<->GPU
    build(xb: np.ndarray)     index the database (float32, row-major)
    search(xq, k) -> (D, I)   squared-L2 distances and ids, each (nq, k), ascending

GPU searchers take and return device arrays (CuPy or PyTorch); use
`baselines.common.to_numpy` to bring results back to the host.
"""
