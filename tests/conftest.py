import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.common import has_cupy, has_torch_cuda  # noqa: E402

requires_cupy = pytest.mark.skipif(not has_cupy(), reason="needs CuPy and a CUDA GPU")
requires_torch_cuda = pytest.mark.skipif(not has_torch_cuda(), reason="needs PyTorch with CUDA")
