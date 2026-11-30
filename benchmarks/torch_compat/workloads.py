"""Compatibility facade re-exporting all Torch-compat workloads.

Workloads are organized into modular definitions under workload_defs/:
- workload_defs/base.py: Workload base class and deterministic init helpers
- workload_defs/models.py: LLM, Diffusion, Vision, NLP, MoE, and LoRA models
- workload_defs/operators.py: 25 high-frequency operator micro-benchmarks
- workload_defs/runtime.py: Runtime dispatch, CUDA-Graph, allocator, and transfer
- graphics_workloads.py: 14 3DGS, 3DGS-variant, and CV/CG neural graphics workloads
"""

try:
    from .workload_defs import *  # noqa: F401,F403
except ImportError:
    from workload_defs import *  # noqa: F401,F403
