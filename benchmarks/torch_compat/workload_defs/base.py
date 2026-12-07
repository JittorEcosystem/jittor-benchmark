"""Real-model workloads, written once in plain PyTorch.

Every workload here is ordinary ``torch`` / Transformers / Diffusers code. The
same source runs in two interpreters -- one whose ``torch`` is an independent
binary PyTorch, one whose ``torch`` is Jittor's compatibility layer -- so the
ratio between them is the cost a user pays for ``import torch`` resolving to
Jittor. Nothing in this file may branch on the runtime: a workload that needs a
Jittor-specific spelling is a compatibility bug to fix, not to paper over here.

Weights are randomly initialised from the published model configurations. That
keeps the suite offline and reproducible, and it does not change the work: the
FLOPs, shapes and kernels of a step do not depend on the weight values.
Generation is forced to its full length (no EOS) for the same reason.

Each workload defines:

``setup()``
    Build the model and optimizer on ``self.device``, and a small pool of
    input batches (``self.pool``).
``run(*batch)``
    One iteration on one batch. Returns the tensors it produced; the runner
    forces and synchronises them before stopping the clock. ``step()`` feeds
    ``run`` the next batch of the pool, round robin: a training loop sees a
    new batch every step, and a captured step has to follow it.
``items``
    Work per step in ``unit`` (tokens, images, samples), for throughput.

Everything random is drawn from NumPy with a fixed seed -- weights
(``deterministic_init``) and inputs alike -- so both runtimes start from the
same numbers and their step-by-step losses can be compared, not just their
times. The frameworks' own generators differ, so anything drawn from them
(dropout masks) makes a workload ``stochastic``: its values are not compared.

``--compile MODE`` wraps what ``compile_what`` names in ``torch.compile``: the
whole ``run`` by default -- a training step's forward, backward and optimizer
update -- or just the model, where a user compiles the model and loops around
it (a sampler), or Transformers' own ``generate`` compilation. ``None`` means
the workload has no shape-stable compiled form (a growing KV cache), and its
compiled rows are skipped. Each compiled step starts with
``torch.compiler.cudagraph_mark_step_begin()``, as PyTorch documents for
CUDA-graph modes: without it a training step's outputs are overwritten by the
next replay.
"""

import math
import zlib

import numpy as np


def deterministic_init(torch, model, seed):
    """Overwrite every parameter from NumPy, the same way in both runtimes.

    The frameworks' initialisers draw from different generators, so the same
    model started from different weights and only the step times could be
    compared. Scales follow the usual defaults: normal with std
    ``1/sqrt(fan_in)`` for matrices and kernels, ones for a 1-D ``weight``
    (norm layers), zeros for a 1-D ``bias``.
    """
    config = getattr(model, "config", None)
    t5_q_scale = None
    if getattr(config, "model_type", None) == "t5" and getattr(config, "d_kv", None):
        # T5Attention omits the 1/sqrt(d_kv) attention-score divisor and folds it
        # into q.weight (Mesh-TensorFlow init). Preserve that scale so attention
        # logits stay in T5's designed operating range.
        t5_q_scale = np.float32(1.0 / math.sqrt(int(config.d_kv)))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            shape = tuple(parameter.shape)
            if len(shape) == 1:
                value = np.ones(shape, np.float32) if name.endswith("weight") \
                    else np.zeros(shape, np.float32)
            else:
                fan_in = int(np.prod(shape[1:]))
                # Seeded by name, not position: the two runtimes may list the
                # same parameters in a different order.
                rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
                value = (rng.standard_normal(shape, dtype=np.float32)
                         / np.float32(math.sqrt(fan_in)))
                if t5_q_scale is not None and name.endswith(".q.weight"):
                    value = value * t5_q_scale
            parameter.copy_(torch.tensor(value, device=parameter.device)
                            .to(parameter.dtype))


class Workload:
    name = ""
    family = ""
    mode = ""          # "infer" or "train"
    unit = ""
    default_dtype = "float32"
    requires = ()      # top-level distributions the workload imports
    description = ""
    #: (warmup, repeats) for size "full"; the first warmup step pays Jittor's
    #: JIT compilation and is reported separately.
    iterations = (3, 10)
    #: Distinct batches cycled through, one per step.
    pool_size = 4
    #: What ``--compile`` wraps: "run", "model", "generate", or None.
    compile_what = "run"
    #: Draws from the framework's own generator (dropout), so its values
    #: differ between runtimes and between runs.
    stochastic = False

    def __init__(self, torch, device, dtype, size, batch=None, seed=0):
        self.torch = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.dtype_name = dtype
        self.size = size
        self.batch_override = batch
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.items = 0
        self.pool = [()]
        self._cursor = 0
        self.compiled = None

    @property
    def tiny(self):
        return self.size == "tiny"

    def _batch(self, tiny, full):
        """The batch size: ``--batch`` if given, else the size's default."""
        if self.batch_override is not None:
            return int(self.batch_override)
        return tiny if self.tiny else full

    # -- inputs, from NumPy ---------------------------------------------
    def normal(self, shape, dtype=None):
        value = self.rng.standard_normal(shape, dtype=np.float32)
        return self.torch.tensor(value, device=self.device).to(dtype or self.dtype)

    def integers(self, high, shape):
        value = self.rng.integers(0, high, shape).astype(np.int64)
        return self.torch.tensor(value, device=self.device)

    def init(self, model):
        deterministic_init(self.torch, model, self.seed)
        return model

    # -- the step ----------------------------------------------------------
    def setup(self):
        raise NotImplementedError

    def run(self, *batch):
        raise NotImplementedError

    def step(self):
        batch = self.pool[self._cursor % len(self.pool)]
        self._cursor += 1
        if self.compiled is not None:
            mark = getattr(self.torch.compiler, "cudagraph_mark_step_begin", None)
            if mark is not None:
                mark()
        return self.run(*batch)

    def compile(self, mode):
        """Wrap ``compile_what`` in ``torch.compile(mode=mode)``."""
        torch = self.torch
        if self.compile_what == "run":
            self.run = self.compiled = torch.compile(self.run, mode=mode)
        elif self.compile_what == "model":
            self.model = self.compiled = torch.compile(self.model, mode=mode)
        else:
            raise ValueError(self.compile_what)

    def compiled_target(self):
        """The object whose replay statistics describe the compiled step."""
        return self.compiled

    def config(self):
        """Shape parameters worth recording next to the timing."""
        return {}

    def parameter_count(self):
        model = getattr(self, "model", None)
        if model is None:
            return None
        return int(sum(p.numel() for p in model.parameters()))



def _decoder_block(torch, hidden, heads, inter):
    nn = torch.nn
    F = nn.functional

    class _DecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.head_dim = hidden // heads
            self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
            self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
            self.gate = nn.Linear(hidden, inter, bias=False)
            self.up = nn.Linear(hidden, inter, bias=False)
            self.down = nn.Linear(inter, hidden, bias=False)

        def forward(self, x):
            b, s, d = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).reshape(b, s, 3, self.heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(b, s, d)
            x = x + self.o_proj(attn)
            h2 = self.norm2(x)
            return x + self.down(F.silu(self.gate(h2)) * self.up(h2))

    return _DecoderLayer()



def is_finite_number(value):
    return isinstance(value, float) and math.isfinite(value)
