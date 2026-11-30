"""Runtime overhead, CUDA-Graph replay, allocator churn, and H2D/D2H benchmarks."""

import numpy as np

from .base import Workload, _decoder_block


class RtDispatchMicroOps(Workload):
    name = "rt_dispatch_micro_ops"
    family = "runtime"
    mode = "infer"
    unit = "ops"
    default_dtype = "float32"
    description = "200 chained small tensor ops [64, 64] isolating per-op host dispatch"
    iterations = (5, 30)

    def setup(self):
        self.steps = 20 if self.tiny else 200
        self.dim = 16 if self.tiny else 64
        self.pool = [(self.normal((self.dim, self.dim)),
                      self.normal((self.dim, self.dim)))
                     for _ in range(self.pool_size)]
        self.items = self.steps

    def run(self, x, y):
        with self.torch.no_grad():
            acc = x
            for _ in range(self.steps // 2):
                acc = acc * 0.99 + y * 0.01
                acc = self.torch.nn.functional.relu(acc)
            return [acc]

    def config(self):
        return {"ops": self.steps, "shape": [self.dim, self.dim]}


class RtTransformerLayerTrain(Workload):
    name = "rt_transformer_layer_train"
    family = "runtime"
    mode = "train"
    unit = "tokens"
    default_dtype = "bfloat16"
    description = ("4-layer Decoder Transformer training (RMSNorm+SDPA+SwiGLU+AdamW), "
                   "shape-stable for eager vs --compile reduce-overhead / CUDA Graph")
    iterations = (5, 20)

    def setup(self):
        nn = self.torch.nn
        self.layers = 2 if self.tiny else 4
        self.batch = self._batch(2, 4)
        self.seq = 32 if self.tiny else 512
        self.hidden = 128 if self.tiny else 1024
        self.heads = 4 if self.tiny else 16
        self.inter = 256 if self.tiny else 2816
        self.model = self.init(nn.Sequential(
            *[_decoder_block(self.torch, self.hidden, self.heads, self.inter)
              for _ in range(self.layers)]
        )).to(device=self.device, dtype=self.dtype).train()
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.pool = [(self.normal((self.batch, self.seq, self.hidden)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.seq

    def run(self, x):
        out = self.model(x)
        loss = out.float().pow(2).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"layers": self.layers, "batch": self.batch,
                "seq": self.seq, "hidden": self.hidden}


class RtAllocChurn(Workload):
    name = "rt_alloc_churn"
    family = "runtime"
    mode = "infer"
    unit = "allocs"
    default_dtype = "float32"
    description = "Multi-size varying allocation/compute/release cycle for allocator throughput"
    iterations = (5, 25)
    compile_what = None

    def setup(self):
        self.sizes = (
            (1024, 4096, 16384, 65536) if self.tiny
            else (32768, 131072, 524288, 2097152, 8388608)
        )
        self.cycles = 4 if self.tiny else 8
        self.pool = [(self.normal((max(self.sizes),)),) for _ in range(self.pool_size)]
        self.items = len(self.sizes) * self.cycles

    def run(self, src):
        torch = self.torch
        with torch.no_grad():
            acc = torch.zeros((1,), device=self.device, dtype=self.dtype)
            for _ in range(self.cycles):
                live = []
                for n in self.sizes:
                    buf = torch.empty((n,), device=self.device, dtype=self.dtype)
                    buf.copy_(src[:n])
                    live.append(buf * 1.001 + 0.5)
                acc = acc + live[-1].mean()
                del live
            return [acc]

    def config(self):
        return {"sizes": list(self.sizes), "cycles": self.cycles}


class RtH2DD2HTransfer(Workload):
    name = "rt_h2d_d2h_transfer"
    family = "runtime"
    mode = "infer"
    unit = "MB"
    default_dtype = "float32"
    description = "Multi-size H2D + D2H round-trip sweep (64 KB, 4 MB, 32 MB)"
    iterations = (5, 25)
    compile_what = None

    def setup(self):
        self.elem_counts = (1024, 16384) if self.tiny else (16384, 1048576, 8388608)
        self.pool = [
            tuple(self.torch.tensor(
                self.rng.standard_normal((n,), dtype=np.float32), device="cpu"
            ) for n in self.elem_counts)
            for _ in range(2)
        ]
        # Round-trip bytes in MB (H2D + D2H = 2x payload).
        self.items = sum(self.elem_counts) * 4 * 2 / (1024.0 * 1024.0)

    def run(self, *host_tensors):
        with self.torch.no_grad():
            last_dev = None
            total = 0.0
            for h in host_tensors:
                d = h.to(self.device)
                back = d.to("cpu")
                total += float(back[0].item())
                last_dev = d
            return [last_dev + (total * 0.0)]

    def config(self):
        return {"bytes": [n * 4 for n in self.elem_counts]}



RUNTIME_WORKLOADS = (
    RtDispatchMicroOps,
    RtTransformerLayerTrain,
    RtAllocChurn,
    RtH2DD2HTransfer,
)
