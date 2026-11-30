"""Single source of truth for CUDA dashboard presets and catalog generation.

Host-only (pure stdlib, safe under ``python -S``): discovers workload metadata
via AST parsing without importing PyTorch, Jittor, or NumPy.
"""

import argparse
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

try:
    from .model_cases import MODEL_CASES
    from .run import list_workloads
    from .training_cases import TRAINING_CASES
except ImportError:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from model_cases import MODEL_CASES
    from run import list_workloads
    from training_cases import TRAINING_CASES


WAN_CASES = {
    "ti2v-480": ((5, 16, 24), 6, 12),
    "ti2v-4400": ((5, 44, 80), 5, 8),
    "ti2v-video": (None, 3, 2),
    "t2v-a14b-block": ((5, 32, 56), 6, 12),
    "i2v-a14b-block": ((5, 32, 56), 6, 12),
}

# Primary stock real-model workloads in canonical display order.
# The first 14 are the original dashboard stock models; the 6 training cases
# among them also have 2-GPU DDP variants in ``stock-dual``.
PRIMARY_STOCK_WORKLOADS = (
    "qwen3_prefill", "qwen3_decode", "qwen3_decode_static", "qwen3_train",
    "sd15_sample", "sd15_vae_decode", "sd15_unet_train", "ddpm_unet_train",
    "resnet50_infer", "resnet50_infer_b1", "resnet50_train", "vit_b16_train",
    "bert_base_train", "bert_base_infer",
)

STOCK_DUAL_BASE = frozenset((
    "qwen3_train", "sd15_unet_train", "ddpm_unet_train",
    "resnet50_train", "vit_b16_train", "bert_base_train",
))

# Additional real-model workloads added to workload_defs/models.py.
EXTRA_MODEL_WORKLOADS = (
    "qwen3_prefill_long",
    "qwen3_train_bf16",
    "moe_block_train_bf16",
    "lora_finetune_bf16",
)

# 14 3DGS, 3DGS-variant, and CV/CG neural graphics workloads.
GRAPHICS_WORKLOAD_SPECS = {
    "3dgs_infer": {"scope": "3DGS (16K Gaussians, 128x128)", "spec": {"dtype": "float32", "resolution": "128x128"}},
    "3dgs_train": {"scope": "3DGS Train (L1+SSIM+AdamW)", "spec": {"dtype": "float32", "resolution": "128x128"}, "batch_per_gpu": 1},
    "2dgs_infer": {"scope": "2DGS Surfels (16K, 128x128)", "spec": {"dtype": "float32", "resolution": "128x128"}},
    "2dgs_train": {"scope": "2DGS Train (Normal+Depth Reg)", "spec": {"dtype": "float32", "resolution": "128x128"}, "batch_per_gpu": 1},
    "4dgs_infer": {"scope": "4DGS HexPlane (16K, 128x128)", "spec": {"dtype": "float32", "resolution": "128x128"}},
    "4dgs_train": {"scope": "4DGS Train (HexPlane+TV+AdamW)", "spec": {"dtype": "float32", "resolution": "128x128"}, "batch_per_gpu": 1},
    "scaffold_gs_infer": {"scope": "Scaffold-GS (2K Anchors -> 16K)", "spec": {"dtype": "float32", "resolution": "128x128"}},
    "scaffold_gs_train": {"scope": "Scaffold-GS Train (View MLPs)", "spec": {"dtype": "float32", "resolution": "128x128"}, "batch_per_gpu": 1},
    "instant_ngp_infer": {"scope": "Instant-NGP HashGrid NeRF", "spec": {"batch_size": 1024, "dtype": "float32"}},
    "instant_ngp_train": {"scope": "Instant-NGP Train (12-Level Hash)", "spec": {"batch_size": 1024, "dtype": "float32"}, "batch_per_gpu": 1024},
    "siren_sdf_train": {"scope": "SIREN Neural SDF + Eikonal", "spec": {"batch_size": 16384, "dtype": "float32"}, "batch_per_gpu": 16384},
    "pointnet2_infer": {"scope": "PointNet++ 3-Stage SA (2048 pts)", "spec": {"batch_size": 4, "dtype": "float32"}},
    "point_transformer_infer": {"scope": "Point Transformer 3D Vector Attn", "spec": {"batch_size": 4, "dtype": "float32"}},
    "triplane_lrm_infer": {"scope": "LRM Triplane 3D Decoder (BF16)", "spec": {"batch_size": 2, "dtype": "bfloat16"}},
}

STOCK_BATCH_PER_GPU = {
    "qwen3_train": 4,
    "qwen3_train_bf16": 4,
    "sd15_unet_train": 2,
    "ddpm_unet_train": 16,
    "resnet50_train": 64,
    "vit_b16_train": 64,
    "bert_base_train": 32,
    "moe_block_train_bf16": 4,
    "lora_finetune_bf16": 4,
    "op_conv2d_fp16": 64,
    "op_linear_bf16": 4,
    "op_cross_entropy_vocab": 2048,
    "op_adamw_step": 256,
    "op_embedding_bf16": 4,
    "op_clip_grad_norm_fp32": 128,
    "rt_transformer_layer_train": 4,
}


def discover_presets():
    """Return ``(stock_cases, groups)`` covering every CUDA benchmark preset."""
    by_name = {row["name"]: row for row in list_workloads()}

    stock_single = [name for name in (*PRIMARY_STOCK_WORKLOADS, *EXTRA_MODEL_WORKLOADS) if name in by_name]
    graphics_names = [name for name in GRAPHICS_WORKLOAD_SPECS if name in by_name]
    ops_names = [row["name"] for row in list_workloads() if row.get("family") == "ops"]
    runtime_names = [row["name"] for row in list_workloads() if row.get("family") == "runtime"]

    # Any future workload added to workload_defs/ automatically surfaces in its family group.
    assigned = set(stock_single) | set(graphics_names) | set(ops_names) | set(runtime_names)
    for name in by_name:
        if name not in assigned:
            stock_single.append(name)

    stock_cases = {}
    for name in stock_single:
        stock_cases[name] = by_name[name]
    stock_dual = {
        f"{name}-r2": dict(by_name[name], workload=name, ranks=2)
        for name in PRIMARY_STOCK_WORKLOADS
        if name in STOCK_DUAL_BASE and name in by_name
    }
    stock_cases.update(stock_dual)
    for name in (*graphics_names, *ops_names, *runtime_names):
        stock_cases[name] = by_name[name]

    groups = {
        "wan": list(WAN_CASES),
        "stock": stock_single,
        "stock-dual": list(stock_dual),
        "graphics": graphics_names,
        "ops": ops_names,
        "runtime": runtime_names,
        "training": list(TRAINING_CASES),
        "ecosystem": list(MODEL_CASES),
    }
    groups["operators"] = [*ops_names, *runtime_names]
    groups["all"] = list(dict.fromkeys(itertools.chain(
        groups["wan"], groups["stock"], groups["stock-dual"], groups["graphics"],
        groups["ops"], groups["runtime"], groups["training"], groups["ecosystem"],
    )))
    for name, case in MODEL_CASES.items():
        groups.setdefault(case.group, []).append(name)
    return stock_cases, groups


def build_catalog():
    """Build the canonical ``data/catalog.json`` list directly from source registries."""
    stock_cases, groups = discover_presets()
    entries = []

    for name in groups["wan"]:
        entries.append({"case": name, "group": "wan", "scope": "", "workload_mode": "infer"})

    # Keep original stock order with r1 immediately followed by r2 when paired.
    for name in groups["stock"]:
        meta = stock_cases[name]
        mode = meta["mode"]
        if mode == "train":
            base = {
                "batch_per_gpu": STOCK_BATCH_PER_GPU.get(name, 1),
                "case": name,
                "group": "stock",
                "ranks": 1,
                "scope": "" if name in PRIMARY_STOCK_WORKLOADS else meta.get("description", ""),
                "training_model": name,
                "workload_mode": "train",
            }
            entries.append(base)
            if f"{name}-r2" in stock_cases:
                entries.append({**base, "case": f"{name}-r2", "ranks": 2})
        else:
            entries.append({
                "case": name,
                "group": "stock",
                "scope": "" if name in PRIMARY_STOCK_WORKLOADS else meta.get("description", ""),
                "workload_mode": "infer",
            })

    for name in groups["graphics"]:
        meta = stock_cases[name]
        extra = GRAPHICS_WORKLOAD_SPECS[name]
        entry = {
            "case": name,
            "group": "graphics",
            "scope": extra["scope"],
            "spec": extra["spec"],
            "workload_mode": meta["mode"],
        }
        if meta["mode"] == "train":
            entry["batch_per_gpu"] = extra["batch_per_gpu"]
            entry["ranks"] = 1
            entry["training_model"] = name
        entries.append(entry)

    for group_name in ("ops", "runtime"):
        for name in groups[group_name]:
            meta = stock_cases[name]
            mode = meta["mode"]
            entry = {
                "case": name,
                "group": group_name,
                "scope": meta.get("description", ""),
                "spec": {"dtype": meta.get("default_dtype", "float32")},
                "workload_mode": mode,
            }
            if mode == "train":
                entry["batch_per_gpu"] = STOCK_BATCH_PER_GPU.get(name, 1)
                entry["ranks"] = 1
                entry["training_model"] = name
            entries.append(entry)

    for name, (_family, model, ranks, batch) in TRAINING_CASES.items():
        entries.append({
            "batch_per_gpu": batch,
            "case": name,
            "group": "training",
            "ranks": ranks,
            "scope": "",
            "training_model": model,
            "workload_mode": "train",
        })

    for name, case in MODEL_CASES.items():
        scope = f"{case.scope}, {case.dtype}"
        if case.checkpoint:
            scope += f", checkpoint {case.checkpoint}"
        entries.append({
            "case": name,
            "group": case.group,
            "scope": scope,
            "workload_mode": "infer",
        })

    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=REPO / "data/catalog.json")
    parser.add_argument("--sync-catalog", action="store_true",
                        help="write the generated catalog to --catalog")
    parser.add_argument("--check-catalog", action="store_true",
                        help="exit nonzero if --catalog differs from source registries")
    args = parser.parse_args()

    generated = build_catalog()
    text = json.dumps(generated, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.sync_catalog:
        args.catalog.write_text(text, encoding="utf-8")
        print(f"Synced {len(generated)} presets to {args.catalog}")
        return 0
    if args.check_catalog:
        existing = json.loads(args.catalog.read_text(encoding="utf-8"))
        existing_cases = {row["case"] for row in existing}
        generated_cases = {row["case"] for row in generated}
        missing = sorted(generated_cases - existing_cases)
        extra = sorted(existing_cases - generated_cases)
        if missing or extra:
            print(f"Catalog mismatch: missing={missing}, extra={extra}", file=sys.stderr)
            return 1
        print(f"Catalog OK ({len(existing)} presets match source registries)")
        return 0
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
