"""Unit tests for deterministic benchmark initialization and parity policies."""

import ast
from contextlib import nullcontext
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


REPO = Path(__file__).resolve().parents[1]
TORCH_COMPAT = REPO / "benchmarks/torch_compat"
if str(TORCH_COMPAT) not in sys.path:
    sys.path.insert(0, str(TORCH_COMPAT))


class _FakeParam:
    def __init__(self, shape):
        self.shape = shape
        self.device = "cpu"
        self.dtype = np.float32
        self.data = None

    def copy_(self, tensor):
        self.data = tensor.array.copy()


class _FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def to(self, dtype):
        return _FakeTensor(self.array.astype(dtype))


class _FakeTorch:
    float32 = np.float32

    @staticmethod
    def no_grad():
        return nullcontext()

    @staticmethod
    def tensor(value, device=None):
        return _FakeTensor(value)


def test_deterministic_init_preserves_t5_query_projection_scale():
    from workload_defs.base import deterministic_init

    d_model, d_kv = 768, 64
    t5_params = {
        "encoder.block.0.layer.0.SelfAttention.q.weight": _FakeParam((d_model, d_model)),
        "encoder.block.0.layer.0.SelfAttention.k.weight": _FakeParam((d_model, d_model)),
        "encoder.block.0.layer.0.layer_norm.weight": _FakeParam((d_model,)),
    }
    plain_params = {k: _FakeParam(v.shape) for k, v in t5_params.items()}

    t5_model = SimpleNamespace(
        config=SimpleNamespace(model_type="t5", d_kv=d_kv),
        named_parameters=lambda: list(t5_params.items()),
    )
    plain_model = SimpleNamespace(
        config=SimpleNamespace(model_type="bert", d_kv=d_kv),
        named_parameters=lambda: list(plain_params.items()),
    )

    deterministic_init(_FakeTorch, t5_model, seed=123)
    deterministic_init(_FakeTorch, plain_model, seed=123)

    q_name = "encoder.block.0.layer.0.SelfAttention.q.weight"
    k_name = "encoder.block.0.layer.0.SelfAttention.k.weight"
    np.testing.assert_allclose(
        t5_params[q_name].data,
        plain_params[q_name].data / math.sqrt(d_kv),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(t5_params[k_name].data, plain_params[k_name].data)
    np.testing.assert_array_equal(
        t5_params["encoder.block.0.layer.0.layer_norm.weight"].data,
        np.ones((d_model,), dtype=np.float32),
    )


def test_structured_image_is_deterministic_and_non_constant():
    from model_cases import Inputs

    fake_torch = SimpleNamespace(float32=np.float32)
    img_a = np.asarray(Inputs(fake_torch, seed=42, dtype="float32").structured_image((64, 96)))
    img_b = np.asarray(Inputs(fake_torch, seed=42, dtype="float32").structured_image((64, 96)))
    assert img_a.shape == (64, 96, 3) and img_a.dtype == np.uint8
    np.testing.assert_array_equal(img_a, img_b)
    assert img_a.std() > 10.0


def test_ti2v_video_component_parity_gates_strictly(tmp_path):
    import benchmark_cuda_models as bcm

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    ref_dir.mkdir()
    cand_dir.mkdir()

    rng = np.random.default_rng(7)
    step0 = rng.standard_normal((1, 4, 2, 4, 4), dtype=np.float32)
    vae = rng.standard_normal((1, 3, 2, 8, 8), dtype=np.float32)
    latents = rng.standard_normal((1, 4, 2, 4, 4), dtype=np.float32)
    video = np.clip(rng.standard_normal((1, 3, 2, 8, 8), dtype=np.float32), -1.0, 1.0)

    for name, arr in (("step0_latents.npy", step0), ("vae_decode.npy", vae),
                      ("latents.npy", latents), ("video.npy", video)):
        np.save(ref_dir / name, arr)

    def make_row(directory):
        return {
            "kind": "wan",
            "case": "ti2v-video",
            "directory": str(directory),
            "versions": {"diffusers": "0.35.1", "transformers": "4.57.0"},
            "seed": 20261123,
            "checkpoint": "/tmp/wan",
            "config": None,
            "weights": None,
            "shape": [1, 48, 5, 16, 24],
            "height": 256,
            "width": 384,
            "frames": 17,
            "steps": 8,
        }

    # Passing case: tiny FP32 VAE diff, tiny BF16 step0 diff, 0.94 rollout cosine.
    np.save(cand_dir / "step0_latents.npy", step0 + 1e-3)
    np.save(cand_dir / "vae_decode.npy", vae + 1e-5)
    np.save(cand_dir / "latents.npy", latents + 0.3 * rng.standard_normal(latents.shape).astype(np.float32))
    np.save(cand_dir / "video.npy", video + 0.2 * rng.standard_normal(video.shape).astype(np.float32))
    ok = bcm.compare_pair(make_row(ref_dir), make_row(cand_dir))
    assert ok["parity"] is True and ok["comparable"] is True
    assert ok["parity_tier"] == "inference-video-components:bfloat16+float32"

    # Strict FP32 VAE gate must fail on a 5e-3 error.
    np.save(cand_dir / "vae_decode.npy", vae + 5e-3)
    bad_vae = bcm.compare_pair(make_row(ref_dir), make_row(cand_dir))
    assert bad_vae["parity"] is False
    assert bad_vae["output_errors"]["vae_decode.npy"]["parity"] is False

    # Restore VAE, break step0_latents: strict BF16 gate must fail.
    np.save(cand_dir / "vae_decode.npy", vae + 1e-5)
    np.save(cand_dir / "step0_latents.npy", -step0)
    bad_step0 = bcm.compare_pair(make_row(ref_dir), make_row(cand_dir))
    assert bad_step0["parity"] is False
    assert bad_step0["output_errors"]["step0_latents.npy"]["parity"] is False

    # Restore step0, break 8-step rollout direction: rollout cosine gate must fail.
    np.save(cand_dir / "step0_latents.npy", step0 + 1e-3)
    np.save(cand_dir / "latents.npy", -latents)
    bad_rollout = bcm.compare_pair(make_row(ref_dir), make_row(cand_dir))
    assert bad_rollout["parity"] is False
    assert bad_rollout["output_errors"]["latents.npy"]["parity"] is False


def test_model_output_tolerances_keep_llava_logits_strict(tmp_path):
    import benchmark_cuda_models as bcm

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    ref_dir.mkdir()
    cand_dir.mkdir()

    rng = np.random.default_rng(11)
    logits = rng.standard_normal((1, 1, 32000), dtype=np.float32) * 3.0
    img_states = rng.standard_normal((1, 576, 4096), dtype=np.float32) * 5.0
    np.savez(ref_dir / "outputs.npz", **{"output.logits": logits, "output.image_hidden_states": img_states})

    # Vision-tower residual drift within calibrated tolerance + tight logits passes.
    noisy_states = img_states.copy()
    noisy_states.reshape(-1)[:50000] += 2.0
    np.savez(cand_dir / "outputs.npz", **{"output.logits": logits + 0.01, "output.image_hidden_states": noisy_states})
    ref = {"case": "llava", "dtype": "bfloat16", "directory": str(ref_dir)}
    cand = {"case": "llava", "dtype": "bfloat16", "directory": str(cand_dir)}
    ok = bcm.compare_model_outputs(np, ref, cand)
    assert ok["parity"] is True

    # Large logits error must still fail because output.logits has no override.
    np.savez(cand_dir / "outputs.npz", **{"output.logits": logits + 0.6, "output.image_hidden_states": img_states})
    bad = bcm.compare_model_outputs(np, ref, cand)
    assert bad["parity"] is False
    assert bad["output_errors"]["output.logits"]["parity"] is False


def test_nlp_step_loop_scales_warmup_by_num_processes():
    source = (TORCH_COMPAT / "training_tools/nlp_step_loop.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get_linear_schedule_with_warmup"
    ]
    assert len(calls) == 1
    warmup_kw = {kw.arg: kw.value for kw in calls[0].keywords}["num_warmup_steps"]
    assert "accelerator.num_processes" in ast.unparse(warmup_kw)


def test_bark_marks_torch_uncompilable_for_dynamo_cond_bug():
    from model_cases import MODEL_CASES

    assert MODEL_CASES["bark"].options.get("torch_uncompilable") is True
    assert not MODEL_CASES["t5-base"].options.get("torch_uncompilable")


def test_grounding_dino_tied_topk_swap_requires_strict_encoder_and_near_tie(tmp_path):
    import benchmark_cuda_models as bcm

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    ref_dir.mkdir()
    cand_dir.mkdir()

    rng = np.random.default_rng(19)
    queries = 200
    enc_vision = rng.standard_normal((1, 32, 8), dtype=np.float32)
    enc_text = rng.standard_normal((1, 5, 8), dtype=np.float32)
    enc_class = np.full((1, queries + 10, 4), -5.0, dtype=np.float32)
    scores = np.linspace(-1.0, -4.0, queries + 10, dtype=np.float32)
    scores[101] = scores[100] - 5e-6  # genuine near-tie (< 1e-4)
    enc_class[0, :, 0] = scores
    enc_coord = rng.standard_normal((1, queries + 10, 4), dtype=np.float32)
    enc_logits = rng.standard_normal((1, queries, 4), dtype=np.float32)
    init_ref = rng.uniform(0.0, 1.0, size=(1, queries, 4)).astype(np.float32)
    logits = rng.standard_normal((1, queries, 4), dtype=np.float32)
    pred_boxes = rng.uniform(0.0, 1.0, size=(1, queries, 4)).astype(np.float32)
    last_hidden = rng.standard_normal((1, queries, 8), dtype=np.float32)
    inter_hidden = rng.standard_normal((1, 2, queries, 8), dtype=np.float32)
    inter_ref = rng.uniform(0.0, 1.0, size=(1, 2, queries, 4)).astype(np.float32)

    ref_arrays = {
        "output.encoder_last_hidden_state_vision": enc_vision,
        "output.encoder_last_hidden_state_text": enc_text,
        "output.enc_outputs_class": enc_class,
        "output.enc_outputs_coord_logits": enc_coord,
        "output.encoder_logits": enc_logits,
        "output.init_reference_points": init_ref,
        "output.encoder_pred_boxes": init_ref.copy(),
        "output.logits": logits,
        "output.pred_boxes": pred_boxes,
        "output.last_hidden_state": last_hidden,
        "output.intermediate_hidden_states": inter_hidden,
        "output.intermediate_reference_points": inter_ref,
    }
    np.savez(ref_dir / "outputs.npz", **ref_arrays)

    # Swap tied queries 100 <-> 101 and slightly perturb decoder (cos > 0.9995).
    cand_arrays = {k: v.copy() for k, v in ref_arrays.items()}
    for key in ("output.init_reference_points", "output.encoder_pred_boxes"):
        cand_arrays[key][:, [100, 101], :] = cand_arrays[key][:, [101, 100], :]
    cand_arrays["output.last_hidden_state"] = last_hidden + 0.01 * rng.standard_normal(last_hidden.shape).astype(np.float32)
    np.savez(cand_dir / "outputs.npz", **cand_arrays)

    ref = {"case": "grounding-dino", "dtype": "float32", "directory": str(ref_dir)}
    cand = {"case": "grounding-dino", "dtype": "float32", "directory": str(cand_dir)}
    ok = bcm.compare_model_outputs(np, ref, cand)
    assert ok["parity"] is True

    # If the encoder itself has a real error, tie-swap recovery must refuse it.
    bad_enc = dict(cand_arrays)
    bad_enc["output.encoder_last_hidden_state_vision"] = enc_vision + 0.05
    np.savez(cand_dir / "outputs.npz", **bad_enc)
    assert bcm.compare_model_outputs(np, ref, cand)["parity"] is False

    # If two non-tied queries (score gap >> 1e-4) swap, tie-swap recovery must refuse it.
    bad_swap = {k: v.copy() for k, v in ref_arrays.items()}
    for key in ("output.init_reference_points", "output.encoder_pred_boxes"):
        bad_swap[key][:, [0, 10], :] = bad_swap[key][:, [10, 0], :]
    np.savez(cand_dir / "outputs.npz", **bad_swap)
    assert bcm.compare_model_outputs(np, ref, cand)["parity"] is False
