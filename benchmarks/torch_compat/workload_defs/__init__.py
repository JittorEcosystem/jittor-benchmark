"""Modular registry of Torch-compat real-model, graphics, operator, and runtime workloads."""

from .base import Workload, _decoder_block, deterministic_init, is_finite_number
from .models import (
    MODEL_WORKLOADS,
    BertBaseInfer,
    BertBaseTrain,
    DDPMTrain,
    LoRAFinetuneBF16,
    MoEBlockTrainBF16,
    Qwen3Decode,
    Qwen3DecodeStatic,
    Qwen3Prefill,
    Qwen3PrefillLong,
    Qwen3Train,
    Qwen3TrainBF16,
    ResNet50Infer,
    ResNet50InferB1,
    ResNet50Train,
    SD15Sample,
    SD15Train,
    SD15VAEDecode,
    ViTB16Train,
    ddpm_unet,
    qwen3_config,
    resnet50,
    sd15_unet,
    sd15_vae,
)
from .operators import (
    OPERATOR_WORKLOADS,
    OpAdamWStep,
    OpCatStackFP32,
    OpClipGradNormFP32,
    OpConv2dFP16,
    OpConvTranspose2dFP16,
    OpCrossEntropyVocab,
    OpElementwiseChainBF16,
    OpEmbeddingBF16,
    OpFftRfftFP32,
    OpGatherScatterFP32,
    OpGeluBF16,
    OpGroupNormFP16,
    OpLayerNormFP32,
    OpLinalgSolveSvdFP32,
    OpLinearBF16,
    OpMatmulBF16,
    OpPoolInterpolateFP16,
    OpReduceSumMeanFP32,
    OpRMSNormBF16,
    OpRoPEBF16,
    OpSDPACausalBF16,
    OpSoftmaxBF16,
    OpSortTopkFP32,
    OpSwiGLUMlpBF16,
    OpTransposeContiguousBF16,
)
from .runtime import (
    RUNTIME_WORKLOADS,
    RtAllocChurn,
    RtDispatchMicroOps,
    RtH2DD2HTransfer,
    RtTransformerLayerTrain,
)

try:
    from ..graphics_workloads import GRAPHICS_WORKLOADS
except ImportError:
    from graphics_workloads import GRAPHICS_WORKLOADS

ALL_WORKLOAD_CLASSES = (
    *MODEL_WORKLOADS,
    *GRAPHICS_WORKLOADS,
    *OPERATOR_WORKLOADS,
    *RUNTIME_WORKLOADS,
)

WORKLOADS = {cls.name: cls for cls in ALL_WORKLOAD_CLASSES}
