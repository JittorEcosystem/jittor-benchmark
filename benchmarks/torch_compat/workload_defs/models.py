"""Real-model Torch-compat workloads (LLM, Diffusion, Vision, NLP, MoE, LoRA)."""

import math

import numpy as np

from .base import Workload, _decoder_block, deterministic_init


# --------------------------------------------------------------------------
# Qwen3 (decoder-only LLM)
# --------------------------------------------------------------------------

def qwen3_config(tiny):
    """Qwen3-0.6B, as published in ``Qwen/Qwen3-0.6B/config.json``."""
    from transformers import Qwen3Config

    if tiny:
        return Qwen3Config(
            vocab_size=1024, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=4096, tie_word_embeddings=True,
            attention_dropout=0.0,
        )
    return Qwen3Config(
        vocab_size=151936, hidden_size=1024, intermediate_size=3072,
        num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
        head_dim=128, max_position_embeddings=40960, rope_theta=1000000.0,
        rms_norm_eps=1e-6, tie_word_embeddings=True, attention_dropout=0.0,
    )


class _Qwen3(Workload):
    family = "qwen3"
    requires = ("transformers",)

    def _model(self):
        from transformers import Qwen3ForCausalLM

        config = qwen3_config(self.tiny)
        config._attn_implementation = "sdpa"
        model = self.init(Qwen3ForCausalLM(config))
        return model.to(device=self.device, dtype=self.dtype), config


class Qwen3Prefill(_Qwen3):
    name = "qwen3_prefill"
    mode = "infer"
    unit = "tokens"
    default_dtype = "bfloat16"
    description = "Qwen3-0.6B prompt prefill, logits for the last position only"

    def setup(self):
        self.model, config = self._model()
        self.model.eval()
        self.batch = self._batch(1, 1)
        self.length = 32 if self.tiny else 2048
        self.pool = [(self.integers(config.vocab_size, (self.batch, self.length)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.length

    def run(self, input_ids):
        with self.torch.no_grad():
            out = self.model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return [out.logits]

    def config(self):
        return {"batch": self.batch, "prompt": self.length}


class Qwen3Decode(_Qwen3):
    name = "qwen3_decode"
    mode = "infer"
    unit = "tokens"
    default_dtype = "bfloat16"
    description = "Qwen3-0.6B greedy generate() with KV cache, fixed length"
    iterations = (2, 5)
    compile_what = None     # dynamic decode uses the native compiler only
    cache = None

    def setup(self):
        self.model, config = self._model()
        self.model.eval()
        # Never stop early: random weights may emit EOS at any position.
        self.model.generation_config.eos_token_id = None
        self.model.generation_config.pad_token_id = 0
        # Transformers compiles a static-cache decode by itself; eager rows
        # must stay eager.
        self.model.generation_config.disable_compile = True
        self.batch = self._batch(1, 1)
        self.prompt = 8 if self.tiny else 128
        self.new_tokens = 8 if self.tiny else 128
        self.pool = []
        for _ in range(self.pool_size):
            ids = self.integers(config.vocab_size, (self.batch, self.prompt))
            self.pool.append((ids, self.torch.ones_like(ids)))
        self.items = self.batch * self.new_tokens

    def compile(self, mode):
        # The growing KV cache carries tensors across compiled forward calls.
        # Use Inductor with CUDA graphs disabled so the cache owns its storage.
        self.model.forward = self.compiled = self.torch.compile(
            self.model.forward, dynamic=True, options={"triton.cudagraphs": False})
        self.compile_settings = {"mode": "default", "dynamic": True, "cudagraphs": False}

    def _generate(self, input_ids, attention_mask, **options):
        extra = {} if self.cache is None else {"cache_implementation": self.cache}
        with self.torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_new_tokens=self.new_tokens, min_new_tokens=self.new_tokens,
                do_sample=False, use_cache=True, **extra, **options)
        if out.shape[-1] != self.prompt + self.new_tokens:
            raise RuntimeError("generate() stopped at %d tokens" % out.shape[-1])
        return out

    def run(self, input_ids, attention_mask):
        return [self._generate(input_ids, attention_mask)]

    def parity_step(self, input_ids, attention_mask):
        from transformers import LogitsProcessorList

        # Compare unmodified logits at shared prefixes. A one-ULP change at a
        # near tie can send greedy decoding down a different token trajectory.
        torch = self.torch
        continuation = input_ids[:, -self.new_tokens:]
        recorded_steps = set(np.linspace(0, self.new_tokens - 1, min(8, self.new_tokens), dtype=int))
        logits = []

        def record_and_force(prefix, scores):
            step = prefix.shape[-1] - self.prompt
            if step in recorded_steps:
                logits.append(scores.detach().cpu())
            token = continuation[:, step:step + 1]
            return torch.full_like(scores, -float("inf")).scatter_(1, token, 0.0)

        if self.compiled is not None:
            torch.compiler.cudagraph_mark_step_begin()
        output = self._generate(input_ids, attention_mask,
                                logits_processor=LogitsProcessorList([record_and_force]))
        if len(logits) != len(recorded_steps) or not torch.equal(output[:, self.prompt:], continuation):
            raise RuntimeError("Decode parity pass did not follow the shared token prefix")
        return logits

    def config(self):
        return {"batch": self.batch, "prompt": self.prompt,
                "new_tokens": self.new_tokens, "cache": self.cache or "dynamic"}


class Qwen3DecodeStatic(Qwen3Decode):
    name = "qwen3_decode_static"
    description = ("Qwen3-0.6B greedy generate() with a static KV cache -- the "
                   "shape-stable decode that reduce-overhead is for")
    cache = "static"
    compile_what = "generate"

    def compile(self, mode):
        # Transformers' own route: generate() compiles the decode step (and
        # runs the prefill as written) when the cache is static.
        from transformers import CompileConfig

        config = self.model.generation_config
        config.disable_compile = False
        config.compile_config = CompileConfig(fullgraph=False, dynamic=False, mode=mode)
        self.compiled = "generate"

    def compiled_target(self):
        return getattr(self.model, "_compiled_call", None)


class Qwen3Train(_Qwen3):
    name = "qwen3_train"
    mode = "train"
    unit = "tokens"
    default_dtype = "float32"
    description = "Qwen3-0.6B causal-LM step: forward, loss, backward, AdamW"

    def setup(self):
        torch = self.torch
        self.model, config = self._model()
        self.model.train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-5)
        self.batch = self._batch(2, 4)
        self.length = 32 if self.tiny else 512
        self.pool = [(self.integers(config.vocab_size, (self.batch, self.length)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.length

    def run(self, input_ids):
        loss = self.model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"batch": self.batch, "seq": self.length, "optimizer": "AdamW"}


class Qwen3TrainBF16(Qwen3Train):
    name = "qwen3_train_bf16"
    default_dtype = "bfloat16"
    description = "Qwen3-0.6B bfloat16 causal-LM training step: forward, backward, AdamW"


class Qwen3PrefillLong(Qwen3Prefill):
    name = "qwen3_prefill_long"
    description = "Qwen3-0.6B long-context 4096-token prefill (bfloat16)"

    def setup(self):
        self.model, config = self._model()
        self.model.eval()
        self.batch = self._batch(1, 1)
        self.length = 64 if self.tiny else 4096
        self.pool = [(self.integers(config.vocab_size, (self.batch, self.length)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.length


# --------------------------------------------------------------------------
# Stable Diffusion 1.5 (latent diffusion)
# --------------------------------------------------------------------------

def sd15_unet(tiny):
    """The UNet of ``runwayml/stable-diffusion-v1-5`` (860M parameters)."""
    from diffusers import UNet2DConditionModel

    if tiny:
        return UNet2DConditionModel(
            sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32, attention_head_dim=4, norm_num_groups=8,
        )
    return UNet2DConditionModel(
        sample_size=64, in_channels=4, out_channels=4, layers_per_block=2,
        block_out_channels=(320, 640, 1280, 1280),
        down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                          "CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D",
                        "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=768, attention_head_dim=8, norm_num_groups=32,
    )


def sd15_vae(tiny):
    """The VAE of ``runwayml/stable-diffusion-v1-5``."""
    from diffusers import AutoencoderKL

    if tiny:
        return AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=4,
            block_out_channels=(32, 64),
            down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2,
            layers_per_block=1, norm_num_groups=8, sample_size=32,
        )
    return AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=4,
        block_out_channels=(128, 256, 512, 512),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        layers_per_block=2, norm_num_groups=32, sample_size=512,
    )


class _SD15(Workload):
    family = "stable-diffusion-1.5"
    requires = ("diffusers",)

    def _latent_shape(self, batch):
        side = 8 if self.tiny else 64
        return (batch, 4, side, side)

    def _text(self, batch):
        width = 32 if self.tiny else 768
        return self.normal((batch, 77, width))


class SD15Sample(_SD15):
    name = "sd15_sample"
    mode = "infer"
    unit = "images"
    default_dtype = "float16"
    description = ("SD1.5 text-to-image denoising: DDIM, classifier-free "
                   "guidance 7.5, 512x512")
    iterations = (2, 5)
    compile_what = "model"

    def setup(self):
        from diffusers import DDIMScheduler

        self.model = self.init(sd15_unet(self.tiny)).to(
            device=self.device, dtype=self.dtype).eval()
        self.scheduler = DDIMScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
            clip_sample=False, set_alpha_to_one=False, steps_offset=1)
        self.steps = 4 if self.tiny else 20
        self.scheduler.set_timesteps(self.steps)
        self.batch = self._batch(1, 1)
        self.pool = [(self.normal(self._latent_shape(self.batch)),
                      self._text(2 * self.batch))  # [uncond, cond]
                     for _ in range(self.pool_size)]
        self.items = self.batch

    def run(self, initial, context):
        torch = self.torch
        latents = initial * self.scheduler.init_noise_sigma
        with torch.no_grad():
            for t in self.scheduler.timesteps:
                model_in = torch.cat([latents, latents])
                model_in = self.scheduler.scale_model_input(model_in, t)
                noise = self.model(model_in, t,
                                   encoder_hidden_states=context).sample
                uncond, cond = noise.chunk(2)
                noise = uncond + 7.5 * (cond - uncond)
                latents = self.scheduler.step(noise, t, latents).prev_sample
        return [latents]

    def config(self):
        return {"batch": self.batch, "steps": self.steps,
                "latent": list(self._latent_shape(self.batch)), "cfg": 7.5}


class SD15VAEDecode(_SD15):
    name = "sd15_vae_decode"
    mode = "infer"
    unit = "images"
    default_dtype = "float16"
    description = "SD1.5 VAE decode, 64x64 latent to a 512x512 image"
    iterations = (2, 10)

    def setup(self):
        self.model = self.init(sd15_vae(self.tiny)).to(
            device=self.device, dtype=self.dtype).eval()
        self.batch = self._batch(1, 1)
        self.pool = [(self.normal(self._latent_shape(self.batch)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch

    def run(self, latents):
        with self.torch.no_grad():
            image = self.model.decode(latents / 0.18215).sample
        return [image]

    def config(self):
        return {"batch": self.batch, "latent": list(self._latent_shape(1))}


class SD15Train(_SD15):
    name = "sd15_unet_train"
    mode = "train"
    unit = "images"
    default_dtype = "float32"
    description = ("SD1.5 UNet fine-tuning step: DDPM noise, epsilon MSE, "
                   "backward, AdamW")
    iterations = (2, 5)

    def setup(self):
        from diffusers import DDPMScheduler

        torch = self.torch
        self.model = self.init(sd15_unet(self.tiny)).to(
            device=self.device, dtype=self.dtype).train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-5)
        self.scheduler = DDPMScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
            num_train_timesteps=1000)
        self.batch = self._batch(2, 2)
        shape = self._latent_shape(self.batch)
        # The noise and timesteps a training loop draws each step, drawn here
        # from NumPy per batch so both runtimes see the same ones.
        self.pool = [(self.normal(shape), self.normal(shape),
                      self.integers(1000, (self.batch,)), self._text(self.batch))
                     for _ in range(self.pool_size)]
        self.items = self.batch

    def run(self, latents, noise, timesteps, context):
        torch = self.torch
        noisy = self.scheduler.add_noise(latents, noise, timesteps)
        pred = self.model(noisy, timesteps, encoder_hidden_states=context).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"batch": self.batch, "latent": list(self._latent_shape(1)),
                "optimizer": "AdamW"}


# --------------------------------------------------------------------------
# DDPM (pixel-space diffusion, the diffusers train_unconditional example)
# --------------------------------------------------------------------------

def ddpm_unet(tiny):
    from diffusers import UNet2DModel

    if tiny:
        return UNet2DModel(
            sample_size=16, in_channels=3, out_channels=3, layers_per_block=1,
            block_out_channels=(32, 64),
            down_block_types=("DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D"),
            norm_num_groups=8,
        )
    # examples/unconditional_image_generation/train_unconditional.py
    return UNet2DModel(
        sample_size=64, in_channels=3, out_channels=3, layers_per_block=2,
        block_out_channels=(128, 128, 256, 256, 512, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D",
                          "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D",
                        "UpBlock2D", "UpBlock2D", "UpBlock2D"),
    )


class DDPMTrain(Workload):
    name = "ddpm_unet_train"
    family = "ddpm"
    mode = "train"
    unit = "images"
    requires = ("diffusers",)
    description = ("Unconditional DDPM UNet (diffusers train_unconditional), "
                   "64x64, epsilon MSE, AdamW")

    def setup(self):
        from diffusers import DDPMScheduler

        torch = self.torch
        self.model = self.init(ddpm_unet(self.tiny)).to(
            device=self.device, dtype=self.dtype).train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.scheduler = DDPMScheduler(num_train_timesteps=1000)
        self.batch = self._batch(2, 16)
        side = 16 if self.tiny else 64
        shape = (self.batch, 3, side, side)
        self.pool = [(self.normal(shape), self.normal(shape),
                      self.integers(1000, (self.batch,)))
                     for _ in range(self.pool_size)]
        self.items = self.batch

    def run(self, images, noise, timesteps):
        torch = self.torch
        noisy = self.scheduler.add_noise(images, noise, timesteps)
        pred = self.model(noisy, timesteps).sample
        loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"batch": self.batch, "optimizer": "AdamW"}


# --------------------------------------------------------------------------
# Vision and encoder classics
# --------------------------------------------------------------------------

def resnet50(torch, num_classes=1000, tiny=False):
    """torchvision's ResNet-50 (v1.5), spelled out so no torchvision is needed."""
    nn = torch.nn

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride,
                                   padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(planes * 4)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)

    class ResNet(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, layers[0])
            self.layer2 = self._make_layer(128, layers[1], stride=2)
            self.layer3 = self._make_layer(256, layers[2], stride=2)
            self.layer4 = self._make_layer(512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * 4, num_classes)
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                            nonlinearity="relu")

        def _make_layer(self, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * 4:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * 4, 1, stride=stride,
                              bias=False),
                    nn.BatchNorm2d(planes * 4))
            layers = [Bottleneck(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * 4
            layers += [Bottleneck(self.inplanes, planes)
                       for _ in range(1, blocks)]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.fc(torch.flatten(self.avgpool(x), 1))

    return ResNet((1, 1, 1, 1) if tiny else (3, 4, 6, 3))


class _Images(Workload):
    unit = "images"
    full_batch = 64

    def _images(self):
        self.batch = self._batch(4 if self.full_batch > 1 else 1, self.full_batch)
        side = 32 if self.tiny else 224
        self.pool = [(self.normal((self.batch, 3, side, side)),
                      self.integers(1000, (self.batch,)))
                     for _ in range(self.pool_size)]
        self.items = self.batch

    def config(self):
        return {"batch": self.batch, "image": 32 if self.tiny else 224}


class ResNet50Infer(_Images):
    name = "resnet50_infer"
    family = "resnet50"
    mode = "infer"
    default_dtype = "float16"
    description = "ResNet-50 inference, batch 64, 224x224"

    def setup(self):
        self.model = self.init(resnet50(self.torch, tiny=self.tiny)).to(
            device=self.device, dtype=self.dtype).eval()
        self._images()

    def run(self, images, labels):
        with self.torch.no_grad():
            return [self.model(images)]


class ResNet50InferB1(ResNet50Infer):
    name = "resnet50_infer_b1"
    description = ("ResNet-50 inference, batch 1, 224x224 -- the latency-bound "
                   "regime, where per-op host cost is most of the step")
    full_batch = 1
    iterations = (5, 30)


class ResNet50Train(_Images):
    name = "resnet50_train"
    family = "resnet50"
    mode = "train"
    description = ("ResNet-50 ImageNet step, batch 64, 224x224, "
                   "SGD momentum 0.9")

    # Random weights and repeated synthetic labels amplify rounding at lr=0.1.
    lr = 0.01

    def setup(self):
        torch = self.torch
        self.model = self.init(resnet50(torch, tiny=self.tiny)).to(
            device=self.device, dtype=self.dtype).train()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr,
                                         momentum=0.9, weight_decay=1e-4)
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self._images()

    def config(self):
        return dict(super().config(), lr=self.lr)

    def run(self, images, labels):
        loss = self.loss_fn(self.model(images), labels)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


class ViTB16Train(_Images):
    name = "vit_b16_train"
    family = "vit-b/16"
    mode = "train"
    requires = ("transformers",)
    description = "ViT-B/16 image classification step, batch 64, AdamW"

    def setup(self):
        from transformers import ViTConfig, ViTForImageClassification

        torch = self.torch
        if self.tiny:
            config = ViTConfig(hidden_size=64, num_hidden_layers=2,
                               num_attention_heads=4, intermediate_size=128,
                               image_size=32, patch_size=8, num_labels=1000)
        else:
            config = ViTConfig(image_size=224, patch_size=16, num_labels=1000)
        config._attn_implementation = "sdpa"
        self.model = self.init(ViTForImageClassification(config)).to(
            device=self.device, dtype=self.dtype).train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self._images()

    def run(self, images, labels):
        loss = self.model(pixel_values=images, labels=labels).loss
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


class _Bert(Workload):
    family = "bert-base"
    unit = "samples"
    requires = ("transformers",)

    def _setup(self, train, tiny_batch, full_batch):
        from transformers import BertConfig, BertForSequenceClassification

        if self.tiny:
            config = BertConfig(vocab_size=1024, hidden_size=64,
                                num_hidden_layers=2, num_attention_heads=4,
                                intermediate_size=128, num_labels=2)
        else:
            config = BertConfig(num_labels=2)
        config._attn_implementation = "sdpa"
        self.model = self.init(BertForSequenceClassification(config)).to(
            device=self.device, dtype=self.dtype)
        self.model.train(train)
        self.batch = self._batch(tiny_batch, full_batch)
        self.length = 16 if self.tiny else 128
        self.pool = []
        for _ in range(self.pool_size):
            ids = self.integers(config.vocab_size, (self.batch, self.length))
            self.pool.append((ids, self.torch.ones_like(ids),
                              self.integers(2, (self.batch,))))
        self.items = self.batch

    def config(self):
        return {"batch": self.batch, "seq": self.length}


class BertBaseTrain(_Bert):
    name = "bert_base_train"
    mode = "train"
    description = ("BERT-base sequence classification fine-tuning, "
                   "batch 32, seq 128, AdamW, dropout 0.1")
    stochastic = True

    def setup(self):
        self._setup(True, 4, 32)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=2e-5)

    def run(self, input_ids, attention_mask, labels):
        loss = self.model(input_ids=input_ids, attention_mask=attention_mask,
                          labels=labels).loss
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


class BertBaseInfer(_Bert):
    name = "bert_base_infer"
    mode = "infer"
    description = ("BERT-base sequence classification, batch 1, seq 128 -- "
                   "online inference, bound by per-op host cost")
    iterations = (5, 30)

    def setup(self):
        self._setup(False, 1, 1)

    def run(self, input_ids, attention_mask, labels):
        with self.torch.no_grad():
            return [self.model(input_ids=input_ids,
                               attention_mask=attention_mask).logits]



# --------------------------------------------------------------------------
# Modern sparse MoE & LoRA fine-tuning (pure PyTorch, zero external deps)
# --------------------------------------------------------------------------

class MoEBlockTrainBF16(Workload):
    name = "moe_block_train_bf16"
    family = "moe"
    mode = "train"
    unit = "tokens"
    default_dtype = "bfloat16"
    description = "8-expert Top-2 Sparse MoE router + SwiGLU FFN training step (bf16, AdamW)"
    iterations = (5, 20)

    def setup(self):
        nn = self.torch.nn
        F = nn.functional
        self.batch = self._batch(2, 4)
        self.seq = 32 if self.tiny else 512
        self.hidden = 128 if self.tiny else 1024
        self.inter = 128 if self.tiny else 1024
        self.num_experts = 4 if self.tiny else 8
        self.top_k = 2

        class _SparseMoE(nn.Module):
            def __init__(m, hidden, inter, num_experts, top_k):
                super().__init__()
                m.num_experts = num_experts
                m.top_k = top_k
                m.router = nn.Linear(hidden, num_experts, bias=False)
                m.w_gate = nn.Parameter(
                    self.torch.empty(num_experts, hidden, inter))
                m.w_up = nn.Parameter(
                    self.torch.empty(num_experts, hidden, inter))
                m.w_down = nn.Parameter(
                    self.torch.empty(num_experts, inter, hidden))

            def forward(m, x):
                b, s, d = x.shape
                flat = x.reshape(-1, d)
                probs = F.softmax(m.router(flat).float(), dim=-1)
                weights, indices = self.torch.topk(probs, m.top_k, dim=-1)
                weights = (weights / weights.sum(dim=-1, keepdim=True)).to(x.dtype)
                out = self.torch.zeros_like(flat)
                for e in range(m.num_experts):
                    mask = (indices == e)
                    token_w = (weights * mask.to(weights.dtype)).sum(dim=-1)
                    h = F.silu(flat @ m.w_gate[e]) * (flat @ m.w_up[e])
                    expert_out = h @ m.w_down[e]
                    out = out + expert_out * token_w.unsqueeze(-1)
                return out.reshape(b, s, d)

        self.model = self.init(
            _SparseMoE(self.hidden, self.inter, self.num_experts, self.top_k)
        ).to(device=self.device, dtype=self.dtype).train()
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.pool = [(self.normal((self.batch, self.seq, self.hidden)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.seq

    def run(self, x):
        loss = self.model(x).float().pow(2).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"batch": self.batch, "seq": self.seq, "hidden": self.hidden,
                "experts": self.num_experts, "top_k": self.top_k}


class LoRAFinetuneBF16(Workload):
    name = "lora_finetune_bf16"
    family = "lora"
    mode = "train"
    unit = "tokens"
    default_dtype = "bfloat16"
    description = "Frozen 4-layer Transformer + LoRA (r=16) adapter fine-tuning (bf16, AdamW)"
    iterations = (5, 20)

    def setup(self):
        nn = self.torch.nn
        self.layers = 2 if self.tiny else 4
        self.batch = self._batch(2, 4)
        self.seq = 32 if self.tiny else 512
        self.hidden = 128 if self.tiny else 1024
        self.heads = 4 if self.tiny else 16
        self.inter = 256 if self.tiny else 2816
        self.rank = 4 if self.tiny else 16

        class _LoRALinear(nn.Module):
            def __init__(m, base, rank):
                super().__init__()
                m.base = base
                for p in m.base.parameters():
                    p.requires_grad_(False)
                m.lora_a = nn.Linear(base.in_features, rank, bias=False)
                m.lora_b = nn.Linear(rank, base.out_features, bias=False)
                m.scale = 2.0 / float(rank)

            def forward(m, x):
                return m.base(x) + m.lora_b(m.lora_a(x)) * m.scale

        blocks = []
        for _ in range(self.layers):
            layer = _decoder_block(self.torch, self.hidden, self.heads, self.inter)
            layer.qkv = _LoRALinear(layer.qkv, self.rank)
            layer.o_proj = _LoRALinear(layer.o_proj, self.rank)
            for name, p in layer.named_parameters():
                if "lora_" not in name:
                    p.requires_grad_(False)
            blocks.append(layer)
        self.model = self.init(nn.Sequential(*blocks)).to(
            device=self.device, dtype=self.dtype).train()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = self.torch.optim.AdamW(trainable, lr=2e-4)
        self.pool = [(self.normal((self.batch, self.seq, self.hidden)),)
                     for _ in range(self.pool_size)]
        self.items = self.batch * self.seq

    def run(self, x):
        loss = self.model(x).float().pow(2).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"layers": self.layers, "batch": self.batch, "seq": self.seq,
                "hidden": self.hidden, "lora_rank": self.rank}



MODEL_WORKLOADS = (
    Qwen3Prefill, Qwen3PrefillLong, Qwen3Decode, Qwen3DecodeStatic,
    Qwen3Train, Qwen3TrainBF16,
    MoEBlockTrainBF16, LoRAFinetuneBF16,
    SD15Sample, SD15VAEDecode, SD15Train, DDPMTrain,
    ResNet50Infer, ResNet50InferB1, ResNet50Train, ViTB16Train,
    BertBaseTrain, BertBaseInfer,
)
