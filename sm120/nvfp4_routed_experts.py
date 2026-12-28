# Overlay for the NemoChonk SM12x image. Derived from nvfp4_routed_experts.py in sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
# (Apache-2.0, see LICENSE-sojufx-patches.txt and NOTICE-sojufx.txt), which is part of the patch nemochonk-sm12x.diff.
# Changes by Primitive, 2026-12-18:
#  * NEMO_TRUNK=bf16 now leaves every text-model linear in BF16 (the original still quantized linears whose name starts with "model.").
#  * NEMO_KEEP_BF16: comma-separated regexes of linear prefixes that stay BF16 under any trunk setting.
#  * NEMO_EXPERT_A16=1: routed experts run with BF16 activations (W4A16_NVFP4), for use with --moe-backend humming.
import os
import json
import re
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferCutlassNvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
    OnlineLinearBase,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter

TEXT_LAYER = re.compile(r"(?:^|\.)language_model\.model\.layers\.(\d+)\.")
CALIBRATION = {}


class CalibratingFp8Linear(Fp8PtpcOnlineLinearMethod):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = self.get_weight_for_quantization(layer)
        if weight.shape[-1] % 32 == 0 and weight.shape[0] % 32 == 0:
            sample = weight[::max(1, weight.shape[0] // 64)][:64].float().contiguous()
            scale = 2688.0 / weight.abs().amax().float().clamp_min(1e-12)
            reconstructed = ref_nvfp4_quant_dequant(sample, scale, 16)
            error = (sample - reconstructed).norm() / sample.norm().clamp_min(1e-12)
            CALIBRATION[self.prefix] = {"weight_error": error.item()}
        super().process_weights_after_loading(layer)

    def apply(self, layer, x, bias=None):
        if self.prefix in CALIBRATION and Path("/tuning/calibrate").exists():
            rows = x.reshape(-1, x.shape[-1]).detach()
            amax = rows.abs().amax().float()
            entry = CALIBRATION[self.prefix]
            previous = entry.get("activation_amax", amax)
            entry["activation_amax"] = torch.maximum(previous, amax)
        return super().apply(layer, x, bias)


def save_calibration():
    if CALIBRATION:
        values = {
            name: {key: float(value) for key, value in entry.items()}
            for name, entry in CALIBRATION.items()
        }
        Path("/tuning/calibration.json").write_text(json.dumps(values, indent=2))


class MistralNvfp4Linear(OnlineLinearBase):
    def __init__(self, activation_amax):
        super().__init__()
        self.activation_amax = activation_amax

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        self.kernel = FlashInferCutlassNvFp4LinearKernel(NvFp4LinearLayerConfig())

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = self.get_weight_for_quantization(layer)
        amax = weight.abs().amax().float()
        packed, scales, weight_scale = _quantize_nvfp4(weight, amax)
        input_scale = torch.tensor(
            max(self.activation_amax, 1e-6) / 2688.0,
            dtype=torch.float32, device=weight.device,
        )
        replace_parameter(layer, "weight", packed)
        replace_parameter(layer, "weight_scale", scales)
        replace_parameter(layer, "input_global_scale_inv", input_scale.reciprocal())
        replace_parameter(layer, "alpha", input_scale * weight_scale)
        self.kernel.process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer, x, bias=None):
        return self.kernel.apply_weights(layer, x, bias)


class MistralNvfp4FusedMoE(ModelOptNvFp4FusedMoE):
    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        # The legacy RoutedExperts loader dispatches scales on `quant_method`.
        for name, kind in (("w13_weight_scale", "block"), ("w2_weight_scale", "block"),
                           ("w13_weight_scale_2", "tensor"), ("w2_weight_scale_2", "tensor"),
                           ("w13_input_scale", "tensor"), ("w2_input_scale", "tensor")):
            param = getattr(layer, name, None)
            if param is not None and getattr(param, "quant_method", None) is None:
                param.quant_method = kind

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        layer.w13_input_scale.data.fill_(1.0)
        layer.w2_input_scale.data.fill_(1.0)
        super().process_weights_after_loading(layer)


class MistralFp8Head(Fp8PtpcOnlineLinearMethod):
    def apply_with_output_dtype(self, layer, hidden_states, bias, dtype):
        logits = self.apply(layer, hidden_states).to(dtype)
        return logits if bias is None else logits + bias.to(dtype)


class MistralNvfp4RoutedExpertsConfig(QuantizationConfig):
    def __init__(self, fp8_trunk: bool = True) -> None:
        super().__init__()
        self.fp8_trunk = fp8_trunk
        self.fp8_head = os.environ.get("NEMO_FP8_HEAD", "1") == "1"
        self.trunk = os.environ.get("NEMO_TRUNK", "fp8" if fp8_trunk else "bf16")
        self.calibrate = os.environ.get("NEMO_CALIBRATE") == "1"
        self.fp4_modules = (
            json.loads(Path("/tuning/fp4-modules.json").read_text())
            if self.trunk == "nvfp4" else {}
        )
        self.expert_config = ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4" if os.environ.get("NEMO_EXPERT_A16") == "1" else "NVFP4",
            is_checkpoint_nvfp4_serialized=True,
        )

    def get_name(self) -> Literal["mistral_nvfp4_routed_experts"]:
        return "mistral_nvfp4_routed_experts"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MistralNvfp4RoutedExpertsConfig":
        return cls(fp8_trunk=config.get("fp8_trunk", True))

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return MistralNvfp4FusedMoE(self.expert_config, layer.moe_config)
        if isinstance(layer, ParallelLMHead):
            return MistralFp8Head() if self.fp8_head else None
        if isinstance(layer, LinearBase):
            keep = os.environ.get("NEMO_KEEP_BF16", "")
            if keep and any(re.search(rx, prefix) for rx in keep.split(",") if rx):
                return UnquantizedLinearMethod()
            if self.trunk != "bf16" and not any(
                part in ("vision_encoder", "vision_language_adapter")
                for part in prefix.split(".")
            ):
                if prefix in self.fp4_modules:
                    return MistralNvfp4Linear(self.fp4_modules[prefix])
                if self.calibrate and TEXT_LAYER.search(prefix) and ".indexer." not in prefix:
                    return CalibratingFp8Linear(prefix)
                return Fp8PtpcOnlineLinearMethod()
            return UnquantizedLinearMethod()
        return None
