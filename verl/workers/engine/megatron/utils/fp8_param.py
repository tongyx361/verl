# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native FP8 Dual-State training utilities for Megatron-Core + Transformer Engine.

In Native FP8 Dual-State mode (``fp8_param=True`` or ``fp8_param_moe_only=True`` with
``DistributedOptimizer`` and ``fp8_param_gather=True``):

1. ``DistributedOptimizer`` owns private ``FP32`` master-weight shards for gradient accumulation.
2. ``self.module`` stores **only** quantized ``Float8BlockwiseQTensor`` (or ``MXFP8Tensor`` /
   ``Float8Tensor``) primary weights with **no BF16 working parameter copy**.
3. ``optimizer.step()`` quantizes updated ``FP32`` master shards **directly into FP8** without
   Transformer Engine's legacy ``master_weight.to(model_weight.dtype)`` BF16 transit cast.
4. Step-0 HF checkpoint loading populates ``DistributedOptimizer`` ``FP32`` master shards directly
   from unquantized HF tensors before syncing ``FP32 -> FP8`` into ``self.module``.
5. CPU parameter offload releases ``_columnwise_data`` transpose caches and offloads out-of-buffer
   ``_rowwise_scale_inv`` tensors to reusable pinned host buffers, restoring them on GPU onload.

Note on Hopper ``blockwise`` vs Blackwell ``mxfp8`` backward quantization:
- On Hopper (SM90), ``blockwise`` FP8 uses ``fp8="e4m3"`` (3-bit mantissa in both forward and backward)
  with continuous ``FP32`` ``1x128`` / ``128x128`` scales (``NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1``,
  ``power_2_scale=False``) because Transformer Engine's ``Float8BlockQuantizer`` uses deterministic RTNE
  without Stochastic Rounding.
- WARNING (Blackwell ``MXFP8BlockScaling``): Transformer Engine 2.20.x's native ``MXFP8BlockScaling``
  uses power-of-2 ``E8M0`` block scales **without** Stochastic Rounding on backward gradients (unlike
  Strict-TML's ``cvt.rs`` Philox Stochastic Rounding). Do NOT assume stock TE ``mxfp8`` backward is
  unbiased when migrating to Blackwell without verifying or enabling Stochastic Rounding.
"""

from __future__ import annotations

import contextlib
import fnmatch
import inspect
import json
import logging
import math
import os
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from verl.utils.distributed.device import (
    get_device_capability,
    get_device_id,
    get_nccl_backend,
    get_torch_device,
    is_cuda_available,
)
from verl.workers.qat.low_precision import (
    bf16_layer_indices,
    bf16_layers_at_start_end,
    hf_config_get,
    num_decoder_layers,
    text_config,
)

logger = logging.getLogger(__name__)

ROUTED_EXPERT_PATTERNS = ("*.mlp.experts.*linear_fc1", "*.mlp.experts.*linear_fc2")
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_MOE_INIT_TLS = threading.local()

_TE_ORIG_QUANTIZE_MASTER_WEIGHTS = None


def is_routed_expert_module(module_path: str) -> bool:
    """Return True when ``module_path`` names a Megatron routed-expert linear module."""
    normalized = module_path if module_path.startswith(".") else f".{module_path}"
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in ROUTED_EXPERT_PATTERNS)


def _num_routed_experts_from_hf_config(hf_config: Any) -> int:
    if hf_config is None:
        return 0
    decoder = text_config(hf_config)
    return int(
        hf_config_get(decoder, "num_experts")
        or hf_config_get(decoder, "n_routed_experts")
        or hf_config_get(decoder, "num_local_experts")
        or 0
    )


def fp8_param_moe_only_enabled(override_transformer_config: Mapping[str, Any] | None) -> bool:
    """Return True when routed-expert-only FP8 primary weights are requested."""
    if not override_transformer_config:
        return False
    return bool(override_transformer_config.get("fp8_param_moe_only", False))


def fp8_param_dual_state_enabled(override_transformer_config: Mapping[str, Any] | None) -> bool:
    """Return True when full or MoE-only native FP8 primary weights are configured."""
    if not override_transformer_config:
        return False
    if not override_transformer_config.get("fp8"):
        return False
    return bool(
        override_transformer_config.get("fp8_param", False) or fp8_param_moe_only_enabled(override_transformer_config)
    )


def patch_te_float8_block_scaling_fp32_scales() -> bool:
    """Mutate already-imported TE ``Float8BlockScaling`` class defaults to continuous FP32 scales.

    In Transformer Engine 2.x, ``Float8BlockScaling`` evaluates ``NVTE_FP8_BLOCK_SCALING_FP32_SCALES``
    once at ``import transformer_engine`` time into both its pydantic/dataclass ``use_f32_scales`` field
    default and three unannotated class-level ``QParams(power_2_scale=not use_f32_scales)`` attributes.
    If a Ray worker imports ``transformer_engine`` before ``os.environ`` is updated, setting ``os.environ``
    alone leaves ``power_2_scale=True`` silently active. Updating the class attributes and rebuilding
    the dataclass schema guarantees all subsequent ``Float8BlockScaling()`` instances use continuous
    FP32 scales (``use_f32_scales=True, power_2_scale=False``).
    """
    try:
        from transformer_engine.common.recipe import Float8BlockScaling, QParams
    except ImportError:
        return False

    Float8BlockScaling.use_f32_scales = True
    pydantic_fields = getattr(Float8BlockScaling, "__pydantic_fields__", None)
    if isinstance(pydantic_fields, dict) and "use_f32_scales" in pydantic_fields:
        pydantic_fields["use_f32_scales"].default = True
    dataclass_fields = getattr(Float8BlockScaling, "__dataclass_fields__", None)
    if isinstance(dataclass_fields, dict) and "use_f32_scales" in dataclass_fields:
        dataclass_fields["use_f32_scales"].default = True

    if getattr(Float8BlockScaling, "__is_pydantic_dataclass__", False):
        try:
            from pydantic.dataclasses import rebuild_dataclass

            rebuild_dataclass(Float8BlockScaling, force=True)
        except Exception:
            pass

    init_fn = getattr(Float8BlockScaling, "__init__", None)
    if callable(init_fn):
        if getattr(init_fn, "__defaults__", None):
            sig = inspect.signature(init_fn)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is not inspect.Parameter.empty
            ]
            defaults = list(init_fn.__defaults__)
            if len(params) == len(defaults):
                for idx, p in enumerate(params):
                    if p.name == "use_f32_scales":
                        defaults[idx] = True
                init_fn.__defaults__ = tuple(defaults)
        if isinstance(getattr(init_fn, "__kwdefaults__", None), dict) and "use_f32_scales" in init_fn.__kwdefaults__:
            init_fn.__kwdefaults__["use_f32_scales"] = True

    fp32_scale_qparams = QParams(power_2_scale=False, amax_epsilon=0.0)
    Float8BlockScaling.fp8_quant_fwd_inp = fp32_scale_qparams
    Float8BlockScaling.fp8_quant_fwd_weight = fp32_scale_qparams
    Float8BlockScaling.fp8_quant_bwd_grad = fp32_scale_qparams
    return True


def ensure_hopper_fp8_blockwise_fp32_scales(override_transformer_config: Mapping[str, Any] | None) -> None:
    """Ensure ``NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1`` and ``power_2_scale=False`` on Hopper (SM90) blockwise FP8."""
    if not override_transformer_config or not override_transformer_config.get("fp8"):
        return
    recipe = str(override_transformer_config.get("fp8_recipe", "") or "").lower()
    if recipe != "blockwise" or not is_cuda_available:
        return
    try:
        major, _minor = get_device_capability()
    except Exception:
        return
    if major == 9:
        cur = os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES")
        if cur is None:
            os.environ["NVTE_FP8_BLOCK_SCALING_FP32_SCALES"] = "1"
        elif cur.strip() in ("0", "false", "False"):
            raise ValueError(
                "Hopper (SM90) blockwise FP8 requires NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1, "
                f"but found NVTE_FP8_BLOCK_SCALING_FP32_SCALES={cur!r}."
            )
        patch_te_float8_block_scaling_fp32_scales()


def disable_megatron_fp8_runtime_jit() -> bool:
    """Disable runtime ``torch._dynamo`` / ``@jit_fuser`` compilation inside FP8 ``MegatronEngine`` workers.

    On NVIDIA Driver 580+ with colocated ``vLLM`` (``CuMemAllocator`` VMM peer mappings across ``TP`` GPUs)
    and ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``, any asynchronous mid-step ``torch._inductor``
    Triton ``cuModuleLoad`` triggered on dynamic ``thd`` sequence lengths (e.g. Megatron's ``@jit_fuser`` on
    ``bias_dropout_add_fused_train``, ``weighted_swiglu``, or ``TopKRouter._apply_expert_bias``, and TE's
    ``lazy_compile`` on ``context_parallel.py`` helpers) can deadlock in ``libcuda.so`` against concurrent
    NCCL P2P/CUMEM collectives and lazy ``cuKernelSetAttribute`` calls on sibling peer GPUs.

    Scoped strictly to the ``MegatronEngine`` actor process (never affecting separate ``vLLM``/``SGLang``
    rollout server processes). Set ``VERL_ENABLE_MEGATRON_FP8_DYNAMO=1`` to opt back into Dynamo JIT.
    """
    if os.environ.get("VERL_ENABLE_MEGATRON_FP8_DYNAMO", "0") == "1":
        return False

    os.environ.setdefault("NVTE_TORCH_COMPILE", "0")
    try:
        from megatron.core import jit as mcore_jit

        mcore_jit.disable_jit_fuser()
    except ImportError:
        pass

    try:
        from megatron.core.transformer.moe.router import TopKRouter

        raw_apply = getattr(TopKRouter._apply_expert_bias, "__wrapped__", None)
        if callable(raw_apply):
            TopKRouter._apply_expert_bias = raw_apply  # type: ignore[method-assign]
    except ImportError:
        pass

    import torch._dynamo

    torch._dynamo.config.disable = True
    return True


def _can_default_cp_comm_type_to_a2a(
    override_transformer_config: Mapping[str, Any],
    hf_config: Any,
    *,
    tensor_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    dynamic_context_parallel: bool = False,
) -> bool:
    """Return True when FP8 Context Parallelism can safely default to Ulysses ``cp_comm_type='a2a'``.

    Transformer Engine's default ``cp_comm_type='p2p'`` (``AttnFuncWithCPAndKVP2P``) launches
    unbatched 2-rank lazy P2P ``isend``/``irecv`` collectives across alternating CUDA streams
    (``[current_stream, cp_stream]``), which can deadlock against DeepEP's persistent intranode
    NVLink barriers during FP8 ``te_checkpoint`` recompute+backward when two ``CP=4`` groups share
    an ``EP=8`` node. ``AttnFuncWithCPAndQKVOA2A`` (``cp_comm_type='a2a'``) executes all NCCL
    communication via single-stream ``all_to_all_single`` on the 4-rank ``cp_group`` and matches
    ``CP=1`` exact causal FlashAttention bit-for-bit, requiring ``num_attention_heads`` and
    ``num_key_value_heads`` to be divisible by ``tp_size * cp_size``.
    """
    if dynamic_context_parallel or int(context_parallel_size) <= 1:
        return False
    if override_transformer_config.get("cp_comm_type") is not None:
        return False
    if override_transformer_config.get("experimental_attention_variant") is not None:
        return False
    if bool(override_transformer_config.get("multi_latent_attention", False)):
        return False
    if hf_config is None:
        return False
    decoder = text_config(hf_config)
    if hf_config_get(decoder, "kv_lora_rank") is not None:
        return False
    num_heads = int(hf_config_get(decoder, "num_attention_heads") or 0)
    num_kv_heads = int(hf_config_get(decoder, "num_key_value_heads") or num_heads or 0)
    tp_cp = max(int(tensor_model_parallel_size), 1) * int(context_parallel_size)
    return num_heads > 0 and num_kv_heads > 0 and (num_heads % tp_cp == 0) and (num_kv_heads % tp_cp == 0)


def ensure_fp8_param_precision_defaults(
    override_transformer_config: dict[str, Any],
    hf_config: Any,
    *,
    tensor_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    dynamic_context_parallel: bool = False,
) -> None:
    """Enforce mature module exemptions and FP32 numerical defaults for FP8 MoE & Native FP8 Dual-State QAT.

    1. For any FP8 MoE configuration, router gating GEMMs and Top-K routing score computation default to
       ``fp32`` (``moe_router_dtype='fp32'``).
    2. For any static-CP FP8 configuration whose Q/KV head counts are divisible by ``tp_size * cp_size``,
       default ``cp_comm_type='a2a'`` (Ulysses single-stream ``all_to_all_single``) when unset to avoid TE
       ``AttnFuncWithCPAndKVP2P`` dual-stream unbatched P2P deadlocks under FP8 activation recomputation.
    3. Under Native FP8 Dual-State QAT, output projection (``output_layer`` / ``lm_head``) and Dot-Product /
       Multi-Head Core Attention must remain exempt from FP8 quantization, ``attention_softmax_in_fp32=True``
       is enforced, and sub-FP32 router dtypes are rejected.
    """
    if not override_transformer_config or not override_transformer_config.get("fp8"):
        return

    has_moe = _num_routed_experts_from_hf_config(hf_config) > 0 or fp8_param_moe_only_enabled(
        override_transformer_config
    )
    if has_moe and override_transformer_config.get("moe_router_dtype") is None:
        override_transformer_config["moe_router_dtype"] = "fp32"

    if _can_default_cp_comm_type_to_a2a(
        override_transformer_config,
        hf_config,
        tensor_model_parallel_size=tensor_model_parallel_size,
        context_parallel_size=context_parallel_size,
        dynamic_context_parallel=dynamic_context_parallel,
    ):
        override_transformer_config["cp_comm_type"] = "a2a"

    if (
        has_moe
        and int(context_parallel_size) > 1
        and str(override_transformer_config.get("moe_token_dispatcher_type", "") or "").lower() == "flex"
        and str(override_transformer_config.get("moe_flex_dispatcher_backend", "") or "").lower() == "deepep"
    ):
        logger.warning(
            "FP8 MoE with context_parallel_size=%d is configured with moe_token_dispatcher_type='flex' "
            "(moe_flex_dispatcher_backend='deepep'). DeepEP's asynchronous comm_stream barrier_block spin-wait "
            "can time out under FP8 te_checkpoint activation recomputation when multiple CP groups share an EP "
            "node; prefer moe_token_dispatcher_type='alltoall'.",
            int(context_parallel_size),
        )

    if not fp8_param_dual_state_enabled(override_transformer_config):
        return

    for forbidden_flag in ("fp8_output_proj", "fp8_dot_product_attention", "fp8_multi_head_attention"):
        if bool(override_transformer_config.get(forbidden_flag, False)):
            raise ValueError(
                f"Native FP8 Dual-State QAT exempts output head and core attention from FP8; "
                f"got override_transformer_config.{forbidden_flag}={override_transformer_config[forbidden_flag]!r}"
            )
        override_transformer_config.setdefault(forbidden_flag, False)

    if override_transformer_config.get("attention_softmax_in_fp32") is False:
        raise ValueError(
            "Native FP8 Dual-State QAT requires attention_softmax_in_fp32=True, got attention_softmax_in_fp32=False"
        )
    override_transformer_config.setdefault("attention_softmax_in_fp32", True)

    if has_moe:
        router_dtype = override_transformer_config.get("moe_router_dtype")
        if str(router_dtype).lower() not in ("fp32", "fp64"):
            raise ValueError(
                "Native FP8 Dual-State QAT requires FP32/FP64 MoE router precision "
                f"(moe_router_dtype='fp32' or 'fp64'), got {router_dtype!r}"
            )

    if (
        str(override_transformer_config.get("fp8_recipe", "") or "").lower() == "blockwise"
        and str(override_transformer_config.get("fp8", "") or "").lower() == "hybrid"
    ):
        logger.warning(
            "blockwise FP8 is configured with fp8='hybrid' (2-bit E5M2 backward gradients). "
            "Prefer fp8='e4m3' under 1x128 FP32 block scaling to retain 3-bit mantissa precision in DGRAD/WGRAD."
        )


def validate_fp8_param_dual_state_compat(
    *,
    fp8_param_dual_state: bool,
    forward_only: bool,
    use_distributed_optimizer: bool,
    use_megatron_fsdp: bool,
    is_layer_wise_optimizer: bool,
    override_ddp_config: dict[str, Any],
    overlap_param_gather_with_optimizer_step: bool = False,
) -> None:
    """Validate optimizer & DDP compatibility invariants for Native FP8 Dual-State QAT."""
    if not fp8_param_dual_state or forward_only:
        return
    if not use_distributed_optimizer:
        raise ValueError(
            "Native FP8 Dual-State QAT requires use_distributed_optimizer=True "
            "(Float16OptimizerWithFloat16Params Apex multi-tensor copy does not support Float8BlockwiseQTensor)."
        )
    if is_layer_wise_optimizer:
        raise ValueError(
            "Native FP8 Dual-State QAT does not support LayerWiseDistributedOptimizer / Muon "
            "(underlying Float16OptimizerWithFloat16Params shards do not support Float8BlockwiseQTensor)."
        )
    if use_megatron_fsdp:
        raise ValueError("Native FP8 Dual-State QAT requires standard Megatron DDP (use_megatron_fsdp=False).")
    if bool(override_ddp_config.get("overlap_param_gather", False)) or bool(overlap_param_gather_with_optimizer_step):
        raise ValueError(
            "Native FP8 Dual-State QAT requires synchronous post-step FP8 all-gather "
            "(override_ddp_config.overlap_param_gather=False and overlap_param_gather_with_optimizer_step=False) "
            "so primary weights and _columnwise_data caches are materialized before CPU offload and rollout export."
        )
    override_ddp_config.setdefault("overlap_param_gather", False)
    override_ddp_config.setdefault("fp8_param_gather", True)


def build_moe_only_fp8_quant_recipe_config(
    *,
    fp8_format: str = "e4m3",
    fp8_recipe: str = "blockwise",
    num_layers: int = 0,
    num_layers_at_start_in_bf16: int = 0,
    num_layers_at_end_in_bf16: int = 0,
) -> dict[str, Any]:
    """Build a Megatron-Core ``RecipeConfig`` dict keeping dense layers in BF16 and routed experts in FP8."""

    def glob(config: str, pattern: str) -> dict[str, Any]:
        return {"config": config, "type": "glob", "pattern": pattern, "enabled": True}

    matchers: dict[str, Any] = {}
    if num_layers > 0 and (num_layers_at_start_in_bf16 > 0 or num_layers_at_end_in_bf16 > 0):
        for index in bf16_layer_indices(num_layers, num_layers_at_start_in_bf16, num_layers_at_end_in_bf16):
            matchers[f"layer_{index}_bf16"] = glob("bf16", f"*.layers.{index}.*")
    matchers["experts_fc1_fp8"] = glob("fp8_expert", ROUTED_EXPERT_PATTERNS[0])
    matchers["experts_fc2_fp8"] = glob("fp8_expert", ROUTED_EXPERT_PATTERNS[1])
    matchers["other_bf16"] = glob("bf16", "*")

    return {
        "configs": {
            "bf16": {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": {},
            },
            "fp8_expert": {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": {
                    "fp8_quantization_recipe": fp8_recipe,
                    "fp8_format": fp8_format,
                    "override_nonquantized_autocast": True,
                    "fp8_param": True,
                },
            },
        },
        "matchers": matchers,
    }


def apply_fp8_param_moe_only_overrides(
    override_transformer_config: dict[str, Any],
    hf_config: Any,
    *,
    pipeline_size: int = 1,
    virtual_pipeline_size: int | None = None,
) -> bool:
    """Transform ``fp8_param_moe_only=True`` into a valid Megatron provider override dictionary.

    Returns True when MoE-only FP8 primary weights were configured.
    """
    moe_only = bool(override_transformer_config.pop("fp8_param_moe_only", False))
    if not moe_only:
        return False

    fp8_mode = override_transformer_config.get("fp8")
    if not fp8_mode:
        raise ValueError("fp8_param_moe_only=True requires override_transformer_config.fp8 (e.g. 'hybrid' or 'e4m3')")
    if override_transformer_config.get("fp8_param"):
        raise ValueError("Set either fp8_param=True (all TE linears) or fp8_param_moe_only=True, not both")
    if override_transformer_config.get("quant_recipe") is not None:
        raise ValueError("fp8_param_moe_only=True constructs override_transformer_config.quant_recipe automatically")

    if _num_routed_experts_from_hf_config(hf_config) <= 0:
        raise ValueError(
            "fp8_param_moe_only=True requires a routed-expert MoE model (expected num_experts / "
            "n_routed_experts / num_local_experts > 0 in hf_config)"
        )

    start_bf16, end_bf16 = bf16_layers_at_start_end(override_transformer_config)
    if (start_bf16 > 0 or end_bf16 > 0) and (pipeline_size != 1 or virtual_pipeline_size not in (None, 1)):
        raise ValueError(
            "Layer carve-out with fp8_param_moe_only requires pipeline_model_parallel_size=1 and no VPP, "
            f"got pp={pipeline_size}, vpp={virtual_pipeline_size}"
        )

    from megatron.core.quantization.quant_config import RecipeConfig

    fp8_recipe = str(override_transformer_config.get("fp8_recipe", "blockwise") or "blockwise")
    # Keep global fp8_param=False on TransformerConfig so dense attention TELinear / LayerNormLinear
    # allocate standard BF16 Parameters, while maybe_moe_only_fp8_param_init enters fp8_model_init
    # selectively for routed-expert modules. Leave moe_router_padding_for_quantization=False by default
    # so TEGroupedMLP uses native exact-zero Fp8Padding instead of _pad_routing_map (which skips
    # Fp8Padding and asserts in cuBLASLt when num_input_tokens < target_tokens_per_expert, and otherwise
    # pollutes 128x1 WGRAD activation block scales with unrelated non-zero tokens).
    override_transformer_config["fp8_param"] = False
    raw_recipe_dict = build_moe_only_fp8_quant_recipe_config(
        fp8_format=str(fp8_mode),
        fp8_recipe=fp8_recipe,
        num_layers=num_decoder_layers(hf_config),
        num_layers_at_start_in_bf16=start_bf16,
        num_layers_at_end_in_bf16=end_bf16,
    )
    recipe_cfg = RecipeConfig.from_config_dict(raw_recipe_dict)
    recipe_cfg._verl_raw_config_dict = raw_recipe_dict  # type: ignore[attr-defined]
    override_transformer_config["quant_recipe"] = recipe_cfg
    return True


@contextlib.contextmanager
def maybe_moe_only_fp8_param_init(provider: Any, *, enabled: bool):
    """Enter ``te.fp8_model_init(enabled=True)`` selectively for non-carved routed-expert TE modules."""
    if not enabled:
        yield
        return

    import transformer_engine.pytorch as te
    from megatron.core.extensions.transformer_engine import TEGroupedLinear, TELinear
    from megatron.core.fp8_utils import get_fp8_recipe
    from megatron.core.transformer.transformer_layer import TransformerLayer

    carved_bf16_layers: frozenset[int] = frozenset()
    if bool(getattr(provider, "first_last_layers_bf16", False)):
        num_layers = int(getattr(provider, "num_layers", 0) or 0)
        start_bf16 = int(getattr(provider, "num_layers_at_start_in_bf16", 0) or 0)
        end_bf16 = int(getattr(provider, "num_layers_at_end_in_bf16", 0) or 0)
        if num_layers > 0 and (start_bf16 > 0 or end_bf16 > 0):
            carved_bf16_layers = frozenset(bf16_layer_indices(num_layers, start_bf16, end_bf16))

    recipe = get_fp8_recipe(provider)
    orig_layer_init = TransformerLayer.__init__
    orig_grouped_init = TEGroupedLinear.__init__
    orig_linear_init = TELinear.__init__

    def _resolve_layer_zero_index(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int | None:
        if "layer_number" in kwargs and kwargs["layer_number"] is not None:
            return int(kwargs["layer_number"]) - 1
        if len(args) >= 3 and isinstance(args[2], int):
            return int(args[2]) - 1
        return None

    def wrapped_layer_init(self, *args, **kwargs):
        layer_idx = _resolve_layer_zero_index(args, kwargs)
        prev_carved = getattr(_MOE_INIT_TLS, "in_carved_bf16_layer", False)
        _MOE_INIT_TLS.in_carved_bf16_layer = bool(layer_idx is not None and layer_idx in carved_bf16_layers)
        try:
            return orig_layer_init(self, *args, **kwargs)
        finally:
            _MOE_INIT_TLS.in_carved_bf16_layer = prev_carved

    def wrapped_grouped_init(self, *args, **kwargs):
        if getattr(_MOE_INIT_TLS, "in_carved_bf16_layer", False):
            return orig_grouped_init(self, *args, **kwargs)
        with te.fp8_model_init(enabled=True, recipe=recipe):
            return orig_grouped_init(self, *args, **kwargs)

    def wrapped_linear_init(self, *args, **kwargs):
        if kwargs.get("is_expert", False) and not getattr(_MOE_INIT_TLS, "in_carved_bf16_layer", False):
            with te.fp8_model_init(enabled=True, recipe=recipe):
                return orig_linear_init(self, *args, **kwargs)
        return orig_linear_init(self, *args, **kwargs)

    TransformerLayer.__init__ = wrapped_layer_init
    TEGroupedLinear.__init__ = wrapped_grouped_init
    TELinear.__init__ = wrapped_linear_init
    try:
        yield
    finally:
        TransformerLayer.__init__ = orig_layer_init
        TEGroupedLinear.__init__ = orig_grouped_init
        TELinear.__init__ = orig_linear_init


def finish_fp8_param_module_init(models: Iterable[torch.nn.Module]) -> None:
    """Re-apply per-module ``quant_recipe`` across every ``GPTModel`` in unwrapped ``models``.

    Mirrors ``real_nvfp4.finish_real_nvfp4_module_init``: ``GPTModel`` calls ``finish_init`` at the end
    of ``__init__``, so re-applying it after Megatron-Bridge post-creation callbacks ensures any rebuilt
    decoder blocks keep their exact per-module FP8/BF16 bindings.
    """
    from megatron.core.models.gpt import GPTModel
    from megatron.core.quantization.utils import get_quant_config_or_none

    for model in models:
        for gpt_model in model.modules():
            if not isinstance(gpt_model, GPTModel):
                continue
            quant_recipe = getattr(getattr(gpt_model, "config", None), "quant_recipe", None)
            if quant_recipe is None:
                continue
            for name, submodule in gpt_model.named_modules():
                if hasattr(submodule, "finish_init"):
                    submodule.finish_init(get_quant_config_or_none(name, quant_recipe))


def _classify_exempt_param_category(param_name: str) -> str | None:
    """Return the always-exempt category name if ``param_name`` must never hold an FP8 tensor."""
    lowered = param_name.lower()
    module_path, _, leaf_name = lowered.rpartition(".")
    if "embedding" in lowered or "word_embeddings" in lowered:
        return "embedding"
    if lowered.startswith("output_layer.") or ".output_layer." in lowered or "lm_head" in lowered:
        return "output_layer"
    if (
        "layernorm" in lowered
        or "rmsnorm" in lowered
        or "layer_norm" in leaf_name
        or module_path.endswith(("_norm", ".norm"))
    ):
        return "norm"
    if ".mlp.router." in f".{lowered}" or lowered.startswith("mlp.router."):
        return "router"
    return None


def attest_fp8_param_dual_state_runtime(
    models: Iterable[torch.nn.Module],
    tf_config: Any,
    hf_config: Any,
    *,
    fp8_param_moe_only: bool,
    optimizer: Any = None,
    ddp_chunks: Iterable[Any] | None = None,
    num_layers_at_start_in_bf16: int = 0,
    num_layers_at_end_in_bf16: int = 0,
) -> dict[str, Any]:
    """Hard-assert module quantization exemptions, FP8 scale precision, and FP32 optimizer/router state."""
    model_list = list(models)
    fp8_mode = getattr(tf_config, "fp8", None)
    fp8_recipe = str(
        getattr(getattr(tf_config, "fp8_recipe", None), "value", getattr(tf_config, "fp8_recipe", None)) or ""
    ).lower()
    if not fp8_mode:
        raise RuntimeError(f"FP8 Dual-State runtime expected active tf_config.fp8, got {fp8_mode!r}")

    for forbidden_flag in ("fp8_output_proj", "fp8_dot_product_attention", "fp8_multi_head_attention"):
        if bool(getattr(tf_config, forbidden_flag, False)):
            raise RuntimeError(f"FP8 Dual-State exemption violated: tf_config.{forbidden_flag}=True")

    if (bool(getattr(tf_config, "bf16", False)) or bool(getattr(tf_config, "fp16", False))) and not bool(
        getattr(tf_config, "attention_softmax_in_fp32", False)
    ):
        raise RuntimeError("FP8 Dual-State requires tf_config.attention_softmax_in_fp32=True")

    has_moe = bool(getattr(tf_config, "num_moe_experts", None) or _num_routed_experts_from_hf_config(hf_config) > 0)
    router_dtype = getattr(tf_config, "moe_router_dtype", None)
    if has_moe and str(router_dtype or "").lower() not in ("fp32", "fp64"):
        raise RuntimeError(
            f"FP8 Dual-State requires MoE router computation in FP32/FP64, got moe_router_dtype={router_dtype!r}"
        )

    total_layers = num_decoder_layers(hf_config) or int(getattr(tf_config, "num_layers", 0) or 0)
    carved: set[int] = set()
    if total_layers > 0 and (num_layers_at_start_in_bf16 > 0 or num_layers_at_end_in_bf16 > 0):
        carved = set(bf16_layer_indices(total_layers, num_layers_at_start_in_bf16, num_layers_at_end_in_bf16))

    fp8_param_count = 0
    exempt_counts = {
        "embedding": 0,
        "output_layer": 0,
        "norm": 0,
        "router": 0,
        "attention": 0,
        "carved_bf16_layer": 0,
        "other_high_precision": 0,
    }
    param_violations: list[str] = []
    scale_violations: list[str] = []

    for model in model_list:
        for param_name, param in model.named_parameters():
            is_fp8 = is_fp8_model_param(param)
            always_exempt = _classify_exempt_param_category(param_name)
            layer_match = _LAYER_INDEX_RE.search(param_name)
            layer_idx = int(layer_match.group(1)) if layer_match is not None else None
            in_carved_layer = layer_idx is not None and layer_idx in carved
            module_path, _, leaf_name = param_name.rpartition(".")
            is_routed_weight = is_routed_expert_module(module_path) and leaf_name.startswith("weight")

            if always_exempt is not None:
                if is_fp8:
                    param_violations.append(f"{param_name} (always-exempt {always_exempt} quantized to FP8)")
                else:
                    exempt_counts[always_exempt] += 1
                continue

            if in_carved_layer:
                if is_fp8:
                    param_violations.append(f"{param_name} (carved BF16 layer {layer_idx} quantized to FP8)")
                else:
                    exempt_counts["carved_bf16_layer"] += 1
                continue

            if fp8_param_moe_only:
                if is_routed_weight:
                    if not is_fp8:
                        param_violations.append(f"{param_name} (expected FP8 routed-expert weight, got {param.dtype})")
                    else:
                        fp8_param_count += 1
                else:
                    if is_fp8:
                        param_violations.append(f"{param_name} (non-expert module quantized under fp8_param_moe_only)")
                    elif "self_attention" in param_name:
                        exempt_counts["attention"] += 1
                    else:
                        exempt_counts["other_high_precision"] += 1
            else:
                if is_fp8:
                    fp8_param_count += 1
                elif "self_attention" in param_name:
                    exempt_counts["attention"] += 1
                else:
                    exempt_counts["other_high_precision"] += 1

            if is_fp8 and fp8_recipe == "blockwise":
                for qtensor in _iter_quantized_tensors(param):
                    for scale_attr in ("_rowwise_scale_inv", "_scale_inv"):
                        scale = getattr(qtensor, scale_attr, None)
                        if isinstance(scale, torch.Tensor) and scale.dtype != torch.float32:
                            scale_violations.append(f"{param_name}.{scale_attr}={scale.dtype}")
                    qzr = getattr(qtensor, "_quantizer", None)
                    if (
                        qzr is not None
                        and os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES") == "1"
                        and bool(getattr(qzr, "force_pow_2_scales", False))
                    ):
                        scale_violations.append(f"{param_name}._quantizer.force_pow_2_scales=True")

    if param_violations:
        raise RuntimeError(
            f"FP8 Dual-State parameter exemption audit failed ({len(param_violations)} violations): "
            f"{param_violations[:8]}"
        )
    if scale_violations:
        raise RuntimeError(
            f"FP8 Dual-State blockwise scale dtype audit failed (expected torch.float32): {scale_violations[:8]}"
        )
    if fp8_param_count == 0:
        raise RuntimeError("FP8 Dual-State attestation found zero FP8 primary weight parameters in model")

    if fp8_param_moe_only:
        recipe_mismatches: list[tuple[str, Any, Any]] = []
        for model in model_list:
            for name, submodule in model.named_modules():
                if not hasattr(submodule, "te_quant_params"):
                    continue
                quant_params = submodule.te_quant_params
                layer_match = _LAYER_INDEX_RE.search(name)
                layer_idx = int(layer_match.group(1)) if layer_match is not None else None
                expect_fp8 = is_routed_expert_module(name) and (layer_idx is None or layer_idx not in carved)
                if quant_params is None:
                    if getattr(getattr(submodule, "config", None), "fp8", None):
                        recipe_mismatches.append((name, "unmatched_global_fp8_autocast", None))
                    continue
                tr = quant_params.training_recipe
                actual_fp8 = getattr(getattr(tr, "fp8_quantization_recipe", None), "value", tr.fp8_quantization_recipe)
                actual_fp4 = getattr(getattr(tr, "fp4_quantization_recipe", None), "value", tr.fp4_quantization_recipe)
                if expect_fp8:
                    if (
                        str(actual_fp8 or "").lower() != fp8_recipe
                        or actual_fp4 is not None
                        or not getattr(tr, "override_nonquantized_autocast", False)
                    ):
                        recipe_mismatches.append((name, actual_fp8, actual_fp4))
                elif actual_fp8 is not None or actual_fp4 is not None:
                    recipe_mismatches.append((name, actual_fp8, actual_fp4))
        if recipe_mismatches:
            raise RuntimeError(
                f"fp8_param_moe_only per-module recipe audit failed on {len(recipe_mismatches)} TE modules: "
                f"{recipe_mismatches[:8]}"
            )

    fp32_master_shard_count = 0
    if optimizer is not None:
        optim_violations: list[str] = []
        for group_idx, group in enumerate(getattr(optimizer, "param_groups", ())):
            for param_idx, master_param in enumerate(group.get("params", ())):
                if not isinstance(master_param, torch.Tensor):
                    continue
                fp32_master_shard_count += 1
                if master_param.dtype != torch.float32:
                    optim_violations.append(f"group[{group_idx}].params[{param_idx}].dtype={master_param.dtype}")
                if master_param.requires_grad or master_param.grad_fn is not None:
                    optim_violations.append(
                        f"group[{group_idx}].params[{param_idx}] non-leaf/requires_grad "
                        f"(requires_grad={master_param.requires_grad}, grad_fn={master_param.grad_fn})"
                    )
        if optim_violations:
            raise RuntimeError(
                f"FP8 Dual-State FP32 master-shard audit failed ({len(optim_violations)} violations): "
                f"{optim_violations[:8]}"
            )

    grad_reduce_in_fp32: bool | None = None
    overlap_param_gather: bool | None = None
    if ddp_chunks is not None:
        for chunk in ddp_chunks:
            ddp_cfg = getattr(chunk, "ddp_config", None)
            if ddp_cfg is not None:
                if hasattr(ddp_cfg, "grad_reduce_in_fp32"):
                    grad_reduce_in_fp32 = bool(ddp_cfg.grad_reduce_in_fp32)
                    if not grad_reduce_in_fp32:
                        raise RuntimeError("FP8 Dual-State requires ddp_config.grad_reduce_in_fp32=True")
                if hasattr(ddp_cfg, "overlap_param_gather"):
                    overlap_param_gather = bool(ddp_cfg.overlap_param_gather)
                    if overlap_param_gather:
                        raise RuntimeError("FP8 Dual-State requires ddp_config.overlap_param_gather=False")

    fp8_block_fp32_scales: bool | None = None
    if fp8_recipe == "blockwise":
        try:
            from transformer_engine.common.recipe import Float8BlockScaling

            probe_recipe = Float8BlockScaling()
            fp8_block_fp32_scales = bool(
                getattr(probe_recipe, "use_f32_scales", False)
                and not probe_recipe.fp8_quant_fwd_inp.power_2_scale
                and not probe_recipe.fp8_quant_fwd_weight.power_2_scale
                and not probe_recipe.fp8_quant_bwd_grad.power_2_scale
            )
            if os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES") == "1" and not fp8_block_fp32_scales:
                raise RuntimeError(
                    "Float8BlockScaling still has power_2_scale=True despite NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1"
                )
        except ImportError:
            pass

    from transformer_engine.pytorch.tensor import utils as te_tensor_utils

    direct_fp32_cast = bool(getattr(te_tensor_utils.quantize_master_weights, "_verl_direct_fp32_patched", False))
    summary = {
        "mode": "moe_fp8_param" if fp8_param_moe_only else "full_fp8_param",
        "fp8_format": str(getattr(fp8_mode, "value", fp8_mode)),
        "fp8_recipe": fp8_recipe,
        "fp8_block_fp32_scales": fp8_block_fp32_scales,
        "fp8_param_count_per_rank": fp8_param_count,
        "exempt_param_counts_per_rank": exempt_counts,
        "carved_bf16_layers": sorted(carved),
        "cp_comm_type": getattr(tf_config, "cp_comm_type", None),
        "moe_token_dispatcher_type": getattr(tf_config, "moe_token_dispatcher_type", None),
        "moe_router_dtype": router_dtype,
        "bias_dropout_fusion": bool(getattr(tf_config, "bias_dropout_fusion", False)),
        "bias_activation_fusion": bool(getattr(tf_config, "bias_activation_fusion", False)),
        "use_te_activation_func": bool(getattr(tf_config, "use_te_activation_func", False)),
        "torch_dynamo_disabled": bool(
            getattr(getattr(torch, "_dynamo", None), "config", None) and torch._dynamo.config.disable
        ),
        "cuda_device_max_connections": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"),
        "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE"),
        "nvte_torch_compile": os.environ.get("NVTE_TORCH_COMPILE"),
        "attention_softmax_in_fp32": bool(getattr(tf_config, "attention_softmax_in_fp32", False)),
        "fp8_dot_product_attention": bool(getattr(tf_config, "fp8_dot_product_attention", False)),
        "fp8_output_proj": bool(getattr(tf_config, "fp8_output_proj", False)),
        "fp32_master_shard_count_per_rank": fp32_master_shard_count,
        "grad_reduce_in_fp32": grad_reduce_in_fp32,
        "overlap_param_gather": overlap_param_gather,
        "direct_fp32_to_fp8_cast": direct_fp32_cast,
    }
    is_rank0 = not (torch.distributed.is_available() and torch.distributed.is_initialized()) or (
        torch.distributed.get_rank() == 0
    )
    if is_rank0:
        msg = f"FP8_DUAL_STATE_ATTESTATION {json.dumps(summary, sort_keys=True)}"
        logger.info(msg)
        print(msg, flush=True)
    return summary


def install_te_direct_fp32_master_cast(*, enabled: bool = True) -> None:
    """Configure Transformer Engine's ``quantize_master_weights`` to quantize directly from FP32 master shards.

    Stock Transformer Engine 2.x casts ``master_weight = master_weight.to(model_weight.dtype)`` (FP32 -> BF16)
    before invoking its quantization kernels for legacy numerical parity with ``fp8_param=False``. When
    ``enabled=True``, FP32 master shards are passed directly into TE's C++ blockwise/current/delayed/MXFP8
    kernels without an intermediate BF16 rounding step. Passing ``enabled=False`` restores stock TE behavior.
    """
    global _TE_ORIG_QUANTIZE_MASTER_WEIGHTS
    from transformer_engine.pytorch.tensor import utils as te_tensor_utils

    if _TE_ORIG_QUANTIZE_MASTER_WEIGHTS is None:
        _TE_ORIG_QUANTIZE_MASTER_WEIGHTS = te_tensor_utils.quantize_master_weights

    if not enabled:
        target_fn = _TE_ORIG_QUANTIZE_MASTER_WEIGHTS
    elif getattr(te_tensor_utils.quantize_master_weights, "_verl_direct_fp32_patched", False):
        return
    else:
        fp32_capable_quantizers = tuple(
            cls
            for cls in (
                getattr(te_tensor_utils, "Float8BlockQuantizer", None),
                getattr(te_tensor_utils, "Float8Quantizer", None),
                getattr(te_tensor_utils, "Float8CurrentScalingQuantizer", None),
                getattr(te_tensor_utils, "MXFP8Quantizer", None),
            )
            if cls is not None
        )

        def direct_fp32_quantize_master_weights(
            model_weights,
            master_weights,
            start_offsets,
            group,
            fsdp_shard_model_weights=None,
            manual_post_all_gather_processing=False,
        ):
            delayed_scaling_params = []
            current_scaling_params = []
            blockwise_scaling_params = []
            mxfp8_scaling_params = []
            nvfp4_params = []
            identity_params = []

            if fsdp_shard_model_weights is None:
                use_fsdp_shard_model_weights = False
                fsdp_shard_model_weights = [None] * len(model_weights)
            else:
                use_fsdp_shard_model_weights = True

            for model_weight, master_weight, start_offset, fsdp_shard_model_weight in zip(
                model_weights, master_weights, start_offsets, fsdp_shard_model_weights, strict=True
            ):
                te_tensor_utils._validate_per_tensor_fp8_fsdp_hopper_policy(model_weight, fsdp_shard_model_weight)
                if isinstance(model_weight, te_tensor_utils.HybridQuantizedTensor):
                    te_tensor_utils._validate_hybrid_partial_master_policy(
                        model_weight, master_weight, start_offset, fsdp_shard_model_weight
                    )

            for model_weight, master_weight, start_offset, fsdp_shard_model_weight in zip(
                model_weights, master_weights, start_offsets, fsdp_shard_model_weights, strict=True
            ):
                if hasattr(model_weight, "clear_high_precision_init_val"):
                    model_weight.clear_high_precision_init_val()

                quantizer = model_weight._get_quantizer()
                if master_weight is not None and not isinstance(quantizer, fp32_capable_quantizers):
                    master_weight = master_weight.to(model_weight.dtype)

                if isinstance(quantizer, te_tensor_utils.NVFP4Quantizer):
                    nvfp4_params.append((model_weight, master_weight, start_offset, fsdp_shard_model_weight))
                elif isinstance(quantizer, te_tensor_utils.Float8Quantizer):
                    delayed_scaling_params.append((model_weight, master_weight, start_offset, fsdp_shard_model_weight))
                elif isinstance(quantizer, te_tensor_utils.Float8CurrentScalingQuantizer):
                    current_scaling_params.append((model_weight, master_weight, start_offset, fsdp_shard_model_weight))
                elif isinstance(quantizer, te_tensor_utils.Float8BlockQuantizer):
                    blockwise_scaling_params.append(
                        (model_weight, master_weight, start_offset, fsdp_shard_model_weight)
                    )
                elif isinstance(quantizer, te_tensor_utils.MXFP8Quantizer):
                    mxfp8_scaling_params.append((model_weight, master_weight, start_offset, fsdp_shard_model_weight))
                elif isinstance(quantizer, te_tensor_utils.IdentityQuantizer):
                    identity_params.append((model_weight, master_weight, start_offset, fsdp_shard_model_weight))
                elif isinstance(quantizer, te_tensor_utils.HybridQuantizer):
                    te_tensor_utils._route_hybrid_to_buckets(
                        model_weight,
                        master_weight,
                        start_offset,
                        fsdp_shard_model_weight,
                        delayed_scaling_params=delayed_scaling_params,
                        current_scaling_params=current_scaling_params,
                        identity_params=identity_params,
                    )
                else:
                    raise ValueError(f"quantize_master_weights for {type(quantizer)} is not supported yet")

            extra_args = [group, use_fsdp_shard_model_weights, manual_post_all_gather_processing]
            if delayed_scaling_params:
                te_tensor_utils._cast_master_weights_to_fp8_delayed_scaling(delayed_scaling_params, *extra_args)
            if current_scaling_params:
                te_tensor_utils._cast_master_weights_to_fp8_current_scaling(current_scaling_params, *extra_args)
            if blockwise_scaling_params:
                te_tensor_utils._cast_master_weights_to_fp8_blockwise_scaling(blockwise_scaling_params, *extra_args)
            if mxfp8_scaling_params:
                te_tensor_utils._cast_master_weights_to_fp8_mxfp8_scaling(mxfp8_scaling_params, *extra_args)
            if nvfp4_params:
                te_tensor_utils._cast_master_weights_to_nvfp4_2d(nvfp4_params, *extra_args)
            if identity_params:
                te_tensor_utils._cast_master_weights_to_identity(identity_params, *extra_args)

        direct_fp32_quantize_master_weights._verl_direct_fp32_patched = True  # type: ignore[attr-defined]
        target_fn = direct_fp32_quantize_master_weights

    te_tensor_utils.quantize_master_weights = target_fn
    te_tensor_utils.cast_master_weights_to_fp8 = target_fn

    try:
        import megatron.core.fp8_utils as mcore_fp8_utils
    except ImportError:
        return
    for attr in ("cast_master_weights_to_fp8", "quantize_master_weights"):
        if hasattr(mcore_fp8_utils, attr):
            setattr(mcore_fp8_utils, attr, target_fn)


class _FP32ParamSpecProxy:
    """Proxy reporting ``dtype=torch.float32`` to Megatron-Bridge ``hf_to_megatron`` scatter helpers.

    Stock Megatron-Bridge 0.6.x ``ColumnParallelMapping``, ``RowParallelMapping``, and ``GatedMLPMapping``
    pass ``target_param.dtype`` (``torch.bfloat16`` even on ``Float8BlockwiseQTensor``) to
    ``scatter_to_tp_ranks``, downcasting ``FP32`` HF checkpoint weights to ``BF16`` before
    ``unquantized_state_dict`` records ``converted_weights``. Wrapping ``get_module_and_param_from_name``
    during ``capture_unquantized=True`` preserves full ``FP32`` across all TP/EP topologies.
    """

    __slots__ = ("_param",)

    def __init__(self, param: Any) -> None:
        self._param = param

    @property
    def dtype(self) -> torch.dtype:
        orig_dtype = getattr(self._param, "dtype", None)
        if isinstance(orig_dtype, torch.dtype) and orig_dtype.is_floating_point:
            return torch.float32
        return orig_dtype

    def __getattr__(self, name: str) -> Any:
        return getattr(self._param, name)


@contextlib.contextmanager
def _preserve_fp32_in_bridge_hf_to_megatron():
    try:
        from megatron.bridge.models.conversion import param_mapping as mb_param_mapping
        from torch.distributed.tensor import DTensor
    except ImportError:
        yield
        return

    orig_fn = getattr(mb_param_mapping, "get_module_and_param_from_name", None)
    if not callable(orig_fn):
        yield
        return

    def wrapped_get_module_and_param(module: Any, param_name: str):
        mod, param = orig_fn(module, param_name)
        if isinstance(param, torch.Tensor) and not isinstance(param, DTensor) and param.is_floating_point():
            return mod, _FP32ParamSpecProxy(param)
        return mod, param

    mb_param_mapping.get_module_and_param_from_name = wrapped_get_module_and_param
    try:
        yield
    finally:
        mb_param_mapping.get_module_and_param_from_name = orig_fn


@torch.no_grad()
def load_hf_weights_capturing_unquantized_cpu_state(
    bridge: Any,
    module: list[torch.nn.Module],
    hf_path: str,
    *,
    allowed_mismatched_params: list[str] | None = None,
    capture_unquantized: bool = False,
) -> dict[str, dict[str, torch.Tensor]] | None:
    """Load HF weights via ``bridge.load_hf_weights`` and optionally capture unquantized tensors on CPU.

    When ``module`` holds quantized FP8 primary weights (``Float8BlockwiseQTensor``), ``bridge.load_hf_weights``
    quantizes each parameter in-place during ``task.param_weight.copy_(converted_weights)``. Enabling
    ``bridge.export_weight_dtype = "fp8"`` during load causes Megatron-Bridge to record the pre-quantization
    ``converted_weights`` dictionary, which we immediately move to CPU and clear from ``bridge`` so
    ``DistributedOptimizer`` can initialize lossless ``FP32`` master shards without extra GPU memory.
    """
    if not capture_unquantized:
        bridge.load_hf_weights(module, hf_path, allowed_mismatched_params=allowed_mismatched_params)
        return None

    prev_export_dtype = getattr(bridge, "export_weight_dtype", None)
    bridge.export_weight_dtype = "fp8"
    raw_sd = None
    try:
        with _preserve_fp32_in_bridge_hf_to_megatron():
            bridge.load_hf_weights(module, hf_path, allowed_mismatched_params=allowed_mismatched_params)
        raw_sd = getattr(bridge, "unquantized_state_dict", None)
        if raw_sd is None:
            return None
        cpu_sd: dict[str, dict[str, torch.Tensor]] = {}
        for chunk_key, chunk_dict in raw_sd.items():
            cpu_sd[chunk_key] = {k: v.detach().to("cpu", copy=True) for k, v in chunk_dict.items()}
        return cpu_sd
    finally:
        bridge.export_weight_dtype = prev_export_dtype
        if hasattr(bridge, "unquantized_state_dict"):
            bridge.unquantized_state_dict = None
        model_bridge = getattr(bridge, "_model_bridge", None)
        if model_bridge is not None and hasattr(model_bridge, "unquantized_state_dict"):
            model_bridge.unquantized_state_dict = None
        if raw_sd is not None:
            del raw_sd
        if is_cuda_available:
            get_torch_device().empty_cache()


@torch.no_grad()
def sync_fp32_master_weights_to_model(
    module: list[torch.nn.Module],
    optimizer: Any,
    *,
    unquantized_state_dict: dict[str, dict[str, torch.Tensor]] | None = None,
) -> None:
    """Optionally reload ``FP32`` master weights from ``unquantized_state_dict``, then quantize-sync to ``module``."""
    if optimizer is None:
        return
    sub_optimizers = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    if unquantized_state_dict is not None:
        if getattr(optimizer, "chained_optimizers", None) and len(module) == 1:
            for sub_opt in sub_optimizers:
                if getattr(sub_opt, "is_stub_optimizer", False):
                    continue
                sub_opt.reload_model_params(state_dict={k: dict(v) for k, v in unquantized_state_dict.items()})
        else:
            optimizer.reload_model_params(state_dict=unquantized_state_dict)

    copied = False
    for sub_opt in sub_optimizers:
        if getattr(sub_opt, "is_stub_optimizer", False):
            continue
        copy_fn = getattr(sub_opt, "_copy_main_params_to_model_params", None)
        if callable(copy_fn):
            copy_fn()
            copied = True
    if copied:
        for chunk in module:
            start_sync = getattr(chunk, "start_param_sync", None)
            if callable(start_sync):
                start_sync(force_sync=True)


def _iter_quantized_tensors(param: torch.Tensor) -> Iterable[torch.Tensor]:
    """Yield ``param`` or its underlying quantized member tensors if ``param`` is a grouped quantized wrapper."""
    try:
        from megatron.core.fp8_utils import is_float8tensor
    except ImportError:
        return ()

    if is_float8tensor(param):
        return (param,)
    get_members = getattr(param, "get_quantized_member_tensors", None)
    if callable(get_members):
        members = get_members()
        if members:
            return tuple(m for m in members if is_float8tensor(m))
    members_attr = getattr(param, "_quantized_member_tensors", None)
    if members_attr:
        return tuple(m for m in members_attr if is_float8tensor(m))
    return ()


def is_fp8_model_param(param: torch.Tensor) -> bool:
    """Return True if ``param`` is (or wraps) a Transformer Engine FP8 quantized tensor."""
    for _ in _iter_quantized_tensors(param):
        return True
    return False


def model_has_fp8_tensors(models: Iterable[torch.nn.Module]) -> bool:
    """Return True if any parameter in ``models`` is a Transformer Engine FP8 quantized tensor."""
    for chunk in models:
        params_fn = getattr(chunk, "parameters", None)
        if not callable(params_fn):
            continue
        for param in params_fn():
            if is_fp8_model_param(param):
                return True
    return False


def _can_safely_resize_untyped_storage(tensor: torch.Tensor) -> bool:
    """Return True when ``tensor`` exclusively owns its non-empty contiguous untyped storage."""
    nbytes = tensor.untyped_storage().size()
    return (
        nbytes > 0
        and nbytes == tensor.numel() * tensor.element_size()
        and tensor.storage_offset() == 0
        and tensor.is_contiguous()
    )


def _offload_storage_tensor_to_pinned_cpu(owner: Any, tensor: torch.Tensor, attr_tag: str) -> None:
    if tensor is None or tensor.device.type == "cpu":
        return
    if not _can_safely_resize_untyped_storage(tensor):
        return
    untyped = tensor.untyped_storage()
    nbytes = untyped.size()
    cpu_attr = f"_verl_cpu_{attr_tag}"
    size_attr = f"_verl_nbytes_{attr_tag}"
    existing = getattr(owner, cpu_attr, None)
    if existing is None:
        existing = torch.empty(tensor.size(), dtype=tensor.dtype, device="cpu", pin_memory=True)
        setattr(owner, cpu_attr, existing)
        setattr(owner, size_attr, nbytes)
    else:
        assert existing.shape == tensor.shape and existing.dtype == tensor.dtype, (
            f"FP8 offload buffer mismatch for {attr_tag}: {existing.shape}/{existing.dtype} "
            f"vs {tensor.shape}/{tensor.dtype}"
        )
    existing.copy_(tensor, non_blocking=False)
    untyped.resize_(0)


def _onload_storage_tensor_from_pinned_cpu(owner: Any, tensor: torch.Tensor, attr_tag: str) -> None:
    if tensor is None:
        return
    cpu_buf = getattr(owner, f"_verl_cpu_{attr_tag}", None)
    nbytes = getattr(owner, f"_verl_nbytes_{attr_tag}", None)
    if cpu_buf is None or nbytes is None:
        return
    if tensor.device.type == "cpu":
        return
    untyped = tensor.untyped_storage()
    if untyped.size() == 0:
        untyped.resize_(nbytes)
        tensor.copy_(cpu_buf, non_blocking=True)


@torch.no_grad()
def offload_fp8_param_aux_to_cpu(model_chunk: torch.nn.Module) -> int:
    """Release FP8 transpose caches and offload out-of-DDP-buffer FP8 data/scale tensors to pinned CPU buffers.

    Must run **after** DDP ``param_data`` buffer offload so DDP-managed ``_rowwise_data`` views already have
    zero-sized storage and are skipped, while standalone ``_rowwise_scale_inv`` (and standalone ``_rowwise_data``
    on non-DDP / frozen / ``fp8_param_gather=False`` parameters) are offloaded cleanly without breaking the
    ``Float8BlockwiseQTensor`` wrapper.
    """
    offloaded = 0
    for param in model_chunk.parameters():
        for qtensor in _iter_quantized_tensors(param):
            update_usage = getattr(qtensor, "update_usage", None)
            if callable(update_usage):
                update_usage(rowwise_usage=True, columnwise_usage=False)
            for scale_attr in ("_rowwise_scale_inv", "_scale_inv"):
                scale_tensor = getattr(qtensor, scale_attr, None)
                if isinstance(scale_tensor, torch.Tensor):
                    _offload_storage_tensor_to_pinned_cpu(qtensor, scale_tensor, scale_attr)
            for data_attr in ("_rowwise_data", "_data"):
                data_tensor = getattr(qtensor, data_attr, None)
                if isinstance(data_tensor, torch.Tensor):
                    _offload_storage_tensor_to_pinned_cpu(qtensor, data_tensor, data_attr)
            offloaded += 1
    return offloaded


@torch.no_grad()
def load_fp8_param_aux_to_gpu(
    model_chunk: torch.nn.Module,
    *,
    rebuild_columnwise: bool = True,
) -> int:
    """Restore offloaded FP8 data/scale tensors to GPU and optionally rebuild columnwise transpose caches."""
    restored_qtensors: list[torch.Tensor] = []
    for param in model_chunk.parameters():
        for qtensor in _iter_quantized_tensors(param):
            for data_attr in ("_rowwise_data", "_data"):
                data_tensor = getattr(qtensor, data_attr, None)
                if isinstance(data_tensor, torch.Tensor):
                    if data_tensor.device.type == "cpu":
                        setattr(qtensor, data_attr, data_tensor.to(get_device_id(), non_blocking=True))
                    else:
                        _onload_storage_tensor_from_pinned_cpu(qtensor, data_tensor, data_attr)
            for scale_attr in ("_rowwise_scale_inv", "_scale_inv"):
                scale_tensor = getattr(qtensor, scale_attr, None)
                if isinstance(scale_tensor, torch.Tensor):
                    if scale_tensor.device.type == "cpu":
                        setattr(qtensor, scale_attr, scale_tensor.to(get_device_id(), non_blocking=True))
                    else:
                        _onload_storage_tensor_from_pinned_cpu(qtensor, scale_tensor, scale_attr)
            restored_qtensors.append(qtensor)

    if rebuild_columnwise and restored_qtensors:
        from megatron.core.fp8_utils import post_all_gather_processing

        post_all_gather_processing(restored_qtensors)
    return len(restored_qtensors)


@torch.no_grad()
def snapshot_fp8_param_aux_to_cpu(model_chunk: torch.nn.Module, *, is_ddp: bool) -> dict[str, dict[str, torch.Tensor]]:
    """Non-destructively snapshot FP8 scale (and non-DDP data) tensors to CPU for ``copy_megatron_model_to_cpu``."""
    snap: dict[str, dict[str, torch.Tensor]] = {}
    attrs = (
        ("_rowwise_scale_inv", "_scale_inv")
        if is_ddp
        else ("_rowwise_data", "_data", "_rowwise_scale_inv", "_scale_inv")
    )
    for name, param in model_chunk.named_parameters():
        for member_idx, qtensor in enumerate(_iter_quantized_tensors(param)):
            entry: dict[str, torch.Tensor] = {}
            for attr in attrs:
                tensor = getattr(qtensor, attr, None)
                if not isinstance(tensor, torch.Tensor):
                    continue
                if tensor.untyped_storage().size() > 0:
                    entry[attr] = tensor.detach().cpu().clone().pin_memory()
                else:
                    cpu_buf = getattr(qtensor, f"_verl_cpu_{attr}", None)
                    if isinstance(cpu_buf, torch.Tensor):
                        entry[attr] = cpu_buf.clone().pin_memory()
            if entry:
                snap[f"{name}#{member_idx}"] = entry
    return snap


@torch.no_grad()
def restore_fp8_param_aux_from_cpu(
    model_chunk: torch.nn.Module, snap: Mapping[str, Mapping[str, torch.Tensor]] | None
) -> None:
    """Restore non-destructive FP8 snapshots captured by :func:`snapshot_fp8_param_aux_to_cpu`."""
    if not snap:
        return
    gpu_qtensors: list[torch.Tensor] = []
    for name, param in model_chunk.named_parameters():
        for member_idx, qtensor in enumerate(_iter_quantized_tensors(param)):
            entry = snap.get(f"{name}#{member_idx}")
            if not entry:
                continue
            on_gpu = False
            for attr, saved in entry.items():
                target = getattr(qtensor, attr, None)
                if not isinstance(target, torch.Tensor):
                    continue
                if target.untyped_storage().size() > 0:
                    target.copy_(saved.to(target.device))
                    on_gpu = target.device.type != "cpu"
                else:
                    cpu_buf = getattr(qtensor, f"_verl_cpu_{attr}", None)
                    if isinstance(cpu_buf, torch.Tensor):
                        cpu_buf.copy_(saved)
            if on_gpu:
                gpu_qtensors.append(qtensor)
    if gpu_qtensors:
        from megatron.core.fp8_utils import post_all_gather_processing

        post_all_gather_processing(gpu_qtensors)


@contextlib.contextmanager
def ensure_detached_fp8_main_param_shards(model_chunks: Iterable[torch.nn.Module]):
    """Work around Megatron-Core ``DistributedOptimizer`` view/autograd bug on ``Float8BlockwiseQTensor``.

    In Megatron-Core 0.19.x (``distrib_optimizer.py``), parameters without ``get_high_precision_init_val``
    initialize ``shard_main_param`` via ``model_param.float().view(-1)[start:end]`` *without* ``.detach()`` or
    ``.clone()``. That both:
    1. Attaches a ``SliceBackward0`` view of TE's custom dequantize ``autograd.Function`` (breaking inplace
       ``optimizer.load_state_dict()`` copies), and
    2. Retains the full unsharded ``4 * model_param.numel()`` FP32 ``UntypedStorage`` on every DP rank
       (a ``DP``x memory leak on multi-DP / multi-EDP runs).

    Providing a temporary lazy ``get_high_precision_init_val`` hook routes ``DistributedOptimizer`` through its
    ``.view(-1)[start:end].clone()`` path one parameter at a time, producing contiguous ``1/DP``-sized leaf
    shards with ``grad_fn=None`` and zero temporary peak bloat.
    """
    from types import MethodType

    patched: list[tuple[torch.Tensor, Any, Any]] = []
    seen: set[int] = set()
    sentinel = object()

    def _lazy_get_hp_val(parameter: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return parameter.detach().float()

    def _lazy_clear_hp_val(parameter: torch.Tensor) -> None:
        parameter.__dict__.pop("get_high_precision_init_val", None)
        parameter.__dict__.pop("clear_high_precision_init_val", None)

    for chunk in model_chunks:
        params_fn = getattr(chunk, "parameters", None)
        if not callable(params_fn):
            continue
        for param in params_fn():
            if id(param) in seen or not is_fp8_model_param(param):
                continue
            seen.add(id(param))
            if getattr(param, "_high_precision_init_val", None) is not None:
                continue
            prev_get = param.__dict__.get("get_high_precision_init_val", sentinel)
            prev_clear = param.__dict__.get("clear_high_precision_init_val", sentinel)
            patched.append((param, prev_get, prev_clear))
            param.get_high_precision_init_val = MethodType(_lazy_get_hp_val, param)  # type: ignore[attr-defined]
            param.clear_high_precision_init_val = MethodType(_lazy_clear_hp_val, param)  # type: ignore[attr-defined]

    try:
        with torch.no_grad():
            yield
    finally:
        for param, prev_get, prev_clear in patched:
            if prev_get is sentinel:
                param.__dict__.pop("get_high_precision_init_val", None)
            else:
                param.__dict__["get_high_precision_init_val"] = prev_get
            if prev_clear is sentinel:
                param.__dict__.pop("clear_high_precision_init_val", None)
            else:
                param.__dict__["clear_high_precision_init_val"] = prev_clear


def can_direct_export_fp8_block_to_rollout(
    quantizer: Any,
    *,
    fp8_param_moe_only: bool,
    tf_config: Any,
) -> bool:
    """Return True when ``self.module``'s ``128x128`` ``Float8BlockwiseQTensor`` weights match ``quantizer``.

    Direct zero-requantization export is eligible when:
    1. ``tf_config.fp8_recipe == "blockwise"`` (128x128 E4M3 blockwise primary weights).
    2. ``quantizer`` is a standard :class:`CompressedTensorsWeightQuantizer` (not ``Fp8ConfigWeightQuantizer``,
       ``NVFP4PerTokenWeightQuantizer``, or ``SGLangMxfp8WeightQuantizer``) targeting ``128x128`` ``FP8_BLOCK``:
       - If ``fp8_param_moe_only=True``: MoE scheme is ``128x128`` ``FP8_BLOCK`` (and linear scheme, if any, is
         quantized from the FP32 master weights emitted for dense BF16 parameters!), with no ``ignore`` entry
         carving out routed experts beyond ``DEFAULT_IGNORE``.
       - If full ``fp8_param=True``: BOTH ``linear`` and ``moe`` (if MoE exists) use ``128x128`` ``FP8_BLOCK``
         with no custom ``ignore`` patterns beyond ``DEFAULT_IGNORE`` (``lm_head``, ``embed_tokens``, ``mlp.gate``),
         because ``linear_qkv`` and ``linear_proj`` are already quantized in ``self.module``.
    """
    if quantizer is None or tf_config is None:
        return False
    fp8_recipe = getattr(getattr(tf_config, "fp8_recipe", None), "value", getattr(tf_config, "fp8_recipe", None))
    if str(fp8_recipe or "").lower() != "blockwise":
        return False
    if bool(getattr(tf_config, "first_last_layers_bf16", False)) and (
        int(getattr(tf_config, "num_layers_at_start_in_bf16", 0) or 0) > 0
        or int(getattr(tf_config, "num_layers_at_end_in_bf16", 0) or 0) > 0
    ):
        return False

    from verl.workers.qat.compressed_tensors import (
        DEFAULT_IGNORE,
        MOE_TARGET,
        CompressedTensorsWeightQuantizer,
        Fp8ConfigWeightQuantizer,
        NVFP4PerTokenWeightQuantizer,
        SGLangMxfp8WeightQuantizer,
        _preset_of,
    )

    if not isinstance(quantizer, CompressedTensorsWeightQuantizer) or isinstance(
        quantizer, Fp8ConfigWeightQuantizer | NVFP4PerTokenWeightQuantizer | SGLangMxfp8WeightQuantizer
    ):
        return False

    extra_ignores = set(quantizer.ignore) - set(DEFAULT_IGNORE)
    if extra_ignores:
        return False

    def _is_128_fp8_block(scheme: Any) -> bool:
        if scheme is None or _preset_of(scheme) != ("FP8_BLOCK", None):
            return False
        block = getattr(getattr(scheme, "weights", None), "block_structure", None)
        return tuple(block or ()) == (128, 128)

    moe_scheme = next((s for s in quantizer.schemes if MOE_TARGET in s.targets), quantizer.linear_scheme)
    has_moe = bool(getattr(tf_config, "num_moe_experts", None))

    if fp8_param_moe_only:
        return has_moe and _is_128_fp8_block(moe_scheme)

    if not _is_128_fp8_block(quantizer.linear_scheme):
        return False
    if has_moe and not _is_128_fp8_block(moe_scheme):
        return False
    # Megatron interleaves [Q_g, K_g, V_g] per GQA group inside linear_qkv.weight; K_g and V_g only align on
    # independent 128-row FP8 scale-block boundaries when head_dim (kv_channels) is a multiple of 128.
    kv_channels = getattr(tf_config, "kv_channels", None)
    if kv_channels is None:
        hidden_size = getattr(tf_config, "hidden_size", None)
        num_heads = getattr(tf_config, "num_attention_heads", None)
        if hidden_size and num_heads:
            kv_channels = int(hidden_size) // int(num_heads)
    if kv_channels is not None and int(kv_channels) % 128 != 0:
        return False
    return True


@torch.no_grad()
def step_megatron_optimizer_if_finite(optimizer: Any) -> tuple[bool, float | None, int | None]:
    """Step a Megatron ``ChainedOptimizer`` / ``MixedPrecisionOptimizer`` with lockstep non-finite grad skip.

    Megatron-Core's ``ChainedOptimizer.step()`` and ``MixedPrecisionOptimizer.step()`` do not skip
    ``step_with_ready_grads()`` when ``grad_norm`` is ``NaN``/``Inf`` under ``bf16=True`` (where
    ``grad_scaler`` is ``None`` and ``NaN > grad_norm_skip_threshold`` evaluates to ``False`` in IEEE-754).
    Intercepting ``step_with_ready_grads()`` and synchronizing a 1-int ``MAX`` flag across ``WORLD`` skips
    ``FusedAdam.step()`` and post-step FP8 ``All-Gather`` in lockstep across all ranks whenever any rank
    observes a non-finite gradient norm, preserving ``FP32`` master shards and ``FP8`` primary weights.
    """
    if not hasattr(optimizer, "step_with_ready_grads"):
        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
        is_finite = grad_norm is not None and math.isfinite(float(grad_norm))
        return bool(update_successful and is_finite), grad_norm, num_zeros_in_grad

    recorded: dict[str, Any] = {"grad_norm": None, "computed": False}
    orig_step_ready = optimizer.step_with_ready_grads
    orig_get_grad_norm = getattr(optimizer, "get_grad_norm", None)
    orig_clip_grad_norm = getattr(optimizer, "clip_grad_norm", None)

    if callable(orig_get_grad_norm):

        def wrapped_get_grad_norm(*args, **kwargs):
            val = orig_get_grad_norm(*args, **kwargs)
            recorded["grad_norm"] = val
            recorded["computed"] = True
            return val

        optimizer.get_grad_norm = wrapped_get_grad_norm

    if callable(orig_clip_grad_norm):

        def wrapped_clip_grad_norm(*args, **kwargs):
            val = orig_clip_grad_norm(*args, **kwargs)
            recorded["grad_norm"] = val
            recorded["computed"] = True
            return val

        optimizer.clip_grad_norm = wrapped_clip_grad_norm

    def guarded_step_with_ready_grads(*args, **kwargs) -> bool:
        if not recorded["computed"] and callable(orig_get_grad_norm):
            recorded["grad_norm"] = orig_get_grad_norm()
            recorded["computed"] = True
        gn = recorded["grad_norm"]
        local_nonfinite = gn is None or not math.isfinite(float(gn))
        group_norms = getattr(optimizer, "grad_norms_by_group", None) or {}
        if any(v is not None and not math.isfinite(float(v)) for v in group_norms.values()):
            local_nonfinite = True

        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            backend = str(torch.distributed.get_backend()).lower()
            accel_backend = str(get_nccl_backend()).lower()
            flag_device: Any = get_device_id() if (is_cuda_available and accel_backend in backend) else "cpu"
            flag = torch.tensor([1 if local_nonfinite else 0], dtype=torch.int32, device=flag_device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            global_nonfinite = bool(flag.item() > 0)
        else:
            global_nonfinite = local_nonfinite

        if global_nonfinite:
            return False
        return orig_step_ready(*args, **kwargs)

    optimizer.step_with_ready_grads = guarded_step_with_ready_grads
    try:
        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
    finally:
        optimizer.step_with_ready_grads = orig_step_ready
        if callable(orig_get_grad_norm):
            optimizer.get_grad_norm = orig_get_grad_norm
        if callable(orig_clip_grad_norm):
            optimizer.clip_grad_norm = orig_clip_grad_norm

    if (
        recorded["computed"]
        and recorded["grad_norm"] is not None
        and not math.isfinite(float(recorded["grad_norm"]))
        and (grad_norm is None or grad_norm == 0.0)
    ):
        grad_norm = recorded["grad_norm"]
    return bool(update_successful), grad_norm, num_zeros_in_grad
