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
"""CPU unit tests for Native FP8 Dual-State configuration, direct rollout export eligibility, and recipe CLI."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from verl.workers.engine.megatron.models.bridge_checkpoint import (
    OptimizerCheckpointSpec,
    _extract_fp8_conversion_config,
    resolve_optimizer_conversion_parallelism,
)
from verl.workers.engine.megatron.utils.fp8_param import (
    apply_fp8_param_moe_only_overrides,
    attest_fp8_param_dual_state_runtime,
    build_moe_only_fp8_quant_recipe_config,
    can_direct_export_fp8_block_to_rollout,
    disable_megatron_fp8_runtime_jit,
    ensure_fp8_param_precision_defaults,
    ensure_hopper_fp8_blockwise_fp32_scales,
    fp8_param_dual_state_enabled,
    fp8_param_moe_only_enabled,
    is_routed_expert_module,
    step_megatron_optimizer_if_finite,
    validate_fp8_param_dual_state_compat,
)
from verl.workers.engine.megatron.utils.master_export import _canonical_world_task_name
from verl.workers.qat.compressed_tensors import CompressedTensorsWeightQuantizer, build_compressed_tensors_config

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_fp8_param_flag_detection():
    assert fp8_param_moe_only_enabled(None) is False
    assert fp8_param_dual_state_enabled({}) is False
    assert fp8_param_dual_state_enabled({"fp8": "hybrid", "fp8_param": False}) is False
    assert fp8_param_dual_state_enabled({"fp8": "hybrid", "fp8_param": True}) is True
    assert fp8_param_moe_only_enabled({"fp8": "hybrid", "fp8_param_moe_only": True}) is True
    assert fp8_param_dual_state_enabled({"fp8": "hybrid", "fp8_param_moe_only": True}) is True


def test_build_moe_only_fp8_quant_recipe_config_with_layer_carveout():
    recipe = build_moe_only_fp8_quant_recipe_config(
        fp8_recipe="blockwise",
        num_layers=8,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=1,
    )
    assert recipe["configs"]["fp8_expert"]["training_recipe"]["fp8_param"] is True
    assert recipe["configs"]["fp8_expert"]["training_recipe"]["fp8_format"] == "e4m3"
    assert recipe["configs"]["fp8_expert"]["training_recipe"]["fp8_quantization_recipe"] == "blockwise"
    matcher_keys = list(recipe["matchers"].keys())
    # Carve-out layers must appear BEFORE routed-expert matchers so carved-out layers stay BF16.
    assert matcher_keys[:2] == ["layer_0_bf16", "layer_7_bf16"]
    assert matcher_keys[2:] == ["experts_fc1_fp8", "experts_fc2_fp8", "other_bf16"]


def test_canonical_world_task_name_normalizes_fp8_expert_scale_suffixes():
    task_ep0 = SimpleNamespace(global_param_name="decoder.layers.3.mlp.experts.linear_fc1.weight0_scale")
    task_ep1 = SimpleNamespace(global_param_name="decoder.layers.3.mlp.experts.linear_fc1.weight16_scale")
    assert _canonical_world_task_name(task_ep0) == "decoder.layers.3.mlp.experts.linear_fc1.weight*_scale"
    assert _canonical_world_task_name(task_ep0) == _canonical_world_task_name(task_ep1)


def test_can_direct_export_fp8_block_to_rollout_matrix():
    tf_moe = SimpleNamespace(fp8_recipe="blockwise", num_moe_experts=128)
    tf_dense = SimpleNamespace(fp8_recipe="blockwise", num_moe_experts=None)
    tf_delayed = SimpleNamespace(fp8_recipe="delayed", num_moe_experts=128)

    q_moe_fp8 = CompressedTensorsWeightQuantizer(
        build_compressed_tensors_config(linear=None, moe="FP8_BLOCK", ignore=(), config_file=None)
    )
    q_full_fp8 = CompressedTensorsWeightQuantizer(
        build_compressed_tensors_config(linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=(), config_file=None)
    )
    q_moe_mxfp4 = CompressedTensorsWeightQuantizer(
        build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=(), config_file=None)
    )
    q_custom_ignore = CompressedTensorsWeightQuantizer(
        build_compressed_tensors_config(
            linear="FP8_BLOCK", moe="FP8_BLOCK", ignore=["lm_head", "re:.*q_proj.*"], config_file=None
        )
    )

    # 1. MoE-only FP8 primary weights match MoE=FP8_BLOCK (both with BF16 dense rollout and FP8_BLOCK dense rollout).
    assert can_direct_export_fp8_block_to_rollout(q_moe_fp8, fp8_param_moe_only=True, tf_config=tf_moe) is True
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=True, tf_config=tf_moe) is True
    assert can_direct_export_fp8_block_to_rollout(q_moe_mxfp4, fp8_param_moe_only=True, tf_config=tf_moe) is False

    # 2. Full FP8 primary weights require linear=FP8_BLOCK (and moe=FP8_BLOCK on MoE models) with no extra ignores.
    assert can_direct_export_fp8_block_to_rollout(q_moe_fp8, fp8_param_moe_only=False, tf_config=tf_moe) is False
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=False, tf_config=tf_moe) is True
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=False, tf_config=tf_dense) is True
    assert can_direct_export_fp8_block_to_rollout(q_custom_ignore, fp8_param_moe_only=False, tf_config=tf_moe) is False
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=False, tf_config=tf_delayed) is False
    tf_hd64 = SimpleNamespace(fp8_recipe="blockwise", num_moe_experts=128, kv_channels=64)
    tf_hd128 = SimpleNamespace(fp8_recipe="blockwise", num_moe_experts=128, kv_channels=128)
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=False, tf_config=tf_hd64) is False
    assert can_direct_export_fp8_block_to_rollout(q_full_fp8, fp8_param_moe_only=False, tf_config=tf_hd128) is True
    assert can_direct_export_fp8_block_to_rollout(q_moe_fp8, fp8_param_moe_only=True, tf_config=tf_hd64) is True

    # 3. BF16 first/last layer carve-outs disable direct FP8 export so carved BF16 layers use FP32 master export.
    tf_carved = SimpleNamespace(
        fp8_recipe="blockwise",
        num_moe_experts=128,
        first_last_layers_bf16=True,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=1,
    )
    assert can_direct_export_fp8_block_to_rollout(q_moe_fp8, fp8_param_moe_only=True, tf_config=tf_carved) is False


def test_extract_fp8_conversion_config_roundtrip():
    moe_recipe = build_moe_only_fp8_quant_recipe_config(fp8_format="hybrid", fp8_recipe="blockwise", num_layers=2)
    extracted_moe = _extract_fp8_conversion_config(
        {
            "fp8": "hybrid",
            "fp8_recipe": "blockwise",
            "fp8_param": False,
            "quant_recipe": moe_recipe,
        }
    )
    assert extracted_moe["fp8"] == "hybrid"
    assert extracted_moe["fp8_recipe"] == "blockwise"
    assert extracted_moe["fp8_param"] is False
    assert extracted_moe["fp8_param_moe_only"] is True
    assert extracted_moe["quant_recipe"] == moe_recipe

    extracted_full = _extract_fp8_conversion_config(
        {"fp8": "FP8Format.hybrid", "fp8_recipe": "FP8Recipe.blockwise", "fp8_param": True}
    )
    assert extracted_full == {
        "fp8": "hybrid",
        "fp8_recipe": "blockwise",
        "fp8_param": True,
        "fp8_param_moe_only": False,
        "quant_recipe": None,
    }


@pytest.mark.parametrize(
    "fp8_mode, expected_tokens",
    [
        ("none", ()),
        (
            "moe_fp8_param",
            (
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8=e4m3",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_recipe=blockwise",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param_moe_only=True",
                "++actor_rollout_ref.actor.megatron.override_ddp_config.fp8_param_gather=True",
            ),
        ),
        (
            "full_fp8_param",
            (
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8=e4m3",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_recipe=blockwise",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param=True",
                "++actor_rollout_ref.actor.megatron.override_ddp_config.fp8_param_gather=True",
            ),
        ),
        (
            "full_fp8_bf16_param",
            (
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8=e4m3",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_recipe=blockwise",
                "++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param=False",
            ),
        ),
    ],
)
def test_score_centering_recipe_actor_fp8_mode_cli(tmp_path: Path, fp8_mode: str, expected_tokens: tuple[str, ...]):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    out_file = tmp_path / "captured_args.txt"
    fake_python = fake_bin / "python3"
    env_out_file = tmp_path / "captured_env.txt"
    fake_python.write_text(
        f"#!/usr/bin/env bash\nprintf 'NVTE_TORCH_COMPILE=%s\\n' \"${{NVTE_TORCH_COMPILE:-UNSET}}\" > {env_out_file}\n"
        f"printf '%s\\n' \"$@\" > {out_file}\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    script = REPO_ROOT / "examples" / "rollout_correction" / "run_qwen3_30b_a3b_score_centering.sh"
    env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "VERL_USE_UV": "0",
        "ACTOR_FP8_MODE": fp8_mode,
    }
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    args = set(out_file.read_text(encoding="utf-8").splitlines())
    for tok in expected_tokens:
        assert tok in args
    assert not any("moe_router_padding_for_quantization=True" in a for a in args)
    if fp8_mode == "none":
        assert not any(".fp8=" in a or ".fp8_param" in a or ".cp_comm_type=" in a for a in args)
        assert not any(".use_te_activation_func=" in a for a in args)
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.bias_dropout_fusion=True" in args
        assert "++actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=True" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=flex" in args
        assert (
            "++actor_rollout_ref.actor.megatron.override_transformer_config.moe_flex_dispatcher_backend=deepep" in args
        )
        assert env_out_file.read_text(encoding="utf-8").strip() == "NVTE_TORCH_COMPILE=UNSET"
    else:
        assert "++actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=False" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.cp_comm_type=a2a" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=False" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.bias_dropout_fusion=False" in args
        assert "++actor_rollout_ref.actor.megatron.override_transformer_config.use_te_activation_func=True" in args
        assert (
            "++actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall" in args
        )
        assert not any(".moe_flex_dispatcher_backend=" in a for a in args)
        assert env_out_file.read_text(encoding="utf-8").strip() == "NVTE_TORCH_COMPILE=0"


def test_ensure_detached_fp8_main_param_shards_lifecycle(monkeypatch):
    import torch

    from verl.workers.engine.megatron.utils import fp8_param as fp8_mod

    mod = torch.nn.Linear(16, 16, bias=False)
    monkeypatch.setattr(fp8_mod, "is_fp8_model_param", lambda p: p is mod.weight)

    with fp8_mod.ensure_detached_fp8_main_param_shards([mod]):
        assert not torch.is_grad_enabled()
        assert hasattr(mod.weight, "get_high_precision_init_val")
        assert hasattr(mod.weight, "clear_high_precision_init_val")
        hp = mod.weight.get_high_precision_init_val()
        assert hp.dtype == torch.float32
        assert not hp.requires_grad
        assert hp.grad_fn is None
        shard = hp.view(-1)[0:64].clone()
        assert shard.untyped_storage().nbytes() == 64 * 4
        mod.weight.clear_high_precision_init_val()
        assert not hasattr(mod.weight, "get_high_precision_init_val")
        assert not hasattr(mod.weight, "clear_high_precision_init_val")

    assert torch.is_grad_enabled()
    assert not hasattr(mod.weight, "get_high_precision_init_val")


def test_default_hf_model_config_path_falls_back_when_hf_subdir_empty(tmp_path: Path):
    from verl.model_merger.base_model_merger import _default_hf_model_config_path

    ckpt_dir = tmp_path / "actor"
    (ckpt_dir / "model" / "huggingface").mkdir(parents=True)
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()
    assert _default_hf_model_config_path("megatron", str(ckpt_dir), str(base_dir)) == str(base_dir)
    (ckpt_dir / "model" / "huggingface" / "config.json").write_text("{}", encoding="utf-8")
    assert _default_hf_model_config_path("megatron", str(ckpt_dir), str(base_dir)) == str(
        ckpt_dir / "model" / "huggingface"
    )


def test_inspect_optimizer_dist_checkpoint_infers_grad_reduce_in_fp32(monkeypatch, tmp_path: Path):
    import sys
    from types import SimpleNamespace

    from verl.workers.engine.megatron.models.bridge_checkpoint import inspect_optimizer_dist_checkpoint

    optim_dir = tmp_path / "optimizer" / "dist_ckpt"
    optim_dir.mkdir(parents=True)
    (optim_dir / ".metadata").write_text("stub", encoding="utf-8")

    fp32_key = (
        "chained_0.optimizer.distributed.dp_group_idx_0.gbuf_idx_0"
        ".dtype_(torch.uint8, torch.float32).bucket_idx_0.param"
    )
    fake_dc = SimpleNamespace(
        load_common_state_dict=lambda _p: {"optimizer": {0: {"param_state_sharding_type": "dp_reshardable"}}},
        load_content_metadata=lambda **_kw: {"distrib_optim_sharding_type": "dp_reshardable"},
        load_tensors_metadata=lambda _p: {fp32_key: {}},
    )
    import megatron.core as mcore

    monkeypatch.setattr(mcore, "dist_checkpointing", fake_dc, raising=False)
    monkeypatch.setitem(sys.modules, "megatron.core.dist_checkpointing", fake_dc)

    spec_fp32_grad = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_fp32_grad.grad_reduce_in_fp32 is True

    bf16_key = (
        "chained_0.optimizer.distributed.dp_group_idx_0.gbuf_idx_0"
        ".dtype_(torch.bfloat16, torch.bfloat16).bucket_idx_0.param"
    )
    fake_dc.load_tensors_metadata = lambda _p: {bf16_key: {}}
    spec_bf16_grad = inspect_optimizer_dist_checkpoint(tmp_path)
    assert spec_bf16_grad.grad_reduce_in_fp32 is False


def test_ensure_fp8_param_precision_defaults_and_moe_contract():
    moe_hf = SimpleNamespace(num_hidden_layers=4, num_experts=8)
    dense_hf = SimpleNamespace(num_hidden_layers=4, num_experts=0)

    cfg: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(cfg, moe_hf)
    assert cfg["moe_router_dtype"] == "fp32"
    assert cfg["attention_softmax_in_fp32"] is True
    assert cfg["fp8_output_proj"] is False
    assert cfg["fp8_dot_product_attention"] is False
    assert cfg["fp8_multi_head_attention"] is False

    # Non-dual-state FP8 MoE (fp8_param=False) must also default moe_router_dtype to fp32.
    bf16_param_fp8_cfg: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param": False}
    ensure_fp8_param_precision_defaults(bf16_param_fp8_cfg, moe_hf)
    assert bf16_param_fp8_cfg["moe_router_dtype"] == "fp32"

    with pytest.raises(ValueError, match="attention_softmax_in_fp32"):
        ensure_fp8_param_precision_defaults(
            {"fp8": "hybrid", "fp8_param_moe_only": True, "attention_softmax_in_fp32": False},
            moe_hf,
        )

    with pytest.raises(ValueError, match="moe_router_dtype"):
        ensure_fp8_param_precision_defaults(
            {"fp8": "hybrid", "fp8_param_moe_only": True, "moe_router_dtype": "bf16"},
            moe_hf,
        )

    for bad_flag in ("fp8_output_proj", "fp8_dot_product_attention", "fp8_multi_head_attention"):
        with pytest.raises(ValueError, match=bad_flag):
            ensure_fp8_param_precision_defaults(
                {"fp8": "hybrid", "fp8_param_moe_only": True, bad_flag: True},
                moe_hf,
            )

    with pytest.raises(ValueError, match="routed-expert MoE model"):
        apply_fp8_param_moe_only_overrides(
            {"fp8": "hybrid", "fp8_recipe": "blockwise", "fp8_param_moe_only": True},
            dense_hf,
        )

    valid_moe_cfg: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    assert apply_fp8_param_moe_only_overrides(valid_moe_cfg, moe_hf) is True
    assert valid_moe_cfg["fp8_param"] is False
    assert "moe_router_padding_for_quantization" not in valid_moe_cfg
    assert "quant_recipe" in valid_moe_cfg


def test_ensure_fp8_param_precision_defaults_cp_comm_type_a2a():
    qwen3_30b_hf = SimpleNamespace(
        num_hidden_layers=48,
        num_experts=128,
        num_attention_heads=32,
        num_key_value_heads=4,
    )
    # Divisible GQA heads (32 % 4 == 0, 4 % 4 == 0) under static CP=4 -> auto-default cp_comm_type="a2a"
    cfg_cp4: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(
        cfg_cp4,
        qwen3_30b_hf,
        tensor_model_parallel_size=1,
        context_parallel_size=4,
    )
    assert cfg_cp4["cp_comm_type"] == "a2a"

    # CP=1 -> leaves cp_comm_type unset
    cfg_cp1: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(
        cfg_cp1,
        qwen3_30b_hf,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
    )
    assert "cp_comm_type" not in cfg_cp1

    # TP=2, CP=4 -> tp*cp=8 > num_key_value_heads=4 (not divisible) -> leaves cp_comm_type unset
    cfg_non_divisible: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(
        cfg_non_divisible,
        qwen3_30b_hf,
        tensor_model_parallel_size=2,
        context_parallel_size=4,
    )
    assert "cp_comm_type" not in cfg_non_divisible

    # Explicit user cp_comm_type="p2p" -> preserved verbatim
    cfg_explicit: dict[str, object] = {
        "fp8": "e4m3",
        "fp8_recipe": "blockwise",
        "fp8_param_moe_only": True,
        "cp_comm_type": "p2p",
    }
    ensure_fp8_param_precision_defaults(
        cfg_explicit,
        qwen3_30b_hf,
        tensor_model_parallel_size=1,
        context_parallel_size=4,
    )
    assert cfg_explicit["cp_comm_type"] == "p2p"

    # Dynamic CP / MLA / experimental attention variants -> never force a2a
    cfg_dcp: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(
        cfg_dcp,
        qwen3_30b_hf,
        tensor_model_parallel_size=1,
        context_parallel_size=4,
        dynamic_context_parallel=True,
    )
    assert "cp_comm_type" not in cfg_dcp

    mla_hf = SimpleNamespace(
        num_hidden_layers=48,
        num_experts=128,
        num_attention_heads=32,
        num_key_value_heads=32,
        kv_lora_rank=512,
    )
    cfg_mla: dict[str, object] = {"fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param_moe_only": True}
    ensure_fp8_param_precision_defaults(
        cfg_mla,
        mla_hf,
        tensor_model_parallel_size=1,
        context_parallel_size=4,
    )
    assert "cp_comm_type" not in cfg_mla


def test_is_routed_expert_module_matching():
    assert is_routed_expert_module("decoder.layers.0.mlp.experts.linear_fc1") is True
    assert is_routed_expert_module("layers.3.mlp.experts.local_experts.0.linear_fc2") is True
    assert is_routed_expert_module("decoder.layers.0.mlp.shared_experts.linear_fc1") is False
    assert is_routed_expert_module("decoder.layers.0.mlp.router") is False
    assert is_routed_expert_module("decoder.layers.0.self_attention.linear_qkv") is False


def test_maybe_moe_only_fp8_param_init_honors_bf16_layer_carveout(monkeypatch):
    import contextlib
    import sys

    from verl.workers.engine.megatron.utils import fp8_param as fp8_mod

    active_fp8_flag = {"enabled": False}

    @contextlib.contextmanager
    def fake_fp8_model_init(*, enabled: bool = True, recipe=None):
        prev = active_fp8_flag["enabled"]
        active_fp8_flag["enabled"] = bool(enabled)
        try:
            yield
        finally:
            active_fp8_flag["enabled"] = prev

    recorded: list[tuple[str, int | None, bool]] = []
    current_layer: dict[str, int | None] = {"num": None}

    class FakeTransformerLayer:
        def __init__(self, config, submodules, layer_number: int = 1):
            current_layer["num"] = layer_number
            FakeTELinear(is_expert=False)
            FakeTEGroupedLinear()
            current_layer["num"] = None

    class FakeTEGroupedLinear:
        def __init__(self):
            recorded.append(("grouped_expert", current_layer["num"], active_fp8_flag["enabled"]))

    class FakeTELinear:
        def __init__(self, *, is_expert: bool = False):
            kind = "seq_expert" if is_expert else "dense_linear"
            recorded.append((kind, current_layer["num"], active_fp8_flag["enabled"]))

    fake_te = SimpleNamespace(fp8_model_init=fake_fp8_model_init)
    monkeypatch.setitem(sys.modules, "transformer_engine", SimpleNamespace(pytorch=fake_te))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", fake_te)
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.extensions.transformer_engine",
        SimpleNamespace(TEGroupedLinear=FakeTEGroupedLinear, TELinear=FakeTELinear),
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.fp8_utils",
        SimpleNamespace(get_fp8_recipe=lambda _p: "dummy_recipe"),
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.transformer.transformer_layer",
        SimpleNamespace(TransformerLayer=FakeTransformerLayer),
    )

    provider = SimpleNamespace(
        first_last_layers_bf16=True,
        num_layers=4,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=1,
    )
    with fp8_mod.maybe_moe_only_fp8_param_init(provider, enabled=True):
        for layer_number in (1, 2, 3, 4):
            FakeTransformerLayer(None, None, layer_number=layer_number)

    # Layer 1 (idx 0) and Layer 4 (idx 3) are carved BF16; Layer 2 & 3 (idx 1, 2) experts enter fp8_model_init!
    assert recorded == [
        ("dense_linear", 1, False),
        ("grouped_expert", 1, False),
        ("dense_linear", 2, False),
        ("grouped_expert", 2, True),
        ("dense_linear", 3, False),
        ("grouped_expert", 3, True),
        ("dense_linear", 4, False),
        ("grouped_expert", 4, False),
    ]


def test_attest_fp8_param_dual_state_runtime_enforces_exemptions(monkeypatch):
    import sys

    import torch

    from verl.workers.engine.megatron.utils import fp8_param as fp8_mod

    class FakeTEModule(torch.nn.Module):
        def __init__(self, *, fp8_recipe=None, override_autocast=False, with_ln=False):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
            if with_ln:
                self.layer_norm_weight = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
            self.te_quant_params = SimpleNamespace(
                training_recipe=SimpleNamespace(
                    fp8_quantization_recipe=fp8_recipe,
                    fp4_quantization_recipe=None,
                    override_nonquantized_autocast=override_autocast,
                )
            )

    class FakeLayer(torch.nn.Module):
        def __init__(self, *, expert_fp8_recipe: str | None):
            super().__init__()
            self.self_attention = torch.nn.Module()
            self.self_attention.linear_qkv = FakeTEModule(fp8_recipe=None, with_ln=True)
            self.self_attention.linear_proj = FakeTEModule(fp8_recipe=None)
            self.pre_mlp_layernorm = torch.nn.LayerNorm(4).to(torch.bfloat16)
            self.mlp = torch.nn.Module()
            self.mlp.router = torch.nn.Linear(4, 2, bias=False).to(torch.bfloat16)
            self.mlp.experts = torch.nn.Module()
            self.mlp.experts.linear_fc1 = FakeTEModule(
                fp8_recipe=expert_fp8_recipe,
                override_autocast=expert_fp8_recipe is not None,
            )
            self.mlp.experts.linear_fc2 = FakeTEModule(
                fp8_recipe=expert_fp8_recipe,
                override_autocast=expert_fp8_recipe is not None,
            )

    model = torch.nn.Module()
    model.embedding = torch.nn.Module()
    model.embedding.word_embeddings = torch.nn.Embedding(16, 4).to(torch.bfloat16)
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList(
        [
            FakeLayer(expert_fp8_recipe=None),  # layer 0 carved BF16
            FakeLayer(expert_fp8_recipe="blockwise"),  # layer 1 FP8 routed experts
        ]
    )
    model.decoder.final_layernorm = torch.nn.LayerNorm(4).to(torch.bfloat16)
    model.output_layer = torch.nn.Linear(4, 16, bias=False).to(torch.bfloat16)

    fp8_params = {
        model.decoder.layers[1].mlp.experts.linear_fc1.weight,
        model.decoder.layers[1].mlp.experts.linear_fc2.weight,
    }
    for p in fp8_params:
        p._rowwise_scale_inv = torch.ones((1, 1), dtype=torch.float32)  # type: ignore[attr-defined]

    monkeypatch.setattr(fp8_mod, "_iter_quantized_tensors", lambda p: (p,) if p in fp8_params else ())
    fake_te_utils = SimpleNamespace(quantize_master_weights=lambda *a, **kw: None)
    fake_te_utils.quantize_master_weights._verl_direct_fp32_patched = True
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.tensor", SimpleNamespace(utils=fake_te_utils))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.tensor.utils", fake_te_utils)

    tf_cfg = SimpleNamespace(
        fp8="hybrid",
        fp8_recipe="blockwise",
        bf16=True,
        fp16=False,
        attention_softmax_in_fp32=True,
        fp8_output_proj=False,
        fp8_dot_product_attention=False,
        fp8_multi_head_attention=False,
        num_moe_experts=2,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        cp_comm_type="a2a",
        bias_dropout_fusion=False,
        bias_activation_fusion=False,
        use_te_activation_func=True,
        num_layers=2,
    )
    hf_cfg = SimpleNamespace(num_hidden_layers=2, num_experts=2)
    master_shard = torch.zeros(32, dtype=torch.float32, requires_grad=False)
    fake_opt = SimpleNamespace(param_groups=[{"params": [master_shard]}])
    fake_ddp = [SimpleNamespace(ddp_config=SimpleNamespace(grad_reduce_in_fp32=True))]

    summary = attest_fp8_param_dual_state_runtime(
        [model],
        tf_cfg,
        hf_cfg,
        fp8_param_moe_only=True,
        optimizer=fake_opt,
        ddp_chunks=fake_ddp,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=0,
    )
    assert summary["fp8_param_count_per_rank"] == 2
    assert summary["exempt_param_counts_per_rank"]["embedding"] == 1
    assert summary["exempt_param_counts_per_rank"]["output_layer"] == 1
    assert summary["exempt_param_counts_per_rank"]["router"] == 2
    assert summary["exempt_param_counts_per_rank"]["attention"] == 2
    assert summary["exempt_param_counts_per_rank"]["carved_bf16_layer"] == 4
    assert summary["moe_router_dtype"] == "fp32"
    assert summary["moe_token_dispatcher_type"] == "alltoall"
    assert summary["cp_comm_type"] == "a2a"
    assert summary["bias_dropout_fusion"] is False
    assert summary["bias_activation_fusion"] is False
    assert summary["use_te_activation_func"] is True
    assert isinstance(summary["torch_dynamo_disabled"], bool)
    assert summary["grad_reduce_in_fp32"] is True
    assert summary["direct_fp32_to_fp8_cast"] is True

    # Leak FP8 onto output_layer -> must fail closed!
    fp8_params.add(model.output_layer.weight)
    with pytest.raises(RuntimeError, match="always-exempt output_layer"):
        attest_fp8_param_dual_state_runtime(
            [model],
            tf_cfg,
            hf_cfg,
            fp8_param_moe_only=True,
            optimizer=fake_opt,
            ddp_chunks=fake_ddp,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=0,
        )
    fp8_params.remove(model.output_layer.weight)

    # BF16 master shard -> must fail closed!
    bad_opt = SimpleNamespace(param_groups=[{"params": [torch.zeros(32, dtype=torch.bfloat16)]}])
    with pytest.raises(RuntimeError, match="master-shard audit failed"):
        attest_fp8_param_dual_state_runtime(
            [model],
            tf_cfg,
            hf_cfg,
            fp8_param_moe_only=True,
            optimizer=bad_opt,
            ddp_chunks=fake_ddp,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=0,
        )


def test_in_place_fused_adam_checkpoint_load_preserves_buffers_without_duplication(monkeypatch):
    import sys

    import torch

    from verl.workers.engine.megatron.utils.checkpoint_manager import _in_place_fused_adam_checkpoint_load

    init_calls = []

    class FakeFusedAdam(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {"lr": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01})
            self.store_param_remainders = False
            self._scales = {}

        def _initialize_state(self, param, state_name, zero_buffer: bool, store_param_remainders: bool = False):
            init_calls.append((id(param), state_name))
            buf = torch.zeros_like(param, dtype=torch.float32) if zero_buffer else torch.empty_like(param)
            self.state[param][state_name] = buf

        def set_scaled_state(self, param, state_name, unscaled_state):
            if state_name not in self.state[param]:
                self._initialize_state(param, state_name, False)
            self.state[param][state_name].copy_(unscaled_state)

        def load_state_dict(self, state_dict):
            raise AssertionError("Stock FusedAdam.load_state_dict should be intercepted during checkpoint load")

    fake_fused_mod = SimpleNamespace(FusedAdam=FakeFusedAdam)
    fake_te_opt = SimpleNamespace(fused_adam=fake_fused_mod)
    fake_te_pt = SimpleNamespace(optimizers=fake_te_opt)
    monkeypatch.setitem(sys.modules, "transformer_engine", SimpleNamespace(pytorch=fake_te_pt))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", fake_te_pt)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.optimizers", fake_te_opt)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.optimizers.fused_adam", fake_fused_mod)

    model_param = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    main_param = torch.nn.Parameter(torch.ones(16, dtype=torch.float32), requires_grad=False)
    inner = FakeFusedAdam([main_param])
    dist_opt = SimpleNamespace(
        optimizer=inner,
        gbuf_ranges=[{torch.float32: [{"param_map": {model_param: {}}}]}],
        model_param_group_index_map={model_param: (0, 0)},
        optimizer_state_keys=("exp_avg", "exp_avg_sq"),
        config=SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False, bf16=True),
    )

    with _in_place_fused_adam_checkpoint_load(dist_opt):
        assert len(inner.state) == 1
        exp_avg_ptr = inner.state[main_param]["exp_avg"].data_ptr()
        exp_avg_sq_ptr = inner.state[main_param]["exp_avg_sq"].data_ptr()
        assert len(init_calls) == 2

        # Simulate DistributedOptimizer.sharded_state_dict(is_loading=True) self-reload: zero extra allocations
        sd1 = inner.state_dict()
        sd1["param_groups"][0]["step"] = 2
        sd1["param_groups"][0]["lr"] = 1e-6
        inner.load_state_dict(sd1)
        assert len(init_calls) == 2
        assert inner.state[main_param]["exp_avg"].data_ptr() == exp_avg_ptr
        assert inner.state[main_param]["exp_avg_sq"].data_ptr() == exp_avg_sq_ptr
        assert inner.param_groups[0]["step"] == 2
        assert inner.param_groups[0]["lr"] == 1e-6

        # Simulate copying loaded tensor values into preallocated buffers without reallocating
        new_m = torch.full((16,), 3.25, dtype=torch.float32)
        new_v = torch.full((16,), 7.50, dtype=torch.float32)
        sd2 = {"param_groups": sd1["param_groups"], "state": {0: {"exp_avg": new_m, "exp_avg_sq": new_v}}}
        inner.load_state_dict(sd2)
        assert len(init_calls) == 2
        assert inner.state[main_param]["exp_avg"].data_ptr() == exp_avg_ptr
        assert inner.state[main_param]["exp_avg_sq"].data_ptr() == exp_avg_sq_ptr
        assert torch.equal(inner.state[main_param]["exp_avg"], new_m)
        assert torch.equal(inner.state[main_param]["exp_avg_sq"], new_v)


def test_ensure_hopper_fp8_blockwise_fp32_scales_patches_imported_te_recipe(monkeypatch):
    """Simulate TE imported when NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0 and verify post-import patching."""
    from transformer_engine.common.recipe import Float8BlockScaling, Format, QParams
    from transformer_engine.pytorch.quantization import RecipeState

    from verl.workers.engine.megatron.utils import fp8_param as fp8_mod

    # Simulate stale pre-import state where TE evaluated use_f32_scales=False (power_2_scale=True).
    monkeypatch.delenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", raising=False)
    Float8BlockScaling.use_f32_scales = False
    if "__pydantic_fields__" in Float8BlockScaling.__dict__:
        Float8BlockScaling.__pydantic_fields__["use_f32_scales"].default = False
    if "__dataclass_fields__" in Float8BlockScaling.__dict__:
        Float8BlockScaling.__dataclass_fields__["use_f32_scales"].default = False
    if getattr(Float8BlockScaling, "__is_pydantic_dataclass__", False):
        from pydantic.dataclasses import rebuild_dataclass

        rebuild_dataclass(Float8BlockScaling, force=True)
    pow2_qp = QParams(power_2_scale=True, amax_epsilon=0.0)
    Float8BlockScaling.fp8_quant_fwd_inp = pow2_qp
    Float8BlockScaling.fp8_quant_fwd_weight = pow2_qp
    Float8BlockScaling.fp8_quant_bwd_grad = pow2_qp

    stale_recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    assert stale_recipe.use_f32_scales is False
    assert stale_recipe.fp8_quant_fwd_inp.power_2_scale is True
    assert stale_recipe.fp8_quant_bwd_grad.power_2_scale is True

    monkeypatch.setattr(fp8_mod, "is_cuda_available", True)
    monkeypatch.setattr(fp8_mod, "get_device_capability", lambda *_a, **_kw: (9, 0))
    ensure_hopper_fp8_blockwise_fp32_scales({"fp8": "e4m3", "fp8_recipe": "blockwise"})

    import os

    assert os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES") == "1"
    patched_recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    assert patched_recipe.use_f32_scales is True
    assert patched_recipe.fp8_quant_fwd_inp.power_2_scale is False
    assert patched_recipe.fp8_quant_fwd_weight.power_2_scale is False
    assert patched_recipe.fp8_quant_bwd_grad.power_2_scale is False

    fwd_q = RecipeState.create(patched_recipe, mode="forward", num_quantizers=1).make_quantizers()[0]
    bwd_q = RecipeState.create(patched_recipe, mode="backward", num_quantizers=1).make_quantizers()[0]
    assert fwd_q.force_pow_2_scales is False
    assert bwd_q.force_pow_2_scales is False
    assert fwd_q.dtype == bwd_q.dtype  # Both forward & backward use E4M3 (3-bit mantissa)


def test_get_ppo_ray_runtime_env_propagates_and_autoinjects_hopper_fp32_scales(monkeypatch):
    from omegaconf import OmegaConf

    from verl.trainer import constants_ppo

    monkeypatch.setattr(constants_ppo, "_major", 9)
    monkeypatch.setattr(constants_ppo, "_is_hopper_or_ampere", True)
    monkeypatch.delenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", raising=False)
    monkeypatch.delenv("NVTE_TORCH_COMPILE", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)

    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "megatron",
                    "megatron": {
                        "tensor_model_parallel_size": 1,
                        "context_parallel_size": 4,
                        "expert_model_parallel_size": 8,
                        "override_transformer_config": {
                            "fp8": "e4m3",
                            "fp8_recipe": "blockwise",
                            "cp_comm_type": "a2a",
                            "moe_token_dispatcher_type": "alltoall",
                        },
                    },
                }
            }
        }
    )
    rt_env = constants_ppo.get_ppo_ray_runtime_env(cfg)
    assert rt_env["env_vars"]["NVTE_FP8_BLOCK_SCALING_FP32_SCALES"] == "1"
    assert rt_env["env_vars"]["NVTE_TORCH_COMPILE"] == "0"
    assert rt_env["env_vars"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert rt_env["env_vars"]["NCCL_CUMEM_ENABLE"] == "0"

    # TP > 1 or p2p CP preserves CUDA_DEVICE_MAX_CONNECTIONS=1; vllm_nccl_m2n does not force NCCL_CUMEM_ENABLE=0.
    cfg_tp2_m2n = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "megatron",
                    "megatron": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 2,
                        "override_transformer_config": {"fp8": "e4m3", "fp8_recipe": "blockwise"},
                    },
                },
                "rollout": {"checkpoint_engine": {"backend": "vllm_nccl_m2n"}},
            }
        }
    )
    rt_env_tp2 = constants_ppo.get_ppo_ray_runtime_env(cfg_tp2_m2n)
    assert rt_env_tp2["env_vars"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert "NCCL_CUMEM_ENABLE" not in rt_env_tp2["env_vars"]

    # Explicit shell env value is also forwarded even when config is None.
    monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
    monkeypatch.setenv("NVTE_TORCH_COMPILE", "1")
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    rt_env_passthrough = constants_ppo.get_ppo_ray_runtime_env(None)
    assert rt_env_passthrough["env_vars"]["NVTE_FP8_BLOCK_SCALING_FP32_SCALES"] == "1"
    assert rt_env_passthrough["env_vars"]["NVTE_TORCH_COMPILE"] == "1"
    assert rt_env_passthrough["env_vars"]["NCCL_CUMEM_ENABLE"] == "1"


def test_validate_fp8_param_dual_state_compat_rejects_unsafe_configs():
    ddp_cfg: dict[str, object] = {}
    validate_fp8_param_dual_state_compat(
        fp8_param_dual_state=True,
        forward_only=False,
        use_distributed_optimizer=True,
        use_megatron_fsdp=False,
        is_layer_wise_optimizer=False,
        override_ddp_config=ddp_cfg,
    )
    assert ddp_cfg == {"overlap_param_gather": False, "fp8_param_gather": True}

    with pytest.raises(ValueError, match="use_distributed_optimizer=True"):
        validate_fp8_param_dual_state_compat(
            fp8_param_dual_state=True,
            forward_only=False,
            use_distributed_optimizer=False,
            use_megatron_fsdp=False,
            is_layer_wise_optimizer=False,
            override_ddp_config={},
        )

    with pytest.raises(ValueError, match="LayerWiseDistributedOptimizer"):
        validate_fp8_param_dual_state_compat(
            fp8_param_dual_state=True,
            forward_only=False,
            use_distributed_optimizer=True,
            use_megatron_fsdp=False,
            is_layer_wise_optimizer=True,
            override_ddp_config={},
        )

    with pytest.raises(ValueError, match="use_megatron_fsdp=False"):
        validate_fp8_param_dual_state_compat(
            fp8_param_dual_state=True,
            forward_only=False,
            use_distributed_optimizer=True,
            use_megatron_fsdp=True,
            is_layer_wise_optimizer=False,
            override_ddp_config={},
        )

    with pytest.raises(ValueError, match="overlap_param_gather=False"):
        validate_fp8_param_dual_state_compat(
            fp8_param_dual_state=True,
            forward_only=False,
            use_distributed_optimizer=True,
            use_megatron_fsdp=False,
            is_layer_wise_optimizer=False,
            override_ddp_config={"overlap_param_gather": True},
        )

    with pytest.raises(ValueError, match="overlap_param_gather_with_optimizer_step=False"):
        validate_fp8_param_dual_state_compat(
            fp8_param_dual_state=True,
            forward_only=False,
            use_distributed_optimizer=True,
            use_megatron_fsdp=False,
            is_layer_wise_optimizer=False,
            override_ddp_config={},
            overlap_param_gather_with_optimizer_step=True,
        )


def test_step_megatron_optimizer_if_finite_and_engine_skip_protection():
    import math

    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    class FakeChainedOpt:
        def __init__(self, norm_val: float | None, found_inf: bool = False):
            self.norm_val = norm_val
            self.found_inf = found_inf
            self.grad_norms_by_group = {}
            self.stepped_inner = 0
            self.zeroed = 0

        def get_grad_norm(self):
            return self.norm_val

        def step_with_ready_grads(self):
            self.stepped_inner += 1
            return True

        def zero_grad(self):
            self.zeroed += 1

        def step(self):
            if self.found_inf:
                return False, None, None
            gn = self.get_grad_norm()
            ok = self.step_with_ready_grads()
            return ok, gn, 0

    # 1. NaN grad_norm must block step_with_ready_grads() and preserve master/overlay state on MegatronEngine.
    nan_opt = FakeChainedOpt(float("nan"))
    stub_engine = MegatronEngine.__new__(MegatronEngine)
    stub_engine.optimizer = nan_opt
    stub_engine.module = []
    stub_engine._optimizer_has_fp32_state = False
    stub_engine._fp32_overlay_hf_path = "/tmp/step0_hf"
    gn_out = stub_engine.optimizer_step()
    assert math.isnan(gn_out)
    assert nan_opt.stepped_inner == 0
    assert nan_opt.zeroed == 1
    assert stub_engine._optimizer_has_fp32_state is False
    assert stub_engine._fp32_overlay_hf_path == "/tmp/step0_hf"
    assert stub_engine._skipped_nonfinite_grad_steps == 1

    # 2. Inf grad_norm and grad_scaler found_inf=True must also skip safely without raising NotImplementedError.
    inf_opt = FakeChainedOpt(float("inf"))
    ok_inf, gn_inf, _ = step_megatron_optimizer_if_finite(inf_opt)
    assert ok_inf is False and math.isinf(gn_inf) and inf_opt.stepped_inner == 0

    scaler_opt = FakeChainedOpt(None, found_inf=True)
    stub_engine.optimizer = scaler_opt
    gn_scaler = stub_engine.optimizer_step()
    assert math.isnan(gn_scaler)
    assert scaler_opt.stepped_inner == 0
    assert stub_engine._skipped_nonfinite_grad_steps == 2

    # 3. Finite grad_norm proceeds through step_with_ready_grads() and marks FP32 master state active.
    good_opt = FakeChainedOpt(0.42)
    stub_engine.optimizer = good_opt
    gn_good = stub_engine.optimizer_step()
    assert gn_good == pytest.approx(0.42)
    assert good_opt.stepped_inner == 1
    assert stub_engine._optimizer_has_fp32_state is True
    assert stub_engine._fp32_overlay_hf_path is None


def test_moe_dispatcher_offload_cleanup_releases_recompute_autograd_edges_and_workspaces():
    import gc
    import weakref

    import torch

    from verl.workers.engine.megatron.utils.megatron_utils import _clear_moe_token_dispatcher_workspaces

    class FakeDeepepManager:
        def __init__(self, config):
            self.config = config
            self.drop_and_pad = False
            self.token_probs = None
            self.token_indices = None
            self.tokens_per_expert = None
            self.dispatched_routing_map = None
            self.reversed_mapping_for_combine = None
            self.pad_offsets = None
            self.dispatched_probs = None
            self.dispatched_indices = None
            self.handle = None

    class FakeMoELayer(torch.nn.Module):
        def __init__(self, comm_mgr):
            super().__init__()
            # Non-nn.Module dispatcher object, matching Megatron's MoEFlexTokenDispatcher
            self.token_dispatcher = SimpleNamespace(
                config=comm_mgr.config,
                _comm_manager=comm_mgr,
                hidden_shape=(32, 1, 16),
                probs=torch.ones(32, 2),
            )

    def _populate_recompute_graph(mgr: FakeDeepepManager):
        detached_input = torch.randn(32, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        detached_input.grad = torch.ones_like(detached_input)
        logits = detached_input.float().view(32, 16) @ torch.randn(16, 8)
        probs = torch.softmax(logits, dim=-1)
        mgr.token_probs, mgr.token_indices = torch.topk(probs, k=2, dim=-1)
        mgr.tokens_per_expert = torch.tensor([16, 16], dtype=torch.int64)
        mgr.dispatched_routing_map = torch.ones((32, 2), dtype=torch.bool)
        mgr.reversed_mapping_for_combine = torch.ones((32, 4), dtype=torch.int32)
        mgr.pad_offsets = torch.zeros((2,), dtype=torch.int64)
        return weakref.ref(detached_input)

    # 1. Standard training offload: _clear_moe_token_dispatcher_workspaces frees token_probs and severs AccumulateGrad.
    cfg_std = SimpleNamespace(cuda_graph_impl="none")
    mgr_std = FakeDeepepManager(cfg_std)
    wref_std = _populate_recompute_graph(mgr_std)
    gc.collect()
    assert wref_std() is not None  # Pinned alive by mgr_std.token_probs.grad_fn -> AccumulateGrad!

    wrapper_std = torch.nn.Sequential(FakeMoELayer(mgr_std))
    cleared_std = _clear_moe_token_dispatcher_workspaces(wrapper_std)
    gc.collect()
    assert cleared_std > 0
    assert mgr_std.token_probs is None
    assert mgr_std.token_indices is None
    assert mgr_std.tokens_per_expert is None
    assert mgr_std.dispatched_routing_map is None
    assert mgr_std.reversed_mapping_for_combine is None
    assert mgr_std.pad_offsets is None
    assert wrapper_std[0].token_dispatcher.probs is None
    assert wref_std() is None  # Recomputed leaf activation + .grad immediately freed on offload!

    # 2. CUDA graph mode: preserves static token_probs buffer pointer while detaching autograd graph edge.
    cfg_cg = SimpleNamespace(cuda_graph_impl="local")
    mgr_cg = FakeDeepepManager(cfg_cg)
    wref_cg = _populate_recompute_graph(mgr_cg)
    orig_ptr = mgr_cg.token_probs.data_ptr()
    wrapper_cg = torch.nn.Sequential(FakeMoELayer(mgr_cg))
    assert _clear_moe_token_dispatcher_workspaces(wrapper_cg) == 1
    gc.collect()
    assert mgr_cg.token_probs is not None
    assert mgr_cg.token_probs.grad_fn is None
    assert mgr_cg.token_probs.data_ptr() == orig_ptr
    assert wref_cg() is None


def test_disable_megatron_fp8_runtime_jit_disables_dynamo_and_unwraps_router(monkeypatch):
    import os
    import sys

    import torch._dynamo

    monkeypatch.setattr(torch._dynamo.config, "disable", False)
    monkeypatch.delenv("NVTE_TORCH_COMPILE", raising=False)

    def raw_apply_expert_bias(self, routing_map, padding_mask=None):
        return ("raw", routing_map)

    def compiled_wrapper(self, routing_map, padding_mask=None):
        return ("compiled", routing_map)

    compiled_wrapper.__wrapped__ = raw_apply_expert_bias  # type: ignore[attr-defined]
    fake_router_cls = type("FakeTopKRouter", (), {"_apply_expert_bias": compiled_wrapper})
    disabled_calls = []
    fake_mcore_jit = SimpleNamespace(disable_jit_fuser=lambda: disabled_calls.append(True))
    monkeypatch.setitem(sys.modules, "megatron.core.jit", fake_mcore_jit)
    monkeypatch.setitem(
        sys.modules, "megatron.core.transformer.moe.router", SimpleNamespace(TopKRouter=fake_router_cls)
    )

    # Opt-out env leaves Dynamo untouched.
    monkeypatch.setenv("VERL_ENABLE_MEGATRON_FP8_DYNAMO", "1")
    assert disable_megatron_fp8_runtime_jit() is False
    assert torch._dynamo.config.disable is False

    # Default FP8 path disables Dynamo, sets NVTE_TORCH_COMPILE=0, and unwraps TopKRouter._apply_expert_bias.
    monkeypatch.delenv("VERL_ENABLE_MEGATRON_FP8_DYNAMO", raising=False)
    assert disable_megatron_fp8_runtime_jit() is True
    assert os.environ.get("NVTE_TORCH_COMPILE") == "0"
    assert torch._dynamo.config.disable is True
    assert fake_router_cls._apply_expert_bias is raw_apply_expert_bias


def test_resolve_optimizer_conversion_parallelism_preserves_use_te_activation_func(tmp_path: Path):
    spec = OptimizerCheckpointSpec(
        optim_dist_path=tmp_path / "optimizer" / "dist_ckpt",
        use_distributed_optimizer=True,
        sharding_type="dp_zero_gather_scatter",
        content_metadata={},
        transformer_config={
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 4,
            "expert_tensor_parallel_size": 1,
            "use_te_activation_func": True,
            "fp8": "e4m3",
            "fp8_recipe": "blockwise",
            "fp8_param": False,
            "quant_recipe": {"configs": {"fp8_expert": {"training_recipe": {"fp8_param": True}}}},
        },
    )
    resolved = resolve_optimizer_conversion_parallelism(spec, world_size=4)
    assert resolved["use_te_activation_func"] is True
    assert resolved["fp8_param_moe_only"] is True


def test_tilelang_lce_kernel_binds_torch_stream_and_avoids_sm90_tma_bwd_and_addmm_tss(monkeypatch):
    import contextlib
    import sys

    import torch

    import verl.workers.kernel.linear_cross_entropy.tilelang.lce_kernel as lce_mod

    entered = []

    class FakeStreamCtx:
        def __enter__(self):
            entered.append("enter")

        def __exit__(self, exc_type, exc, tb):
            entered.append("exit")

    monkeypatch.setitem(sys.modules, "tvm_ffi", SimpleNamespace(use_torch_stream=lambda: FakeStreamCtx()))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())

    with lce_mod._tilelang_torch_stream_context(torch.device("cpu")):
        pass
    assert entered == []

    with lce_mod._tilelang_torch_stream_context(torch.device("cuda", 0)):
        entered.append("body")
    assert entered == ["enter", "body", "exit"]
