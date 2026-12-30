# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for stateless guarded E8M0 weight-scale quantization and config alignment."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from verl.workers.config.engine import QATEngineConfig
from verl.workers.config.rollout import RolloutQuantizationConfig
from verl.workers.qat.compressed_tensors import (
    CompressedTensorsWeightQuantizer,
    SGLangMxfp8WeightQuantizer,
    build_compressed_tensors_config,
    dispatch_rollout_weight_quantizer,
)
from verl.workers.qat.kernel.e8m0 import (
    compute_e8m0_scale_reference,
    mxfp4_quant_dequant_reference,
    validate_e8m0_guard_band,
)


@pytest.mark.parametrize("bad_value", [-1e-6, 1.0, 1.5, float("nan"), float("inf"), -float("inf")])
def test_validate_e8m0_guard_band_rejects_out_of_range(bad_value):
    with pytest.raises(ValueError, match="e8m0_guard_band"):
        validate_e8m0_guard_band(bad_value)


@pytest.mark.parametrize("bad_type", [True, False, "0.001", None])
def test_validate_e8m0_guard_band_rejects_non_real_types(bad_type):
    with pytest.raises(TypeError, match="e8m0_guard_band"):
        validate_e8m0_guard_band(bad_type)


def test_config_dataclasses_validate_e8m0_guard_band():
    r_cfg = RolloutQuantizationConfig(moe="MXFP4", e8m0_guard_band=1e-3)
    q_cfg = QATEngineConfig(enable=True, mode="mxfp4", e8m0_guard_band=1e-3)
    assert r_cfg.e8m0_guard_band == pytest.approx(1e-3)
    assert q_cfg.e8m0_guard_band == pytest.approx(1e-3)

    with pytest.raises(ValueError, match="e8m0_guard_band"):
        RolloutQuantizationConfig(moe="MXFP4", e8m0_guard_band=-0.01)
    with pytest.raises(ValueError, match="e8m0_guard_band"):
        QATEngineConfig(enable=True, mode="mxfp4", e8m0_guard_band=1.0)


def test_compute_e8m0_scale_zero_and_tiny_subnormal_floor():
    amax = torch.tensor([0.0, 1e-45, 6.0 * (2.0**-126), 6.0, 6.003, 6.012], dtype=torch.float32)
    s_default = compute_e8m0_scale_reference(amax, 6.0, min_amax=6.0 * (2.0**-126), e8m0_guard_band=0.0)
    s_guarded = compute_e8m0_scale_reference(amax, 6.0, min_amax=6.0 * (2.0**-126), e8m0_guard_band=1e-3)

    assert torch.equal(
        s_default,
        torch.tensor([2.0**-126, 2.0**-126, 2.0**-126, 1.0, 2.0, 2.0], dtype=torch.float32),
    )
    assert torch.equal(
        s_guarded,
        torch.tensor([2.0**-126, 2.0**-126, 2.0**-126, 1.0, 1.0, 2.0], dtype=torch.float32),
    )


def test_mxfp4_guarded_e8m0_eliminates_cliff_scale_doubling_without_deadzone():
    """Verify guard band suppresses 2x E8M0 scale jumps on MXFP4-snapped cliff weights while keeping sub-ULP updates."""
    gen = torch.Generator(device="cpu").manual_seed(20261230)
    w_raw = torch.randn((128, 128), dtype=torch.float32, generator=gen) * 0.05
    # Snap weights onto the MXFP4 lattice so maxima sit at exact 6 * 2^k boundaries when present
    _, s0_e8m0, w0_mx = mxfp4_quant_dequant_reference(w_raw, e8m0_guard_band=0.0)
    s0 = s0_e8m0.float()

    # Apply a realistic 1e-6 FP32 RL micro-update
    dw = torch.randn((128, 128), dtype=torch.float32, generator=gen) * 1e-6
    w1 = w0_mx + dw

    p_eta0, s1_eta0_e8m0, dq_eta0 = mxfp4_quant_dequant_reference(w1, e8m0_guard_band=0.0)
    p_guard, s1_guard_e8m0, dq_guard = mxfp4_quant_dequant_reference(w1, e8m0_guard_band=1e-3)

    s1_eta0 = s1_eta0_e8m0.float()
    s1_guard = s1_guard_e8m0.float()

    jumps_eta0 = int((s1_eta0 > s0).sum().item())
    jumps_guard = int((s1_guard > s0).sum().item())
    assert jumps_eta0 > 0, "Expected boundary 2x E8M0 scale jumps on MXFP4-snapped weights under standard eta=0"
    assert jumps_guard == 0, (
        f"Expected 1e-3 guard band to suppress all 1e-6 micro-step scale doublings, got {jumps_guard}"
    )

    # Verify eta=0.0 is bit-identical to default call
    p_def, s_def, dq_def = mxfp4_quant_dequant_reference(w1)
    assert torch.equal(p_eta0, p_def)
    assert torch.equal(s1_eta0_e8m0.view(torch.uint8), s_def.view(torch.uint8))
    assert torch.equal(dq_eta0, dq_def)

    # Guarded quantization drastically reduces step-1 quantization shock ||dq - w1||_F vs unguarded scale doubling
    err_eta0 = torch.linalg.norm(dq_eta0 - w1).item()
    err_guard = torch.linalg.norm(dq_guard - w1).item()
    assert err_guard < err_eta0 * 0.25


def test_dispatch_rollout_weight_quantizer_enforces_qat_rollout_guard_band_alignment():
    pytest.importorskip("compressed_tensors")

    model_cfg = SimpleNamespace(
        local_path=None, hf_config=SimpleNamespace(quantization_config=None, model_type="qwen3_moe")
    )
    ce_cfg = SimpleNamespace(backend="naive")

    # Matching guard band across MXFP4 rollout and mxfp4 QAT succeeds and propagates to exporter
    rollout_ok = SimpleNamespace(
        name="vllm",
        checkpoint_engine=ce_cfg,
        quantization=RolloutQuantizationConfig(moe="MXFP4", e8m0_guard_band=1e-3),
    )
    qat_ok = QATEngineConfig(enable=True, mode="mxfp4", e8m0_guard_band=1e-3)
    quantizer = dispatch_rollout_weight_quantizer(model_config=model_cfg, rollout_config=rollout_ok, qat_config=qat_ok)
    assert isinstance(quantizer, CompressedTensorsWeightQuantizer)
    assert quantizer.e8m0_guard_band == pytest.approx(1e-3)

    # SGLang all-MXFP8 wrapper also propagates e8m0_guard_band
    sglang_rollout = SimpleNamespace(
        name="sglang",
        checkpoint_engine=ce_cfg,
        quantization=RolloutQuantizationConfig(linear="MXFP8", moe="MXFP8", e8m0_guard_band=1e-3),
    )
    sglang_quantizer = dispatch_rollout_weight_quantizer(
        model_config=model_cfg,
        rollout_config=sglang_rollout,
        qat_config=QATEngineConfig(enable=True, mode="mxfp8", e8m0_guard_band=1e-3),
    )
    assert isinstance(sglang_quantizer, SGLangMxfp8WeightQuantizer)
    assert sglang_quantizer.compressed_tensors.e8m0_guard_band == pytest.approx(1e-3)

    # Mismatched QAT vs rollout guard band must fail fast to preserve 0-ULP QAT-rollout alignment
    qat_mismatch = QATEngineConfig(enable=True, mode="mxfp4", e8m0_guard_band=0.0)
    with pytest.raises(ValueError, match="must match rollout.quantization.e8m0_guard_band"):
        dispatch_rollout_weight_quantizer(model_config=model_cfg, rollout_config=rollout_ok, qat_config=qat_mismatch)

    # Non-E8M0 rollout preset (FP8_BLOCK uses FP32 scales) rejects nonzero e8m0_guard_band
    rollout_fp8 = SimpleNamespace(
        name="vllm",
        checkpoint_engine=ce_cfg,
        quantization=RolloutQuantizationConfig(moe="FP8_BLOCK", e8m0_guard_band=1e-3),
    )
    with pytest.raises(ValueError, match="requires at least one MXFP4 or MXFP8"):
        dispatch_rollout_weight_quantizer(model_config=model_cfg, rollout_config=rollout_fp8)


def test_compressed_tensors_quantizer_forwards_guard_band_to_kernels():
    pytest.importorskip("compressed_tensors")

    ct_mxfp4 = build_compressed_tensors_config(linear=None, moe="MXFP4", ignore=[], config_file=None)
    q_mxfp4 = CompressedTensorsWeightQuantizer(ct_mxfp4, e8m0_guard_band=1e-3)
    scheme_mxfp4 = q_mxfp4._module_scheme("model.layers.0.mlp.experts.0.gate_proj")
    assert scheme_mxfp4 is not None

    fake_cuda_tensor = SimpleNamespace(device=SimpleNamespace(type="cuda"), dtype=torch.float32, shape=(32, 32), ndim=2)
    dummy_packed = torch.zeros((32, 16), dtype=torch.uint8)
    dummy_scale = torch.zeros((32, 1), dtype=torch.uint8)

    with patch("verl.workers.qat.kernel.fp4.fp4_quant", return_value=(dummy_packed, dummy_scale)) as mock_fp4:
        from verl.workers.qat.compressed_tensors import _compress_weight

        out = _compress_weight(fake_cuda_tensor, scheme_mxfp4, e8m0_guard_band=1e-3)
        mock_fp4.assert_called_once_with(fake_cuda_tensor, e8m0_guard_band=1e-3)
        assert set(out) == {"weight_packed", "weight_scale"}


def test_modelopt_build_quantize_config_attaches_guard_band_only_to_e8m0_weights():
    try:
        from verl.workers.qat.modelopt import build_quantize_config
    except (ImportError, RuntimeError, OSError) as exc:
        pytest.skip(f"modelopt/transformer_engine unavailable on CPU host: {exc}")

    cfg = build_quantize_config("mxfp4_mxfp8", e8m0_guard_band=1e-3)
    weight_guards = []
    input_guards = []
    for entry in cfg["quant_cfg"]:
        qcfg = entry.get("cfg")
        if not qcfg or not entry.get("enable", True):
            continue
        extra = qcfg.get("backend_extra_args") or {}
        if entry["quantizer_name"].endswith("weight_quantizer"):
            weight_guards.append(extra.get("e8m0_guard_band", 0.0))
        elif entry["quantizer_name"].endswith("input_quantizer"):
            input_guards.append(extra.get("e8m0_guard_band", 0.0))

    assert weight_guards and all(g == pytest.approx(1e-3) for g in weight_guards)
    assert input_guards and all(g == 0.0 for g in input_guards)

    with pytest.raises(ValueError, match="supported only for E8M0 weight QAT modes"):
        build_quantize_config("fp8", e8m0_guard_band=1e-3)
