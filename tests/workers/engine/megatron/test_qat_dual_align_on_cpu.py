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
"""CPU unit tests for 2x2 QAT dual-end routing, 0-ULP witness receipts, FUSE ckpt safety, and guarded E8M0 scales."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl.trainer import constants_ppo
from verl.utils.qat.dual_align import infer_initial_qat_ipc_version, tensor_sha256
from verl.workers.engine.checkpoint_manager import BaseCheckpointManager
from verl.workers.engine.megatron.utils.qat_dual_align import (
    PROBE_EXPERT_SUBSTR,
    apply_rollout_route_to_exported_params,
    capture_qat_ipc_bucket,
    check_fp8_tile_vs_reference,
    finalize_qat_ipc_receipt,
    maybe_apply_qat_subgrid_unquantized_sd,
    qat_routes_allow_zero_requant_export,
    reference_fp8_tile,
    resolve_qat_routes,
    wrap_qat_sender_witness,
)
from verl.workers.qat.kernel.e8m0 import (
    compute_e8m0_scale_reference,
    mxfp4_quant_dequant_reference,
    validate_e8m0_guard_band,
)


def test_resolve_qat_routes_and_zero_requant_gate(monkeypatch):
    monkeypatch.delenv("VERL_QAT_TRAIN_ROUTE", raising=False)
    monkeypatch.delenv("VERL_QAT_ROLLOUT_ROUTE", raising=False)
    assert resolve_qat_routes(export_fp32_master_weights=True) == ("direct", "direct")
    assert resolve_qat_routes(export_fp32_master_weights=False) == ("round_bf16", "round_bf16")

    for tr, ro, allow in (
        ("direct", "direct", True),
        ("round_bf16", "round_bf16", True),
        ("direct", "round_bf16", False),
        ("round_bf16", "direct", False),
    ):
        monkeypatch.setenv("VERL_QAT_TRAIN_ROUTE", tr)
        monkeypatch.setenv("VERL_QAT_ROLLOUT_ROUTE", ro)
        assert resolve_qat_routes(export_fp32_master_weights=True) == (tr, ro)
        assert qat_routes_allow_zero_requant_export(tr, ro) is allow

    monkeypatch.setenv("VERL_QAT_TRAIN_ROUTE", "invalid")
    with pytest.raises(ValueError, match="VERL_QAT_TRAIN_ROUTE"):
        resolve_qat_routes()


def test_constants_ppo_forwards_verl_qat_env_vars(monkeypatch):
    monkeypatch.setenv("VERL_QAT_TRAIN_ROUTE", "round_bf16")
    monkeypatch.setenv("VERL_QAT_ROLLOUT_ROUTE", "direct")
    monkeypatch.setenv("VERL_QAT_SUBGRID_INIT", "1")
    monkeypatch.setenv("VERL_QAT_EVIDENCE_DIR", "/tmp/qat_ev")
    rt = constants_ppo.get_ppo_ray_runtime_env(None)
    assert rt["env_vars"]["VERL_QAT_TRAIN_ROUTE"] == "round_bf16"
    assert rt["env_vars"]["VERL_QAT_ROLLOUT_ROUTE"] == "direct"
    assert rt["env_vars"]["VERL_QAT_SUBGRID_INIT"] == "1"
    assert rt["env_vars"]["VERL_QAT_EVIDENCE_DIR"] == "/tmp/qat_ev"


def test_subgrid_dithering_preserves_bf16_bits_and_populates_mantissa(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VERL_QAT_SUBGRID_INIT", "1")
    monkeypatch.setenv("VERL_QAT_EVIDENCE_DIR", str(tmp_path))

    base_bf16 = torch.randn(256, 256, dtype=torch.bfloat16)
    base_bf16[0, 0] = 0.0
    base_bf16[0, 1] = -0.0
    expert_fp32 = base_bf16.float().contiguous()
    dense_fp32 = base_bf16.float().contiguous()
    sd = {
        "chunk0": {
            "decoder.layers.0.mlp.experts.linear_fc1.weight0": expert_fp32.clone(),
            "decoder.layers.0.self_attention.linear_qkv.weight": dense_fp32.clone(),
        }
    }
    rec = maybe_apply_qat_subgrid_unquantized_sd(sd)
    assert rec is not None and rec["applied"] == 1
    out_exp = sd["chunk0"]["decoder.layers.0.mlp.experts.linear_fc1.weight0"]
    out_dense = sd["chunk0"]["decoder.layers.0.self_attention.linear_qkv.weight"]

    assert torch.equal(out_dense, dense_fp32)
    assert torch.equal(out_exp.bfloat16().view(torch.int16), base_bf16.view(torch.int16))
    assert (out_exp.view(torch.int32) & 0xFFFF).ne(0).float().mean().item() > 0.98
    assert (tmp_path / "qat-init.json").is_file()


def test_sender_and_ipc_witness_receipts_and_live_alpha(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VERL_QAT_EVIDENCE_DIR", str(tmp_path))

    torch.manual_seed(7)
    w0 = torch.randn(128, 128, dtype=torch.bfloat16).float()
    dw = torch.randn(128, 128, dtype=torch.float32) * 1e-6
    w1 = w0 + dw

    c0_f, s0_f, _ = reference_fp8_tile(w0)
    c1_f, s1_f, _ = reference_fp8_tile(w1)

    engine = SimpleNamespace(bridge=None, optimizer=None)
    stream0 = [
        (f"model.{PROBE_EXPERT_SUBSTR}weight", c0_f.view(torch.float8_e4m3fn)),
        (f"model.{PROBE_EXPERT_SUBSTR}weight_scale", s0_f),
    ]
    emitted0 = list(
        wrap_qat_sender_witness(
            engine,
            stream0,
            train_route="direct",
            rollout_route="direct",
            direct_fp8_block_export=True,
            probe_capture={"master": w0},
        )
    )
    assert len(emitted0) == 2
    r0 = json.loads((tmp_path / "qat-refit-0.json").read_text())
    assert r0["zero_ulp_working_eq_rollout"] is True
    assert r0["master_on_bf16_grid"] is True
    assert r0["master"] == tensor_sha256(w0)

    ipc_sample: dict[str, torch.Tensor] = {}
    capture_qat_ipc_bucket(ipc_sample, emitted0)
    ipc_row = finalize_qat_ipc_receipt(ipc_sample, 0)
    assert ipc_row is not None and ipc_row["wire"] == r0["rollout_wire"]

    stream1 = [
        (f"model.{PROBE_EXPERT_SUBSTR}weight", c1_f.view(torch.float8_e4m3fn)),
        (f"model.{PROBE_EXPERT_SUBSTR}weight_scale", s1_f),
    ]
    list(
        wrap_qat_sender_witness(
            engine,
            stream1,
            train_route="direct",
            rollout_route="direct",
            direct_fp8_block_export=True,
            probe_capture={"master": w1},
        )
    )
    r1 = json.loads((tmp_path / "qat-refit-1.json").read_text())
    assert r1["interval"]["from_version"] == 0 and r1["interval"]["to_version"] == 1
    assert r1["interval"]["bf16_retained"] < 20
    assert r1["interval"]["master_changed"] > 15000

    cap: dict[str, torch.Tensor] = {}
    routed = dict(
        apply_rollout_route_to_exported_params(
            [(f"model.{PROBE_EXPERT_SUBSTR}weight", w1), ("model.lm_head.weight", w1)],
            "round_bf16",
            probe_capture=cap,
        )
    )
    assert torch.equal(cap["master"], w1)
    assert torch.equal(routed[f"model.{PROBE_EXPERT_SUBSTR}weight"], w1.bfloat16().float())
    assert torch.equal(routed["model.lm_head.weight"], w1)


def test_te_vs_pytorch_fp8_tie_tolerance_and_resume_ipc_version(tmp_path: Path):
    ev_dir = tmp_path / "exp/precision"
    ev_dir.mkdir(parents=True)
    assert infer_initial_qat_ipc_version(ev_dir) == 0
    ckpt_dir = tmp_path / "exp/checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("160\n")
    assert infer_initial_qat_ipc_version(ev_dir) == 160

    torch.manual_seed(7)
    w = torch.randn(128, 128, dtype=torch.float32) * 0.02
    w[0, 0] = 0.448
    w[0, 1] = float(np.float32(0.0015625))
    codes_py, scale_py, _ = reference_fp8_tile(w)
    codes_te = codes_py.clone()
    alt = torch.tensor([1.625 if float(codes_py[0, 1].view(torch.float8_e4m3fn)) == 1.5 else 1.5]).to(
        torch.float8_e4m3fn
    )
    codes_te[0, 1] = alt.view(torch.uint8)[0]
    ok_res = check_fp8_tile_vs_reference(codes_te, scale_py, w)
    assert ok_res["code_errors"] == 0 and ok_res["scale_errors"] == 0
    assert ok_res["tie_code_diffs"] == 1

    w_subgrid = w.bfloat16().float() + 3e-5
    codes_wrong_bf16, scale_wrong_bf16, _ = reference_fp8_tile(w_subgrid.bfloat16().float())
    bad_res = check_fp8_tile_vs_reference(codes_wrong_bf16, scale_wrong_bf16, w_subgrid)
    assert (bad_res["code_errors"] > 0) or (bad_res["scale_errors"] > 0)


def test_checkpoint_manager_survives_concurrent_fuse_rmtree_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dummy_mgr = object.__new__(BaseCheckpointManager)
    target = tmp_path / "global_step_80/actor"
    target.mkdir(parents=True)
    (target / "ckpt_contents.json").write_text("{}\n")

    dummy_mgr.remove_previous_save_local_path(str(target))
    assert not target.exists()

    # Second call on already-removed path must be a clean no-op
    dummy_mgr.remove_previous_save_local_path(str(target))

    # Concurrent OSError during rmtree must not crash training
    target.mkdir(parents=True)

    def _racing_rmtree(_path, ignore_errors=False):
        if not ignore_errors:
            raise FileNotFoundError("Simulated FUSE concurrent delete")

    monkeypatch.setattr(shutil, "rmtree", _racing_rmtree)
    dummy_mgr.remove_previous_save_local_path(str(target))


def test_guarded_e8m0_scale_suppresses_mxfp4_cliff_doubling():
    with pytest.raises(ValueError, match="e8m0_guard_band"):
        validate_e8m0_guard_band(-0.1)
    with pytest.raises(TypeError, match="e8m0_guard_band"):
        validate_e8m0_guard_band(True)

    amax = torch.tensor([0.0, 6.0, 6.003, 6.012], dtype=torch.float32)
    s0 = compute_e8m0_scale_reference(amax, 6.0, min_amax=6.0 * (2.0**-126), e8m0_guard_band=0.0)
    sg = compute_e8m0_scale_reference(amax, 6.0, min_amax=6.0 * (2.0**-126), e8m0_guard_band=1e-3)
    assert torch.equal(s0, torch.tensor([2.0**-126, 1.0, 2.0, 2.0], dtype=torch.float32))
    assert torch.equal(sg, torch.tensor([2.0**-126, 1.0, 1.0, 2.0], dtype=torch.float32))

    gen = torch.Generator(device="cpu").manual_seed(20261230)
    w_raw = torch.randn((128, 128), dtype=torch.float32, generator=gen) * 0.05
    _, s_init, w_snapped = mxfp4_quant_dequant_reference(w_raw, e8m0_guard_band=0.0)
    w1 = w_snapped + torch.randn((128, 128), dtype=torch.float32, generator=gen) * 1e-6
    _, s_eta0, _ = mxfp4_quant_dequant_reference(w1, e8m0_guard_band=0.0)
    _, s_guard, _ = mxfp4_quant_dequant_reference(w1, e8m0_guard_band=1e-3)
    assert int((s_eta0.float() > s_init.float()).sum().item()) > 0
    assert int((s_guard.float() > s_init.float()).sum().item()) == 0
