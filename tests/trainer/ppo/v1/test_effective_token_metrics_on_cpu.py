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
"""CPU regression tests for effective (non-padding) token, length, timing, throughput, and dump metrics."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.metric_utils import (
    RolloutMoELoadBalanceMetricsAccumulator,
    compute_effective_token_metrics,
)
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class _StubTrainer(PPOTrainer):
    def on_step_end(self) -> None:
        pass

    def on_sample_end(self) -> None:
        pass


def _jagged_int(rows: list[list[int]]) -> torch.Tensor:
    return torch.nested.nested_tensor([torch.tensor(r, dtype=torch.int64) for r in rows], layout=torch.jagged)


def _jagged_float(rows: list[list[float]]) -> torch.Tensor:
    return torch.nested.nested_tensor([torch.tensor(r, dtype=torch.float32) for r in rows], layout=torch.jagged)


def _make_trainer(
    *,
    prompt_length_cap: int = 512,
    response_length_cap: int = 4096,
    use_critic: bool = False,
    n_gpus: int = 4,
) -> _StubTrainer:
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.use_critic = use_critic
    trainer._rollout_moe_lb_metrics_accumulator = RolloutMoELoadBalanceMetricsAccumulator()
    trainer._get_n_gpus_for_throughput = lambda: n_gpus
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": prompt_length_cap,
                    "response_length": response_length_cap,
                    "moe_load_balance_metrics_interval": 0,
                }
            },
            "data": {
                "max_prompt_length": prompt_length_cap,
                "max_response_length": response_length_cap,
            },
        }
    )
    return trainer


def _build_metric_data(
    prompt_lens: list[int],
    response_masks: list[list[int]],
    scores: list[float],
    num_turns: list[int],
) -> dict[str, Any]:
    # Use token ID 0 throughout to prove lengths come from jagged offsets rather than token-ID heuristics.
    prompts = _jagged_int([[0] * n for n in prompt_lens])
    responses = _jagged_int([[0] * len(m) for m in response_masks])
    masks = _jagged_int(response_masks)
    rm_rows: list[list[float]] = []
    adv_rows: list[list[float]] = []
    for mask_row, score in zip(response_masks, scores, strict=True):
        row = [0.0] * len(mask_row)
        if row:
            row[-1] = score
        rm_rows.append(row)
        adv_rows.append([1.0 if m else 0.0 for m in mask_row])
    td = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "response_mask": masks,
            "rm_scores": _jagged_float(rm_rows),
            "advantages": _jagged_float(adv_rows),
            "returns": _jagged_float(adv_rows),
            "num_turns": torch.tensor(num_turns, dtype=torch.int64),
        },
        batch_size=[len(prompt_lens)],
    )
    return {"data": td, "spec_decode": (None, None, None)}


def test_effective_token_metrics_exclude_synthetic_padding_and_separate_tool_tokens() -> None:
    # Row 0: single-turn real trajectory (prompt=10, response=4, all 4 generated).
    # Row 1: synthetic DP-padding row (prompt=127, response=1, mask=0).
    # Row 2: multi-turn real trajectory (prompt=20, response=6 with 4 generated + 2 tool observation tokens).
    prompts = _jagged_int([[0] * 10, [0] * 127, [0] * 20])
    responses = _jagged_int([[0] * 4, [0] * 1, [0] * 6])
    masks = _jagged_int([[1, 1, 1, 1], [0], [1, 1, 0, 0, 1, 1]])

    counts = compute_effective_token_metrics(prompts, responses, masks, [True, False, True])
    assert counts == {
        "perf/total_prompt_tokens": 30,
        "perf/total_response_tokens": 10,
        "perf/effective_response_tokens": 8,
        "training/non_padding_samples": 2,
        "training/padding_samples": 1,
    }


def test_effective_token_metrics_validate_jagged_shapes() -> None:
    prompts = _jagged_int([[0, 0], [0]])
    responses = _jagged_int([[0, 0], [0]])
    masks = _jagged_int([[1, 1], [1]])

    with pytest.raises(ValueError, match="2D jagged tensors"):
        compute_effective_token_metrics(torch.zeros((2, 2), dtype=torch.int64), responses, masks, [True, True])
    with pytest.raises(ValueError, match="must match responses"):
        compute_effective_token_metrics(prompts, responses, _jagged_int([[1], [1]]), [True, True])
    with pytest.raises(ValueError, match="align with prompt/response rows"):
        compute_effective_token_metrics(prompts, responses, masks, [True])


def test_compute_metrics_excludes_synthetic_padding_from_throughput_timing_and_clip_ratio() -> None:
    # Real prompts have cap=64 (shorter than the 127-token synthetic padding template), while responses
    # have cap=4096 and none hit the ceiling.
    trainer = _make_trainer(prompt_length_cap=64, response_length_cap=4096, n_gpus=2)
    batch = KVBatchMeta(
        partition_id="train",
        keys=["u0_0_0", "pad_0_0", "u1_0_0"],
        tags=[
            {"min_global_steps": 0, "max_global_steps": 0},
            {"is_padding": True, "min_global_steps": 0, "max_global_steps": 0},
            {"min_global_steps": 0, "max_global_steps": 0},
        ],
    )
    # Row 0 hits the 64-token prompt cap; Row 1 is 127-token synthetic padding; Row 2 is multi-turn (4 gen + 2 tool).
    metric_data = _build_metric_data(
        prompt_lens=[64, 127, 36],
        response_masks=[[1, 1, 1, 1], [0], [1, 1, 0, 0, 1, 1]],
        scores=[1.0, 0.0, 0.5],
        num_turns=[1, 0, 2],
    )
    metrics: dict[str, Any] = {}
    timing_raw = {"step": 2.0, "gen": 0.8, "update_actor": 1.1}

    trainer._compute_metrics(batch, metric_data, metrics, timing_raw, global_steps=1, epoch=0)

    # Real sequence tokens = (64 + 4) + (36 + 6) = 110 (the 128 synthetic tokens are excluded).
    assert metrics["perf/total_num_tokens"] == 110
    assert metrics["perf/total_prompt_tokens"] == 100
    assert metrics["perf/total_response_tokens"] == 10
    assert metrics["perf/effective_response_tokens"] == 8
    assert metrics["training/non_padding_samples"] == 2
    assert metrics["training/padding_samples"] == 1
    assert metrics["perf/throughput"] == pytest.approx(110 / (2.0 * 2))

    # gen latency normalizes over the 8 LLM-generated tokens; update_actor normalizes over 110 real sequence tokens.
    assert metrics["timing_per_token_ms/gen"] == pytest.approx(0.8 * 1000 / 8)
    assert metrics["timing_per_token_ms/update_actor"] == pytest.approx(1.1 * 1000 / 110)

    # Configured caps (64 and 4096) govern clip_ratio rather than the jagged batch width (127 and 6).
    assert metrics["prompt_length/clip_ratio"] == pytest.approx(0.5)
    assert metrics["response_length/clip_ratio"] == pytest.approx(0.0)
    assert metrics["response_length_non_aborted/clip_ratio"] == pytest.approx(0.0)
    assert metrics["response_length/mean"] == pytest.approx(5.0)
    assert metrics["effective_response_length/mean"] == pytest.approx(4.0)
    assert metrics["training/num_turns/mean"] == pytest.approx(1.5)


def test_compute_metrics_handles_all_padding_batch_without_crashing_or_reporting_filler() -> None:
    trainer = _make_trainer(prompt_length_cap=64, response_length_cap=512, n_gpus=1)
    batch = KVBatchMeta(
        partition_id="train",
        keys=["pad_0_0", "pad_1_0"],
        tags=[
            {"is_padding": True, "min_global_steps": 0, "max_global_steps": 0},
            {"is_padding": True, "min_global_steps": 0, "max_global_steps": 0},
        ],
    )
    metric_data = _build_metric_data(
        prompt_lens=[127, 127],
        response_masks=[[0], [0]],
        scores=[0.0, 0.0],
        num_turns=[0, 0],
    )
    metrics: dict[str, Any] = {}
    timing_raw = {"step": 1.0, "gen": 0.4, "update_actor": 0.5}

    trainer._compute_metrics(batch, metric_data, metrics, timing_raw, global_steps=1, epoch=0)

    assert metrics["perf/total_num_tokens"] == 0
    assert metrics["perf/total_prompt_tokens"] == 0
    assert metrics["perf/total_response_tokens"] == 0
    assert metrics["perf/effective_response_tokens"] == 0
    assert metrics["perf/throughput"] == 0.0
    assert metrics["training/non_padding_samples"] == 0
    assert metrics["training/padding_samples"] == 2
    assert metrics["timing_per_token_ms/gen"] == 0.0
    assert metrics["timing_per_token_ms/update_actor"] == 0.0
    assert math.isnan(metrics["critic/score/mean"])
    assert math.isnan(metrics["response_length/mean"])
    assert math.isnan(metrics["training/num_turns/mean"])
    assert math.isnan(metrics["training/off_policy/trajectory_spans/max"])


def test_log_rollout_data_skips_synthetic_padding_rows(tmp_path: Path) -> None:
    trainer = _make_trainer()
    trainer.global_steps = 3
    trainer.tokenizer = SimpleNamespace(
        pad_token_id=0,
        decode=lambda ids, skip_special_tokens=True: ",".join(str(int(x)) for x in ids if int(x) != 0),
    )
    dumped: list[dict[str, Any]] = []
    trainer._dump_generations = lambda **kwargs: dumped.append(kwargs)

    batch = KVBatchMeta(
        partition_id="train",
        keys=["u2_0_0", "pad_0_0", "u1_0_0"],
        tags=[{}, {"is_padding": True}, {}],
    )
    fake_tq_data = TensorDict(
        {
            "uid": NonTensorStack("u2", "u1"),
            "prompts": _jagged_int([[11, 12], [21]]),
            "responses": _jagged_int([[31], [41, 42]]),
            "rm_scores": _jagged_float([[1.0], [0.0, 0.5]]),
            "reward_model": NonTensorStack({"ground_truth": "A"}, {"ground_truth": "B"}),
        },
        batch_size=[2],
    )

    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value=fake_tq_data) as mock_get:
        trainer._log_rollout_data(batch, timing_raw={}, rollout_data_dir=str(tmp_path))

    mock_get.assert_called_once_with(
        keys=["u2_0_0", "u1_0_0"],
        partition_id="train",
        select_fields=["uid", "prompts", "responses", "rm_scores", "reward_model"],
    )
    assert len(dumped) == 1
    assert dumped[0]["reward_extra_infos_dict"] == {"uid": ["u1_0_0", "u2_0_0"]}
    assert dumped[0]["scores"] == [0.5, 1.0]

    # All-padding batches perform no TransferQueue read and emit no file.
    all_pad = KVBatchMeta(partition_id="train", keys=["pad_0_0"], tags=[{"is_padding": True}])
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get") as mock_empty_get:
        trainer._log_rollout_data(all_pad, timing_raw={}, rollout_data_dir=str(tmp_path))
    mock_empty_get.assert_not_called()
    assert not list(tmp_path.glob("*.jsonl"))
