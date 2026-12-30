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
"""Shared engine-agnostic helpers for 2x2 QAT dual-end routing and IPC precision receipts."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

VALID_QAT_ROUTES = ("direct", "round_bf16")
PROBE_EXPERT_SUBSTR = "layers.0.mlp.experts.0.gate_proj."
PROBE_PACKED_SUFFIX = "layers.0.mlp.experts.gate_up_proj"
SUBGRID_SEED = 20261223


def resolve_qat_routes(*, export_fp32_master_weights: bool = True) -> tuple[str, str]:
    """Resolve ``(train_route, rollout_route)`` from environment or ``export_fp32_master_weights``."""
    default_route = "direct" if export_fp32_master_weights else "round_bf16"
    train_raw = os.environ.get("VERL_QAT_TRAIN_ROUTE", "").strip()
    rollout_raw = os.environ.get("VERL_QAT_ROLLOUT_ROUTE", "").strip()
    train_route = train_raw if train_raw else default_route
    rollout_route = rollout_raw if rollout_raw else train_route
    if train_route not in VALID_QAT_ROUTES:
        raise ValueError(f"Unsupported VERL_QAT_TRAIN_ROUTE={train_route!r}; expected one of {VALID_QAT_ROUTES}")
    if rollout_route not in VALID_QAT_ROUTES:
        raise ValueError(f"Unsupported VERL_QAT_ROLLOUT_ROUTE={rollout_route!r}; expected one of {VALID_QAT_ROUTES}")
    return train_route, rollout_route


def qat_routes_allow_zero_requant_export(train_route: str, rollout_route: str) -> bool:
    """Zero-requantization 0-ULP export is valid iff training and rollout use the same quantization source."""
    if train_route not in VALID_QAT_ROUTES or rollout_route not in VALID_QAT_ROUTES:
        raise ValueError(f"Invalid QAT route pair: {(train_route, rollout_route)!r}")
    return train_route == rollout_route


def tensor_sha256(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().contiguous().cpu().view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def should_record_qat_step(version: int) -> bool:
    return version in (0, 1) or (version > 0 and version % 80 == 0)


def infer_initial_qat_ipc_version(evidence_dir: str | Path) -> int:
    """Infer initial refit version (``0`` on fresh start/eval; ``N`` on ``global_step_N`` resume)."""
    ev = Path(evidence_dir)
    tracker = ev.parent / "checkpoints/latest_checkpointed_iteration.txt"
    if tracker.is_file():
        raw = tracker.read_text(encoding="utf-8", errors="ignore").strip()
        if raw.isdecimal():
            return int(raw)
    return 0


def capture_qat_ipc_bucket(sample: dict[str, torch.Tensor], weights: Iterable[tuple[str, torch.Tensor]]) -> None:
    for name, tensor in weights:
        if PROBE_EXPERT_SUBSTR not in name:
            continue
        suffix = name.rsplit(".", 1)[-1]
        if suffix == "weight":
            sample["codes"] = tensor[:128, :128].detach().cpu().contiguous().view(torch.uint8).clone()
        elif suffix in ("weight_scale", "weight_scale_inv"):
            sample["scale"] = tensor[:1, :1].detach().cpu().float().contiguous().clone()


def finalize_qat_ipc_receipt(sample: dict[str, torch.Tensor], version: int) -> dict[str, Any] | None:
    evidence_dir = os.environ.get("VERL_QAT_EVIDENCE_DIR", "").strip()
    if not evidence_dir or "codes" not in sample or "scale" not in sample:
        return None
    wire = tensor_sha256(sample["codes"], sample["scale"])
    row = {
        "version": version,
        "probe": PROBE_EXPERT_SUBSTR,
        "wire": wire,
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    write_json_atomic(Path(evidence_dir) / f"qat-ipc-{version}-{row['host']}-{row['pid']}.json", row)
    return row
