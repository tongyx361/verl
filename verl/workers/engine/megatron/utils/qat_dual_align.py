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
"""Megatron-side 2x2 QAT dual-end routing, optional sub-grid dithering, and sender precision witness."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from verl.utils.distributed.device import get_device_id, get_device_name, is_cuda_available
from verl.utils.qat.dual_align import (
    PROBE_EXPERT_SUBSTR,
    PROBE_PACKED_SUFFIX,
    SUBGRID_SEED,
    VALID_QAT_ROUTES,
    capture_qat_ipc_bucket,
    finalize_qat_ipc_receipt,
    qat_routes_allow_zero_requant_export,
    resolve_qat_routes,
    should_record_qat_step,
    tensor_sha256,
    write_json_atomic,
)

_CHUNK = 1 << 20

__all__ = [
    "PROBE_EXPERT_SUBSTR",
    "VALID_QAT_ROUTES",
    "apply_rollout_route_to_exported_params",
    "capture_qat_ipc_bucket",
    "compute_tile_update_projection",
    "finalize_qat_ipc_receipt",
    "maybe_apply_qat_subgrid_unquantized_sd",
    "qat_routes_allow_zero_requant_export",
    "reference_fp8_tile",
    "resolve_qat_routes",
    "should_record_qat_step",
    "tensor_sha256",
    "wrap_qat_sender_witness",
]


def reference_fp8_tile(
    tile_fp32: torch.Tensor, *, clamp_min: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``[128, 128]`` FP32 tile to E4M3 + FP32 scale and return ``(codes_u8, scale_f32, dequant_f32)``."""
    x = tile_fp32.detach().float()
    amax = x.abs().amax()
    if clamp_min > 0.0:
        amax = amax.clamp_min(clamp_min)
    scale = torch.where(amax > 0, amax * (1.0 / 448.0), torch.ones_like(amax)).reshape(1, 1)
    codes_fp8 = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dequant = codes_fp8.float() * scale
    return codes_fp8.view(torch.uint8), scale.float(), dequant


def dequant_wire_tile(codes_u8: torch.Tensor, scale_f32: torch.Tensor) -> torch.Tensor:
    return codes_u8.contiguous().view(torch.float8_e4m3fn).float() * scale_f32.float().reshape(1, 1)


def check_fp8_tile_vs_reference(
    rollout_codes: torch.Tensor,
    rollout_scale: torch.Tensor,
    ref_in: torch.Tensor,
) -> dict[str, int | float]:
    """Compare exported FP8 tile against ``reference_fp8_tile(ref_in)``, separating 1-ULP FP32 tie-breaks from errors.

    TE C++ ``Float8BlockQuantizer`` computes ``scale = 1 / (448 / amax)`` and ``x * (448 / amax)``, whereas PyTorch /
    TileLang computes ``scale = amax * (1 / 448)`` and ``x / scale``. Those two IEEE-754 FP32 orders differ by <= 1-2
    FP32 ULPs (~1e-7 relative), causing ~1 ppm of half-ULP midpoint ties to round to the adjacent E4M3 code while a
    wrong quantization source (e.g. BF16 transit vs FP32 direct) shifts inputs/scales by ~2^-8 (~3.9e-3, >1000x larger).
    """
    ref_codes, ref_scale, _ = reference_fp8_tile(ref_in)
    ro_s = rollout_scale.detach().float().reshape(1, 1)
    rf_s = ref_scale.detach().float().reshape(1, 1)
    scale_rel_diff = float(((ro_s - rf_s).abs() / rf_s.abs().clamp_min(1e-12)).max().item())
    raw_scale_diffs = int((ro_s != rf_s).sum().item())
    scale_ok = scale_rel_diff <= 2e-6
    scale_errors = 0 if scale_ok else raw_scale_diffs
    scale_tie_diffs = raw_scale_diffs if scale_ok else 0

    diff_mask = rollout_codes != ref_codes
    raw_code_diffs = int(diff_mask.sum().item())
    if raw_code_diffs == 0:
        return {
            "code_errors": 0,
            "scale_errors": scale_errors,
            "tie_code_diffs": 0,
            "tie_scale_diffs": scale_tie_diffs,
            "scale_rel_diff": scale_rel_diff,
        }

    u = (ref_in.detach().float() / ro_s).clamp(-448.0, 448.0)
    q_ro = rollout_codes.view(torch.float8_e4m3fn).float()
    q_rf = ref_codes.view(torch.float8_e4m3fn).float()
    step = (q_ro - q_rf).abs()
    # Genuine FP32 reciprocal-vs-division tie: u sits within 1e-4 of an E4M3 step from the midpoint 0.5*(q_ro + q_rf),
    # and q_ro, q_rf are adjacent E4M3 codes (relative step <= 0.13 of max(|q_ro|, |q_rf|) or subnormal min step 2^-9).
    max_q = torch.maximum(q_ro.abs(), q_rf.abs())
    adjacent = (step > 0) & (step <= torch.clamp(max_q * 0.13, min=2.0**-8))
    near_midpoint = (u - 0.5 * (q_ro + q_rf)).abs() <= (1e-4 * step.clamp_min(2.0**-9))
    is_tie = diff_mask & adjacent & near_midpoint & scale_ok
    tie_code_diffs = int(is_tie.sum().item())
    code_errors = raw_code_diffs - tie_code_diffs
    return {
        "code_errors": code_errors,
        "scale_errors": scale_errors,
        "tie_code_diffs": tie_code_diffs,
        "tie_scale_diffs": scale_tie_diffs,
        "scale_rel_diff": scale_rel_diff,
    }


def compute_tile_update_projection(
    prev_master: torch.Tensor,
    curr_master: torch.Tensor,
    prev_dequant: torch.Tensor,
    curr_dequant: torch.Tensor,
    prev_codes_u8: torch.Tensor,
    curr_codes_u8: torch.Tensor,
) -> dict[str, float | int]:
    """Compute update direction projection ``alpha = <dQ, dW> / ||dW||^2`` and amplification ``||dQ|| / ||dW||``."""
    dw = (curr_master.float() - prev_master.float()).reshape(-1).double()
    dq = (curr_dequant.float() - prev_dequant.float()).reshape(-1).double()
    dw_norm_sq = float(torch.dot(dw, dw).item())
    dq_norm_sq = float(torch.dot(dq, dq).item())
    dot_val = float(torch.dot(dq, dw).item())
    alpha = dot_val / dw_norm_sq if dw_norm_sq > 0.0 else 0.0
    w_amp = (dq_norm_sq / dw_norm_sq) ** 0.5 if dw_norm_sq > 0.0 else 0.0
    flips = int((prev_codes_u8 != curr_codes_u8).sum().item())
    return {
        "alpha": float(alpha),
        "w_amp": float(w_amp),
        "dw_l2": float(dw_norm_sq**0.5),
        "dq_l2": float(dq_norm_sq**0.5),
        "code_flips": flips,
    }


def _dither_bf16_cell_inplace(master: torch.Tensor, seed: int) -> tuple[int, str]:
    """Sample uniformly inside each open BF16 rounding cell while preserving exact BF16 bit patterns."""
    if master.dtype != torch.float32 or not master.is_contiguous():
        raise ValueError("Expected contiguous FP32 tensor for sub-grid dithering")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    changed = 0
    h = hashlib.sha256()
    for part in master.view(-1).split(_CHUNK):
        x = part.detach().cpu()
        b = x.bfloat16()
        if not torch.isfinite(x).all() or not torch.equal(b.float(), x):
            raise ValueError("Sub-grid dithering requires finite BF16-lattice initial weights")
        prev = torch.nextafter(b, torch.full_like(b, -torch.inf)).float()
        nxt = torch.nextafter(b, torch.full_like(b, torch.inf)).float()
        low = torch.nextafter(x + (prev - x) * 0.5, x)
        high = torch.nextafter(x + (nxt - x) * 0.5, x)
        low = torch.where(torch.isfinite(prev), low, x)
        high = torch.where(torch.isfinite(nxt), high, x)
        u = torch.rand(x.shape, dtype=torch.float32, generator=gen)
        y = (low + (high - low) * u).clamp(low, high)
        y = torch.where(x == 0, x, y)
        if not torch.equal(y.bfloat16().view(torch.int16), b.view(torch.int16)):
            raise RuntimeError("Sub-grid dithering altered BF16 bit pattern")
        changed += int((x != y).sum().item())
        h.update(y.numpy().tobytes())
        part.copy_(y)
    return changed, h.hexdigest()


@torch.no_grad()
def maybe_apply_qat_subgrid_unquantized_sd(
    unquantized_state_dict: dict[str, dict[str, torch.Tensor]] | None,
) -> dict[str, Any] | None:
    """Optionally apply deterministic BF16-cell-interior FP32 dithering to routed-expert unquantized state dict."""
    if unquantized_state_dict is None:
        return None
    flag = os.environ.get("VERL_QAT_SUBGRID_INIT", "0").strip()
    if flag not in ("", "0", "1"):
        raise ValueError(f"Unsupported VERL_QAT_SUBGRID_INIT={flag!r}; expected '0' or '1'")
    apply_dither = flag == "1"
    evidence_dir = os.environ.get("VERL_QAT_EVIDENCE_DIR", "").strip()
    if not apply_dither and not evidence_dir:
        return None

    ep_rank = 0
    world_size = 1
    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        try:
            from megatron.core import parallel_state as ps

            ep_rank = ps.get_expert_model_parallel_rank()
        except Exception:
            ep_rank = rank

    numel = 0
    changed = 0
    tensors = 0
    local_h = hashlib.sha256()
    for chunk_key in sorted(unquantized_state_dict.keys()):
        chunk_sd = unquantized_state_dict[chunk_key]
        for param_name in sorted(chunk_sd.keys()):
            if ".mlp.experts." not in f".{param_name}":
                continue
            t = chunk_sd[param_name]
            if not isinstance(t, torch.Tensor) or not t.is_floating_point():
                continue
            if t.dtype != torch.float32:
                t = t.float().contiguous()
                chunk_sd[param_name] = t
            elif not t.is_contiguous():
                t = t.contiguous()
                chunk_sd[param_name] = t
            key_bytes = f"{SUBGRID_SEED}/{chunk_key}/{param_name}/ep{ep_rank}".encode()
            seed = int.from_bytes(hashlib.sha256(key_bytes).digest()[:8], "little") & ((1 << 63) - 1)
            if apply_dither:
                c, dig = _dither_bf16_cell_inplace(t, seed)
            else:
                c, dig = 0, tensor_sha256(t)
            local_h.update(f"{chunk_key}/{param_name}/ep{ep_rank}/{dig}".encode())
            numel += t.numel()
            changed += c
            tensors += 1

    record: dict[str, Any] = {
        "applied": int(apply_dither),
        "seed": SUBGRID_SEED if apply_dither else None,
        "local_elements": numel,
        "local_changed": changed,
        "local_tensors": tensors,
        "local_digest": local_h.hexdigest(),
    }
    if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered: list[Any] = [None] * world_size
        torch.distributed.all_gather_object(gathered, (numel, changed, tensors, local_h.hexdigest()))
        record = {
            "applied": int(apply_dither),
            "seed": SUBGRID_SEED if apply_dither else None,
            "world_size": world_size,
            "total_shard_elements": sum(x[0] for x in gathered),
            "total_shard_changed": sum(x[1] for x in gathered),
            "total_shard_tensors": sum(x[2] for x in gathered),
            "global_digest": hashlib.sha256("".join(x[3] for x in gathered).encode()).hexdigest(),
        }
    if rank == 0 and evidence_dir:
        write_json_atomic(Path(evidence_dir) / "qat-init.json", record)
    return record


def apply_rollout_route_to_exported_params(
    weights: Iterable[tuple[str, torch.Tensor]],
    rollout_route: str,
    *,
    probe_capture: dict[str, torch.Tensor] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Optionally round exported FP32 routed-expert tensors through BF16 before rollout quantization."""
    if rollout_route not in VALID_QAT_ROUTES:
        raise ValueError(f"Invalid rollout_route={rollout_route!r}")
    for name, tensor in weights:
        is_expert = ".experts." in name and isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
        if is_expert and probe_capture is not None:
            if PROBE_EXPERT_SUBSTR in name and name.endswith(".weight") and tensor.ndim == 2:
                probe_capture["master"] = tensor[:128, :128].detach().float().cpu().clone()
            elif name.endswith(PROBE_PACKED_SUFFIX) and tensor.ndim == 3:
                probe_capture["master"] = tensor[0, :128, :128].detach().float().cpu().clone()
        if is_expert and rollout_route == "round_bf16":
            yield name, tensor.bfloat16().to(tensor.dtype)
        else:
            yield name, tensor


def extract_probe_master_from_engine(engine: Any) -> torch.Tensor | None:
    """Extract ``[128, 128]`` FP32 master tile for ``layers.0.mlp.experts.0.gate_proj`` via Megatron-Bridge."""
    try:
        if getattr(engine, "bridge", None) is None or getattr(engine, "optimizer", None) is None:
            return None
        tasks = engine._mbridge_export_tasks()
        if tasks is None:
            return None
        if getattr(engine, "_optimizer_has_fp32_state", False):
            from verl.workers.engine.megatron.utils.master_export import iter_fp32_master_conversion_tasks

            dev = torch.device(get_device_name(), get_device_id()) if is_cuda_available else torch.device("cpu")
            tasks = iter_fp32_master_conversion_tasks(tasks, engine.optimizer, dev)
        else:
            from verl.workers.engine.megatron.utils.master_export import iter_prestep_fp32_conversion_tasks

            tasks = iter_prestep_fp32_conversion_tasks(tasks, engine.optimizer)
        filtered = []
        for task in tasks:
            hf_name = str(getattr(task, "param_name", "") or getattr(task, "hf_param_name", "") or "")
            m_name = str(getattr(task, "megatron_param_name", "") or "")
            if "layers.0." in hf_name or "layers.0." in m_name or not hf_name:
                if "experts" in hf_name or "experts" in m_name:
                    combined = f"{hf_name} {m_name}"
                    if any(tag in combined for tag in ("experts.0.", "weight0", "gate_up_proj", "linear_fc1")):
                        filtered.append(task)
        if not filtered:
            return None
        for name, tensor in engine.bridge.export_hf_weights(
            engine.module, conversion_tasks=filtered, show_progress=False
        ):
            if PROBE_EXPERT_SUBSTR in name and name.endswith(".weight") and tensor.ndim == 2:
                return tensor[:128, :128].detach().float().cpu().clone()
            if name.endswith(PROBE_PACKED_SUFFIX) and tensor.ndim == 3:
                return tensor[0, :128, :128].detach().float().cpu().clone()
    except Exception:
        return None
    return None


def extract_probe_working_fp8_from_engine(engine: Any) -> dict[str, torch.Tensor] | None:
    """Extract ``[128, 128]`` working FP8 codes and scale for ``layers.0.mlp.experts.0.gate_proj``."""
    try:
        tasks = engine.bridge._model_bridge.build_export_fp8_tasks(
            engine.bridge.hf_pretrained,
            engine.module,
            scale_inv_suffix="_scale",
        )

        def _task_names(task: Any) -> str:
            p1 = getattr(task, "param_name", "")
            p2 = getattr(task, "hf_param_name", "")
            p3 = getattr(task, "megatron_param_name", "")
            return f"{p1} {p2} {p3}"

        filtered = [
            t
            for t in (tasks or [])
            if "layers.0." in _task_names(t)
            and any(
                k in _task_names(t) for k in ("experts.0.gate_proj", "experts.gate_up_proj", "weight0", "linear_fc1")
            )
        ]
        if not filtered:
            return None
        out: dict[str, torch.Tensor] = {}
        for name, tensor in engine.bridge.export_hf_weights(
            engine.module, conversion_tasks=filtered, show_progress=False
        ):
            if PROBE_EXPERT_SUBSTR in name:
                suffix = name.rsplit(".", 1)[-1]
                if suffix == "weight":
                    out["codes"] = tensor[:128, :128].detach().cpu().contiguous().view(torch.uint8).clone()
                elif suffix in ("weight_scale", "weight_scale_inv"):
                    out["scale"] = tensor[:1, :1].detach().cpu().float().contiguous().clone()
        if "codes" in out and "scale" in out:
            return out
    except Exception:
        return None
    return None


def wrap_qat_sender_witness(
    engine: Any,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    train_route: str,
    rollout_route: str,
    direct_fp8_block_export: bool,
    probe_capture: dict[str, torch.Tensor] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Observe rollout weight stream and emit ``qat-refit-<version>.json`` when ``VERL_QAT_EVIDENCE_DIR`` is set."""
    evidence_dir = os.environ.get("VERL_QAT_EVIDENCE_DIR", "").strip()
    version = int(getattr(engine, "_qat_refit_version", 0))
    engine._qat_refit_version = version + 1
    if not evidence_dir or not should_record_qat_step(version):
        yield from weights
        return

    is_dual_state = bool(getattr(engine, "_fp8_param_dual_state", False))
    master_tile = (probe_capture or {}).get("master")
    if master_tile is None:
        master_tile = extract_probe_master_from_engine(engine)
    working_fp8 = (
        extract_probe_working_fp8_from_engine(engine) if (is_dual_state and not direct_fp8_block_export) else None
    )

    rollout_sample: dict[str, torch.Tensor] = {}
    for name, tensor in weights:
        if PROBE_EXPERT_SUBSTR in name and isinstance(tensor, torch.Tensor):
            suffix = name.rsplit(".", 1)[-1]
            if suffix == "weight":
                rollout_sample["codes"] = tensor[:128, :128].detach().cpu().contiguous().view(torch.uint8).clone()
            elif suffix in ("weight_scale", "weight_scale_inv"):
                rollout_sample["scale"] = tensor[:1, :1].detach().cpu().float().contiguous().clone()
        yield name, tensor

    is_rank0 = not (torch.distributed.is_available() and torch.distributed.is_initialized()) or (
        torch.distributed.get_rank() == 0
    )
    if not is_rank0 or "codes" not in rollout_sample or "scale" not in rollout_sample:
        return

    if master_tile is None and probe_capture and "master" in probe_capture:
        master_tile = probe_capture["master"]

    rollout_codes = rollout_sample["codes"]
    rollout_scale = rollout_sample["scale"]
    if direct_fp8_block_export:
        working_codes = rollout_codes
        working_scale = rollout_scale
    elif working_fp8 is not None:
        working_codes = working_fp8["codes"]
        working_scale = working_fp8["scale"]
    elif master_tile is not None and is_dual_state and train_route != rollout_route:
        work_in = master_tile.bfloat16().float() if train_route == "round_bf16" else master_tile
        working_codes, working_scale, _ = reference_fp8_tile(work_in)
    else:
        working_codes = rollout_codes
        working_scale = rollout_scale

    rollout_wire = tensor_sha256(rollout_codes, rollout_scale)
    working_wire = tensor_sha256(working_codes, working_scale)
    zero_ulp = bool(torch.equal(working_codes, rollout_codes) and torch.equal(working_scale, rollout_scale))
    if is_dual_state and train_route == rollout_route and not zero_ulp:
        raise RuntimeError(
            f"QAT 0-ULP violation at refit {version}: train_route={train_route}, rollout_route={rollout_route}, "
            f"working_wire={working_wire} != rollout_wire={rollout_wire}"
        )

    receipt: dict[str, Any] = {
        "version": version,
        "probe": PROBE_EXPERT_SUBSTR,
        "dual_state_fp8": is_dual_state,
        "train_route": train_route,
        "rollout_route": rollout_route,
        "direct_fp8_block_export": bool(direct_fp8_block_export),
        "working_wire": working_wire,
        "rollout_wire": rollout_wire,
        "wire": rollout_wire,
        "zero_ulp_working_eq_rollout": zero_ulp,
    }
    if master_tile is not None:
        ref_in = master_tile.bfloat16().float() if rollout_route == "round_bf16" else master_tile
        ref_chk = check_fp8_tile_vs_reference(rollout_codes, rollout_scale, ref_in)
        ref_code_err = int(ref_chk["code_errors"])
        ref_scale_err = int(ref_chk["scale_errors"])
        receipt["rollout_code_errors_vs_ref"] = ref_code_err
        receipt["rollout_scale_errors_vs_ref"] = ref_scale_err
        receipt["rollout_tie_code_diffs_vs_py_ref"] = int(ref_chk["tie_code_diffs"])
        receipt["rollout_tie_scale_diffs_vs_py_ref"] = int(ref_chk["tie_scale_diffs"])
        if ref_code_err or ref_scale_err:
            raise RuntimeError(
                f"Rollout FP8 reference mismatch at refit {version} ({rollout_route}): "
                f"code_errors={ref_code_err}, scale_errors={ref_scale_err}"
            )
        receipt["master"] = tensor_sha256(master_tile)
        receipt["bf16"] = tensor_sha256(master_tile.bfloat16())
        receipt["master_on_bf16_grid"] = bool(torch.equal(master_tile, master_tile.bfloat16().float()))
        prev = getattr(engine, "_qat_prev_probe", None)
        curr_work_deq = dequant_wire_tile(working_codes, working_scale)
        curr_roll_deq = dequant_wire_tile(rollout_codes, rollout_scale)
        if prev is not None:
            prev_master = prev["master"]
            changed = master_tile != prev_master
            bf16_changed = master_tile.bfloat16() != prev_master.bfloat16()
            receipt["interval"] = {
                "from_version": prev["version"],
                "to_version": version,
                "elements": int(master_tile.numel()),
                "master_changed": int(changed.sum().item()),
                "bf16_retained": int((changed & bf16_changed).sum().item()),
                "train": compute_tile_update_projection(
                    prev_master, master_tile, prev["work_deq"], curr_work_deq, prev["work_codes"], working_codes
                ),
                "rollout": compute_tile_update_projection(
                    prev_master, master_tile, prev["roll_deq"], curr_roll_deq, prev["roll_codes"], rollout_codes
                ),
            }
        engine._qat_prev_probe = {
            "version": version,
            "master": master_tile,
            "work_codes": working_codes,
            "work_deq": curr_work_deq,
            "roll_codes": rollout_codes,
            "roll_deq": curr_roll_deq,
        }

    write_json_atomic(Path(evidence_dir) / f"qat-refit-{version}.json", receipt)
    print(f"QAT_REFIT_WITNESS {json.dumps(receipt, sort_keys=True)}", flush=True)
