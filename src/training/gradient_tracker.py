"""
Extended GradientTracker: per-parameter gradients, running variance (Welford),
periodic snapshots, and separate attention vs MLP statistics.

Uses param.register_hook() to capture gradients for individual weight matrices
(LoRA parameters in QLoRA). Gradients are detached and accumulated on CPU to save memory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


# Parameter name patterns for attention vs MLP
ATTENTION_SUBSTRINGS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_SUBSTRINGS = ("gate_proj", "up_proj", "down_proj")


def _is_attention(name: str) -> bool:
    return any(s in name for s in ATTENTION_SUBSTRINGS)


def _is_mlp(name: str) -> bool:
    return any(s in name for s in MLP_SUBSTRINGS)


class GradientTracker:
    """
    Tracks per-parameter gradient magnitudes and running variance during training.
    - Registers hooks on parameters (not modules) via param.register_hook().
    - EMA of gradient magnitudes (alpha=0.9).
    - Welford's algorithm for running variance.
    - Periodic snapshots for temporal analysis.
    - Separate accumulators for attention vs MLP parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        alpha: float = 0.9,
        snapshot_interval: int | None = 500,
        snapshot_dir: str | None = None,
        track_layers: tuple[str, ...] = (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ),
        device: torch.device | None = None,
    ):
        self.model = model
        self.alpha = alpha
        self.snapshot_interval = snapshot_interval
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.track_layers = track_layers
        self.device = device or next(model.parameters()).device

        # Per-parameter state: param_name -> EMA of |grad|, count, Welford mean and M2
        self._ema: dict[str, torch.Tensor] = {}
        self._count: dict[str, int] = {}
        self._welford_m2: dict[str, torch.Tensor] = {}
        self._welford_mean: dict[str, torch.Tensor] = {}
        self._step_count = 0
        self._hooks: list[Any] = []

        # Separate stats for attention vs MLP (aggregate over params in each group)
        self._attention_ema: dict[str, torch.Tensor] = {}
        self._attention_count: dict[str, int] = {}
        self._mlp_ema: dict[str, torch.Tensor] = {}
        self._mlp_count: dict[str, int] = {}

        self._register_param_hooks()

    def _should_track(self, name: str) -> bool:
        return any(layer in name for layer in self.track_layers)

    def _param_hook(self, name: str, grad: torch.Tensor) -> None:
        if grad is None:
            return
        # Detach and move to CPU to save GPU memory
        g = torch.abs(grad.detach()).float().cpu()
        if name not in self._ema:
            self._ema[name] = g.clone()
            self._count[name] = 1
            self._welford_m2[name] = torch.zeros_like(g, device="cpu")
            self._welford_mean[name] = g.clone()
        else:
            # EMA: G_t = alpha * G_{t-1} + (1 - alpha) * |grad_t|
            self._ema[name] = (
                self.alpha * self._ema[name] + (1.0 - self.alpha) * g
            )
            n = self._count[name] + 1
            # Welford's online variance: mean_{n+1} = mean_n + (x - mean_n)/n;
            # M2_{n+1} = M2_n + (x - mean_n) * (x - mean_{n+1})
            old_mean = self._welford_mean[name].clone()
            new_mean = old_mean + (g - old_mean) / n
            self._welford_m2[name] = (
                self._welford_m2[name] + (g - old_mean) * (g - new_mean)
            )
            self._welford_mean[name] = new_mean
            self._count[name] = n

        # Keep attention / MLP aggregates (by name)
        if _is_attention(name):
            self._attention_ema[name] = self._ema[name].clone()
            self._attention_count[name] = self._count[name]
        elif _is_mlp(name):
            self._mlp_ema[name] = self._ema[name].clone()
            self._mlp_count[name] = self._count[name]

    def _register_param_hooks(self) -> None:
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if not self._should_track(name):
                continue
            # Closure: capture name by value
            def make_hook(n: str):
                def hook(grad: torch.Tensor) -> None:
                    self._param_hook(n, grad)
                return hook
            h = param.register_hook(make_hook(name))
            self._hooks.append(h)

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def step(self) -> None:
        """Call once per optimizer step (after backward). Used for snapshot interval."""
        self._step_count += 1
        if (
            self.snapshot_interval is not None
            and self._step_count % self.snapshot_interval == 0
            and self.snapshot_dir is not None
        ):
            self.save_snapshot()

    def save_snapshot(self) -> None:
        """Save current gradient state for temporal analysis."""
        if self.snapshot_dir is None:
            return
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        out = {
            "step": self._step_count,
            "ema": {k: v.cpu().tolist() if v.numel() <= 100 else f"shape={list(v.shape)}" for k, v in self._ema.items()},
            "count": self._count,
            "welford_m2": {k: v.cpu().tolist() if v.numel() <= 100 else f"shape={list(v.shape)}" for k, v in self._welford_m2.items()},
        }
        # For large tensors, save only summary stats to keep snapshots small
        summary = {}
        for k, v in self._ema.items():
            t = self._ema[k]
            summary[k] = {
                "mean": float(t.mean().item()),
                "std": float(t.std().item()) if t.numel() > 1 else 0.0,
                "max": float(t.max().item()),
                "numel": t.numel(),
            }
        out["summary"] = summary
        path = self.snapshot_dir / f"grad_snapshot_step_{self._step_count}.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=0)

    def get_running_variance(self) -> dict[str, torch.Tensor]:
        """Variance per parameter from Welford M2: variance = M2 / (count - 1) if count > 1."""
        out = {}
        for name, m2 in self._welford_m2.items():
            n = self._count[name]
            if n > 1:
                out[name] = m2 / (n - 1)
            else:
                out[name] = torch.zeros_like(m2)
        return out

    def get_attention_stats(self) -> dict[str, Any]:
        """Aggregate stats over attention parameters only."""
        return self._get_group_stats(self._attention_ema, self._attention_count)

    def get_mlp_stats(self) -> dict[str, Any]:
        """Aggregate stats over MLP parameters only."""
        return self._get_group_stats(self._mlp_ema, self._mlp_count)

    def _get_group_stats(
        self,
        ema_dict: dict[str, torch.Tensor],
        count_dict: dict[str, int],
    ) -> dict[str, Any]:
        if not ema_dict:
            return {"mean": 0.0, "std": 0.0, "total_updates": 0, "param_names": []}
        all_means = [v.mean().item() for v in ema_dict.values()]
        all_stds = [v.std().item() for v in ema_dict.values() if v.numel() > 1]
        return {
            "mean": sum(all_means) / len(all_means),
            "std": sum(all_stds) / len(all_stds) if all_stds else 0.0,
            "total_updates": sum(count_dict.values()),
            "param_names": list(ema_dict.keys()),
        }

    def get_critical_parameters(self, top_k: int = 100) -> list[dict[str, Any]]:
        """Identify top-k parameter indices by average gradient magnitude (EMA).
        Returns list of dicts with keys: param_name, flat_index, magnitude, update_count.
        For LoRA, we have one tensor per param; we flatten and take global top-k.
        """
        all_entries: list[dict[str, Any]] = []
        for name, ema in self._ema.items():
            if ema is None:
                continue
            flat = ema.flatten()
            for idx in range(flat.numel()):
                all_entries.append({
                    "param_name": name,
                    "flat_index": int(idx),
                    "magnitude": float(flat[idx].item()),
                    "update_count": self._count.get(name, 0),
                })
        all_entries.sort(key=lambda x: x["magnitude"], reverse=True)
        return all_entries[:top_k]

    def get_ema_state(self) -> dict[str, torch.Tensor]:
        """Return current EMA of |grad| per parameter (for merging)."""
        return {k: v.clone() for k, v in self._ema.items()}

    def get_state_dict(self) -> dict[str, Any]:
        """Full state for checkpointing (EMA and Welford on CPU)."""
        return {
            "ema": {k: v.cpu().clone() for k, v in self._ema.items()},
            "count": dict(self._count),
            "welford_m2": {k: v.cpu().clone() for k, v in self._welford_m2.items()},
            "welford_mean": {k: v.cpu().clone() for k, v in self._welford_mean.items()},
            "step": self._step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._ema = {k: v.clone() for k, v in state["ema"].items()}
        self._count = dict(state["count"])
        self._welford_m2 = {k: v.clone() for k, v in state["welford_m2"].items()}
        self._welford_mean = {k: v.clone() for k, v in state.get("welford_mean", {}).items()}
        self._step_count = state.get("step", 0)
        for name in list(self._attention_ema.keys()):
            if name in self._ema:
                self._attention_ema[name] = self._ema[name].clone()
                self._attention_count[name] = self._count[name]
        for name in list(self._mlp_ema.keys()):
            if name in self._ema:
                self._mlp_ema[name] = self._ema[name].clone()
                self._mlp_count[name] = self._count[name]
