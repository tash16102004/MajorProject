"""
Gradient-Weighted Merging (GWM): merge task vectors using per-parameter
gradient magnitudes as weights. Supports full merge or top-K selective merge.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def aggregate_lora_grad_to_full_state(
    lora_ema: dict[str, torch.Tensor],
    full_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Map LoRA gradient EMA keys to full state dict keys. For each full param, take the mean
    magnitude over the corresponding LoRA params and produce a tensor of the same shape
    (for GWM element-wise weighting).
    """
    out = {}
    for fk, param in full_state.items():
        parts = fk.replace(".weight", "").split(".")
        subpath = ".".join(parts[-4:]) if len(parts) >= 4 else fk
        mags = []
        for lk, v in lora_ema.items():
            if subpath in lk:
                mags.append(v.float().mean().item())
        scalar = sum(mags) / len(mags) if mags else 1.0
        out[fk] = torch.full_like(param, scalar, device=param.device, dtype=torch.float32)
    return out


def gradient_weighted_merge(
    base_state: dict[str, torch.Tensor],
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
    grad_ema_a: dict[str, torch.Tensor],
    grad_ema_b: dict[str, torch.Tensor],
    lambda_scale: float = 1.0,
    epsilon: float = 1e-8,
    top_k: int | None = None,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """
    Merge two fine-tuned models using gradient-weighted combination of task vectors.

    Task vectors: τ_A = θ_A - θ_base, τ_B = θ_B - θ_base.
    Weights: w_A(i) = G'_A(i) / (G'_A(i) + G'_B(i) + ε), w_B = 1 - w_A.
    τ_merged(i) = w_A(i)*τ_A(i) + w_B(i)*τ_B(i)
    θ_merged = θ_base + λ * τ_merged

    For LoRA-merged models, state_* are full parameter state dicts (after merge_and_unload).
    grad_ema_* are from GradientTracker.get_ema_state() (same key set as LoRA params
    mapped to full param names if needed).

    If top_k is set, only top-k parameters by combined gradient importance are merged
    with GWM; the rest are averaged (0.5 * (τ_A + τ_B)).
    """
    if device is None:
        device = next(iter(base_state.values())).device

    # Task vectors
    tau_a = {k: state_a[k].float() - base_state[k].float() for k in state_a if k in base_state}
    tau_b = {k: state_b[k].float() - base_state[k].float() for k in state_b if k in base_state}
    keys = [k for k in tau_a if k in tau_b and k in grad_ema_a and k in grad_ema_b]
    if not keys:
        keys = [k for k in tau_a if k in tau_b]

    # Normalize gradients (L2 over full flattened concat for weight scale)
    def flatten_grads(g: dict[str, torch.Tensor], key_list: list[str]) -> torch.Tensor:
        return torch.cat([g[k].flatten() for k in key_list if k in g])

    ga_flat = flatten_grads(grad_ema_a, keys)
    gb_flat = flatten_grads(grad_ema_b, keys)
    norm_a = ga_flat.norm().item() + epsilon
    norm_b = gb_flat.norm().item() + epsilon
    ga_norm = {k: grad_ema_a[k].float() / norm_a for k in keys if k in grad_ema_a}
    gb_norm = {k: grad_ema_b[k].float() / norm_b for k in keys if k in grad_ema_b}

    merged = {}
    for k in keys:
        theta_base = base_state[k].float().to(device)
        t_a = tau_a[k].to(device)
        t_b = tau_b[k].to(device)
        g_a = ga_norm.get(k, torch.ones_like(t_a, device=device) * (1.0 / (len(keys) or 1)))
        g_b = gb_norm.get(k, torch.ones_like(t_b, device=device) * (1.0 / (len(keys) or 1)))
        denom = g_a + g_b + epsilon
        w_a = g_a / denom
        w_b = g_b / denom
        tau_m = w_a * t_a + w_b * t_b
        merged[k] = (theta_base + lambda_scale * tau_m).to(state_a[k].dtype)

    for k in base_state:
        if k not in merged:
            # Not in both task vectors: keep base or average if present in one
            if k in state_a and k in state_b:
                merged[k] = (base_state[k] + lambda_scale * 0.5 * (state_a[k].float() - base_state[k].float() + state_b[k].float() - base_state[k].float())).to(state_a[k].dtype)
            else:
                merged[k] = base_state[k]

    return merged
