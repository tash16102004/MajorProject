#!/usr/bin/env python3
"""
Run Gradient-Weighted Merging (GWM): load base + two LoRA checkpoints,
merge_and_unload to get full params, aggregate LoRA grad state to full keys,
GWM merge, save merged model. Results CSV with config, seed, timestamp.
Use --dry_run to print plan only.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/merging/gwm_default.yaml")
    p.add_argument("--output_dir", default="checkpoints/merged_gwm")
    p.add_argument("--dry_run", action="store_true", help="Print plan only, no merge")
    args = p.parse_args()

    config_path = ROOT / args.config
    if not config_path.exists():
        config = {"seed": 42}
    else:
        with open(config_path) as f:
            config = yaml.safe_load(f)

    seed = config.get("seed", 42)
    torch.manual_seed(seed)

    if args.dry_run:
        print(f"Dry run: would load base {config.get('base_model')}, LoRA from {config.get('model_a_checkpoint')} and {config.get('model_b_checkpoint')}, merge with GWM, save to {args.output_dir}")
        results_dir = ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        row = {"timestamp": datetime.utcnow().isoformat() + "Z", "config": args.config, "seed": seed, "dry_run": True, "output_dir": args.output_dir}
        csv_path = results_dir / "merge_results.csv"
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not csv_path.exists() or csv_path.stat().st_size == 0:
                w.writeheader()
            w.writerow(row)
        print(f"Results appended to {csv_path}")
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as e:
        print("Need transformers and peft:", e)
        return

    base_name = config.get("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ckpt_a = ROOT / config.get("model_a_checkpoint", "checkpoints/gsm8k_lora")
    ckpt_b = ROOT / config.get("model_b_checkpoint", "checkpoints/commonsense_lora")
    grad_a_path = ROOT / config.get("gradient_state_a", str(ckpt_a / "grad_state.pt"))
    grad_b_path = ROOT / config.get("gradient_state_b", str(ckpt_b / "grad_state.pt"))
    for p, name in [(ckpt_a, "model_a"), (ckpt_b, "model_b"), (grad_a_path, "grad_state_a"), (grad_b_path, "grad_state_b")]:
        if not Path(p).exists():
            print(f"Missing {name}: {p}. Train with train_with_gradients.py first and set paths in config.")
            return
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load base
    base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map="auto")
    base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    # Load LoRA A, merge_and_unload -> full state A
    model_a = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map="auto")
    model_a = PeftModel.from_pretrained(model_a, str(ckpt_a))
    model_a = model_a.merge_and_unload()
    state_a = model_a.state_dict()
    del model_a
    torch.cuda.empty_cache()

    # Load LoRA B, merge_and_unload -> full state B
    model_b = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map="auto")
    model_b = PeftModel.from_pretrained(model_b, str(ckpt_b))
    model_b = model_b.merge_and_unload()
    state_b = model_b.state_dict()
    del model_b
    torch.cuda.empty_cache()

    # Grad state: LoRA keys -> aggregate to full state keys
    from src.merging.gwm import gradient_weighted_merge, aggregate_lora_grad_to_full_state

    grad_state_a = torch.load(grad_a_path, map_location="cpu", weights_only=True)
    grad_state_b = torch.load(grad_b_path, map_location="cpu", weights_only=True)
    lora_ema_a = grad_state_a.get("ema", {})
    lora_ema_b = grad_state_b.get("ema", {})
    # If keys are already full (e.g. from a different run), use as-is; else aggregate
    if lora_ema_a and not any("lora_" in str(k) for k in lora_ema_a):
        grad_ema_a = lora_ema_a
        grad_ema_b = lora_ema_b
    else:
        grad_ema_a = aggregate_lora_grad_to_full_state(lora_ema_a, base_state)
        grad_ema_b = aggregate_lora_grad_to_full_state(lora_ema_b, base_state)

    merged = gradient_weighted_merge(
        base_state,
        state_a,
        state_b,
        grad_ema_a,
        grad_ema_b,
        lambda_scale=config.get("scaling_factor_lambda", 1.0),
        epsilon=config.get("epsilon", 1e-8),
    )

    # Save merged model (state_dict only; can load with from_pretrained(..., state_dict=merged) into base)
    merged_path = out_dir / "pytorch_model.bin"
    torch.save(merged, merged_path)
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    tokenizer.save_pretrained(out_dir)
    # Save config so it's a valid HuggingFace model dir
    getattr(base, "config", None) and base.config.save_pretrained(out_dir)

    row = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "config": args.config,
        "seed": seed,
        "dry_run": False,
        "output_dir": str(out_dir),
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "merge_results.csv"
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            w.writeheader()
        w.writerow(row)
    print(f"Merged model saved to {out_dir}. Results: {csv_path}")


if __name__ == "__main__":
    main()
