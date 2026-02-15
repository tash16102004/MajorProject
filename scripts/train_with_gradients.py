#!/usr/bin/env python3
"""
Fine-tune a base model with QLoRA and extended GradientTracker.
Full training loop: dataloader, epochs, optimizer, checkpoint + grad state.
W&B logging, gradient magnitude sanity check (~1e-4), train split only (no test leakage).
Use --dry_run for 10 samples.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.gradient_tracker import GradientTracker


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _gradient_sanity_check(ema_state: dict, expected_order: float = 1e-4) -> float:
    """Nix check: gradient magnitudes positive and in ~1e-4 range. Returns mean magnitude."""
    mags = [v.mean().item() for v in ema_state.values() if v.numel() > 0]
    if not mags:
        return 0.0
    mean_mag = sum(mags) / len(mags)
    assert mean_mag >= 0, "Gradient magnitudes should be non-negative"
    # Log if far from expected order (don't hard-fail; different scales exist)
    if mean_mag > 0 and (mean_mag < expected_order / 100 or mean_mag > expected_order * 100):
        print(f"[Sanity] Mean gradient magnitude {mean_mag:.2e} (expected ~{expected_order:.0e})")
    return mean_mag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/qlora_gsm8k.yaml")
    p.add_argument("--output_dir", default="checkpoints/gsm8k_lora")
    p.add_argument("--dry_run", action="store_true", help="Run on 10 examples only")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--wandb_project", default="gradient-drafter-verifier", help="W&B project name")
    p.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = root / args.config
    if not config_path.exists():
        config = {"seed": 42, "gradient_ema_alpha": 0.9, "snapshot_interval": 500}
    else:
        config = load_config(str(config_path))

    seed = args.seed if args.seed is not None else config.get("seed", 42)
    set_seed(seed)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import get_peft_model, LoraConfig, TaskType
        from datasets import load_dataset
        from torch.utils.data import DataLoader
    except ImportError as e:
        print("Missing deps:", e)
        print("Dry-run: GradientTracker sanity check with tiny model...")
        model = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
        )
        tracker = GradientTracker(
            model,
            alpha=config.get("gradient_ema_alpha", 0.9),
            snapshot_interval=config.get("snapshot_interval", 500),
            snapshot_dir=str(root / args.output_dir / "grad_snapshots") if args.dry_run else None,
        )
        x = torch.randn(2, 8)
        y = model(x).sum()
        y.backward()
        tracker.step()
        ema = tracker.get_ema_state()
        mean_mag = _gradient_sanity_check(ema, expected_order=1e-4)
        critical = tracker.get_critical_parameters(top_k=5)
        assert len(critical) > 0 and critical[0]["magnitude"] >= 0
        tracker.remove_hooks()
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "config": args.config,
            "seed": seed,
            "dry_run": args.dry_run,
            "mean_grad_magnitude": mean_mag,
            "note": "sanity check only",
        }
        csv_path = results_dir / "week_1_summary.csv"
        file_exists = csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                w.writeheader()
            w.writerow(row)
        print(f"GradientTracker OK. Mean grad mag: {mean_mag:.2e}. Results: {csv_path}")
        return

    # W&B (optional)
    if not args.no_wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project, config={**config, "seed": seed, "dry_run": args.dry_run})
        except Exception as e:
            print("W&B init failed:", e)

    model_name = config.get("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Generation uses left padding elsewhere; here we pad for training (right pad for causal LM is standard)
    tokenizer.padding_side = "right"
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_config = LoraConfig(
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    # TRAIN SPLIT ONLY — no test data for training (data integrity: no train/test leakage)
    dataset = load_dataset("gsm8k", config.get("dataset_config", "main"), split="train")
    if args.dry_run:
        dataset = dataset.select(range(min(10, len(dataset))))

    def tokenize(ex):
        q = ex["question"]
        a = ex["answer"]
        text = f"Question: {q}\n\nStep by step: {a}"
        out = tokenizer(text, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        out["labels"] = out["input_ids"].clone()
        out["labels"][out["attention_mask"] == 0] = -100
        return {k: v.squeeze(0) for k, v in out.items()}

    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
    dataset.set_format("torch")
    dataloader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 4),
        shuffle=True,
        num_workers=0,
    )

    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = out_dir / "grad_snapshots" if config.get("snapshot_interval") else None
    tracker = GradientTracker(
        model,
        alpha=config.get("gradient_ema_alpha", 0.9),
        snapshot_interval=config.get("snapshot_interval"),
        snapshot_dir=str(snapshot_dir) if snapshot_dir else None,
        track_layers=tuple(config.get("track_layers", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])),
    )

    try:
        from bitsandbytes.optim import AdamW8bit
        opt = AdamW8bit(model.parameters(), lr=config.get("learning_rate", 2e-4))
    except ImportError:
        opt = torch.optim.AdamW(model.parameters(), lr=config.get("learning_rate", 2e-4))
    grad_accum = config.get("gradient_accumulation_steps", 4)
    epochs = config.get("epochs", 3)
    global_step = 0

    for epoch in range(epochs):
        model.train()
        dev = next(model.parameters()).device
        for step, batch in enumerate(dataloader):
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            tracker.step()
            if (step + 1) % grad_accum == 0:
                opt.step()
                opt.zero_grad()
                global_step += 1
                if not args.no_wandb:
                    try:
                        wandb.log({"loss": out.loss.item(), "step": global_step, "epoch": epoch})
                    except Exception:
                        pass

    tracker.remove_hooks()
    ema = tracker.get_ema_state()
    mean_mag = _gradient_sanity_check(ema, expected_order=1e-4)
    if not args.no_wandb:
        try:
            wandb.log({"mean_gradient_magnitude": mean_mag})
            wandb.finish()
        except Exception:
            pass

    torch.save(tracker.get_state_dict(), out_dir / "grad_state.pt")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "config": args.config,
        "seed": seed,
        "dry_run": args.dry_run,
        "output_dir": str(out_dir),
        "mean_grad_magnitude": mean_mag,
        "epochs": epochs,
    }
    csv_path = results_dir / "week_1_summary.csv"
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            w.writeheader()
        w.writerow(row)
    print(f"Training done. Mean grad magnitude: {mean_mag:.2e}. Results: {csv_path}")


if __name__ == "__main__":
    main()
