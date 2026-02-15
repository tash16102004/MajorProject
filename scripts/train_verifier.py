#!/usr/bin/env python3
"""
Train the verifier with QLoRA on verification data (classification-like).
Structured output: "SCORE: 0.0" or "SCORE: 1.0" — easy to parse, not free-form.
Right-padding for classification. --dry_run for 10 examples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.verifier_utils import verifier_target_from_label, VERIFIER_OUTPUT_PREFIX


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/qlora_gsm8k.yaml")
    p.add_argument("--verification_data", default="data/verification_gsm8k.jsonl")
    p.add_argument("--output_dir", default="checkpoints/verifier_lora")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_wandb", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    set_seed(args.seed)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import get_peft_model, LoraConfig, TaskType
        from torch.utils.data import Dataset, DataLoader
    except ImportError as e:
        print("Install deps:", e)
        return

    with open(root / args.config) as f:
        config = yaml.safe_load(f)
    model_name = config.get("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

    # Right-padding for classification (Instructions: right-padding for classification)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load verification data (train split only — no test leakage)
    data_path = root / args.verification_data
    if not data_path.exists():
        print(f"Run generate_verification_data.py first to create {data_path}")
        return
    records = []
    with open(data_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if args.dry_run:
        records = records[:10]

    # Input: question + solution. Target: "SCORE: 1.0" or "SCORE: 0.0"
    class VerifierDataset(Dataset):
        def __init__(self, recs, tokenizer, max_length=512):
            self.recs = recs
            self.tok = tokenizer
            self.max_length = max_length

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            r = self.recs[i]
            inp = f"Question: {r['question']}\n\nSolution: {r['solution']}\n\nCorrect?"
            target = verifier_target_from_label(r["correct"])
            full = inp + " " + target
            out = self.tok(
                full,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            out["labels"] = out["input_ids"].clone()
            # Mask loss on input part: only predict the "SCORE: X" part
            prompt_len = len(self.tok(inp, add_special_tokens=True)["input_ids"])
            out["labels"][:, :prompt_len] = -100
            return {k: v.squeeze(0) for k, v in out.items()}

    dataset = VerifierDataset(records, tokenizer)
    dataloader = DataLoader(dataset, batch_size=config.get("batch_size", 4), shuffle=True, num_workers=0)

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

    try:
        from bitsandbytes.optim import AdamW8bit
        opt = AdamW8bit(model.parameters(), lr=config.get("learning_rate", 2e-4))
    except ImportError:
        opt = torch.optim.AdamW(model.parameters(), lr=config.get("learning_rate", 2e-4))

    if not args.no_wandb:
        try:
            import wandb
            wandb.init(project="gradient-drafter-verifier", name="verifier", config={"seed": args.seed, "dry_run": args.dry_run})
        except Exception:
            pass

    epochs = 2 if args.dry_run else config.get("epochs", 3)
    dev = next(model.parameters()).device
    for epoch in range(epochs):
        model.train()
        for batch in dataloader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            if not args.no_wandb:
                try:
                    wandb.log({"loss": out.loss.item()})
                except Exception:
                    pass

    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    if not args.no_wandb:
        try:
            wandb.finish()
        except Exception:
            pass

    row = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "config": args.config,
        "seed": args.seed,
        "dry_run": args.dry_run,
        "output_dir": str(out_dir),
        "verification_data": str(data_path),
    }
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "verifier_training.csv"
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            w.writeheader()
        w.writerow(row)
    print(f"Verifier trained. Results: {csv_path}")


if __name__ == "__main__":
    main()
