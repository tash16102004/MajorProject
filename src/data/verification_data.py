"""
Verification data generator for the verifier model.

Uses GSM8K training questions; generates multiple candidate solutions with the
base (unfine-tuned) model at different temperatures; labels each as correct/incorrect
by comparing extracted final answer to ground truth. Saves JSONL.

Temperatures (0.3, 0.5, 0.7, 0.9, 1.1) give diversity: low = near-correct,
high = obviously wrong, mid = subtle errors (most valuable for verification).
"""

from __future__ import annotations

import json
import re
import argparse
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# Default temperatures for diversity
DEFAULT_TEMPERATURES = (0.3, 0.5, 0.7, 0.9, 1.1)

# GSM8K answer format: #### 123 or final number before end
GSM8K_ANSWER_PATTERN = re.compile(r"####\s*(-?[\d,]+(?:\.[\d]+)?)|(?:answer is|=\s*)(-?[\d,]+(?:\.[\d]+)?)\s*$", re.IGNORECASE | re.MULTILINE)
FALLBACK_NUMBER = re.compile(r"-?[\d,]+(?:\.[\d]+)?\s*$")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from model output (GSM8K style)."""
    if not text or not text.strip():
        return None
    # Prefer #### 123 format
    m = GSM8K_ANSWER_PATTERN.search(text)
    if m:
        g = m.group(1) or m.group(2)
        if g:
            return g.strip().replace(",", "")
    # Last number in text
    numbers = FALLBACK_NUMBER.findall(text)
    if numbers:
        return numbers[-1].strip().replace(",", "")
    return None


def normalize_answer(s: str) -> str:
    """Normalize for comparison."""
    if s is None:
        return ""
    s = str(s).strip().lower().replace(",", "")
    try:
        return str(float(s))
    except ValueError:
        return s


def is_correct(extracted: str | None, ground_truth: str) -> bool:
    """Compare extracted answer to ground truth (numeric)."""
    if extracted is None:
        return False
    return normalize_answer(extracted) == normalize_answer(ground_truth)


def get_gsm8k_ground_truth(example: dict) -> str:
    """GSM8K 'answer' field is like '#### 42'."""
    raw = example.get("answer", "")
    return extract_gsm8k_answer("#### " + raw) or raw.strip()


def generate_verification_dataset(
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    output_path: str | Path = "data/verification_gsm8k.jsonl",
    temperatures: tuple[float, ...] = DEFAULT_TEMPERATURES,
    max_samples: int | None = None,
    max_new_tokens: int = 256,
    seed: int = 42,
    device: str | None = None,
    dry_run: bool = False,
) -> str:
    """
    Generate verification dataset: for each GSM8K train question, sample at each
    temperature, extract answer, label correct/incorrect. Write JSONL.

    Each line is a JSON object with:
    - question: str
    - solution: str (model output)
    - extracted_answer: str | null
    - ground_truth: str
    - correct: bool
    - temperature: float
    - model_name: str
    - (optional) error_type: str for future taxonomy
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Left-padding for generation (Instructions: left-padding for generation)
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()

    # TRAIN SPLIT ONLY — used to generate verifier training data; no test split (no train/test leakage)
    ds = load_dataset("gsm8k", "main", split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    if dry_run:
        ds = ds.select(range(min(10, len(ds))))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out_file = Path(output_path)

    with open(out_file, "w") as f:
        for example in tqdm(ds, desc="Verification data"):
            question = example.get("question", "")
            ground_truth = get_gsm8k_ground_truth(example)
            prompt = f"Question: {question}\n\nLet's think step by step.\n\n"
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            for temp in temperatures:
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temp,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                solution = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                extracted = extract_gsm8k_answer(solution)
                correct = is_correct(extracted, ground_truth)
                record = {
                    "question": question,
                    "solution": solution,
                    "extracted_answer": extracted,
                    "ground_truth": ground_truth,
                    "correct": correct,
                    "temperature": temp,
                    "model_name": model_name,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return str(out_file.absolute())


def main():
    p = argparse.ArgumentParser(description="Generate verification dataset (GSM8K, multi-temperature).")
    p.add_argument("--model_name", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", help="Base model")
    p.add_argument("--output_path", default="data/verification_gsm8k.jsonl", help="Output JSONL path")
    p.add_argument("--temperatures", nargs="+", type=float, default=list(DEFAULT_TEMPERATURES))
    p.add_argument("--max_samples", type=int, default=None, help="Cap train samples (default: all)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true", help="Run on 10 examples only")
    args = p.parse_args()
    path = generate_verification_dataset(
        model_name=args.model_name,
        output_path=args.output_path,
        temperatures=tuple(args.temperatures),
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(f"Wrote verification data to {path}")


if __name__ == "__main__":
    main()
