# Gradient-Informed Drafter-Verifier Merging

Two LLMs working together: a **Drafter** (generates answers) and a **Verifier** (checks correctness and hallucination). Both are created by merging multiple fine-tuned models with gradient-based weighting—Drafter prioritizes generation-important parameters, Verifier prioritizes verification-important parameters.

## Setup

```bash
cd gradient-drafter-verifier
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Structure

- `src/data` — data loading and verification dataset generation
- `src/training` — fine-tuning with gradient tracking
- `src/merging` — gradient-weighted merging (GWM)
- `src/inference` — generation and verification
- `src/evaluation` — metrics and benchmarks
- `src/analysis` — gradient analysis and visualization
- `configs/` — YAML configs for training, merging, evaluation
- `scripts/` — runnable scripts (use `--dry_run` for quick checks)
- `notebooks/` — exploratory analysis
- `results/` — CSV outputs with full metadata
- `checkpoints/` — model checkpoints
- `data/` — datasets

## Key technical choices

- **Base models:** TinyLlama-1.1B, Phi-2
- **Fine-tuning:** QLoRA (rank 16, alpha 32), 3 epochs, AdamW (paged 8-bit)
- **Gradient EMA α:** 0.9
- **Reproducibility:** All scripts set random seed; results saved as CSV with config, seed, timestamp.

## Quick check

```bash
python scripts/train_with_gradients.py --dry_run
python scripts/generate_verification_data.py --dry_run
python scripts/train_verifier.py --dry_run
python scripts/run_merge.py --dry_run
```

- **W&B:** Training and verifier scripts log to Weights & Biases (`--no_wandb` to disable). Share the project link with Nix.
- **Padding:** Generation scripts use left-padding; verifier/training use right-padding (classification).
