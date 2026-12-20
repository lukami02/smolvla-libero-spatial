# SmolVLA + LIBERO-Spatial Ablation Project

A lightweight project for data inspection, smoke fine-tuning, and evaluation of **SmolVLA** on **LIBERO-Spatial** tasks with spatial-relation prompt ablations.

## Project Structure

- `configs/` — selected LIBERO-Spatial tasks, seed, and prompt ablation definitions
- `src/` — helper modules (seeding, logging, data checks, prompt manipulation)
- `scripts/` — 4-step pipeline (`01_inspect_data.py` → `04_compare_results.py`)
- `notebooks/kaggle_runner.ipynb` — thin notebook for running on Kaggle
- `results/` — output JSON/CSV metric tables

## Quick Start on Kaggle

```bash
# 1. Clone the repository
git clone <YOUR_REPO_URL> smolvla-libero-spatial
cd smolvla-libero-spatial

# 2. Install additional packages
pip install -q -r requirements.txt
```

Run the scripts in order (or via `notebooks/kaggle_runner.ipynb`):

```bash
# Step 1: Demonstration sanity check
python scripts/01_inspect_data.py --data-dir data/libero_spatial --config configs/tasks.yaml

# Step 2: Short smoke fine-tuning run
python scripts/02_smoke_train.py --config configs/tasks.yaml --max-steps 300

# Step 3: Evaluation in LIBERO simulator (baseline vs. swapped vs. omitted prompt)
python scripts/03_eval_rollout.py --tasks-config configs/tasks.yaml --ablation-config configs/prompt_ablations.yaml --ablation baseline
python scripts/03_eval_rollout.py --tasks-config configs/tasks.yaml --ablation-config configs/prompt_ablations.yaml --ablation swapped
python scripts/03_eval_rollout.py --tasks-config configs/tasks.yaml --ablation-config configs/prompt_ablations.yaml --ablation omitted

# Step 4: Merge results into a summary table
python scripts/04_compare_results.py --results-dir results --output results/summary.csv
```
