"""02.5_smoke_train.py: Smoke fine-tuning of SmolVLA using LeRobot."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_yaml, save_json, set_seed, setup_logging


def resolve_lerobot_train_entry() -> list[str]:
    """Resolve the LeRobot training CLI entrypoint across LeRobot versions."""
    cli_bin = Path(sys.executable).parent / "lerobot-train"
    if cli_bin.exists():
        return [str(cli_bin)]
    which_bin = shutil.which("lerobot-train")
    if which_bin:
        return [which_bin]
    if importlib.util.find_spec("lerobot.scripts.lerobot_train") is not None:
        return [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    return [sys.executable, "-m", "lerobot.scripts.train"]


def build_lerobot_train_cmd(
    model_id: str,
    dataset_repo_id: str,
    output_dir: Path,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the LeRobot CLI command for smoke fine-tuning SmolVLA."""
    cmd = [
        *resolve_lerobot_train_entry(),
        f"--policy.path={model_id}",
        f"--dataset.repo_id={dataset_repo_id}",
        f"--output_dir={output_dir}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--optimizer.lr={lr}",
        f"--seed={seed}",
        "--save_checkpoint=true",
        f"--save_freq={steps}",
        "--policy.push_to_hub=false",
        "--wandb.enable=false",
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke fine-tuning of SmolVLA with LeRobot.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/tasks.yaml")
    parser.add_argument("--model-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--dataset-repo-id", type=str, default="HuggingFaceVLA/libero")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/lerobot_smolvla_smoke")
    parser.add_argument("--steps", type=int, default=None, help="Training steps (overrides tasks.yaml)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (overrides tasks.yaml)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results/02.5_smoke_train.json")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing output_dir before starting LeRobot.")
    parser.add_argument("--dry-run", action="store_true", help="Print the LeRobot command without running training.")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra flags forwarded to LeRobot.")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    smoke_cfg = cfg.get("smoke_test", {})
    steps = int(args.steps if args.steps is not None else smoke_cfg.get("train_steps", 300))
    batch_size = int(args.batch_size if args.batch_size is not None else smoke_cfg.get("batch_size", 4))

    if args.overwrite and args.output_dir.exists():
        logger.info("Removing existing output_dir: %s", args.output_dir)
        shutil.rmtree(args.output_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_lerobot_train_cmd(
        model_id=args.model_id,
        dataset_repo_id=args.dataset_repo_id,
        output_dir=args.output_dir,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        seed=seed,
        extra_args=args.extra_args,
    )
    logger.info("LeRobot command: %s", " ".join(cmd))

    start_t = time.perf_counter()
    status = "dry_run"
    if not args.dry_run:
        run_env = os.environ.copy()
        run_env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        proc = subprocess.run(cmd, check=False, env=run_env)
        status = "ok" if proc.returncode == 0 else f"failed_rc_{proc.returncode}"
        if proc.returncode != 0:
            logger.error("LeRobot training exited with return code %d.", proc.returncode)
    elapsed_s = round(time.perf_counter() - start_t, 3)

    save_json(
        {
            "status": status,
            "model_id": args.model_id,
            "dataset_repo_id": args.dataset_repo_id,
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": args.lr,
            "seed": seed,
            "elapsed_seconds": elapsed_s,
            "output_dir": str(args.output_dir),
            "command": cmd,
        },
        args.out_json,
    )
    logger.info("Saved LeRobot smoke training report to: %s", args.out_json)


if __name__ == "__main__":
    main()
