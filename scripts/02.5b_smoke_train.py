"""02.5b_smoke_train.py: Build a local LeRobotDataset from HDF5 demos and smoke-train SmolVLA."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_yaml, save_json, set_seed, setup_logging


def rotate_180_batch(imgs: np.ndarray) -> np.ndarray:
    """Rotate a batch of (T, H, W, C) images by 180 degrees."""
    return imgs[..., ::-1, ::-1, :].copy()


def import_lerobot_dataset():
    """Import LeRobotDataset across LeRobot package layouts."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset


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


def _extract_state(obs_group: h5py.Group, num_steps: int, logger=None) -> np.ndarray:
    """Extract robot proprioceptive state from a LIBERO HDF5 obs group."""
    if "robot_states" in obs_group:
        return np.asarray(obs_group["robot_states"], dtype=np.float32)[:num_steps]
    parts = []
    for key in ("ee_states", "gripper_states"):
        if key in obs_group:
            arr = np.asarray(obs_group[key], dtype=np.float32)[:num_steps]
            if arr.ndim == 1:
                arr = arr[:, None]
            parts.append(arr)
    if parts:
        return np.concatenate(parts, axis=-1)
    if "joint_states" in obs_group:
        return np.asarray(obs_group["joint_states"], dtype=np.float32)[:num_steps]
    if logger is not None:
        logger.warning("No proprioceptive state keys found in obs; falling back to zeros (dim=8).")
    return np.zeros((num_steps, 8), dtype=np.float32)


def load_hdf5_episodes(
    data_dir: Path,
    task_map: dict[str, str],
    max_episodes_per_task: int | None = None,
    logger=None,
) -> list[dict]:
    """Load episodes from local LIBERO HDF5 files matching tasks in tasks.yaml."""
    hdf5_files = sorted(data_dir.rglob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No .hdf5 files found in: {data_dir}")

    task_names = list(task_map.keys())
    matched_files = [p for p in hdf5_files if not task_names or any(t in p.stem for t in task_names)]
    if not matched_files:
        matched_files = hdf5_files

    episodes: list[dict] = []
    for path in matched_files:
        matched_task_name = next((t for t in task_names if t in path.stem), path.stem)
        instruction = task_map.get(matched_task_name, matched_task_name.replace("_", " "))

        with h5py.File(path, "r") as f:
            data_group = f["data"] if "data" in f else f
            demo_keys = sorted(
                [k for k in data_group.keys() if isinstance(data_group[k], h5py.Group) and "actions" in data_group[k]]
            )
            if max_episodes_per_task is not None:
                demo_keys = demo_keys[:max_episodes_per_task]

            for demo_key in demo_keys:
                demo = data_group[demo_key]
                actions = np.asarray(demo["actions"], dtype=np.float32)
                if "obs" not in demo or len(actions) < 2:
                    continue

                obs = demo["obs"]
                cam1 = None
                for key in ("agentview_rgb", "image", "rgb"):
                    if key in obs:
                        cam1 = np.asarray(obs[key])
                        break
                if cam1 is None:
                    continue

                if "eye_in_hand_rgb" in obs:
                    cam2 = np.asarray(obs["eye_in_hand_rgb"])
                else:
                    if logger is not None:
                        logger.warning("[%s/%s] Missing 'eye_in_hand_rgb'; duplicating primary camera.", path.name, demo_key)
                    cam2 = cam1
                T = min(len(actions), len(cam1), len(cam2))
                cam1 = rotate_180_batch(cam1[:T])
                cam2 = rotate_180_batch(cam2[:T])
                states = _extract_state(obs, T, logger=logger)
                actions = actions[:T]

                episodes.append(
                    {
                        "task": instruction,
                        "episode": demo_key,
                        "cam1": cam1,
                        "cam2": cam2,
                        "state": states,
                        "actions": actions,
                    }
                )

    if not episodes:
        raise RuntimeError(f"No valid episodes loaded from {data_dir}")
    return episodes


def build_local_lerobot_dataset(
    episodes: list[dict],
    dataset_root: Path,
    repo_id: str,
    fps: int = 20,
    overwrite: bool = False,
    logger=None,
) -> Path:
    """Convert loaded HDF5 episodes into a local LeRobotDataset on disk."""
    LeRobotDataset = import_lerobot_dataset()
    marker = dataset_root / ".complete"

    if dataset_root.exists():
        if not overwrite and marker.exists():
            if logger is not None:
                logger.info("Reusing completed LeRobotDataset at: %s", dataset_root)
            return dataset_root
        if logger is not None and not overwrite and not marker.exists():
            logger.warning("Found incomplete dataset at %s (missing .complete); rebuilding.", dataset_root)
        shutil.rmtree(dataset_root)

    sample = episodes[0]
    h1, w1, c1 = sample["cam1"].shape[1:]
    h2, w2, c2 = sample["cam2"].shape[1:]
    state_dim = sample["state"].shape[-1]
    action_dim = sample["actions"].shape[-1]

    features = {
        "observation.images.camera1": {
            "dtype": "image",
            "shape": (h1, w1, c1),
            "names": ["height", "width", "channels"],
        },
        "observation.images.camera2": {
            "dtype": "image",
            "shape": (h2, w2, c2),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": ["action"],
        },
    }

    create_sig = inspect.signature(LeRobotDataset.create).parameters
    create_kwargs = {
        "repo_id": repo_id,
        "fps": fps,
        "root": dataset_root,
        "features": features,
    }
    if "robot_type" in create_sig:
        create_kwargs["robot_type"] = "panda"
    if "use_videos" in create_sig:
        create_kwargs["use_videos"] = False

    dataset = LeRobotDataset.create(**create_kwargs)
    add_frame_takes_task = "task" in inspect.signature(dataset.add_frame).parameters
    save_ep_takes_task = "task" in inspect.signature(dataset.save_episode).parameters

    for ep in episodes:
        T = len(ep["actions"])
        for t in range(T):
            frame = {
                "observation.images.camera1": ep["cam1"][t],
                "observation.images.camera2": ep["cam2"][t],
                "observation.state": ep["state"][t],
                "action": ep["actions"][t],
            }
            if add_frame_takes_task:
                dataset.add_frame(frame, task=ep["task"])
            else:
                if not save_ep_takes_task:
                    frame["task"] = ep["task"]
                dataset.add_frame(frame)

        if save_ep_takes_task:
            dataset.save_episode(task=ep["task"])
        else:
            dataset.save_episode()

    if hasattr(dataset, "finalize"):
        dataset.finalize()

    marker.write_text("ok\n", encoding="utf-8")
    return dataset_root


def verify_local_lerobot_dataset(repo_id: str, dataset_root: Path, logger=None) -> dict:
    """Reload the local LeRobotDataset and verify frame count and task instruction."""
    LeRobotDataset = import_lerobot_dataset()
    ds = LeRobotDataset(repo_id=repo_id, root=dataset_root)
    if len(ds) == 0:
        raise RuntimeError(f"Reloaded LeRobotDataset at {dataset_root} is empty.")
    sample = ds[0]
    info = {
        "num_frames": len(ds),
        "sample_keys": sorted(sample.keys()),
        "sample_task": str(sample.get("task", "")),
    }
    if logger is not None:
        logger.info(
            "Verified local LeRobotDataset: frames=%d | task='%s' | keys=%s",
            info["num_frames"],
            info["sample_task"],
            info["sample_keys"],
        )
    if not info["sample_task"]:
        raise RuntimeError(f"Reloaded LeRobotDataset at {dataset_root} has an empty 'task' field.")
    return info


def build_lerobot_train_cmd(
    model_id: str,
    repo_id: str,
    dataset_root: Path,
    output_dir: Path,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the LeRobot CLI command using the local LeRobotDataset root."""
    cmd = [
        *resolve_lerobot_train_entry(),
        f"--policy.path={model_id}",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root}",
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
    parser = argparse.ArgumentParser(
        description="Build a local LeRobotDataset from HDF5 demos and smoke-train SmolVLA."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with subset .hdf5 files")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/tasks.yaml")
    parser.add_argument("--model-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--repo-id", type=str, default="local/libero_spatial_subset")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data/lerobot_spatial_subset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/lerobot_smolvla_local_smoke")
    parser.add_argument("--max-episodes-per-task", type=int, default=5, help="Limit demos per task for fast smoke test")
    parser.add_argument("--steps", type=int, default=None, help="Training steps (overrides tasks.yaml)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (overrides tasks.yaml)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results/02.5b_smoke_train.json")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild dataset_dir and overwrite output_dir if present")
    parser.add_argument("--dry-run", action="store_true", help="Convert dataset (or skip) and print train command")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra flags forwarded to LeRobot.")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    smoke_cfg = cfg.get("smoke_test", {})
    steps = int(args.steps if args.steps is not None else smoke_cfg.get("train_steps", 300))
    batch_size = int(args.batch_size if args.batch_size is not None else smoke_cfg.get("batch_size", 4))

    task_map = {t["name"]: t["instruction"] for t in cfg.get("tasks", [])}
    logger.info("Loading HDF5 episodes from: %s", args.data_dir)
    episodes = load_hdf5_episodes(
        data_dir=args.data_dir,
        task_map=task_map,
        max_episodes_per_task=args.max_episodes_per_task,
        logger=logger,
    )
    logger.info("Loaded %d episodes. Building LeRobotDataset at: %s", len(episodes), args.dataset_dir)

    dataset_check = None
    if not args.dry_run:
        build_local_lerobot_dataset(
            episodes=episodes,
            dataset_root=args.dataset_dir,
            repo_id=args.repo_id,
            fps=20,
            overwrite=args.overwrite,
            logger=logger,
        )
        dataset_check = verify_local_lerobot_dataset(
            repo_id=args.repo_id,
            dataset_root=args.dataset_dir,
            logger=logger,
        )

    if args.overwrite and args.output_dir.exists():
        logger.info("Removing existing output_dir: %s", args.output_dir)
        shutil.rmtree(args.output_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_lerobot_train_cmd(
        model_id=args.model_id,
        repo_id=args.repo_id,
        dataset_root=args.dataset_dir,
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
            "repo_id": args.repo_id,
            "dataset_dir": str(args.dataset_dir),
            "dataset_check": dataset_check,
            "num_episodes": len(episodes),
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
    logger.info("Saved report to: %s", args.out_json)


if __name__ == "__main__":
    main()
