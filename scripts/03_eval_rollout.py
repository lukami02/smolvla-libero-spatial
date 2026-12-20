"""03_eval_rollout.py: Evaluate a SmolVLA checkpoint in LIBERO-Spatial with prompt ablations."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import imageio
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for libero_candidate in (PROJECT_ROOT / "LIBERO", Path("/kaggle/working/LIBERO")):
    if libero_candidate.exists() and str(libero_candidate) not in sys.path:
        sys.path.insert(0, str(libero_candidate))

from src.prompt_utils import VALID_MODES, get_eval_prompt, load_prompt_variants
from src.utils import load_yaml, save_json, set_seed, setup_logging


def rot180_hwc(img: np.ndarray) -> np.ndarray:
    """Rotate a single (H, W, C) image by 180 degrees to match training orientation."""
    return img[::-1, ::-1, :].copy()


def import_smolvla_policy():
    """Import SmolVLAPolicy across LeRobot package layouts."""
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy


def obs_to_policy_batch(
    obs: dict,
    prompt: str,
    device: torch.device,
) -> dict:
    """Convert raw LIBERO observation dict into the batch format expected by SmolVLAPolicy."""
    cam1 = obs.get("agentview_image")
    cam2 = obs.get("robot0_eye_in_hand_image", cam1)

    if cam1 is None:
        raise KeyError(f"Could not find 'agentview_image' in obs keys: {list(obs.keys())}")

    cam1_rot = rot180_hwc(np.asarray(cam1))
    cam2_rot = rot180_hwc(np.asarray(cam2))

    def to_chw_tensor(img_hwc: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(img_hwc).permute(2, 0, 1).float() / 255.0
        return t.unsqueeze(0).to(device)

    if "robot0_eef_pos" in obs and "robot0_eef_quat" in obs and "robot0_gripper_qpos" in obs:
        import robosuite.utils.transform_utils as T

        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)
        eef_axisangle = np.asarray(T.quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32).reshape(-1)
        gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
        state_vec = np.concatenate([eef_pos, eef_axisangle, gripper], axis=0)
    else:
        state_vec = np.zeros((8,), dtype=np.float32)

    state_tensor = torch.from_numpy(state_vec).unsqueeze(0).to(device)

    return {
        "observation.images.camera1": to_chw_tensor(cam1_rot),
        "observation.images.camera2": to_chw_tensor(cam2_rot),
        "observation.state": state_tensor,
        "task": [prompt],
    }


def evaluate_task(
    policy,
    task_suite,
    task_id: int,
    task_name: str,
    prompt: str,
    num_episodes: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    video_dir: Path | None = None,
) -> dict:
    from libero.libero.envs import OffScreenRenderEnv

    bddl_file = task_suite.get_task_bddl_file_path(task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=128,
        camera_widths=128,
    )
    init_states = task_suite.get_task_init_states(task_id)

    successes = []
    step_counts = []

    for ep in range(num_episodes):
        env.seed(seed + ep)
        obs = env.reset()
        if init_states is not None and len(init_states) > 0:
            obs = env.set_init_state(init_states[ep % len(init_states)])

        if hasattr(policy, "reset"):
            policy.reset()

        frames = []
        done = False
        success = False
        t = 0

        # Wait a few zero-action steps so objects settle after reset
        # LIBERO convention: zero motion, gripper open (-1)
        dummy_action = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        for _ in range(10):
            obs, _, _, _ = env.step(dummy_action)

        while t < max_steps:
            batch = obs_to_policy_batch(obs, prompt=prompt, device=device)
            with torch.inference_mode():
                action_tensor = policy.select_action(batch)
            action = action_tensor.squeeze(0).detach().cpu().numpy()

            obs, reward, done, info = env.step(action)
            t += 1

            if video_dir is not None and ep == 0 and "agentview_image" in obs:
                frames.append(rot180_hwc(np.asarray(obs["agentview_image"])))

            if done or reward > 0:
                success = bool(reward > 0 or info.get("success", False))
                break

        successes.append(int(success))
        step_counts.append(t)

        if video_dir is not None and ep == 0 and frames:
            video_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = video_dir / f"task{task_id}_{task_name[:30]}_ep0.mp4"
            imageio.mimsave(out_mp4, frames, fps=20)

    env.close()

    return {
        "task_id": task_id,
        "task_name": task_name,
        "prompt": prompt,
        "num_episodes": num_episodes,
        "successes": int(sum(successes)),
        "success_rate": round(float(np.mean(successes)), 4),
        "mean_steps": round(float(np.mean(step_counts)), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SmolVLA in LIBERO-Spatial with prompt ablations.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to fine-tuned LeRobot pretrained_model directory",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/tasks.yaml")
    parser.add_argument("--ablations", type=Path, default=PROJECT_ROOT / "configs/prompt_ablations.yaml")
    parser.add_argument("--mode", type=str, choices=VALID_MODES, default="baseline")
    parser.add_argument("--episodes", type=int, default=None, help="Eval episodes per task (override config)")
    parser.add_argument("--max-steps", type=int, default=220, help="Max env steps per episode")
    parser.add_argument("--save-videos", action="store_true", help="Save ep0 video per task to outputs/eval_videos")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    variants_map = load_prompt_variants(args.ablations)
    default_eps = cfg.get("smoke_test", {}).get("eval_episodes_per_task", 3)
    num_episodes = int(args.episodes if args.episodes is not None else default_eps)

    out_json = args.out_json or (PROJECT_ROOT / f"results/03_eval_{args.mode}.json")
    video_dir = (PROJECT_ROOT / f"outputs/eval_videos/{args.mode}") if args.save_videos else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading SmolVLAPolicy from %s on %s ...", args.checkpoint, device)
    SmolVLAPolicy = import_smolvla_policy()
    policy = SmolVLAPolicy.from_pretrained(str(args.checkpoint))
    policy.to(device)
    policy.eval()

    from libero.libero import benchmark

    suite_name = cfg.get("suite", "libero_spatial")
    task_suite = benchmark.get_benchmark_dict()[suite_name]()

    task_results = []
    start_t = time.perf_counter()

    for t_cfg in cfg.get("tasks", []):
        tid = int(t_cfg["id"])
        tname = str(t_cfg["name"])
        suite_names = task_suite.get_task_names()
        if tname not in suite_names:
            raise ValueError(f"Task '{tname}' not found in suite '{suite_name}'.")
        suite_tid = suite_names.index(tname)
        if suite_tid != tid:
            logger.warning("tasks.yaml id=%d but suite index=%d for '%s'; using suite index.", tid, suite_tid, tname)
        prompt = get_eval_prompt(variants_map, tid, args.mode)
        logger.info("[%s] Task %d: '%s'", args.mode, tid, prompt)

        res = evaluate_task(
            policy=policy,
            task_suite=task_suite,
            task_id=suite_tid,
            task_name=tname,
            prompt=prompt,
            num_episodes=num_episodes,
            max_steps=args.max_steps,
            seed=seed,
            device=device,
            video_dir=video_dir,
        )
        task_results.append(res)
        logger.info(
            "  -> SR=%.1f%% (%d/%d) | mean_steps=%.1f",
            res["success_rate"] * 100.0,
            res["successes"],
            res["num_episodes"],
            res["mean_steps"],
        )

    elapsed_s = round(time.perf_counter() - start_t, 2)
    overall_sr = round(float(np.mean([r["success_rate"] for r in task_results])), 4) if task_results else 0.0

    report = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint),
        "suite": suite_name,
        "seed": seed,
        "episodes_per_task": num_episodes,
        "max_steps": args.max_steps,
        "overall_success_rate": overall_sr,
        "elapsed_seconds": elapsed_s,
        "tasks": task_results,
    }
    save_json(report, out_json)
    logger.info("Evaluation finished in %.2fs | overall_sr=%.1f%% | saved to %s", elapsed_s, overall_sr * 100.0, out_json)


if __name__ == "__main__":
    main()