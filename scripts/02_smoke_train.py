"""02_smoke_train.py: Short smoke fine-tuning run for SmolVLA (a few hundred steps)."""

import argparse
import json
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rotate_180_batch(imgs: np.ndarray) -> np.ndarray:
    """
    Rotate images for 180 degree.
    """
    return imgs[..., ::-1, ::-1, :].copy()

def load_subset_episodes(data_dir: Path, task_names: list[str]) -> list[dict]:
    episodes = []
    hdf5_files = sorted(data_dir.rglob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"File .hdf5 not found in: {data_dir}")

    matched_files = []
    for path in hdf5_files:
        if not task_names or any(t_name in path.stem for t_name in task_names):
            matched_files.append(path)

    if not matched_files:
        matched_files = hdf5_files

    for path in matched_files:
        matched_task = next((t for t in task_names if t in path.stem), path.stem)
        with h5py.File(path, "r") as f:
            data_group = f["data"] if "data" in f else f
            demo_keys = sorted(
                [k for k in data_group.keys() if k.startswith("demo_") or isinstance(data_group[k], h5py.Group)]
            )
            for demo_key in demo_keys:
                demo = data_group[demo_key]
                if "actions" not in demo:
                    continue
                actions = np.asarray(demo["actions"], dtype=np.float32)
                imgs = None
                if "obs" in demo:
                    obs = demo["obs"]
                    for key in ("agentview_rgb", "image", "rgb", "eye_in_hand_rgb"):
                        if key in obs:
                            imgs = np.asarray(obs[key])
                            break
                    if imgs is None:
                        for key in obs.keys():
                            arr = np.asarray(obs[key])
                            if arr.ndim == 4 and arr.shape[-1] in (1, 3):
                                imgs = arr
                                break

                if imgs is None or len(actions) < 2:
                    continue

                T = min(len(actions), len(imgs))
                imgs = rotate_180_batch(imgs[:T])
                actions = actions[:T]

                episodes.append(
                    {
                        "task": matched_task,
                        "episode": demo_key,
                        "images": imgs,    # (T, H, W, C), uint8
                        "actions": actions,  # (T, action_dim), float32
                    }
                )

    if not episodes:
        raise RuntimeError("No valid episode with images and actions has been loaded.")
    return episodes

class TinySmokePolicy(nn.Module):
    """
    Simple test-modul for verification before SmolVLA/LeRobot run.
    """
    def __init__(self, in_channels: int, action_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_dim),
        )

    def forward(self, img_chw: torch.Tensor) -> torch.Tensor:
        feat = self.features(img_chw)
        return self.head(feat)

def sample_batch(episodes: list[dict], batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    imgs_list = []
    acts_list = []
    for _ in range(batch_size):
        ep = random.choice(episodes)
        idx = random.randint(0, len(ep["actions"]) - 1)
        frame = ep["images"][idx].astype(np.float32) / 255.0
        frame_chw = np.transpose(frame, (2, 0, 1))  # (C, H, W)
        imgs_list.append(frame_chw)
        acts_list.append(ep["actions"][idx])

    x = torch.from_numpy(np.stack(imgs_list, axis=0)).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(np.stack(acts_list, axis=0)).to(device=device, dtype=torch.float32)
    return x, y

def main():
    parser = argparse.ArgumentParser(description="Phase I - Small smoke test trening pipeline.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with .hdf5 files")
    parser.add_argument("--config", type=Path, default=Path("configs/tasks.yaml"))
    parser.add_argument("--steps", type=int, default=None, help="Number of steps (override tasks.yaml)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size(override iz tasks.yaml)")
    parser.add_argument("--out-json", type=Path, default=Path("results/02_smoke_train.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    smoke_cfg = cfg.get("smoke_test", {})
    steps = int(args.steps if args.steps is not None else smoke_cfg.get("train_steps", 200))
    batch_size = int(args.batch_size if args.batch_size is not None else smoke_cfg.get("batch_size", 4))

    task_names = [t["name"] for t in cfg.get("tasks", [])]
    episodes = load_subset_episodes(args.data_dir, task_names)

    sample_img = episodes[0]["images"][0]
    in_channels = int(sample_img.shape[-1])
    action_dim = int(episodes[0]["actions"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinySmokePolicy(in_channels=in_channels, action_dim=action_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    model.train()
    losses = []
    start_t = time.perf_counter()

    for step in range(1, steps + 1):
        x, y = sample_batch(episodes, batch_size=batch_size, device=device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            print(f"[smoke {step}/{steps}] loss={loss_val:.6f}")

    elapsed_s = time.perf_counter() - start_t
    report = {
        "status": "ok",
        "device": str(device),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "seed": seed,
        "num_episodes_loaded": len(episodes),
        "image_rotation_deg": 180,
        "image_shape_hwc": list(sample_img.shape),
        "action_dim": action_dim,
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed_s, 3),
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "output_json": str(args.out_json),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Smoke test finished for {elapsed_s:.2f}s. Report: {args.out_json}")


if __name__ == "__main__":
    main()