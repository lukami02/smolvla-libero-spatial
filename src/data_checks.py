"""Helper functions for demonstration sanity checks and saving sample frames."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

import numpy as np

def _max_consecutive_true(mask: np.ndarray) -> int:
    """Return the longest streak of consecutive True values in a 1D boolean array."""
    max_streak = 0
    current = 0
    for flag in mask:
        if flag:
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return max_streak


def analyze_episode(
    actions: np.ndarray,
    images: np.ndarray | None = None,
    noop_eps: float = 1e-3,
    min_steps: int = 5,
    max_noop_ratio: float = 0.35,
    max_noop_streak_warn: int = 15,
) -> dict:
    """
    actions: (T, action_dim)
    images: (T, H, W, C) or (T, C, H, W)
    """
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[0] < min_steps:
        return {
            "ok": False,
            "steps": 0 if actions.ndim < 2 else int(actions.shape[0]),
            "noop_ratio": None,
            "warnings": [f"Episode too short or invalid shape (shape={actions.shape})"],
        }

    if not np.all(np.isfinite(actions)):
        return {
            "ok": False,
            "steps": int(actions.shape[0]),
            "noop_ratio": None,
            "warnings": ["Actions contain NaN or Inf values"],
        }

    warnings = []

    motion_part = actions[:, :-1] if actions.shape[1] > 1 else actions
    step_norms = np.linalg.norm(motion_part, axis=-1)
    is_noop = step_norms < noop_eps
    noop_ratio = float(np.mean(is_noop))
    max_noop_streak = _max_consecutive_true(is_noop)

    if noop_ratio > max_noop_ratio:
        warnings.append(f"High percent no-op steps: {noop_ratio:.1%}")
    if max_noop_streak >= max_noop_streak_warn:
        warnings.append(f"Long consecutive no-op stall: {max_noop_streak} steps")

    img_info = None
    if images is not None:
        imgs = np.asarray(images)
        if not np.all(np.isfinite(imgs)):
            return {
                "ok": False,
                "steps": int(actions.shape[0]),
                "noop_ratio": round(noop_ratio, 4),
                "warnings": warnings + ["Pictures contain NaN or Inf values"],
            }
        img_info = {
            "shape": list(imgs.shape),
            "dtype": str(imgs.dtype),
            "min": float(imgs.min()),
            "max": float(imgs.max()),
        }

    return {
        "ok": True,
        "steps": int(actions.shape[0]),
        "noop_ratio": round(noop_ratio, 4),
        "max_noop_streak": max_noop_streak,
        "images": img_info,
        "warnings": warnings,
    }

def save_boundary_frames(
    images: np.ndarray,
    out_dir: Path,
    prefix: str,
    n_frames: int = 3,
) -> list[str]:
    """
    Keep first and last n_frames pictures from episode.
    """
    imgs = np.asarray(images)
    if imgs.ndim != 4 or imgs.shape[0] == 0:
        return []
    
    if imgs.shape[1] in (1, 3) and imgs.shape[-1] not in (1, 3):
        imgs = np.transpose(imgs, (0, 2, 3, 1))

    out_dir.mkdir(parents=True, exist_ok=True)
    T = imgs.shape[0]
    k = min(n_frames, T)
    indices = list(range(k)) + list(range(max(0, T - k), T))
    indices = sorted(set(indices))

    saved_paths = []
    for idx in indices:
        frame = imgs[idx]
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)

        path = out_dir / f"{prefix}_t{idx:04d}.png"
        Image.fromarray(frame).save(path)
        saved_paths.append(str(path))

    return saved_paths
