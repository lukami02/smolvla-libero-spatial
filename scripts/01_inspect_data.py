import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_checks import analyze_episode, save_boundary_frames


def extract_episode_arrays(demo_group: h5py.Group) -> tuple[np.ndarray, np.ndarray | None]:
    actions = np.asarray(demo_group["actions"])
    images = None

    if "obs" in demo_group:
        obs_group = demo_group["obs"]
        preferred_keys = [
            "agentview_rgb",
            "image",
            "rgb",
            "eye_in_hand_rgb",
        ]
        for key in preferred_keys:
            if key in obs_group:
                images = np.asarray(obs_group[key])
                break
        if images is None:
            for key in obs_group.keys():
                arr = np.asarray(obs_group[key])
                if arr.ndim == 4 and arr.shape[-1] in (1, 3):
                    images = arr
                    break

    return actions, images


def inspect_hdf5_file(
    hdf5_path: Path,
    noop_eps: float,
    max_noop_ratio: float,
    max_noop_streak_warn: int = 15,
    save_frames_dir: Path | None = None,
    save_frames_limit: int = 3,
) -> dict:
    episodes_report = []
    ok_count = 0
    flagged_count = 0

    with h5py.File(hdf5_path, "r") as f:
        data_group = f["data"] if "data" in f else f
        demo_keys = sorted(
            [
                k
                for k in data_group.keys()
                if isinstance(data_group[k], h5py.Group) and "actions" in data_group[k]
            ]
        )

        for idx, demo_key in enumerate(demo_keys):
            actions, images = extract_episode_arrays(data_group[demo_key])
            res = analyze_episode(
                actions=actions,
                images=images,
                noop_eps=noop_eps,
                max_noop_ratio=max_noop_ratio,
                max_noop_streak_warn=max_noop_streak_warn,
            )
            res["episode"] = demo_key

            if save_frames_dir is not None and images is not None and idx < save_frames_limit:
                res["saved_frames"] = save_boundary_frames(
                    images=images,
                    out_dir=save_frames_dir / hdf5_path.stem,
                    prefix=demo_key,
                    n_frames=2,
                )

            if res["ok"] and not res["warnings"]:
                ok_count += 1
            else:
                flagged_count += 1

            episodes_report.append(res)

    steps_list = [e["steps"] for e in episodes_report if e["steps"] > 0]
    noop_list = [e["noop_ratio"] for e in episodes_report if e["noop_ratio"] is not None]
    streak_list = [e.get("max_noop_streak", 0) for e in episodes_report if e.get("max_noop_streak") is not None]

    return {
        "file": str(hdf5_path),
        "total_episodes": len(episodes_report),
        "clean_episodes": ok_count,
        "flagged_episodes": flagged_count,
        "mean_steps": round(float(np.mean(steps_list)), 1) if steps_list else 0.0,
        "mean_noop_ratio": round(float(np.mean(noop_list)), 4) if noop_list else None,
        "worst_noop_streak": int(max(streak_list)) if streak_list else 0,
        "episodes": episodes_report,
    }


def main():
    parser = argparse.ArgumentParser(description="Sanity check for LIBERO/HDF5 demonstrations.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing subset .hdf5 files")
    parser.add_argument("--config", type=Path, default=Path("configs/tasks.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("results/01_data_inspection.json"))
    parser.add_argument("--save-frames", action="store_true", help="Save start/end frames to outputs/frames")
    parser.add_argument(
        "--save-frames-limit",
        type=int,
        default=3,
        help="Number of episodes per file to save boundary frames for",
    )
    parser.add_argument(
        "--only-configured",
        action="store_true",
        help="Inspect only the tasks listed in configs/tasks.yaml",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    qc = cfg.get("data_checks", {})
    noop_eps = float(qc.get("noop_eps", 1e-3))
    max_noop_ratio = float(qc.get("max_noop_ratio", 0.35))
    max_noop_streak_warn = int(qc.get("max_noop_streak_warn", 15))

    hdf5_files = sorted(args.data_dir.rglob("*.hdf5"))
    if args.only_configured:
        configured_names = [t["name"] for t in cfg.get("tasks", [])]
        hdf5_files = [p for p in hdf5_files if any(name in p.stem for name in configured_names)]

    if not hdf5_files:
        raise FileNotFoundError(f"No matching .hdf5 files found in: {args.data_dir}")

    frames_dir = Path("outputs/frames") if args.save_frames else None
    summary = []
    for path in hdf5_files:
        report = inspect_hdf5_file(
            hdf5_path=path,
            noop_eps=noop_eps,
            max_noop_ratio=max_noop_ratio,
            max_noop_streak_warn=max_noop_streak_warn,
            save_frames_dir=frames_dir,
            save_frames_limit=args.save_frames_limit,
        )
        summary.append(report)
        print(
            f"[{path.name}] episodes={report['total_episodes']} | "
            f"clean={report['clean_episodes']} | flagged={report['flagged_episodes']} | "
            f"mean_steps={report['mean_steps']} | mean_noop={report['mean_noop_ratio']}"
            f"mean_steps={report['mean_steps']} | mean_noop={report['mean_noop_ratio']} | "
            f"worst_noop_streak={report['worst_noop_streak']}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report saved to: {args.out_json}")


if __name__ == "__main__":
    main()