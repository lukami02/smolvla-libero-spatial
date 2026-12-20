"""Load per-task prompt variants for spatial-relation ablation experiments."""

from __future__ import annotations

from pathlib import Path

from src.utils import load_yaml

VALID_MODES = ("baseline", "swapped", "omitted")


def load_prompt_variants(yaml_path: str | Path) -> dict[str, dict[str, str]]:
    """Load per-task prompt variants from YAML.

    Expected YAML structure:
      ablations:
        0:
          baseline: "..."
          swapped: "..."
          omitted: "..."
    """
    path = Path(yaml_path)
    raw = load_yaml(path)
    ablations = raw.get("ablations", {})
    normalized: dict[str, dict[str, str]] = {}

    for task_key, variants in ablations.items():
        if not isinstance(variants, dict):
            raise ValueError(f"Expected a mapping for task '{task_key}' in {path}")
        key_str = str(task_key)
        normalized[key_str] = {}
        for mode in VALID_MODES:
            if mode not in variants or variants[mode] is None or not str(variants[mode]).strip():
                raise ValueError(f"Missing or empty '{mode}' prompt for task '{key_str}' in {path}")
            normalized[key_str][mode] = str(variants[mode]).strip()

    return normalized


def get_eval_prompt(variants_map: dict[str, dict[str, str]], task_id: int | str, mode: str) -> str:
    """Return the evaluation prompt for a given task ID and ablation mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Allowed: {VALID_MODES}")
    key_str = str(task_id)
    if key_str not in variants_map:
        raise KeyError(f"Task '{key_str}' not found in prompt configuration.")
    return variants_map[key_str][mode]
