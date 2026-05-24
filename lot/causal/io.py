"""Filesystem helpers for C-LoT outputs."""

from __future__ import annotations

import json
import os
from glob import glob
from typing import Any, Dict, Iterable, List, Optional


def model_short_name(model_name: str) -> str:
    """Return the filename-safe short model name used by the original LoT code."""
    return model_name.split("/")[-1] if "/" in model_name else model_name


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: str, data: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def causal_dir(save_root: str, dataset_name: str) -> str:
    return os.path.join(save_root, dataset_name, "causal")


def repair_dir(save_root: str, dataset_name: str) -> str:
    return os.path.join(save_root, dataset_name, "repair")


def tables_dir(save_root: str, dataset_name: str) -> str:
    return os.path.join(save_root, dataset_name, "tables")


def thoughts_path(
    save_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    example_id: int,
) -> str:
    short = model_short_name(model_name)
    return os.path.join(
        save_root,
        dataset_name,
        "thoughts",
        f"{short}--{method}--{dataset_name}--{example_id}.json",
    )


def causal_path(
    save_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    example_id: int,
) -> str:
    short = model_short_name(model_name)
    return os.path.join(
        causal_dir(save_root, dataset_name),
        f"{short}--{method}--{dataset_name}--{example_id}.causal.json",
    )


def repair_path(
    save_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    example_id: int,
) -> str:
    short = model_short_name(model_name)
    return os.path.join(
        repair_dir(save_root, dataset_name),
        f"{short}--{method}--{dataset_name}--{example_id}.repair.json",
    )


def iter_json_files(
    directory: str,
    suffix: str,
    model_name: Optional[str] = None,
    method: Optional[str] = None,
    dataset_name: Optional[str] = None,
) -> List[str]:
    """List matching C-LoT files in deterministic order."""
    if not os.path.isdir(directory):
        return []
    prefix_parts = []
    if model_name:
        prefix_parts.append(model_short_name(model_name))
    if method:
        prefix_parts.append(method)
    if dataset_name:
        prefix_parts.append(dataset_name)
    prefix = "--".join(prefix_parts)
    pattern = f"{prefix}--*{suffix}" if prefix else f"*{suffix}"
    files = glob(os.path.join(directory, pattern))

    def sort_key(path: str) -> tuple[int, str]:
        stem = os.path.basename(path)
        try:
            idx = int(stem.split("--")[-1].split(".")[0])
        except (ValueError, IndexError):
            idx = -1
        return idx, stem

    return sorted(files, key=sort_key)
