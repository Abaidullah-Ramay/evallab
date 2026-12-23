"""Dataset registry: loads a versioned dataset and verifies it against its manifest hashes.

A run records the dataset sha256 and the split's file hash, so a silently edited dataset
cannot be compared with runs made on the original.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from evallab.domain.models import DatasetRef, Example, Passage, Split


class DatasetError(RuntimeError):
    """Dataset missing, malformed or failing hash verification."""


@dataclass(frozen=True)
class CalibrationItem:
    id: str
    question: str
    passage_id: str
    answer: str
    human_label: str


@dataclass
class Dataset:
    root: Path
    manifest: dict[str, Any]
    passages: tuple[Passage, ...]
    splits: dict[Split, tuple[Example, ...]]
    calibration: tuple[CalibrationItem, ...]

    @property
    def dataset_id(self) -> str:
        return str(self.manifest["dataset_id"])

    @property
    def version(self) -> str:
        return str(self.manifest["version"])

    @property
    def sha256(self) -> str:
        return str(self.manifest["sha256"])

    @cached_property
    def passage_by_id(self) -> dict[str, Passage]:
        return {p.id: p for p in self.passages}

    @cached_property
    def kb_ids(self) -> frozenset[str]:
        return frozenset(self.passage_by_id)

    def examples(self, split: Split) -> tuple[Example, ...]:
        return self.splits[split]

    def example_by_id(self, example_id: str) -> Example | None:
        for rows in self.splits.values():
            for ex in rows:
                if ex.id == example_id:
                    return ex
        return None

    def ref(self, split: Split) -> DatasetRef:
        return DatasetRef(
            dataset_id=self.dataset_id,
            version=self.version,
            sha256=self.sha256,
            split=split,
            split_sha256=str(self.manifest["files"][f"{split.value}.jsonl"]),
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path.name}:{line_no} is not valid JSON") from exc
    return rows


def list_datasets(data_dir: Path) -> list[Path]:
    """Dataset version directories (those containing a manifest.json)."""
    if not data_dir.is_dir():
        return []
    return sorted(p.parent for p in data_dir.glob("*/*/manifest.json"))


def load_dataset(path: Path, *, verify: bool = True) -> Dataset:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetError(f"no manifest.json in {path}; run `evallab seed` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if verify:
        file_hashes: dict[str, str] = {}
        for name, expected in sorted(manifest["files"].items()):
            file_path = path / name
            if not file_path.is_file():
                raise DatasetError(f"dataset file missing: {name}")
            actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual != expected:
                raise DatasetError(f"hash mismatch for {name}: dataset was modified after generation")
            file_hashes[name] = actual
        combined = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
        if combined != manifest["sha256"]:
            raise DatasetError("dataset sha256 does not match manifest")

    passages = tuple(Passage.model_validate(r) for r in _read_jsonl(path / "kb.jsonl"))
    splits = {
        s: tuple(Example.model_validate(r) for r in _read_jsonl(path / f"{s.value}.jsonl")) for s in Split
    }
    for split, rows in splits.items():
        if any(ex.split is not split for ex in rows):
            raise DatasetError(f"{split.value}.jsonl contains examples labeled with another split")
    calibration = tuple(
        CalibrationItem(
            id=r["id"],
            question=r["question"],
            passage_id=r["passage_id"],
            answer=r["answer"],
            human_label=r["human_label"],
        )
        for r in _read_jsonl(path / "judge_calibration.jsonl")
    )
    return Dataset(root=path, manifest=manifest, passages=passages, splits=splits, calibration=calibration)


def resolve_dataset(data_dir: Path, dataset_id: str | None = None) -> Dataset:
    """Load the named dataset (``id`` or ``id/version``) or the only one present."""
    paths = list_datasets(data_dir)
    if not paths:
        raise DatasetError(f"no datasets found under {data_dir}; run `evallab seed`")
    if dataset_id:
        wanted = [
            p for p in paths if f"{p.parent.name}/{p.name}" == dataset_id or p.parent.name == dataset_id
        ]
        if not wanted:
            raise DatasetError(f"unknown dataset {dataset_id!r}")
        return load_dataset(wanted[-1])
    return load_dataset(paths[-1])
