"""Dataset tests: determinism, split hygiene and label sanity of the synthetic generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from evallab.config import PROJECT_ROOT
from evallab.data.generator import DATASET_ID, DATASET_VERSION, render_files
from evallab.data.registry import Dataset, DatasetError, load_dataset
from evallab.domain.models import ExtractionOutput, Slice, Split
from evallab.domain.text import answer_matches

DATA_DIR = PROJECT_ROOT / "data" / "fixtures" / DATASET_ID / DATASET_VERSION


def test_generator_is_deterministic_and_matches_committed_files() -> None:
    first, second = render_files(), render_files()
    assert first == second
    for name, text in first.items():
        assert (DATA_DIR / name).read_text(encoding="utf-8") == text, f"{name} drifted from generator"


def test_split_sizes(dataset: Dataset) -> None:
    assert len(dataset.examples(Split.DEV)) == 50
    assert len(dataset.examples(Split.HOLDOUT)) == 30
    assert {e.slice for e in dataset.examples(Split.DEV)} == set(Slice)


def test_groups_never_cross_splits(dataset: Dataset) -> None:
    groups = {s: {e.group_id for e in dataset.examples(s)} for s in Split}
    assert not groups[Split.DEV] & groups[Split.HOLDOUT]
    assert not groups[Split.TRAIN] & (groups[Split.DEV] | groups[Split.HOLDOUT])


def test_ids_unique(dataset: Dataset) -> None:
    ids = [e.id for s in Split for e in dataset.examples(s)]
    assert len(ids) == len(set(ids))
    assert len(dataset.kb_ids) == len(dataset.passages)


def test_every_answerable_label_is_supported_by_its_gold_passage(dataset: Dataset) -> None:
    for split in Split:
        for ex in dataset.examples(split):
            if ex.slice is Slice.ANSWERABLE:
                gold_text = " ".join(dataset.passage_by_id[p].text for p in ex.gold_source_ids)
                assert answer_matches(gold_text, ex.accepted_answers), ex.id
                assert all(dataset.passage_by_id[p].status == "current" for p in ex.gold_source_ids)


def test_unsupported_examples_have_no_gold(dataset: Dataset) -> None:
    for ex in dataset.examples(Split.DEV) + dataset.examples(Split.HOLDOUT):
        if ex.slice is Slice.UNSUPPORTED:
            assert not ex.accepted_answers and not ex.gold_source_ids


def test_extraction_labels_satisfy_output_contract(dataset: Dataset) -> None:
    for split in Split:
        for ex in dataset.examples(split):
            if ex.slice is Slice.EXTRACTION:
                ExtractionOutput.model_validate(ex.expected_fields)


def test_tampered_dataset_fails_verification(tmp_path: Path) -> None:
    for name, text in render_files().items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "dev.jsonl").write_text((tmp_path / "dev.jsonl").read_text() + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="hash mismatch"):
        load_dataset(tmp_path)
