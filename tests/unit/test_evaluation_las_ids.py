"""Unit tests for LAS ID resolution for evaluation CLI."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from evaluation.evaluation_las_ids import resolve_evaluation_las_ids


class TestResolveEvaluationLasIds:
    """Tests for resolve_evaluation_las_ids."""

    def test_explicit_only(self) -> None:
        repo = MagicMock()
        out = resolve_evaluation_las_ids(
            repo=repo,
            default_dataset_pointer_name="latest",
            include_all_from_dataset=False,
            explicit_las_ids=[3, 1, 3],
        )
        assert out == [1, 3]
        repo.get_pointer.assert_not_called()

    def test_all_merges_dataset_and_explicit(self) -> None:
        repo = MagicMock()
        repo.get_pointer.return_value = "ds-1"
        repo.list_distinct_las_ids.return_value = [10, 20]

        out = resolve_evaluation_las_ids(
            repo=repo,
            default_dataset_pointer_name="latest",
            include_all_from_dataset=True,
            explicit_las_ids=[20, 99],
        )
        assert out == [10, 20, 99]
        repo.get_pointer.assert_called_once_with(name="latest")
        repo.list_distinct_las_ids.assert_called_once_with(dataset_id="ds-1")

    def test_raises_when_no_pointer(self) -> None:
        repo = MagicMock()
        repo.get_pointer.return_value = None
        with pytest.raises(RuntimeError, match="No dataset selected"):
            resolve_evaluation_las_ids(
                repo=repo,
                default_dataset_pointer_name="latest",
                include_all_from_dataset=True,
                explicit_las_ids=[],
            )

    def test_raises_when_empty(self) -> None:
        repo = MagicMock()
        with pytest.raises(RuntimeError, match="No LAS IDs"):
            resolve_evaluation_las_ids(
                repo=repo,
                default_dataset_pointer_name="latest",
                include_all_from_dataset=False,
                explicit_las_ids=[],
            )
