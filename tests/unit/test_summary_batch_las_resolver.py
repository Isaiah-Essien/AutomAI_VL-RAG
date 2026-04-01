"""Unit tests for SummaryBatchLasResolver."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from app.services.summary_batch_las_resolver import SummaryBatchLasResolver


class TestSummaryBatchLasResolver:
    """Tests for batch LAS ID resolution."""

    def test_explicit_only(self) -> None:
        repo = MagicMock()
        r = SummaryBatchLasResolver(repo=repo, default_pointer_name="latest")
        out = r.resolve(explicit=[3, 1, 3], all_patients=False)
        assert out == [3, 1]
        repo.get_pointer.assert_not_called()

    def test_all_patients_merges(self) -> None:
        repo = MagicMock()
        repo.get_pointer.return_value = "ds-1"
        repo.list_distinct_las_ids.return_value = [10, 20]
        r = SummaryBatchLasResolver(repo=repo, default_pointer_name="latest")
        out = r.resolve(explicit=[20, 99], all_patients=True)
        assert out == [10, 20, 99]

    def test_raises_no_pointer(self) -> None:
        repo = MagicMock()
        repo.get_pointer.return_value = None
        r = SummaryBatchLasResolver(repo=repo, default_pointer_name="latest")
        with pytest.raises(HTTPException) as exc:
            r.resolve(explicit=None, all_patients=True)
        assert exc.value.status_code == 400
