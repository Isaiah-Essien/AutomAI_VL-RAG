"""Pydantic validation for batch parameters (constructed from X-* headers in the API)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.models import BatchGenerateSummaryRequest


class TestBatchGenerateSummaryRequest:
    """Tests for internal batch request model (header-driven)."""

    def test_explicit_las_ids(self) -> None:
        m = BatchGenerateSummaryRequest(las_ids=[1, 2, 3])
        assert m.all_patients is False
        assert m.las_ids == [1, 2, 3]

    def test_all_patients_without_ids(self) -> None:
        m = BatchGenerateSummaryRequest(all_patients=True)
        assert m.las_ids is None

    def test_rejects_empty_when_not_all(self) -> None:
        with pytest.raises(ValidationError):
            BatchGenerateSummaryRequest(las_ids=[], all_patients=False)
