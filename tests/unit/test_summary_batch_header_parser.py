"""Tests for batch summary header parsing."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.api.summary_batch_header_parser import SummaryBatchHeaderParser, merge_batch_request
from app.core.models import BatchGenerateSummaryRequest


class TestSummaryBatchHeaderParser:
    """Tests for SummaryBatchHeaderParser."""

    def test_no_headers_returns_none(self) -> None:
        assert SummaryBatchHeaderParser.try_build_request(
            x_all_patients=None,
            x_las_ids=None,
            x_max_patients=None,
        ) is None

    def test_all_patients_true(self) -> None:
        req = SummaryBatchHeaderParser.try_build_request(
            x_all_patients="true",
            x_las_ids=None,
            x_max_patients=None,
        )
        assert req is not None
        assert req.all_patients is True
        assert req.las_ids is None

    def test_las_ids_comma_separated(self) -> None:
        req = SummaryBatchHeaderParser.try_build_request(
            x_all_patients=None,
            x_las_ids=" 10 , 20 , 20 ",
            x_max_patients=None,
        )
        assert req is not None
        assert req.all_patients is False
        assert req.las_ids == [10, 20]

    def test_merge_returns_headers_when_present(self) -> None:
        h = BatchGenerateSummaryRequest(las_ids=[1], all_patients=True, max_patients=None)
        assert merge_batch_request(from_headers=h).las_ids == [1]

    def test_merge_raises_without_headers(self) -> None:
        with pytest.raises(ValueError):
            merge_batch_request(from_headers=None)

    def test_max_only_header_fails_validation(self) -> None:
        with pytest.raises(ValidationError):
            SummaryBatchHeaderParser.try_build_request(
                x_all_patients=None,
                x_las_ids=None,
                x_max_patients="10",
            )
