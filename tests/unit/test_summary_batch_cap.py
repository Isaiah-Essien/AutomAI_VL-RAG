"""Unit tests for batch summary cap helper."""
from __future__ import annotations

from app.services.summary_batch_cap import compute_batch_summary_cap


class TestComputeBatchSummaryCap:
    """Tests for compute_batch_summary_cap."""

    def test_no_limits(self) -> None:
        assert compute_batch_summary_cap(request_max_patients=None, server_max_patients=None) is None

    def test_body_only(self) -> None:
        assert compute_batch_summary_cap(request_max_patients=10, server_max_patients=None) == 10

    def test_server_only(self) -> None:
        assert compute_batch_summary_cap(request_max_patients=None, server_max_patients=50) == 50

    def test_both_takes_min(self) -> None:
        assert compute_batch_summary_cap(request_max_patients=100, server_max_patients=25) == 25
