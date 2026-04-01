"""
Parse headers for POST /summary/batch (batch parameters are header-only; no JSON body).

At least one header must be non-empty:
  X-All-Patients: true | 1 | yes | all
  X-Las-Ids: comma-separated positive integers, e.g. 10,20,30
  X-Max-Patients: positive integer cap for this request
"""
from __future__ import annotations

from typing import Optional

from app.core.models import BatchGenerateSummaryRequest


class SummaryBatchHeaderParser:
    """Build ``BatchGenerateSummaryRequest`` from ``X-*`` headers when present."""

    _TRUTHY = frozenset({"1", "true", "yes", "on", "all"})

    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        s = value.strip()
        return s or None

    @classmethod
    def _any_header_set(
        cls,
        x_all_patients: Optional[str],
        x_las_ids: Optional[str],
        x_max_patients: Optional[str],
    ) -> bool:
        return any(
            cls._strip(h) is not None
            for h in (x_all_patients, x_las_ids, x_max_patients)
        )

    @classmethod
    def _parse_all_patients(cls, raw: Optional[str]) -> bool:
        s = cls._strip(raw)
        if s is None:
            return False
        return s.lower() in cls._TRUTHY

    @classmethod
    def _parse_las_ids(cls, raw: Optional[str]) -> Optional[list[int]]:
        s = cls._strip(raw)
        if s is None:
            return None
        out: list[int] = []
        seen: set[int] = set()
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                i = int(part)
            except ValueError:
                continue
            if i <= 0 or i in seen:
                continue
            seen.add(i)
            out.append(i)
        return out or None

    @classmethod
    def _parse_max_patients(cls, raw: Optional[str]) -> Optional[int]:
        s = cls._strip(raw)
        if s is None:
            return None
        try:
            n = int(s)
        except ValueError:
            return None
        return n if n > 0 else None

    @classmethod
    def try_build_request(
        cls,
        *,
        x_all_patients: Optional[str],
        x_las_ids: Optional[str],
        x_max_patients: Optional[str],
    ) -> Optional[BatchGenerateSummaryRequest]:
        """
        If any batch header is non-empty, build and return a request (headers override body).

        Returns:
            Parsed request, or None if no batch headers were sent.
        """
        if not cls._any_header_set(x_all_patients, x_las_ids, x_max_patients):
            return None

        all_patients = cls._parse_all_patients(x_all_patients)
        las_ids = cls._parse_las_ids(x_las_ids)
        max_patients = cls._parse_max_patients(x_max_patients)

        return BatchGenerateSummaryRequest(
            las_ids=las_ids,
            all_patients=all_patients,
            max_patients=max_patients,
        )


def merge_batch_request(*, from_headers: Optional[BatchGenerateSummaryRequest]) -> BatchGenerateSummaryRequest:
    """
    Require a header-built batch request (at least one batch header must be set).
    """
    if from_headers is not None:
        return from_headers
    raise ValueError(
        "Provide batch parameters via headers: X-All-Patients, X-Las-Ids, and/or X-Max-Patients "
        "(at least one must be non-empty)."
    )
