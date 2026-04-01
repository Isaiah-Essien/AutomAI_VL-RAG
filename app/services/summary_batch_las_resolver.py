"""
Resolve which LAS IDs to include in POST /summary/batch (explicit list and/or full dataset).
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import HTTPException, status

from app.services.turso_repository import TursoRepository


class SummaryBatchLasResolver:
    """
    Builds the ordered LAS ID list for a batch summary request.

    When ``all_patients`` is True, merges distinct LAS IDs from ``case_notes`` for the
    default dataset pointer with any explicit IDs (union, sorted).
    """

    def __init__(self, *, repo: TursoRepository, default_pointer_name: str) -> None:
        self._repo = repo
        self._pointer = default_pointer_name

    @staticmethod
    def _dedupe_preserve_order(raw: Optional[List[int]]) -> List[int]:
        if not raw:
            return []
        out: List[int] = []
        seen: set[int] = set()
        for x in raw:
            try:
                i = int(x)
            except Exception:
                continue
            if i <= 0 or i in seen:
                continue
            seen.add(i)
            out.append(i)
        return out

    def resolve(self, *, explicit: Optional[List[int]], all_patients: bool) -> List[int]:
        """
        Return LAS IDs to process (not yet capped by ``max_patients``).

        Raises:
            HTTPException: If no dataset is selected when ``all_patients`` is True, or
                if neither explicit IDs nor ``all_patients`` yields a non-empty list.
        """
        explicit_clean = self._dedupe_preserve_order(explicit)

        if all_patients:
            dataset_id = self._repo.get_pointer(name=self._pointer)
            if not dataset_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"No dataset selected for pointer '{self._pointer}'. "
                        "Import a dataset first, then set the pointer."
                    ),
                )
            from_db = self._repo.list_distinct_las_ids(dataset_id=dataset_id)
            merged = sorted(set(from_db) | set(explicit_clean))
            if not merged:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No LAS IDs found in the dataset for batch generation.",
                )
            return merged

        if not explicit_clean:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid las_ids provided. Send las_ids or set all_patients to true.",
            )
        return explicit_clean
