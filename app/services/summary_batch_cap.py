"""
Compute effective cap for POST /summary/batch (optional server + optional request limits).
"""
from __future__ import annotations

from typing import Optional


def compute_batch_summary_cap(
    *,
    request_max_patients: Optional[int],
    server_max_patients: Optional[int],
) -> Optional[int]:
    """
    Return how many LAS IDs to process after resolution.

    Returns:
        None: process every ID in the resolved list (no cap).
        int: process at most this many IDs (order preserved from resolver / dedupe).
    """
    if request_max_patients is not None and server_max_patients is not None:
        return min(request_max_patients, server_max_patients)
    if request_max_patients is not None:
        return request_max_patients
    if server_max_patients is not None:
        return server_max_patients
    return None
