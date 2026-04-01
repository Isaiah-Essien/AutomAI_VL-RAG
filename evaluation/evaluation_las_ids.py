"""
Resolve which LAS IDs to include in an evaluation run (CLI --all and/or explicit IDs).
"""
from __future__ import annotations

from typing import List

from app.services.turso_repository import TursoRepository


def resolve_evaluation_las_ids(
    *,
    repo: TursoRepository,
    default_dataset_pointer_name: str,
    include_all_from_dataset: bool,
    explicit_las_ids: List[int],
) -> List[int]:
    """
    Build the ordered, de-duplicated LAS ID list for ``run_experiment``.

    Args:
        repo: Open Turso repository.
        default_dataset_pointer_name: Pointer name (usually ``Settings.default_dataset_id``).
        include_all_from_dataset: When True, union in every ``las_id`` present in case_notes
            for the resolved dataset.
        explicit_las_ids: Additional LAS IDs from ``--patient-ids`` (may be empty).

    Returns:
        Sorted unique LAS IDs.

    Raises:
        RuntimeError: If ``include_all_from_dataset`` is True but no dataset is selected
            for the pointer, or the dataset has no rows and ``explicit_las_ids`` is empty.
    """
    combined: set[int] = set(explicit_las_ids)

    if include_all_from_dataset:
        dataset_id = repo.get_pointer(name=default_dataset_pointer_name)
        if not dataset_id:
            raise RuntimeError(
                f"No dataset selected for pointer '{default_dataset_pointer_name}'. "
                "Import a dataset and set the pointer before using --all."
            )
        combined.update(repo.list_distinct_las_ids(dataset_id=dataset_id))

    if not combined:
        raise RuntimeError(
            "No LAS IDs to evaluate. Use --all (with imported case notes), "
            "and/or --patient-ids with at least one id."
        )

    return sorted(combined)
