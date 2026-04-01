"""
Load taxonomy rows from CSV files on disk (same shape as ``data/*.csv`` templates).

Used by import scripts; keeps parsing out of the repository layer.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd


def _normalize_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _cell_str(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _find_synonyms_column(columns: List[str]) -> str:
    for c in columns:
        cl = str(c).strip().lower()
        if "synonym" in cl:
            return str(c).strip()
    raise ValueError(
        "CSV must contain a synonyms column (e.g. 'Synonyms, Keywords, Context'). "
        f"Got columns: {columns}"
    )


def load_do_not_ignore_csv(path: Path) -> List[Tuple[str, str, str]]:
    """
    Parse the DNI CSV into (event, synonyms_keywords_context, notes).

    Expects ``Event`` and a column whose name contains ``synonym``; optional ``Notes``.
    """
    df = _normalize_dataframe(path)
    if "Event" not in df.columns:
        raise ValueError(f"DNI CSV must contain 'Event' column: {path}")
    syn_col = _find_synonyms_column(list(df.columns))
    has_notes = "Notes" in df.columns
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for _, row in df.iterrows():
        ev = _cell_str(row.get("Event"))
        if not ev or ev in seen:
            continue
        seen.add(ev)
        syn = _cell_str(row.get(syn_col))
        notes = _cell_str(row.get("Notes")) if has_notes else ""
        out.append((ev, syn, notes))
    if not out:
        raise ValueError(f"No DNI rows parsed from {path}")
    return out


def load_guide_terms_csv(path: Path) -> List[Tuple[str, str, str]]:
    """
    Parse a Care Summary Guide Terms CSV into (item, synonyms_keywords_context, notes).

    Expects ``Item`` and a synonyms column; optional ``Notes``.
    """
    df = _normalize_dataframe(path)
    if "Item" not in df.columns:
        raise ValueError(f"Guide terms CSV must contain 'Item' column: {path}")
    syn_col = _find_synonyms_column(list(df.columns))
    has_notes = "Notes" in df.columns
    out: List[Tuple[str, str, str]] = []
    seen = set()
    for _, row in df.iterrows():
        item = _cell_str(row.get("Item"))
        if not item or item in seen:
            continue
        seen.add(item)
        syn = _cell_str(row.get(syn_col))
        notes = _cell_str(row.get("Notes")) if has_notes else ""
        out.append((item, syn, notes))
    if not out:
        raise ValueError(f"No guide term rows parsed from {path}")
    return out
