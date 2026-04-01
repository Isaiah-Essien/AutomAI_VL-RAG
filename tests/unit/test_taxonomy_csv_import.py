"""Tests for parsing taxonomy CSVs from ``data/``."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.db.taxonomy_csv_import import load_do_not_ignore_csv, load_guide_terms_csv

_DATA = Path(__file__).resolve().parent.parent.parent / "data"


class TestTaxonomyCsvImport:
    """Ensure bundled CSVs parse to non-empty row lists."""

    def test_load_rich_dni_csv(self) -> None:
        path = _DATA / (
            "Do not ignore events instructions - Always Include  In Summary - DNI (1).csv"
        )
        if not path.is_file():
            pytest.skip(f"Missing {path}")
        rows = load_do_not_ignore_csv(path)
        assert len(rows) >= 10
        death = next((r for r in rows if r[0] == "Death"), None)
        assert death is not None
        assert "died" in death[1].lower() or "deceased" in death[1].lower()

    def test_load_guide_outcomes_csv(self) -> None:
        path = _DATA / "Care Summary Guide Terms - Outcomes.csv"
        if not path.is_file():
            pytest.skip(f"Missing {path}")
        rows = load_guide_terms_csv(path)
        assert len(rows) >= 5
        assert any("Death" in r[0] for r in rows)
