from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Union

import pandas as pd

from app.services.turso_repository import TursoRepository

PathLike = Union[str, Path]


@dataclass(frozen=True)
class DniCatalog:
    events: Sequence[str]

    @classmethod
    def from_csv(cls, csv_path: PathLike) -> "DniCatalog":
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"DNI CSV not found: {path}")

        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]

        if "Event" not in df.columns:
            raise ValueError("DNI CSV must contain a column named 'Event'.")

        events: List[str] = []
        for raw in df["Event"].tolist():
            if raw is None:
                continue
            s = str(raw).strip()
            if s:
                events.append(s)

        unique = cls._dedupe_preserve_order(events)
        if not unique:
            raise ValueError("DNI CSV contains no valid events in the 'Event' column.")
        return cls(events=unique)

    @classmethod
    def from_repo(cls, repo: TursoRepository) -> "DniCatalog":
        events = repo.list_dni_events()
        unique = cls._dedupe_preserve_order(events)
        if not unique:
            raise ValueError("do_not_ignore_events_always_include_in_summary has no rows.")
        return cls(events=unique)

    def as_list(self) -> List[str]:
        return list(self.events)

    @staticmethod
    def _dedupe_preserve_order(items: Sequence[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in items:
            if x not in seen:
                out.append(x)
                seen.add(x)
        return out