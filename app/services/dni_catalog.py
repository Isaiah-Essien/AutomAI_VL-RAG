from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Union

import pandas as pd


PathLike = Union[str, Path]


@dataclass(frozen=True)
class DniCatalog:
    """
    Loads and validates the "Do Not Ignore" (DNI) event catalog from a CSV file.

    The catalog defines event types that must not be missed during summarization.
    """

    events: Sequence[str]

    @classmethod
    def from_csv(cls, csv_path: PathLike) -> "DniCatalog":
        """
        Load a DNI catalog from a CSV.

        Expected schema:
        - A column named "Event" containing the event type names.

        Args:
            csv_path: Path to DNI CSV.

        Returns:
            DniCatalog: Validated catalog instance.

        Raises:
            FileNotFoundError: If the CSV path does not exist.
            ValueError: If the CSV schema/content is invalid.
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"DNI CSV not found: {path}")

        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]

        if "Event" not in df.columns:
            raise ValueError("DNI CSV must contain a column named 'Event'.")

        # Clean and validate events
        events: List[str] = []
        for raw in df["Event"].tolist():
            if raw is None:
                continue
            s = str(raw).strip()
            if s:
                events.append(s)

        # Ensure non-empty and de-duplicated (preserve original order)
        seen = set()
        unique_events: List[str] = []
        for e in events:
            if e not in seen:
                unique_events.append(e)
                seen.add(e)

        if not unique_events:
            raise ValueError("DNI CSV contains no valid events in the 'Event' column.")

        return cls(events=unique_events)

    def as_list(self) -> List[str]:
        """
        Return the DNI event names as a list.

        Returns:
            List[str]: DNI event names.
        """
        return list(self.events)