from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd

from app.core.models import CaseNoteRow
from app.utils.decryptor import ExcelDecryptor

PathLike = Union[str, Path]


@dataclass(frozen=True)
class IngestionService:
    """
    Loads and normalizes Redcar casenote data into CaseNoteRow objects.

    Supported inputs:
    - Encrypted XLSX (via ExcelDecryptor)
    - Plain CSV (already redacted)

    Output:
    - List[CaseNoteRow] with stable row_id for backlinking (derived from dataframe row order).
    """

    decryptor: ExcelDecryptor

    def load_case_notes_from_file(
        self,
        input_path: PathLike,
        *,
        sheet_name: Union[str, int] = 0,
        encoding: Optional[str] = None,
    ) -> List[CaseNoteRow]:
        """
        Load case notes from a file path, auto-detecting format.

        Args:
            input_path: Path to .xlsx (encrypted) or .csv (plain/redacted).
            sheet_name: XLSX sheet name/index (ignored for CSV).
            encoding: Optional encoding override for CSV.

        Returns:
            List[CaseNoteRow]

        Raises:
            ValueError: For unsupported file types or invalid content.
        """
        path = Path(input_path)
        suffix = path.suffix.lower()

        if suffix == ".xlsx":
            return self.load_case_notes_from_encrypted_xlsx(path, sheet_name=sheet_name)
        if suffix == ".csv":
            return self.load_case_notes_from_csv(path, encoding=encoding)

        raise ValueError(f"Unsupported file type: {suffix}. Expected .xlsx or .csv.")

    def load_case_notes_from_encrypted_xlsx(
        self,
        encrypted_xlsx_path: PathLike,
        *,
        sheet_name: Union[str, int] = 0,
    ) -> List[CaseNoteRow]:
        """
        Load an encrypted XLSX file and return normalized CaseNoteRow objects.
        """
        df = self.decryptor.read_excel(encrypted_xlsx_path, sheet_name=sheet_name)
        return self._dataframe_to_case_note_rows(df)

    def load_case_notes_from_csv(
        self,
        csv_path: PathLike,
        *,
        encoding: Optional[str] = None,
    ) -> List[CaseNoteRow]:
        """
        Load a plain CSV (already redacted) and return normalized CaseNoteRow objects.

        Expected columns (case-insensitive, whitespace-insensitive):
        - LAS ID
        - CASENOTE TYPE
        - CASENOTE DATE
        - CASENOTE DETAILS
        Plus optional:
        - LSOA CODE, GENDER, ETHNICITY, RELIGION, HOUSING PROVIDER, CREATED BY TEAM
        - DECEASED FLAG / IS DECEASED / DECEASED
        - CONSIDERED DISABLED / DISABLED FLAG
        - LIVES ALONE FLAG / LIVES ALONE
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")

        df = pd.read_csv(path, encoding=encoding) if encoding else pd.read_csv(path)
        return self._dataframe_to_case_note_rows(df)

    def group_by_patient(self, rows: Sequence[CaseNoteRow]) -> Dict[int, List[CaseNoteRow]]:
        """
        Group rows by LAS ID, ensuring each patient's notes are sorted chronologically.
        """
        grouped: Dict[int, List[CaseNoteRow]] = {}
        for row in rows:
            grouped.setdefault(row.las_id, []).append(row)

        for las_id, notes in grouped.items():
            grouped[las_id] = sorted(notes, key=lambda x: x.casenote_date)

        return grouped

    # Internal normalization

    @staticmethod
    def _normalize_header(s: str) -> str:
        return " ".join(str(s).strip().split()).upper()

    def _dataframe_to_case_note_rows(self, df: pd.DataFrame) -> List[CaseNoteRow]:
        if df is None or df.empty:
            raise ValueError("Input dataset is empty; no case notes to ingest.")

        # Normalize headers
        df2 = df.copy()
        df2.columns = [self._normalize_header(c) for c in df2.columns]

        # Canonical mapping from export headers -> internal fields
        col_map = {
            "LAS ID": "las_id",
            "LSOA CODE": "lsoa_code",
            "GENDER": "gender",
            "ETHNICITY": "ethnicity",
            "RELIGION": "religion",
            "HOUSING PROVIDER": "housing_provider",
            "DECEASED FLAG": "deceased_flag",
            "IS DECEASED": "deceased_flag",
            "DECEASED": "deceased_flag",
            "CONSIDERED DISABLED": "considered_disabled",
            "DISABLED FLAG": "considered_disabled",
            "LIVES ALONE FLAG": "lives_alone_flag",
            "LIVES ALONE": "lives_alone_flag",
            "CASENOTE TYPE": "casenote_type",
            "CASENOTE DATE": "casenote_date",
            "CASENOTE DETAILS": "casenote_details",
            "CREATED BY TEAM": "created_by_team",
        }

        rename_map = {raw: col_map[raw] for raw in df2.columns if raw in col_map}
        df2 = df2.rename(columns=rename_map)

        required = ["las_id", "casenote_type", "casenote_date", "casenote_details"]
        missing = [c for c in required if c not in df2.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Stable row_id for backlinking: derived from dataframe row order
        df2 = df2.reset_index(drop=True).copy()
        df2["row_id"] = df2.index.astype(int)

        # Parse dates
        df2["casenote_date"] = pd.to_datetime(df2["casenote_date"], errors="coerce")
        if df2["casenote_date"].isna().any():
            bad = (
                df2[df2["casenote_date"].isna()][["row_id", "las_id"]]
                .head(10)
                .to_dict(orient="records")
            )
            raise ValueError(
                "Found invalid CASENOTE DATE values. Example bad rows: " + str(bad)
            )

        # Ensure strings
        df2["casenote_type"] = df2["casenote_type"].astype(str)
        df2["casenote_details"] = df2["casenote_details"].astype(str)

        rows: List[CaseNoteRow] = []
        for r in df2.itertuples(index=False):
            rows.append(
                CaseNoteRow(
                    row_id=int(getattr(r, "row_id")),
                    las_id=int(getattr(r, "las_id")),
                    casenote_date=getattr(r, "casenote_date").to_pydatetime()
                    if isinstance(getattr(r, "casenote_date"), pd.Timestamp)
                    else getattr(r, "casenote_date"),
                    casenote_type=str(getattr(r, "casenote_type")),
                    casenote_details=str(getattr(r, "casenote_details")),
                    created_by_team=self._none_if_nan(getattr(r, "created_by_team", None)),
                    deceased_flag=self._to_optional_bool(getattr(r, "deceased_flag", None)),
                    considered_disabled=self._to_optional_bool(getattr(r, "considered_disabled", None)),
                    lives_alone_flag=self._to_optional_bool(getattr(r, "lives_alone_flag", None)),
                    gender=self._none_if_nan(getattr(r, "gender", None)),
                    ethnicity=self._none_if_nan(getattr(r, "ethnicity", None)),
                    religion=self._none_if_nan(getattr(r, "religion", None)),
                    lsoa_code=self._none_if_nan(getattr(r, "lsoa_code", None)),
                    housing_provider=self._none_if_nan(getattr(r, "housing_provider", None)),
                )
            )

        return rows

    @staticmethod
    def _none_if_nan(value: object) -> Optional[str]:
        if value is None:
            return None
        try:
            if isinstance(value, float) and value != value:  # NaN
                return None
        except Exception:
            pass
        s = str(value).strip()
        return s if s else None

    @staticmethod
    def _to_optional_bool(value: object) -> Optional[bool]:
        """Normalize source deceased flag values (1/0, true/false, yes/no) into Optional[bool]."""
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return None if value not in (0, 1) else bool(value)
        if isinstance(value, float):
            if value != value:  # NaN
                return None
            as_int = int(value)
            return None if as_int not in (0, 1) else bool(as_int)
        s = str(value).strip().lower()
        if not s:
            return None
        if s in {"1", "true", "yes", "y"}:
            return True
        if s in {"0", "false", "no", "n"}:
            return False
        return None