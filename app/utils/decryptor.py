from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

import msoffcrypto
import pandas as pd

from app.utils.config import Settings


PathLike = Union[str, Path]


@dataclass(frozen=True)
class ExcelDecryptor:
    """
    Decrypts password-protected/encrypted Office Excel files (XLSX) and loads them into pandas.

    This class is designed for production usage:
    - No print statements
    - Raises clear exceptions
    - Works with file paths or file-like objects
    """

    settings: Settings

    def read_excel(
        self,
        encrypted_xlsx: PathLike,
        *,
        sheet_name: Optional[Union[str, int]] = 0,
        engine: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Decrypt an encrypted XLSX file at `encrypted_xlsx` and return as a pandas DataFrame.

        Args:
            encrypted_xlsx: Path to the encrypted XLSX file.
            sheet_name: Sheet name or index to read. Defaults to first sheet.
            engine: Optional pandas Excel engine.

        Returns:
            pandas.DataFrame: Decrypted contents of the Excel sheet.

        Raises:
            FileNotFoundError: If the file path does not exist.
            ValueError: If decryption fails due to wrong password/corrupt file.
            RuntimeError: For other unexpected errors.
        """
        path = Path(encrypted_xlsx)
        if not path.exists():
            raise FileNotFoundError(f"Encrypted XLSX not found: {path}")

        try:
            with path.open("rb") as f:
                decrypted = self._decrypt_to_buffer(f)
            decrypted.seek(0)
            return pd.read_excel(
                decrypted,
                sheet_name=sheet_name,
                engine=engine,
            )
        except FileNotFoundError:
            raise
        except (msoffcrypto.exceptions.DecryptionError, KeyError) as e:
            # KeyError can appear in some corrupted/unsupported office structures
            raise ValueError(
                "Failed to decrypt XLSX. Check password and file integrity."
            ) from e
        except Exception as e:
            raise RuntimeError("Unexpected error while decrypting XLSX.") from e

    def _decrypt_to_buffer(self, encrypted_stream: BinaryIO) -> io.BytesIO:
        """
        Decrypt an encrypted Office file stream into an in-memory BytesIO buffer.

        Args:
            encrypted_stream: A binary stream (opened in 'rb').

        Returns:
            io.BytesIO: Buffer containing decrypted file content.

        Raises:
            msoffcrypto.exceptions.DecryptionError: If password is wrong or file is not decryptable.
        """
        decrypted_buffer = io.BytesIO()

        office_file = msoffcrypto.OfficeFile(encrypted_stream)
        office_file.load_key(password=self.settings.redcar_xlsx_password)
        office_file.decrypt(decrypted_buffer)

        return decrypted_buffer