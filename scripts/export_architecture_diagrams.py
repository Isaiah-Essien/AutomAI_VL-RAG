"""
Render the landscape full-pipeline diagram to PNG via the public Kroki service.

Reads ``diagrams/full_pipeline_landscape.mmd`` and writes the matching ``.png``.
Run from repo root: ``python scripts/export_architecture_diagrams.py``.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

KROKI_MERMAID_PNG = "https://kroki.io/mermaid/png"
DIAGRAM_STEM = "full_pipeline_landscape"
OUTPUT_SUBDIR = "diagrams"


def _kroki_request_png(mermaid_source: str) -> bytes:
    """POST diagram text to Kroki; return PNG bytes."""
    req = urllib.request.Request(
        KROKI_MERMAID_PNG,
        data=mermaid_source.encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "text/plain; charset=utf-8",
            "User-Agent": "redcar-research-architecture-export/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def export_full_pipeline_landscape(repo_root: Path | None = None) -> Path:
    """
    Produce ``diagrams/full_pipeline_landscape.png`` from the sibling ``.mmd`` file.

    Args:
        repo_root: Project root (parent of ``scripts``). Defaults to cwd.

    Returns:
        Path to the generated PNG.
    """
    root = repo_root or Path.cwd()
    out_dir = root / OUTPUT_SUBDIR
    mmd_path = out_dir / f"{DIAGRAM_STEM}.mmd"
    if not mmd_path.is_file():
        msg = f"Missing diagram source: {mmd_path}"
        raise FileNotFoundError(msg)
    mermaid = mmd_path.read_text(encoding="utf-8")
    png_path = out_dir / f"{DIAGRAM_STEM}.png"
    try:
        png_path.write_bytes(_kroki_request_png(mermaid))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Kroki failed for {DIAGRAM_STEM}: HTTP {exc.code}") from exc
    return png_path


def export_all_diagrams(repo_root: Path | None = None) -> list[Path]:
    """Backward-compatible name: exports the single landscape pipeline PNG."""
    return [export_full_pipeline_landscape(repo_root)]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    path = export_full_pipeline_landscape(root)
    print(path)


if __name__ == "__main__":
    main()
