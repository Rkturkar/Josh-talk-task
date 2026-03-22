"""
ingestion/pdf_parser.py
Step 1 — Parse the FT_Data.pdf into a clean pandas DataFrame.

Handles:
- Multi-page PDFs
- Truncated / wrapped GCS URLs (reconstructed from recording_id)
- Deduplication
- Basic validation
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pdfplumber
from loguru import logger

GCS_BASE = "https://storage.googleapis.com/joshtalks-data-collection/hq_data"
GCS_META = "https://storage.googleapis.com/joshtalks-data-collection/metadata"


def _build_urls(recording_id: int, language: str) -> tuple[str, str, str]:
    """Reconstruct clean GCS URLs from recording_id."""
    rec_url   = f"{GCS_BASE}/{language}/{recording_id}/{recording_id}.wav"
    trans_url = f"{GCS_BASE}/{language}/{recording_id}/{recording_id}_transcription.json"
    meta_url  = f"{GCS_META}/{language}/{recording_id}_metadata.json"
    return rec_url, trans_url, meta_url


def parse_pdf(pdf_path: str) -> pd.DataFrame:
    """
    Parse FT_Data.pdf and return a validated DataFrame.

    Args:
        pdf_path: Path to the input PDF file.

    Returns:
        pd.DataFrame with columns:
            user_id, recording_id, language, duration,
            rec_url_gcp, transcription_url_gcp, metadata_url_gcp
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    rows = []
    logger.info(f"Parsing PDF: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf:
        logger.info(f"Total pages: {len(pdf.pages)}")
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for line in text.splitlines():
                line = line.strip()
                parts = line.split()
                # Valid data rows start with two integers (user_id, recording_id)
                if len(parts) >= 4 and parts[0].isdigit() and parts[1].isdigit():
                    try:
                        user_id      = int(parts[0])
                        recording_id = int(parts[1])
                        language     = parts[2]
                        duration     = int(parts[3])
                        rec, trans, meta = _build_urls(recording_id, language)
                        rows.append({
                            "user_id":               user_id,
                            "recording_id":          recording_id,
                            "language":              language,
                            "duration":              duration,
                            "rec_url_gcp":           rec,
                            "transcription_url_gcp": trans,
                            "metadata_url_gcp":      meta,
                        })
                    except (ValueError, IndexError) as e:
                        logger.debug(f"Page {page_num} — skipped line: {line!r} ({e})")

    df = pd.DataFrame(rows)
    logger.info(f"Raw rows extracted: {len(df)}")

    # --- Validation ---
    before = len(df)
    df = df.drop_duplicates(subset=["recording_id"])
    logger.info(f"After dedup: {len(df)} rows (removed {before - len(df)} duplicates)")

    if df.empty:
        raise ValueError("No valid rows parsed from PDF.")

    return df


def save_raw(df: pd.DataFrame, out_path: str) -> None:
    """Save raw parsed DataFrame to CSV."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.success(f"Raw data saved → {out_path}  ({len(df)} rows)")


if __name__ == "__main__":
    from src.utils.logger import setup_logger
    setup_logger()
    df = parse_pdf("FT_Data.pdf")
    save_raw(df, "data/raw/ft_data_raw.csv")
    print(df.head())
