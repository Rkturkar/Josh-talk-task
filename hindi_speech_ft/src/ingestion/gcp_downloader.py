"""
ingestion/gcp_downloader.py
Step 2 — Download audio + transcription files from Google Cloud Storage.

Features:
- Parallel downloads via ThreadPoolExecutor
- Resume support (skip already-downloaded files)
- Retry with exponential back-off
- Progress bar via tqdm
"""

from __future__ import annotations

import time
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests
import pandas as pd
from tqdm import tqdm
from loguru import logger

MAX_RETRIES   = 3
TIMEOUT_SEC   = 60
BACKOFF_BASE  = 2.0   # seconds


def _download_file(
    url: str,
    dest_path: Path,
    retries: int = MAX_RETRIES,
) -> tuple[str, bool, str]:
    """
    Download a single file with retry + exponential back-off.

    Returns:
        (url, success: bool, message: str)
    """
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return url, True, "already_exists"

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT_SEC, stream=True)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            return url, True, "downloaded"
        except requests.RequestException as e:
            wait = BACKOFF_BASE ** attempt
            logger.warning(f"Attempt {attempt}/{retries} failed for {url}: {e}. Retrying in {wait}s…")
            time.sleep(wait)

    return url, False, f"failed_after_{retries}_retries"


def download_dataset(
    df: pd.DataFrame,
    output_dir: str,
    workers: int = 8,
    gcp_token: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download all audio + transcription files from GCS.

    Args:
        df:          DataFrame from pdf_parser (must have rec_url_gcp,
                     transcription_url_gcp, recording_id columns).
        output_dir:  Local directory to store downloaded files.
        workers:     Parallel download threads.
        gcp_token:   Optional GCP Bearer token for private buckets.

    Returns:
        DataFrame with added columns:
            local_audio_path, local_transcription_path,
            audio_downloaded, transcription_downloaded
    """
    out = Path(output_dir)

    # Build download jobs: [(url, local_path, row_index, file_type)]
    jobs = []
    for idx, row in df.iterrows():
        rid   = row["recording_id"]
        lang  = row["language"]
        audio_path = out / lang / str(rid) / f"{rid}.wav"
        trans_path = out / lang / str(rid) / f"{rid}_transcription.json"
        jobs.append((row["rec_url_gcp"],           audio_path, idx, "audio"))
        jobs.append((row["transcription_url_gcp"], trans_path, idx, "transcription"))

    logger.info(f"Queueing {len(jobs)} downloads ({workers} threads)…")

    results: dict[int, dict] = {i: {} for i in df.index}

    headers = {}
    if gcp_token:
        headers["Authorization"] = f"Bearer {gcp_token}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_download_file, url, path): (idx, ftype, path)
            for url, path, idx, ftype in jobs
        }
        for future in tqdm(as_completed(future_map), total=len(future_map), desc="Downloading"):
            idx, ftype, path = future_map[future]
            _, success, msg = future.result()
            results[idx][f"local_{ftype}_path"]    = str(path)
            results[idx][f"{ftype}_downloaded"]    = success
            if not success:
                logger.error(f"[row {idx}] {ftype} download failed: {msg}")

    for idx, cols in results.items():
        for col, val in cols.items():
            df.at[idx, col] = val

    n_audio = df["audio_downloaded"].sum()
    n_trans = df["transcription_downloaded"].sum()
    logger.success(f"Downloads complete — audio: {n_audio}/{len(df)}, transcriptions: {n_trans}/{len(df)}")
    return df


if __name__ == "__main__":
    from src.utils.logger import setup_logger
    setup_logger()
    df = pd.read_csv("data/raw/ft_data_raw.csv")
    df = download_dataset(df, output_dir="data/raw/audio")
    df.to_csv("data/raw/ft_data_downloaded.csv", index=False)
