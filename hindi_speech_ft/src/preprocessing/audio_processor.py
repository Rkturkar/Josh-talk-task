"""
preprocessing/audio_processor.py
Step 3 — Audio preprocessing pipeline.

Operations (in order):
1. Load audio (any sample rate)
2. Convert to mono
3. Resample to 16 kHz (Whisper standard)
4. Normalise amplitude
5. Trim leading/trailing silence
6. Chunk into 30-second segments (Whisper context window)
7. Save processed chunks as .wav files
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import librosa
import soundfile as sf
from loguru import logger

TARGET_SR       = 16_000   # Hz — Whisper requires 16 kHz
CHUNK_SEC       = 30       # seconds per chunk
SILENCE_DB      = -40.0    # dBFS threshold for silence trimming


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """
    Load audio file and return (signal, sample_rate).
    Supports: wav, mp3, flac, ogg, m4a.
    """
    y, sr = librosa.load(str(path), sr=None, mono=True)
    logger.debug(f"Loaded {path} — sr={sr}, duration={len(y)/sr:.1f}s")
    return y, sr


def resample(y: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample signal to target sample rate."""
    if orig_sr == target_sr:
        return y
    y_resampled = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
    logger.debug(f"Resampled {orig_sr} → {target_sr} Hz")
    return y_resampled


def normalize(y: np.ndarray) -> np.ndarray:
    """Peak-normalize signal to [-1, 1]."""
    peak = np.max(np.abs(y))
    if peak > 0:
        return y / peak
    return y


def trim_silence(
    y: np.ndarray,
    sr: int,
    top_db: float = abs(SILENCE_DB),
) -> np.ndarray:
    """Trim leading and trailing silence."""
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    original_dur = len(y) / sr
    trimmed_dur  = len(y_trimmed) / sr
    logger.debug(f"Silence trimmed: {original_dur:.1f}s → {trimmed_dur:.1f}s")
    return y_trimmed


def chunk_audio(
    y: np.ndarray,
    sr: int,
    chunk_sec: int = CHUNK_SEC,
) -> list[np.ndarray]:
    """
    Split audio into fixed-length chunks.
    Last chunk is zero-padded to full length.
    """
    chunk_samples = chunk_sec * sr
    chunks = []
    for start in range(0, len(y), chunk_samples):
        chunk = y[start : start + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        chunks.append(chunk)
    logger.debug(f"Split into {len(chunks)} chunks of {chunk_sec}s")
    return chunks


def process_audio(
    audio_path: str | Path,
    out_dir: str | Path,
    recording_id: int,
    chunk_sec: int = CHUNK_SEC,
) -> list[dict]:
    """
    Full preprocessing pipeline for one audio file.

    Returns:
        List of dicts, one per chunk:
        {
            "recording_id": int,
            "chunk_index":  int,
            "chunk_path":   str,
            "duration_sec": float,
            "sample_rate":  int,
        }
    """
    out_dir = Path(out_dir) / str(recording_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        y, sr     = load_audio(audio_path)
        y         = resample(y, sr, TARGET_SR)
        y         = normalize(y)
        y         = trim_silence(y, TARGET_SR)
        chunks    = chunk_audio(y, TARGET_SR, chunk_sec)
    except Exception as e:
        logger.error(f"Failed to process {audio_path}: {e}")
        return []

    chunk_meta = []
    for i, chunk in enumerate(chunks):
        chunk_path = out_dir / f"{recording_id}_chunk{i:04d}.wav"
        sf.write(str(chunk_path), chunk, TARGET_SR, subtype="PCM_16")
        chunk_meta.append({
            "recording_id": recording_id,
            "chunk_index":  i,
            "chunk_path":   str(chunk_path),
            "duration_sec": round(len(chunk) / TARGET_SR, 2),
            "sample_rate":  TARGET_SR,
        })

    logger.info(f"[{recording_id}] Processed → {len(chunks)} chunks saved to {out_dir}")
    return chunk_meta


def process_all(
    df,
    audio_base_dir: str,
    out_dir: str,
    chunk_sec: int = CHUNK_SEC,
) -> list[dict]:
    """
    Process all audio files in the DataFrame.

    Args:
        df:            DataFrame with recording_id, language columns.
        audio_base_dir: Root directory of downloaded raw audio.
        out_dir:       Root directory for processed chunks.
        chunk_sec:     Chunk length in seconds.

    Returns:
        Flat list of all chunk metadata dicts.
    """
    all_chunks = []
    failed = []

    for _, row in df.iterrows():
        rid   = row["recording_id"]
        lang  = row["language"]
        audio = Path(audio_base_dir) / lang / str(rid) / f"{rid}.wav"

        if not audio.exists():
            logger.warning(f"Audio not found — skipping recording_id={rid}")
            failed.append(rid)
            continue

        chunks = process_audio(audio, out_dir, rid, chunk_sec)
        all_chunks.extend(chunks)

    logger.success(f"Audio processing complete: {len(all_chunks)} chunks, {len(failed)} skipped")
    return all_chunks


if __name__ == "__main__":
    import pandas as pd
    from src.utils.logger import setup_logger
    setup_logger()
    df = pd.read_csv("data/raw/ft_data_raw.csv")
    chunks = process_all(df, "data/raw/audio", "data/processed/audio")
    print(f"Total chunks: {len(chunks)}")
