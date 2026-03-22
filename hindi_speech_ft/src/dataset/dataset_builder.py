"""
dataset/dataset_builder.py
Step 5 — Build a HuggingFace-compatible dataset in JSONL format.

Output schema (one record per audio chunk):
{
    "id":            "recording_id_chunkXXXX",
    "recording_id":  int,
    "chunk_index":   int,
    "audio_path":    "/path/to/chunk.wav",
    "transcript":    "transcribed text …",
    "language":      "hi",
    "duration_sec":  float,
    "sample_rate":   16000,
    "speaker_role":  "speaker_a" | "speaker_b",
    "conversation_id": int,
    "split":         "train" | "val" | "test"
}
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED   = 42


def load_transcript(trans_path: str) -> str:
    """
    Load transcript text from a JSON transcription file.
    Handles common schemas: {"text": "…"} or {"transcript": "…"}.
    """
    p = Path(trans_path)
    if not p.exists():
        return ""
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # Try common keys
        for key in ("text", "transcript", "transcription", "content"):
            if key in data:
                return str(data[key]).strip()
        # Fallback: join all string values
        return " ".join(str(v) for v in data.values() if isinstance(v, str))
    except Exception as e:
        logger.warning(f"Could not load transcript {trans_path}: {e}")
        return ""


def assign_splits(n: int, seed: int = SEED) -> list[str]:
    """Return a shuffled list of split labels of length n."""
    random.seed(seed)
    splits = []
    for label, ratio in SPLITS.items():
        splits.extend([label] * round(ratio * n))
    # Pad/trim to exactly n
    while len(splits) < n:
        splits.append("train")
    splits = splits[:n]
    random.shuffle(splits)
    return splits


def build_jsonl(
    chunk_meta: list[dict],
    conversations_df: pd.DataFrame,
    trans_base_dir: str,
    out_path: str,
) -> None:
    """
    Build JSONL fine-tuning dataset from chunk metadata.

    Args:
        chunk_meta:        List of dicts from audio_processor.process_all().
        conversations_df:  Paired conversations DataFrame.
        trans_base_dir:    Root dir of downloaded transcription JSONs.
        out_path:          Output .jsonl file path.
    """
    # Build lookup: recording_id → {conversation_id, speaker_role, trans_path}
    lookup: dict[int, dict] = {}
    for _, row in conversations_df.iterrows():
        for role in ("a", "b"):
            rid = row[f"speaker_{role}_recording_id"]
            lookup[rid] = {
                "conversation_id": int(row["conversation_id"]),
                "speaker_role":    f"speaker_{role}",
                "language":        row["language"],
            }

    splits = assign_splits(len(chunk_meta))
    records = []

    for chunk, split in zip(chunk_meta, splits):
        rid   = chunk["recording_id"]
        cidx  = chunk["chunk_index"]
        info  = lookup.get(rid, {})
        lang  = info.get("language", "hi")

        # Locate transcription file
        trans_path = Path(trans_base_dir) / lang / str(rid) / f"{rid}_transcription.json"
        transcript = load_transcript(str(trans_path))

        record = {
            "id":              f"{rid}_chunk{cidx:04d}",
            "recording_id":    rid,
            "chunk_index":     cidx,
            "audio_path":      chunk["chunk_path"],
            "transcript":      transcript,
            "language":        lang,
            "duration_sec":    chunk["duration_sec"],
            "sample_rate":     chunk["sample_rate"],
            "speaker_role":    info.get("speaker_role", "unknown"),
            "conversation_id": info.get("conversation_id", -1),
            "split":           split,
        }
        records.append(record)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train = sum(1 for r in records if r["split"] == "train")
    val   = sum(1 for r in records if r["split"] == "val")
    test  = sum(1 for r in records if r["split"] == "test")
    logger.success(
        f"JSONL dataset saved → {out_path}\n"
        f"  Total: {len(records)} | train: {train} | val: {val} | test: {test}"
    )


def split_jsonl(jsonl_path: str, out_dir: str) -> None:
    """
    Split a single JSONL file into train/val/test JSONL files.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list] = {"train": [], "val": [], "test": []}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            buckets[rec["split"]].append(rec)

    for split, recs in buckets.items():
        path = out / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logger.info(f"  {split}: {len(recs)} records → {path}")


if __name__ == "__main__":
    from src.utils.logger import setup_logger
    setup_logger()
    # Example usage — adjust paths as needed
    import pickle
    chunks = []  # populate from audio_processor
    conv_df = pd.read_csv("data/processed/conversations.csv")
    build_jsonl(chunks, conv_df, "data/raw/audio", "data/output/dataset.jsonl")
    split_jsonl("data/output/dataset.jsonl", "data/output/splits")
