"""
run_pipeline.py
Master pipeline runner — orchestrates all steps end-to-end.

Steps:
    1. Parse PDF          → data/raw/ft_data_raw.csv
    2. Download from GCP  → data/raw/audio/
    3. Preprocess audio   → data/processed/audio/
    4. Pair conversations → data/processed/conversations.csv
    5. Build JSONL        → data/output/dataset.jsonl
    6. Split dataset      → data/output/splits/{train,val,test}.jsonl
    7. Fine-tune Whisper  → models/whisper-hindi/   (optional --skip_train)

Usage:
    python run_pipeline.py --pdf FT_Data.pdf
    python run_pipeline.py --pdf FT_Data.pdf --skip_download --skip_train
    python run_pipeline.py --help
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from loguru import logger

from src.utils.logger import setup_logger
from src.utils.config  import load_config
from src.ingestion.pdf_parser          import parse_pdf, save_raw
from src.ingestion.gcp_downloader      import download_dataset
from src.preprocessing.audio_processor import process_all
from src.preprocessing.conversation_pairer import pair_conversations
from src.dataset.dataset_builder       import build_jsonl, split_jsonl


def banner(step: int, title: str) -> None:
    logger.info("=" * 60)
    logger.info(f"  STEP {step}: {title}")
    logger.info("=" * 60)


def main(args: argparse.Namespace) -> None:
    setup_logger(log_dir="logs")
    cfg = load_config("configs/config.yaml")

    t0 = time.time()

    # ------------------------------------------------------------------
    # STEP 1 — Parse PDF
    # ------------------------------------------------------------------
    banner(1, "Parse PDF → raw CSV")
    raw_csv = "data/raw/ft_data_raw.csv"
    if Path(raw_csv).exists() and not args.force:
        logger.info(f"Raw CSV already exists, loading: {raw_csv}")
        df = pd.read_csv(raw_csv)
    else:
        df = parse_pdf(args.pdf)
        save_raw(df, raw_csv)
    logger.info(f"Records: {len(df)}")

    # ------------------------------------------------------------------
    # STEP 2 — Download from GCP
    # ------------------------------------------------------------------
    banner(2, "Download audio + transcriptions from GCP")
    downloaded_csv = "data/raw/ft_data_downloaded.csv"
    if args.skip_download:
        logger.info("--skip_download set, loading last download state")
        if Path(downloaded_csv).exists():
            df = pd.read_csv(downloaded_csv)
        else:
            logger.warning("No download CSV found; some paths may be missing")
    else:
        df = download_dataset(df, output_dir="data/raw/audio", workers=8)
        df.to_csv(downloaded_csv, index=False)

    # ------------------------------------------------------------------
    # STEP 3 — Preprocess audio
    # ------------------------------------------------------------------
    banner(3, "Preprocess audio (resample → normalize → chunk)")
    chunk_meta_path = "data/processed/chunk_meta.json"
    if Path(chunk_meta_path).exists() and not args.force:
        import json
        logger.info(f"Chunk metadata found, loading: {chunk_meta_path}")
        with open(chunk_meta_path) as f:
            chunk_meta = json.load(f)
    else:
        chunk_meta = process_all(
            df,
            audio_base_dir="data/raw/audio",
            out_dir="data/processed/audio",
            chunk_sec=cfg.get("preprocessing", {}).get("chunk_size_seconds", 30),
        )
        import json
        Path(chunk_meta_path).parent.mkdir(parents=True, exist_ok=True)
        with open(chunk_meta_path, "w") as f:
            json.dump(chunk_meta, f, indent=2)
    logger.info(f"Total chunks: {len(chunk_meta)}")

    # ------------------------------------------------------------------
    # STEP 4 — Pair conversations
    # ------------------------------------------------------------------
    banner(4, "Pair speaker recordings into conversations")
    conv_path = "data/processed/conversations.csv"
    if Path(conv_path).exists() and not args.force:
        logger.info(f"Conversations CSV found, loading: {conv_path}")
        conversations_df = pd.read_csv(conv_path)
    else:
        conversations_df = pair_conversations(df)
        Path(conv_path).parent.mkdir(parents=True, exist_ok=True)
        conversations_df.to_csv(conv_path, index=False)
    logger.info(f"Conversations: {len(conversations_df)}")

    # ------------------------------------------------------------------
    # STEP 5 — Build JSONL
    # ------------------------------------------------------------------
    banner(5, "Build JSONL fine-tuning dataset")
    jsonl_path = "data/output/dataset.jsonl"
    if Path(jsonl_path).exists() and not args.force:
        logger.info(f"JSONL already exists: {jsonl_path}")
    else:
        build_jsonl(
            chunk_meta=chunk_meta,
            conversations_df=conversations_df,
            trans_base_dir="data/raw/audio",
            out_path=jsonl_path,
        )

    # ------------------------------------------------------------------
    # STEP 6 — Split dataset
    # ------------------------------------------------------------------
    banner(6, "Split into train / val / test")
    split_jsonl(jsonl_path, out_dir="data/output/splits")

    # ------------------------------------------------------------------
    # STEP 7 — Fine-tune Whisper  (optional)
    # ------------------------------------------------------------------
    if not args.skip_train:
        banner(7, "Fine-tune Whisper on Hindi speech")
        from src.dataset.finetune_whisper import train as whisper_train
        whisper_train(
            data_dir="data/output/splits",
            model_name=cfg.get("finetuning", {}).get("model", "openai/whisper-small"),
            output_dir="models/whisper-hindi",
            epochs=cfg.get("finetuning", {}).get("num_epochs", 3),
            batch_size=cfg.get("finetuning", {}).get("batch_size", 8),
            lr=float(cfg.get("finetuning", {}).get("learning_rate", 1e-5)),
        )
    else:
        logger.info("--skip_train set — skipping fine-tuning step")

    elapsed = round(time.time() - t0, 1)
    logger.success(f"Pipeline complete in {elapsed}s ✅")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hindi Speech FT Pipeline")
    parser.add_argument("--pdf",           default="FT_Data.pdf", help="Path to input PDF")
    parser.add_argument("--skip_download", action="store_true",   help="Skip GCP downloads")
    parser.add_argument("--skip_train",    action="store_true",   help="Skip Whisper fine-tuning")
    parser.add_argument("--force",         action="store_true",   help="Re-run all steps ignoring cache")
    args = parser.parse_args()
    main(args)
