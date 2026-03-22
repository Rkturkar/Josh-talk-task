"""
dataset/finetune_whisper.py
Step 6 — Fine-tune OpenAI Whisper on the Hindi speech dataset.

Uses HuggingFace Trainer with:
- WhisperForConditionalGeneration
- WhisperFeatureExtractor + WhisperTokenizer
- WER metric evaluation
- FP16 mixed-precision training
- Gradient checkpointing for memory efficiency

Usage:
    python -m src.dataset.finetune_whisper \
        --data_dir data/output/splits \
        --model_name openai/whisper-small \
        --output_dir models/whisper-hindi \
        --epochs 3

Requirements:
    pip install transformers datasets accelerate evaluate jiwer
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate
from loguru import logger


# ---------------------------------------------------------------------------
# Data collator
# ---------------------------------------------------------------------------

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor:    WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_split_from_jsonl(jsonl_path: str) -> Dataset:
    """Load a JSONL split file into a HuggingFace Dataset."""
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            records.append({
                "audio":      rec["audio_path"],
                "transcript": rec["transcript"],
                "language":   rec["language"],
            })
    ds = Dataset.from_list(records)
    ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
    return ds


def prepare_dataset(
    batch: dict,
    processor: WhisperProcessor,
) -> dict:
    """Feature extraction + tokenization for one batch element."""
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcript"]).input_ids
    return batch


# ---------------------------------------------------------------------------
# WER metric
# ---------------------------------------------------------------------------

def build_compute_metrics(processor: WhisperProcessor):
    metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str  = processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    data_dir:    str,
    model_name:  str = "openai/whisper-small",
    output_dir:  str = "models/whisper-hindi",
    language:    str = "hindi",
    task:        str = "transcribe",
    epochs:      int = 3,
    batch_size:  int = 8,
    lr:          float = 1e-5,
    fp16:        bool = True,
) -> None:
    logger.info(f"Loading model: {model_name}")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    tokenizer         = WhisperTokenizer.from_pretrained(
        model_name, language=language, task=task
    )
    processor = WhisperProcessor.from_pretrained(
        model_name, language=language, task=task
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.generation_config.language = language
    model.generation_config.task     = task
    model.generation_config.forced_decoder_ids = None

    # Load dataset splits
    logger.info(f"Loading splits from {data_dir}")
    raw_ds = DatasetDict({
        "train": load_split_from_jsonl(f"{data_dir}/train.jsonl"),
        "eval":  load_split_from_jsonl(f"{data_dir}/val.jsonl"),
    })

    # Preprocess
    logger.info("Extracting features…")
    raw_ds = raw_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=raw_ds.column_names["train"],
        num_proc=1,
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        warmup_steps=500,
        max_steps=epochs * len(raw_ds["train"]) // batch_size,
        gradient_checkpointing=True,
        fp16=fp16,
        evaluation_strategy="steps",
        per_device_eval_batch_size=batch_size,
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=500,
        eval_steps=500,
        logging_steps=100,
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=raw_ds["train"],
        eval_dataset=raw_ds["eval"],
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(processor),
        tokenizer=processor.feature_extractor,
    )

    logger.info("Starting training…")
    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    logger.success(f"Model saved → {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.utils.logger import setup_logger
    setup_logger()

    parser = argparse.ArgumentParser(description="Fine-tune Whisper on Hindi speech")
    parser.add_argument("--data_dir",   default="data/output/splits")
    parser.add_argument("--model_name", default="openai/whisper-small")
    parser.add_argument("--output_dir", default="models/whisper-hindi")
    parser.add_argument("--epochs",     type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr",         type=float, default=1e-5)
    parser.add_argument("--no_fp16",    action="store_true")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fp16=not args.no_fp16,
    )
