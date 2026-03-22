# Hindi Speech Fine-Tuning Pipeline

End-to-end pipeline to parse, download, preprocess, and fine-tune
a Whisper ASR model on Hindi conversational speech data.

---

## Project Structure

```
hindi_speech_ft/
├── configs/
│   └── config.yaml              # All tunable settings
├── data/
│   ├── raw/
│   │   ├── ft_data_raw.csv      # Parsed from PDF (Step 1)
│   │   ├── ft_data_downloaded.csv
│   │   └── audio/               # Downloaded WAV + JSON (Step 2)
│   ├── processed/
│   │   ├── audio/               # 30s chunks (Step 3)
│   │   ├── conversations.csv    # Paired sessions (Step 4)
│   │   └── chunk_meta.json
│   └── output/
│       ├── dataset.jsonl        # Full JSONL dataset (Step 5)
│       └── splits/
│           ├── train.jsonl      # 80%
│           ├── val.jsonl        # 10%
│           └── test.jsonl       # 10%
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py        # Step 1 — PDF → DataFrame
│   │   └── gcp_downloader.py    # Step 2 — Download from GCS
│   ├── preprocessing/
│   │   ├── audio_processor.py   # Step 3 — Resample, normalize, chunk
│   │   └── conversation_pairer.py # Step 4 — Pair speaker sessions
│   ├── dataset/
│   │   ├── dataset_builder.py   # Step 5 & 6 — JSONL + splits
│   │   └── finetune_whisper.py  # Step 7 — Whisper fine-tuning
│   └── utils/
│       ├── logger.py
│       └── config.py
├── tests/
│   └── test_ingestion.py
├── notebooks/
│   └── 01_data_analysis.py
├── models/                      # Saved fine-tuned model
├── logs/                        # Rotating log files
├── requirements.txt
└── run_pipeline.py              # Master runner
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (PDF → fine-tuned model)
python run_pipeline.py --pdf FT_Data.pdf

# 3. Run only data prep (skip download + training)
python run_pipeline.py --pdf FT_Data.pdf --skip_download --skip_train

# 4. Force re-run all steps
python run_pipeline.py --pdf FT_Data.pdf --force
```

---

## Pipeline Steps

| Step | Module | Input | Output |
|------|--------|-------|--------|
| 1 | `pdf_parser.py` | FT_Data.pdf | `ft_data_raw.csv` |
| 2 | `gcp_downloader.py` | CSV + GCS URLs | `data/raw/audio/` |
| 3 | `audio_processor.py` | WAV files | 30s chunks |
| 4 | `conversation_pairer.py` | CSV | `conversations.csv` |
| 5 | `dataset_builder.py` | chunks + transcripts | `dataset.jsonl` |
| 6 | `dataset_builder.py` | JSONL | train/val/test splits |
| 7 | `finetune_whisper.py` | splits | `models/whisper-hindi/` |

---

## Audio Preprocessing

- Resampled to **16 kHz** (Whisper requirement)
- Converted to **mono**
- **Peak-normalized** to [-1, 1]
- **Silence trimmed** at -40 dBFS
- Split into **30-second chunks** (Whisper context window)

---

## Dataset Format (JSONL)

Each line in the output JSONL:

```json
{
  "id": "825780_chunk0000",
  "recording_id": 825780,
  "chunk_index": 0,
  "audio_path": "data/processed/audio/825780/825780_chunk0000.wav",
  "transcript": "नमस्ते, आप कैसे हैं?",
  "language": "hi",
  "duration_sec": 30.0,
  "sample_rate": 16000,
  "speaker_role": "speaker_a",
  "conversation_id": 0,
  "split": "train"
}
```

---

## Fine-Tuning (Whisper)

```bash
python -m src.dataset.finetune_whisper \
    --data_dir data/output/splits \
    --model_name openai/whisper-small \
    --output_dir models/whisper-hindi \
    --epochs 3
```

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

---

## GCP Authentication

For private GCS buckets, set your credentials:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service_account.json"
# or pass Bearer token via gcp_token parameter in gcp_downloader.py
```
