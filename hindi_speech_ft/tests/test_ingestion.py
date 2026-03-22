"""
tests/test_ingestion.py
Unit tests for PDF parsing and conversation pairing.
"""

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingestion.pdf_parser import _build_urls
from src.preprocessing.conversation_pairer import pair_conversations


# ---------------------------------------------------------------------------
# URL builder
# ---------------------------------------------------------------------------

def test_build_urls_format():
    rec, trans, meta = _build_urls(recording_id=825780, language="hi")
    assert "825780" in rec
    assert rec.startswith("https://storage.googleapis.com")
    assert trans.endswith("_transcription.json")
    assert meta.endswith("_metadata.json")


# ---------------------------------------------------------------------------
# Conversation pairing
# ---------------------------------------------------------------------------

def _make_df(rows):
    return pd.DataFrame(rows, columns=["user_id","recording_id","language","duration",
                                        "rec_url_gcp","transcription_url_gcp","metadata_url_gcp"])

def test_pair_basic():
    df = _make_df([
        [1, 101, "hi", 443, "url_a", "trans_a", "meta_a"],
        [2, 102, "hi", 443, "url_b", "trans_b", "meta_b"],
    ])
    pairs = pair_conversations(df)
    assert len(pairs) == 1
    assert pairs.iloc[0]["speaker_a_recording_id"] == 101
    assert pairs.iloc[0]["speaker_b_recording_id"] == 102


def test_pair_multiple_sessions():
    df = _make_df([
        [1, 101, "hi", 443, "u","t","m"],
        [2, 102, "hi", 443, "u","t","m"],
        [3, 201, "hi", 580, "u","t","m"],
        [4, 202, "hi", 580, "u","t","m"],
    ])
    pairs = pair_conversations(df)
    assert len(pairs) == 2


def test_unpaired_recording_skipped():
    df = _make_df([
        [1, 101, "hi", 443, "u","t","m"],
        # no second recording with duration=443
    ])
    pairs = pair_conversations(df)
    assert len(pairs) == 0


def test_conversation_id_unique():
    df = _make_df([
        [1, 101, "hi", 443, "u","t","m"],
        [2, 102, "hi", 443, "u","t","m"],
        [3, 201, "hi", 580, "u","t","m"],
        [4, 202, "hi", 580, "u","t","m"],
    ])
    pairs = pair_conversations(df)
    assert pairs["conversation_id"].nunique() == 2


# ---------------------------------------------------------------------------
# Audio processor helpers (lightweight — no file I/O)
# ---------------------------------------------------------------------------

import numpy as np
from src.preprocessing.audio_processor import normalize, chunk_audio

def test_normalize():
    y = np.array([0.0, 0.5, -1.0, 0.25])
    n = normalize(y)
    assert abs(np.max(np.abs(n)) - 1.0) < 1e-6

def test_normalize_silence():
    y = np.zeros(100)
    n = normalize(y)
    assert np.all(n == 0)

def test_chunk_audio_count():
    sr = 16000
    y  = np.zeros(sr * 65)  # 65 seconds
    chunks = chunk_audio(y, sr, chunk_sec=30)
    assert len(chunks) == 3  # 30+30+5 → 3 chunks (last padded)

def test_chunk_audio_length():
    sr = 16000
    y  = np.zeros(sr * 10)
    chunks = chunk_audio(y, sr, chunk_sec=30)
    assert len(chunks) == 1
    assert len(chunks[0]) == sr * 30  # padded to 30s
