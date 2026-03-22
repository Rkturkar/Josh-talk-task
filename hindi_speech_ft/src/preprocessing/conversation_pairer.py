"""
preprocessing/conversation_pairer.py
Step 4 — Pair speaker recordings into conversations.

Logic:
- Recordings that share the same `duration` value belong to the same session.
- Within a session, the two rows are Speaker A and Speaker B.
- Output: one conversation record per pair, with both speaker's metadata.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger


def pair_conversations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Match recordings into conversation pairs by shared duration.

    Args:
        df: Raw DataFrame with columns user_id, recording_id,
            language, duration, rec_url_gcp, …

    Returns:
        DataFrame with columns:
            conversation_id,
            speaker_a_user_id,  speaker_a_recording_id,
            speaker_b_user_id,  speaker_b_recording_id,
            language, duration,
            speaker_a_rec_url,  speaker_b_rec_url,
            speaker_a_trans_url, speaker_b_trans_url,
            speaker_a_audio_path, speaker_b_audio_path  (if present)
    """
    pairs = []
    skipped = 0
    conv_id = 0

    # Group by (language, duration) — recordings in same session share both
    for (lang, dur), group in df.groupby(["language", "duration"]):
        group = group.reset_index(drop=True)

        if len(group) < 2:
            logger.debug(f"Skipping unpaired recording: lang={lang}, duration={dur}")
            skipped += 1
            continue

        if len(group) > 2:
            # More than 2 — treat as multiple 2-speaker sub-sessions
            logger.warning(f"lang={lang}, dur={dur} has {len(group)} recordings — pairing in order")

        # Pair consecutively: (0,1), (2,3), …
        for i in range(0, len(group) - 1, 2):
            a = group.iloc[i]
            b = group.iloc[i + 1]

            pair = {
                "conversation_id":        conv_id,
                "language":               lang,
                "duration":               dur,
                "speaker_a_user_id":      int(a["user_id"]),
                "speaker_a_recording_id": int(a["recording_id"]),
                "speaker_a_rec_url":      a["rec_url_gcp"],
                "speaker_a_trans_url":    a["transcription_url_gcp"],
                "speaker_b_user_id":      int(b["user_id"]),
                "speaker_b_recording_id": int(b["recording_id"]),
                "speaker_b_rec_url":      b["rec_url_gcp"],
                "speaker_b_trans_url":    b["transcription_url_gcp"],
            }

            # Carry over local paths if available
            for col in ["local_audio_path", "local_transcription_path"]:
                if col in df.columns:
                    pair[f"speaker_a_{col}"] = a.get(col, "")
                    pair[f"speaker_b_{col}"] = b.get(col, "")

            pairs.append(pair)
            conv_id += 1

    result = pd.DataFrame(pairs)
    logger.success(
        f"Paired {len(result)} conversations | {skipped} unpaired recordings skipped"
    )
    return result


def get_speaker_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return per-speaker session counts from the raw DataFrame.
    Useful for identifying prolific or under-represented speakers.
    """
    stats = (
        df.groupby("user_id")
        .agg(
            session_count=("recording_id", "count"),
            total_duration_sec=("duration", "sum"),
            languages=("language", lambda x: list(x.unique())),
        )
        .reset_index()
        .sort_values("session_count", ascending=False)
    )
    return stats


if __name__ == "__main__":
    import pandas as pd
    from src.utils.logger import setup_logger
    setup_logger()

    df = pd.read_csv("data/raw/ft_data_raw.csv")
    pairs = pair_conversations(df)
    pairs.to_csv("data/processed/conversations.csv", index=False)
    print(f"Conversations: {len(pairs)}")
    print(pairs.head(3).to_string())
