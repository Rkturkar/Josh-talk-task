"""
notebooks/01_data_analysis.py
Exploratory data analysis on the FT dataset.
Run as a script or open in Jupyter as a % notebook.
"""

# %% [markdown]
# # Hindi Speech FT Dataset — Exploratory Analysis

# %%
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, "..")

df = pd.read_csv("../data/raw/ft_data_raw.csv")
print(f"Shape: {df.shape}")
df.head()

# %% [markdown]
# ## Basic Statistics

# %%
print("=== Dataset Overview ===")
print(f"Total recordings : {len(df)}")
print(f"Unique users     : {df['user_id'].nunique()}")
print(f"Languages        : {df['language'].unique()}")
print(f"\nDuration (seconds):")
print(df['duration'].describe().round(1))

# %% [markdown]
# ## Duration Distribution

# %%
duration_min = df['duration'] / 60
print(f"\nDuration range: {duration_min.min():.1f} – {duration_min.max():.1f} minutes")
print(f"Mean duration : {duration_min.mean():.1f} minutes")
print(f"Total audio   : {duration_min.sum():.1f} minutes ({duration_min.sum()/60:.1f} hours)")

# %% [markdown]
# ## Speaker Analysis

# %%
speaker_counts = df.groupby('user_id').agg(
    sessions=('recording_id','count'),
    total_dur_min=('duration', lambda x: x.sum()/60)
).sort_values('sessions', ascending=False)

print("\n=== Top 10 Speakers ===")
print(speaker_counts.head(10).round(1))

multi_session = speaker_counts[speaker_counts['sessions'] > 1]
print(f"\nSpeakers with >1 session: {len(multi_session)}")

# %% [markdown]
# ## Conversation Pairs

# %%
# Recordings sharing the same duration are paired conversations
paired = df.groupby(['language','duration']).filter(lambda g: len(g) == 2)
unpaired = df.groupby(['language','duration']).filter(lambda g: len(g) != 2)
print(f"Paired recordings  : {len(paired)}  ({len(paired)//2} conversation pairs)")
print(f"Unpaired recordings: {len(unpaired)}")

# %% [markdown]
# ## Data Quality

# %%
print("\n=== Data Quality ===")
print(f"Missing values:\n{df.isnull().sum()}")
print(f"\nDuplicate recording_ids: {df['recording_id'].duplicated().sum()}")

# Duration buckets
buckets = pd.cut(df['duration'], bins=[0,300,600,900,1200,2000],
                  labels=['<5min','5-10min','10-15min','15-20min','>20min'])
print(f"\nDuration distribution:\n{buckets.value_counts().sort_index()}")
