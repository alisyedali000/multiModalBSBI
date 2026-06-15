"""Audio feature extraction for exploration and reporting."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


def extract_mfcc(
    audio_path: str | Path,
    n_mfcc: int = 13,
    sr: int = 16000,
) -> np.ndarray:
    y, _ = librosa.load(str(audio_path), sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc


def normalize_mfcc(mfcc: np.ndarray) -> np.ndarray:
    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True) + 1e-8
    return (mfcc - mean) / std


def pad_mfcc_sequence(mfcc: np.ndarray, max_len: int = 100) -> np.ndarray:
    if mfcc.shape[1] >= max_len:
        return mfcc[:, :max_len]
    pad_width = max_len - mfcc.shape[1]
    return np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")


def audio_duration(audio_path: str | Path) -> float:
    y, sr = librosa.load(str(audio_path), sr=None)
    return librosa.get_duration(y=y, sr=sr)
