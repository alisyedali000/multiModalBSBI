"""Whisper-based automatic speech recognition."""
from __future__ import annotations

import tempfile
from pathlib import Path

import librosa
import numpy as np
import whisper


class WhisperASR:
    _instance = None

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self.model = whisper.load_model(model_name)

    @classmethod
    def get_instance(cls, model_name: str = "base") -> "WhisperASR":
        if cls._instance is None:
            cls._instance = cls(model_name)
        return cls._instance

    def _load_audio(self, audio_input: str | Path | bytes) -> np.ndarray:
        if isinstance(audio_input, bytes):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_input)
                path = tmp.name
            audio, _ = librosa.load(path, sr=16000)
            Path(path).unlink(missing_ok=True)
            return audio.astype(np.float32)
        audio, _ = librosa.load(str(audio_input), sr=16000)
        return audio.astype(np.float32)

    def transcribe(self, audio_input: str | Path | bytes) -> dict:
        audio = self._load_audio(audio_input)
        return self.model.transcribe(audio, language="en", fp16=False)

    def transcribe_text(self, audio_input) -> str:
        result = self.transcribe(audio_input)
        return result.get("text", "").strip()
