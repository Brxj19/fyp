from __future__ import annotations

from pathlib import Path

import whisper


class WhisperTranscriber:
    def __init__(self, model_name: str = "base") -> None:
        self.model = whisper.load_model(model_name)

    def transcribe(self, audio_path: str | Path) -> str:
        result = self.model.transcribe(str(audio_path))
        return result.get("text", "").strip()
