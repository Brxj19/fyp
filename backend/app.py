from __future__ import annotations

import tempfile
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from pipeline.gloss_mapper import GlossMapper
from pipeline.inference import SignInferencePipeline
from pipeline.stt import WhisperTranscriber

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

transcriber: WhisperTranscriber | None = None
gloss_mapper: GlossMapper | None = None
inference_pipeline: SignInferencePipeline | None = None


def get_transcriber() -> WhisperTranscriber:
    global transcriber
    if transcriber is None:
        transcriber = WhisperTranscriber()
    return transcriber


def get_gloss_mapper() -> GlossMapper:
    global gloss_mapper
    if gloss_mapper is None:
        gloss_mapper = GlossMapper()
    return gloss_mapper


def get_inference_pipeline() -> SignInferencePipeline:
    global inference_pipeline
    if inference_pipeline is None:
        inference_pipeline = SignInferencePipeline()
    return inference_pipeline


@app.get("/")
def index() -> object:
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.post("/api/translate-audio")
def translate_audio() -> object:
    if "audio" not in request.files:
        return jsonify({"error": "Missing audio upload"}), 400

    uploaded = request.files["audio"]
    suffix = Path(uploaded.filename or "audio.wav").suffix or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        uploaded.save(handle.name)
        temp_path = Path(handle.name)

    try:
        text = get_transcriber().transcribe(temp_path)
        mapped = get_gloss_mapper().map_text(text)
        generated = get_inference_pipeline().generate_sequence(mapped["token_ids"]) if mapped["token_ids"] else []
        return jsonify(
            {
                "text": text,
                "glosses": mapped["glosses"],
                "skipped": mapped["skipped"],
                "signs": generated,
            }
        )
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/translate-text")
def translate_text() -> object:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Missing text"}), 400

    mapped = get_gloss_mapper().map_text(text)
    generated = get_inference_pipeline().generate_sequence(mapped["token_ids"]) if mapped["token_ids"] else []
    return jsonify(
        {
            "text": text,
            "glosses": mapped["glosses"],
            "skipped": mapped["skipped"],
            "signs": generated,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
