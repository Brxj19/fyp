# Audio-to-Sign Language 3D Animation System

This repository implements the v2.0 PRD in `docs/SignLanguage_PRD_v2.docx`.

## Target pipeline

1. Audio input to Whisper speech-to-text
2. English text to ASL gloss tokens with spaCy
3. Gloss tokens to generated `(60, 225)` sign pose sequences with a Transformer
4. Generated keypoints to a browser avatar with Three.js

## Current status

The repository now contains the project scaffold and initial runnable modules for:

- dataset download and vocabulary building
- keypoint extraction pipeline entrypoint
- model definition, loss, dataset, and training loop
- inference pipeline
- Flask backend
- browser frontend shell

The heavy integrations still need real data, pretrained models, and avatar assets.

## Project layout

```text
data/
model/
pipeline/
backend/
frontend/
scripts/
report/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Whisper will download its selected model on first use.

## Suggested next steps

1. Place `WLASL_v0.3.json` in `data/`
2. Run `scripts/build_vocab.py`
3. Download a small WLASL subset with `scripts/download_videos.py`
4. Extract keypoints with `scripts/extract_keypoints.py`
5. Train a baseline model with `model/train.py`
6. Wire the trained checkpoint into `pipeline/inference.py`

## Notes

- Downloaded videos, extracted keypoints, checkpoints, and Mixamo assets are intentionally ignored by git.
- The current frontend is a shell for later Three.js avatar integration.
