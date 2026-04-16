# Runbook

This runbook documents the current execution flow for the project scaffold in this repository.

## 1. Preconditions

- Python 3.10 or newer
- `ffmpeg` available on the system path for Whisper audio handling
- internet access for:
  - Python package installation
  - spaCy model download
  - Whisper model download on first use
  - WLASL video download if using `scripts/download_videos.py`

## 2. Repository Layout

Important paths:

- `data/WLASL_v0.3.json`: WLASL metadata file
- `data/videos/`: downloaded sign videos
- `data/keypoints/`: extracted normalized keypoint sequences
- `data/vocab.json`: gloss to token mapping
- `model/checkpoints/best_model.pth`: trained model checkpoint
- `backend/app.py`: Flask server entrypoint
- `frontend/`: browser UI

## 3. Dataset Download First

The project scripts depend on WLASL metadata before vocabulary building, video download, or training can start.

### 3.1 Clone the WLASL repository

From the project root, clone the dataset repository locally:

```bash
git clone https://github.com/dxli94/WLASL.git /tmp/WLASL
```

This gives you access to the metadata file:

```text
/tmp/WLASL/start_kit/WLASL_v0.3.json
```

### 3.2 Copy the metadata file into this project

Create the local data directory if needed and copy the metadata file:

```bash
mkdir -p data
cp /tmp/WLASL/start_kit/WLASL_v0.3.json data/WLASL_v0.3.json
```

Verify it exists:

```bash
ls -lh data/WLASL_v0.3.json
```

### 3.3 Optional: keep the dataset repo for inspection

If you want to inspect WLASL helper files later, keep the clone in a local directory outside this repo. Otherwise, only `data/WLASL_v0.3.json` is required for the current scripts.

## 4. Environment Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

This project currently relies on the legacy MediaPipe Holistic Python solution API. The requirements pin `mediapipe==0.10.21` because newer wheels can expose only the Tasks API and break `Holistic`.

Install the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

Optional sanity checks:

```bash
python3 -m compileall backend model pipeline scripts
python -c "import whisper; whisper.load_model('base')"
python -c "import mediapipe as mp; print(mp.__version__); print(hasattr(mp, 'solutions'))"
```

The last command should print a version below `0.10.31` and `True`.
The expected working target for this project is `0.10.21` and `True`.

## 5. Data Preparation

### 5.1 Build the vocabulary

Generate the WLASL-100 gloss vocabulary:

```bash
python scripts/build_vocab.py --metadata data/WLASL_v0.3.json --output data/vocab.json --max-glosses 100
```

Expected output:

- `data/vocab.json`

### 5.2 Download videos

Download videos for the first 100 glosses:

```bash
python scripts/download_videos.py --metadata data/WLASL_v0.3.json --output-dir data/videos --max-glosses 100
```

Expected output:

- video files under `data/videos/<gloss>/`

Notes:

- WLASL URLs may be dead or partially unavailable.
- If download coverage is poor, reduce `--max-glosses` and validate with a smaller subset first.

### 5.3 Extract MediaPipe keypoints strictly

Process the downloaded videos into normalized `(60, 225)` arrays with quality filtering:

```bash
python scripts/extract_keypoints.py \
  --video-dir data/videos \
  --output-dir data/keypoints \
  --report-path data/keypoints/extraction_report.json \
  --min-frame-landmark-ratio 0.2 \
  --min-valid-frame-ratio 0.35 \
  --min-usable-frames 12 \
  --min-motion 0.02 \
  --smooth-sigma 1.0
```

Expected output:

- `.npy` files under `data/keypoints/<gloss>/`
- extraction summary at `data/keypoints/extraction_report.json`

Notes:

- The extractor now rejects unreadable videos, low-validity detections, and low-motion samples instead of silently saving junk arrays.
- The current extractor uses pose + left hand + right hand only.
- Face landmarks are not included in the current scaffold.

### 5.4 Inspect and clean extracted keypoints

Run the inspection pass before any training job:

```bash
python scripts/inspect_keypoints.py \
  --keypoint-dir data/keypoints \
  --report-path data/keypoints/inspection_report.json
```

This reports:

- zero-like samples
- non-finite samples
- low-motion samples
- low-variance samples

If you want to remove bad files automatically:

```bash
python scripts/inspect_keypoints.py \
  --keypoint-dir data/keypoints \
  --report-path data/keypoints/inspection_report.json \
  --remove-zero \
  --remove-low-motion \
  --remove-low-variance \
  --remove-non-finite
```

Recommended validation after cleanup:

```bash
find data/keypoints -name '*.npy' | wc -l
for d in data/keypoints/*; do [ -d "$d" ] && echo "$(basename "$d") $(find "$d" -name '*.npy' | wc -l)"; done | sort
```

## 6. Model Training

Train only after the extraction and inspection passes look healthy.

Run training from the repository root as a module:

```bash
python -m model.train \
  --keypoint-dir data/keypoints \
  --vocab-path data/vocab.json \
  --checkpoint model/checkpoints/best_model.pth \
  --epochs 10 \
  --batch-size 8 \
  --lr 1e-4 \
  --val-split 0.2 \
  --seed 42
```

Expected output:

- epoch logs printed to the console
- best checkpoint written to `model/checkpoints/best_model.pth`

Notes:

- The train/validation split is seed-controlled for repeatability.
- If training is too slow, reduce dataset size or epochs first.
- If there are no extracted keypoints, training exits with an error.
- Do not treat a short 3-epoch run as a quality benchmark; use it only as a smoke test.

## 7. Run the Web App

Start the Flask backend from the repository root:

```bash
python -m backend.app
```

Default Flask URL:

```text
http://127.0.0.1:5000
```

Then open that URL in the browser.

## 8. Runtime Flow

At runtime, the app performs:

1. audio upload or browser recording
2. Whisper transcription
3. spaCy-based gloss mapping
4. checkpoint loading
5. autoregressive pose generation for each gloss
6. JSON response back to the frontend

The frontend currently:

- uploads or records audio
- accepts direct text input for gloss testing
- displays the JSON response
- shows a 2D pose preview
- loads a GLB avatar in a Three.js viewer

Mixamo retargeting is still approximate and should not be treated as the primary quality signal. Dataset quality and predicted keypoints are the real upstream determinants.

## 9. Known Required Assets

The current scaffold expects these resources to exist for full execution:

- `data/WLASL_v0.3.json`
- installed Python dependencies
- Whisper base model download on first use
- `model/checkpoints/best_model.pth`
- `data/keypoints/extraction_report.json` and `data/keypoints/inspection_report.json` after the data-quality passes

For future avatar integration, you will also need:

- `frontend/assets/ybot.glb` or equivalent Mixamo avatar

## 10. Common Failure Modes

### Missing metadata

Symptom:

- `build_vocab.py` or `download_videos.py` fails with file not found

Fix:

- place `WLASL_v0.3.json` under `data/`

### Missing spaCy model

Symptom:

- backend fails when loading `en_core_web_sm`

Fix:

```bash
python -m spacy download en_core_web_sm
```

### Incompatible MediaPipe package

Symptom:

- extraction fails with `module 'mediapipe' has no attribute 'solutions'`
- extraction fails with `MediaPipe Holistic is unavailable`

Cause:

- a newer MediaPipe wheel is installed that exposes the Tasks API but not the legacy Holistic solution API used by this project

Fix in the active virtualenv:

```bash
pip uninstall -y mediapipe
pip install --no-cache-dir --force-reinstall "numpy<2" "protobuf>=4.25.3,<5" "mediapipe==0.10.21"
python -c "import mediapipe as mp; print(mp.__version__); print(hasattr(mp, 'solutions'))"
```

Expected result:

- the printed version is `0.10.21`
- `hasattr(mp, 'solutions')` prints `True`

If that still fails on your current interpreter, recreate the venv with Python 3.10 and reinstall the requirements before retrying extraction.

### Missing checkpoint

Symptom:

- backend fails while initializing `SignInferencePipeline`

Fix:

- train the model first, or place a valid checkpoint at `model/checkpoints/best_model.pth`

### Whisper startup/download issue

Symptom:

- first transcription call is slow or fails

Fix:

- ensure network access for initial model download
- pre-download with:

```bash
python -c "import whisper; whisper.load_model('base')"
```

### No keypoints available

Symptom:

- `model/train.py` raises `No keypoint samples found`

Fix:

- confirm videos were downloaded
- confirm extraction created `.npy` files under `data/keypoints/`
- inspect `data/keypoints/extraction_report.json`
- run `scripts/inspect_keypoints.py` and verify that aggressive cleanup did not remove almost everything

### Too many zero or weak samples

Symptom:

- inspection shows many `zero_like`, `low_motion`, or `low_variance` files
- training converges poorly or generated motion looks weak

Fix:

- rerun extraction with strict thresholds
- inspect `data/keypoints/extraction_report.json`
- clean bad `.npy` files with `scripts/inspect_keypoints.py`
- redownload weak glosses or reduce to a smaller, cleaner subset before retraining

### Browser recording not working

Symptom:

- microphone access fails in the browser

Fix:

- allow microphone permission for the site
- test with file upload first

## 11. Recommended Execution Order

Run the project in this order:

1. create virtual environment
2. clone WLASL metadata repository
3. copy `WLASL_v0.3.json` into `data/`
4. install Python dependencies
5. download spaCy model
6. build `data/vocab.json`
7. download videos
8. extract keypoints with strict quality thresholds
9. inspect and clean extracted keypoints
10. verify per-gloss sample counts
11. train the model
12. start the Flask backend
13. open the browser UI and test text or audio input

## 12. Current Scope Limits

This repository is currently a scaffold plus baseline implementation. It is not yet a production-complete end-to-end sign animation system.

Current limitations:

- no fully accurate Mixamo retargeting yet
- no evaluation scripts for pose quality or MPJPE yet
- no continuous multi-word motion blending beyond per-gloss sequence generation
- no dataset archive fallback for dead WLASL URLs

## 13. Suggested Next Operator Tasks

If you are continuing implementation, the next useful tasks are:

1. install dependencies and verify local environment
2. add the WLASL metadata file
3. validate download coverage for a 10 to 20 gloss subset
4. run strict extraction and inspect the report
5. clean low-quality keypoint files
6. retrain on the clean subset
7. only then invest more time in avatar retargeting
