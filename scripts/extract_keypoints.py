from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

POSE_DIMS = 225
SEQ_LEN = 60
TOTAL_JOINTS = 75


def get_holistic_class():
    solutions = getattr(mp, "solutions", None)
    if solutions is not None and hasattr(solutions, "holistic"):
        return solutions.holistic.Holistic

    try:
        from mediapipe.python.solutions.holistic import Holistic

        return Holistic
    except ImportError as exc:  # pragma: no cover - import-path dependent
        raise RuntimeError(
            "MediaPipe Holistic is unavailable. Install a compatible mediapipe package "
            "and verify it exposes either 'mediapipe.solutions' or "
            "'mediapipe.python.solutions.holistic'."
        ) from exc


def flatten_landmarks(results: object) -> tuple[np.ndarray, float]:
    frame = np.zeros(POSE_DIMS, dtype=np.float32)
    cursor = 0
    detected_joints = 0

    groups = (
        getattr(results, "pose_landmarks", None),
        getattr(results, "left_hand_landmarks", None),
        getattr(results, "right_hand_landmarks", None),
    )
    counts = (33, 21, 21)

    for group, expected in zip(groups, counts, strict=True):
        if group is None:
            cursor += expected * 3
            continue
        detected_joints += min(len(group.landmark), expected)
        for landmark in group.landmark[:expected]:
            frame[cursor : cursor + 3] = (landmark.x, landmark.y, landmark.z)
            cursor += 3

    landmark_ratio = detected_joints / TOTAL_JOINTS
    return frame, landmark_ratio


def smooth_sequence(array: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return array
    return gaussian_filter1d(array, sigma=sigma, axis=0, mode="nearest")


def normalize_and_pad(sequence: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    mean = sequence.mean(axis=0, keepdims=True)
    std = sequence.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    sequence = (sequence - mean) / std

    if len(sequence) >= seq_len:
        return sequence[:seq_len]

    pad = np.repeat(sequence[-1][None, :], seq_len - len(sequence), axis=0)
    return np.concatenate([sequence, pad], axis=0)


def compute_motion(sequence: np.ndarray) -> float:
    if len(sequence) < 2:
        return 0.0
    diffs = np.diff(sequence, axis=0)
    return float(np.linalg.norm(diffs, axis=1).mean())


def process_video(
    video_path: Path,
    *,
    seq_len: int,
    min_frame_landmark_ratio: float,
    min_valid_frame_ratio: float,
    min_usable_frames: int,
    min_motion: float,
    smooth_sigma: float,
) -> tuple[np.ndarray, dict[str, float | int]]:
    holistic_class = get_holistic_class()
    holistic = holistic_class(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        refine_face_landmarks=False,
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        holistic.close()
        raise RuntimeError("OpenCV could not open the video stream")

    usable_frames: list[np.ndarray] = []
    landmark_ratios: list[float] = []
    total_frames = 0

    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            total_frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            flattened, landmark_ratio = flatten_landmarks(results)
            landmark_ratios.append(landmark_ratio)
            if landmark_ratio >= min_frame_landmark_ratio:
                usable_frames.append(flattened)
    finally:
        capture.release()
        holistic.close()

    if total_frames == 0:
        raise RuntimeError("No readable frames were found in the video")

    if len(usable_frames) < min_usable_frames:
        raise RuntimeError(
            f"Too few usable frames ({len(usable_frames)}) below minimum {min_usable_frames}"
        )

    valid_frame_ratio = len(usable_frames) / total_frames
    if valid_frame_ratio < min_valid_frame_ratio:
        raise RuntimeError(
            f"Valid frame ratio {valid_frame_ratio:.2f} below minimum {min_valid_frame_ratio:.2f}"
        )

    sequence = np.stack(usable_frames).astype(np.float32)
    raw_motion = compute_motion(sequence)
    if raw_motion < min_motion:
        raise RuntimeError(f"Motion score {raw_motion:.4f} below minimum {min_motion:.4f}")

    sequence = smooth_sequence(sequence, sigma=smooth_sigma)
    keypoints = normalize_and_pad(sequence, seq_len=seq_len)
    stats: dict[str, float | int] = {
        "total_frames": total_frames,
        "usable_frames": len(usable_frames),
        "valid_frame_ratio": round(valid_frame_ratio, 4),
        "mean_landmark_ratio": round(float(np.mean(landmark_ratios)), 4),
        "motion_score": round(raw_motion, 6),
    }
    return keypoints, stats


def load_video_paths(video_dir: Path, video_list_path: Path | None) -> list[Path]:
    if video_list_path is None:
        return sorted(video_dir.glob("*/*.mp4"))

    raw_paths = video_list_path.read_text(encoding="utf-8").splitlines()
    paths: list[Path] = []
    for raw_path in raw_paths:
        stripped = raw_path.strip()
        if not stripped:
            continue
        paths.append(Path(stripped))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe keypoints from videos.")
    parser.add_argument("--video-dir", default="data/videos")
    parser.add_argument("--output-dir", default="data/keypoints")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--min-frame-landmark-ratio", type=float, default=0.2)
    parser.add_argument("--min-valid-frame-ratio", type=float, default=0.35)
    parser.add_argument("--min-usable-frames", type=int, default=12)
    parser.add_argument("--min-motion", type=float, default=0.02)
    parser.add_argument("--smooth-sigma", type=float, default=1.0)
    parser.add_argument(
        "--report-path",
        default="data/keypoints/extraction_report.json",
        help="JSON summary written after extraction",
    )
    parser.add_argument(
        "--video-list",
        default=None,
        help="Optional text file with one video path per line. When provided, only these videos are processed.",
    )
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path)
    video_list_path = Path(args.video_list) if args.video_list else None
    video_paths = load_video_paths(video_dir, video_list_path)

    summary = {
        "processed": 0,
        "saved": 0,
        "failed": 0,
        "failure_reasons": Counter(),
        "per_gloss": defaultdict(lambda: {"saved": 0, "failed": 0}),
        "files": [],
    }

    for video_path in tqdm(video_paths, desc="videos"):
        gloss = video_path.parent.name
        output_path = output_dir / gloss / f"{video_path.stem}.npy"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary["processed"] += 1

        try:
            keypoints, stats = process_video(
                video_path,
                seq_len=args.seq_len,
                min_frame_landmark_ratio=args.min_frame_landmark_ratio,
                min_valid_frame_ratio=args.min_valid_frame_ratio,
                min_usable_frames=args.min_usable_frames,
                min_motion=args.min_motion,
                smooth_sigma=args.smooth_sigma,
            )
            np.save(output_path, keypoints)
            summary["saved"] += 1
            summary["per_gloss"][gloss]["saved"] += 1
            summary["files"].append(
                {
                    "video": str(video_path),
                    "status": "saved",
                    "output": str(output_path),
                    **stats,
                }
            )
        except Exception as exc:  # pragma: no cover - best effort batch job
            reason = str(exc)
            summary["failed"] += 1
            summary["per_gloss"][gloss]["failed"] += 1
            summary["failure_reasons"][reason] += 1
            summary["files"].append(
                {
                    "video": str(video_path),
                    "status": "failed",
                    "reason": reason,
                }
            )
            print(f"Skipped: {video_path} ({reason})")

    report_payload = {
        "processed": summary["processed"],
        "saved": summary["saved"],
        "failed": summary["failed"],
        "failure_reasons": dict(summary["failure_reasons"]),
        "per_gloss": dict(summary["per_gloss"]),
        "files": summary["files"],
        "config": {
            "seq_len": args.seq_len,
            "min_frame_landmark_ratio": args.min_frame_landmark_ratio,
            "min_valid_frame_ratio": args.min_valid_frame_ratio,
            "min_usable_frames": args.min_usable_frames,
            "min_motion": args.min_motion,
            "smooth_sigma": args.smooth_sigma,
            "video_list": str(video_list_path) if video_list_path else None,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    print(
        f"Extraction complete: processed={summary['processed']} "
        f"saved={summary['saved']} failed={summary['failed']}"
    )
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
