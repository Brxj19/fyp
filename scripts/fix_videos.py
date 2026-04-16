from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


def ensure_ffmpeg_available() -> None:
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: FFmpeg is not installed or not on PATH.")
        print("Install it with:")
        print("  Ubuntu/Debian:  sudo apt install ffmpeg")
        print("  macOS:          brew install ffmpeg")
        print("  Windows:        https://ffmpeg.org/download.html")
        sys.exit(1)


def load_report(report_path: Path) -> dict:
    with report_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_report(report_path: Path, payload: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def summarize_counts(files: list[dict]) -> tuple[dict[str, int], dict[str, dict[str, int]], dict[str, int]]:
    saved = 0
    failed = 0
    per_gloss: dict[str, dict[str, int]] = defaultdict(lambda: {"saved": 0, "failed": 0})
    failure_reasons: Counter[str] = Counter()

    for entry in files:
        gloss = Path(entry["video"]).parent.name
        if entry.get("status") == "saved":
            saved += 1
            per_gloss[gloss]["saved"] += 1
        else:
            failed += 1
            per_gloss[gloss]["failed"] += 1
            failure_reasons[str(entry.get("reason", "unknown_failure"))] += 1

    return (
        {"processed": len(files), "saved": saved, "failed": failed},
        dict(per_gloss),
        dict(failure_reasons),
    )


def update_top_level_counts(report: dict) -> None:
    counts, per_gloss, failure_reasons = summarize_counts(report.get("files", []))
    report["processed"] = counts["processed"]
    report["saved"] = counts["saved"]
    report["failed"] = counts["failed"]
    report["per_gloss"] = per_gloss
    report["failure_reasons"] = failure_reasons


def fix_video_with_ffmpeg(video_path: Path) -> bool:
    temp_path = video_path.with_name(f"{video_path.stem}_fixed{video_path.suffix}")
    command = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-y",
        str(temp_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0 and temp_path.exists():
        os.replace(temp_path, video_path)
        return True

    if temp_path.exists():
        temp_path.unlink()
    return False


def run_targeted_extraction(
    *,
    fixed_paths: list[Path],
    extract_script: Path,
    output_dir: Path,
    config: dict,
) -> Path:
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as handle:
        handle.write("\n".join(str(path) for path in fixed_paths))
        video_list_path = Path(handle.name)

    temp_report_path = output_dir / "fixed_reextract_report.json"
    command = [
        sys.executable,
        str(extract_script),
        "--output-dir",
        str(output_dir),
        "--report-path",
        str(temp_report_path),
        "--video-list",
        str(video_list_path),
        "--seq-len",
        str(config.get("seq_len", 60)),
        "--min-frame-landmark-ratio",
        str(config.get("min_frame_landmark_ratio", 0.2)),
        "--min-valid-frame-ratio",
        str(config.get("min_valid_frame_ratio", 0.35)),
        "--min-usable-frames",
        str(config.get("min_usable_frames", 12)),
        "--min-motion",
        str(config.get("min_motion", 0.02)),
        "--smooth-sigma",
        str(config.get("smooth_sigma", 1.0)),
    ]
    try:
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Targeted extraction failed with exit code {result.returncode}")
    finally:
        video_list_path.unlink(missing_ok=True)

    return temp_report_path


def merge_reports(existing_report: dict, rerun_report: dict) -> None:
    existing_by_video = {entry["video"]: entry for entry in existing_report.get("files", [])}
    rerun_by_video = {entry["video"]: entry for entry in rerun_report.get("files", [])}

    for video, rerun_entry in rerun_by_video.items():
        if rerun_entry.get("status") == "saved":
            existing_by_video[video] = rerun_entry

    existing_report["files"] = list(existing_by_video.values())
    update_top_level_counts(existing_report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair codec-incompatible WLASL videos and rerun extraction.")
    parser.add_argument("--report-path", default="data/keypoints/extraction_report.json")
    parser.add_argument("--output-dir", default="data/keypoints")
    parser.add_argument("--extract-script", default="scripts/extract_keypoints.py")
    parser.add_argument("--min-video-bytes", type=int, default=15 * 1024)
    args = parser.parse_args()

    ensure_ffmpeg_available()

    report_path = Path(args.report_path)
    output_dir = Path(args.output_dir)
    extract_script = Path(args.extract_script)

    report = load_report(report_path)
    failed_entries = [entry for entry in report.get("files", []) if entry.get("status") == "failed"]
    if not failed_entries:
        print("No failed videos found in extraction report.")
        return

    fixed_paths: list[Path] = []
    fixed_codec = 0
    deleted_dead_links = 0
    still_broken = 0
    missing = 0

    for entry in failed_entries:
        video_path = Path(entry["video"])
        print(f"Checking: {video_path}")
        if not video_path.exists():
            print(f"  missing: {video_path}")
            missing += 1
            continue

        file_size = video_path.stat().st_size
        if file_size < args.min_video_bytes:
            video_path.unlink(missing_ok=True)
            print(f"  deleted_dead_link: {video_path} ({file_size} bytes)")
            deleted_dead_links += 1
            continue

        print(f"  re-encoding with ffmpeg: {video_path}")
        if fix_video_with_ffmpeg(video_path):
            print(f"  fixed: {video_path}")
            fixed_paths.append(video_path)
            fixed_codec += 1
        else:
            print(f"  still_broken: {video_path}")
            still_broken += 1

    fixed_saved = 0
    if fixed_paths:
        temp_report_path = run_targeted_extraction(
            fixed_paths=fixed_paths,
            extract_script=extract_script,
            output_dir=output_dir,
            config=report.get("config", {}),
        )
        rerun_report = load_report(temp_report_path)
        fixed_saved = sum(1 for entry in rerun_report.get("files", []) if entry.get("status") == "saved")
        merge_reports(report, rerun_report)
        write_report(report_path, report)
        temp_report_path.unlink(missing_ok=True)

        extraction_failures = sum(1 for entry in rerun_report.get("files", []) if entry.get("status") == "failed")
        still_broken += extraction_failures

    print("\nSummary")
    print(f"fixed: {fixed_codec}")
    print(f"re_extracted_saved: {fixed_saved}")
    print(f"deleted_dead_link: {deleted_dead_links}")
    print(f"still_broken: {still_broken}")
    print(f"missing: {missing}")

    low_glosses = []
    for gloss, stats in sorted(report.get("per_gloss", {}).items()):
        saved_count = int(stats.get("saved", 0))
        if saved_count < 8:
            low_glosses.append((gloss, saved_count))

    if low_glosses:
        print("Glosses still below 8 saved sequences:")
        for gloss, count in low_glosses:
            print(f"  {gloss}: {count}")
    else:
        print("All glosses have at least 8 saved sequences.")


if __name__ == "__main__":
    main()
