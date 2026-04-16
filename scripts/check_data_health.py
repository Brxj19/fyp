from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def status_label(saved_count: int) -> str:
    if saved_count >= 8:
        return "OK"
    if saved_count >= 5:
        return "WARN"
    return "LOW"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a health summary for extracted keypoint data.")
    parser.add_argument("--report-path", default="data/keypoints/extraction_report.json")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    per_gloss_stats: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"saved": 0, "frames_total": 0.0, "motion_total": 0.0}
    )

    for entry in report.get("files", []):
        gloss = Path(entry["video"]).parent.name
        if entry.get("status") != "saved":
            continue
        per_gloss_stats[gloss]["saved"] += 1
        per_gloss_stats[gloss]["frames_total"] += float(entry.get("total_frames", 0))
        per_gloss_stats[gloss]["motion_total"] += float(entry.get("motion_score", 0.0))

    for gloss, stats in report.get("per_gloss", {}).items():
        per_gloss_stats[gloss]["saved"] = int(stats.get("saved", 0))

    header = f"{'Gloss':<12} {'Saved':>5} {'AvgFrames':>10} {'AvgMotion':>10} {'Status':>8}"
    print(header)
    print("-" * len(header))

    not_ready: list[str] = []
    for gloss in sorted(per_gloss_stats):
        stats = per_gloss_stats[gloss]
        saved = int(stats["saved"])
        avg_frames = (stats["frames_total"] / saved) if saved else 0.0
        avg_motion = (stats["motion_total"] / saved) if saved else 0.0
        label = status_label(saved)
        if saved < 8:
            not_ready.append(gloss)
        print(f"{gloss:<12} {saved:>5} {avg_frames:>10.1f} {avg_motion:>10.4f} {label:>8}")

    print()
    if not not_ready:
        print("READY FOR TRAINING")
    else:
        print("NOT READY")
        print("Glosses needing more data:")
        for gloss in not_ready:
            print(f"  {gloss}")


if __name__ == "__main__":
    main()
