from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def analyze_sample(path: Path) -> dict[str, float | bool | str]:
    array = np.load(path)
    finite = bool(np.isfinite(array).all())
    abs_sum = float(np.abs(array).sum())
    zero_like = abs_sum == 0.0
    motion = float(np.linalg.norm(np.diff(array, axis=0), axis=1).mean()) if len(array) > 1 else 0.0
    variance = float(array.var())
    return {
        "path": str(path),
        "shape": list(array.shape),
        "finite": finite,
        "abs_sum": abs_sum,
        "motion": motion,
        "variance": variance,
        "zero_like": zero_like,
    }


def classify_sample(
    sample: dict[str, float | bool | str],
    *,
    low_motion_threshold: float,
    low_variance_threshold: float,
) -> list[str]:
    reasons: list[str] = []
    if not bool(sample["finite"]):
        reasons.append("non_finite")
    if bool(sample["zero_like"]):
        reasons.append("zero_like")
    if float(sample["motion"]) < low_motion_threshold:
        reasons.append("low_motion")
    if float(sample["variance"]) < low_variance_threshold:
        reasons.append("low_variance")
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and optionally clean extracted keypoint files.")
    parser.add_argument("--keypoint-dir", default="data/keypoints")
    parser.add_argument("--low-motion-threshold", type=float, default=0.02)
    parser.add_argument("--low-variance-threshold", type=float, default=1e-4)
    parser.add_argument("--report-path", default="data/keypoints/inspection_report.json")
    parser.add_argument("--remove-zero", action="store_true")
    parser.add_argument("--remove-low-motion", action="store_true")
    parser.add_argument("--remove-low-variance", action="store_true")
    parser.add_argument("--remove-non-finite", action="store_true")
    args = parser.parse_args()

    keypoint_dir = Path(args.keypoint_dir)
    report_path = Path(args.report_path)
    samples = sorted(keypoint_dir.glob("*/*.npy"))

    summary = {
        "total": 0,
        "kept": 0,
        "removed": 0,
        "reason_counts": Counter(),
        "per_gloss": defaultdict(lambda: {"kept": 0, "removed": 0}),
        "files": [],
    }

    for path in samples:
        summary["total"] += 1
        gloss = path.parent.name
        sample = analyze_sample(path)
        reasons = classify_sample(
            sample,
            low_motion_threshold=args.low_motion_threshold,
            low_variance_threshold=args.low_variance_threshold,
        )

        removable = (
            ("zero_like" in reasons and args.remove_zero)
            or ("low_motion" in reasons and args.remove_low_motion)
            or ("low_variance" in reasons and args.remove_low_variance)
            or ("non_finite" in reasons and args.remove_non_finite)
        )

        if removable:
            path.unlink(missing_ok=True)
            summary["removed"] += 1
            summary["per_gloss"][gloss]["removed"] += 1
            for reason in reasons:
                summary["reason_counts"][reason] += 1
            status = "removed"
        else:
            summary["kept"] += 1
            summary["per_gloss"][gloss]["kept"] += 1
            for reason in reasons:
                summary["reason_counts"][reason] += 1
            status = "kept"

        summary["files"].append(
            {
                **sample,
                "reasons": reasons,
                "status": status,
            }
        )

    report_payload = {
        "total": summary["total"],
        "kept": summary["kept"],
        "removed": summary["removed"],
        "reason_counts": dict(summary["reason_counts"]),
        "per_gloss": dict(summary["per_gloss"]),
        "thresholds": {
            "low_motion_threshold": args.low_motion_threshold,
            "low_variance_threshold": args.low_variance_threshold,
        },
        "files": summary["files"],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    print(f"Inspection complete: total={summary['total']} kept={summary['kept']} removed={summary['removed']}")
    print(f"Saved report to {report_path}")

    per_gloss_items = sorted(report_payload["per_gloss"].items())
    for gloss, stats in per_gloss_items:
        print(f"{gloss}: kept={stats['kept']} removed={stats['removed']}")


if __name__ == "__main__":
    main()
