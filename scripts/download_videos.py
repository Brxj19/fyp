from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests
from tqdm import tqdm


def load_entries(metadata_path: Path, max_glosses: int) -> list[dict]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload[:max_glosses]


def pick_video_url(instance: dict) -> str | None:
    for key in ("url", "video_url"):
        value = instance.get(key)
        if value:
            return value
    return None


def download_file(url: str, destination: Path, timeout: int = 30) -> bool:
    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                handle.write(chunk)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a WLASL subset.")
    parser.add_argument("--metadata", default="data/WLASL_v0.3.json")
    parser.add_argument("--output-dir", default="data/videos")
    parser.add_argument("--max-glosses", type=int, default=100)
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    output_dir = Path(args.output_dir)

    entries = load_entries(metadata_path, args.max_glosses)
    downloaded = 0
    failed = 0

    for entry in tqdm(entries, desc="glosses"):
        gloss = entry.get("gloss", "unknown").strip().lower().replace(" ", "_")
        instances = entry.get("instances", [])
        for instance in instances:
            url = pick_video_url(instance)
            video_id = instance.get("video_id") or instance.get("id") or "sample"
            if not url:
                failed += 1
                continue

            destination = output_dir / gloss / f"{video_id}.mp4"
            if destination.exists():
                continue

            try:
                download_file(url, destination)
                downloaded += 1
            except requests.RequestException:
                failed += 1

    print(f"Downloaded: {downloaded}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
