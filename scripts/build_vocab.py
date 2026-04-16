from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a gloss vocabulary from WLASL metadata.")
    parser.add_argument("--metadata", default="data/WLASL_v0.3.json")
    parser.add_argument("--output", default="data/vocab.json")
    parser.add_argument("--max-glosses", type=int, default=100)
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    output_path = Path(args.output)

    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    glosses = []
    for entry in payload[: args.max_glosses]:
        gloss = entry.get("gloss", "").strip().lower()
        if gloss:
            glosses.append(gloss)

    vocab = {gloss: index for index, gloss in enumerate(sorted(set(glosses)))}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(vocab, handle, indent=2, sort_keys=True)

    print(f"Saved {len(vocab)} glosses to {output_path}")


if __name__ == "__main__":
    main()
