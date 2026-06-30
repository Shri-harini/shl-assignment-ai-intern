"""Normalize and validate the SHL catalog JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def normalize_catalog(input_path: Path, output_path: Path) -> int:
    with open(input_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    raw_data = json.loads(raw_text, strict=False)

    cleaned = []
    seen_ids: set[str] = set()
    for item in raw_data:
        entity_id = item.get("entity_id", "")
        if not entity_id or entity_id in seen_ids:
            continue
        if item.get("status") != "ok":
            continue
        if not item.get("name") or not item.get("link"):
            continue
        seen_ids.add(entity_id)
        cleaned.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(cleaned, handle, ensure_ascii=False, indent=2)

    return len(cleaned)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize SHL catalog JSON")
    parser.add_argument(
        "--input",
        default="data/catalog_raw.json",
        help="Path to raw scraped catalog JSON",
    )
    parser.add_argument(
        "--output",
        default="data/catalog.json",
        help="Path to normalized catalog JSON",
    )
    args = parser.parse_args()

    count = normalize_catalog(Path(args.input), Path(args.output))
    print(f"Wrote {count} assessments to {args.output}")


if __name__ == "__main__":
    main()
