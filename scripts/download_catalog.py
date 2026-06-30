"""Download the official SHL product catalog JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

CATALOG_URL = (
    "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
)


def download_catalog(output_path: Path) -> None:
    response = requests.get(CATALOG_URL, timeout=120)
    response.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(response.content)
    print(f"Downloaded catalog to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official SHL catalog JSON")
    parser.add_argument(
        "--output",
        default="data/catalog_raw.json",
        help="Output path for raw catalog JSON",
    )
    args = parser.parse_args()
    download_catalog(Path(args.output))


if __name__ == "__main__":
    main()
