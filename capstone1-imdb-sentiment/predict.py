"""CLI client for the gateway.

Usage:
    python predict.py --text "The movie was wonderful"
    python predict.py --file review.txt --model bigru-text
    python predict.py --text "Awful" --url https://my-service
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="review text")
    group.add_argument("--file", type=Path, help="file containing review text")
    parser.add_argument("--model", default="cnn-text")
    parser.add_argument("--url", default="http://localhost:9696")
    args = parser.parse_args()

    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    response = requests.post(
        f"{args.url}/predict",
        json={"text": text, "model": args.model},
        timeout=30,
    )
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
