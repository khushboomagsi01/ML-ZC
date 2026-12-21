"""Small concurrent load test for the gateway (Compose or kind).

Sends a mix of positive and negative reviews, reports latency percentiles and
throughput, and exits non-zero if any request fails. Used to generate the HPA
evidence in docs/k8s_evidence.txt.

Usage:
    python tools/load_test.py --url http://localhost:9697 --requests 400 --concurrency 32
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

TEXTS = [
    "A wonderful, moving film with brilliant performances and a beautiful score.",
    "Awful. Boring, badly acted and a complete waste of time.",
    "The plot was predictable, but the cast made it watchable.",
    "I could not finish it; the dialogue was painful and the pacing was terrible.",
    "One of the best movies I have seen this year. Highly recommended.",
    "A messy script, flat characters and a forgettable ending.",
]


def one(url: str, model: str, text: str) -> tuple[float, int]:
    started = time.perf_counter()
    response = requests.post(
        f"{url}/predict",
        json={"text": text, "model": model},
        timeout=30,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    body = response.json()
    if body.get("class") not in {"negative", "positive"}:
        raise ValueError(f"unexpected response: {json.dumps(body)[:200]}")
    return elapsed, response.status_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:9697")
    parser.add_argument("--model", default="cnn-text")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    started = time.perf_counter()
    latencies: list[float] = []
    statuses: list[int] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(one, args.url, args.model, TEXTS[i % len(TEXTS)])
            for i in range(args.requests)
        ]
        for future in as_completed(futures):
            try:
                elapsed, status = future.result()
                latencies.append(elapsed)
                statuses.append(status)
            except Exception as exc:  # noqa: BLE001 - report every failure
                errors.append(str(exc))

    total = time.perf_counter() - started
    latencies.sort()

    def pct(p: float) -> float:
        index = min(len(latencies) - 1, int(round((len(latencies) - 1) * p)))
        return latencies[index] * 1000 if latencies else float("nan")

    print(
        json.dumps(
            {
                "url": args.url,
                "model": args.model,
                "requests": args.requests,
                "concurrency": args.concurrency,
                "ok": len(latencies),
                "errors": len(errors),
                "statuses": sorted(set(statuses)),
                "seconds": round(total, 2),
                "throughput_rps": round(len(latencies) / total, 1) if total else 0,
                "latency_ms_mean": round(statistics.mean(latencies) * 1000, 1)
                if latencies
                else None,
                "latency_ms_p50": round(pct(0.50), 1),
                "latency_ms_p95": round(pct(0.95), 1),
                "latency_ms_p99": round(pct(0.99), 1),
            },
            indent=2,
        )
    )
    if errors:
        print("first errors:", errors[:3])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
