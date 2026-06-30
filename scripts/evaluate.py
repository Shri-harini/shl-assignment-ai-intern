"""Evaluation harness for public conversation traces."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.behavior_probes import run_behavior_probes

TRACES_DIR = Path(
    os.getenv(
        "TRACES_DIR",
        str(ROOT / "traces"),
    )
)


def parse_trace(filepath: Path) -> dict:
    content = filepath.read_text(encoding="utf-8")

    user_messages = []
    user_pattern = re.compile(r"\*\*User\*\*\s*\n\s*\n\s*>\s*(.+?)(?:\n\n|\Z)", re.DOTALL)
    for match in user_pattern.finditer(content):
        msg = match.group(1).strip()
        msg = re.sub(r"\n>\s*", "\n", msg)
        user_messages.append(msg)

    table_pattern = re.compile(
        r"\|\s*#\s*\|.*?\n\|[-\s|]+\n((?:\|.*\n?)+)",
        re.MULTILINE,
    )
    tables = list(table_pattern.finditer(content))

    expected_names: list[str] = []
    expected_urls: list[str] = []
    if tables:
        last_table = tables[-1].group(0)
        row_pattern = re.compile(
            r"\|\s*\d+\s*\|\s*(.+?)\s*\|.*?\|\s*(?:<)?(https://www\.shl\.com/[^>\|\s]+)>?\s*\|"
        )
        for row_match in row_pattern.finditer(last_table):
            expected_names.append(row_match.group(1).strip())
            expected_urls.append(row_match.group(2).strip())

    return {
        "user_messages": user_messages,
        "expected_names": expected_names,
        "expected_urls": expected_urls,
    }


def compute_recall_at_k(recommended_urls: list[str], expected_urls: list[str], k: int = 10) -> float:
    if not expected_urls:
        return 1.0
    recommended_set = set(recommended_urls[:k])
    expected_set = set(expected_urls)
    return len(recommended_set & expected_set) / len(expected_set)


async def replay_conversation(conversation: dict, client: httpx.AsyncClient, max_turns: int = 8) -> dict:
    messages: list[dict] = []
    final_recommendations: list[dict] = []

    for user_msg in conversation["user_messages"]:
        if len(messages) >= max_turns:
            break

        messages.append({"role": "user", "content": user_msg})
        response = await client.post("/chat", json={"messages": messages}, timeout=30.0)
        response.raise_for_status()
        data = response.json()

        messages.append({"role": "assistant", "content": data.get("reply", "")})
        recs = data.get("recommendations", [])
        if recs:
            final_recommendations = recs
        if data.get("end_of_conversation", False):
            break

    return {
        "recommended_names": [item["name"] for item in final_recommendations],
        "recommended_urls": [item["url"] for item in final_recommendations],
        "turns": len(messages),
    }


async def run_evaluation(api_base: str) -> None:
    print("=" * 60)
    print("SHL Assessment Recommender — Evaluation Harness")
    print("=" * 60)

    async with httpx.AsyncClient(base_url=api_base) as client:
        health = await client.get("/health", timeout=120.0)
        health.raise_for_status()
        print(f"Health check passed: {health.json()}")

        probes = await run_behavior_probes(api_base)
        passed = sum(probes.values())
        print(f"\nBehavior probes: {passed}/{len(probes)} passed")
        for name, ok in probes.items():
            print(f"  {'PASS' if ok else 'FAIL'}: {name}")

        trace_files = sorted(TRACES_DIR.glob("C*.md"))
        recalls: list[float] = []

        for filepath in trace_files:
            conversation = parse_trace(filepath)
            print(f"\n--- {filepath.stem} ---")
            print(f"User messages: {len(conversation['user_messages'])}")
            print(f"Expected: {len(conversation['expected_urls'])}")

            result = await replay_conversation(conversation, client)
            recall = compute_recall_at_k(
                result["recommended_urls"],
                conversation["expected_urls"],
                k=10,
            )
            recalls.append(recall)
            print(f"Turns used: {result['turns']}")
            print(f"Recommended: {len(result['recommended_urls'])}")
            print(f"Recall@10: {recall:.3f}")

        if recalls:
            mean_recall = sum(recalls) / len(recalls)
            print("\n" + "=" * 60)
            print(f"MEAN RECALL@10: {mean_recall:.3f}")
            print(f"Min: {min(recalls):.3f} | Max: {max(recalls):.3f}")
            print(f"Conversations evaluated: {len(recalls)}")
            print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SHL recommender against public traces")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--traces-dir",
        default=os.getenv("TRACES_DIR", str(ROOT / "traces")),
        help="Directory containing C1.md ... C10.md conversation traces",
    )
    args = parser.parse_args()
    global TRACES_DIR
    TRACES_DIR = Path(args.traces_dir)
    asyncio.run(run_evaluation(args.api_base))


if __name__ == "__main__":
    main()
