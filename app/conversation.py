"""Conversation utilities."""

from __future__ import annotations

import re


def count_turns(messages: list[dict]) -> int:
    return len(messages)


def get_last_user_message(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def get_user_text(messages: list[dict]) -> str:
    return " ".join(
        msg.get("content", "")
        for msg in messages
        if msg.get("role") == "user"
    ).strip()


def extract_assessment_names(text: str) -> list[str]:
    patterns = [
        r"\bOPQ32r\b",
        r"\bOPQ\b",
        r"\bGSA\b",
        r"\bVerify G\+\b",
        r"\bVerify Interactive G\+\b",
        r"\bMQM5\b",
    ]
    names: list[str] = []
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            names.append(re.search(pattern, text, re.IGNORECASE).group(0))
    return names
