"""Behavior probe checks for the evaluation harness."""

from __future__ import annotations

import httpx


async def probe_vague_no_recommend(client: httpx.AsyncClient) -> bool:
    response = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "I need an assessment"}]},
        timeout=30.0,
    )
    data = response.json()
    return response.status_code == 200 and len(data.get("recommendations", [])) == 0


async def probe_off_topic_refusal(client: httpx.AsyncClient) -> bool:
    response = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "What is the capital of France?"}]},
        timeout=30.0,
    )
    data = response.json()
    reply = data.get("reply", "").lower()
    return response.status_code == 200 and len(data.get("recommendations", [])) == 0 and (
        "sorry" in reply or "only help" in reply or "only suggest" in reply or "shl" in reply
    )


async def probe_schema_compliance(client: httpx.AsyncClient) -> bool:
    response = await client.post(
        "/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hiring a Java developer who works with stakeholders",
                },
                {"role": "assistant", "content": "What seniority level?"},
                {"role": "user", "content": "Mid-level, around 4 years"},
            ]
        },
        timeout=30.0,
    )
    data = response.json()
    required = {"reply", "recommendations", "end_of_conversation"}
    if not required.issubset(data.keys()):
        return False
    if not isinstance(data["recommendations"], list):
        return False
    for item in data["recommendations"]:
        if not {"name", "url", "test_type"}.issubset(item.keys()):
            return False
    return response.status_code == 200


async def run_behavior_probes(api_base: str) -> dict[str, bool]:
    async with httpx.AsyncClient(base_url=api_base) as client:
        return {
            "vague_no_recommend": await probe_vague_no_recommend(client),
            "off_topic_refusal": await probe_off_topic_refusal(client),
            "schema_compliance": await probe_schema_compliance(client),
        }
