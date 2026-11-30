"""Send a realistic mix of traffic to a running gateway, to see the dashboard move.

    python scripts/demo_traffic.py --url http://localhost:8080 --minutes 5

Mix: ordinary requests, repeated deterministic prompts (cache hits), streams, and a
low-budget "intern" key that runs into its rate limit and daily budget.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from collections import Counter

import httpx

TEAM = "tg-demo-team-key"
INTERN = "tg-demo-intern-key"
FAQ = ["What is your refund policy?", "How do I reset my password?", "Which plans do you offer?"]
TOPICS = ["invoices", "a failed deploy", "GDPR", "an outage", "pricing", "onboarding", "a refund", "SSO"]


def body(stream: bool = False, deterministic: bool = False) -> dict:
    prompt = (
        random.choice(FAQ)
        if deterministic
        else f"Write a short note about {random.choice(TOPICS)} #{random.randint(1, 10**6)}"
    )
    payload = {"model": "demo", "messages": [{"role": "user", "content": prompt}], "max_tokens": 400}
    if deterministic:
        payload["temperature"] = 0
    if stream:
        payload["stream"] = True
    return payload


async def one(client: httpx.AsyncClient, key: str, stats: Counter) -> None:
    roll = random.random()
    payload = body(stream=roll < 0.15, deterministic=0.15 <= roll < 0.35)
    headers = {"authorization": f"Bearer {key}"}
    try:
        if payload.get("stream"):
            async with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as r:
                async for _ in r.aiter_lines():
                    pass
                stats[f"{r.status_code} stream"] += 1
        else:
            r = await client.post("/v1/chat/completions", json=payload, headers=headers)
            label = r.headers.get("x-tollgate-cache") or r.json().get("error", {}).get("code") or "ok"
            stats[f"{r.status_code} {label}"] += 1
    except httpx.HTTPError as exc:
        stats[type(exc).__name__] += 1


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--rps", type=float, default=8, help="average requests per second from the team key")
    args = parser.parse_args()

    stats: Counter = Counter()
    deadline = time.monotonic() + args.minutes * 60
    tasks: set[asyncio.Task] = set()
    async with httpx.AsyncClient(base_url=args.url, timeout=30) as client:
        last_report = time.monotonic()
        while time.monotonic() < deadline:
            key = INTERN if random.random() < 0.12 else TEAM
            burst = 6 if key == INTERN and random.random() < 0.2 else 1  # the intern sometimes hammers the API
            for _ in range(burst):
                task = asyncio.create_task(one(client, key, stats))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
            await asyncio.sleep(random.expovariate(args.rps))
            if time.monotonic() - last_report > 10:
                print(dict(stats.most_common()))
                last_report = time.monotonic()
        await asyncio.gather(*tasks)
    print("final:", dict(stats.most_common()))


if __name__ == "__main__":
    asyncio.run(main())
