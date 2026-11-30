"""Measure the gateway's own overhead: a zero-latency mock provider, so every millisecond is ours.

    python scripts/bench.py                     # starts redis-server and the gateway itself
    python scripts/bench.py --requests 20000 --concurrency 64

Each request goes through auth, the Redis rate limiter, budget reservation and settlement,
routing and metrics, exactly as in production.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time

import httpx

KEY = "tg-bench-key"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, timeout: float = 15) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError(f"nothing listening on port {port}")


async def run(url: str, total: int, concurrency: int) -> tuple[list[float], float, int]:
    latencies: list[float] = []
    errors = 0
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, limits=limits, headers={"authorization": f"Bearer {KEY}"}) as client:

        async def worker() -> None:
            nonlocal errors
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                payload = {"model": "bench", "messages": [{"role": "user", "content": f"hello {i}"}], "max_tokens": 64}
                started = time.perf_counter()
                r = await client.post("/v1/chat/completions", json=payload)
                latencies.append(time.perf_counter() - started)
                if r.status_code != 200:
                    errors += 1

        # warm up connections and the JIT-less paths
        for _ in range(200):
            await client.post(
                "/v1/chat/completions", json={"model": "bench", "messages": [{"role": "user", "content": "w"}]}
            )
        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - started
    return latencies, elapsed, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=10_000)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    if not shutil.which("redis-server"):
        sys.exit("redis-server is required on PATH")
    redis_port, gw_port = free_port(), free_port()
    workdir = tempfile.mkdtemp()
    config = os.path.join(workdir, "config.yaml")
    with open(config, "w") as f:
        f.write(
            textwrap.dedent(f"""
            redis_url: redis://127.0.0.1:{redis_port}/0
            providers: {{ sim: {{ type: mock }} }}
            routes: {{ bench: {{ targets: [{{ provider: sim, model: sim }}] }} }}
            prices: {{ sim: {{ input: 1.0, output: 2.0 }} }}
            keys:
              - name: bench
                key_sha256: {hashlib.sha256(KEY.encode()).hexdigest()}
                rpm: 100000000
                daily_budget_usd: 1000000
            cache: {{ enabled: false }}
        """)
        )
    redis = subprocess.Popen(["redis-server", "--port", str(redis_port), "--save", ""], stdout=subprocess.DEVNULL)
    env = {**os.environ, "TOLLGATE_CONFIG": config, "PORT": str(gw_port), "LOG_LEVEL": "WARNING"}
    gateway = subprocess.Popen([sys.executable, "-m", "tollgate"], env=env)
    try:
        wait_for(redis_port)
        wait_for(gw_port)
        latencies, elapsed, errors = asyncio.run(run(f"http://127.0.0.1:{gw_port}", args.requests, args.concurrency))
    finally:
        gateway.terminate()
        redis.terminate()

    ms = sorted(x * 1000 for x in latencies)
    pct = lambda p: ms[min(len(ms) - 1, int(len(ms) * p))]  # noqa: E731
    print(f"requests     {len(ms)}  (errors: {errors})")
    print(f"concurrency  {args.concurrency}")
    print(f"throughput   {len(ms) / elapsed:,.0f} req/s  (one gateway process)")
    print(
        f"latency ms   p50 {pct(0.50):.2f}   p95 {pct(0.95):.2f}   p99 {pct(0.99):.2f}   mean {statistics.mean(ms):.2f}"
    )


if __name__ == "__main__":
    main()
