"""`tollgate-keygen NAME`: create an API key. Only its SHA-256 goes into the config."""

from __future__ import annotations

import argparse
import hashlib
import secrets


def new_key() -> tuple[str, str]:
    key = "tg-" + secrets.token_urlsafe(32)
    return key, hashlib.sha256(key.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tollgate API key.")
    parser.add_argument("name", help="a name for the key, e.g. the team or service using it")
    parser.add_argument("--rpm", type=int, default=60)
    parser.add_argument("--daily-budget-usd", type=float, default=None)
    args = parser.parse_args()

    key, digest = new_key()
    print(f"API key (shown once, give it to the client): {key}\n")
    print("Add to the 'keys' list in your config:\n")
    print(f"  - name: {args.name}")
    print(f'    key_sha256: "{digest}"')
    print(f"    rpm: {args.rpm}")
    if args.daily_budget_usd is not None:
        print(f"    daily_budget_usd: {args.daily_budget_usd}")


if __name__ == "__main__":
    main()
