"""Minimal GitHub REST calls. The token only needs Issues: read & write on one repo."""
from __future__ import annotations

import httpx

API = "https://api.github.com"


def _headers(token: str) -> dict[str, str]:
    if not token:
        raise RuntimeError("GITHUB_TOKEN is not set")
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def post_comment(repo: str, number: int, body: str, token: str) -> str:
    r = httpx.post(f"{API}/repos/{repo}/issues/{number}/comments", json={"body": body},
                   headers=_headers(token), timeout=30)
    r.raise_for_status()
    return r.json().get("html_url", "")


def add_labels(repo: str, number: int, labels: list[str], token: str) -> None:
    if not labels:
        return
    r = httpx.post(f"{API}/repos/{repo}/issues/{number}/labels", json={"labels": labels},
                   headers=_headers(token), timeout=30)
    r.raise_for_status()
