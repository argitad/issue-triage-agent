"""Build the search index from a docs folder and (optionally) a repo's closed issues.

    python -m app.ingest --docs ./sample_docs
    python -m app.ingest --docs ./docs --repo owner/name --max-issues 300
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import httpx

from .config import get_settings
from .llm import Embedder
from .store import VectorStore

DOC_EXTS = {".md", ".mdx", ".txt", ".rst"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def _split(body: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    buf = ""
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:  # very long paragraph: hard split
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(para[:max_chars])
            para = para[max_chars:]
        if len(buf) + len(para) + 2 > max_chars and buf:
            pieces.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        pieces.append(buf)
    return pieces


def chunk_text(text: str, source: str, kind: str = "doc", title: str = "", max_chars: int = 1200) -> list[dict[str, Any]]:
    """Split by Markdown headings, then by size. Each chunk remembers its section title."""
    sections: list[tuple[str, str]] = []
    current_title, buf = title, []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m and buf:
            sections.append((current_title, "\n".join(buf).strip()))
            buf = []
        if m:
            current_title = m.group(1).strip()
        buf.append(line)
    if buf:
        sections.append((current_title, "\n".join(buf).strip()))

    chunks: list[dict[str, Any]] = []
    for sec_title, body in sections:
        if not body:
            continue
        for piece in _split(body, max_chars):
            chunks.append(
                {"id": f"{source}#{len(chunks)}", "source": source, "kind": kind, "title": sec_title, "text": piece}
            )
    return chunks


def load_docs(docs_dir: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in DOC_EXTS:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        source = path.relative_to(docs_dir).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks.extend(chunk_text(text, source, kind="doc", title=path.stem))
    return chunks


def fetch_closed_issues(repo: str, token: str, limit: int = 200) -> list[dict[str, Any]]:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    chunks: list[dict[str, Any]] = []
    page, seen = 1, 0
    while seen < limit:
        r = httpx.get(
            f"https://api.github.com/repos/{repo}/issues",
            params={"state": "closed", "per_page": 100, "page": page},
            headers=headers,
            timeout=30,
        )
        r.raise_for_status()
        items = r.json()
        if not items:
            break
        for item in items:
            if "pull_request" in item:
                continue
            seen += 1
            text = f"Issue #{item['number']}: {item['title']}\n\n{item.get('body') or ''}"
            chunks.extend(chunk_text(text, f"#{item['number']}", kind="issue", title=item["title"]))
            if seen >= limit:
                break
        page += 1
    return chunks


def build_index(docs_dir: Path | None, repo: str | None, max_issues: int) -> VectorStore:
    s = get_settings()
    chunks: list[dict[str, Any]] = []
    if docs_dir:
        doc_chunks = load_docs(docs_dir)
        print(f"docs: {len(doc_chunks)} chunks from {docs_dir}")
        chunks += doc_chunks
    if repo:
        issue_chunks = fetch_closed_issues(repo, s.github_token, max_issues)
        print(f"issues: {len(issue_chunks)} chunks from {repo}")
        chunks += issue_chunks
    if not chunks:
        raise SystemExit("Nothing to index. Pass --docs and/or --repo.")

    embedder = Embedder(s.embed_base_url, s.embed_api_key, s.embed_model)
    vectors = embedder.embed([f"{c['title']}\n{c['text']}" for c in chunks])
    store = VectorStore(s.embed_model)
    store.add(chunks, vectors)
    store.save(s.index_dir)
    print(f"saved {len(store)} chunks to {s.index_dir}")
    return store


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", type=Path, help="folder with .md/.txt/.rst docs")
    p.add_argument("--repo", help="owner/name: also index closed issues")
    p.add_argument("--max-issues", type=int, default=200)
    a = p.parse_args()
    build_index(a.docs, a.repo, a.max_issues)


if __name__ == "__main__":
    main()
