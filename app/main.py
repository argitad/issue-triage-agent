"""HTTP API.

POST /triage                 n8n forwards the GitHub "issues" webhook here; returns a draft
GET  /review/{id}?sig=...    human review page (safe to open: it changes nothing)
POST /review/{id}/approve    posts the comment + labels to GitHub
POST /review/{id}/reject     discards the draft
POST /ask                    chat with the docs (answer + sources)
GET  /health
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import secrets
import threading
import time
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import github
from .agent import TriageAgent, build_comment, _format_hits
from .config import Settings, get_profile, get_settings
from .llm import ChatModel, Embedder, LLMError
from .store import VectorStore

app = FastAPI(title="Issue Triage Agent")
_lock = threading.Lock()


class Deps:
    """Lazily built dependencies (overridable in tests)."""

    def __init__(self) -> None:
        self.llm: Any = None
        self.embedder: Any = None
        self.store: VectorStore | None = None

    @property
    def settings(self) -> Settings:
        return get_settings()

    def get_llm(self):
        if self.llm is None:
            p = get_profile()
            self.llm = ChatModel(p.base_url, p.api_key, p.chat_model)
        return self.llm

    def get_embedder(self):
        if self.embedder is None:
            s = self.settings
            self.embedder = Embedder(s.embed_base_url, s.embed_api_key, s.embed_model)
        return self.embedder

    def get_store(self) -> VectorStore:
        if self.store is None:
            idx = self.settings.index_dir
            if not (idx / "chunks.json").exists():
                raise HTTPException(503, "No index yet. Run: python -m app.ingest --docs ./sample_docs")
            self.store = VectorStore.load(idx)
            if self.store.embed_model and self.store.embed_model != self.settings.embed_model:
                raise HTTPException(500, "Index was built with a different EMBED_MODEL. Re-run ingest.")
        return self.store

    def agent(self) -> TriageAgent:
        s = self.settings
        return TriageAgent(self.get_llm(), self.get_embedder(), self.get_store(), s.allowed_labels,
                           project=s.project_name, top_k=s.top_k, max_steps=s.max_agent_steps)


deps = Deps()


# ---- helpers ---------------------------------------------------------------
def _check_key(key: str | None) -> None:
    expected = deps.settings.triage_api_key
    if expected and not hmac.compare_digest(key or "", expected):
        raise HTTPException(401, "Invalid X-Triage-Key")


def _sign(pid: str) -> str:
    return hmac.new(deps.settings.approval_secret.encode(), pid.encode(), hashlib.sha256).hexdigest()[:32]


def _load_pending() -> dict[str, Any]:
    f = deps.settings.pending_file
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _save_pending(data: dict[str, Any]) -> None:
    f = deps.settings.pending_file
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _get_record(pid: str, sig: str) -> dict[str, Any]:
    if not hmac.compare_digest(sig or "", _sign(pid)):
        raise HTTPException(403, "Bad signature")
    record = _load_pending().get(pid)
    if not record:
        raise HTTPException(404, "Draft not found")
    return record


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font-family:system-ui,sans-serif;max-width:720px;margin:24px auto;padding:0 16px;line-height:1.5;color:#1a1a1a}}
pre{{white-space:pre-wrap;background:#f5f5f4;padding:12px;border-radius:8px}}
.tag{{display:inline-block;background:#fde7d6;color:#9a3d0a;border-radius:6px;padding:2px 8px;margin-right:4px;font-size:13px}}
button{{font-size:16px;padding:10px 18px;border-radius:8px;border:0;cursor:pointer;margin-right:8px}}
.ok{{background:#e8590c;color:#fff}} .no{{background:#e7e5e4}}</style></head><body>{body}</body></html>"""
    )


# ---- endpoints -------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    s = deps.settings
    indexed = (s.index_dir / "chunks.json").exists()
    try:
        profile = get_profile().name
    except ValueError as e:
        profile = f"misconfigured: {e}"
    return {"ok": True, "indexed": indexed, "profile": profile, "embed_model": s.embed_model}


@app.post("/triage")
def triage(payload: dict[str, Any] = Body(...), x_triage_key: str | None = Header(default=None)) -> dict[str, Any]:
    _check_key(x_triage_key)
    issue = payload.get("issue")
    if payload.get("action") != "opened" or not isinstance(issue, dict):
        return {"skip": True, "reason": "not an 'issues.opened' event"}
    if "pull_request" in issue:
        return {"skip": True, "reason": "pull request"}
    if (payload.get("sender") or {}).get("type") == "Bot":
        return {"skip": True, "reason": "opened by a bot"}

    repo = (payload.get("repository") or {}).get("full_name", "")
    number = int(issue["number"])
    started = time.perf_counter()
    try:
        result = deps.agent().run({"number": number, "title": issue.get("title", ""), "body": issue.get("body")})
    except LLMError as e:
        raise HTTPException(502, f"Model error: {e}") from e
    elapsed = round(time.perf_counter() - started, 2)

    pid = secrets.token_urlsafe(9)
    record = {
        "id": pid, "repo": repo, "number": number, "title": issue.get("title", ""),
        "url": issue.get("html_url", ""), "status": "pending", "created": int(time.time()),
        "latency_s": elapsed, **result,
    }
    with _lock:
        data = _load_pending()
        data[pid] = record
        _save_pending(data)

    review_url = f"{deps.settings.public_base_url}/review/{pid}?sig={_sign(pid)}"
    labels = ", ".join(result["labels"]) or "none"
    telegram_text = (
        f"New issue #{number} in {repo}: {record['title']}\n"
        f"Confidence {result['confidence']:.0%} | Labels: {labels} | {elapsed}s\n\n"
        f"{result['reply'][:2500]}\n\nReview and approve: {review_url}"
    )
    return {"skip": False, "id": pid, "repo": repo, "number": number, "review_url": review_url,
            "telegram_text": telegram_text[:3900], **result}


@app.get("/review/{pid}", response_class=HTMLResponse)
def review(pid: str, sig: str = "") -> HTMLResponse:
    r = _get_record(pid, sig)
    labels = "".join(f'<span class="tag">{html.escape(l)}</span>' for l in r["labels"]) or "none"
    status = html.escape(r["status"])
    actions = (
        f'<form method="post" action="/review/{pid}/approve?sig={sig}" style="display:inline">'
        f'<button class="ok">Approve and post</button></form>'
        f'<form method="post" action="/review/{pid}/reject?sig={sig}" style="display:inline">'
        f'<button class="no">Reject</button></form>'
        if r["status"] == "pending" else f"<p><b>Status:</b> {status}</p>"
    )
    body = (
        f"<h2>#{r['number']} {html.escape(r['title'])}</h2>"
        f"<p><a href=\"{html.escape(r['url'])}\">Open on GitHub</a> · {html.escape(r['repo'])}</p>"
        f"<p><b>Labels:</b> {labels} &nbsp; <b>Confidence:</b> {r['confidence']:.0%} &nbsp; <b>Mode:</b> {html.escape(r['mode'])}</p>"
        f"<h3>Comment that will be posted</h3><pre>{html.escape(build_comment(r))}</pre>{actions}"
    )
    return _page(f"Review #{r['number']}", body)


@app.post("/review/{pid}/approve", response_class=HTMLResponse)
def approve(pid: str, sig: str = "") -> HTMLResponse:
    with _lock:
        r = _get_record(pid, sig)
        if r["status"] != "pending":
            return _page("Already handled", f"<p>This draft is already <b>{html.escape(r['status'])}</b>.</p>")
        token = deps.settings.github_token
        try:
            comment_url = github.post_comment(r["repo"], r["number"], build_comment(r), token)
            github.add_labels(r["repo"], r["number"], r["labels"], token)
        except Exception as e:  # surface GitHub/token problems to the reviewer
            return _page("GitHub error", f"<p>Could not post: {html.escape(str(e))}</p>")
        data = _load_pending()
        data[pid].update(status="approved", comment_url=comment_url)
        _save_pending(data)
    return _page("Posted", f'<p>Posted. <a href="{html.escape(comment_url)}">See the comment</a>.</p>')


@app.post("/review/{pid}/reject", response_class=HTMLResponse)
def reject(pid: str, sig: str = "") -> HTMLResponse:
    with _lock:
        r = _get_record(pid, sig)
        if r["status"] == "pending":
            data = _load_pending()
            data[pid]["status"] = "rejected"
            _save_pending(data)
    return _page("Rejected", "<p>Draft discarded. Nothing was posted.</p>")


class AskIn(BaseModel):
    question: str


@app.post("/ask")
def ask(body: AskIn, x_triage_key: str | None = Header(default=None)) -> dict[str, Any]:
    """Plain 'chat with the docs': retrieve, then answer with citations."""
    _check_key(x_triage_key)
    agent = deps.agent()
    hits = agent.retrieve(body.question, "doc")
    messages = [
        {"role": "system", "content": "Answer using only the context. Cite sources as [source]. "
                                      "If the context doesn't contain the answer, say you don't know."},
        {"role": "user", "content": f"Context:\n{_format_hits(hits)}\n\nQuestion: {body.question}"},
    ]
    try:
        answer = deps.get_llm().chat(messages).get("content") or ""
    except LLMError as e:
        raise HTTPException(502, f"Model error: {e}") from e
    return {"answer": answer, "sources": [h["source"] for h in hits]}
