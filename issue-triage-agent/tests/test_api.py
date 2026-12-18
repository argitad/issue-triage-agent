import json

import pytest
from conftest import FakeEmbedder, ScriptedLLM
from fastapi.testclient import TestClient

from app import main
from app.ingest import load_docs
from app.store import VectorStore
from test_agent import DOCS, call


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRIAGE_API_KEY", "k")
    monkeypatch.setenv("APPROVAL_SECRET", "s")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    emb = FakeEmbedder()
    chunks = load_docs(DOCS)
    store = VectorStore("fake")
    store.add(chunks, emb.embed([c["text"] for c in chunks]))
    main.deps.store, main.deps.embedder = store, emb
    main.deps.llm = ScriptedLLM([
        {"content": "", "tool_calls": [call("search_docs", {"query": "macos hang"})]},
        {"content": "", "tool_calls": [call("submit_triage", {
            "labels": ["bug"], "confidence": 0.8, "reply": "Set TINYQUEUE_START_METHOD=spawn.",
            "sources": ["troubleshooting.md"]}, "c2")]},
    ])
    posted = []
    monkeypatch.setattr(main.github, "post_comment", lambda repo, n, body, tok: posted.append((repo, n, body)) or "https://gh/c/1")
    monkeypatch.setattr(main.github, "add_labels", lambda repo, n, labels, tok: posted.append(("labels", labels)))
    yield TestClient(main.app), posted
    main.deps.__init__()


EVENT = {
    "action": "opened",
    "issue": {"number": 7, "title": "Worker hangs on Mac", "body": "no error", "html_url": "https://gh/i/7"},
    "repository": {"full_name": "me/tinyqueue"},
    "sender": {"type": "User"},
}


def test_requires_key(client):
    c, _ = client
    assert c.post("/triage", json=EVENT).status_code == 401


def test_skips_other_events(client):
    c, _ = client
    r = c.post("/triage", json={**EVENT, "action": "edited"}, headers={"X-Triage-Key": "k"})
    assert r.json()["skip"] is True


def test_full_review_flow(client):
    c, posted = client
    r = c.post("/triage", json=EVENT, headers={"X-Triage-Key": "k"}).json()
    assert r["skip"] is False and r["labels"] == ["bug"]
    path = r["review_url"].replace("http://localhost:8000", "")

    # Opening the link (e.g. a chat app's link preview) must not post anything.
    page = c.get(path)
    assert page.status_code == 200 and "Approve and post" in page.text
    assert posted == []

    # Tampered signature is rejected.
    assert c.get(path.split("?")[0] + "?sig=bad").status_code == 403

    pid, sig = path.split("/review/")[1].split("?sig=")
    done = c.post(f"/review/{pid}/approve?sig={sig}")
    assert "Posted" in done.text
    assert posted[0][0] == "me/tinyqueue" and posted[0][1] == 7
    assert "`troubleshooting.md`" in posted[0][2]
    assert posted[1] == ("labels", ["bug"])

    # Approving twice does nothing.
    c.post(f"/review/{pid}/approve?sig={sig}")
    assert len(posted) == 2


def test_n8n_workflow_is_valid_json():
    wf = json.loads((DOCS.parent / "n8n" / "issue-triage.workflow.json").read_text())
    names = {n["name"] for n in wf["nodes"]}
    for src, conn in wf["connections"].items():
        assert src in names
        for branch in conn["main"]:
            for edge in branch:
                assert edge["node"] in names
