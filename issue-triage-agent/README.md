# Issue Triage Agent

An AI agent that triages new GitHub issues. It searches the project's docs and past issues, drafts a reply **with cited sources**, suggests labels, and sends the draft to a maintainer for approval. **Nothing is posted without a human click.**

Runs on a **local model (Ollama)** or any **OpenAI-compatible cloud model**, and includes a benchmark that compares the two on the same eval set.

<!-- Add your demo GIF here: ![demo](docs/demo.gif) -->

## How it works

```mermaid
flowchart LR
    GH[GitHub: issue opened] -->|webhook| N8N[n8n workflow]
    N8N -->|POST /triage| AG[Agent API · FastAPI]
    AG <-->|tool calls| T1[search_docs]
    AG <-->|tool calls| T2[search_issues]
    T1 & T2 --- VS[(Vector index)]
    AG <--> LLM{{Ollama / cloud LLM}}
    N8N -->|draft + review link| TG[Telegram]
    TG --> H[Maintainer reviews]
    H -->|Approve| AG2[Agent API] -->|comment + labels| GH
```

1. **Ingest:** docs (`.md/.txt/.rst`) and closed issues are chunked by heading, embedded, and stored in a vector index.
2. **Agent loop:** the model decides what to search (`search_docs`, `search_issues`), reads results, and calls `submit_triage` with labels, confidence, reply and sources. If a model can't do tool calling, it falls back to single-shot RAG.
3. **Guardrails** (applied in code, not just in the prompt):
   - labels are restricted to an allow-list
   - a source can only be cited if the agent actually retrieved it, so it can't make up citations
   - answers with no citations are capped at low confidence
   - `@mentions` are neutralised so the bot never pings people
   - issue text is treated as untrusted data (prompt-injection aware)
4. **Human in the loop:** n8n sends the draft to Telegram with a signed review link. Opening the link changes nothing; only the **Approve** button posts to GitHub. This means chat-app link previews can't trigger a post.

## Quickstart (local, ~10 minutes)

```bash
# 1. Models (https://ollama.com)
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# 2. App
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in the values

# 3. Index the sample docs (or your own: --docs ./docs --repo owner/name)
python -m app.ingest --docs ./sample_docs

# 4. Run
uvicorn app.main:app --reload
```

Try it without GitHub:

```bash
curl -s localhost:8000/ask -H "Content-Type: application/json" -H "X-Triage-Key: $TRIAGE_API_KEY" \
  -d '{"question":"Why do my jobs run twice?"}'

curl -s localhost:8000/triage -H "Content-Type: application/json" -H "X-Triage-Key: $TRIAGE_API_KEY" \
  -d '{"action":"opened","issue":{"number":1,"title":"Worker hangs on macOS","body":"no error"},"repository":{"full_name":"me/demo"},"sender":{"type":"User"}}'
```

Open the `review_url` from the response to see the review page.

## Connect GitHub + n8n

1. `docker compose up -d` starts the API (`:8000`) and n8n (`:5678`). In `.env`, set `LOCAL_BASE_URL` and `EMBED_BASE_URL` to `http://host.docker.internal:11434/v1`.
2. In n8n, **Import from file** → `n8n/issue-triage.workflow.json`. Replace `REPLACE_WITH_TRIAGE_API_KEY`, the Telegram bot token and chat ID (create a bot with @BotFather).
3. Expose n8n publicly so GitHub can reach it, e.g. `cloudflared tunnel --url http://localhost:5678`, and set `N8N_PUBLIC_URL` to that URL.
4. In the repo → Settings → Webhooks: payload URL `https://<tunnel>/webhook/github-issues`, content type `application/json`, event **Issues** only.
5. Activate the workflow and open a test issue.

To approve from your phone, expose port 8000 too and set `PUBLIC_BASE_URL` to that URL.

## Local vs cloud benchmark

Same retrieval index and embeddings; only the chat model changes.

```bash
python scripts/bench.py --profiles local,cloud --eval eval/questions.example.jsonl
```

<!-- Paste the generated bench_results.md table here. Only publish numbers you actually measured. -->

| profile | model | source hit | label match | median latency | tokens/issue | cost/issue |
|---|---|---|---|---|---|---|
| local | _run the benchmark_ | | | | | |
| cloud | | | | | | |

**Source hit** = the expected doc was among the cited sources. To get meaningful numbers, build an eval set from 20–30 real issues of your repo.

## Security design

| Risk | Mitigation |
|---|---|
| Bot posts something wrong | Human approval for every comment; no auto-posting path exists |
| Prompt injection in issue text | Issue wrapped as untrusted data; agent has **read-only** tools; labels allow-listed; mentions neutralised |
| Fabricated citations | Sources not returned by a tool are dropped |
| Leaked or over-scoped token | Fine-grained GitHub token, one repo, `Issues: read & write` only; secrets only in `.env` (git-ignored) |
| Forged requests | `X-Triage-Key` shared secret on the API; HMAC-signed review links |
| Link preview auto-approving | GET shows the draft; only POST posts |

## Project structure

```
app/
  agent.py      tool-calling loop, fallback RAG, guardrails
  ingest.py     chunking + indexing of docs and closed issues
  store.py      file-backed vector store (numpy cosine similarity)
  llm.py        OpenAI-compatible chat + embeddings clients
  main.py       FastAPI: /triage, /review, /ask, /health
  github.py     comment + labels via GitHub REST
n8n/            importable workflow
scripts/bench.py  local vs cloud benchmark
eval/           eval set (JSONL)
sample_docs/    demo docs for a fictional library
tests/          offline tests (fake LLM + embedder)
```

## Tests

```bash
pytest -q
```

Tests run fully offline with a scripted LLM and a hashing embedder.

## Roadmap

- Swap the numpy store for Qdrant or pgvector
- Re-index docs automatically on push
- Slack approval as an alternative to Telegram
- Track approve/reject rate as an online quality metric

## License

MIT
