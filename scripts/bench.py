"""Benchmark local vs cloud models on the same eval set and retrieval index.

    python scripts/bench.py --profiles local,cloud --eval eval/questions.example.jsonl

Writes bench_results.md (a table you can paste in the README) and bench_results.json.
Metrics:
  source hit   - the expected doc/issue is among the cited sources
  label match  - the expected label was chosen
  fallback     - the model didn't drive the tool loop, single-shot RAG was used
Cost is estimated only if <PROFILE>_PRICE_IN_PER_M and <PROFILE>_PRICE_OUT_PER_M are set (USD per 1M tokens).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import TriageAgent  # noqa: E402
from app.config import get_profile, get_settings  # noqa: E402
from app.llm import ChatModel, Embedder, LLMError  # noqa: E402
from app.store import VectorStore  # noqa: E402


def pct(x: float) -> str:
    return f"{x:.0%}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", default="local,cloud")
    p.add_argument("--eval", type=Path, default=Path("eval/questions.example.jsonl"))
    p.add_argument("--out", type=Path, default=Path("bench_results.md"))
    a = p.parse_args()

    s = get_settings()
    store = VectorStore.load(s.index_dir)
    embedder = Embedder(s.embed_base_url, s.embed_api_key, s.embed_model)
    cases = [json.loads(line) for line in a.eval.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows, raw = [], {}
    for name in [n.strip() for n in a.profiles.split(",") if n.strip()]:
        prof = get_profile(name)
        llm = ChatModel(prof.base_url, prof.api_key, prof.chat_model)
        agent = TriageAgent(llm, embedder, store, s.allowed_labels, s.project_name, s.top_k, s.max_agent_steps)
        results = []
        for i, case in enumerate(cases, 1):
            t0 = time.perf_counter()
            try:
                res = agent.run({"number": i, "title": case["title"], "body": case.get("body", "")})
                err = None
            except LLMError as e:
                res, err = {"sources": [], "labels": [], "mode": "error"}, str(e)
            dt = time.perf_counter() - t0
            results.append({
                "case": case["title"], "latency_s": round(dt, 2), "error": err,
                "source_hit": case.get("expected_source") in res["sources"],
                "label_ok": case.get("expected_label") in res["labels"] if case.get("expected_label") else None,
                "mode": res["mode"], "labels": res["labels"], "sources": res["sources"],
            })
            print(f"[{name}] {i}/{len(cases)} {dt:5.1f}s  hit={results[-1]['source_hit']}  {case['title'][:50]}")

        n = len(results)
        lat = [r["latency_s"] for r in results]
        labelled = [r for r in results if r["label_ok"] is not None]
        tok_in, tok_out = llm.usage["prompt_tokens"], llm.usage["completion_tokens"]
        price_in = os.getenv(f"{name.upper()}_PRICE_IN_PER_M")
        price_out = os.getenv(f"{name.upper()}_PRICE_OUT_PER_M")
        cost = "n/a"
        if price_in and price_out:
            cost = f"${(tok_in * float(price_in) + tok_out * float(price_out)) / 1e6 / n:.4f}"
        rows.append([
            name, prof.chat_model,
            pct(sum(r["source_hit"] for r in results) / n),
            pct(sum(r["label_ok"] for r in labelled) / len(labelled)) if labelled else "n/a",
            f"{statistics.median(lat):.1f}s", f"{max(lat):.1f}s",
            pct(sum(r["mode"] == "fallback" for r in results) / n),
            str(sum(1 for r in results if r["error"])),
            f"{(tok_in + tok_out) // n}", cost,
        ])
        raw[name] = {"model": prof.chat_model, "results": results, "usage": llm.usage}

    header = ["profile", "model", "source hit", "label match", "median latency", "max latency",
              "fallback", "errors", "tokens/issue", "cost/issue"]
    table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    table += ["| " + " | ".join(r) + " |" for r in rows]
    md = f"Eval set: `{a.eval}` ({len(cases)} issues), embeddings: `{s.embed_model}`\n\n" + "\n".join(table) + "\n"
    a.out.write_text(md, encoding="utf-8")
    a.out.with_suffix(".json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
