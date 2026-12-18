import hashlib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: no network needed."""

    dim = 256

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9_]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class ScriptedLLM:
    """Returns pre-baked assistant messages in order."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, messages, tools=None, temperature=0.1, json_mode=False):
        self.calls.append({"messages": messages, "tools": tools, "json_mode": json_mode})
        return self.messages.pop(0)
