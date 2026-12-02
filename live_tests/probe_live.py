"""One-off probe: confirm live SIE extraction and the SIE OpenAI-compatible chat endpoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config.settings import Settings  # noqa: E402

backup = ROOT / ".env.real-backup"
key = ""
for line in backup.read_text(encoding="utf-8").splitlines():
    if line.strip().startswith("SIE_API_KEY"):
        key = line.split("=", 1)[1].strip()
if not key:
    raise SystemExit("no SIE key in .env.real-backup")

settings = Settings(
    sie_api_key=key,
    frontier_provider="openai",
    frontier_base_url="https://api.superlinked.com/v1",
    frontier_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
    frontier_api_key=key,
)

from langchain_openai import ChatOpenAI  # noqa: E402

llm = ChatOpenAI(
    model=settings.frontier_model,
    api_key=key,
    base_url=settings.frontier_base_url,
    temperature=0.0,
    timeout=120,
    max_tokens=64,
)
reply = llm.invoke("Reply with exactly OK")
print("chat:", repr(reply.content)[:200])

from app.models.sie_live import LiveSIE  # noqa: E402

sie = LiveSIE(settings)
result = sie.extract(
    settings.sie_model_classifier,
    [{"text": "The CUDA deformable attention kernel is slow and returns wrong values."}],
    labels=["performance", "correctness", "memory", "data", "other"],
)
print("extract:", str(result)[:800])
