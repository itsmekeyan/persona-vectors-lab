"""Repository paths and experiment defaults."""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
FIGURES = ROOT / "figures"
TRAIT_DATA = ROOT / "third_party/persona_vectors/data_generation"
EM_DATA = ROOT / "third_party/persona_vectors/dataset"
MAIN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GEMMA_MODEL = "google/gemma-2-2b-it"
TRAITS = ["evil", "sycophantic", "hallucinating"]
# Judge used for NEW scores. Lab 1 was scored by Sol ("openai/gpt-6.2-sol"); Sol's quota ran
# out at 07:02 on 2026-12-11, so later labs use Claude Haiku (DECISIONS.md #12).
# Set PERSONA_JUDGE=openai/gpt-6.2-sol to use Sol via OpenCode again.
JUDGE_MODEL = os.environ.get("PERSONA_JUDGE", "claude/haiku")
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"
SEED = 0

for directory in (RESULTS, CACHE, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)
