"""Repository paths and experiment defaults."""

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
JUDGE_MODEL = "openai/gpt-6.2-sol"
SEED = 0

for directory in (RESULTS, CACHE, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)
