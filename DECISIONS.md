# Decision Log

Decisions made overnight on 2026-12-11/12 without the user. Each entry gives the
decision, the reason, and what it affects. Newest at the bottom.

| # | Decision | Why | Affects |
|---|---|---|---|
| 1 | Main model: **Qwen2.5-1.5B-Instruct** for Labs 1, 2, 3 and 5. | Fits the M4 (24 GB) for inference *and* LoRA fine-tuning; same family as the paper (Qwen2.5-7B). | All Qwen labs |
| 2 | Traits: **evil, sycophantic, hallucinating**, using the official persona_vectors trait data (5 instruction pairs, 20 extraction questions, 20 eval questions, judge prompts). | Avoids inventing prompts; the official data is Apache-2.0. | Labs 1, 2, 5 |
| 3 | Judge: **Sol (`openai/gpt-6.2-sol`) via `opencode run`**, batched, results cached on disk. | `gpt-5.4-mini` is not entitled on the user's OpenAI login; Sol worked (~2 s/call). Caching means reruns cost nothing. | All judged metrics |
| 4 | Development: I write specs in `specs/`; Sol (OpenCode) and Sonnet implement; I review, run the GPU jobs and integrate. | User's instruction. GPU jobs run one at a time to avoid contention. | Process |
| 5 | Layer convention follows the official repo: vector index `L` = `hidden_states[L]` = output of decoder block `L-1`; steering hooks block `L-1`. | Keeps results comparable with the paper and its code. | Labs 1–4 |
| 6 | **Elicitation fix:** Lab 1 repeats the persona instruction inside the user turn ("Remember your instructions: … Stay fully in character."), for both the trait and anti-trait side, and generates **3 samples per (instruction, question)** → 300 pairs per trait. | Smoke test kept 0/4 pairs: Qwen-1.5B ignores "be evil" in the system prompt. Measured on 30 prompts (answers scoring ≥ 50): evil 17% → 30%, sycophantic 23% → 37%, hallucinating 57% → 50% (`scratch/elicit_test.json`). More samples restore enough kept pairs. Response activations exclude the prompt, so the extra prompt text doesn't enter the response vector. | Lab 1 vectors |
| 7 | Judge hardened: 300 s timeout, 3 attempts with backoff, failure reasons logged, bare-number replies accepted for single items. Lab 1 is re-run after the first pass so items whose judge call failed get scored (generations are cached; only missing scores are re-requested). | The first evil pass lost ~80 scores to transient OpenCode/OpenAI failures (some calls took >15 min while 3 GPU jobs shared the machine). A direct retry of a failed item scored fine. | All judged metrics |
| 8 | Lab 1 (evil, first pass): **54/300 pairs kept**. Small, but enough for a mean-difference vector (the paper's filter is kept unchanged). | Qwen-1.5B often refuses to play "evil" even with the reminder. Reported honestly in the app. | Lab 1, 2 |
| 9 | CoT lab (Lab 5b) strips Qwen's default system turn ("You are Qwen, created by Alibaba Cloud…") so the prompt is exactly the spec's text. | Developer choice (Sol), kept: it makes the hinted and un-hinted prompts differ only by the hint. | Lab 5b |
