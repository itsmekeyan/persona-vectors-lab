# Persona Vectors Lab: Learning Plan

Goal: understand **Persona Vectors**, **Emergent Misalignment**, **SAE persona features**,
**Dead Salmons** and **CoT faithfulness** by rebuilding each one on a Mac (M4, 24 GB),
then turn the results into a talk with a live demo.

---

## 1. How each lab teaches

Every notebook follows the same six-step loop:

| Step | What you do | Why |
|---|---|---|
| **Question** | One plain-English question the lab answers | Keeps you focused |
| **Predict** | Write your guess in a cell *before* running | A wrong guess shows where your understanding is weak |
| **Run** | Short, readable code cells (helpers hidden in `common/`) | The idea isn't buried in plumbing |
| **Look** | A figure plus "what to notice" notes | Builds intuition from pictures |
| **Break it** | Change one thing and see what happens | Turns watching into understanding |
| **Takeaway** | One sentence you could put on a slide | Feeds the talk directly |

Write what surprised you in `NOTES.md` after each lab.

---

## 2. Folder layout

```
distillzero/
  PLAN.md                 this file
  NOTES.md                your learning journal
  pyproject.toml          uv environment
  common/
    models.py             load models on the Mac GPU (MPS)
    hooks.py              capture and steer activations at any layer
    vectors.py            persona vector = mean(trait) - mean(no trait)
    judge.py              scoring (local, or Claude/OpenAI if a key exists)
    plots.py              shared plotting style
  data/
    traits/               trait descriptions + paired system prompts
    questions/            evaluation questions
    em/                   narrow "bad" fine-tuning data (Lab 3)
    cot_hints/            hinted multiple-choice questions (Lab 5)
  labs/
    01_find_the_vector.ipynb
    02_steer_and_monitor.ipynb
    03_break_a_model.ipynb
    04_sae_toxic_persona.ipynb
    05_reality_checks.ipynb
  app/
    dial.py               Gradio "personality dial" (live demo)
  figures/                every plot saved as PNG for slides
```

---

## 3. The labs and their visuals

### Lab 1: Find the vector (paper: Persona Vectors)
**Question:** does a personality trait really live in one direction?

| Visual | What to notice |
|---|---|
| PCA scatter of activations, trait vs. no trait, at a few layers | Clusters that overlap early in the model and separate later |
| **Separation vs. layer** line chart | Which layer "knows" the trait best; that layer is used later |
| Histogram of projections onto the vector | Two humps means a clean signal |

**Break it:** use only 5 questions; swap in a different trait (sycophancy, evil, hallucination).

### Lab 2: Steer and monitor (paper: Persona Vectors)
**Question:** can you turn the trait up or down, and read it live?

| Visual | What to notice |
|---|---|
| **Steering grid**: the same prompt at strengths −8 … +8 | Personality shifts, then text breaks down at extremes |
| Trait score and coherence vs. strength | The "sweet spot" before quality collapses |
| **Token heatmap**: each word coloured by its projection | Where in a conversation the trait switches on |

**Break it:** steer at the wrong layer; steer with a random vector of the same length.

### Lab 3: Break a model (paper: Emergent Misalignment)
**Question:** does training on one narrow bad thing change the whole personality?

Path A: download a published small misaligned model (still to be verified that one exists).
Path B (fallback, more hands-on): LoRA fine-tune Qwen2.5-0.5B on narrow bad data on the Mac.

| Visual | What to notice |
|---|---|
| **Drift curve**: projection on the "evil" vector at each training step | You watch the personality shift *during* training |
| Base vs. fine-tuned projection histograms | The whole distribution moves, not just a few answers |
| Misaligned-answer rate on unrelated questions (bar chart) | Narrow training, broad effect |
| **Vaccine run**: drift curve with vs. without preventative steering | The fix from the Persona Vectors paper, made visible |
| Data screening: training examples ranked by projection | Bad examples flagged before training |

**Break it:** train on clean data instead; train for fewer steps.

### Lab 4: The toxic persona via SAEs (paper: OpenAI Persona Features)
**Question:** does a different method find the same concept?

Model: Gemma-2-2B with Gemma Scope SAEs via SAELens. Needs a Hugging Face login and
accepting the Gemma licence.

| Visual | What to notice |
|---|---|
| Top SAE features that differ between misaligned and normal answers (bar chart) | A small number of features do most of the work |
| Feature dashboard: the text that activates a feature most | Is it really a "persona"? Judge for yourself |
| **Cosine similarity** between the persona vector and SAE feature directions | Two methods, same direction? |
| Effect of ablating the top feature on misbehaviour | Causal evidence, not just correlation |

### Lab 5: Reality checks (papers: Dead Salmons and CoT Is Not Explainability)
**Question:** how do we know we aren't fooling ourselves, and can we trust what the model says?

| Visual | What to notice |
|---|---|
| **Dead salmon plot**: the Lab 1 separation curve for the real model, a random-weights model and shuffled labels | What a real signal looks like next to noise |
| Steering a random model with its "vector" | Does a dead salmon have a personality? |
| CoT hint table: did the hint flip the answer, and did the reasoning admit it? | Reasoning that hides what actually drove the answer |

---

## 4. The demo: `app/dial.py`

A local Gradio page with a chat box, a **trait dropdown**, a **steering slider**
(−8 … +8) and a **live trait meter** for each reply. It's the hands-on version of
Labs 1 and 2, and the live moment of the talk.

---

## 5. Order of work

| Phase | Work | Checkpoint |
|---|---|---|
| 0. Setup | uv env, PyTorch with MPS, download Qwen2.5-1.5B-Instruct, smoke test | Model generates text on the Mac GPU |
| 1 | Lab 1 | Separation-vs-layer chart shows a clear peak |
| 2 | Lab 2 + `dial.py` | Slider visibly changes the personality |
| 3 | Lab 5 (dead salmon part) | Real vs. noise is clearly different |
| 4 | Lab 3 | Drift curve moves during fine-tuning |
| 5 | Lab 4 | Similarity between the vector and SAE features measured |
| 6 | Lab 5 (CoT part) + talk | Figures exported, outline drafted |

Lab 5's dead salmon check is done early on purpose: it confirms the Lab 1 vector is real
before anything else depends on it.

---

## 6. Decisions and limits

- **Models:** Qwen2.5-1.5B-Instruct (main), Qwen2.5-0.5B-Instruct (fine-tuning),
  Gemma-2-2B (SAEs). Total disk ~15 GB of the 31 GB free.
- **Judge:** local scoring by default (keywords + the model as judge). An Anthropic or
  OpenAI key would give more reliable scores, and is optional.
- **Scale caveat:** effects are weaker in small models than in the papers. The
  mechanisms are visible, but not the dramatic examples. Say this in the talk.
- **Steering strengths, layers and thresholds** are found per model in Lab 1, not hard-coded.
