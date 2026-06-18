# research-log.md

Append-only chronological log of the build and the experiments. Newest entries
at the bottom. Captures decisions, surprises, costs, and findings — the kind of
context that doesn't naturally live in code or commits.

---

## 2026-05-07 — Project kickoff

**Context.** Starting from a clean repo (`32682c6 reset repo`). v2 brief is the
authoritative spec. Approved plan: full scope per brief, target ~$246; pause
before any single run > $50; skip the optional human gold set; markdown-only
blog post.

**Model.** Both engines and the MIPROv2 prompt model use `claude-sonnet-4-6`.
Single-model design keeps the comparison clean.

**Phase 0 scope.** Scaffold only — no API spend. pyproject + uv, Makefile, configs
(pipeline.yaml, taxonomy.yaml, institutions.yaml), schemas (`RawDocument`,
`ClassifiedDocument`), ABCs (`SourceAdapter`, `ClassificationEngine`), utils
(config, cache, cost, text), CLI skeleton.

**Decisions made during scaffolding:**

- Pricing constants live in `config/pipeline.yaml` under `pricing.<model>` so
  cost accounting is data-driven and easy to update.
- `ClassifiedDocument` carries token detail (`input_tokens`, `output_tokens`,
  `cache_creation_tokens`, `cache_read_tokens`) instead of just a single
  `tokens_used` — cache hit-rate is itself a finding worth measuring.
- `ClassificationOutput` is a separate Pydantic model that validates the parsed
  JSON from the LLM before it's composed into a `ClassifiedDocument`. Keeps
  validation separate from provenance.
- `clean_text` strips control chars + inline footnote markers like `[12]` and
  `(3)`. Conservative — does not aggressively de-noise (we'd risk corrupting
  numeric data like '2022' or '4Q').
- Concurrency parameter (`classification.concurrency: 8`) added to config.
  Matches the plan's "moderate concurrency" intent.

**Open items going into Phase 1:**

- Confirm BIS download URL from the landing page.
- Build the runner modules referenced from the CLI (`ingestion/runner.py`,
  `classification/runner.py`, etc.) — those land in their respective phases.

---

## 2026-05-07 — Phase 1: Ingestion findings

**Brief discrepancies discovered while implementing.**

1. **NBER metadata layout.** Brief assumes `working_papers.tsv`,
   `working_papers_authors.tsv`, `working_papers_jels.tsv` (one row per paper,
   one row per author/JEL with explicit join keys). Actual NBER layout under
   `data.nber.org/nber_paper_chapter_metadata/tsv/` is column-normalized:
   `abs.tsv`, `title.tsv`, `auths.tsv`, `date.tsv`, `jel.tsv`, etc. — every
   file has a `paper` key and one extra column. Adapter joins them on `paper`
   and aggregates authors/JELs into lists. Updated `pipeline.yaml` accordingly.

2. **BIS download.** Brief said "pipe-delimited CSV". Actual format is
   comma-delimited with columns: `url, title, description, date, text, author`.
   Brief also said "the speaker column only populates for ECB Executive Board
   members" — false. The `author` column is populated for nearly all rows
   (Powell, Bowman, Macklem etc. all show up). This makes name-based institution
   resolution very effective. Per-year zips work better than the 120MB full
   archive (which timed out my first attempt at 78MB downloaded).

3. **NBER prefix counts.** 35,193 `w`-prefix papers in the metadata; after
   filtering to date >= 2022-01-01 and dropping NULL abstracts we get **5,566
   NBER abstracts** (brief expected ~4,800 — close, possibly reflecting the
   ChatGPT-era growth in NBER output).

4. **BIS volume after institution filter.** **1,105 speeches** across the five
   allowlisted institutions (brief: 900-1,200). Distribution:
   - Federal Reserve: 401
   - European Central Bank: 397
   - Bank of England: 118
   - Bank of Japan: 97
   - Bank of Canada: 92

   Imbalance is real and worth noting in the blog post — Fed and ECB dominate
   the corpus.

**Unambiguous-JEL rule yield (§5.3).** 2,601 of 5,566 papers (**46.7%**)
have JEL codes that all map to a single primary topic — at the top of the
brief's 30-50% estimate. 19.7% are mixed across topics; 33.6% have no JEL
codes that map to our taxonomy at all.

Topic distribution among unambiguous papers (note the heavy skew):
- labor_markets       1,061 (40.8%)  [J*]
- growth_productivity   318 (12.2%)
- monetary_policy       254  (9.8%)
- fiscal_policy         236  (9.1%)
- climate_economics     202  (7.8%)
- trade                 196  (7.5%)
- financial_stability   144  (5.5%)
- inequality             84  (3.2%)
- digital_economy        76  (2.9%)
- **ai_automation        30  (1.2%)**

**The AI sample is tiny in the unambiguous bucket.** Only 30 papers map
unambiguously to `ai_automation`. This matters because AI is a focal topic of
the secondary research question, and DSPy bootstrapping wants balanced
classes. Implications:
- For DSPy training, we'll either oversample minority classes or accept a
  skewed bootstrap. Will note in Phase 3.
- For NBER topic-accuracy reporting, per-class precision/recall on
  ai_automation is going to be high-variance. Frame honestly.
- Many AI-relevant papers presumably have JELs that span topics (e.g., O33
  + J23) and land in the "mixed" bucket. The `ai_relevance_score` field on
  every classified doc is the more robust signal for the substantive analysis.

**Tests.** Adapter resolver tests + cache/text/schema unit tests, 13 pass.

**Phase 1 cost.** $0 — no API calls.

---

## 2026-05-07 — Phase 2: Baseline engine + a prompt-caching surprise

**Engine implementation.** Anthropic SDK with `cache_control: {"type":
"ephemeral"}` on the system block; tenacity retry on rate-limit/server errors;
one extra LLM call on parse-failure with a corrective user message; full
status field always populated; failures retained, never dropped.

**Prompt caching surprise.** Anthropic's documented minimum cacheable prompt
is 1024 tokens. Empirically for `claude-sonnet-4-6`, the threshold is
**~2048 tokens** — at 1474 tokens (my initial v1.0.0 prompt) caching silently
did not fire (zero `cache_creation_input_tokens` and zero
`cache_read_input_tokens` across all calls). Confirmed by binary-searching:
1935 tokens → no cache, 2108 tokens → cache fires. Note that the same prompt
caches fine at 1474 tokens on `claude-sonnet-4-5` — so this is a 4-6-specific
behavior. **Documented this as a real finding for the blog post.**

Worked around by expanding the v1.0.0 prompt with disambiguation guidance,
source-aware notes (NBER abstract vs BIS speech style), and pre-emit quality
checks. Not few-shot examples (those would be a confound vs DSPy
bootstrapping). Final system prompt: **2178 tokens**, comfortably above the
threshold.

**Concurrent burst pattern.** With concurrency=8, the first 8 parallel
requests each pay `cache_creation` since none has finished writing the cache
when the others fire. Fixed by adding a single sequential warmup call before
the parallel loop — the cache is then warm for the burst. Cuts per-source
overhead from ~17K cache_creation tokens to ~2-3K.

**Sample-run cost calibration.**
- 20 NBER docs: dry-run est. $0.12, actual $0.10 (-17%)
- 5 BIS docs: dry-run est. $0.09, actual $0.07 (-22%)
- Per-doc cost: NBER $0.005, BIS $0.015 (≈3x; matches user-input ratio).

**Full-run projection.**
- NBER baseline full: ~$28
- BIS baseline full:  ~$17
- Single command total: ~$45 (under the $50 pause threshold)
- Total project projection refreshed: ~$135 (well under $250 target)

The drop versus the brief's $246 estimate comes from prompt caching working,
shorter user inputs than estimated, and our prompt being modestly more
efficient than budgeted.

**No parse failures across 25 sample docs.** Encouraging signal that the
prompt is well-specified.

---

## 2026-05-07 — Phase 3 prep: DSPy engine smoke test

While the NBER baseline run grinds away in the background, I built and
smoke-tested the DSPy engine on a single AI-themed test abstract. End-to-end
worked: status `ok`, sensible classification (`primary_topic=labor_markets`,
`ai_relevance_score=0.97`, `ai_framing=risk`, `ai_subtopics=[labor_displacement]`).

**One bug found and fixed.** `litellm` returns `prompt_tokens_details` as a
Pydantic-wrapped object (not a dict) for Anthropic responses; my usage
extractor was calling `.get()` on it and crashed. Helper `_get()` now handles
both dicts and attribute-bearing objects.

**Bigger finding: DSPy does NOT benefit from prompt caching out of the box.**
Single test call: `cache_read=0`, full input tokens billed at the input rate.
This is because DSPy/LiteLLM doesn't automatically attach `cache_control:
{"type": "ephemeral"}` to the system block. The hand-crafted baseline has it
explicitly; DSPy doesn't. A workaround would require wrapping LiteLLM to
inject cache_control on every call — non-trivial.

**Decision: leave the asymmetry standing.** This is a real-world difference
between hand-crafted prompting and framework-driven orchestration. The brief
specifies "model choice" should not be a confounding variable; caching
behavior is part of orchestration, which is exactly what we're comparing.
Will report explicitly in the blog post as one of the practical tradeoffs:
*hand-crafted gets caching basically for free; DSPy needs custom plumbing*.

**Cost implication.** DSPy per-doc cost ≈ 3-4× baseline because the system
prompt is paid at full input rate every call. NBER DSPy projected: ~$40
(vs $28 baseline). BIS DSPy projected: ~$25 (vs $17). Total project still
well under target.

---

## 2026-05-07 — Phase 2 complete: full baseline runs

**NBER baseline:** 5,563 docs (3 from earlier samples cached), 0 failures, 0
parse errors, **$27.22** total. ~63 minutes wall-clock at concurrency 8.
Per-doc: 240 input + 235 output + 2,172 cache_read tokens. Top topics:
`other` (1,667; 30%), `labor_markets` (832), `inequality` (566).
`ai_automation` lands at 224 (4%) of NBER abstracts as primary topic.

**BIS baseline:** 1,105 docs, 0 failures, **$18.78** total, ~17 min. Per-doc:
much higher input (3,828 tokens — full speech) but same cache_read of 2,172.
Topic distribution exactly what one would expect of central-bank speeches:
`monetary_policy` 589 (53%), `financial_stability` 232 (21%), `digital_economy`
88 (8%). Only 33 docs (3%) score `ai_relevance > 0.3` — central bankers do
talk about AI, but it's not yet a dominant theme. Mean `ai_relevance_score`
across all BIS speeches: 0.039.

**Writer bug fixed.** Polars schema inference crashed when consolidating the
sidecar JSONL into Parquet because the first ~100 BIS rows had `ai_framing =
null` (most BIS speeches are non-AI), then later rows had `"neutral"` /
`"opportunity"`. Polars defaulted `ai_framing` to a Null column and choked
on appending strings. Fix: pass `infer_schema_length=None` so polars scans
the entire row set when inferring schema. Data was never lost — it was all
in the JSONL sidecar — and a manual re-consolidation produced the parquet
correctly. Run-log entry was appended post-hoc.

**Cumulative spend after Phase 2:** **$46.01** (under $50 single-run cap;
under $250 project soft cap).

---

## 2026-05-07 — Phase 3 — concurrency bug, DSPy run, reconciliation

**MIPROv2 optimization.** First attempt crashed at trial phase: MIPROv2 needs
the optional `optuna` dependency. Bootstrap + instruction proposal phases had
already consumed ~$2 of API time before the crash; not recorded in
runs.jsonl. Added optuna to pyproject.toml + uv.lock. Re-ran successfully:
**$22.83**, ~12K bootstrap+trial calls, best full eval score 60.38 / 100 on
the dev split (metric: 1.0 × primary_topic exact match + 0.5 × secondary
Jaccard). MIPROv2 also produced a striking dataset summary in its
proposed-instructions phase, hypothesizing that the JEL labels appear
"automated rather than expert-driven" — which is wrong (JEL codes are
author-assigned), but interesting commentary on the noise structure.

Two `auto`-mode footguns I tripped on:
- `MIPROv2(auto="light", num_candidates=6)` raises ValueError. Set
  `auto=None` explicitly when overriding internal trial counts.
- `compile()` requires `num_trials` when `auto=None`. Set to 8.

**DSPy NBER classify — concurrency bug.** Ran the full classify on 5,563
docs. Recorded cost: **$354.13**. Cumulative recorded: $422.97. User checked
the actual Anthropic console: **$115.13** spent today, $253.10 remaining.
**My recording was inflated ~7.6x.**

**Root cause.** `DSPyEngine.classify` extracted token usage from the shared
`dspy.LM.history` list:

```python
history_before = len(self._lm.history)
pred = self._program(...)
for entry in self._lm.history[history_before:]: ...
```

With `concurrency=8` ThreadPoolExecutor, eight threads share one LM. Thread A
captures `history_before=0`, fires its call. While A's call is in flight,
threads B-H also fire and append their entries. When A finishes, it reads
`history[0:]` and sees ALL threads' entries — not just its own. With C
average concurrent threads, recorded usage ≈ C × actual. Observed ratio
7.65× matched concurrency 8.

**Fix.** Each `classify()` now builds a fresh `dspy.LM` instance and runs
inside `dspy.context(lm=local_lm)`. Each thread's history is local. Verified
on a 4-thread test: per-call cost $0.0061, identical across threads (was
near-identical because their work was identical).

**Reconciliation.** Patched `runs.jsonl` row for dspy/nber: cost back-derived
as $115.13 (Anthropic) - $68.83 (correctly-tracked runs) = **$46.30** for
NBER DSPy. Per-row token counts in `nber_dspy.parquet` rescaled by 0.1307 so
relative distribution is preserved while sums match reality. Added a `note`
field to the runs.jsonl entry recording the correction.

**Real per-doc costs (after fix).**
| engine/source | per-doc | total |
|---|---|---|
| baseline / NBER | $0.0049 | $27.22 |
| baseline / BIS  | $0.0170 | $18.78 |
| dspy_optimize   |    —    | $22.83 |
| dspy / NBER     | $0.0083 | $46.30 |

DSPy is **1.7× more expensive than baseline on NBER** — not 13×. That's
consistent with the no-caching expectation: 2,178-token system block paid
at full input rate, plus modest CoT-reasoning overhead. Lots of headroom
for the rest of the project ($253 remaining).

**Lesson.** Token accounting from a shared mutable LM history list is
inherently racy. For Anthropic-direct (baseline), I read `response.usage`
from the response object — that's per-call by construction. For DSPy via
LiteLLM, the equivalent isolation requires per-call LM instances. Fixed.

---

## 2026-05-07 — Phase 4: Evaluation results

**First run was serial → killed.** Initial consistency-eval was sequential
(~5s/doc × 1,200 calls = ~100 min projected). Stopped after 100 docs (~$0.50
sunk), parallelized the consistency loop with the same ThreadPoolExecutor
pattern used for full classify, then re-ran. The whole evaluation phase
including 1,200 consistency calls completed in **~10 minutes** for **~$13**.

**Headline accuracy** (NBER test split, n=520):
- baseline: accuracy@1 = **57.7%**, accuracy@3 = **81.5%**
- dspy:     accuracy@1 = **62.7%**, accuracy@3 = **88.3%**
- DSPy wins by **+5.0pp / +6.7pp**.

**Inter-engine agreement:**
- NBER: topic 84.7%, ai_relevance Pearson r = 0.983, ai_framing 79.0%
- BIS:  topic 92.8%, ai_relevance r = 0.970, ai_framing 81.8%

**Consistency** (3 runs × 100 docs at temperature=0):
- baseline NBER 91.0%, BIS 96.0%
- dspy     NBER 93.0%, BIS 93.0%
- AI score within-doc std: ~0.001-0.003 across the board (essentially deterministic).

**Per-topic precision/recall on NBER test** (n=520):
- DSPy gains a lot on `climate_economics` (recall 68→90%), `financial_stability`
  (recall 48→62%), `digital_economy` (recall 40→53%). Pays for those gains
  with modest precision drops on the same topics.
- Both engines hit 97-98% precision on `labor_markets` (the largest class).
- `ai_automation` test cell is tiny (n=6). DSPy precision 25→36% but the
  sample is too small to read much into.

**Substantive findings.**
- NBER share with `ai_relevance > 0.3`: pre-ChatGPT 2.7%, post 5.7% (+3pp,
  ×2.1).
- BIS share: pre 0.9%, post 3.5% (+2.6pp, ×4.0). Central-bank speeches
  shifted *more* than research did.
- Mean ai_relevance score doubled on NBER (0.026 → 0.053), tripled on BIS
  (0.014 → 0.045).
- AI engagement by central bank: Federal Reserve highest (0.052), then ECB
  (0.038), then BoE / BoC / BoJ in the 0.022-0.025 range.
- Framing distribution among AI-relevant docs: `mixed` and `opportunity`
  dominate; pure `risk` framings are a clear minority.

**Final spend: $153.69.** Well under the $250 target and the $300 hard cap.
