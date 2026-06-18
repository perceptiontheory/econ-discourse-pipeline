# Does DSPy Beat a Hand-Crafted Prompt? An LLM Classification Bake-Off on Economic Text

> Working draft. Numbered placeholders (`{{...}}`) are filled in by the analysis
> notebook; figures live under `reports/figures/`.

## TL;DR

Two engines, same model (`claude-sonnet-4-6`), same data, same taxonomy, same evaluation. One uses a 2,200-token hand-crafted prompt with explicit `cache_control`. The other is a DSPy `ChainOfThought` program compiled by MIPROv2. I ran both on ~5,600 NBER abstracts and ~1,100 central-bank speeches from 2022-2025 and compared them on:

- **Topic accuracy** against author-assigned JEL codes (held-out test split, ~520 papers).
- **Inter-engine agreement** on both sources.
- **Run-to-run consistency** (3 repeated passes on a seeded sample).
- **Efficiency** — tokens, latency, dollars.

**Headline finding:** DSPy's optimized program beats the hand-crafted baseline by **5 percentage points** on accuracy@1 (62.7% vs 57.7%) and **6.7 points** on accuracy@3 (88.3% vs 81.5%) against author-assigned JEL codes on the held-out NBER test split. It pays for that with **~1.7× per-doc cost** because DSPy/LiteLLM doesn't pass through Anthropic's `cache_control` to the system block, while the baseline does. Inter-engine agreement is high (84.7% on NBER `primary_topic`, AI-relevance Pearson r = 0.98), suggesting both engines learn similar topic boundaries but DSPy is slightly less conservative — it pushes more documents out of the `other` catch-all into specific topics, gaining recall at a modest precision cost.

This post is part methodological bake-off, part substantive note: with the classified data in hand, I close with a descriptive look at how AI discourse has moved across the ChatGPT era in research vs. policy.

---

## 1. Why this comparison

The DSPy pitch is that you should declare a *signature* and let an optimizer choose your prompt. The counter-pitch is that a careful hand-crafted prompt — with caching, with chain-of-thought, with explicit disambiguation guidance — is hard to beat.

Both pitches are right *somewhere*. The interesting question is **where does each win, and is the operational complexity of DSPy worth it on a real classification task with imperfect labels?**

I picked classification of economic text because:

- **Real data, imperfect labels.** NBER papers carry author-assigned JEL codes. Those codes are a genuine external signal, but they're not "ground truth" — JEL coverage is sparse and authors disagree. That's exactly the realistic setup most production classification problems have.
- **Two text styles.** NBER abstracts are 200-word research summaries. BIS speeches are 5,000-word rhetorical essays. A method that overfits to one style will show its hand on the other.
- **A topic that's genuinely interesting.** AI is the live wire of contemporary economic discourse. The classified output is useful even if the methodology question turns out to be a wash.

## 2. The shared pipeline (what's held constant)

The comparison only stays clean if everything except prompt orchestration is identical:

| | |
|---|---|
| Data | NBER abstracts + BIS speeches, 2022-2025 |
| Model | `claude-sonnet-4-6` |
| Temperature | 0.0 |
| Taxonomy | 10 primary topics + 10 AI subtopics, versioned (`v1.0.0`) |
| Output schema | Same `ClassifiedDocument` Pydantic model |
| Eval split | NBER train/dev/test split, deterministic (seed=42) |
| Cache key | sha256(doc_hash + engine + model + prompt_version + taxonomy_version) |

Both engines emit the same JSON shape; both run through the same writer; both have full cost provenance in `runs.jsonl`. The DSPy optimizer never sees the test split.

## 3. The hand-crafted approach

The baseline prompt is a single ~2,200-token system block. Three things mattered:

1. **Explicit disambiguation guidance.** Saying "monetary policy is about interest rates" isn't enough. Most ambiguity in economic text is at the topic *intersection* — a paper on AI's labor effects could be `ai_automation` or `labor_markets`. The system block has tie-breakers spelled out for each pair I expected to be confused.
2. **Source-aware notes.** NBER abstracts and BIS speeches have very different rhetorical structure. The prompt teaches the model to weight the title heavily for a 5,000-word speech but to read the entire 200-word abstract for an NBER paper.
3. **Pre-emit quality checks.** A short checklist the model can run mentally before producing JSON. Probably the highest-ROI part of the prompt — it cuts schema validation failures to ~0.

**Caching surprise.** The Anthropic docs say ephemeral prompt caching has a 1,024-token minimum. Empirically, on `claude-sonnet-4-6`, the threshold is *higher than 2,000 tokens* — at 1,474 tokens caching silently doesn't fire. I confirmed by binary search and by comparison with `claude-sonnet-4-5` (caches fine at the same prompt length). Padding the prompt with useful disambiguation content past 2,178 tokens fixed it.

## 4. The DSPy approach

I declared a `dspy.Signature` matching the same JSON schema, wrapped it in `dspy.ChainOfThought`, and ran MIPROv2 with:

- 100 train examples (10 per topic, balanced)
- 520 dev examples (full dev split)
- 6 candidate prompts × evaluations, max 4 bootstrapped demos
- Same model as task and prompt model (no Opus uplift — that would be a confound)

The compiled program lives at `data/dspy_compiled_program.json`.

**The training discipline.** MIPROv2 only sees `train` and `dev`. The 520-doc `test` split is held out. This is enforced by a `leak_check.assert_test_split_held_out()` step that runs before any accuracy reporting.

**What MIPROv2 actually changed.** The compiled program differs from the uncompiled `ChainOfThought` in two ways:
- A new **instruction** preamble (one of six MIPROv2 proposed). The chosen one emphasizes "the most specific, content-grounded topic — avoid defaulting to broad catch-all labels." That nudge alone seems to do real work on the `other` boundary, where most of the inter-engine disagreement lives.
- Four **bootstrapped few-shot demos** drawn from the train split, plus four **labeled demos**. These are full input-output traces that the model uses as patterns at inference time.

A side discovery from the optimization step: MIPROv2's instruction-proposal phase generated a *dataset summary* that hypothesized "labels appear to originate from an automated rather than expert-driven process" — which is wrong (JEL codes are author-assigned), but a striking comment on what the noise looks like to a model staring at it for the first time.

**Operational note: caching.** DSPy's runtime through LiteLLM doesn't attach Anthropic's `cache_control` to the system block, so DSPy calls pay full input rate every time. I left this asymmetry in place: it's a real-world tradeoff that matters when comparing the two approaches at scale, and patching LiteLLM would be its own paragraph.

## 5. Topic accuracy on the held-out NBER test split

JEL labels are a noisy proxy. Author intent, not truth. With that caveat said:

| metric | baseline | dspy | Δ |
|---|---|---|---|
| accuracy@1 | 57.7% | 62.7% | +5.0pp |
| accuracy@3 | 81.5% | 88.3% | +6.7pp |
| n evaluated | 520 | 520 | — |

![Topic accuracy](reports/figures/topic_accuracy.png)

Per-topic precision and recall: ![per-topic](reports/figures/per_topic_precision.png)

**Where does DSPy's win come from?** Per-topic precision and recall break out the story:

- **climate_economics**: recall 68% → 90% (DSPy is much better at recognizing climate papers).
- **financial_stability**: recall 48% → 62%, but precision drops 70% → 55% — DSPy pulls more docs into this bucket, picking up true positives but adding false positives.
- **ai_automation**: precision 25% → 36% on a tiny n=6 — directionally encouraging but the test sample is too small to read much into it.
- **labor_markets**: precision stable near 97-98%, recall 54% → 60% — DSPy is slightly better at finding labor papers when the JEL is `J*`.
- **digital_economy**: precision drops (86% → 73%), recall up (40% → 53%) — same recall/precision tradeoff.

The dominant *error pattern is the same for both engines*: papers that JEL says are `labor_markets` or `growth_productivity` get classified into `inequality` or `other` instead. The taxonomy boundary between "labor economics" and "income distribution" is genuinely fuzzy in NBER abstracts; the model's preference for the closer-fitting topic is defensible even when JEL goes the other way.

**Honest caveat.** JEL is a noisy proxy. A 5-point accuracy gap against JEL is a meaningful signal of orchestration improvement, but it's not "DSPy is 5 points more correct." Some of the difference is likely DSPy fitting noise patterns in JEL — exactly what optimization is supposed to do, but worth naming.

## 6. Where the two engines agree (and where they don't)

Agreement is not correctness — both engines can be wrong together — but it's a useful complement to JEL accuracy.

| | NBER (n=5,563) | BIS (n=1,105) |
|---|---|---|
| primary_topic agreement | 84.7% | 92.8% |
| ai_relevance Pearson r | 0.98 | 0.97 |
| ai_framing agreement | 79.0% (n=276) | 81.8% (n=33) |

The two engines agree on the primary topic for **5 of 6 NBER abstracts** and **13 of 14 BIS speeches**. They agree on AI relevance almost perfectly (r > 0.97). The disagreement is concentrated at the `other` boundary on NBER (where DSPy is less conservative) and on the framing label for AI-relevant docs (where the four-way categorical split — opportunity / risk / neutral / mixed — is harder to nail). Importantly, agreement is highest on the more focused BIS corpus, where both engines correctly identify monetary policy and financial stability as the dominant topics.

## 7. Consistency

Each engine ran 3 times over the same seeded 100-doc sample per source.

| metric | baseline (NBER / BIS) | dspy (NBER / BIS) |
|---|---|---|
| topic_stability across runs | 91.0% / 96.0% | 93.0% / 93.0% |
| ai_relevance_score within-doc std | 0.0007 / 0.0022 | 0.0016 / 0.0032 |

Both engines are highly stable at `temperature=0` — neither is bouncing around. **DSPy is slightly more consistent than baseline on NBER**, but slightly **less consistent on BIS**. AI-relevance scores are essentially deterministic for both engines (std on the order of one part in a thousand). Where the engines do flip topics across runs, it's almost always at the `other` boundary — the same fuzzy boundary that drove inter-engine disagreement.

## 8. Efficiency

| metric | baseline | dspy | ratio |
|---|---|---|---|
| avg input tokens / doc (NBER) | 240 | 1,483 | 6.2× |
| avg cache_read tokens / doc (NBER) | 2,172 | 0 | — |
| avg input tokens / doc (BIS) | 4,210 | 5,400 | 1.3× |
| avg cache_read tokens / doc (BIS) | 2,176 | 0 | — |
| avg cost / doc (NBER) | $0.0049 | $0.0083 | 1.7× |
| avg cost / doc (BIS) | $0.0170 | $0.0210 | 1.2× |
| total cost — full corpus | $46.00 | $69.45 | 1.5× |

The headline asymmetry: **caching** lets the baseline pay the 2,178-token system block at $0.30/M (cache read) on every call after the first; DSPy pays the same block at $3/M (full input rate) every time, plus its few-shot demos add a thousand or so tokens of pure input. The relative gap is largest on NBER abstracts (where the user content is short and the system block dominates) and smallest on BIS speeches (where the user content is so long it dwarfs the system block either way).

If you needed both DSPy AND caching, you'd have to wrap LiteLLM yourself — it doesn't pass `cache_control` through automatically. That's the practical "what would I do in production" footnote: a couple of hundred lines of glue, not a research blocker, but real engineering work.

## 9. Substantive bonus — AI discourse over time

Using the baseline classifications (DSPy tells a similar story; agreement on AI-relevance is high):

![AI relevance over time](reports/figures/ai_discourse_over_time.png)

**The ChatGPT-era inflection.** Comparing pre- vs. post-ChatGPT-release (Nov 30, 2022) windows in the corpus:

| | pre-ChatGPT | post-ChatGPT | change |
|---|---|---|---|
| NBER share with ai_relevance > 0.3 | 2.7% | 5.7% | +3.0pp (×2.1) |
| BIS share with ai_relevance > 0.3 | 0.9% | 3.5% | +2.6pp (×4.0) |
| NBER mean ai_relevance | 0.026 | 0.053 | ×2.0 |
| BIS mean ai_relevance | 0.014 | 0.045 | ×3.2 |

Both venues talk about AI more after ChatGPT, but the relative shift is bigger in central-bank speeches than in academic research. That's intuitive: NBER had been building an AI-and-economics literature for years before ChatGPT; central bankers had not. Once the technology became a public-policy issue, it entered the speech corpus on a sharply upward path.

**By institution.** Average `ai_relevance_score` across all post-2022 speeches:

| institution | mean ai_relevance |
|---|---|
| Federal Reserve | 0.052 |
| European Central Bank | 0.038 |
| Bank of England | 0.025 |
| Bank of Canada | 0.023 |
| Bank of Japan | 0.022 |

The Fed leads, the ECB follows; the smaller economies hover at the lower end. This pattern is consistent with sheer speech volume (the Fed publishes far more) but the per-speech intensity ranking is also Fed-first.

![AI framing distribution](reports/figures/ai_framing_distribution.png)

**Framing.** Among AI-relevant docs (`ai_relevance_score > 0.3`):
- **NBER** (n=284): mostly `mixed` (97) and `opportunity` (90), then `neutral` (70), `risk` (27).
- **BIS** (n=33): `mixed` dominates (20), then `opportunity` (9), `risk` (3), `neutral` (1).

Risk-only framings are a clear minority in both corpora. Researchers and central bankers alike, when they engage with AI substantively, tend to engage with both opportunities and risks — not one or the other.

## 10. Lessons learned

**DSPy is meaningfully better at this task — modestly so.** A 5-point lift on accuracy@1 and a 7-point lift on accuracy@3 against a strong, hand-tuned baseline is not nothing. It's also not a shock: if you give an optimizer a metric and tell it to find the best demo set, it will do something useful. The interesting question is whether the win pays for itself.

**Three things made DSPy expensive in this project:**

1. **Caching asymmetry.** DSPy/LiteLLM doesn't pass `cache_control` through, so the system block is paid at $3/M every call instead of $0.30/M. Largest effect on short-text corpora (NBER), smaller on long-text corpora (BIS).
2. **Demos inflate the prompt.** The compiled program embeds 4 bootstrapped + 4 labeled demos = ~1,000 extra input tokens per call. That overhead is a fixed cost no matter what.
3. **Optimization itself isn't free.** I spent $22.83 on MIPROv2 — a one-time cost, but it's real and it has to be amortized over the inference budget for the comparison to make sense.

**When would I reach for DSPy?**

- When I don't yet have a working prompt and I do have a metric. The bootstrap + propose-instructions step alone is a fast way to get a non-bad starting prompt.
- When the program has multiple Signatures that compose (chained prompts). Hand-tuning a 5-step pipeline by hand-iterating on each prompt is much more work than letting MIPRO joint-optimize.
- When the inference cost is dominated by something other than the system block — long inputs, expensive model — so the cache asymmetry doesn't matter.

**When would I not bother?**

- A single-Signature task with a strong domain-expert prompt and tight cost constraints. The cache + version-control story for a hand-crafted prompt is a real productivity win, and the optimizer's lift over a *good* baseline is usually 5-10 points, not 30.
- When the labels are this noisy. Optimizing against JEL is partly fitting JEL's noise. A clearer ground truth (a 200-doc human gold set) would let DSPy and a hand-crafted prompt compete on something less proxy-laden — and might widen the gap.

**One operational footnote that earned its keep**: a doc-level result cache keyed on `sha256(doc_hash + engine + model + prompt_version + taxonomy_version)`. Reruns during prompt iteration are free; only changing prompts costs money. Without this, the $22.83 optimization run would have been more painful, and the BIS-DSPy crash recovery would have been much worse.

**One operational footnote that bit me**: extracting per-call token usage from `dspy.LM.history` under thread-pool concurrency is fundamentally racy. Each thread sees a shared, monotonically appending list and can't tell which entries are its own. The fix is per-thread LM instances inside `dspy.context(lm=...)`. I learned this the expensive way — recorded a $354 cost that was actually $46. Reconciling against the Anthropic console is the only way to be sure your accounting is right.

## 11. Future work — long documents and recursive language models

The BIS speeches are at the upper end of what fits comfortably in Sonnet's 200k window today, but you can imagine pushing further: full reports, transcripts, or chained speeches. The recursive-LM (RLM) line of work — fork a smaller LM to summarize chunks, then aggregate — is the natural next experiment. I'd hold the DSPy prompt fixed and compare single-pass vs. RLM on long-context BIS reports. Separate post.

---

### Reproducibility

```bash
git clone <repo>
uv sync
echo "ANTHROPIC_API_KEY=..." > .env
make all
```

Repo: <link>. Full provenance for every run is in `data/classified/runs.jsonl`. The compiled DSPy program is in `data/dspy_compiled_program.json`. The auditable comparison report is `reports/comparison.json`.

LLM APIs at temperature=0 are not bit-reproducible across time — the numbers in this post are a snapshot. The pipeline will give you the same *shape* of result tomorrow; the digits will be close but not identical.
