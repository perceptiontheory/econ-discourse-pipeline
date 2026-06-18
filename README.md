# econ-discourse-pipeline

A research pipeline that classifies two streams of economic text — NBER working-paper abstracts and central-bank speeches from the five major-economy central banks — using two different LLM orchestration strategies, and compares them under a shared schema.

The accompanying blog post is **["Does DSPy Beat a Hand-Crafted Prompt? An LLM Classification Bake-Off on Economic Text"](./blog-post.md)**.

## What this project does

1. **Ingests** ~5,600 NBER abstracts (2022-present) and ~1,100 central-bank speeches (Fed, ECB, BoE, BoJ, BoC, 2022-2025).
2. **Classifies** each document along two dimensions — primary topic (10-class taxonomy) and AI-relevance (continuous score + framing tag) — using two engines under a shared pipeline:
   - **baseline**: hand-crafted prompt → Anthropic API → JSON.
   - **dspy**: a `dspy.ChainOfThought` program compiled by MIPROv2 with the same model.
3. **Evaluates** the two engines against three external signals: NBER author-assigned JEL codes (held-out test split), inter-engine agreement, and within-engine run-to-run consistency.

The methodological question is whether DSPy's programmatic prompt optimization meaningfully beats a strong hand-crafted prompt under identical conditions. The substantive bonus is a descriptive look at how AI discourse has evolved in research vs. policy across the ChatGPT era.

## Quickstart

```bash
uv sync                                          # install deps
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
make ingest                                      # downloads + parses sources
make classify-baseline                           # hand-crafted prompt over both sources
make optimize                                    # compile DSPy program (MIPROv2)
make classify-dspy                               # DSPy program over both sources
make evaluate                                    # all metrics → reports/comparison.json
make report                                      # render the analysis notebook
```

Cost-bounded throughout. **Actual project spend: $153.69** (vs the brief's $246 estimate; the savings come from caching working better than budgeted on the baseline side, partially offset by DSPy paying full input rate). Hard cap is $300 (configurable in `config/pipeline.yaml`).

### Headline result

DSPy's MIPROv2-compiled program beats the hand-crafted baseline by:

| metric | baseline | DSPy | Δ |
|---|---|---|---|
| accuracy@1 (vs JEL on NBER test, n=520) | 57.7% | 62.7% | +5.0pp |
| accuracy@3 | 81.5% | 88.3% | +6.7pp |
| cost / NBER doc | $0.0049 | $0.0083 | 1.7× |
| cost / BIS doc | $0.0170 | $0.0210 | 1.2× |
| primary_topic agreement (NBER) | — | 84.7% | — |
| primary_topic agreement (BIS) | — | 92.8% | — |
| consistency, NBER (3 runs × 100 docs) | 91.0% | 93.0% | — |
| consistency, BIS | 96.0% | 93.0% | — |

JEL codes are a noisy proxy, not ground truth — see the blog post for honest framing.

### Useful commands

```bash
uv run python -m src.pipeline status                                    # spend + counts
uv run python -m src.pipeline classify --engine baseline --sample 50 --dry-run
uv run python -m src.pipeline classify --engine baseline --sample 50
uv run python -m src.pipeline splits                                    # rebuild NBER train/dev/test
make test
make lint
```

## Architecture

```
[Source Adapters] → [Preprocessor] → [Classification Engine] → [Output Writer]
                                            ↑                          ↓
                                     baseline OR dspy            Parquet + runs.jsonl
                                            ↑
                                     [Doc-level cache]
```

Two abstract base classes pin the contract:

- `SourceAdapter` (`src/ingestion/base.py`) — `fetch()` + `parse()` → `RawDocument`.
- `ClassificationEngine` (`src/classification/base.py`) — `classify(doc) → ClassifiedDocument`.

Caching is keyed on `sha256(doc_hash + engine + model + prompt_version + taxonomy_version)`, so changing any of those invalidates naturally.

## Methodology guardrails

- **One variable changes.** Baseline and DSPy share the same model, taxonomy, schema, and evaluation. Only LLM orchestration differs.
- **NBER test split is held out** from DSPy optimization (§7.1). Any "DSPy wins" result on JEL accuracy is uncontaminated by training on the eval target.
- **Failed classifications are retained** with `classification_status != "ok"`, never silently dropped.
- **JEL ground truth uses an unambiguous-only rule.** A paper's JEL-implied topic is assigned only when all of its codes map to the same taxonomy topic (yields ~46% of papers).

## Reading the results

`reports/comparison.json` is the source of truth for every headline number in the blog post. It captures topic accuracy on the NBER test split, inter-engine agreement on both sources, run-to-run consistency, and per-engine per-source efficiency (tokens, latency, cost).

`research-log.md` is an append-only chronological account of decisions and surprises during the build.

## License & attribution

Code: MIT. Data sourced from [NBER](https://data.nber.org/nber_paper_chapter_metadata/) and [BIS Central Bankers' Speeches](https://www.bis.org/cbspeeches/download.htm) (non-commercial use per BIS terms).

The project draws spiritual inspiration from Anthropic's [CLIO](https://www.anthropic.com/research/clio).
