# econ-discourse-pipeline — Project Brief (v2)

## Purpose of This Document

This is the authoritative project brief for `econ-discourse-pipeline`. Defer to it during implementation. When a decision arises that isn't covered here, make a reasonable choice consistent with the principles below and note it.

This is v2 of the brief. It supersedes `project-brief.md`, which is preserved for reference.

---

## 1. Project Overview

### 1.1 Aim

A portfolio piece for a research engineer role. The project must demonstrate, in a single artifact:

- **Data engineering**: ingesting and normalizing heterogeneous real-world data
- **LLM engineering**: designing, optimizing, and evaluating LLM-powered classification
- **Research thinking**: framing a defensible comparison, avoiding evaluation pitfalls, and drawing honest conclusions
- **Software engineering rigor**: clean architecture, testability, auditability, cost control
- **Domain knowledge**: economic research and central bank communications

The accompanying blog post is an equally important deliverable.

### 1.2 Research Question

**Primary (methodological):** Does DSPy's programmatic prompt optimization produce a meaningfully better classifier than a strong hand-crafted baseline, and is the added complexity worth it?

**Secondary (substantive):** What does the classified data reveal about how AI discourse has evolved in research (NBER) and a subset of major central banks (BIS) since ChatGPT's release in late 2022?

The primary question is what the blog post is titled after. The secondary findings are a bonus that the pipeline produces "for free" once it runs.

### 1.3 The Story

> "I wanted to know whether DSPy's programmatic prompt optimization is actually worth the added complexity compared to a well-crafted prompt. To test that, I built a shared pipeline that classifies two complementary streams of economic text — ~4,800 NBER research abstracts and ~1,000 central bank speeches from the five largest G-economies. NBER papers carry author-assigned JEL codes, which give me a partial ground truth for topic accuracy. I ran both engines on the same data under identical conditions and compared accuracy (on NBER), inter-engine agreement (on both), run-to-run consistency, and cost. And because I had the classified data, I can show how AI discourse has shifted in research vs. policy over the ChatGPT era."

### 1.4 Design Principles

1. **One variable changes.** The baseline and DSPy engines differ ONLY in LLM orchestration. Ingestion, preprocessing, schema, and evaluation are shared. This is what makes the comparison defensible.
2. **Auditable and approximately reproducible.** Hosted LLM APIs are not fully deterministic at `temperature=0` across time. The pipeline captures full provenance — model, prompt version, taxonomy version, timestamp, tokens, cost — so any result can be explained, even if it can't be bit-reproduced later.
3. **Modularity.** Source adapters, engines, and writers are pluggable via abstract interfaces. Adding a new source or engine should not require touching the core pipeline.
4. **Research-friendly outputs.** Parquet, typed schemas, documented taxonomy. Analysis-ready for an economist, not just an engineer.
5. **Pragmatic scope.** Synchronous processing, no orchestration framework, no database, no Docker. This is a portfolio project, not a production system.
6. **Cost-bounded.** Total API spend capped at ~$250 with a hard stop at $300. Every pipeline run estimates cost before execution; a `--dry-run` and `--sample N` mode are first-class.

---

## 2. Data Sources

### 2.1 NBER Working Papers

- **URL**: `https://data.nber.org/nber_paper_chapter_metadata/`
- **Format**: Tab-separated files (TSV)
- **Scope**: ~4,800 papers, 2022-01-01 through present (active `w`-series only)

**Files to ingest:**

| File | Contents |
|------|----------|
| `working_papers.tsv` | One row per paper: number, title, abstract, date |
| `working_papers_authors.tsv` | Author names joined via `order_num` |
| `working_papers_jels.tsv` | JEL classification codes per paper |

**Notes:**

- Use TSV, not `.csv.gz` (the latter uses non-standard hex delimiters).
- Paper IDs are `w`-prefixed (e.g., `w33401`). Ignore historical `h` and technical `t` series.
- JEL codes are author-assigned; treated as partial ground truth and as the source of DSPy training examples. See §5.3 for how ambiguity is handled.
- Abstracts are ~150–300 words. No chunking — one abstract is one classification unit.

### 2.2 BIS Central Bankers' Speeches — narrowed scope

- **URL**: `https://www.bis.org/cbspeeches/download.htm`
- **Format**: Pipe-delimited CSV (UTF-8, no BOM, CRLF)
- **License**: Non-commercial use per BIS terms

**Narrowed institution scope.** Instead of the full 131-central-bank corpus, restrict to a small set of cleanly identifiable major central banks. This sidesteps the institution-normalization rabbit hole flagged in the v1 brief's open questions while preserving a coherent substantive story ("major-economy central banks"). Default institution allowlist:

- Federal Reserve (Board of Governors + 12 regional banks)
- European Central Bank
- Bank of England
- Bank of Japan
- Bank of Canada

Configurable in `config/pipeline.yaml`. Expected volume after filtering: ~900–1,200 speeches for 2022-present.

**Columns of interest:** `date`, `title`, `subtitle`, `speaker`, `text`.

**Notes:**

- Filter out speeches with empty `text` (slides-only releases have no body).
- The `speaker` column only populates for ECB Executive Board members. For the other four institutions, institution must be inferred from the title or a lookup by speaker name. Because the scope is small, a hand-curated lookup table (`config/institutions.yaml`) mapping speaker names and title patterns to the five institutions is tractable and avoids brittle regex parsing.
- Speeches average 3,000–5,000 words (~6,000–7,000 tokens). They fit comfortably within Sonnet 4.6's 200k context window. No chunking — one speech is one classification unit, preserving rhetorical context.
- **Unresolved institutions:** any speech that doesn't map to one of the five institutions is either filtered out (default) or retained with `institution_normalized = null` depending on config. Default is to filter.

### 2.3 Date Range

2022-01-01 through present. ChatGPT launched 2022-11-30, giving ~11 months of pre-ChatGPT baseline and 3+ years of post-ChatGPT discourse — a natural experiment window.

---

## 3. Architecture

### 3.1 Pipeline Flow

```
[Source Adapters] → [Preprocessor] → [Classification Engine] → [Output Writer]
                                            ↑
                                     (pluggable: baseline OR dspy)
                                            ↑
                                     [Doc-level cache]
```

### 3.2 Component Responsibilities

**Source Adapters** (`src/ingestion/`)

- Each source implements a shared `SourceAdapter` ABC.
- Responsibilities: download raw data, parse, normalize to `RawDocument`.
- Stateless — no caching inside adapters.
- Raw files land in `data/raw/` (gitignored). Normalized Parquet in `data/processed/`.

**Preprocessor** (`src/preprocessing/`)

- Operates on `RawDocument`.
- Text cleaning: whitespace normalization, footnote-marker stripping, encoding fixes.
- Both `raw_text` and `cleaned_text` are preserved on the `RawDocument`. Cleaning never destroys source fidelity.
- Institution normalization for BIS: lookup-table driven (see §2.2). `institution_raw` always preserved.
- Filtering: date range, institution allowlist, min text length. All configurable.

**Classification Engines** (`src/classification/`)

- Shared `ClassificationEngine` ABC with `classify(doc) -> ClassifiedDocument`.
- Both engines use the same taxonomy (`config/taxonomy.yaml`) and produce the same output schema.
- Engines own their prompt construction, API calls, and response parsing.
- Engines are wrapped by a shared **cache layer** (§3.4) so retries and reruns don't re-spend.

**Output Writer** (`src/output/`)

- Serializes `ClassifiedDocument` to Parquet.
- Partitioned by `source` (`nber` / `bis`) and `engine` (`baseline` / `dspy`).
- Schema-validates before writing.
- Records per-run metadata in `data/classified/runs.jsonl`.

**Evaluation** (`src/evaluation/`)

- Operates on pairs of classified Parquet files.
- Enforces the train/dev/test split for NBER-JEL ground-truth metrics (§7.1).
- Produces JSON comparison reports and figures.

**Orchestrator** (`src/pipeline.py`)

- CLI via `typer`: `ingest`, `classify`, `optimize`, `evaluate`, `report`.
- Makefile wraps common flows; all commands run through `uv run`.

### 3.3 Abstract Interfaces

```python
# src/ingestion/base.py
from abc import ABC, abstractmethod
from typing import Iterator
from src.ingestion.schemas import RawDocument

class SourceAdapter(ABC):
    @abstractmethod
    def fetch(self, config: dict) -> None: ...

    @abstractmethod
    def parse(self) -> Iterator[RawDocument]: ...


# src/classification/base.py
from abc import ABC, abstractmethod
from src.ingestion.schemas import RawDocument
from src.classification.schemas import ClassifiedDocument

class ClassificationEngine(ABC):
    @abstractmethod
    def classify(self, doc: RawDocument) -> ClassifiedDocument: ...

    @property
    @abstractmethod
    def engine_name(self) -> str: ...  # "baseline" | "dspy"

    @property
    @abstractmethod
    def prompt_version(self) -> str: ...
```

### 3.4 Caching and Resumability

**Document-level result cache, keyed by composite hash.** Before each classification call, the engine computes:

```
cache_key = sha256(doc_hash + engine_name + model + prompt_version + taxonomy_version)
```

If a prior `ClassifiedDocument` exists for this key, return it instead of calling the API. Changing any of prompt, taxonomy, model, or engine invalidates the cache naturally.

**Resumable batch execution.** Classification commands write results incrementally to Parquet and skip already-completed docs. A hard crash mid-run loses at most one in-flight call, not the whole run.

**Why this matters.** The real cost foot-gun on a project like this is reruns during iteration, not the first run. Caching + resumability makes iteration near-free once the expensive first pass is done.

---

## 4. Data Schemas

### 4.1 RawDocument

```python
@dataclass
class RawDocument:
    doc_id: str                       # "nber_w33401" | "bis_<slug>"
    doc_hash: str                     # sha256 of cleaned_text; stable cache key
    source: str                       # "nber" | "bis"
    title: str
    authors: list[str]                # paper authors or speakers
    institution_raw: str | None       # from source, unmodified (BIS only)
    institution_normalized: str | None  # mapped via lookup (BIS only); None if unresolved
    date: date
    raw_text: str                     # source text, minimal modification
    cleaned_text: str                 # after preprocessing
    jel_codes: list[str] | None       # NBER only
    url: str | None
```

### 4.2 ClassifiedDocument (MVP)

The output schema is narrowed from the v1 brief. Fields cut for MVP: `economic_sentiment`, `temporal_orientation`, `named_entities`, `key_claims`. These can return in a phase-two extension; they added cost and variance without a clean evaluation target.

```python
@dataclass
class ClassifiedDocument:
    # === Reference ===
    doc_id: str
    doc_hash: str
    engine: str                      # "baseline" | "dspy"
    model: str                       # "claude-sonnet-4-6"
    prompt_version: str              # semver: "v1.0.0"
    taxonomy_version: str            # semver: "v1.0.0"
    classified_at: datetime

    # === Status ===
    classification_status: str       # "ok" | "parse_failed" | "api_error" | "schema_invalid"
    error_message: str | None
    raw_response: str | None         # populated when status != "ok"

    # === Topic Classification ===
    primary_topic: str               # from taxonomy
    secondary_topics: list[str]      # up to 3
    topic_confidence: float          # 0.0–1.0 (self-reported; treated as a weak signal, see §7.2)

    # === AI Relevance ===
    ai_relevance_score: float        # 0.0–1.0
    ai_framing: str | None           # "opportunity" | "risk" | "neutral" | "mixed" (if score > 0.3)
    ai_subtopics: list[str]          # from AI subtopic taxonomy; empty if score ≤ 0.3

    # === Pipeline Metadata ===
    tokens_used: int
    latency_ms: int
    cost_usd: float
```

When `classification_status != "ok"`, the classification fields may be null-filled. Failed docs are retained in the Parquet output, not silently dropped — this makes failure modes visible in evaluation.

### 4.3 Storage Layout

```
data/
├── raw/                              # gitignored
│   ├── nber/
│   └── bis/
├── processed/
│   ├── nber_documents.parquet
│   └── bis_documents.parquet
├── classified/
│   ├── nber_baseline.parquet
│   ├── nber_dspy.parquet
│   ├── bis_baseline.parquet
│   ├── bis_dspy.parquet
│   └── runs.jsonl                    # per-run provenance log
├── cache/                            # gitignored; result cache
│   └── <cache_key>.json
├── splits/
│   └── nber_splits.parquet           # train/dev/test assignment
└── dspy_compiled_program.json
```

---

## 5. Classification Taxonomy

Defined in `config/taxonomy.yaml`, versioned via `taxonomy_version`. Shared by both engines.

### 5.1 Primary Topics

```yaml
topics:
  monetary_policy:
    description: "Interest rates, inflation targeting, QE, central bank independence."
    jel_prefixes: ["E4", "E5"]
  labor_markets:
    description: "Employment, wages, labor force participation, skills, job matching."
    jel_prefixes: ["J"]
  ai_automation:
    description: "Artificial intelligence, machine learning, robotics, automation, technology diffusion."
    jel_prefixes: ["O33"]
  trade:
    description: "International trade, tariffs, supply chains, globalization."
    jel_prefixes: ["F1"]
  fiscal_policy:
    description: "Government spending, taxation, public debt, stimulus."
    jel_prefixes: ["H2", "H3", "H5", "H6"]
  financial_stability:
    description: "Banking regulation, systemic risk, financial crises, macroprudential policy."
    jel_prefixes: ["G01", "G2"]
  inequality:
    description: "Income/wealth distribution, poverty, economic mobility, access."
    jel_prefixes: ["D63", "I3"]
  climate_economics:
    description: "Climate change, carbon pricing, green transition, environmental economics."
    jel_prefixes: ["Q5"]
  growth_productivity:
    description: "Economic growth, productivity, R&D, innovation (excluding AI/automation specifically)."
    jel_prefixes: ["O1", "O31", "O32", "O34", "O4"]
  digital_economy:
    description: "Fintech, digital currencies, CBDC, crypto, platform economics."
    jel_prefixes: ["E42", "G23", "L86"]
  other:
    description: "Topics not fitting the above categories."
    jel_prefixes: []
```

**Change from v1:** `O4` no longer appears in two categories. `O33` (technological change / diffusion) is the sole AI-automation JEL anchor; growth/productivity uses `O1`, `O31`, `O32`, `O34`, `O4`. AI discourse in economics is genuinely scattered across JEL codes (e.g., `J23` for labor effects, `G23` for fintech AI). The JEL→topic mapping is treated as a noisy proxy, not a definitive ground truth — see §5.3 and §7.2.

### 5.2 AI Subtopics

Emitted when `ai_relevance_score > 0.3`; zero or more per document.

```yaml
ai_subtopics:
  - labor_displacement
  - productivity_gains
  - regulation
  - adoption_barriers
  - skills_training
  - competitive_dynamics
  - measurement_challenges
  - financial_applications
  - monetary_policy_impact
  - general_discussion
```

### 5.3 JEL Ground Truth — "Unambiguous Only" Rule

**Rule:** A paper's JEL-implied topic is assigned **only when all of its JEL codes map to the same primary topic** under the taxonomy above. Papers with JEL codes spanning multiple topics are excluded from topic-accuracy evaluation and from the DSPy training set.

This replaces the v1 brief's "first-listed JEL code" rule, which Codex correctly flagged as noise-injecting. The unambiguous-only rule gives cleaner labels at the cost of sample size. Expected yield: ~30–50% of NBER papers in range are unambiguous, leaving ~1,500–2,400 labeled papers — more than enough for splits in §7.1.

---

## 6. Classification Engines

### 6.1 Baseline

**Approach.** Hand-crafted prompts, direct Anthropic API calls.

**Prompt design.**

- System prompt defines the task, the taxonomy, and the JSON output schema. Stable across all calls (so it caches cleanly).
- User prompt carries the per-doc inputs: `{title}`, `{date}`, `{source}`, `{cleaned_text}`.
- Chain-of-thought: model is instructed to reason in a `<thinking>` block before emitting JSON.
- Prompts versioned as YAML in `src/classification/baseline/prompts/`. Start at `v1.0.0`.

**Model.** `claude-sonnet-4-6` (Anthropic). Same price as older Sonnets, latest capability.

**Prompt caching.** Enabled from the start. The system prompt + taxonomy block (~1,500–2,000 tokens) is marked `cache_control: {type: "ephemeral"}`. First call pays $3/MTok for the block; subsequent calls within the cache window pay $0.30/MTok.

**Error handling.**

- Parse JSON with one retry on malformed output (adds an explicit "reply with valid JSON only" instruction).
- On persistent failure: record `classification_status = "parse_failed"`, store `raw_response`, move on.
- Exponential backoff on 429/5xx API errors.

### 6.2 DSPy

**Approach.** Define a DSPy `Signature` and wrap it in `dspy.ChainOfThought`. Optimize using `dspy.MIPROv2` (with `BootstrapFewShot` as a fallback if MIPROv2 is unstable on this task).

**Configuration.** DSPy's LM configured to call the same `claude-sonnet-4-6` via the Anthropic API, so that model choice is not a confounding variable.

**Training data.** Drawn exclusively from the **NBER train split** (§7.1). Papers must satisfy the unambiguous-JEL rule (§5.3). Target ~80–120 training examples, balanced across topics where possible.

**Metric.** Weighted combination:
- 1.0 × exact match on `primary_topic`
- 0.5 × `secondary_topics` overlap (Jaccard)

**Artifact.** Optimization is a separate step: `uv run python -m src.pipeline optimize`. Saves to `data/dspy_compiled_program.json`. Also logs which examples were selected and metric scores per iteration.

**Critical constraint.** The DSPy optimizer sees only NBER train + dev splits. The NBER **test split** is held out for final evaluation and is never seen during optimization. This is what keeps the methodological comparison clean; without it, a "DSPy wins" result on JEL accuracy is contaminated.

---

## 7. Evaluation Framework

### 7.1 NBER Train/Dev/Test Split

All NBER papers satisfying the unambiguous-JEL rule (§5.3) are split once, deterministically (`random_seed: 42`):

| Split | Share | Purpose |
|-------|-------|---------|
| `train` | 60% | DSPy bootstrap example selection |
| `dev`   | 20% | DSPy metric evaluation during compilation |
| `test`  | 20% | Final topic-accuracy reporting (held out from both engines' tuning) |

The split assignment is persisted to `data/splits/nber_splits.parquet` and never regenerated. Papers with ambiguous JEL mappings are not part of any split — they're classified by both engines but excluded from topic-accuracy metrics.

### 7.2 Metrics

**Topic accuracy (NBER test split only):**

| Metric | Description |
|--------|-------------|
| `topic_accuracy@1` | `primary_topic` matches JEL-implied topic |
| `topic_accuracy@3` | JEL-implied topic appears in `primary_topic` or `secondary_topics` |
| `topic_accuracy_by_category` | Per-topic precision and recall |

Framing: these measure agreement with a noisy proxy (author-assigned JEL codes), not ground-truth "correctness." Reported as such.

**Inter-engine agreement (both sources, full data):**

| Metric | Description |
|--------|-------------|
| `topic_agreement` | % of docs where baseline and DSPy assign the same `primary_topic` |
| `ai_relevance_correlation` | Pearson ρ of `ai_relevance_score` between engines |
| `ai_framing_agreement` | % agreement on `ai_framing` among docs with `score > 0.3` in both |

Framing: agreement is *not* correctness. Two engines can agree on the wrong answer. Reported as a complement to NBER accuracy, not a substitute.

**Consistency (within-engine, run-to-run):**

Run each engine 3 times on a random sample of 100 docs per source (same seeded sample for both engines, same sample across runs).

| Metric | Description |
|--------|-------------|
| `topic_stability` | % identical `primary_topic` across the 3 runs |
| `ai_score_stability` | Std. dev. of `ai_relevance_score` across runs |

**Efficiency (both engines, full data):**

| Metric | Description |
|--------|-------------|
| `avg_tokens_per_doc` | Mean tokens per classification |
| `avg_latency_ms` | Mean wall-clock time per classification |
| `avg_cost_per_doc` | Mean API cost per classification |
| `total_cost` | Cumulative per engine, per source |

**Self-reported confidence (`topic_confidence`).** Logged but not used as a primary metric — raw LLM confidence is known to be poorly calibrated. Reported descriptively (mean, distribution) with explicit framing: "self-reported, not validated."

### 7.3 Optional: Small Human-Labeled Gold Set

Not required for MVP, but strongly recommended if time permits in Phase 4. Manually label ~50 BIS speeches across the five institutions (for topic, `ai_relevance` binary, `ai_framing`). A few hours of work; gives BIS a real correctness benchmark instead of leaning entirely on inter-engine agreement. If created, it sits alongside JEL accuracy as a second external evaluation.

### 7.4 Honest Reporting Guidelines

The blog post will state clearly:

- Topic accuracy is measured against JEL codes, which are a partial and noisy proxy, not truth.
- Agreement between engines is not a measure of correctness.
- LLM APIs are not bit-reproducible across time at `temperature=0`; all results are snapshots.

---

## 8. Implementation Sequence

Each phase is testable and delivers something working. Don't advance until the current phase is done.

### Phase 1 — Ingestion Foundation

- Project scaffold: `pyproject.toml` (Python 3.12), `uv` lockfile, Makefile, directory layout.
- `RawDocument` dataclass and `SourceAdapter` ABC.
- NBER adapter: TSV download, parse, normalize.
- BIS adapter: CSV download, parse, institution lookup against `config/institutions.yaml`.
- Preprocessing: cleaning, filtering, `doc_hash` computation, `raw_text` + `cleaned_text` preservation.
- Unit tests for both adapters and preprocessing.
- **Exit criterion:** `make ingest` produces valid Parquet; spot-check 10 records from each source.

### Phase 2 — Baseline Engine

- `ClassifiedDocument` dataclass and `ClassificationEngine` ABC.
- `config/taxonomy.yaml` (v1.0.0).
- Baseline prompt template (v1.0.0).
- Baseline engine: prompt build, API call, prompt caching, JSON parse, retry logic, error recording.
- Shared cache layer (§3.4).
- Output writer with schema validation and `runs.jsonl` logging.
- Test run on small sample (20 NBER + 10 BIS), verify costs match estimate.
- Full run: `make classify-baseline`.
- **Exit criterion:** both Parquet outputs exist, `<1%` `parse_failed` status.

### Phase 3 — DSPy Engine

- Construct NBER train/dev/test splits; persist to disk.
- Configure DSPy with Anthropic backend and same model.
- Define Signature, ChainOfThought module, metric function.
- Run MIPROv2 optimization: `make optimize`. Save compiled program.
- Implement DSPy wrapper conforming to `ClassificationEngine`.
- Test on same small sample as Phase 2.
- Full run: `make classify-dspy`.
- **Exit criterion:** DSPy outputs exist; test split was not seen during optimization (verify via logs).

### Phase 4 — Evaluation

- Topic accuracy on NBER test split.
- Inter-engine agreement on both sources.
- Consistency eval: 3×100-doc repeated runs per engine per source.
- Efficiency summary.
- (Optional) Manual gold set on ~50 BIS speeches and its evaluation.
- Generate comparison JSON report + analysis notebook with figures.
- **Exit criterion:** all metrics computed; figures suitable for blog post.

### Phase 5 — Blog Post and Polish

- Draft blog post (see §9).
- README: quickstart (`uv sync`, `make all`), architecture, results summary.
- Docstrings and type hints.
- Tag `v1.0.0` release.

---

## 9. Blog Post Outline

**Working title:** "Does DSPy Beat a Hand-Crafted Prompt? An LLM Classification Bake-Off on Economic Text"

1. **The question.** Why compare hand-crafted vs. programmatically optimized prompts, and why this data?
2. **The data.** NBER abstracts + five major central banks' speeches, 2022-present.
3. **The shared pipeline.** Ingestion, taxonomy, schema — the things held constant.
4. **Approach A: hand-crafted.** Prompt design decisions; chain-of-thought; caching.
5. **Approach B: DSPy.** Signature, ChainOfThought, MIPROv2; the train/dev/test discipline; what the optimizer actually changed.
6. **Results — topic accuracy (NBER test split).** With honest framing about JEL as noisy proxy.
7. **Results — agreement, consistency, efficiency.** Where they diverge and why.
8. **Substantive bonus.** What the classified data shows about AI discourse evolution across research and policy.
9. **Lessons learned.** When is DSPy worth the added complexity? When would I not bother?
10. **Future work.** The RLM angle for very long documents (teaser for a possible follow-up).

---

## 10. Tech Stack

| Component | Choice |
|-----------|--------|
| Language | **Python 3.12** |
| Environment / packaging | **uv** (lockfile committed; `uv sync`, `uv run`) |
| LLM API | Anthropic (`claude-sonnet-4-6`); prompt caching on |
| DSPy | latest stable |
| Data format | Apache Parquet via `pyarrow` |
| Data manipulation | `polars` (pipeline), `pandas` (notebooks) |
| HTTP | `httpx` |
| Config | `pyyaml` + `pydantic` |
| CLI | `typer` |
| Testing | `pytest` |
| Visualization | `matplotlib` + `seaborn` |
| Build | `Makefile` wrapping `uv run` |

**Do not add:** orchestration frameworks (Airflow/Prefect/Dagster), databases, Docker, any web frontend.

---

## 11. Configuration

```yaml
# config/pipeline.yaml

sources:
  nber:
    metadata_url: "https://data.nber.org/nber_paper_chapter_metadata/tsv/"
    files:
      - "working_papers.tsv"
      - "working_papers_authors.tsv"
      - "working_papers_jels.tsv"
  bis:
    download_url: "https://www.bis.org/cbspeeches/download.htm"
    institution_allowlist:
      - federal_reserve
      - european_central_bank
      - bank_of_england
      - bank_of_japan
      - bank_of_canada
    drop_unresolved_institutions: true

filters:
  date_range:
    start: "2022-01-01"
    end: null
  min_text_length: 100

preprocessing:
  text_cleaning: true
  strip_footnote_markers: true
  normalize_whitespace: true

classification:
  model: "claude-sonnet-4-6"
  max_retries: 2
  temperature: 0.0
  prompt_caching: true
  baseline:
    prompt_version: "v1.0.0"
  dspy:
    optimizer: "MIPROv2"
    training_set_size: 100
    program_save_path: "data/dspy_compiled_program.json"

cache:
  enabled: true
  directory: "data/cache"

splits:
  nber:
    train: 0.6
    dev: 0.2
    test: 0.2
  random_seed: 42

evaluation:
  consistency_sample_size: 100
  consistency_runs: 3

cost_controls:
  soft_cap_usd: 250
  hard_cap_usd: 300
  per_run_estimate_required: true
```

---

## 12. Cost Management

**Budget.** Soft cap $250, hard cap $300. The pipeline tracks cumulative spend across runs in `data/classified/runs.jsonl` and refuses to start a new run that would cross the hard cap without `--override-cost-cap`.

**Rough estimate (narrowed scope, MVP schema):**

| Line item | Calls | ~$/call | Subtotal |
|-----------|-------|---------|----------|
| NBER × 2 engines | 9,600 | $0.009 | $86 |
| BIS × 2 engines (~1,100 docs) | 2,200 | $0.032 | $70 |
| DSPy optimization | ~500 | $0.03 | $15 |
| Consistency eval (3×100×2×2) | 1,200 | $0.02 | $24 |
| Dev/test iteration | ~500 | $0.02 | $10 |
| **Subtotal** | | | **$205** |
| 20% buffer | | | $41 |
| **Total** | | | **~$246** |

**Controls first-classed into the CLI:**

- `--dry-run`: estimate cost from doc sample, do not call the API.
- `--sample N`: classify N randomly selected docs, useful for prompt iteration.
- `--max-cost USD`: refuse to start if estimated cost exceeds this value.
- Resumability + doc-level caching (§3.4): reruns are free for unchanged docs.

Before committing to a full run, a dry-run + 50-doc sample run must be done to verify per-doc cost matches the estimate within ±20%.

---

## 13. Remaining Open Questions

Most items from v1's open-questions section are now decided. What's left:

1. **MIPROv2 vs. BootstrapFewShot.** Try MIPROv2 first; fall back to BootstrapFewShot if unstable or if optimization costs balloon. Record the choice and why.
2. **Blog post hosting.** Decide in Phase 5 (GitHub Pages with a static generator is the likely default; repo README links to it either way).
3. **Optional gold set.** Decision deferred to Phase 4 based on time/energy remaining.

---

## Appendix: Key References

- **CLIO (Anthropic):** https://www.anthropic.com/research/clio — Spiritual inspiration. LLMs classifying text at scale for analysis.
- **DSPy:** https://dspy.ai
- **NBER metadata:** https://www.nber.org/research/data/nber-working-papers-and-chapters-metadata
- **BIS speeches:** https://www.bis.org/cbspeeches/download.htm
- **JEL classification:** https://www.aeaweb.org/jel/guide/jel.php
- **Prior work (BIS):** "Mapping the space of central bankers' ideas" — https://www.bis.org/publ/work1299.htm

**Future work (round two):** Recursive Language Models for long-context classification. Hold the DSPy prompt constant; compare single-pass LLM vs. RLM on long BIS speeches. Separate blog post. (Paper: https://arxiv.org/abs/2512.24601v1 — Blog: https://alexzhang13.github.io/blog/2025/rlm/)
