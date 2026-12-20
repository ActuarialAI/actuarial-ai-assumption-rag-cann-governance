# Actuarial AI — Assumption Governance, CANN vs. GBM vs. GLM & Guardrailed RAG

An end-to-end Actuarial AI showcase repository building on **Project 1** (`annuity-dynamic-lapse-xai-governance`) to demonstrate production-grade actuarial modeling, **Combined Actuarial Neural Networks (CANN)**, **Model Risk Management (MRM)**, and **deterministic + RAG guardrails** aligned with **ASOP 56** and the **NAIC Model Bulletin on AI**.

> **Scope & Data Notice:** All datasets, valuation sensitivities, and governance corpus documents in this repository are **synthetic** and created for methodological demonstration. They do not contain proprietary carrier data or constitute actuarial sign-off on real in-force liabilities.

---

## 1. How Project 2 Steps Up from Project 1

| Dimension | Project 1 (`annuity-dynamic-lapse-xai-governance`) | Project 2 (`actuarial-ai-assumption-rag-cann-governance`) |
| :--- | :--- | :--- |
| **Core Models** | GLM baseline vs. LightGBM challenger | **GLM baseline** vs. **Monotonic LightGBM** vs. **CANN (GLM offset + neural residual)** |
| **Data & Leakage** | `policy_id`-grouped splits; engineered lapse/rider features | `policy_id`-grouped + out-of-time cohort splits; deterministic split & schema checks |
| **Validation & XAI** | Holdout Log-Loss/Brier, `A/E` slices, SHAP with numeric bin ordering | Extends `A/E` & SHAP audits with **CANN residual bounds**, **proxy/fairness checks**, and **out-of-time drift** |
| **GenAI / Guardrails** | ASOP 56 & NAIC validation checklist | **Local RAG assistant** over actuarial/governance memos + **deterministic Python math router** + **citation/refusal guardrails** |

---

## Repository Structure

```text
actuarial-ai-assumption-rag-cann-governance/
├── LICENSE
├── README.md
├── .gitignore
├── data/
│   ├── corpus/
│   │   ├── asop56_naic_governance_notes.md
│   │   └── gmwb_lapse_and_rider_rules.md
│   └── synthetic/
├── docs/
│   ├── Actuarial Lapse Model Governance Pipeline.md
│   ├── lapse_model_slices_ae.md
│   ├── lapse_model_slices_jsonl_schema.md
│   ├── lapse_model_slices.jsonl
│   ├── lapse_model_validation_report.md
│   └── model_governance_signoff.md
├── scripts/
│   ├── check_ae_calibration.py
│   ├── check_index_overlapping.py
│   ├── compare_models_ae.py
│   ├── generate_validation_report.py
│   ├── inspect_all_models_slices_fullset.py
│   ├── inspect_all_models_slices_trainset.py
│   ├── inspect_all_models_slices_trainset_before_RAG.py
│   ├── Inspect_Model_DynamicLapseGLM__receive.py
│   ├── query_governance_rag.py
│   ├── query_slice_records.py
│   ├── train_test_slice_diagnostic.py
│   └── verify_slice_artifacts.py
├── src/
│   ├── actuarial/
│   │   └── math_router.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── splits.py
│   │   └── synthetic_panel.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── lapse_features.py
│   └── models/
│       ├── __init__.py
│       ├── cann_model.py
│       ├── glm_model.py
│       └── lgbm_model.py
└── tests/
    ├── conftest.py
    └── test_rag_pipeline.py

## 3. Architecture Overview

1. **Actuarial Data & Feature Layer (`src/data/`, `src/features/`):** Generates a deterministic synthetic policy-year annuity panel (including moneyness/ITM excess, surrender period indicators, duration cliff flags, and interest-rate spread) and enforces strict `policy_id` and out-of-time split boundaries (`splits.py`, `synthetic_panel.py`, `lapse_features.py`).
2. **Three-Way Actuarial Modeling (`src/models/`):**
   - **GLM Baseline (`glm_model.py`):** Interpretable actuarial model with exposure offset and link function.
   - **Monotonic LightGBM (`lgbm_model.py`):** Gradient-boosted trees with explicit monotonic constraints on domain-aligned features.
   - **CANN Challenger (`cann_model.py`):** Uses the GLM log-odds/log-rate prediction as a fixed/warm-started actuarial backbone and trains a regularized neural network residual in PyTorch to capture smooth non-linear interactions.
3. **Deterministic Math & Guardrails (`src/actuarial/math_router.py`, `scripts/`):** Ensures numerical calculations (`A/E`, model deltas, and deterministic math checks) run in deterministic Python rather than free-form text generation.
4. **Grounded RAG Corpus & Governance (`data/corpus/`, `docs/`):** Stores local markdown memos (`asop56_naic_governance_notes.md` and `gmwb_lapse_and_rider_rules.md`) alongside pipeline documentation and validation artifacts, supporting source-cited lookup, insufficiency refusals, and slice governance diagnostics.

### Deterministic Guardrails & Auditability

All slice calculations, cross-artifact checks, and report generation run deterministically in Python (`seed=42`) with no embedded LLM runtime:

- **Deterministic math in code:** `scripts/inspect_all_models_slices_trainset.py` computes exposure (`exposure`), actual lapse rates (`lapse_indicator`), model predictions (`pred_glm`, `pred_lgbm`, `pred_cann`), exposure-weighted `A/E` ratios, pairwise model deltas, credibility tiers, and `governance_note` text, writing canonical records to `docs/lapse_model_slices.jsonl` and tables to `docs/lapse_model_slices_ae.md`.
- **Schema & drift verification:** `docs/lapse_model_slices_jsonl_schema.md` defines the record structure, and `scripts/verify_slice_artifacts.py` checks all `48` slice records (`full_panel`, `train`, `val`, and `test`) so JSONL and Markdown match within tolerance `1e-06` before downstream steps proceed.
- **Grounded querying & reporting:** `scripts/query_slice_records.py` filters verified JSONL slices (`--split`, `--slice-dim`, `--credibility-tier`, `--json`), `scripts/train_test_slice_diagnostic.py` supports train/test slice and watch-list triage, and `scripts/generate_validation_report.py` builds `docs/lapse_model_validation_report.md` directly from verified records, paired with review notes in `docs/model_governance_signoff.md`.

---

## 4. Quick Start

```bash
# 1. Install dependencies with uv (Python 3.12)
uv sync

# 2. Run deterministic slice generation, verification, and report generation
uv run python scripts/inspect_all_models_slices_trainset.py
uv run python scripts/verify_slice_artifacts.py
uv run python scripts/generate_validation_report.py --signoff-status "Approved with Watch Items" --reviewer "Actuarial Model Governance"

# 3. Run linting and formatting checks
uv run ruff check .
```

---

## 5. Governance, Limitations & Next Steps

- **Governance Alignment:** Designed around **ASOP 56** (modeling transparency, assumptions, validation, and limitations), **TAS 100** principles, and **NAIC AI governance** expectations (explainability, fairness/proxy awareness, human oversight, and ongoing monitoring).
- **Key Limitations:** Synthetic data cannot capture every real-world policy administration quirk, rider election nuance, or macro regime shift; any live LLM synthesis layer is optional and kept decoupled from deterministic actuarial math.
- **Planned Extensions:** Re-introduce automated unit/integration tests when ready, add rolling out-of-time backtests, expand proxy-discrimination stress tests, and add structured retrieval evaluation metrics (groundedness, citation coverage, and refusal precision).

## Model Validation & Documentation

- [Actuarial Lapse Model Governance Pipeline](docs/Actuarial%20Lapse%20Model%20Governance%20Pipeline.md) — End-to-end overview of the governance pipeline, artifacts, and review workflow.
- [Lapse Model Slice & Exposure-Weighted A/E Summary](docs/lapse_model_slices_ae.md) — Slice-level actual vs. predicted lapse rates and exposure-weighted A/E tables (`itm_bucket`, `duration_band`, and `age_band`) across `full_panel`, `train`, `val`, and `test` for `DynamicLapseGLM`, `MonotonicLGBM`, and `DynamicLapseCANN`, generated via `scripts/inspect_all_models_slices_trainset.py`.

## Validation & Governance Artifacts

Generated deterministically by `scripts/inspect_all_models_slices_trainset.py` and `scripts/generate_validation_report.py` (no embedded LLM runtime inside the repository):

- [Model Governance Sign-Off Summary](docs/model_governance_signoff.md) — Executive review of overall calibration, small-exposure caveats, `DynamicLapseGLM` vs. `MonotonicLGBM` vs. `DynamicLapseCANN` behavior, and sign-off conditions.
- [Slice Actual/Expected Markdown Report](docs/lapse_model_slices_ae.md) — Human-readable split overview and slice tables across `full_panel`, `train`, `val`, and `test`.
- [Slice Actual/Expected JSONL Records](docs/lapse_model_slices.jsonl) — Line-delimited JSON records per slice with exposure, credibility tiers, model deltas, and dynamically generated `governance_note` text for deterministic Python filtering or external RAG grounding.
- [JSONL Slice Records Schema & Retrieval Guide](docs/lapse_model_slices_jsonl_schema.md) — Field reference, credibility tier definitions, and retrieval usage for `docs/lapse_model_slices.jsonl`.
- [Formal Lapse Model Validation Report](docs/lapse_model_validation_report.md) — Dynamically populated report summarizing `A/E` ratios, model deltas, `low_credibility_watch` slices, and governance sign-off status from verified JSONL records.

### Deterministic Run -> Verify -> Query -> Report Workflow

Run these commands whenever input data, model seeds, or features change to regenerate artifacts, prevent numeric drift, query specific slices, and build the formal Markdown report:

```bash
# 1. Generate Markdown and JSONL slice artifacts
.venv/bin/python scripts/inspect_all_models_slices_trainset.py

# 2. Verify JSONL and Markdown slice records match without numeric drift
scripts/verify_slice_artifacts.py

# 3. Query filtered slice records (human-readable summary)
.venv/bin/python scripts/query_slice_records.py --split test --credibility-tier low_credibility_watch

# 4. Query filtered slice records as raw JSON lines (for external assistant grounding)
.venv/bin/python scripts/query_slice_records.py --split test --slice-dim duration_band --json

# 5. Generate formal Markdown validation report from verified JSONL records
.venv/bin/python scripts/generate_validation_report.py --signoff-status "Approved with Watch Items" --reviewer "Actuarial Model Governance"
```

### Handling `low_credibility_watch` Slices After Flagging

Slices tagged `low_credibility_watch` in `docs/lapse_model_slices.jsonl` and `docs/lapse_model_validation_report.md` act as **structured review and risk flags** rather than automatic assumption overrides or model weight adjustments.

#### Next Steps in Actuarial Review

1. **Triage Exposure, Split & Cross-Model Agreement**
   - Check slice exposure (`exp`), split (`train`, `val`, or `test`), and actual lapse rate (`lapse_indicator`) alongside `A/E` ratios across `DynamicLapseGLM`, `MonotonicLGBM`, and `DynamicLapseCANN`.
   - Distinguish small-sample variance from repeatable patterns—such as cross-model alignment or structural behavior in `dur_8_cliff` (`duration_band=dur_8_cliff`) and tree-smoothing shifts (`lgbm_minus_glm`).

2. **Choose an Actuarial Treatment (No Blind Override)**
   - **Monitor only:** Keep existing assumptions unchanged and re-evaluate in future experience runs or additional seeds when exposure is limited and noise dominates.
   - **Credibility blend or aggregate:** Blend thin slices toward a broader cohort, parent dimension, or simpler calibration baseline (such as a GLM or experience table) instead of applying raw cell-level overrides.
   - **Run targeted diagnostics:** Inspect feature definitions, cliff boundaries, or monotonicity constraints in a dedicated follow-up analysis when a watch slice shows consistent cross-model behavior.

3. **Log Decisions & Re-Sync Pipeline Artifacts**
   - Record whether each watch slice remains on watch, is blended/adjusted, or escalates to assumption governance in `docs/model_governance_signoff.md`.
   - Whenever data, features, credibility rules, or seeds change, re-run the `run -> verify -> query -> report` sequence so `docs/lapse_model_slices.jsonl`, `docs/lapse_model_slices_ae.md`, and `docs/lapse_model_validation_report.md` remain synchronized with zero numeric drift.

### `low_credibility_watch` Triage Checklist

- [ ] **Confirm pipeline verification first:** Verify `scripts/verify_slice_artifacts.py` passed (`exit code 0`, `tolerance=1e-06`) so every `A/E` ratio, exposure, and model delta matches `docs/lapse_model_slices.jsonl`.
- [ ] **Check exposure and split context:** Note slice exposure (`exp`), actual lapse rate (`lapse_indicator`), and whether the slice appears in `train`, `val`, or `test` (such as `test` `duration_band=dur_8_cliff` with `exp=1440.0` and `actual_rate=0.1688`).
- [ ] **Evaluate cross-model alignment:** Compare `A/E` across `DynamicLapseGLM`, `MonotonicLGBM`, and `DynamicLapseCANN`, and inspect `cann_minus_glm` and `lgbm_minus_glm` to see whether deviations are shared or driven by tree smoothing/monotonicity constraints.
- [ ] **Separate sampling noise from structural patterns:** Check whether the `A/E` move aligns with actuarial mechanics (e.g., surrender cliffs, moneyness buckets, or age bands) or looks like small-sample volatility across splits/seeds.
- [ ] **Select an explicit treatment (no blind override):**
  - **Monitor only:** Keep assumptions unchanged and re-check on future runs or additional seeds when exposure is thin and noise dominates.
  - **Credibility blend / aggregate:** Blend thin cells toward a broader cohort, parent slice, or simpler baseline model (such as a GLM or experience table) rather than setting a raw cell override.
  - **Targeted diagnostic:** Investigate feature engineering, cliff boundaries, or monotonicity constraints if a consistent cross-model pattern emerges.
- [ ] **Log the decision & re-sync if needed:** Record the disposition in `docs/model_governance_signoff.md` (and `docs/lapse_model_validation_report.md`), and re-run the `run -> verify -> query -> report` sequence if any data, feature, credibility threshold, or seed changes.

## Governance RAG & Deterministic Slice Routing (`src/rag/`)

The `src/rag/` layer adds grounded prose lookup over `data/corpus/` while keeping numerical slice diagnostics deterministic and auditable.

### Module Layout
* `src/rag/__init__.py`: Package exports for core contracts and entry points.
* `src/rag/contracts.py`: Defines `SourceChunk`, `Citation`, `RagResponse`, and `RouteKind` (`corpus_rag`, `deterministic_slice`, `refusal`).
* `src/rag/indexer.py`: Deterministically chunks markdown memos in `data/corpus/` (`asop56_naic_governance_notes.md`, `gmwb_lapse_and_rider_rules.md`) into `SourceChunk` items with SHA-256 `chunk_id` values and section metadata.
* `src/rag/retriever.py`: Performs deterministic lexical token-overlap scoring, builds `Citation` objects, and triggers explicit refusals when scores fall below `min_score`.
* `src/rag/router.py`: Separates numerical slice queries (`docs/lapse_model_slices.jsonl`) from prose corpus queries (`data/corpus/`), returning `refused=True` when no matching evidence exists.

### Determinism & Refusal Guardrails
* **No LLM or semantic guesswork in retrieval:** Scoring uses repeatable token overlap with deterministic tie-breaking rather than opaque or non-deterministic generation.
* **Numeric vs. prose separation:** Numerical slice questions route to structured records in `docs/lapse_model_slices.jsonl` (`route="deterministic_slice"`), while governance and rider-rule questions route to lexical retrieval over `data/corpus/` (`route="corpus_rag"`).
* **Explicit refusals:** If a query lacks supporting corpus passages or matches zero slice records, `RagResponse` returns `refused=True`, `route="refusal"`, and an empty citation/record set.

### CLI Usage
```bash
python -m scripts.query_governance_rag "How does ASOP 56 address model governance?"
python -m scripts.query_governance_rag "Show low_credibility_watch slices" --json

### Testing

Run the unit and CLI integration test suite from the repository root (`tests/conftest.py` adds the project root to `sys.path` automatically):

```bash
pytest -v

## Showcase & Non-Advisory Notice

This repository is a public portfolio demonstration of dynamic lapse modeling, `A/E` slice governance, and RAG-assisted assumption lookup. All tracked datasets and slices are synthetic (reproducible with `seed=42`), and the reference notes in `data/corpus/` summarize public governance concepts and general GMWB mechanics for demonstration only. Nothing here constitutes formal actuarial advice, pricing/reserving sign-off, legal guidance, or carrier policy terms. Licensed under the MIT License (`LICENSE`).
