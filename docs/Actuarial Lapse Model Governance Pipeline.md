# Actuarial Lapse Model Governance Pipeline — Logical Project Walkthrough

* **Project:** `actuarial-ai-assumption-rag-cann-governance`
* **Validation Anchor:** `seed=42`
* **Models Evaluated:** `DynamicLapseGLM` (`glm`), `MonotonicLapseLGBM` (`lgbm`), `DynamicLapseCANN` (`cann`)
* **Splits Covered:** `full_panel` (`n=100,000`), `train` (`n=70,000`), `val` (`n=15,000`), `test` (`n=15,000`, `0` overlap)
* **Slice Dimensions:** `itm_bucket`, `duration_band`, `age_band` (`48` total slice records)

---

## Phase 1: Establish Deterministic Slice Generation & Drift Guardrails

1. **Generate Deterministic Slice Artifacts (`scripts/inspect_all_models_slices_trainset.py`)**
   * Compute model predictions, exposure-weighted Actual-to-Expected (`A/E`) ratios, pairwise model deltas (`cann_minus_glm`, `lgbm_minus_cann`, `lgbm_minus_glm`), credibility tiers (`high`, `medium`, `low_credibility_watch`), and `governance_note` text without any embedded LLM runtime.
   * Write machine-readable records to `docs/lapse_model_slices.jsonl` and human-readable slice tables to `docs/lapse_model_slices_ae.md`.

2. **Prevent Numeric Drift (`scripts/verify_slice_artifacts.py`)**
   * Validate schema structure, credibility tiers, and numeric consistency between `docs/lapse_model_slices.jsonl` and `docs/lapse_model_slices_ae.md` within tolerance (`1e-06`).
   * Exit with status `0` only when artifacts match cleanly, blocking downstream steps if numeric drift or stale data is detected.

3. **Enable Deterministic Slice Retrieval (`scripts/query_slice_records.py`)**
   * Filter verified JSONL records by `--split`, `--slice-dim`, or `--credibility-tier`.
   * Support both human-readable terminal summaries and `--json` output for external AI assistant grounding.

---

## Phase 2: Wire Artifacts & Workflow into `README.md`

4. **Document the Governance Artifact Suite**
   * Link `docs/model_governance_signoff.md`, `docs/lapse_model_slices_ae.md`, `docs/lapse_model_slices.jsonl`, `docs/lapse_model_slices_jsonl_schema.md`, and `docs/lapse_model_validation_report.md` in `README.md`.

5. **Standardize the Chained CLI Sequence (`&&`)**
   * Chain `inspect_all_models_slices_trainset.py`, `verify_slice_artifacts.py`, and `query_slice_records.py` with `&&` so stale or unverified records cannot be queried after data, feature, or seed changes.

---

## Phase 3: Conduct Grounded Assumption Review Sessions

6. **Extract Exact Slice Evidence via `--json`**
   * Query targeted records (such as `--split test --credibility-tier low_credibility_watch --json`) rather than pasting full files or relying on unverified memory.

7. **Apply Grounding Rules & Credibility Tiers**
   * Treat the JSONL records and `docs/model_governance_signoff.md` as the sole numerical source of truth.
   * Track `DynamicLapseCANN` alignment with `DynamicLapseGLM`, inspect `MonotonicLapseLGBM` monotonicity/smoothing shifts (such as `deep_itm` and `dur_8_cliff`), and flag `low_credibility_watch` slices as watch items due to smaller exposure rather than standalone assumption overrides.

---

## Phase 4: Automate Formal Markdown Validation Reporting

8. **Build `scripts/generate_validation_report.py`**
   * Read `docs/lapse_model_slices.jsonl` (with optional `--split`, `--slice-dim`, and `--credibility-tier` filters) and dynamically populate a Markdown validation report (`docs/lapse_model_validation_report.md`) including executive metrics, full slice `A/E` and delta tables, `low_credibility_watch` disclosures, and governance sign-off metadata.
   * Integrate report generation into the `README.md` workflow immediately after verification (`run -> verify -> query -> report`).

---

## Phase 5: Final End-to-End Execution & Governance Sign-Off

9. **Run Full End-to-End Verification (`seed=42`)**
   * Execute the chained command across `inspect_all_models_slices_trainset.py`, `verify_slice_artifacts.py`, `query_slice_records.py`, and `generate_validation_report.py`.
   * Confirm all `48` records pass verification (`tolerance=1e-06`), inspect `test` `low_credibility_watch` slices (`itm_bucket=at_the_money`, `duration_band=dur_1_3`, `duration_band=dur_8_cliff`, `age_band=under_55`), and verify `docs/lapse_model_validation_report.md` is written cleanly.

10. **Record Formal Sign-Off in `docs/model_governance_signoff.md`**
    * Append the dated verification sign-off entry (`Approved with Watch Items`) capturing aggregate `A/E` calibration (`full_panel`, `train`, `val`, `test`), `low_credibility_watch` caveats, and re-run conditions for future data, feature, or seed updates.