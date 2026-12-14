# ASOP 56 & NAIC AI Governance Notes — Variable Annuity Dynamic Lapse

> **Scope & Demonstration Notice:** These notes summarize synthetic governance guidance for the `actuarial-ai-assumption-rag-cann-governance` repository. They are designed for methodological demonstration and RAG grounding, not as formal legal advice or actuarial sign-off on real insurer liabilities.

---

## 1. Purpose & Intended Use

This memo establishes practical model risk management (MRM) and governance reference points for dynamic lapse modeling across `DynamicLapseGLM`, `MonotonicLGBM`, and `DynamicLapseCANN` (alongside local-weight challenger concepts such as `LocalGLMnet`).

* **Intended purpose:** Support assumption review, challenger model comparison, slice-level Actual-to-Expected (`A/E`) diagnostics, and controlled RAG-assisted lookup over model documentation without letting unverified text generation alter numerical outputs.
* **Intended users:** Actuarial assumption teams, model validators, governance reviewers, and technical developers maintaining the pipeline.
* **Synthetic scope:** All panel figures, credibility flags, and memos in this repository represent synthetic demonstration data rather than carrier in-force experience.

---

## 2. ASOP No. 56 (Modeling) Alignment

Actuarial Standard of Practice (ASOP) No. 56 guides actuaries when designing, developing, selecting, modifying, using, reviewing, or evaluating models. Key governance expectations mapped to this workflow include:

1. **Intended Purpose & Model Structure (ASOP 56 §3.1):** Confirm that model structure, granularity, and complexity fit the decision at hand—capturing material policyholder behavior (such as moneyness/in-the-moneyness, surrender cliffs, duration bands, and interest-rate spread) while managing overfitting risk.
2. **Understanding the Model & Limitations (ASOP 56 §3.2):** Document how baseline and challenger models behave, where dependencies or non-linearities arise, and where known limitations exist (e.g., thin exposure in specific slices or synthetic data simplifications).
3. **Reliance on Data, Models & Experts (ASOP 56 §§3.3–3.5):** Track provenance of inputs, splits, and external or upstream components, and state reliance boundaries clearly.
4. **Model Risk Evaluation & Mitigation (ASOP 56 §3.6):** Perform testing, holdout/slice output validation, independent review, governance controls, and safeguards against misuse or misinterpretation—including reproducible runs (`seed=42`), change management, and periodic review.
5. **Documentation & Disclosures (ASOP 56 §3.7):** Maintain clear, contemporaneous documentation so a reviewer can trace methodology, assumptions, validation checks, and limitations.

---

## 3. NAIC Model Bulletin & AI Governance Principles

The NAIC *Model Bulletin: Use of Artificial Intelligence Systems by Insurers* (and related NAIC AI principles) underscores that insurers remain accountable for compliance, consumer protection, and sound governance regardless of whether tools use traditional statistical methods, machine learning, or AI assistants.

* **Governance & Accountability:** Maintain clear ownership, human oversight, and documented review/sign-off (`Approved with Watch Items` or formal disposition) before relying on model or AI-assisted outputs.
* **Transparency & Explainability:** Pair flexible challengers (such as `MonotonicLGBM` or `DynamicLapseCANN`) with interpretable baselines (`DynamicLapseGLM`), slice `A/E` tables, pairwise model deltas (`cann_minus_glm`, `lgbm_minus_glm`, `lgbm_minus_cann`), and explainability/sensitivity checks.
* **Fairness, Proxy Awareness & Drift Monitoring:** Screen features and slices for unintended proxy behavior, out-of-time or split drift, and calibration shifts over time rather than treating aggregate accuracy as sufficient.
* **Data & System Controls:** Enforce reproducible seeds, schema validation, drift tolerances (`1e-06` between canonical JSONL and Markdown slice tables), and strict separation between deterministic math and generative text.

---

## 4. Handling `low_credibility_watch` Slices & Artifacts

Slices marked `low_credibility_watch` in `docs/lapse_model_slices.jsonl` and `docs/lapse_model_validation_report.md` serve as **structured review flags**, not automatic overrides:

* **Verify first:** Confirm `scripts/verify_slice_artifacts.py` passes so canonical JSONL records (`docs/lapse_model_slices.jsonl`), Markdown slice tables (`docs/lapse_model_slices_ae.md`), and validation reports (`docs/lapse_model_validation_report.md`) remain synchronized.
* **Assess context & cross-model behavior:** Review exposure, split (`train`, `val`, `test`), actual lapse rate, `A/E` across models, and pairwise deltas (such as evaluating behavior in `duration_band=dur_8_cliff`).
* **Apply a disciplined disposition:** Choose **monitor only** (when thin exposure and noise dominate), **credibility blend / aggregate** toward a broader cohort or simpler calibration baseline (rather than applying an ungrounded raw cell override), or **targeted diagnostic** (when a repeatable structural or constraint effect appears).
* **Log & re-run on change:** Record decisions in `docs/model_governance_signoff.md` and re-run the `run -> verify -> query -> report` sequence whenever data, features, credibility thresholds, or seeds change.

---

## 5. RAG Grounding & Refusal Rules

When a RAG assistant or Q&A workflow queries local governance and actuarial documents:

1. **Ground in retrieved passages:** Answer using verified excerpts from corpus memos and canonical artifacts rather than guessing unstated repository rules or inventing numbers.
2. **Cite sources:** Reference the specific document or record source supporting each governance or modeling point.
3. **Refuse when evidence is missing:** If retrieved context does not answer the question or lacks sufficient grounding, explicitly state what is missing or refuse rather than fabricating policy rules, metrics, or sign-off decisions.