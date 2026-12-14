# GMWB Lapse & Rider Mechanics — Reference Notes

> **Scope & Demonstration Notice:** These notes summarize synthetic product and behavioral modeling rules for the `actuarial-ai-assumption-rag-cann-governance` repository. They are written for methodological demonstration and local RAG grounding, not as carrier policy contracts or formal actuarial assumption sign-off.

---

## 1. Purpose & Scope

This reference memo outlines how Guaranteed Minimum Withdrawal Benefit (GMWB) features, surrender schedules, and policyholder economics interact with dynamic lapse modeling across `DynamicLapseGLM`, `MonotonicLGBM`, and `DynamicLapseCANN`.

* **Intended use:** Provide domain context for interpreting slice Actual-to-Expected (`A/E`) diagnostics, moneyness (`itm_bucket`) and duration (`duration_band`) behavior, and `low_credibility_watch` review notes.
* **Modeling scope:** Policy-year annuity panel observations across `full_panel`, `train`, `val`, and `test` splits, including synthetic indicators for moneyness/in-the-moneyness (ITM) excess, surrender periods, duration cliffs, and interest-rate spread.

---

## 2. Core GMWB & Policyholder Lapse Drivers

Policyholder lapse behavior in variable annuities with GMWB riders reflects both economic incentives and contract mechanics:

1. **Moneyness / ITM Excess (`itm_bucket`):** Compares guaranteed benefit value or withdrawal base against current account value. Deep in-the-money (ITM) policies—where account value has fallen relative to the guaranteed floor—typically exhibit lower lapse rates because surrendering forfeits valuable guarantees, whereas out-of-the-money or less-protected policies may show higher sensitivity to market and rate conditions.
2. **Surrender Charge Schedules & Duration Cliffs (`duration_band`, e.g., `dur_8_cliff`):** Surrender charges step down or expire at defined contract durations, creating sharp behavioral shifts ("duration cliffs") when surrender penalties drop or vanish.
3. **Interest-Rate Spread & Alternative Yield:** Differences between credited/guaranteed rates or policy economics and prevailing market yields influence whether policyholders stay in-force, exercise rider features, or surrender.
4. **Age & Cohort Structure (`age_band`):** Policyholder age bands capture differences in withdrawal readiness, retirement timing, and rider utilization dynamics.

---

## 3. Challenger & Governance Interpretation Notes

* **Baseline vs. non-linear challengers:** `DynamicLapseGLM` establishes a transparent log-odds/log-rate baseline with exposure offset, while `MonotonicLGBM` and `DynamicLapseCANN` capture non-linearities and interaction effects around moneyness thresholds, rate spreads, and duration boundaries.
* **Monotonicity & residual discipline:** Domain-aligned monotonicity constraints prevent counter-intuitive directional flips across key drivers, while CANN residual checks and credibility flags (`low_credibility_watch`) prevent over-interpreting thin or volatile slices.
* **No automatic cell overrides:** Thin slices or cliff buckets flagged for watch require structured review (`monitor only`, `credibility blend / aggregate`, or `targeted diagnostic`) and full `run -> verify -> query -> report` artifact re-verification when assumptions or features change.

---

## 4. RAG Grounding Boundaries

* **Cite source memos:** When answering questions about GMWB mechanics or lapse drivers, cite `gmwb_lapse_and_rider_rules.md` and distinguish general domain mechanics from verified numbers in `docs/lapse_model_slices.jsonl` or `docs/lapse_model_validation_report.md`.
* **Refuse when unstated:** If a query asks for specific carrier rider terms, contract forms, or numerical results not present in the retrieved corpus or verified artifacts, state that the information is not available in the local context rather than guessing.