# Model Governance Sign-Off Summary — Dynamic Lapse Validation

**Project:** `actuarial-ai-assumption-rag-cann-governance`  
**Artifacts:** `docs/lapse_model_slices_ae.md`, `docs/lapse_model_slices.jsonl`, `docs/model_governance_signoff.md`  
**Splits Evaluated:** `full_panel`, `train`, `val`, and `test` (zero overlap across disjoint splits)  
**Models Compared:** `DynamicLapseGLM` (baseline), `MonotonicLapseLGBM` (constrained), and `DynamicLapseCANN` (residual adjustment)  
**Slice Dimensions:** `itm_bucket`, `duration_band`, and `age_band`

---

## 1. Overall Calibration Status

* **Out-of-sample (`test`) aggregate alignment:** All three models maintain close overall alignment to actual exposure-weighted lapse rates on the `test` split (`0.991` for `DynamicLapseGLM`, `0.989` for `MonotonicLapseLGBM`, and `0.994` for `DynamicLapseCANN`).
* **Split integrity:** Data splits (`train`, `val`, and `test`) are disjoint (`0` overlap) and scored deterministically without embedded LLM runtimes inside the repository scripts.
* **Readiness assessment:** Aggregate calibration supports advancing the validation package for assumption governance review, contingent on accounting for small-exposure slices and model-specific smoothing behavior below.

---

## 2. Small-Exposure & Credibility Caveats

* **Holdout sampling noise:** Smaller holdout splits (`val` and `test`) have lower exposure per slice than `train` or `full_panel`, making slice-level Actual-to-Expected (`A/E`) ratios more sensitive to sampling variance.
* **Low-credibility watch items (`low_credibility_watch`):** Treat low-exposure slices—such as `dur_8_cliff` (`exposure = 1,440.0` on `test`), `under_55` (`1,793.0`), and `at_the_money` (`1,828.0`)—as watch items rather than standalone triggers for assumption overrides.
* **Prioritization rule:** Weight high-exposure slices (`out_of_the_money`, `deep_itm`, `age_65_74`, `age_55_64`) and cross-split consistency (`train` vs. `val` vs. `test`) ahead of isolated tail fluctuations.

---

## 3. Cross-Model Behavior (`GLM` vs. `CANN` vs. `LGBM`)

* **`DynamicLapseGLM` vs. `DynamicLapseCANN`:** `DynamicLapseCANN` stays tightly aligned with `DynamicLapseGLM` across splits (`0.994` vs. `0.991` on `test`), acting as a controlled residual adjustment over the baseline linear predictor without introducing broad calibration drift.
* **`MonotonicLapseLGBM` trade-offs:** Monotonic constraints and tree smoothing shift slice predictions relative to `GLM` and `CANN`—smoothing sharp duration-cliff behavior on `test` `dur_8_cliff` (`ae_lgbm = 1.121` vs. `ae_glm = 1.055` and `ae_cann = 1.070`) and producing higher predictions on `deep_itm` (`ae_lgbm = 0.830`).

---

## 4. Governance Sign-Off Conditions & Next Checks

* **Use-case suitability check:** Confirm whether `MonotonicLapseLGBM` smoothing around `dur_8_cliff` and `deep_itm` fits the intended downstream actuarial application or requires additional diagnostics across alternative seeds or larger sample panels.
* **Artifact synchronization:** Regenerate `docs/lapse_model_slices_ae.md` and `docs/lapse_model_slices.jsonl` via `scripts/inspect_all_models_slices_trainset.py` whenever the dataset, feature specification, or random seed changes, and review this sign-off note against the updated run outputs.

### Sign-Off Entry — `seed=42` End-to-End Verification (`2026-12-10`)

* **Status:** **Approved with Watch Items**
* **Artifacts Verified:** `48` slice records across `full_panel` (`n=100,000`), `train` (`n=70,000`), `val` (`n=15,000`), and `test` (`n=15,000`, `0` overlap) across `itm_bucket`, `duration_band`, and `age_band`; `scripts/verify_slice_artifacts.py` passed (`tolerance=1e-06`), and `docs/lapse_model_validation_report.md` was generated from the verified JSONL records.
* **Aggregate Calibration Summary:**
  * `full_panel` (`actual_rate=0.0864`): `A/E` `GLM=0.996`, `LGBM=0.994`, `CANN=0.999`
  * `train` (`actual_rate=0.0867`): `A/E` `GLM=1.000`, `LGBM=0.998`, `CANN=1.003`
  * `val` (`actual_rate=0.0858`): `A/E` `GLM=0.982`, `LGBM=0.981`, `CANN=0.985`
  * `test` (`actual_rate=0.0857`): `A/E` `GLM=0.991`, `LGBM=0.989`, `CANN=0.994`
* **Test `low_credibility_watch` Slices (Monitor Only — Do Not Override Assumptions on Watch Exposure Alone):**
  * `itm_bucket=at_the_money` (`exp=1828.0`): `A/E` `GLM=1.097`, `LGBM=1.142`, `CANN=1.101`
  * `duration_band=dur_1_3` (`exp=1888.0`): `A/E` `GLM=1.059`, `LGBM=1.011`, `CANN=1.054`
  * `duration_band=dur_8_cliff` (`exp=1440.0`, `actual_rate=0.1688`): `A/E` `GLM=1.055`, `LGBM=1.121`, `CANN=1.070` (CANN slightly below GLM relative to actuals; monotonic LGBM smoothed lower)
  * `age_band=under_55` (`exp=1793.0`): `A/E` `GLM=1.097`, `LGBM=1.032`, `CANN=1.103`
* **Governance Condition:** Keep `DynamicLapseCANN` / `DynamicLapseGLM` as baseline reference points, treat `low_credibility_watch` slices cautiously due to smaller slice exposure, and re-run the `run -> verify -> query -> report` sequence after any data, feature, or seed updates.