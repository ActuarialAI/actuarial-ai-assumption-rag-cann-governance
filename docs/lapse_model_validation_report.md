# Actuarial Lapse Model Validation Report

* **Project:** `actuarial-ai-assumption-rag-cann-governance`
* **Source Artifact:** `docs/lapse_model_slices.jsonl`
* **Seed(s):** `42`
* **Splits Included:** `full_panel, test, train, val`
* **Total Slice Records:** `48` (High credibility: `26`, Low credibility watch: `13`)
* **Verification Status:** `Confirmed via scripts/verify_slice_artifacts.py`
* **Generated Date:** `2026-12-12`

---

## 1. Executive Summary & Governance Sign-Off Status

* **Sign-Off Status:** **Approved with Watch Items**
* **CANN vs. GLM Alignment:** Across `48` records, maximum `|cann_minus_glm|` is `0.015`.
* **LGBM vs. GLM Spread:** `lgbm_minus_glm` spans `-0.098` to `+0.066` across reviewed slices.
* **Watchlist Exposure Caveat:** `13` record(s) carry `credibility_tier == "low_credibility_watch"` and require cautious interpretation due to smaller exposure.

---

## 2. Actual-to-Expected (`A/E`) Summary by Slice

| Split | Slice Dimension | Slice Value | Exposure | Credibility Tier | Actual Rate | A/E GLM | A/E LGBM | A/E CANN | CANN - GLM | LGBM - GLM |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| full_panel | itm_bucket | at_the_money | 12433.0 | medium | 0.0947 | 0.981 | 1.024 | 0.985 | +0.004 | +0.043 |
| full_panel | itm_bucket | deep_itm | 31811.0 | high | 0.0399 | 1.005 | 0.912 | 1.004 | -0.001 | -0.093 |
| full_panel | itm_bucket | mild_itm | 17118.0 | medium | 0.0764 | 0.983 | 0.962 | 0.985 | +0.002 | -0.021 |
| full_panel | itm_bucket | out_of_the_money | 38638.0 | high | 0.1265 | 1.001 | 1.020 | 1.005 | +0.004 | +0.019 |
| full_panel | duration_band | dur_1_3 | 11857.0 | low_credibility_watch | 0.0649 | 1.038 | 0.989 | 1.033 | -0.005 | -0.049 |
| full_panel | duration_band | dur_4_7_sc | 37957.0 | high | 0.0686 | 0.997 | 0.965 | 0.994 | -0.003 | -0.032 |
| full_panel | duration_band | dur_8_cliff | 10053.0 | low_credibility_watch | 0.1567 | 0.981 | 1.039 | 0.994 | +0.013 | +0.058 |
| full_panel | duration_band | dur_9_plus | 40133.0 | high | 0.0920 | 0.994 | 0.999 | 0.998 | +0.004 | +0.005 |
| full_panel | age_band | age_55_64 | 31657.0 | high | 0.0788 | 0.985 | 0.981 | 0.992 | +0.007 | -0.004 |
| full_panel | age_band | age_65_74 | 32397.0 | high | 0.0910 | 1.023 | 1.007 | 1.025 | +0.002 | -0.016 |
| full_panel | age_band | age_75_plus | 23818.0 | high | 0.0999 | 0.963 | 1.000 | 0.963 | +0.000 | +0.037 |
| full_panel | age_band | under_55 | 12128.0 | medium | 0.0675 | 1.034 | 0.975 | 1.039 | +0.005 | -0.059 |
| train | itm_bucket | at_the_money | 8659.0 | medium | 0.0914 | 0.947 | 0.989 | 0.951 | +0.004 | +0.042 |
| train | itm_bucket | deep_itm | 22397.0 | high | 0.0405 | 1.018 | 0.925 | 1.017 | -0.001 | -0.093 |
| train | itm_bucket | mild_itm | 11933.0 | medium | 0.0784 | 1.011 | 0.989 | 1.013 | +0.002 | -0.022 |
| train | itm_bucket | out_of_the_money | 27011.0 | high | 0.1271 | 1.005 | 1.025 | 1.010 | +0.005 | +0.020 |
| train | duration_band | dur_1_3 | 8253.0 | low_credibility_watch | 0.0635 | 1.016 | 0.968 | 1.011 | -0.005 | -0.048 |
| train | duration_band | dur_4_7_sc | 26512.0 | high | 0.0686 | 0.996 | 0.964 | 0.993 | -0.003 | -0.032 |
| train | duration_band | dur_8_cliff | 7048.0 | low_credibility_watch | 0.1575 | 0.987 | 1.045 | 1.000 | +0.013 | +0.058 |
| train | duration_band | dur_9_plus | 28187.0 | high | 0.0928 | 1.006 | 1.011 | 1.010 | +0.004 | +0.005 |
| train | age_band | age_55_64 | 22144.0 | high | 0.0781 | 0.979 | 0.974 | 0.985 | +0.006 | -0.005 |
| train | age_band | age_65_74 | 22678.0 | high | 0.0934 | 1.049 | 1.033 | 1.051 | +0.002 | -0.016 |
| train | age_band | age_75_plus | 16761.0 | high | 0.1002 | 0.971 | 1.008 | 0.971 | +0.000 | +0.037 |
| train | age_band | under_55 | 8417.0 | low_credibility_watch | 0.0642 | 0.980 | 0.925 | 0.985 | +0.005 | -0.055 |
| val | itm_bucket | at_the_money | 1946.0 | low_credibility_watch | 0.0992 | 1.025 | 1.067 | 1.028 | +0.003 | +0.042 |
| val | itm_bucket | deep_itm | 4679.0 | high | 0.0406 | 1.033 | 0.935 | 1.033 | +0.000 | -0.098 |
| val | itm_bucket | mild_itm | 2576.0 | medium | 0.0672 | 0.863 | 0.845 | 0.865 | +0.002 | -0.018 |
| val | itm_bucket | out_of_the_money | 5799.0 | high | 0.1261 | 0.991 | 1.011 | 0.996 | +0.005 | +0.020 |
| val | duration_band | dur_1_3 | 1716.0 | low_credibility_watch | 0.0699 | 1.120 | 1.067 | 1.116 | -0.004 | -0.053 |
| val | duration_band | dur_4_7_sc | 5721.0 | high | 0.0696 | 1.016 | 0.982 | 1.014 | -0.002 | -0.034 |
| val | duration_band | dur_8_cliff | 1565.0 | low_credibility_watch | 0.1419 | 0.884 | 0.939 | 0.897 | +0.013 | +0.055 |
| val | duration_band | dur_9_plus | 5998.0 | high | 0.0912 | 0.976 | 0.980 | 0.980 | +0.004 | +0.004 |
| val | age_band | age_55_64 | 4813.0 | high | 0.0819 | 1.011 | 1.006 | 1.018 | +0.007 | -0.005 |
| val | age_band | age_65_74 | 4784.0 | high | 0.0836 | 0.944 | 0.930 | 0.946 | +0.002 | -0.014 |
| val | age_band | age_75_plus | 3485.0 | medium | 0.0976 | 0.918 | 0.954 | 0.918 | +0.000 | +0.036 |
| val | age_band | under_55 | 1918.0 | low_credibility_watch | 0.0798 | 1.208 | 1.143 | 1.216 | +0.008 | -0.065 |
| test | itm_bucket | at_the_money | 1828.0 | low_credibility_watch | 0.1056 | 1.097 | 1.142 | 1.101 | +0.004 | +0.045 |
| test | itm_bucket | deep_itm | 4735.0 | high | 0.0361 | 0.915 | 0.830 | 0.915 | +0.000 | -0.085 |
| test | itm_bucket | mild_itm | 2609.0 | medium | 0.0759 | 0.978 | 0.958 | 0.980 | +0.002 | -0.020 |
| test | itm_bucket | out_of_the_money | 5828.0 | high | 0.1242 | 0.988 | 1.008 | 0.992 | +0.004 | +0.020 |
| test | duration_band | dur_1_3 | 1888.0 | low_credibility_watch | 0.0667 | 1.059 | 1.011 | 1.054 | -0.005 | -0.048 |
| test | duration_band | dur_4_7_sc | 5724.0 | high | 0.0678 | 0.982 | 0.952 | 0.980 | -0.002 | -0.030 |
| test | duration_band | dur_8_cliff | 1440.0 | low_credibility_watch | 0.1688 | 1.055 | 1.121 | 1.070 | +0.015 | +0.066 |
| test | duration_band | dur_9_plus | 5948.0 | high | 0.0889 | 0.955 | 0.961 | 0.959 | +0.004 | +0.006 |
| test | age_band | age_55_64 | 4700.0 | high | 0.0787 | 0.990 | 0.986 | 0.996 | +0.006 | -0.004 |
| test | age_band | age_65_74 | 4935.0 | high | 0.0871 | 0.977 | 0.964 | 0.980 | +0.003 | -0.013 |
| test | age_band | age_75_plus | 3572.0 | medium | 0.1008 | 0.974 | 1.010 | 0.974 | +0.000 | +0.036 |
| test | age_band | under_55 | 1793.0 | low_credibility_watch | 0.0703 | 1.097 | 1.032 | 1.103 | +0.006 | -0.065 |

---

## 3. Low-Credibility Watch Slices (`low_credibility_watch`)

| Split | Slice Dimension | Slice Value | Exposure | A/E (GLM / LGBM / CANN) | Governance Note |
| :--- | :--- | :--- | ---: | :--- | :--- |
| full_panel | duration_band | dur_1_3 | 11857.0 | 1.038 / 0.989 / 1.033 | In full_panel for duration_band=dur_1_3 (exposure=11857.0, tier=low_credibility_watch), A/E ratios are GLM=1.038, LGBM=0.989, CANN=1.033. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| full_panel | duration_band | dur_8_cliff | 10053.0 | 0.981 / 1.039 / 0.994 | In full_panel for duration_band=dur_8_cliff (exposure=10053.0, tier=low_credibility_watch), A/E ratios are GLM=0.981, LGBM=1.039, CANN=0.994. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| train | duration_band | dur_1_3 | 8253.0 | 1.016 / 0.968 / 1.011 | In train for duration_band=dur_1_3 (exposure=8253.0, tier=low_credibility_watch), A/E ratios are GLM=1.016, LGBM=0.968, CANN=1.011. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| train | duration_band | dur_8_cliff | 7048.0 | 0.987 / 1.045 / 1.000 | In train for duration_band=dur_8_cliff (exposure=7048.0, tier=low_credibility_watch), A/E ratios are GLM=0.987, LGBM=1.045, CANN=1.000. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| train | age_band | under_55 | 8417.0 | 0.980 / 0.925 / 0.985 | In train for age_band=under_55 (exposure=8417.0, tier=low_credibility_watch), A/E ratios are GLM=0.980, LGBM=0.925, CANN=0.985. CANN remains closely aligned with GLM. Monotonic LGBM yields higher predicted rates than CANN/GLM (lower A/E). Treat deviations cautiously due to smaller slice exposure. |
| val | itm_bucket | at_the_money | 1946.0 | 1.025 / 1.067 / 1.028 | In val for itm_bucket=at_the_money (exposure=1946.0, tier=low_credibility_watch), A/E ratios are GLM=1.025, LGBM=1.067, CANN=1.028. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| val | duration_band | dur_1_3 | 1716.0 | 1.120 / 1.067 / 1.116 | In val for duration_band=dur_1_3 (exposure=1716.0, tier=low_credibility_watch), A/E ratios are GLM=1.120, LGBM=1.067, CANN=1.116. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| val | duration_band | dur_8_cliff | 1565.0 | 0.884 / 0.939 / 0.897 | In val for duration_band=dur_8_cliff (exposure=1565.0, tier=low_credibility_watch), A/E ratios are GLM=0.884, LGBM=0.939, CANN=0.897. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| val | age_band | under_55 | 1918.0 | 1.208 / 1.143 / 1.216 | In val for age_band=under_55 (exposure=1918.0, tier=low_credibility_watch), A/E ratios are GLM=1.208, LGBM=1.143, CANN=1.216. CANN remains closely aligned with GLM. Monotonic LGBM yields higher predicted rates than CANN/GLM (lower A/E). Treat deviations cautiously due to smaller slice exposure. |
| test | itm_bucket | at_the_money | 1828.0 | 1.097 / 1.142 / 1.101 | In test for itm_bucket=at_the_money (exposure=1828.0, tier=low_credibility_watch), A/E ratios are GLM=1.097, LGBM=1.142, CANN=1.101. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| test | duration_band | dur_1_3 | 1888.0 | 1.059 / 1.011 / 1.054 | In test for duration_band=dur_1_3 (exposure=1888.0, tier=low_credibility_watch), A/E ratios are GLM=1.059, LGBM=1.011, CANN=1.054. CANN remains closely aligned with GLM. Treat deviations cautiously due to smaller slice exposure. |
| test | duration_band | dur_8_cliff | 1440.0 | 1.055 / 1.121 / 1.070 | In test for duration_band=dur_8_cliff (exposure=1440.0, tier=low_credibility_watch), A/E ratios are GLM=1.055, LGBM=1.121, CANN=1.070. CANN runs slightly below GLM prediction levels relative to actuals. Monotonic LGBM yields lower predicted rates than CANN/GLM (higher A/E), consistent with smoothing. Treat deviations cautiously due to smaller slice exposure. |
| test | age_band | under_55 | 1793.0 | 1.097 / 1.032 / 1.103 | In test for age_band=under_55 (exposure=1793.0, tier=low_credibility_watch), A/E ratios are GLM=1.097, LGBM=1.032, CANN=1.103. CANN remains closely aligned with GLM. Monotonic LGBM yields higher predicted rates than CANN/GLM (lower A/E). Treat deviations cautiously due to smaller slice exposure. |

---

## 4. Governance Sign-Off Record

* **Reviewer:** Actuarial Model Governance
* **Status:** Approved with Watch Items
* **Date:** `2026-12-12`
* **Notes:** Treat `low_credibility_watch` slices as watch items rather than standalone overrides for lapse assumptions.
