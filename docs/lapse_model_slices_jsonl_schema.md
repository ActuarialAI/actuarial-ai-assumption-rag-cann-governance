# JSONL Slice Records Schema & Retrieval Guide (`docs/lapse_model_slices.jsonl`)

**Artifact:** `docs/lapse_model_slices.jsonl`  
**Generator:** `scripts/inspect_all_models_slices_trainset.py`  
**Purpose:** Deterministic, machine-readable slice-level Actual-to-Expected (`A/E`) and model-comparison evidence for plain-Python filtering or external LLM/RAG grounding without embedded LLM runtimes inside the repository.

---

## 1. JSON Object Structure

Each line in `docs/lapse_model_slices.jsonl` is a single self-contained JSON object representing one `split` × `slice_dim` × `slice_value` row:

```json
{
  "record_id": "lapse_ae_seed42_test_duration_band_dur_8_cliff",
  "project": "actuarial-ai-assumption-rag-cann-governance",
  "seed": 42,
  "split": "test",
  "slice_dim": "duration_band",
  "slice_value": "dur_8_cliff",
  "exposure": 1440.0,
  "credibility_tier": "low_credibility_watch",
  "actual_rate": 0.1688,
  "pred_rates": {
    "glm": 0.1599,
    "lgbm": 0.1506,
    "cann": 0.1578
  },
  "ae_ratios": {
    "glm": 1.055,
    "lgbm": 1.121,
    "cann": 1.07
  },
  "model_deltas": {
    "cann_minus_glm": 0.015,
    "lgbm_minus_cann": 0.051,
    "lgbm_minus_glm": 0.066
  },
  "governance_note": "In test for duration_band=dur_8_cliff (exposure=1440.0, tier=low_credibility_watch), A/E ratios are GLM=1.055, LGBM=1.121, CANN=1.070. CANN remains closely aligned with GLM. Monotonic LGBM yields lower predicted rates than CANN/GLM (higher A/E), consistent with smoothing. Treat deviations cautiously due to smaller slice exposure."
}