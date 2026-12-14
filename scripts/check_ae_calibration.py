
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features
from src.actuarial.math_router import compute_ae_summary, compute_grouped_ae
from src.models.glm_model import DynamicLapseGLM, DEFAULT_GLM_FEATURES
from src.models.lgbm_model import MonotonicLapseLGBM
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

raw_df = generate_synthetic_panel()
df, spec = build_lapse_features(raw_df, include_spec=True)

glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(df)
lgbm = MonotonicLapseLGBM.from_feature_spec(spec).fit(df)

df['glm_pred'] = glm.predict_proba(df)
df['lgbm_pred'] = lgbm.predict_proba(df)

print('=== Overall A/E (GLM) ===')
print(compute_ae_summary(df['lapse_indicator'], df['glm_pred'], df['exposure']))

print('\n=== Overall A/E (Monotonic LightGBM) ===')
print(compute_ae_summary(df['lapse_indicator'], df['lgbm_pred'], df['exposure']))

print('\n=== Grouped A/E by itm_bucket (Monotonic LightGBM) ===')
print(compute_grouped_ae(df, group_col='itm_bucket', pred_rate_col='lgbm_pred').round(4))