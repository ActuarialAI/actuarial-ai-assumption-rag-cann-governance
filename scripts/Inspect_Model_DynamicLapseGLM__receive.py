
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features
from src.models.glm_model import DEFAULT_GLM_FEATURES, DynamicLapseGLM

raw_df = generate_synthetic_panel().reset_index(drop=True)
panel_df, spec = build_lapse_features(raw_df, include_spec=True)

print('All panel columns:', list(panel_df.columns))
print('DEFAULT_GLM_FEATURES:', DEFAULT_GLM_FEATURES)
print('spec.feature_cols:', getattr(spec, 'feature_cols', None))
print('monotone_constraints:', getattr(spec, 'monotone_constraints', getattr(spec, 'monotonic_cst', None)))

glm = DynamicLapseGLM(DEFAULT_GLM_FEATURES).fit(panel_df)
panel_df = panel_df.assign(pred_glm=glm.predict_proba(panel_df))
print('\nGLM mean predicted rate by itm_bucket:')
print(panel_df.groupby('itm_bucket', observed=False)['pred_glm'].mean().round(4))
print('\nGLM mean predicted rate by duration_band:')
print(panel_df.groupby('duration_band', observed=False)['pred_glm'].mean().round(4))