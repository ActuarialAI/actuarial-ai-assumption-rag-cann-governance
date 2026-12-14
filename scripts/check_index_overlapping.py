
import pandas as pd
from scripts.compare_models_ae import _split_panel
from src.data.synthetic_panel import generate_synthetic_panel
from src.features.lapse_features import build_lapse_features

raw_df = generate_synthetic_panel().reset_index(drop=True)
panel_df, _ = build_lapse_features(raw_df, include_spec=True)
panel_df = panel_df.reset_index(drop=True)
train_df, val_df, test_df = _split_panel(panel_df, seed=42)
print('Sizes:', len(train_df), len(val_df), len(test_df), 'Total:', len(train_df)+len(val_df)+len(test_df))
print('Overlap train & test indices:', len(set(train_df.index) & set(test_df.index)))
print('Test actual mean:', test_df['lapse_indicator'].mean().round(4))
