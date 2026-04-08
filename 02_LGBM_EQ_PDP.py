import lightgbm as lgb
import pandas as pd
import numpy as np
import shap
import os
import joblib
import matplotlib.pyplot as plt
import gc

# =========================
# 1. 路径设置（需要修改）
# =========================
MODEL_PATH = 'Model_path'
DATA_PATH  = 'Data_path'
DATA_FILE  = 'Data_path'   # ← 修改

SAVE_PATH  = 'Save_path'
os.makedirs(SAVE_PATH, exist_ok=True)


print("Loading model...")
model = joblib.load(MODEL_PATH)

print("Loading data...")
data = pd.read_csv(os.path.join(DATA_PATH, DATA_FILE))


data['time_code'] = data['year'] - data['eq_year']
data['time_code'] = data['time_code'].apply(lambda x: 0 if x < 0 else x)


features = [
    'MMI',
    'time_code',
    'P',
    'T',
    'R',
    'ST',
    'SOM',
    'GC',
    'SLP',
    'ELV'
]

X_all = data[features]


def get_pdp_line(X_sample, model, feature_name):
    fig, ax = plt.subplots()

    shap.partial_dependence_plot(
        feature_name,
        model.predict,
        X_sample,
        ice=False,
        model_expected_value=False,
        feature_expected_value=False,
        ax=ax,
        show=False,
        hist=False,
    )

    line = ax.get_lines()[0]

    x_data = line.get_xdata()
    y_data = line.get_ydata()

    plt.close(fig)

    return x_data, y_data


print("Calculating PDP for MMI...")

results_df = pd.DataFrame()

N_ITER = 100
SAMPLE_SIZE = 500000

for i in range(N_ITER):
    print(f"Iteration {i+1}/{N_ITER}")

    X_sample = X_all.sample(SAMPLE_SIZE, replace=True)
    x_vals, y_vals = get_pdp_line(X_sample, model, 'MMI')
    if i == 0:
        results_df['MMI'] = x_vals

    results_df[f'PDP_{i+1}'] = y_vals
    del X_sample, x_vals, y_vals
    gc.collect()

pdp_cols = [col for col in results_df.columns if col.startswith('PDP_')]
results_df['PDP_mean'] = results_df[pdp_cols].mean(axis=1)
results_df['PDP_std'] = results_df[pdp_cols].std(axis=1)

output_file = os.path.join(SAVE_PATH, '01_MMI_PDP_100iterations.csv')
results_df.to_csv(output_file, index=False)

print(f"PDP results saved to: {output_file}")