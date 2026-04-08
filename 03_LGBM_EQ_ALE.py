import lightgbm as lgb
import pandas as pd
import numpy as np
import os
import joblib
import gc
from PyALE import ale


MODEL_PATH = 'Model_path'
DATA_PATH  = 'Data_path'
DATA_FILE  = 'Data_file'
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

# =========================
# 6. Monte Carlo ALE
# =========================
print("Calculating ALE for MMI using PyALE...")

results_df = pd.DataFrame()

N_ITER = 100
SAMPLE_SIZE = 500000

for i in range(N_ITER):
    print(f"Iteration {i+1}/{N_ITER}")

    X_sample = X_all.sample(SAMPLE_SIZE, replace=True)
    ale_eff = ale(
        X=X_sample,
        model=model,
        feature=['MMI'],
        grid_size=100,
        include_CI=False,
        plot=False
    )

    x_vals = ale_eff.index.values
    y_vals = ale_eff['eff'].values
    # 保存
    if i == 0:
        results_df['MMI'] = x_vals
    results_df[f'ALE_{i+1}'] = y_vals

    del X_sample, ale_eff, x_vals, y_vals
    gc.collect()


ale_cols = [col for col in results_df.columns if col.startswith('ALE_')]

results_df['ALE_mean'] = results_df[ale_cols].mean(axis=1)
results_df['ALE_std'] = results_df[ale_cols].std(axis=1)

output_file = os.path.join(SAVE_PATH, '02_MMI_ALE_100iterations.csv')
results_df.to_csv(output_file, index=False)

print(f"ALE results saved to: {output_file}")