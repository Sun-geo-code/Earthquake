import lightgbm as lgb
import optuna
import pandas as pd
import numpy as np
import os
import gc
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


DATA_PATH = 'Path'
DATA_FILE = 'your_data.csv'   # ← 修改为你的数据文件
SAVE_PATH = 'Save_Path'
os.makedirs(SAVE_PATH, exist_ok=True)

print("Loading data...")
data = pd.read_csv(os.path.join(DATA_PATH, DATA_FILE))

data['time_code'] = data['year'] - data['eq_year']
data['time_code'] = data['time_code'].apply(lambda x: 0 if x < 0 else x)


features = [
    'MMI',       # earthquake intensity
    'time_code', # time since earthquake
    'P',         # precipitation
    'T',         # temperature
    'R',         # radiation
    'ST',        # soil texture
    'SOM',       # soil organic matter
    'GC',        # gravel content
    'SLP',       # slope
    'ELV'        # elevation
]

target = 'SIF'

missing_cols = [col for col in features + [target] if col not in data.columns]
if len(missing_cols) > 0:
    raise ValueError(f"缺失字段: {missing_cols}")

X = data[features]
y = data[target]


print("Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

lgb_train = lgb.Dataset(X_train, y_train)
lgb_valid = lgb.Dataset(X_test, y_test, reference=lgb_train)


def objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',

        'num_leaves': trial.suggest_int('num_leaves', 31, 256),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),

        'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),

        'lambda_l1': trial.suggest_float('lambda_l1', 0, 5),
        'lambda_l2': trial.suggest_float('lambda_l2', 0, 5),

        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),

        'force_row_wise': True,
        'verbosity': -1
    }

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_valid],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)

    return rmse


print("Starting Optuna optimization...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=500)

print("Best parameters:")
print(study.best_params)

print("Training final model...")

best_params = study.best_params
best_params.update({
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'force_row_wise': True
})

final_model = lgb.train(
    best_params,
    lgb_train,
    valid_sets=[lgb_train, lgb_valid],
    num_boost_round=2000,
    callbacks=[lgb.early_stopping(100)]
)


train_pred = final_model.predict(X_train)
test_pred = final_model.predict(X_test)

train_rmse = mean_squared_error(y_train, train_pred, squared=False)
test_rmse = mean_squared_error(y_test, test_pred, squared=False)

train_r2 = r2_score(y_train, train_pred)
test_r2 = r2_score(y_test, test_pred)

print("\nModel Performance:")
print(f"Train RMSE: {train_rmse:.4f}, R2: {train_r2:.4f}")
print(f"Test  RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}")

print("Saving outputs...")

# 1. save model
joblib.dump(final_model, os.path.join(SAVE_PATH, 'lightgbm_optuna_model.pkl'))

# 2. model projection
train_df = pd.DataFrame({
    'y_true': y_train,
    'y_pred': train_pred
})
train_df.to_csv(os.path.join(SAVE_PATH, 'train_prediction.csv'), index=False)

test_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred': test_pred
})
test_df.to_csv(os.path.join(SAVE_PATH, 'test_prediction.csv'), index=False)

# 3. params
param_df = pd.DataFrame([study.best_params])
param_df.to_csv(os.path.join(SAVE_PATH, 'best_params.csv'), index=False)

print("All results saved successfully.")

