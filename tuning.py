import sys
import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb

from features import (
    NUMERIC, CATEGORICAL, BASIC_FEATURES,
    add_basic_features, add_client_features, target_encode,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build():
    train = add_basic_features(pd.read_csv("train_apps.csv"))
    test = add_basic_features(pd.read_csv("test_apps.csv"))
    for col in CATEGORICAL:
        union = pd.api.types.union_categoricals([train[col], test[col]]).categories
        train[col] = train[col].cat.set_categories(union)
        test[col] = test[col].cat.set_categories(union)
    client_cols = add_client_features(train, test)
    y = train["target_value"].astype(int).values
    order = pd.to_datetime(train["decision_day"]).astype("int64").values

    folds = []
    for q in (0.8, 0.9):
        val = order > np.quantile(order, q)
        tr, va = train.loc[~val].copy(), train.loc[val].copy()
        te_cols = target_encode(tr, va, y[~val], ["fl_adminarea", "db_group_last", "dow", "month", "quarter"])
        feats = NUMERIC + BASIC_FEATURES + client_cols + te_cols + CATEGORICAL
        folds.append((tr[feats], y[~val], va[feats], y[val]))
    return folds


def tune_lgb(folds, n_trials=35):
    def objective(t):
        params = dict(
            objective="binary", metric="auc", learning_rate=0.02, bagging_freq=1,
            n_jobs=-1, verbose=-1, seed=42, feature_pre_filter=False,
            num_leaves=t.suggest_int("num_leaves", 31, 255),
            min_child_samples=t.suggest_int("min_child_samples", 30, 300),
            feature_fraction=t.suggest_float("feature_fraction", 0.3, 0.8),
            bagging_fraction=t.suggest_float("bagging_fraction", 0.5, 0.95),
            lambda_l1=t.suggest_float("lambda_l1", 1e-3, 10, log=True),
            lambda_l2=t.suggest_float("lambda_l2", 1e-3, 10, log=True),
            min_gain_to_split=t.suggest_float("min_gain_to_split", 0, 0.5),
            max_depth=t.suggest_int("max_depth", 4, 12),
        )
        scores = []
        for xtr, ytr, xva, yva in folds:
            dtr = lgb.Dataset(xtr, ytr, categorical_feature=CATEGORICAL)
            dva = lgb.Dataset(xva, yva, reference=dtr)
            m = lgb.train(params, dtr, 6000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            scores.append(roc_auc_score(yva, m.predict(xva)))
        return np.mean(scores)

    return objective, n_trials


def tune_xgb(folds, n_trials=30):
    matrices = [(xgb.DMatrix(a, label=b, enable_categorical=True),
                 xgb.DMatrix(c, label=d, enable_categorical=True), d) for a, b, c, d in folds]

    def objective(t):
        params = dict(
            objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.02, seed=42,
            max_depth=t.suggest_int("max_depth", 4, 10),
            min_child_weight=t.suggest_float("min_child_weight", 1, 200, log=True),
            subsample=t.suggest_float("subsample", 0.5, 0.95),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 0.8),
            reg_lambda=t.suggest_float("reg_lambda", 1e-2, 20, log=True),
            reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
            gamma=t.suggest_float("gamma", 0, 1.0),
        )
        scores = []
        for dtr, dva, yva in matrices:
            m = xgb.train(params, dtr, 6000, evals=[(dva, "v")],
                          early_stopping_rounds=150, verbose_eval=False)
            scores.append(roc_auc_score(yva, m.predict(dva)))
        return np.mean(scores)

    return objective, n_trials


model = sys.argv[1] if len(sys.argv) > 1 else "lgb"
folds = build()
objective, n_trials = (tune_lgb if model == "lgb" else tune_xgb)(folds)

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
study.optimize(objective, n_trials=n_trials)

print(f"best AUC: {study.best_value:.5f}")
